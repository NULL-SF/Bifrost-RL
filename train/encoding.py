#!/usr/bin/env python3
"""Encode boards and moves for Stage 2 distillation and Stage 3 ResNet-MCTS.
Provide D4 symmetry transforms and checks shared by training and search."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
TABLUT_DIR = next((p for p in (HERE, HERE.parent, HERE.parent.parent)
                   if (p / "Tablut.py").is_file()), None)
if TABLUT_DIR is None:
    raise FileNotFoundError("Place official Tablut.py beside train/ or in its parent directory")
sys.path.insert(0, str(TABLUT_DIR))
sys.path.insert(0, str(HERE))
import numpy as np
from numba import njit


import Tablut as official
import pvs_engine as pvs

IN_PLANES = 10
POLICY_CH = 32
POLICY_SIZE = POLICY_CH * 81  # 2592

# Directions: 0=Up(-1,0), 1=Right(0,+1), 2=Down(+1,0), 3=Left(0,-1)
DIR_DR = np.array([-1, 0, 1, 0], dtype=np.int8)
DIR_DC = np.array([0, 1, 0, -1], dtype=np.int8)

# Precompute bidirectional move16 (from*81 + to) <-> policy_idx (0..2591) LUTs!
MOVE_TO_POLICY = np.full(6561, -1, dtype=np.int32)
POLICY_TO_MOVE = np.full(POLICY_SIZE, -1, dtype=np.int16)

for _f in range(81):
    _fr, _fc = _f // 9, _f % 9
    for _d in range(4):
        _dr, _dc = int(DIR_DR[_d]), int(DIR_DC[_d])
        for _dist in range(1, 9):
            _tr = _fr + _dr * _dist
            _tc = _fc + _dc * _dist
            if 0 <= _tr < 9 and 0 <= _tc < 9:
                _t = _tr * 9 + _tc
                _mv = _f * 81 + _t
                _pi = (_d * 8 + (_dist - 1)) * 81 + _f
                MOVE_TO_POLICY[_mv] = _pi
                POLICY_TO_MOVE[_pi] = np.int16(_mv)


def _sym_rc(r, c, sym):
    """Apply canonical D4 symmetry: first rot90 CCW by (sym % 4), then fliplr if (sym // 4) == 1."""
    k = sym & 3
    if k == 0:
        rr, cc = r, c
    elif k == 1:
        rr, cc = 8 - c, r
    elif k == 2:
        rr, cc = 8 - r, 8 - c
    else:
        rr, cc = c, 8 - r
    if sym >= 4:
        cc = 8 - cc
    return rr, cc


# --- Transform a move direction under a D4 board symmetry ---
def _sym_dir(d, sym):
    dr, dc = int(DIR_DR[d]), int(DIR_DC[d])
    k = sym & 3
    if k == 1:
        dr, dc = -dc, dr
    elif k == 2:
        dr, dc = -dr, -dc
    elif k == 3:
        dr, dc = dc, -dr
    if sym >= 4:
        dc = -dc
    for nd in range(4):
        if int(DIR_DR[nd]) == dr and int(DIR_DC[nd]) == dc:
            return nd
    raise ValueError("Invalid dir transform")


# D4 square forward map: new_sq = D4_SQ_FWD[sym, old_sq], and inverse map for gather: dst[sq] = src[D4_SQ_INV[sym, sq]]
D4_SQ_FWD = np.zeros((8, 81), dtype=np.int64)
D4_SQ_INV = np.zeros((8, 81), dtype=np.int64)
D4_DIR_FWD = np.zeros((8, 4), dtype=np.int64)
D4_CH_FWD = np.zeros((8, 32), dtype=np.int64)
D4_CH_INV = np.zeros((8, 32), dtype=np.int64)
D4_ACT_FWD = np.zeros((8, POLICY_SIZE), dtype=np.int64)
D4_ACT_INV = np.zeros((8, POLICY_SIZE), dtype=np.int64)

for _s in range(8):
    for _sq in range(81):
        _nr, _nc = _sym_rc(_sq // 9, _sq % 9, _s)
        _nsq = _nr * 9 + _nc
        D4_SQ_FWD[_s, _sq] = _nsq
        D4_SQ_INV[_s, _nsq] = _sq
    for _d in range(4):
        _nd = _sym_dir(_d, _s)
        D4_DIR_FWD[_s, _d] = _nd
        for _di in range(8):
            _oc = _d * 8 + _di
            _nc = _nd * 8 + _di
            D4_CH_FWD[_s, _oc] = _nc
            D4_CH_INV[_s, _nc] = _oc
    for _ch in range(32):
        _nch = int(D4_CH_FWD[_s, _ch])
        for _sq in range(81):
            _nsq = int(D4_SQ_FWD[_s, _sq])
            _oa = _ch * 81 + _sq
            _na = _nch * 81 + _nsq
            D4_ACT_FWD[_s, _oa] = _na
            D4_ACT_INV[_s, _na] = _oa

IS_EDGE_81 = pvs.IS_EDGE.astype(np.float32)
IS_CZ_81 = pvs.IS_CASTLE_ZONE.astype(np.float32)


@njit(fastmath=True)
def encode_board_10x9x9_into(board_81, is_attacker, out_buf, batch_idx):
    """Zero-allocation Numba encoder: fills out_buf[batch_idx, 0:10, 0:9, 0:9] (float32)."""
    n_att = 0
    n_def = 0
    king_sq = -1
    for sq in range(81):
        r = sq // 9
        c = sq % 9
        p = board_81[sq]
        out_buf[batch_idx, 0, r, c] = 1.0 if p == 1 else 0.0
        out_buf[batch_idx, 1, r, c] = 1.0 if p == 2 else 0.0
        out_buf[batch_idx, 2, r, c] = 1.0 if p == 3 else 0.0
        out_buf[batch_idx, 3, r, c] = 1.0 if p == 4 else 0.0
        out_buf[batch_idx, 4, r, c] = IS_EDGE_81[sq]
        out_buf[batch_idx, 5, r, c] = IS_CZ_81[sq]
        out_buf[batch_idx, 6, r, c] = 0.0
        if p == 1:
            n_att += 1
        elif p == 2:
            n_def += 1
        elif p == 3:
            king_sq = sq

    # Plane 6: King completely clear orthogonal escape rays to any edge!
    if king_sq >= 0:
        kr = king_sq // 9
        kc = king_sq % 9
        # Up
        clear = True
        for r in range(kr - 1, -1, -1):
            p = board_81[r * 9 + kc]
            if p != 0 and p != 4:
                clear = False
                break
        if clear and kr > 0:
            for r in range(kr - 1, -1, -1):
                if board_81[r * 9 + kc] == 0:
                    out_buf[batch_idx, 6, r, kc] = 1.0
        # Down
        clear = True
        for r in range(kr + 1, 9):
            p = board_81[r * 9 + kc]
            if p != 0 and p != 4:
                clear = False
                break
        if clear and kr < 8:
            for r in range(kr + 1, 9):
                if board_81[r * 9 + kc] == 0:
                    out_buf[batch_idx, 6, r, kc] = 1.0
        # Left
        clear = True
        for c in range(kc - 1, -1, -1):
            p = board_81[kr * 9 + c]
            if p != 0 and p != 4:
                clear = False
                break
        if clear and kc > 0:
            for c in range(kc - 1, -1, -1):
                if board_81[kr * 9 + c] == 0:
                    out_buf[batch_idx, 6, kr, c] = 1.0
        # Right
        clear = True
        for c in range(kc + 1, 9):
            p = board_81[kr * 9 + c]
            if p != 0 and p != 4:
                clear = False
                break
        if clear and kc < 8:
            for c in range(kc + 1, 9):
                if board_81[kr * 9 + c] == 0:
                    out_buf[batch_idx, 6, kr, c] = 1.0

    turn_v = np.float32(1.0) if is_attacker else np.float32(0.0)
    att_v = np.float32(n_att) / np.float32(16.0)
    def_v = np.float32(n_def) / np.float32(8.0)
    for r in range(9):
        for c in range(9):
            out_buf[batch_idx, 7, r, c] = turn_v
            out_buf[batch_idx, 8, r, c] = att_v
            out_buf[batch_idx, 9, r, c] = def_v


# --- Encode a batch of boards into spatial network inputs ---
@njit(fastmath=True)
def encode_batch_10x9x9(boards_N81, turns_N):
    n = boards_N81.shape[0]
    out = np.empty((n, IN_PLANES, 9, 9), dtype=np.float32)
    for i in range(n):
        encode_board_10x9x9_into(boards_N81[i], turns_N[i] != 0, out, i)
    return out


def transform_planes_np(planes_10x9x9, sym):
    """Apply canonical D4 symmetry to (10, 9, 9) numpy array."""
    x = planes_10x9x9
    k = sym & 3
    if k:
        x = np.rot90(x, k=k, axes=(1, 2))
    if sym >= 4:
        x = x[:, :, ::-1]
    return np.ascontiguousarray(x)


def run_d4_policy_bijection_test():
    """Check D4 move bijections, legal move masks and board-plane equivariance."""
    # 1. Exhaustive move bijection across ALL orthogonal moves x ALL 8 D4 symmetries
    n_orth = 0
    for f in range(81):
        fr, fc = f // 9, f % 9
        for t in range(81):
            if f == t:
                continue
            tr, tc = t // 9, t % 9
            if fr != tr and fc != tc:
                if MOVE_TO_POLICY[f * 81 + t] != -1:
                    raise RuntimeError(f"Non-orthogonal move mapped to valid policy: f={f} t={t}")
                continue
            n_orth += 1
            pi = int(MOVE_TO_POLICY[f * 81 + t])
            if not (0 <= pi < POLICY_SIZE):
                raise RuntimeError(f"Policy index out of range: {pi}")
            if int(POLICY_TO_MOVE[pi]) != f * 81 + t:
                raise RuntimeError(f"POLICY_TO_MOVE inverse mismatch for pi={pi}")
            for s in range(8):
                nf = int(D4_SQ_FWD[s, f])
                nt = int(D4_SQ_FWD[s, t])
                npi = int(MOVE_TO_POLICY[nf * 81 + nt])
                if int(D4_ACT_FWD[s, pi]) != npi:
                    raise RuntimeError(f"D4 action mismatch f={f} t={t} s={s}")
                if int(D4_ACT_INV[s, npi]) != pi:
                    raise RuntimeError(f"D4 action inverse mismatch f={f} t={t} s={s}")
    if n_orth != 81 * 16:
        raise RuntimeError(f"Unexpected orthogonal move count: {n_orth}")

    # 2. 500 real random boards from Tablut.py: verify legal mask bijection AND 10x9x9 D4 equivariance!
    rng = np.random.default_rng(20261207)
    # Rules-only scratch state; no weight source or Player initialization.
    s_i8 = np.zeros(pvs.O8_TOTAL, dtype=np.int8)
    s_i16 = np.zeros(pvs.O16_TOTAL, dtype=np.int16)
    s_i32 = np.zeros(pvs.O32_TOTAL, dtype=np.int32)
    s_f32 = np.zeros(pvs.OF32_TOTAL, dtype=np.float32)
    w_f32 = np.zeros(pvs.OW_TOTAL, dtype=np.float32)
    checked = 0
    while checked < 500:
        g = official.Tablut()
        is_att = True
        for ply in range(30):
            arr = pvs.board_to_array(g.board)
            s_i8[:81] = arr
            h0, h1, ksq, na, nd = pvs.init_bb_packed(s_i8, s_i32, s_f32, w_f32)
            nm = pvs.generate_moves_packed(ksq, is_att, pvs.O16_MOVES, s_i32, s_i16)
            if nm == 0:
                break
            mvs = [int(s_i16[pvs.O16_MOVES + i]) for i in range(nm)]
            pis = [int(MOVE_TO_POLICY[m]) for m in mvs]
            if not (all(0 <= pi < POLICY_SIZE for pi in pis) and len(set(pis)) == nm):
                raise RuntimeError(f"Legal move policy bijection failed on board {checked}")

            # Check 10x9x9 exact D4 equivariance on every 5th board
            if checked % 5 == 0:
                p0 = encode_batch_10x9x9(arr.reshape(1, 81), np.array([1 if is_att else 0], dtype=np.int8))[0]
                for s in range(8):
                    arr_s = arr[D4_SQ_INV[s]]
                    ps_enc = encode_batch_10x9x9(arr_s.reshape(1, 81), np.array([1 if is_att else 0], dtype=np.int8))[0]
                    ps_xfm = transform_planes_np(p0, s)
                    if not np.array_equal(ps_enc, ps_xfm):
                        raise RuntimeError(f"Plane D4 mismatch sym={s}!")

            # Advance game with random legal move verified by official Tablut.py
            mv = mvs[int(rng.integers(0, nm))]
            pvs.apply_move_packed(
                mv, 0, np.uint64(h0), np.uint64(h1), ksq, na, nd, False,
                s_i8, s_i32, s_f32, w_f32,
            )
            f, t = mv // 81, mv % 81
            ok = g.make_move(is_att, [[f // 9, f % 9], [t // 9, t % 9]])
            if not ok:
                raise RuntimeError(f"Official Tablut rejected legal move {mv}!")
            if not np.array_equal(s_i8[:81], pvs.board_to_array(g.board)):
                raise RuntimeError(f"Packed move disagrees with official Tablut: {mv}!")
            checked += 1
            if checked >= 500 or g.check_if_game_over(not is_att):
                break
            is_att = not is_att

    print(f"[PASS] D4_POLICY_BIJECTION_TEST: {n_orth} orth moves x 8 sym = 0 errors | 500 real Tablut boards legal+plane equivariance = 0.000000 diff!")


if __name__ == "__main__":
    run_d4_policy_bijection_test()
