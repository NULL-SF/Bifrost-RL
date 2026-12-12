# Team01.py - JC4004 Tablut AI (Group 01: ResNet-MCTS + PVS-NNUE)
# 10x128 2D ResNet + KataGo Global Pooling + Exact Conv+BN Folding + Auto-Verified CUDA Graph
# + Zero-NRT Numba Batched GPU MCTS + Root 3-Ply Mate / 4-Ply Blunder Guard
# + Hardware-Invariant Relative Throughput Failover (R_min) to Stage-1 Pure CPU
# Strict Official Compliance: stdlib + numpy + numba + torch ONLY, ZERO pickle, ZERO dynamic compilation

import os
import io
"""Provide the PVS-NNUE CPU engine for the four-stage Tablut pipeline.
Support Stage 1 self-play, Stage 2 teacher search and Stage 3–4 CPU fallback.
Use packed state arrays, bitboard move generation and incremental NNUE evaluation."""

import math
import time
import random
import numpy as np

try:
    from numba import njit, objmode
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # --- Provide an uncompiled decorator when Numba is unavailable ---
    def njit(*args, **kwargs):
        # --- Return the original function without compilation ---
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator
    from contextlib import contextmanager
    # --- Provide a context manager when Numba is unavailable ---
    @contextmanager
    def objmode(*args, **kwargs):
        yield

# =============================================================================
# Constants, Packed-Array Offsets & 9-Bit Bitboard / 512-Entry L1 Ray Tables
# =============================================================================
EMPTY = np.int8(0)
ATTACKER = np.int8(1)
DEFENDER = np.int8(2)
KING = np.int8(3)
CASTLE = np.int8(4)

CENTER_SQ = 40  # (4, 4)

INF = 1000000
WIN_SCORE = 500000
MATE_BOUND = WIN_SCORE - 1000
DRAW_SCORE = 0

TT_BITS = 21
TT_SIZE = 1 << TT_BITS
TT_MASK = TT_SIZE - 1

TT_EMPTY = np.int8(0)
TT_EXACT = np.int8(1)
TT_LOWER = np.int8(2)
TT_UPPER = np.int8(3)

MAX_PLY = 64
MAX_MOVES = 256
MAX_HIST = 1024

PSQ_DIM = 243
NNUE_H1 = 64
NUM_TAC = 32
NNUE_H2 = 32

# Packed 1D State Array Offsets (ZERO 2D slices -> ZERO NRT_incref/NRT_decref!)
# s_i8: board[81] | cap_sq[64*4] | cap_pc[64*4] | abort[1] | tt_depth[TT] | tt_flag[TT]
O8_BOARD = 0
O8_CAP_SQ = 81
O8_CAP_PC = 337
O8_ABORT = 593
O8_REP_TAINT = 600
O8_TT_DEPTH = 600 + MAX_PLY
O8_TT_FLAG = O8_TT_DEPTH + TT_SIZE
O8_TOTAL = O8_TT_FLAG + TT_SIZE

# s_i16: killers[64*2] | countermoves[6561] | moves[64*256] | tt_move[TT]
O16_KILLERS = 0
O16_CM = 128
O16_MOVES = 6700
O16_TT_MOVE = 6700 + MAX_PLY * MAX_MOVES
O16_TOTAL = O16_TT_MOVE + TT_SIZE

# s_i32: bb[54] (ro,co,ra,ca,rd,cd) | cap_map[81] | cap_tgt[64] | history[2*6561] | scores[64*256] | tt_score[TT]
O32_RO = 0
O32_CO = 9
O32_RA = 18
O32_CA = 27
O32_RD = 36
O32_CD = 45
O32_CAP_MAP = 64
O32_CAP_TGT = 160
O32_HIST_TBL = 256
O32_SCORES = 256 + 2 * 6561
O32_TT_SCORE = O32_SCORES + MAX_PLY * MAX_MOVES
O32_EVAL_ST = O32_TT_SCORE + TT_SIZE
O32_TOTAL = O32_EVAL_ST + MAX_PLY

# s_u64: nodes[1] | path_hashes[64] | hist_hashes[1024] | tt_key[TT] | tt_context[TT]
O64_NODES = 0
O64_PATH = 8
O64_HIST = 80
O64_TT_KEY = 80 + MAX_HIST
O64_TT_CONTEXT = O64_TT_KEY + TT_SIZE
O64_TOTAL = O64_TT_CONTEXT + TT_SIZE

# s_f32: x96[96] (0..63=SCReLU(acc), 64..95=tac_buf) | acc[(MAX_PLY+1)*64]
OF32_X96 = 0
OF32_TAC = 64
OF32_ACC = 96
OF32_TOTAL = OF32_ACC + (MAX_PLY + 1) * NNUE_H1

# w_f32 (readonly packed weights): tac_w[32] | psq_b[64] | fc1_b[64] | fc2_w[64] | fc2_b[2] | nn_scale[1] | padding[15] | fc1_w[2*32*96] | psq_w[243*64]
N_BUCKETS = 2
OW_TAC_W = 0
OW_PSQ_B = 32
OW_FC1_B = 96
OW_FC2_W = OW_FC1_B + N_BUCKETS * NNUE_H2
OW_FC2_B = OW_FC2_W + N_BUCKETS * NNUE_H2
OW_NN_SCALE = OW_FC2_B + N_BUCKETS
OW_FC1_W = OW_NN_SCALE + 16
OW_PSQ_W = OW_FC1_W + N_BUCKETS * NNUE_H2 * (NNUE_H1 + NUM_TAC)
OW_TOTAL = OW_PSQ_W + PSQ_DIM * NNUE_H1


LMR_TABLE = np.zeros((MAX_PLY, MAX_MOVES), dtype=np.int8)
for _d in range(1, MAX_PLY):
    for _m in range(1, MAX_MOVES):
        _r = int(0.60 + math.log(_d) * math.log(_m) / 2.25)
        if _r < 0: _r = 0
        if _r > _d - 2: _r = max(0, _d - 2)
        LMR_TABLE[_d, _m] = _r

DIR_ROW = np.array([-1, 0, 1, 0], dtype=np.int8)
DIR_COL = np.array([0, -1, 0, 1], dtype=np.int8)

IS_EDGE = np.zeros(81, dtype=np.int8)
IS_CASTLE_ZONE = np.zeros(81, dtype=np.int8)
DIST_TO_EDGE = np.zeros(81, dtype=np.int8)
IS_OUTER_RING = np.zeros(81, dtype=np.int8)
IS_CENTER_BOX = np.zeros(81, dtype=np.int8)
IS_DIAMOND_CHOKE = np.zeros(81, dtype=np.int8)
ROW_OF = np.zeros(81, dtype=np.int8)
COL_OF = np.zeros(81, dtype=np.int8)
BIT_OF = np.array([1 << i for i in range(9)], dtype=np.int32)

STEP1_SQ = np.full((81, 4), -1, dtype=np.int8)
STEP2_SQ = np.full((81, 4), -1, dtype=np.int8)

_CHOKE_COORDS = {(1, 2), (2, 1), (1, 6), (2, 7), (6, 1), (7, 2), (6, 7), (7, 6)}

for _r in range(9):
    for _c in range(9):
        _sq = _r * 9 + _c
        ROW_OF[_sq] = _r
        COL_OF[_sq] = _c
        _d = min(_r, 8 - _r, _c, 8 - _c)
        DIST_TO_EDGE[_sq] = _d
        if _d == 0:
            IS_EDGE[_sq] = 1
        if _d == 1:
            IS_OUTER_RING[_sq] = 1
        if 2 <= _r <= 6 and 2 <= _c <= 6:
            IS_CENTER_BOX[_sq] = 1
        if (_r == 4 and 2 < _c < 6) or (_c == 4 and 2 < _r < 6):
            IS_CASTLE_ZONE[_sq] = 1
        if (_r, _c) in _CHOKE_COORDS:
            IS_DIAMOND_CHOKE[_sq] = 1
        for _d_idx in range(4):
            _r1 = _r + int(DIR_ROW[_d_idx])
            _c1 = _c + int(DIR_COL[_d_idx])
            if 0 <= _r1 < 9 and 0 <= _c1 < 9:
                STEP1_SQ[_sq, _d_idx] = _r1 * 9 + _c1
            _r2 = _r + int(DIR_ROW[_d_idx]) * 2
            _c2 = _c + int(DIR_COL[_d_idx]) * 2
            if 0 <= _r2 < 9 and 0 <= _c2 < 9:
                STEP2_SQ[_sq, _d_idx] = _r2 * 9 + _c2

# 9-Bit L1-Cache Bitboard Lookup Tables (512 possible line occupancies!)
POPCNT9 = np.zeros(512, dtype=np.int8)
LSB9 = np.full(512, -1, dtype=np.int8)
SLIDE_EMPTY_MASK = np.zeros((9, 512), dtype=np.int32)
SLIDE_HIT_MASK = np.zeros((9, 512), dtype=np.int32)
EDGE_OPEN_CNT = np.zeros((9, 512), dtype=np.int8)
LEFT_REACH_EDGE = np.zeros((9, 512), dtype=np.int8)
RIGHT_REACH_EDGE = np.zeros((9, 512), dtype=np.int8)
LEFT_BLOCKERS_CNT = np.zeros((9, 512), dtype=np.int8)
RIGHT_BLOCKERS_CNT = np.zeros((9, 512), dtype=np.int8)
LEFT_FIRST_BLK = np.full((9, 512), -1, dtype=np.int8)
RIGHT_FIRST_BLK = np.full((9, 512), -1, dtype=np.int8)

for _m in range(512):
    POPCNT9[_m] = bin(_m).count("1")
    if _m != 0:
        for _b in range(9):
            if (_m >> _b) & 1:
                LSB9[_m] = _b
                break
    for _pos in range(9):
        _emp = 0
        _hit = 0
        _l_cnt = 0
        _l_first = -1
        for _q in range(_pos - 1, -1, -1):
            if (_m >> _q) & 1:
                _l_cnt += 1
                if _l_first == -1:
                    _l_first = _q
                    _hit |= (1 << _q)
            elif _l_first == -1:
                _emp |= (1 << _q)
        LEFT_BLOCKERS_CNT[_pos, _m] = _l_cnt
        LEFT_FIRST_BLK[_pos, _m] = _l_first
        LEFT_REACH_EDGE[_pos, _m] = 1 if _l_cnt == 0 else 0

        _r_cnt = 0
        _r_first = -1
        for _q in range(_pos + 1, 9):
            if (_m >> _q) & 1:
                _r_cnt += 1
                if _r_first == -1:
                    _r_first = _q
                    _hit |= (1 << _q)
            elif _r_first == -1:
                _emp |= (1 << _q)
        RIGHT_BLOCKERS_CNT[_pos, _m] = _r_cnt
        RIGHT_FIRST_BLK[_pos, _m] = _r_first
        RIGHT_REACH_EDGE[_pos, _m] = 1 if _r_cnt == 0 else 0

        SLIDE_EMPTY_MASK[_pos, _m] = _emp
        SLIDE_HIT_MASK[_pos, _m] = _hit
        EDGE_OPEN_CNT[_pos, _m] = (1 if _l_cnt == 0 else 0) + (1 if _r_cnt == 0 else 0)

CHOKE_ROW_MASK = np.zeros(9, dtype=np.int32)
OUTER_ROW_MASK = np.zeros(9, dtype=np.int32)
CENTER_ROW_MASK = np.zeros(9, dtype=np.int32)
RING2_ROW_MASK = np.zeros((81, 9), dtype=np.int32)
QUAD_ROW_MASK = np.zeros((81, 9), dtype=np.int32)

for _r in range(9):
    for _c in range(9):
        _sq = _r * 9 + _c
        _bit = np.int32(1 << _c)
        if IS_DIAMOND_CHOKE[_sq] == 1:
            CHOKE_ROW_MASK[_r] |= _bit
        if IS_OUTER_RING[_sq] == 1:
            OUTER_ROW_MASK[_r] |= _bit
        if IS_CENTER_BOX[_sq] == 1:
            CENTER_ROW_MASK[_r] |= _bit

for _ksq in range(81):
    _kr, _kc = _ksq // 9, _ksq % 9
    for _r in range(9):
        for _c in range(9):
            _bit = np.int32(1 << _c)
            if max(abs(_r - _kr), abs(_c - _kc)) <= 2:
                RING2_ROW_MASK[_ksq, _r] |= _bit
            if (_kr == 4 or (_r - 4) * (_kr - 4) >= 0) and (_kc == 4 or (_c - 4) * (_kc - 4) >= 0):
                QUAD_ROW_MASK[_ksq, _r] |= _bit

D4_SQ_MAP = np.zeros((8, 81), dtype=np.int8)
D4_INV_MAP = np.zeros((8, 81), dtype=np.int8)
for _r in range(9):
    for _c in range(9):
        _sq = _r * 9 + _c
        _coords = [
            (_r, _c), (_c, 8 - _r), (8 - _r, 8 - _c), (8 - _c, _r),
            (_r, 8 - _c), (8 - _r, _c), (_c, _r), (8 - _c, 8 - _r),
        ]
        for _k, (_nr, _nc) in enumerate(_coords):
            _nsq = _nr * 9 + _nc
            D4_SQ_MAP[_k, _sq] = _nsq
            D4_INV_MAP[_k, _nsq] = _sq


# --- Build deterministic random keys for position hashing ---
def _build_zobrist_table():
    rng = random.Random(42)
    table = np.zeros((81, 3, 2), dtype=np.uint64)
    for sq in range(81):
        for piece in range(3):
            for turn in range(2):
                table[sq, piece, turn] = np.uint64(rng.getrandbits(64))
    return table


ZOBRIST_TABLE = _build_zobrist_table()

TAC_SCALE = np.array([
    16.0, 8.0, 1.0, 1.0, 4.0, 4.0, 4.0, 12.0,
    6.0, 4.0, 16.0, 1.0, 1.0, 4.0, 4.0, 4.0,
    1.0, 4.0, 4.0, 8.0, 8.0, 8.0, 12.0, 8.0,
    6.0, 6.0, 1.0, 4.0, 4.0, 8.0, 1.0, 1.0,
], dtype=np.float32)

DEFAULT_TAC_W = np.array([
    1760.0, -1840.0, -850.0, -260.0, -1500.0, -160.0, -420.0, -420.0,
    -960.0, 280.0, -260.0, 40.0, 10.0, 380.0, -140.0, 240.0,
    600.0, 320.0, -360.0, 260.0, -200.0, 280.0, 180.0, 160.0,
    140.0, -100.0, -35.0, 180.0, -160.0, -80.0, 0.0, 35.0,
], dtype=np.float32)

DEFAULT_PSQ_W = np.zeros((PSQ_DIM, NNUE_H1), dtype=np.float32)
DEFAULT_PSQ_B = np.zeros(NNUE_H1, dtype=np.float32)
DEFAULT_FC1_W = np.zeros((N_BUCKETS, NNUE_H2, NNUE_H1 + NUM_TAC), dtype=np.float32)
DEFAULT_FC1_B = np.zeros((N_BUCKETS, NNUE_H2), dtype=np.float32)
DEFAULT_FC2_W = np.zeros((N_BUCKETS, NNUE_H2), dtype=np.float32)
DEFAULT_FC2_B = np.zeros(N_BUCKETS, dtype=np.float32)
DEFAULT_NN_SCALE = np.float32(0.0)




# --- Pack NNUE tensors into the flat search weight buffer ---
def pack_weights(tac_w, psq_w, psq_b, fc1_w, fc1_b, fc2_w, fc2_b, nn_scale):
    w = np.zeros(OW_TOTAL, dtype=np.float32)
    w[OW_TAC_W:OW_TAC_W + NUM_TAC] = tac_w.astype(np.float32)
    w[OW_PSQ_B:OW_PSQ_B + NNUE_H1] = psq_b.astype(np.float32)
    w[OW_FC1_B:OW_FC1_B + N_BUCKETS * NNUE_H2] = np.ascontiguousarray(fc1_b, dtype=np.float32).ravel()
    w[OW_FC2_W:OW_FC2_W + N_BUCKETS * NNUE_H2] = np.ascontiguousarray(fc2_w, dtype=np.float32).ravel()
    w[OW_FC2_B:OW_FC2_B + N_BUCKETS] = np.ascontiguousarray(fc2_b, dtype=np.float32).ravel()
    w[OW_NN_SCALE] = np.float32(nn_scale)
    w[OW_FC1_W:OW_FC1_W + N_BUCKETS * NNUE_H2 * (NNUE_H1 + NUM_TAC)] = np.ascontiguousarray(fc1_w, dtype=np.float32).ravel()
    w[OW_PSQ_W:OW_PSQ_W + PSQ_DIM * NNUE_H1] = np.ascontiguousarray(psq_w, dtype=np.float32).ravel()
    return w


# --- Read the wall clock from compiled search code ---
@njit
def get_wall_time():
    with objmode(t='f8'):
        t = time.perf_counter()
    return t


# =============================================================================
# Core 9-Bit Bitboard State Management & Zobrist Hashing (Packed Flat Arrays!)
# =============================================================================
# --- Compute both position hashes from the board and side to move ---
@njit
def compute_zobrist(board, is_attacker_turn, zobrist_table):
    h = np.uint64(0)
    turn = 0 if is_attacker_turn else 1
    for sq in range(81):
        p = board[sq]
        if p == ATTACKER:
            h ^= zobrist_table[sq, 0, turn]
        elif p == DEFENDER:
            h ^= zobrist_table[sq, 1, turn]
        elif p == KING:
            h ^= zobrist_table[sq, 2, turn]
    return h


@njit(fastmath=True)
def init_bb_packed(s_i8, s_i32, s_f32, w_f32):
    """Initialize position hashes, piece counts, king square, NNUE accumulator and bitboards."""
    h0 = np.uint64(0)
    h1 = np.uint64(0)
    king_sq = -1
    n_att = 0
    n_def = 0
    for i in range(54):
        s_i32[i] = 0
    for k in range(NNUE_H1):
        s_f32[OF32_ACC + k] = w_f32[OW_PSQ_B + k]

    for sq in range(81):
        p = s_i8[sq]
        if p == EMPTY or p == CASTLE:
            continue
        r = int(ROW_OF[sq])
        c = int(COL_OF[sq])
        rb = BIT_OF[c]
        cb = BIT_OF[r]
        s_i32[O32_RO + r] |= rb
        s_i32[O32_CO + c] |= cb
        if p == ATTACKER:
            n_att += 1
            s_i32[O32_RA + r] |= rb
            s_i32[O32_CA + c] |= cb
            h0 ^= ZOBRIST_TABLE[sq, 0, 0]
            h1 ^= ZOBRIST_TABLE[sq, 0, 1]
            w_off = OW_PSQ_W + sq * NNUE_H1
            for k in range(NNUE_H1):
                s_f32[OF32_ACC + k] += w_f32[w_off + k]
        elif p == DEFENDER:
            n_def += 1
            s_i32[O32_RD + r] |= rb
            s_i32[O32_CD + c] |= cb
            h0 ^= ZOBRIST_TABLE[sq, 1, 0]
            h1 ^= ZOBRIST_TABLE[sq, 1, 1]
            w_off = OW_PSQ_W + (81 + sq) * NNUE_H1
            for k in range(NNUE_H1):
                s_f32[OF32_ACC + k] += w_f32[w_off + k]
        elif p == KING:
            king_sq = sq
            h0 ^= ZOBRIST_TABLE[sq, 2, 0]
            h1 ^= ZOBRIST_TABLE[sq, 2, 1]
            w_off = OW_PSQ_W + (162 + sq) * NNUE_H1
            for k in range(NNUE_H1):
                s_f32[OF32_ACC + k] += w_f32[w_off + k]

    return h0, h1, king_sq, n_att, n_def


@njit(fastmath=True)
def apply_move_packed(
    move, ply, h0, h1, king_sq, n_att, n_def, use_nnue,
    s_i8, s_i32, s_f32, w_f32,
):
    """Apply a legal move and update packed board, hash and evaluation state."""
    from_sq = move // 81
    to_sq = move % 81
    moved_piece = s_i8[from_sq]
    mp_idx = moved_piece - 1
    h0 = np.uint64(h0)
    h1 = np.uint64(h1)

    fr = int(ROW_OF[from_sq]); fc = int(COL_OF[from_sq])
    tr = int(ROW_OF[to_sq]); tc = int(COL_OF[to_sq])
    frb = BIT_OF[fc]; fcb = BIT_OF[fr]
    trb = BIT_OF[tc]; tcb = BIT_OF[tr]

    s_i8[from_sq] = CASTLE if from_sq == CENTER_SQ else EMPTY
    s_i8[to_sq] = moved_piece

    s_i32[O32_RO + fr] ^= frb; s_i32[O32_CO + fc] ^= fcb
    s_i32[O32_RO + tr] |= trb; s_i32[O32_CO + tc] |= tcb

    if moved_piece == ATTACKER:
        s_i32[O32_RA + fr] ^= frb; s_i32[O32_CA + fc] ^= fcb
        s_i32[O32_RA + tr] |= trb; s_i32[O32_CA + tc] |= tcb
    elif moved_piece == DEFENDER:
        s_i32[O32_RD + fr] ^= frb; s_i32[O32_CD + fc] ^= fcb
        s_i32[O32_RD + tr] |= trb; s_i32[O32_CD + tc] |= tcb
    else:
        king_sq = to_sq

    h0 ^= ZOBRIST_TABLE[from_sq, mp_idx, 0] ^ ZOBRIST_TABLE[to_sq, mp_idx, 0]
    h1 ^= ZOBRIST_TABLE[from_sq, mp_idx, 1] ^ ZOBRIST_TABLE[to_sq, mp_idx, 1]

    acc_in_off = OF32_ACC + ply * NNUE_H1
    acc_out_off = acc_in_off + NNUE_H1
    if use_nnue:
        wf = OW_PSQ_W + (mp_idx * 81 + from_sq) * NNUE_H1
        wt = OW_PSQ_W + (mp_idx * 81 + to_sq) * NNUE_H1
        for k in range(NNUE_H1):
            s_f32[acc_out_off + k] = s_f32[acc_in_off + k] - w_f32[wf + k] + w_f32[wt + k]

    cap_off = ply * 4
    n_caps = 0
    for d in range(4):
        sq2 = int(STEP2_SQ[to_sq, d])
        if sq2 < 0:
            continue
        sq1 = int(STEP1_SQ[to_sq, d])
        p1 = s_i8[sq1]
        if p1 == EMPTY or p1 == CASTLE:
            continue
        p2 = s_i8[sq2]

        if moved_piece != ATTACKER:
            if p1 == ATTACKER and (p2 == DEFENDER or p2 == KING or p2 == CASTLE):
                s_i8[O8_CAP_SQ + cap_off + n_caps] = np.int8(sq1)
                s_i8[O8_CAP_PC + cap_off + n_caps] = ATTACKER
                n_caps += 1
                s_i8[sq1] = EMPTY
                n_att -= 1
                cr = int(ROW_OF[sq1]); cc = int(COL_OF[sq1])
                rb = BIT_OF[cc]; cb = BIT_OF[cr]
                s_i32[O32_RO + cr] ^= rb; s_i32[O32_CO + cc] ^= cb
                s_i32[O32_RA + cr] ^= rb; s_i32[O32_CA + cc] ^= cb
                h0 ^= ZOBRIST_TABLE[sq1, 0, 0]
                h1 ^= ZOBRIST_TABLE[sq1, 0, 1]
                if use_nnue:
                    wc = OW_PSQ_W + sq1 * NNUE_H1
                    for k in range(NNUE_H1):
                        s_f32[acc_out_off + k] -= w_f32[wc + k]
        else:
            if p1 == DEFENDER:
                captured = False
                if p2 == ATTACKER or p2 == CASTLE:
                    captured = True
                elif p2 == KING and sq2 == CENTER_SQ:
                    ns = (1 if s_i8[31] == ATTACKER else 0) + (1 if s_i8[49] == ATTACKER else 0) + \
                         (1 if s_i8[39] == ATTACKER else 0) + (1 if s_i8[41] == ATTACKER else 0)
                    if ns == 3:
                        captured = True
                if captured:
                    s_i8[O8_CAP_SQ + cap_off + n_caps] = np.int8(sq1)
                    s_i8[O8_CAP_PC + cap_off + n_caps] = DEFENDER
                    n_caps += 1
                    s_i8[sq1] = EMPTY
                    n_def -= 1
                    cr = int(ROW_OF[sq1]); cc = int(COL_OF[sq1])
                    rb = BIT_OF[cc]; cb = BIT_OF[cr]
                    s_i32[O32_RO + cr] ^= rb; s_i32[O32_CO + cc] ^= cb
                    s_i32[O32_RD + cr] ^= rb; s_i32[O32_CD + cc] ^= cb
                    h0 ^= ZOBRIST_TABLE[sq1, 1, 0]
                    h1 ^= ZOBRIST_TABLE[sq1, 1, 1]
                    if use_nnue:
                        wc = OW_PSQ_W + (81 + sq1) * NNUE_H1
                        for k in range(NNUE_H1):
                            s_f32[acc_out_off + k] -= w_f32[wc + k]
            elif p1 == KING:
                captured_k = False
                if IS_CASTLE_ZONE[sq1] == 0:
                    if p2 == ATTACKER:
                        captured_k = True
                else:
                    ns = 0
                    for j in range(4):
                        kp = s_i8[int(STEP1_SQ[sq1, j])]
                        if kp == ATTACKER or kp == CASTLE:
                            ns += 1
                    if ns == 4:
                        captured_k = True
                if captured_k:
                    s_i8[O8_CAP_SQ + cap_off + n_caps] = np.int8(sq1)
                    s_i8[O8_CAP_PC + cap_off + n_caps] = KING
                    n_caps += 1
                    s_i8[sq1] = EMPTY
                    king_sq = -1
                    cr = int(ROW_OF[sq1]); cc = int(COL_OF[sq1])
                    s_i32[O32_RO + cr] ^= BIT_OF[cc]; s_i32[O32_CO + cc] ^= BIT_OF[cr]
                    h0 ^= ZOBRIST_TABLE[sq1, 2, 0]
                    h1 ^= ZOBRIST_TABLE[sq1, 2, 1]
                    if use_nnue:
                        wc = OW_PSQ_W + (162 + sq1) * NNUE_H1
                        for k in range(NNUE_H1):
                            s_f32[acc_out_off + k] -= w_f32[wc + k]

    return n_caps, h0, h1, king_sq, n_att, n_def


# --- Restore packed state after a searched move ---
@njit(fastmath=True)
def undo_move_packed(move, ply, n_caps, s_i8, s_i32):
    from_sq = move // 81
    to_sq = move % 81
    moved_piece = s_i8[to_sq]
    s_i8[from_sq] = moved_piece
    s_i8[to_sq] = EMPTY

    fr = int(ROW_OF[from_sq]); fc = int(COL_OF[from_sq])
    tr = int(ROW_OF[to_sq]); tc = int(COL_OF[to_sq])
    frb = BIT_OF[fc]; fcb = BIT_OF[fr]
    trb = BIT_OF[tc]; tcb = BIT_OF[tr]

    s_i32[O32_RO + tr] ^= trb; s_i32[O32_CO + tc] ^= tcb
    s_i32[O32_RO + fr] |= frb; s_i32[O32_CO + fc] |= fcb
    if moved_piece == ATTACKER:
        s_i32[O32_RA + tr] ^= trb; s_i32[O32_CA + tc] ^= tcb
        s_i32[O32_RA + fr] |= frb; s_i32[O32_CA + fc] |= fcb
    elif moved_piece == DEFENDER:
        s_i32[O32_RD + tr] ^= trb; s_i32[O32_CD + tc] ^= tcb
        s_i32[O32_RD + fr] |= frb; s_i32[O32_CD + fc] |= fcb

    cap_off = ply * 4
    for i in range(n_caps):
        csq = int(s_i8[O8_CAP_SQ + cap_off + i])
        cp = s_i8[O8_CAP_PC + cap_off + i]
        s_i8[csq] = cp
        cr = int(ROW_OF[csq]); cc = int(COL_OF[csq])
        rb = BIT_OF[cc]; cb = BIT_OF[cr]
        s_i32[O32_RO + cr] |= rb; s_i32[O32_CO + cc] |= cb
        if cp == ATTACKER:
            s_i32[O32_RA + cr] |= rb; s_i32[O32_CA + cc] |= cb
        elif cp == DEFENDER:
            s_i32[O32_RD + cr] |= rb; s_i32[O32_CD + cc] |= cb


# =============================================================================
# O(1) Bitboard Move Generation, TT-Move Legality & Target-Driven QSearch Gen
# =============================================================================
# --- Validate a cached move against the current board ---
@njit(fastmath=True)
def is_legal_tt_move_packed(mv, is_attacker, s_i8, s_i32):
    if mv < 0:
        return False
    from_sq = mv // 81
    to_sq = mv % 81
    p = s_i8[from_sq]
    if is_attacker:
        if p != ATTACKER:
            return False
    else:
        if p != DEFENDER and p != KING:
            return False
    if s_i8[to_sq] != EMPTY:
        return False
    fr = int(ROW_OF[from_sq]); fc = int(COL_OF[from_sq])
    tr = int(ROW_OF[to_sq]); tc = int(COL_OF[to_sq])
    if fr == tr:
        return (SLIDE_EMPTY_MASK[fc, s_i32[O32_RO + fr]] & BIT_OF[tc]) != 0
    elif fc == tc:
        return (SLIDE_EMPTY_MASK[fr, s_i32[O32_CO + fc]] & BIT_OF[tr]) != 0
    return False


# --- Generate legal sliding moves from packed bitboards ---
@njit(fastmath=True)
def generate_moves_packed(king_sq, is_attacker, mv_off, s_i32, s_i16):
    count = 0
    if is_attacker:
        for r in range(9):
            rm = int(s_i32[O32_RA + r])
            if rm == 0:
                continue
            r_occ = int(s_i32[O32_RO + r])
            r_base = r * 9
            while rm != 0:
                c = int(LSB9[rm]); rm &= rm - 1
                base = (r_base + c) * 81
                em = int(SLIDE_EMPTY_MASK[c, r_occ])
                if r == 4:
                    em &= 495
                while em != 0:
                    tc = int(LSB9[em]); em &= em - 1
                    s_i16[mv_off + count] = np.int16(base + r_base + tc)
                    count += 1
                em = int(SLIDE_EMPTY_MASK[r, int(s_i32[O32_CO + c])])
                if c == 4:
                    em &= 495
                while em != 0:
                    tr = int(LSB9[em]); em &= em - 1
                    s_i16[mv_off + count] = np.int16(base + tr * 9 + c)
                    count += 1
    else:
        if king_sq >= 0:
            kr = int(ROW_OF[king_sq]); kc = int(COL_OF[king_sq])
            base = king_sq * 81
            em = int(SLIDE_EMPTY_MASK[kc, int(s_i32[O32_RO + kr])])
            if kr == 4:
                em &= 495
            while em != 0:
                tc = int(LSB9[em]); em &= em - 1
                s_i16[mv_off + count] = np.int16(base + kr * 9 + tc)
                count += 1
            em = int(SLIDE_EMPTY_MASK[kr, int(s_i32[O32_CO + kc])])
            if kc == 4:
                em &= 495
            while em != 0:
                tr = int(LSB9[em]); em &= em - 1
                s_i16[mv_off + count] = np.int16(base + tr * 9 + kc)
                count += 1
        for r in range(9):
            rm = int(s_i32[O32_RD + r])
            if rm == 0:
                continue
            r_occ = int(s_i32[O32_RO + r])
            r_base = r * 9
            while rm != 0:
                c = int(LSB9[rm]); rm &= rm - 1
                base = (r_base + c) * 81
                em = int(SLIDE_EMPTY_MASK[c, r_occ])
                if r == 4:
                    em &= 495
                while em != 0:
                    tc = int(LSB9[em]); em &= em - 1
                    s_i16[mv_off + count] = np.int16(base + r_base + tc)
                    count += 1
                em = int(SLIDE_EMPTY_MASK[r, int(s_i32[O32_CO + c])])
                if c == 4:
                    em &= 495
                while em != 0:
                    tr = int(LSB9[em]); em &= em - 1
                    s_i16[mv_off + count] = np.int16(base + tr * 9 + c)
                    count += 1
    return count


# --- Check whether an attacker can reach the target square ---
@njit(fastmath=True)
def attacker_can_reach_packed(sq, s_i32):
    r = int(ROW_OF[sq]); c = int(COL_OF[sq])
    if (int(SLIDE_HIT_MASK[c, int(s_i32[O32_RO + r])]) & int(s_i32[O32_RA + r])) != 0:
        return True
    if (int(SLIDE_HIT_MASK[r, int(s_i32[O32_CO + c])]) & int(s_i32[O32_CA + c])) != 0:
        return True
    return False


# --- Select a legal fallback, preferring an immediate win, without search ---
@njit(fastmath=True)
def legal_fallback_packed(n_legal, is_attacker, ksq, natt, ndef,
                          s_i8, s_i16, s_i32, s_f32, w_f32):
    first = int(s_i16[O16_MOVES])
    for i in range(n_legal):
        mv = int(s_i16[O16_MOVES + i])
        caps, _, _, king, attackers, _ = apply_move_packed(
            mv, 0, np.uint64(0), np.uint64(0), ksq, natt, ndef, False,
            s_i8, s_i32, s_f32, w_f32)
        undo_move_packed(mv, 0, caps, s_i8, s_i32)
        if (is_attacker and king == -1) or (not is_attacker and
                ((king >= 0 and IS_EDGE[king] == 1) or attackers < 2)):
            return mv
    return first


# --- Detect immediate king escape or capture tactics ---
@njit(fastmath=True)
def check_king_immediate_status_packed(king_sq, s_i8, s_i32):
    kr = int(ROW_OF[king_sq]); kc = int(COL_OF[king_sq])
    open_lanes = int(EDGE_OPEN_CNT[kc, int(s_i32[O32_RO + kr])]) + int(EDGE_OPEN_CNT[kr, int(s_i32[O32_CO + kc])])

    verified_cap = 0
    if IS_CASTLE_ZONE[king_sq] == 1:
        hostile = 0; empty_sq = -1
        for d in range(4):
            nsq = int(STEP1_SQ[king_sq, d])
            p = s_i8[nsq]
            if p == ATTACKER or p == CASTLE: hostile += 1
            elif p == EMPTY: empty_sq = nsq
        if hostile == 3 and empty_sq != -1 and attacker_can_reach_packed(empty_sq, s_i32):
            verified_cap = 1
    else:
        for d in range(4):
            nsq = int(STEP1_SQ[king_sq, d])
            osq = int(STEP1_SQ[king_sq, (d + 2) & 3])
            if nsq >= 0 and osq >= 0:
                if s_i8[nsq] == ATTACKER and s_i8[osq] == EMPTY:
                    if attacker_can_reach_packed(osq, s_i32):
                        verified_cap = 1
                        break
    return open_lanes, verified_cap


# --- Generate tactical moves for quiescence search ---
@njit(fastmath=True)
def generate_tactical_moves_packed(king_sq, is_attacker, mv_off, sc_off, s_i8, s_i32, s_i16):
    n_t = 0
    if is_attacker:
        if king_sq >= 0:
            if IS_CASTLE_ZONE[king_sq] == 1:
                hostile = 0; esq = -1
                for d in range(4):
                    nsq = int(STEP1_SQ[king_sq, d])
                    p = s_i8[nsq]
                    if p == ATTACKER or p == CASTLE: hostile += 1
                    elif p == EMPTY: esq = nsq
                if hostile == 3 and esq >= 0:
                    s_i32[O32_CAP_TGT + n_t] = esq; n_t += 1
            else:
                for d in range(4):
                    nsq = int(STEP1_SQ[king_sq, d])
                    osq = int(STEP1_SQ[king_sq, (d + 2) & 3])
                    if nsq >= 0 and osq >= 0 and s_i8[nsq] == ATTACKER and s_i8[osq] == EMPTY:
                        s_i32[O32_CAP_TGT + n_t] = osq; n_t += 1
        for r in range(9):
            rm = int(s_i32[O32_RD + r])
            if rm == 0: continue
            r_base = r * 9
            while rm != 0:
                c = int(LSB9[rm]); rm &= rm - 1
                dsq = r_base + c
                for d in range(4):
                    nsq = int(STEP1_SQ[dsq, d])
                    osq = int(STEP1_SQ[dsq, (d + 2) & 3])
                    if nsq >= 0 and osq >= 0 and s_i8[nsq] == EMPTY:
                        op = s_i8[osq]
                        if op == ATTACKER or op == CASTLE or (op == KING and osq == CENTER_SQ):
                            dup = False
                            for k in range(n_t):
                                if s_i32[O32_CAP_TGT + k] == nsq:
                                    dup = True; break
                            if not dup:
                                s_i32[O32_CAP_TGT + n_t] = nsq; n_t += 1
    else:
        for r in range(9):
            rm = int(s_i32[O32_RA + r])
            if rm == 0: continue
            r_base = r * 9
            while rm != 0:
                c = int(LSB9[rm]); rm &= rm - 1
                asq = r_base + c
                for d in range(4):
                    nsq = int(STEP1_SQ[asq, d])
                    osq = int(STEP1_SQ[asq, (d + 2) & 3])
                    if nsq >= 0 and osq >= 0 and s_i8[nsq] == EMPTY:
                        op = s_i8[osq]
                        if op == DEFENDER or op == KING or op == CASTLE:
                            dup = False
                            for k in range(n_t):
                                if s_i32[O32_CAP_TGT + k] == nsq:
                                    dup = True; break
                            if not dup:
                                s_i32[O32_CAP_TGT + n_t] = nsq; n_t += 1

    count = 0
    if not is_attacker and king_sq >= 0:
        kr = int(ROW_OF[king_sq]); kc = int(COL_OF[king_sq])
        ro = int(s_i32[O32_RO + kr]); co = int(s_i32[O32_CO + kc])
        base = king_sq * 81
        if kc > 0 and LEFT_REACH_EDGE[kc, ro] == 1:
            s_i16[mv_off + count] = np.int16(base + kr * 9); s_i32[sc_off + count] = 9500000; count += 1
        if kc < 8 and RIGHT_REACH_EDGE[kc, ro] == 1:
            s_i16[mv_off + count] = np.int16(base + kr * 9 + 8); s_i32[sc_off + count] = 9500000; count += 1
        if kr > 0 and LEFT_REACH_EDGE[kr, co] == 1:
            s_i16[mv_off + count] = np.int16(base + kc); s_i32[sc_off + count] = 9500000; count += 1
        if kr < 8 and RIGHT_REACH_EDGE[kr, co] == 1:
            s_i16[mv_off + count] = np.int16(base + 72 + kc); s_i32[sc_off + count] = 9500000; count += 1

    for ti in range(n_t):
        tsq = int(s_i32[O32_CAP_TGT + ti])
        tr = int(ROW_OF[tsq]); tc = int(COL_OF[tsq])
        hr = int(SLIDE_HIT_MASK[tc, int(s_i32[O32_RO + tr])])
        hc = int(SLIDE_HIT_MASK[tr, int(s_i32[O32_CO + tc])])
        if is_attacker:
            src_r = hr & int(s_i32[O32_RA + tr])
            src_c = hc & int(s_i32[O32_CA + tc])
            base_sc = 9500000 if (king_sq >= 0 and (abs(tr - int(ROW_OF[king_sq])) + abs(tc - int(COL_OF[king_sq])) == 1)) else 120000
        else:
            k_rbit = int(BIT_OF[int(COL_OF[king_sq])]) if (king_sq >= 0 and int(ROW_OF[king_sq]) == tr) else 0
            k_cbit = int(BIT_OF[int(ROW_OF[king_sq])]) if (king_sq >= 0 and int(COL_OF[king_sq]) == tc) else 0
            src_r = hr & (int(s_i32[O32_RD + tr]) | k_rbit)
            src_c = hc & (int(s_i32[O32_CD + tc]) | k_cbit)
            base_sc = 110000

        while src_r != 0:
            fc = int(LSB9[src_r]); src_r &= src_r - 1
            fsq = tr * 9 + fc
            if not is_attacker and fsq == king_sq and IS_EDGE[tsq] == 1:
                continue
            s_i16[mv_off + count] = np.int16(fsq * 81 + tsq)
            s_i32[sc_off + count] = base_sc
            count += 1
        while src_c != 0:
            fr = int(LSB9[src_c]); src_c &= src_c - 1
            fsq = fr * 9 + tc
            if not is_attacker and fsq == king_sq and IS_EDGE[tsq] == 1:
                continue
            s_i16[mv_off + count] = np.int16(fsq * 81 + tsq)
            s_i32[sc_off + count] = base_sc
            count += 1

    return count


# =============================================================================
# O(1) Bitwise 32-Feature Extractor + 4x-Unrolled Branchless AVX2 NNUE Eval
# =============================================================================
@njit(fastmath=True)
def extract_tactical_features_packed(king_sq, n_att, n_def, is_attacker_turn, s_i8, s_i32, s_f32):
    """Write 32 D4-invariant tactical features into the packed feature buffer."""
    kr = int(ROW_OF[king_sq]); kc = int(COL_OF[king_sq])
    ro_k = int(s_i32[O32_RO + kr]); co_k = int(s_i32[O32_CO + kc])

    king_open_lanes = 0; king_semi_1a = 0; king_semi_1d = 0
    king_mob = 0; king_2ply_esc = 0; king_2ply_fork = 0

    lb = int(LEFT_BLOCKERS_CNT[kc, ro_k])
    if lb == 0: king_open_lanes += 1
    elif lb == 1:
        p = s_i8[kr * 9 + int(LEFT_FIRST_BLK[kc, ro_k])]
        if p == ATTACKER: king_semi_1a += 1
        elif p == DEFENDER: king_semi_1d += 1

    rb = int(RIGHT_BLOCKERS_CNT[kc, ro_k])
    if rb == 0: king_open_lanes += 1
    elif rb == 1:
        p = s_i8[kr * 9 + int(RIGHT_FIRST_BLK[kc, ro_k])]
        if p == ATTACKER: king_semi_1a += 1
        elif p == DEFENDER: king_semi_1d += 1

    ub = int(LEFT_BLOCKERS_CNT[kr, co_k])
    if ub == 0: king_open_lanes += 1
    elif ub == 1:
        p = s_i8[int(LEFT_FIRST_BLK[kr, co_k]) * 9 + kc]
        if p == ATTACKER: king_semi_1a += 1
        elif p == DEFENDER: king_semi_1d += 1

    db = int(RIGHT_BLOCKERS_CNT[kr, co_k])
    if db == 0: king_open_lanes += 1
    elif db == 1:
        p = s_i8[int(RIGHT_FIRST_BLK[kr, co_k]) * 9 + kc]
        if p == ATTACKER: king_semi_1a += 1
        elif p == DEFENDER: king_semi_1d += 1

    par_h = int(EDGE_OPEN_CNT[kc, ro_k])
    em_h = int(SLIDE_EMPTY_MASK[kc, ro_k])
    if kr == 4: em_h &= 495
    king_mob += int(POPCNT9[em_h])
    while em_h != 0:
        tc = int(LSB9[em_h]); em_h &= em_h - 1
        lanes_here = par_h + int(EDGE_OPEN_CNT[kr, int(s_i32[O32_CO + tc])])
        if lanes_here >= 1:
            king_2ply_esc += 1
            if lanes_here >= 2:
                king_2ply_fork += 1

    par_v = int(EDGE_OPEN_CNT[kr, co_k])
    em_v = int(SLIDE_EMPTY_MASK[kr, co_k])
    if kc == 4: em_v &= 495
    king_mob += int(POPCNT9[em_v])
    while em_v != 0:
        tr = int(LSB9[em_v]); em_v &= em_v - 1
        lanes_here = par_v + int(EDGE_OPEN_CNT[kc, int(s_i32[O32_RO + tr])])
        if lanes_here >= 1:
            king_2ply_esc += 1
            if lanes_here >= 2:
                king_2ply_fork += 1

    king_in_castle = 1 if king_sq == CENTER_SQ else 0
    king_adj_castle = 1 if (IS_CASTLE_ZONE[king_sq] == 1 and king_sq != CENTER_SQ) else 0
    king_adj_att = 0; king_adj_def = 0; king_adj_hostile = 0; king_reach_sides = 0; king_verified_cap = 0

    if IS_CASTLE_ZONE[king_sq] == 1:
        empty_sq = -1
        for d in range(4):
            nsq = int(STEP1_SQ[king_sq, d])
            p = s_i8[nsq]
            if p == ATTACKER: king_adj_att += 1; king_adj_hostile += 1
            elif p == DEFENDER: king_adj_def += 1
            elif p == CASTLE: king_adj_hostile += 1
            elif p == EMPTY:
                empty_sq = nsq
                if attacker_can_reach_packed(nsq, s_i32):
                    king_reach_sides += 1
        if king_adj_hostile == 3 and empty_sq != -1 and attacker_can_reach_packed(empty_sq, s_i32):
            king_verified_cap = 1
        king_need = 4 - king_adj_hostile
    else:
        for d in range(4):
            nsq = int(STEP1_SQ[king_sq, d])
            if nsq >= 0:
                p = s_i8[nsq]
                if p == ATTACKER: king_adj_att += 1; king_adj_hostile += 1
                elif p == DEFENDER: king_adj_def += 1
                elif p == CASTLE: king_adj_hostile += 1
                elif p == EMPTY and attacker_can_reach_packed(nsq, s_i32):
                    king_reach_sides += 1
        for d in range(4):
            nsq = int(STEP1_SQ[king_sq, d])
            osq = int(STEP1_SQ[king_sq, (d + 2) & 3])
            if nsq >= 0 and osq >= 0 and s_i8[nsq] == ATTACKER and s_i8[osq] == EMPTY:
                if attacker_can_reach_packed(osq, s_i32):
                    king_verified_cap = 1
                    break
        king_need = 1 if king_adj_att >= 1 else 2

    castle_empty = 1 if s_i8[CENTER_SQ] == CASTLE else 0
    king_ring_att = 0; king_ring_def = 0; att_chokes = 0; att_outer = 0
    att_same_quad = 0; def_center = 0; vuln_def = 0; vuln_att = 0

    for r in range(9):
        ra = int(s_i32[O32_RA + r]); rd = int(s_i32[O32_RD + r])
        if ra != 0:
            king_ring_att += int(POPCNT9[ra & int(RING2_ROW_MASK[king_sq, r])])
            att_chokes += int(POPCNT9[ra & int(CHOKE_ROW_MASK[r])])
            att_outer += int(POPCNT9[ra & int(OUTER_ROW_MASK[r])])
            att_same_quad += int(POPCNT9[ra & int(QUAD_ROW_MASK[king_sq, r])])
        if rd != 0:
            king_ring_def += int(POPCNT9[rd & int(RING2_ROW_MASK[king_sq, r])])
            def_center += int(POPCNT9[rd & int(CENTER_ROW_MASK[r])])

        cas_r = 16 if (r == 4 and castle_empty == 1) else 0
        emp_r = (511 ^ int(s_i32[O32_RO + r])) & (511 ^ cas_r)
        if ra & 254:
            k_r = int(BIT_OF[kc]) if r == kr else 0
            ha = rd | k_r | cas_r
            v = (ra & 254) & (((ha << 1) & (emp_r >> 1)) | ((ha >> 1) & (emp_r << 1)))
            vuln_att += int(POPCNT9[v])
        if rd & 254:
            hd = ra | cas_r
            v = (rd & 254) & (((hd << 1) & (emp_r >> 1)) | ((hd >> 1) & (emp_r << 1)))
            vuln_def += int(POPCNT9[v])

    for c in range(9):
        ca = int(s_i32[O32_CA + c]); cd = int(s_i32[O32_CD + c])
        cas_c = 16 if (c == 4 and castle_empty == 1) else 0
        emp_c = (511 ^ int(s_i32[O32_CO + c])) & (511 ^ cas_c)
        if ca & 254:
            k_c = int(BIT_OF[kr]) if c == kc else 0
            ha = cd | k_c | cas_c
            v = (ca & 254) & (((ha << 1) & (emp_c >> 1)) | ((ha >> 1) & (emp_c << 1)))
            vuln_att += int(POPCNT9[v])
        if cd & 254:
            hd = ca | cas_c
            v = (cd & 254) & (((hd << 1) & (emp_c >> 1)) | ((hd >> 1) & (emp_c << 1)))
            vuln_def += int(POPCNT9[v])

    king_rc_att = int(POPCNT9[int(s_i32[O32_RA + kr])]) + int(POPCNT9[int(s_i32[O32_CA + kc])])
    king_rc_def = int(POPCNT9[int(s_i32[O32_RD + kr])]) + int(POPCNT9[int(s_i32[O32_CD + kc])])

    s_f32[OF32_TAC + 0] = np.float32(n_att) / TAC_SCALE[0]
    s_f32[OF32_TAC + 1] = np.float32(n_def) / TAC_SCALE[1]
    s_f32[OF32_TAC + 2] = np.float32(1.0 if n_att == 2 else 0.0)
    s_f32[OF32_TAC + 3] = np.float32(1.0 if n_att == 3 else 0.0)
    s_f32[OF32_TAC + 4] = np.float32(king_open_lanes) / TAC_SCALE[4]
    s_f32[OF32_TAC + 5] = np.float32(king_semi_1a) / TAC_SCALE[5]
    s_f32[OF32_TAC + 6] = np.float32(king_semi_1d) / TAC_SCALE[6]
    s_f32[OF32_TAC + 7] = np.float32(king_2ply_esc) / TAC_SCALE[7]
    s_f32[OF32_TAC + 8] = np.float32(king_2ply_fork) / TAC_SCALE[8]
    s_f32[OF32_TAC + 9] = np.float32(DIST_TO_EDGE[king_sq]) / TAC_SCALE[9]
    s_f32[OF32_TAC + 10] = np.float32(king_mob) / TAC_SCALE[10]
    s_f32[OF32_TAC + 11] = np.float32(king_in_castle)
    s_f32[OF32_TAC + 12] = np.float32(king_adj_castle)
    s_f32[OF32_TAC + 13] = np.float32(king_adj_att) / TAC_SCALE[13]
    s_f32[OF32_TAC + 14] = np.float32(king_adj_def) / TAC_SCALE[14]
    s_f32[OF32_TAC + 15] = np.float32(king_adj_hostile) / TAC_SCALE[15]
    s_f32[OF32_TAC + 16] = np.float32(king_verified_cap)
    s_f32[OF32_TAC + 17] = np.float32(king_reach_sides) / TAC_SCALE[17]
    s_f32[OF32_TAC + 18] = np.float32(king_need) / TAC_SCALE[18]
    s_f32[OF32_TAC + 19] = np.float32(king_ring_att) / TAC_SCALE[19]
    s_f32[OF32_TAC + 20] = np.float32(king_ring_def) / TAC_SCALE[20]
    s_f32[OF32_TAC + 21] = np.float32(att_chokes) / TAC_SCALE[21]
    s_f32[OF32_TAC + 22] = np.float32(att_outer) / TAC_SCALE[22]
    s_f32[OF32_TAC + 23] = np.float32(att_same_quad) / TAC_SCALE[23]
    s_f32[OF32_TAC + 24] = np.float32(king_rc_att) / TAC_SCALE[24]
    s_f32[OF32_TAC + 25] = np.float32(king_rc_def) / TAC_SCALE[25]
    s_f32[OF32_TAC + 26] = np.float32(castle_empty)
    s_f32[OF32_TAC + 27] = np.float32(vuln_def) / TAC_SCALE[27]
    s_f32[OF32_TAC + 28] = np.float32(vuln_att) / TAC_SCALE[28]
    s_f32[OF32_TAC + 29] = np.float32(def_center) / TAC_SCALE[29]
    s_f32[OF32_TAC + 30] = np.float32(n_att + n_def) / np.float32(24.0)
    s_f32[OF32_TAC + 31] = np.float32(1.0 if is_attacker_turn else -1.0)

    return king_open_lanes, king_verified_cap


@njit(fastmath=True)
def evaluate_nnue_packed(king_sq, n_att, n_def, is_attacker_turn, ply, s_i8, s_i32, s_f32, w_f32):
    """Evaluate the position with the packed NNUE network and tactical features."""
    open_lanes, verified_cap = extract_tactical_features_packed(
        king_sq, n_att, n_def, is_attacker_turn, s_i8, s_i32, s_f32
    )
    if not is_attacker_turn and open_lanes >= 1:
        return WIN_SCORE - ply - 1
    if is_attacker_turn and verified_cap == 1:
        return WIN_SCORE - ply - 1

    score = np.float32(0.0)
    for i in range(NUM_TAC):
        score += w_f32[OW_TAC_W + i] * s_f32[OF32_TAC + i]

    if is_attacker_turn and open_lanes >= 2:
        score -= np.float32(2800.0)
    elif not is_attacker_turn and verified_cap == 1:
        score += np.float32(900.0)

    nn_scale = w_f32[OW_NN_SCALE]
    if nn_scale > np.float32(0.0):
        # Pre-activate SCReLU(acc[ply]) ONCE into s_f32[0:64] (tac is already at s_f32[64:96]!)
        acc_off = OF32_ACC + ply * NNUE_H1
        for j in range(NNUE_H1):
            v = s_f32[acc_off + j]
            if v <= np.float32(0.0):
                s_f32[j] = np.float32(0.0)
            elif v >= np.float32(1.0):
                s_f32[j] = np.float32(1.0)
            else:
                s_f32[j] = v * v

        # Compile-time-constant 4x-unrolled AVX2 King-Rule 2-Bucket Head (0: outside 2-side, 1: castle-zone 4-side)
        if IS_CASTLE_ZONE[king_sq] == 0:
            out = w_f32[OW_FC2_B]
            for i in range(0, NNUE_H2, 4):
                s0 = w_f32[OW_FC1_B + i]
                s1 = w_f32[OW_FC1_B + i + 1]
                s2 = w_f32[OW_FC1_B + i + 2]
                s3 = w_f32[OW_FC1_B + i + 3]
                r0 = OW_FC1_W + i * 96
                r1 = r0 + 96
                r2 = r1 + 96
                r3 = r2 + 96
                for j in range(96):
                    xv = s_f32[j]
                    s0 += w_f32[r0 + j] * xv
                    s1 += w_f32[r1 + j] * xv
                    s2 += w_f32[r2 + j] * xv
                    s3 += w_f32[r3 + j] * xv
                if s0 > np.float32(0.0):
                    out += w_f32[OW_FC2_W + i] if s0 >= np.float32(1.0) else w_f32[OW_FC2_W + i] * s0 * s0
                if s1 > np.float32(0.0):
                    out += w_f32[OW_FC2_W + i + 1] if s1 >= np.float32(1.0) else w_f32[OW_FC2_W + i + 1] * s1 * s1
                if s2 > np.float32(0.0):
                    out += w_f32[OW_FC2_W + i + 2] if s2 >= np.float32(1.0) else w_f32[OW_FC2_W + i + 2] * s2 * s2
                if s3 > np.float32(0.0):
                    out += w_f32[OW_FC2_W + i + 3] if s3 >= np.float32(1.0) else w_f32[OW_FC2_W + i + 3] * s3 * s3
        else:
            out = w_f32[OW_FC2_B + 1]
            for i in range(0, NNUE_H2, 4):
                s0 = w_f32[OW_FC1_B + 32 + i]
                s1 = w_f32[OW_FC1_B + 32 + i + 1]
                s2 = w_f32[OW_FC1_B + 32 + i + 2]
                s3 = w_f32[OW_FC1_B + 32 + i + 3]
                r0 = OW_FC1_W + 3072 + i * 96
                r1 = r0 + 96
                r2 = r1 + 96
                r3 = r2 + 96
                for j in range(96):
                    xv = s_f32[j]
                    s0 += w_f32[r0 + j] * xv
                    s1 += w_f32[r1 + j] * xv
                    s2 += w_f32[r2 + j] * xv
                    s3 += w_f32[r3 + j] * xv
                if s0 > np.float32(0.0):
                    out += w_f32[OW_FC2_W + 32 + i] if s0 >= np.float32(1.0) else w_f32[OW_FC2_W + 32 + i] * s0 * s0
                if s1 > np.float32(0.0):
                    out += w_f32[OW_FC2_W + 32 + i + 1] if s1 >= np.float32(1.0) else w_f32[OW_FC2_W + 32 + i + 1] * s1 * s1
                if s2 > np.float32(0.0):
                    out += w_f32[OW_FC2_W + 32 + i + 2] if s2 >= np.float32(1.0) else w_f32[OW_FC2_W + 32 + i + 2] * s2 * s2
                if s3 > np.float32(0.0):
                    out += w_f32[OW_FC2_W + 32 + i + 3] if s3 >= np.float32(1.0) else w_f32[OW_FC2_W + 32 + i + 3] * s3 * s3

        score += nn_scale * np.tanh(out)

    int_score = int(score)
    if int_score > MATE_BOUND - 100:
        int_score = MATE_BOUND - 100
    elif int_score < -(MATE_BOUND - 100):
        int_score = -(MATE_BOUND - 100)
    return int_score if is_attacker_turn else -int_score


# =============================================================================
# Ultra-Fast O(1)-Per-Move Scorer (Precomputed Capture Map + Flat Move History)
# =============================================================================
# --- Rank moves using captures, cached moves and search history ---
@njit(fastmath=True)
def score_moves_packed(
    king_sq, open_lanes, mv_off, sc_off, n_moves, is_attacker,
    tt_move, killer1, killer2, counter_move, s_i8, s_i16, s_i32,
):
    hist_base = O32_HIST_TBL if is_attacker else (O32_HIST_TBL + 6561)
    kr = int(ROW_OF[king_sq]); kc = int(COL_OF[king_sq])

    for sq in range(81):
        s_i32[O32_CAP_MAP + sq] = 0

    if is_attacker:
        if king_sq >= 0:
            if IS_CASTLE_ZONE[king_sq] == 1:
                hostile = 0; esq = -1
                for d in range(4):
                    nsq = int(STEP1_SQ[king_sq, d])
                    p = s_i8[nsq]
                    if p == ATTACKER or p == CASTLE: hostile += 1
                    elif p == EMPTY: esq = nsq; s_i32[O32_CAP_MAP + nsq] = 85000
                if hostile == 3 and esq >= 0:
                    s_i32[O32_CAP_MAP + esq] = 9500000
            else:
                for d in range(4):
                    nsq = int(STEP1_SQ[king_sq, d])
                    osq = int(STEP1_SQ[king_sq, (d + 2) & 3])
                    if nsq >= 0 and s_i8[nsq] == EMPTY:
                        if osq >= 0 and s_i8[osq] == ATTACKER:
                            s_i32[O32_CAP_MAP + nsq] = 9500000
                        elif s_i32[O32_CAP_MAP + nsq] == 0:
                            s_i32[O32_CAP_MAP + nsq] = 85000
        for r in range(9):
            rm = int(s_i32[O32_RD + r])
            if rm == 0: continue
            r_base = r * 9
            while rm != 0:
                c = int(LSB9[rm]); rm &= rm - 1
                dsq = r_base + c
                for d in range(4):
                    nsq = int(STEP1_SQ[dsq, d])
                    osq = int(STEP1_SQ[dsq, (d + 2) & 3])
                    if nsq >= 0 and osq >= 0 and s_i8[nsq] == EMPTY:
                        op = s_i8[osq]
                        if op == ATTACKER or op == CASTLE or (op == KING and osq == CENTER_SQ):
                            if s_i32[O32_CAP_MAP + nsq] < 9500000:
                                s_i32[O32_CAP_MAP + nsq] += 120000
    else:
        for r in range(9):
            rm = int(s_i32[O32_RA + r])
            if rm == 0: continue
            r_base = r * 9
            while rm != 0:
                c = int(LSB9[rm]); rm &= rm - 1
                asq = r_base + c
                for d in range(4):
                    nsq = int(STEP1_SQ[asq, d])
                    osq = int(STEP1_SQ[asq, (d + 2) & 3])
                    if nsq >= 0 and osq >= 0 and s_i8[nsq] == EMPTY:
                        op = s_i8[osq]
                        if op == DEFENDER or op == KING or op == CASTLE:
                            s_i32[O32_CAP_MAP + nsq] += 110000

    for i in range(n_moves):
        mv = int(s_i16[mv_off + i])
        if mv == tt_move:
            s_i32[sc_off + i] = 10000000
            continue
        from_sq = mv // 81
        to_sq = mv % 81
        piece = s_i8[from_sq]
        if piece == KING and IS_EDGE[to_sq] == 1:
            s_i32[sc_off + i] = 9500000
            continue
        sc = int(s_i32[O32_CAP_MAP + to_sq])
        if is_attacker and open_lanes > 0 and (int(ROW_OF[to_sq]) == kr or int(COL_OF[to_sq]) == kc):
            sc += 55000
        if sc == 0:
            if mv == killer1:
                sc = 30000
            elif mv == killer2:
                sc = 25000
            elif mv == counter_move:
                sc = 22000
            else:
                sc = int(s_i32[hist_base + mv])
                if piece == KING:
                    sc += (4 - int(DIST_TO_EDGE[to_sq])) * 180
                elif is_attacker and IS_DIAMOND_CHOKE[to_sq] == 1:
                    sc += 120
                if sc > 21500:
                    sc = 21500
        s_i32[sc_off + i] = sc


# --- Select the highest-scored remaining move ---
@njit(fastmath=True)
def pick_next_move_packed(mv_off, sc_off, start_idx, n_moves, s_i16, s_i32):
    best_i = start_idx
    best_s = s_i32[sc_off + start_idx]
    for i in range(start_idx + 1, n_moves):
        si = s_i32[sc_off + i]
        if si > best_s:
            best_s = si
            best_i = i
    if best_i != start_idx:
        tmp_m = s_i16[mv_off + start_idx]
        s_i16[mv_off + start_idx] = s_i16[mv_off + best_i]
        s_i16[mv_off + best_i] = tmp_m
        tmp_s = s_i32[sc_off + start_idx]
        s_i32[sc_off + start_idx] = s_i32[sc_off + best_i]
        s_i32[sc_off + best_i] = tmp_s


# --- Check repetition against the packed position history ---
@njit(fastmath=True)
def is_repeated_packed(h, n_hist, ply, s_u64):
    for i in range(n_hist):
        if s_u64[O64_HIST + i] == h:
            return True
    for i in range(ply):
        if s_u64[O64_PATH + i] == h:
            return True
    return False


# =============================================================================
# Zero-NRT 6-Packed-Array Staged-TT PVS + Target-Driven Bitboard QSearch
# =============================================================================
# --- Test whether the side to move has a legal move ---
@njit(fastmath=True)
def has_any_legal_move_packed(king_sq, is_attacker, s_i32):
    if is_attacker:
        for r in range(9):
            rm = int(s_i32[O32_RA + r])
            if rm == 0:
                continue
            r_occ = int(s_i32[O32_RO + r])
            while rm != 0:
                c = int(LSB9[rm]); rm &= rm - 1
                em = int(SLIDE_EMPTY_MASK[c, r_occ])
                if r == 4:
                    em &= 495
                if em != 0:
                    return True
                em = int(SLIDE_EMPTY_MASK[r, int(s_i32[O32_CO + c])])
                if c == 4:
                    em &= 495
                if em != 0:
                    return True
    else:
        if king_sq >= 0:
            kr = int(ROW_OF[king_sq]); kc = int(COL_OF[king_sq])
            em = int(SLIDE_EMPTY_MASK[kc, int(s_i32[O32_RO + kr])])
            if kr == 4:
                em &= 495
            if em != 0:
                return True
            em = int(SLIDE_EMPTY_MASK[kr, int(s_i32[O32_CO + kc])])
            if kc == 4:
                em &= 495
            if em != 0:
                return True
        for r in range(9):
            rm = int(s_i32[O32_RD + r])
            if rm == 0:
                continue
            r_occ = int(s_i32[O32_RO + r])
            while rm != 0:
                c = int(LSB9[rm]); rm &= rm - 1
                em = int(SLIDE_EMPTY_MASK[c, r_occ])
                if r == 4:
                    em &= 495
                if em != 0:
                    return True
                em = int(SLIDE_EMPTY_MASK[r, int(s_i32[O32_CO + c])])
                if c == 4:
                    em &= 495
                if em != 0:
                    return True
    return False


# --- Resolve tactical continuations before evaluating a search leaf ---
@njit(fastmath=True)
def quiescence_packed(
    h0, h1, king_sq, n_att, n_def,
    alpha, beta, is_attacker, ply, qdepth,
    use_nnue, max_nodes, deadline,
    s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
):
    nc = s_u64[O64_NODES] + np.uint64(1)
    s_u64[O64_NODES] = nc
    if (nc & np.uint64(1023)) == np.uint64(0):
        if (max_nodes > 0 and int(nc) >= max_nodes) or (deadline > 0.0 and get_wall_time() >= deadline):
            s_i8[O8_ABORT] = np.int8(1)
            return 0

    if king_sq == -1:
        val = WIN_SCORE - ply
        return val if is_attacker else -val
    if IS_EDGE[king_sq] == 1 or n_att < 2:
        val = -(WIN_SCORE - ply)
        return val if is_attacker else -val
    if not has_any_legal_move_packed(king_sq, is_attacker, s_i32):
        return DRAW_SCORE

    stand_pat = evaluate_nnue_packed(king_sq, n_att, n_def, is_attacker, ply, s_i8, s_i32, s_f32, w_f32)
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat

    if qdepth <= 0 or ply >= MAX_PLY - 2:
        return alpha

    mv_off = O16_MOVES + ply * MAX_MOVES
    sc_off = O32_SCORES + ply * MAX_MOVES
    n_moves = generate_tactical_moves_packed(king_sq, is_attacker, mv_off, sc_off, s_i8, s_i32, s_i16)
    if n_moves == 0:
        return alpha

    for i in range(n_moves):
        pick_next_move_packed(mv_off, sc_off, i, n_moves, s_i16, s_i32)
        mv = int(s_i16[mv_off + i])
        piece = s_i8[mv // 81]
        to_sq = mv % 81

        n_caps, nh0, nh1, nksq, natt, ndef = apply_move_packed(
            mv, ply, h0, h1, king_sq, n_att, n_def, use_nnue, s_i8, s_i32, s_f32, w_f32
        )
        if n_caps == 0 and not (piece == KING and IS_EDGE[to_sq] == 1):
            undo_move_packed(mv, ply, n_caps, s_i8, s_i32)
            continue

        sc = -quiescence_packed(
            nh0, nh1, nksq, natt, ndef,
            -beta, -alpha, not is_attacker, ply + 1, qdepth - 1,
            use_nnue, max_nodes, deadline,
            s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
        )
        undo_move_packed(mv, ply, n_caps, s_i8, s_i32)

        if s_i8[O8_ABORT] != 0:
            return 0
        if sc >= beta:
            return beta
        if sc > alpha:
            alpha = sc

    return alpha


# --- Hash the repetition history into a search-context signature ---
@njit(fastmath=True)
def _hash_hist_sig(n_hist, s_u64):
    if n_hist <= 0:
        return np.uint64(0)
    sig = np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(n_hist)
    for i in range(n_hist):
        h = s_u64[O64_HIST + i]
        sig ^= (h + np.uint64(0x9E3779B97F4A7C15) + (sig << np.uint64(6)) + (sig >> np.uint64(2)))
    return sig


# --- Update the transposition-table context for a new history entry ---
@njit(fastmath=True, inline="always")
def _tt_context_push(sig, h):
    return sig ^ (h + np.uint64(0x9E3779B97F4A7C15) + (sig << np.uint64(6)) + (sig >> np.uint64(2)))


# --- Combine board and path context for cached search scores ---
@njit(fastmath=True)
def _tt_path_context(ply, contempt, s_u64):
    # Keep the base board/history key for move ordering. Scores additionally
    # require the entire ancestor sequence (including null moves) and contempt.
    # Including pre-capture ancestors is conservative and avoids caller state or
    # signature changes, including direct Mate Guard calls at nonzero ply.
    sig = np.uint64(0xD1B54A32D192ED03) ^ np.uint64(contempt + 1000000)
    for i in range(ply):
        h = s_u64[O64_PATH + i]
        sig = _tt_context_push(sig, h)
    return sig


# --- Run principal variation search with repetition-aware context ---
@njit(fastmath=True)
def pvs_search_packed(
    h0, h1, king_sq, n_att, n_def,
    depth, alpha, beta, is_attacker, ply, contempt,
    ext_left, prev_move, n_hist, use_nnue, max_nodes, deadline,
    s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
):
    # Public API also supports direct calls with caller-supplied ancestors.
    context = _tt_path_context(ply, contempt, s_u64)
    return _pvs_search_context(
        h0, h1, king_sq, n_att, n_def, depth, alpha, beta, is_attacker, ply, contempt,
        ext_left, prev_move, n_hist, use_nnue, max_nodes, deadline, context,
        s_i8, s_i16, s_i32, s_u64, s_f32, w_f32)


# --- Search one position with pruning and contextual transposition scores ---
@njit(fastmath=True)
def _pvs_search_context(
    h0, h1, king_sq, n_att, n_def,
    depth, alpha, beta, is_attacker, ply, contempt,
    ext_left, prev_move, n_hist, use_nnue, max_nodes, deadline, tt_context,
    s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
):
    s_i8[O8_REP_TAINT + ply] = np.int8(0)
    nc = s_u64[O64_NODES] + np.uint64(1)
    s_u64[O64_NODES] = nc
    if (nc & np.uint64(1023)) == np.uint64(0):
        if (max_nodes > 0 and int(nc) >= max_nodes) or (deadline > 0.0 and get_wall_time() >= deadline):
            s_i8[O8_ABORT] = np.int8(1)
            return 0

    if king_sq == -1:
        val = WIN_SCORE - ply
        return val if is_attacker else -val
    if IS_EDGE[king_sq] == 1 or n_att < 2:
        val = -(WIN_SCORE - ply)
        return val if is_attacker else -val

    cur_hash = h0 if is_attacker else h1
    if ply > 0 and is_repeated_packed(cur_hash, n_hist, ply, s_u64):
        s_i8[O8_REP_TAINT + ply] = np.int8(1)
        # Official second-occurrence termination is an exact draw. Keep that
        # value independent of heuristic contempt, including Mate Guard probes.
        return DRAW_SCORE

    if not has_any_legal_move_packed(king_sq, is_attacker, s_i32):
        return DRAW_SCORE

    s_u64[O64_PATH + ply] = cur_hash

    if depth <= 0 or ply >= MAX_PLY - 2:
        return quiescence_packed(
            h0, h1, king_sq, n_att, n_def,
            alpha, beta, is_attacker, ply, 5,
            use_nnue, max_nodes, deadline,
            s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
        )

    is_pv = (beta - alpha) > 1
    alpha_orig = alpha

    tt_key = cur_hash ^ _hash_hist_sig(n_hist, s_u64)
    child_context = _tt_context_push(tt_context, cur_hash)
    tt_idx = int(tt_key & np.uint64(TT_MASK))
    best_tt_move = -1
    if s_u64[O64_TT_KEY + tt_idx] == tt_key and s_i8[O8_TT_FLAG + tt_idx] != TT_EMPTY:
        best_tt_move = int(s_i16[O16_TT_MOVE + tt_idx])
        if (s_u64[O64_TT_CONTEXT + tt_idx] == tt_context
                and int(s_i8[O8_TT_DEPTH + tt_idx]) >= depth and ply > 0 and not is_pv):
            sc = int(s_i32[O32_TT_SCORE + tt_idx])
            if sc > MATE_BOUND:
                sc -= ply
            elif sc < -MATE_BOUND:
                sc += ply
            flag = s_i8[O8_TT_FLAG + tt_idx]
            if flag == TT_EXACT:
                return sc
            elif flag == TT_LOWER:
                if sc > alpha:
                    alpha = sc
            elif flag == TT_UPPER:
                if sc < beta:
                    beta = sc
            if alpha >= beta:
                return sc

    if best_tt_move < 0 and depth >= 4:
        depth -= 1
    open_lanes, verified_cap = check_king_immediate_status_packed(king_sq, s_i8, s_i32)
    if not is_attacker and open_lanes >= 1:
        return WIN_SCORE - ply - 1
    if is_attacker and verified_cap == 1:
        return WIN_SCORE - ply - 1

    in_threat = (is_attacker and open_lanes >= 1) or (not is_attacker and verified_cap == 1)
    if in_threat and ext_left > 0:
        depth += 1
        ext_left -= 1

    can_futile = False
    improving = False
    if not is_pv and not in_threat and open_lanes == 0 and verified_cap == 0 and abs(beta) < MATE_BOUND:
        static_eval = evaluate_nnue_packed(king_sq, n_att, n_def, is_attacker, ply, s_i8, s_i32, s_f32, w_f32)
        s_i32[O32_EVAL_ST + ply] = np.int32(static_eval)
        if ply >= 2:
            prev_ev = int(s_i32[O32_EVAL_ST + ply - 2])
            if prev_ev > -INF + 1000 and static_eval > prev_ev:
                improving = True
        if depth >= 3 and ply > 0 and prev_move != -2 and n_att >= 6 and n_def >= 3 and static_eval >= beta:
            a_in = OF32_ACC + ply * NNUE_H1
            a_out = a_in + NNUE_H1
            if use_nnue:
                for k in range(NNUE_H1):
                    s_f32[a_out + k] = s_f32[a_in + k]
            nmp_sc = -_pvs_search_context(
                h0, h1, king_sq, n_att, n_def,
                depth - 3, -beta, -beta + 1, not is_attacker, ply + 1, contempt,
                ext_left, -2, n_hist, use_nnue, max_nodes, deadline, child_context,
                s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
            )
            if s_i8[O8_ABORT] != 0:
                return 0
            nmp_tainted = (s_i8[O8_REP_TAINT + ply + 1] != 0)
            if nmp_tainted:
                s_i8[O8_REP_TAINT + ply] = np.int8(1)
            if nmp_sc >= beta and nmp_sc < MATE_BOUND:
                if depth < 5:
                    return nmp_sc
                sv_k0 = s_i16[O16_KILLERS + ply * 2]
                sv_k1 = s_i16[O16_KILLERS + ply * 2 + 1]
                v_sc = _pvs_search_context(
                    h0, h1, king_sq, n_att, n_def,
                    depth - 3, beta - 1, beta, is_attacker, ply, contempt,
                    ext_left, -2, n_hist, use_nnue, max_nodes, deadline, tt_context,
                    s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
                )
                s_i16[O16_KILLERS + ply * 2] = sv_k0
                s_i16[O16_KILLERS + ply * 2 + 1] = sv_k1
                if nmp_tainted or s_i8[O8_REP_TAINT + ply] != 0:
                    s_i8[O8_REP_TAINT + ply] = np.int8(1)
                if s_i8[O8_ABORT] != 0:
                    return 0
                if v_sc >= beta:
                    return nmp_sc
        if depth <= 2:
            rfp_m = 430 * depth if improving else 500 * depth
            if static_eval - rfp_m >= beta:
                return static_eval
            if depth == 1 and static_eval + 500 <= alpha:
                qsc = quiescence_packed(h0, h1, king_sq, n_att, n_def, alpha, beta, is_attacker, ply, 5, use_nnue, max_nodes, deadline, s_i8, s_i16, s_i32, s_u64, s_f32, w_f32)
                if s_i8[O8_ABORT] != 0:
                    return 0
                if qsc <= alpha:
                    return qsc
            fut_m = 450 * depth if improving else 340 * depth
            if static_eval + fut_m <= alpha:
                can_futile = True
    else:
        s_i32[O32_EVAL_ST + ply] = np.int32(-INF)

    best_score = -INF
    best_move = -1
    hist_base = O32_HIST_TBL if is_attacker else (O32_HIST_TBL + 6561)
    k_off = O16_KILLERS + ply * 2
    rep_tainted = (s_i8[O8_REP_TAINT + ply] != 0)
    tried_tt = False

    # STAGE 1: Try legal TT move FIRST before generate_moves & score_moves!
    if best_tt_move >= 0 and is_legal_tt_move_packed(best_tt_move, is_attacker, s_i8, s_i32):
        tried_tt = True
        n_caps, nh0, nh1, nksq, natt, ndef = apply_move_packed(
            best_tt_move, ply, h0, h1, king_sq, n_att, n_def, use_nnue, s_i8, s_i32, s_f32, w_f32
        )
        sc = -_pvs_search_context(
            nh0, nh1, nksq, natt, ndef,
            depth - 1, -beta, -alpha, not is_attacker, ply + 1, contempt,
            ext_left, best_tt_move, n_hist, use_nnue, max_nodes, deadline, child_context,
            s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
        )
        undo_move_packed(best_tt_move, ply, n_caps, s_i8, s_i32)
        if s_i8[O8_ABORT] != 0:
            return 0
        if s_i8[O8_REP_TAINT + ply + 1] != 0:
            rep_tainted = True
        best_score = sc
        best_move = best_tt_move
        if sc > alpha:
            alpha = sc
            if alpha >= beta:
                if n_caps == 0:
                    if int(s_i16[k_off]) != best_tt_move:
                        s_i16[k_off + 1] = s_i16[k_off]
                        s_i16[k_off] = np.int16(best_tt_move)
                    if prev_move >= 0:
                        s_i16[O16_CM + prev_move] = np.int16(best_tt_move)
                    hv = int(s_i32[hist_base + best_tt_move]) + depth * depth
                    s_i32[hist_base + best_tt_move] = 19000 if hv > 19000 else hv
                if rep_tainted:
                    s_i8[O8_REP_TAINT + ply] = np.int8(1)
                elif s_i8[O8_TT_FLAG + tt_idx] == TT_EMPTY or s_u64[O64_TT_KEY + tt_idx] == tt_key or int(s_i8[O8_TT_DEPTH + tt_idx]) <= depth:
                    store_sc = best_score
                    if store_sc > MATE_BOUND: store_sc += ply
                    elif store_sc < -MATE_BOUND: store_sc -= ply
                    s_u64[O64_TT_KEY + tt_idx] = tt_key
                    s_u64[O64_TT_CONTEXT + tt_idx] = tt_context
                    s_i32[O32_TT_SCORE + tt_idx] = np.int32(store_sc)
                    s_i8[O8_TT_DEPTH + tt_idx] = np.int8(depth)
                    s_i8[O8_TT_FLAG + tt_idx] = TT_LOWER
                    s_i16[O16_TT_MOVE + tt_idx] = np.int16(best_tt_move)
                return best_score

    # STAGE 2: Generate & score remaining moves
    mv_off = O16_MOVES + ply * MAX_MOVES
    n_moves = generate_moves_packed(king_sq, is_attacker, mv_off, s_i32, s_i16)
    if n_moves == 0:
        return DRAW_SCORE

    sc_off = O32_SCORES + ply * MAX_MOVES
    cm = int(s_i16[O16_CM + prev_move]) if prev_move >= 0 else -1
    score_moves_packed(
        king_sq, open_lanes, mv_off, sc_off, n_moves, is_attacker,
        best_tt_move, int(s_i16[k_off]), int(s_i16[k_off + 1]), cm,
        s_i8, s_i16, s_i32,
    )

    if best_move == -1:
        best_move = int(s_i16[mv_off])

    searched_idx = 1 if tried_tt else 0
    for i in range(n_moves):
        pick_next_move_packed(mv_off, sc_off, i, n_moves, s_i16, s_i32)
        mv = int(s_i16[mv_off + i])
        if tried_tt and mv == best_tt_move:
            continue
        mv_sc = int(s_i32[sc_off + i])
        moved_p = s_i8[mv // 81]
        if can_futile and searched_idx >= 3 and moved_p != KING and mv_sc < 22000:
            continue
        if not is_pv and not in_threat and depth <= 2 and searched_idx >= (8 + 6 * depth) and moved_p != KING and mv_sc < 22000:
            continue

        n_caps, nh0, nh1, nksq, natt, ndef = apply_move_packed(
            mv, ply, h0, h1, king_sq, n_att, n_def, use_nnue, s_i8, s_i32, s_f32, w_f32
        )

        if searched_idx == 0:
            sc = -_pvs_search_context(
                nh0, nh1, nksq, natt, ndef,
                depth - 1, -beta, -alpha, not is_attacker, ply + 1, contempt,
                ext_left, mv, n_hist, use_nnue, max_nodes, deadline, child_context,
                s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
            )
            if s_i8[O8_REP_TAINT + ply + 1] != 0:
                rep_tainted = True
        else:
            reduction = 0
            if depth >= 3 and searched_idx >= 3 and n_caps == 0 and moved_p != KING and mv_sc < 22000 and not in_threat:
                d_cl = depth if depth < MAX_PLY else MAX_PLY - 1
                m_cl = searched_idx if searched_idx < MAX_MOVES else MAX_MOVES - 1
                reduction = int(LMR_TABLE[d_cl, m_cl])
                if is_pv and reduction > 0:
                    reduction -= 1
                if mv_sc > 4500 and reduction > 0:
                    reduction -= 1
                elif not is_pv and mv_sc < 60 and depth >= 4:
                    reduction += 1
                if not is_pv and not improving and depth >= 4 and searched_idx >= 5:
                    reduction += 1
                if reduction > depth - 2:
                    reduction = depth - 2
                if reduction < 0:
                    reduction = 0
            sc = -_pvs_search_context(
                nh0, nh1, nksq, natt, ndef,
                depth - 1 - reduction, -alpha - 1, -alpha, not is_attacker, ply + 1, contempt,
                ext_left, mv, n_hist, use_nnue, max_nodes, deadline, child_context,
                s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
            )
            if s_i8[O8_REP_TAINT + ply + 1] != 0:
                rep_tainted = True
            if sc > alpha and reduction > 0 and s_i8[O8_ABORT] == 0:
                sc = -_pvs_search_context(
                    nh0, nh1, nksq, natt, ndef,
                    depth - 1, -alpha - 1, -alpha, not is_attacker, ply + 1, contempt,
                    ext_left, mv, n_hist, use_nnue, max_nodes, deadline, child_context,
                    s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
                )
                if s_i8[O8_REP_TAINT + ply + 1] != 0:
                    rep_tainted = True
            if sc > alpha and sc < beta and s_i8[O8_ABORT] == 0:
                sc = -_pvs_search_context(
                    nh0, nh1, nksq, natt, ndef,
                    depth - 1, -beta, -alpha, not is_attacker, ply + 1, contempt,
                    ext_left, mv, n_hist, use_nnue, max_nodes, deadline, child_context,
                    s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
                )
                if s_i8[O8_REP_TAINT + ply + 1] != 0:
                    rep_tainted = True

        undo_move_packed(mv, ply, n_caps, s_i8, s_i32)
        searched_idx += 1

        if s_i8[O8_ABORT] != 0:
            return 0
        if sc > best_score:
            best_score = sc
            best_move = mv
            if sc > alpha:
                alpha = sc
                if alpha >= beta:
                    if n_caps == 0:
                        if int(s_i16[k_off]) != mv:
                            s_i16[k_off + 1] = s_i16[k_off]
                            s_i16[k_off] = np.int16(mv)
                        if prev_move >= 0:
                            s_i16[O16_CM + prev_move] = np.int16(mv)
                        bonus = depth * depth
                        hv = int(s_i32[hist_base + mv]) + bonus
                        s_i32[hist_base + mv] = 19000 if hv > 19000 else hv
                        malus = bonus >> 1
                        for qi in range(i):
                            if s_i32[sc_off + qi] < 22000:
                                qm = int(s_i16[mv_off + qi])
                                qv = int(s_i32[hist_base + qm]) - malus
                                s_i32[hist_base + qm] = qv if qv > 0 else 0
                    break

    if s_i8[O8_ABORT] == 0:
        if best_score <= alpha_orig:
            flag = TT_UPPER
        elif best_score >= beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT

        if rep_tainted:
            s_i8[O8_REP_TAINT + ply] = np.int8(1)
        else:
            if s_i8[O8_TT_FLAG + tt_idx] == TT_EMPTY or s_u64[O64_TT_KEY + tt_idx] == tt_key or int(s_i8[O8_TT_DEPTH + tt_idx]) <= depth:
                store_sc = best_score
                if store_sc > MATE_BOUND: store_sc += ply
                elif store_sc < -MATE_BOUND: store_sc -= ply
                s_u64[O64_TT_KEY + tt_idx] = tt_key
                s_u64[O64_TT_CONTEXT + tt_idx] = tt_context
                s_i32[O32_TT_SCORE + tt_idx] = np.int32(store_sc)
                s_i8[O8_TT_DEPTH + tt_idx] = np.int8(depth)
                s_i8[O8_TT_FLAG + tt_idx] = flag
                s_i16[O16_TT_MOVE + tt_idx] = np.int16(best_move)

    return best_score


# --- Search the root with iterative deepening and time or node limits ---
@njit(fastmath=True)
def search_root_packed(
    depth, alpha, beta, is_attacker, contempt, n_hist, use_nnue, max_nodes, deadline,
    s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
):
    h0, h1, king_sq, n_att, n_def = init_bb_packed(s_i8, s_i32, s_f32, w_f32)
    mv_off = O16_MOVES
    sc_off = O32_SCORES
    n_moves = generate_moves_packed(king_sq, is_attacker, mv_off, s_i32, s_i16)
    if n_moves == 0:
        return np.int16(-1), DRAW_SCORE, 0, 0
    if n_moves == 1:
        return s_i16[mv_off], 0, 1, 0

    cur_hash = h0 if is_attacker else h1
    open_lanes, _ = check_king_immediate_status_packed(king_sq, s_i8, s_i32)
    tt_key = cur_hash ^ _hash_hist_sig(n_hist, s_u64)
    tt_context = _tt_path_context(0, contempt, s_u64)
    tt_idx = int(tt_key & np.uint64(TT_MASK))
    best_tt_move = int(s_i16[O16_TT_MOVE + tt_idx]) if (s_u64[O64_TT_KEY + tt_idx] == tt_key and s_i8[O8_TT_FLAG + tt_idx] != TT_EMPTY) else -1

    score_moves_packed(
        king_sq, open_lanes, mv_off, sc_off, n_moves, is_attacker,
        best_tt_move, int(s_i16[O16_KILLERS]), int(s_i16[O16_KILLERS + 1]), -1,
        s_i8, s_i16, s_i32,
    )

    s_u64[O64_PATH] = cur_hash
    for _ep in range(MAX_PLY):
        s_i32[O32_EVAL_ST + _ep] = np.int32(-INF)
    s_u64[O64_NODES] = np.uint64(0)
    s_i8[O8_ABORT] = np.int8(0)

    alpha_orig = alpha
    for si in range(n_moves):
        pick_next_move_packed(mv_off, sc_off, si, n_moves, s_i16, s_i32)
    use_asp = (depth >= 4 and s_u64[O64_TT_KEY + tt_idx] == tt_key
               and s_u64[O64_TT_CONTEXT + tt_idx] == tt_context
               and s_i8[O8_TT_FLAG + tt_idx] == TT_EXACT)
    asp_center = int(s_i32[O32_TT_SCORE + tt_idx]) if use_asp else 0
    if abs(asp_center) >= MATE_BOUND - 500:
        use_asp = False
    asp_delta = 300 if use_asp else INF
    a_lo = asp_center - asp_delta if use_asp else alpha
    a_hi = asp_center + asp_delta if use_asp else beta
    if a_lo < -INF: a_lo = -INF
    if a_hi > INF: a_hi = INF
    best_score = -INF
    best_move = int(s_i16[mv_off])
    root_tainted = False
    while True:
        cur_a = a_lo
        cur_b = a_hi
        best_score = -INF
        best_idx = 0
        root_tainted = False
        for i in range(n_moves):
            mv = int(s_i16[mv_off + i])
            n_caps, nh0, nh1, nksq, natt, ndef = apply_move_packed(
                mv, 0, h0, h1, king_sq, n_att, n_def, use_nnue, s_i8, s_i32, s_f32, w_f32
            )
            if (is_attacker and nksq == -1) or (not is_attacker and (IS_EDGE[nksq] == 1 or natt < 2)):
                undo_move_packed(mv, 0, n_caps, s_i8, s_i32)
                return np.int16(mv), WIN_SCORE - 1, int(s_u64[O64_NODES]) + 1, 0
            if i == 0:
                sc = -pvs_search_packed(
                    nh0, nh1, nksq, natt, ndef,
                    depth - 1, -cur_b, -cur_a, not is_attacker, 1, contempt,
                    3, mv, n_hist, use_nnue, max_nodes, deadline,
                    s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
                )
                if s_i8[O8_REP_TAINT + 1] != 0:
                    root_tainted = True
            else:
                sc = -pvs_search_packed(
                    nh0, nh1, nksq, natt, ndef,
                    depth - 1, -cur_a - 1, -cur_a, not is_attacker, 1, contempt,
                    3, mv, n_hist, use_nnue, max_nodes, deadline,
                    s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
                )
                if s_i8[O8_REP_TAINT + 1] != 0:
                    root_tainted = True
                if sc > cur_a and sc < cur_b and s_i8[O8_ABORT] == 0:
                    sc = -pvs_search_packed(
                        nh0, nh1, nksq, natt, ndef,
                        depth - 1, -cur_b, -cur_a, not is_attacker, 1, contempt,
                        3, mv, n_hist, use_nnue, max_nodes, deadline,
                        s_i8, s_i16, s_i32, s_u64, s_f32, w_f32,
                    )
                    if s_i8[O8_REP_TAINT + 1] != 0:
                        root_tainted = True
            undo_move_packed(mv, 0, n_caps, s_i8, s_i32)
            if s_i8[O8_ABORT] != 0:
                return np.int16(best_move), best_score, int(s_u64[O64_NODES]), 1
            if sc > best_score:
                best_score = sc; best_move = mv; best_idx = i
                if sc > cur_a:
                    cur_a = sc
                    if cur_a >= cur_b:
                        break
        if best_idx > 0:
            tmp = s_i16[mv_off + best_idx]
            s_i16[mv_off + best_idx] = s_i16[mv_off]
            s_i16[mv_off] = tmp
        if best_score <= a_lo and a_lo > -INF:
            asp_delta = asp_delta * 3
            a_lo = -INF if asp_delta >= 2700 else a_lo - asp_delta
        elif best_score >= a_hi and a_hi < INF:
            asp_delta = asp_delta * 3
            a_hi = INF if asp_delta >= 2700 else a_hi + asp_delta
        else:
            break

    if not root_tainted:
        rflag = TT_UPPER if best_score <= alpha_orig else (TT_LOWER if best_score >= beta else TT_EXACT)
        s_u64[O64_TT_KEY + tt_idx] = tt_key
        s_u64[O64_TT_CONTEXT + tt_idx] = tt_context
        s_i32[O32_TT_SCORE + tt_idx] = np.int32(best_score)
        s_i8[O8_TT_DEPTH + tt_idx] = np.int8(depth)
        s_i8[O8_TT_FLAG + tt_idx] = rflag
        s_i16[O16_TT_MOVE + tt_idx] = np.int16(best_move)
    return np.int16(best_move), best_score, int(s_u64[O64_NODES]), 0


# =============================================================================
# Board Helpers & Player Class
# =============================================================================
# --- Convert an official board to the packed engine representation ---
def board_to_array(board_2d):
    arr = np.zeros(81, dtype=np.int8)
    for r in range(9):
        row = board_2d[r]
        base = r * 9
        for c in range(9):
            ch = row[c]
            if ch == 'A': arr[base + c] = ATTACKER
            elif ch == 'D': arr[base + c] = DEFENDER
            elif ch == 'K': arr[base + c] = KING
            elif ch == 'X': arr[base + c] = CASTLE
    return arr


INIT_2D = [
    ['.', '.', '.', 'A', 'A', 'A', '.', '.', '.'],
    ['.', '.', '.', '.', 'A', '.', '.', '.', '.'],
    ['.', '.', '.', '.', 'D', '.', '.', '.', '.'],
    ['A', '.', '.', '.', 'D', '.', '.', '.', 'A'],
    ['A', 'A', 'D', 'D', 'K', 'D', 'D', 'A', 'A'],
    ['A', '.', '.', '.', 'D', '.', '.', '.', 'A'],
    ['.', '.', '.', '.', 'D', '.', '.', '.', '.'],
    ['.', '.', '.', '.', 'A', '.', '.', '.', '.'],
    ['.', '.', '.', 'A', 'A', 'A', '.', '.', '.'],
]

INIT_ARR = board_to_array(INIT_2D)


# --- Check whether a board matches the initial position ---
def is_initial_board(arr):
    return bool(np.array_equal(arr, INIT_ARR))




def load_cpu_weights(path):
    """Validate Stage 1 tensors before any engine can silently fall back."""
    shapes = dict(tac_w=(NUM_TAC,), psq_w=(PSQ_DIM, NNUE_H1),
                  psq_b=(NNUE_H1,), fc1_w=(N_BUCKETS, NNUE_H2, NNUE_H1 + NUM_TAC),
                  fc1_b=(N_BUCKETS, NNUE_H2), fc2_w=(N_BUCKETS, NNUE_H2),
                  fc2_b=(N_BUCKETS,))
    arrays = {}
    with np.load(path, allow_pickle=False) as data:
        for key, shape in shapes.items():
            if key not in data:
                raise ValueError(f"Missing CPU weight tensor {key}: {path}")
            arr = data[key].astype(np.float32)
            if key == "psq_w" and data[key].dtype == np.int8:
                if "psq_w_scale" not in data:
                    raise ValueError("Quantized psq_w requires psq_w_scale")
                arr = arr * data["psq_w_scale"].astype(np.float32)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"Invalid CPU tensor {key}: expected {shape}, got {arr.shape}")
            arrays[key] = np.ascontiguousarray(arr)
        if "nn_scale" not in data or data["nn_scale"].size != 1:
            raise ValueError("CPU weights require scalar nn_scale")
        scale = float(data["nn_scale"].item())
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError(f"Invalid CPU nn_scale: {scale}")
        arrays["nn_scale"] = np.float32(scale)
    packed = pack_weights(**arrays)
    if packed.shape != (OW_TOTAL,) or not np.isfinite(packed).all():
        raise ValueError("Invalid packed CPU weight vector")
    return arrays


class _PVSCPUPlayer:
    """Provide PVS-NNUE play for CPU training, teacher search and standalone fallback."""

    # --- Initialize buffers and configuration ---
    def __init__(self, weights_path=None):
        if weights_path is None:
            raise ValueError("weights_path is required; no historical weights are bundled")
        self.tac_w = DEFAULT_TAC_W.copy()
        self.psq_w = DEFAULT_PSQ_W.copy()
        self.psq_b = DEFAULT_PSQ_B.copy()
        self.fc1_w = DEFAULT_FC1_W.copy()
        self.fc1_b = DEFAULT_FC1_B.copy()
        self.fc2_w = DEFAULT_FC2_W.copy()
        self.fc2_b = DEFAULT_FC2_B.copy()
        self.nn_scale = np.float32(DEFAULT_NN_SCALE)

        self._load_weights(weights_path)
        self.use_nnue = bool(float(self.nn_scale) > 0.0)
        self.w_f32 = pack_weights(
            self.tac_w, self.psq_w, self.psq_b, self.fc1_w, self.fc1_b,
            self.fc2_w, self.fc2_b, self.nn_scale,
        )

        # Allocate ALL search state in 5 flat contiguous 1D arrays!
        self.s_i8 = np.zeros(O8_TOTAL, dtype=np.int8)
        self.s_i16 = np.zeros(O16_TOTAL, dtype=np.int16)
        self.s_i32 = np.zeros(O32_TOTAL, dtype=np.int32)
        self.s_u64 = np.zeros(O64_TOTAL, dtype=np.uint64)
        self.s_f32 = np.zeros(OF32_TOTAL, dtype=np.float32)

        self.s_i16[O16_KILLERS:O16_KILLERS + MAX_PLY * 2] = -1
        self.s_i16[O16_CM:O16_CM + 6561] = -1

        self.game_history = []
        self.last_role = None
        self.last_post_board = None
        self.moves_played = 0
        self.remaining_budget = 56.5
        self.nps_estimate = 3000000.0
        self.last_eval = 0

        self._warmup_jit()

    # --- Load validated weights from the configured archive ---
    def _load_weights(self, weights_path):
        for key, value in load_cpu_weights(weights_path).items():
            setattr(self, key, value)

    # --- Compile engine kernels before timed play ---
    def _warmup_jit(self):
        _ = get_wall_time()
        self.s_i8[0:81] = INIT_ARR
        _, _, king, na, nd = init_bb_packed(self.s_i8, self.s_i32, self.s_f32, self.w_f32)
        nm = generate_moves_packed(king, True, O16_MOVES, self.s_i32, self.s_i16)
        legal_fallback_packed(nm, True, king, na, nd,
                              self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32)
        self.s_u64[O64_HIST] = compute_zobrist(INIT_ARR, True, ZOBRIST_TABLE)
        search_root_packed(
            3, -INF, INF, True, 0, 1, self.use_nnue, 2500, time.perf_counter() + 5.0,
            self.s_i8, self.s_i16, self.s_i32, self.s_u64, self.s_f32, self.w_f32,
        )
        self.s_i8[O8_TT_FLAG:O8_TT_FLAG + TT_SIZE] = TT_EMPTY
        self.s_i16[O16_KILLERS:O16_KILLERS + MAX_PLY * 2] = -1
        self.s_i16[O16_CM:O16_CM + 6561] = -1
        self.s_i32[O32_HIST_TBL:O32_HIST_TBL + 2 * 6561] = 0

    # --- Reset clocks, history and search state for a new game ---
    def _reset_game_state(self, is_attacker):
        self.game_history = []
        self.last_role = is_attacker
        self.last_post_board = None
        self.moves_played = 0
        self.remaining_budget = 56.5
        self.last_eval = 0
        self.s_i8[O8_TT_FLAG:O8_TT_FLAG + TT_SIZE] = TT_EMPTY
        self.s_i16[O16_KILLERS:O16_KILLERS + MAX_PLY * 2] = -1
        self.s_i16[O16_CM:O16_CM + 6561] = -1
        self.s_i32[O32_HIST_TBL:O32_HIST_TBL + 2 * 6561] = 0
        if not is_attacker:
            self.game_history.append(compute_zobrist(INIT_ARR, True, ZOBRIST_TABLE))

    # --- Detect a new game from the board and side to move ---
    def _detect_new_game(self, is_attacker, cur_arr):
        if self.last_role is None or self.last_role != is_attacker:
            return True
        if is_attacker and is_initial_board(cur_arr) and self.moves_played > 0:
            return True
        if self.last_post_board is not None:
            if cur_arr[CENTER_SQ] == KING and self.last_post_board[CENTER_SQ] == CASTLE:
                return True
            if int(np.sum(cur_arr == ATTACKER)) > int(np.sum(self.last_post_board == ATTACKER)) or \
               int(np.sum(cur_arr == DEFENDER)) > int(np.sum(self.last_post_board == DEFENDER)):
                return True
            diff_opp = 0
            if is_attacker:
                for sq in range(81):
                    if (self.last_post_board[sq] in (DEFENDER, KING)) != (cur_arr[sq] in (DEFENDER, KING)):
                        diff_opp += 1
            else:
                for sq in range(81):
                    if (self.last_post_board[sq] == ATTACKER) != (cur_arr[sq] == ATTACKER):
                        diff_opp += 1
            if diff_opp > 2:
                return True
        return False

    # --- Allocate a move budget from the remaining game clock ---
    def _allocate_time(self):
        rem = self.remaining_budget
        if rem <= 1.2:
            return 0.008, 0.015
        if rem <= 3.5:
            s = max(0.035, rem / 36.0)
            return s, min(s * 1.5, rem * 0.10)
        if rem <= 9.0:
            s = rem / 25.0
            return s, min(s * 1.7, rem * 0.13)
        est_left = max(16.0, 35.0 - self.moves_played * 0.45)
        soft = rem / est_left
        if self.moves_played < 2:
            soft *= 0.80
        elif 2 <= self.moves_played <= 22:
            soft *= 1.15
        soft = min(soft, rem * 0.10, 2.25)
        hard = min(soft * 1.95, rem * 0.17, 3.60)
        return soft, hard

    # --- Choose a legal move using search and the remaining game clock ---
    def _choose_move(self, board_2d, is_attacker):
        t0 = time.perf_counter()
        arr = board_to_array(board_2d)
        if self._detect_new_game(is_attacker, arr):
            self._reset_game_state(is_attacker)

        cur_hash = compute_zobrist(arr, is_attacker, ZOBRIST_TABLE)
        if not self.game_history or self.game_history[-1] != cur_hash:
            self.game_history.append(cur_hash)

        n_hist = min(len(self.game_history), MAX_HIST)
        for idx in range(n_hist):
            self.s_u64[O64_HIST + idx] = self.game_history[len(self.game_history) - n_hist + idx]

        self.s_i32[O32_HIST_TBL:O32_HIST_TBL + 2 * 6561] >>= 1
        self.s_i16[O16_KILLERS:O16_KILLERS + MAX_PLY * 2] = -1

        self.s_i8[0:81] = arr
        _, _, ksq, natt, ndef = init_bb_packed(self.s_i8, self.s_i32, self.s_f32, self.w_f32)
        n_legal = generate_moves_packed(ksq, is_attacker, O16_MOVES, self.s_i32, self.s_i16)
        if n_legal == 0:
            return [[0, 0], [0, 0]]
        if n_legal == 1:
            mv = int(self.s_i16[O16_MOVES])
            self._finalize_move(arr, mv, is_attacker, t0)
            return [[mv // 81 // 9, (mv // 81) % 9], [(mv % 81) // 9, (mv % 81) % 9]]

        best_move = int(legal_fallback_packed(
            n_legal, is_attacker, ksq, natt, ndef,
            self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32))
        if self.remaining_budget <= 0.02:
            self._finalize_move(arr, best_move, is_attacker, t0)
            return [[best_move // 81 // 9, (best_move // 81) % 9],
                    [(best_move % 81) // 9, (best_move % 81) % 9]]

        soft_time, hard_time = self._allocate_time()
        hard_deadline = t0 + hard_time

        if self.moves_played == 0:
            ref_sc = evaluate_nnue_packed(ksq, natt, ndef, is_attacker, 0, self.s_i8, self.s_i32, self.s_f32, self.w_f32)
        else:
            ref_sc = self.last_eval

        if ref_sc > 120:
            contempt = -90
        elif ref_sc < -280:
            contempt = 75
        else:
            contempt = -30

        best_score = 0
        if self.remaining_budget <= 0.30:
            max_depth = 1
        elif self.remaining_budget <= 1.2:
            max_depth = 2
        elif self.remaining_budget <= 3.5:
            max_depth = 6
        else:
            max_depth = 18

        for depth in range(1, max_depth + 1):
            now = time.perf_counter()
            if depth >= 2 and now >= hard_deadline - 0.006:
                break
            iter_deadline = hard_deadline
            t_iter = time.perf_counter()
            self.s_i8[0:81] = arr
            mv_try, sc_try, total_iter_nodes, aborted = search_root_packed(
                depth, -INF, INF, is_attacker, contempt, n_hist, self.use_nnue, 0, iter_deadline,
                self.s_i8, self.s_i16, self.s_i32, self.s_u64, self.s_f32, self.w_f32,
            )
            iter_dt = time.perf_counter() - t_iter
            if iter_dt > 0.004 and total_iter_nodes > 1000:
                self.nps_estimate = 0.7 * self.nps_estimate + 0.3 * (total_iter_nodes / iter_dt)

            if aborted == 0 and int(mv_try) >= 0:
                prev_best = best_move; prev_sc = best_score
                best_move = int(mv_try); best_score = int(sc_try)
                if best_score >= MATE_BOUND:
                    break
                if depth >= 4 and (prev_sc - best_score) > 250:
                    soft_time = min(soft_time * 1.5, hard_time * 0.90)
                elif depth >= 5 and best_move == prev_best and (time.perf_counter() - t0) > soft_time * 0.55:
                    break
            else:
                break
            if depth >= 3 and (time.perf_counter() - t0) > soft_time * 0.72:
                break

        self.last_eval = best_score
        self._finalize_move(arr, best_move, is_attacker, t0)
        from_sq = best_move // 81
        to_sq = best_move % 81
        return [[from_sq // 9, from_sq % 9], [to_sq // 9, to_sq % 9]]

    # --- Update player state and convert the selected move to board coordinates ---
    def _finalize_move(self, arr, mv, is_attacker, t0):
        self.s_i8[0:81] = arr
        apply_move_packed(
            int(mv), 0, np.uint64(0), np.uint64(0), -1, 0, 0, False,
            self.s_i8, self.s_i32, self.s_f32, self.w_f32,
        )
        post_arr = self.s_i8[0:81].copy()
        post_hash = compute_zobrist(post_arr, not is_attacker, ZOBRIST_TABLE)
        self.game_history.append(post_hash)
        self.last_post_board = post_arr
        self.moves_played += 1
        elapsed = time.perf_counter() - t0
        self.remaining_budget = max(0.0, self.remaining_budget - elapsed)

    # --- Choose a move for the attacking side ---
    def play_attacker(self, board):
        return self._choose_move(board, True)

    # --- Choose a move for the defending side ---
    def play_defender(self, board):
        return self._choose_move(board, False)

"""Route Stage 3 inference between ResNet-MCTS and PVS-NNUE using measured speed.
Share startup checks and sustained-throughput monitoring with Stage 4 export."""
import math
import time


# --- Share throughput measurements and CPU fallback decisions between players ---
class MCTSThroughputRouting:
    # --- Validate speed thresholds and initialize routing measurements ---
    def _configure_throughput_routing(self, r_min=0.0, s_abs_min=0.0, enabled=False):
        self.r_min = float(r_min)
        self.s_abs_min = float(s_abs_min)
        if (not math.isfinite(self.r_min) or self.r_min < 0.0
                or not math.isfinite(self.s_abs_min) or self.s_abs_min < 0.0):
            raise ValueError("Routing thresholds must be finite and nonnegative")
        self.enable_throughput_failover = bool(enabled or self.r_min > 0 or self.s_abs_min > 0)
        self.cpu_pvs_nps = 1000000.0
        self.init_gpu_sims_s = 0.0
        self.init_r_ratio = 0.0
        self.low_perf_streak = 0

    # --- Measure CPU search speed and clear benchmark search state ---
    def _benchmark_cpu_pvs_nps(self):
        self.s_i8[:81] = INIT_ARR
        self.s_u64[O64_HIST] = compute_zobrist(INIT_ARR, True, ZOBRIST_TABLE)
        t0 = time.perf_counter()
        try:
            _, _, nodes, _ = search_root_packed(
                5, -WIN_SCORE, WIN_SCORE, True, -30, 1, self.use_nnue, 0, t0 + 0.4,
                self.s_i8, self.s_i16, self.s_i32, self.s_u64, self.s_f32, self.w_f32)
            return max(50000.0, float(nodes) / max(1e-4, time.perf_counter() - t0))
        finally:
            self.s_i8[O8_TT_FLAG:O8_TT_FLAG + TT_SIZE] = TT_EMPTY
            self.s_i16[O16_KILLERS:O16_KILLERS + MAX_PLY * 2] = -1
            self.s_i16[O16_CM:O16_CM + 6561] = -1
            self.s_i32[O32_HIST_TBL:O32_HIST_TBL + 2 * 6561] = 0

    # --- Compare startup GPU throughput with absolute and CPU-relative thresholds ---
    def _apply_initial_throughput_gate(self, batches, elapsed):
        self.full_batch_s = max(0.001, float(elapsed) / float(batches))
        self.init_gpu_sims_s = float(batches * self.batch_size) / max(1e-4, float(elapsed))
        self.init_r_ratio = self.init_gpu_sims_s / (self.cpu_pvs_nps / 1e6)
        if self.enable_throughput_failover and (
                self.init_gpu_sims_s < self.s_abs_min or self.init_r_ratio < self.r_min):
            self._release_gpu()
        else:
            self.use_gpu = True

    # --- Switch to CPU after repeated low GPU throughput measurements ---
    def _monitor_throughput(self, n_sims, search_dt):
        """Fail over after two consecutive slow qualifying moves.

        Qualifying moves have n_sims >= 64 and search_dt >= 0.15s; shorter
        moves are skipped to avoid timer-jitter false triggers.
        """
        if self.enable_throughput_failover and n_sims >= 64 and search_dt >= 0.15:
            sims_s = float(n_sims) / search_dt
            ratio = sims_s / (self.cpu_pvs_nps / 1e6)
            if ratio < self.r_min * 0.80 or sims_s < self.s_abs_min * 0.80:
                self.low_perf_streak += 1
                if self.low_perf_streak >= 2:
                    self._release_gpu()
            else:
                self.low_perf_streak = 0

    # --- Release GPU resources and enable CPU search ---
    def _release_gpu(self):
        self.use_gpu = False
        self.use_cuda_graph = False
        # Drop every GPU tensor/graph reference before clearing the allocator.
        for name in ("resnet", "cuda_graph", "cg_static_x", "cg_static_p32",
                     "cg_static_vatt", "cg_out_p_pin", "cg_out_v_pin",
                     "cg_out_p_np", "cg_out_v_np", "b_feats_pin"):
            setattr(self, name, None)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


# ==============================================================================
# ResNet-MCTS Extension: 10x128 2D ResNet + KataGo Global Pooling
# + Exact Conv+BN Folding + Auto-Verified CUDA Graph + Zero-NRT Numba GPU MCTS
# + Root 3-Ply Mate / 4-Ply Blunder Guard + Hardware-Invariant R_min Failover
# ==============================================================================

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

MCTS_IN_PLANES = 10
MCTS_POLICY_CH = 32
MCTS_POLICY_SIZE = MCTS_POLICY_CH * 81
MCTS_R_MIN = 2100.0
MCTS_S_ABS_MIN = 1500.0

MCTS_MAX_NODES = 262144
MCTS_MAX_EDGES = 8388608
MCTS_MAX_DEPTH = 96
MCTS_NODE_UNEXPANDED = np.int8(0)
MCTS_NODE_EXPANDED = np.int8(1)
MCTS_NODE_TERMINAL = np.int8(2)

def _default_mcts_resnet_weights_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.splitext(os.path.basename(__file__))[0] + "_MCTS_ResNet_weights.npz")


def _default_pvs_nnue_weights_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.splitext(os.path.basename(__file__))[0] + "_PVS_NNUE_weights.npz")


def _load_weights_bytes(path, label, expected_shapes=None):
    try:
        with open(path, "rb") as stream:
            raw = stream.read()
    except OSError as exc:
        raise RuntimeError("Missing or unreadable " + label + " weights: " + str(path)) from exc
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
            if not arrays:
                raise ValueError("Empty archive")
            if expected_shapes is not None:
                if set(arrays) != set(expected_shapes):
                    raise ValueError("Unexpected tensor keys")
                for key, shape in expected_shapes.items():
                    arr = arrays[key]
                    if key.endswith(".num_batches_tracked"):
                        valid = np.issubdtype(arr.dtype, np.integer) and tuple(arr.shape) in ((), (1,))
                    else:
                        valid = (np.issubdtype(arr.dtype, np.floating)
                                 and tuple(arr.shape) == shape and np.isfinite(arr).all())
                    if not valid:
                        raise ValueError("Invalid tensor: " + key)
            else:
                required = {"tac_w", "psq_w", "psq_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b", "nn_scale"}
                allowed = required | {"meta_json", "psq_w_scale"}
                if not required <= set(arrays) or set(arrays) - allowed:
                    raise ValueError("Unexpected PVS tensor keys")
                for key, arr in arrays.items():
                    if key == "meta_json":
                        valid = arr.dtype.kind in ("U", "S") and arr.size == 1
                    elif key == "psq_w" and arr.dtype == np.int8:
                        valid = True
                    else:
                        valid = np.issubdtype(arr.dtype, np.floating) and np.isfinite(arr).all()
                    if not valid:
                        raise ValueError("Invalid tensor: " + key)
    except Exception as exc:
        raise RuntimeError("Corrupt or invalid " + label + " weights: " + str(path)) from exc
    return raw


def _expected_resnet_shapes():
    shapes = {"stem_conv.weight": (128, MCTS_IN_PLANES, 3, 3),
              "pol_conv1.weight": (64, 128, 1, 1),
              "pol_conv2.weight": (32, 64, 1, 1), "pol_conv2.bias": (32,),
              "val_conv.weight": (16, 128, 1, 1),
              "val_fc1.weight": (128, 16 * 81), "val_fc1.bias": (128,),
              "val_fc2.weight": (3, 128), "val_fc2.bias": (3,)}
    batch_norms = [("stem_bn", 128), ("pol_bn1", 64), ("val_bn", 16)]
    for i in range(10):
        prefix = "blocks." + str(i) + "."
        for j in (1, 2):
            shapes[prefix + "conv" + str(j) + ".weight"] = (128, 128, 3, 3)
            batch_norms.append((prefix + "bn" + str(j), 128))
        if i in (3, 7):
            shapes[prefix + "g_fc.weight"] = (128, 64)
            shapes[prefix + "g_fc.bias"] = (128,)
    for prefix, channels in batch_norms:
        for suffix in ("weight", "bias", "running_mean", "running_var"):
            shapes[prefix + "." + suffix] = (channels,)
        shapes[prefix + ".num_batches_tracked"] = ()
    return shapes


def _mcts_build_move_to_policy():
    m2p = np.full(6561, -1, dtype=np.int16)
    for fr in range(9):
        for fc in range(9):
            f_sq = fr * 9 + fc
            # Directions MUST match encoding.py: 0=Up(-1,0), 1=Right(0,+1), 2=Down(+1,0), 3=Left(0,-1)
            for d_idx, (dr, dc) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1))):
                for dist in range(1, 9):
                    tr = fr + dr * dist
                    tc = fc + dc * dist
                    if 0 <= tr < 9 and 0 <= tc < 9:
                        ch = d_idx * 8 + (dist - 1)
                        m2p[f_sq * 81 + (tr * 9 + tc)] = np.int16(ch * 81 + f_sq)
    return m2p


MCTS_MOVE_TO_POLICY = _mcts_build_move_to_policy()
MCTS_IS_EDGE_F32 = IS_EDGE.astype(np.float32)
MCTS_IS_CZ_F32 = IS_CASTLE_ZONE.astype(np.float32)


@njit(fastmath=True)
def mcts_encode_board_10x9x9_into(board_81, is_attacker, out_buf, b_idx):
    """Strictly D4-equivariant 10-plane 9x9 spatial representation (bit-exact match with encoding.py)."""
    n_att = 0
    n_def = 0
    king_sq = -1
    for sq in range(81):
        r = sq // 9
        c = sq % 9
        p = board_81[sq]
        out_buf[b_idx, 0, r, c] = np.float32(1.0) if p == 1 else np.float32(0.0)
        out_buf[b_idx, 1, r, c] = np.float32(1.0) if p == 2 else np.float32(0.0)
        out_buf[b_idx, 2, r, c] = np.float32(1.0) if p == 3 else np.float32(0.0)
        out_buf[b_idx, 3, r, c] = np.float32(1.0) if p == 4 else np.float32(0.0)
        out_buf[b_idx, 4, r, c] = MCTS_IS_EDGE_F32[sq]
        out_buf[b_idx, 5, r, c] = MCTS_IS_CZ_F32[sq]
        out_buf[b_idx, 6, r, c] = np.float32(0.0)
        if p == 1:
            n_att += 1
        elif p == 2:
            n_def += 1
        elif p == 3:
            king_sq = sq

    if king_sq >= 0:
        kr = king_sq // 9
        kc = king_sq % 9
        clear = True
        for r in range(kr - 1, -1, -1):
            p = board_81[r * 9 + kc]
            if p != 0 and p != 4:
                clear = False
                break
        if clear and kr > 0:
            for r in range(kr - 1, -1, -1):
                if board_81[r * 9 + kc] == 0:
                    out_buf[b_idx, 6, r, kc] = np.float32(1.0)
        clear = True
        for r in range(kr + 1, 9):
            p = board_81[r * 9 + kc]
            if p != 0 and p != 4:
                clear = False
                break
        if clear and kr < 8:
            for r in range(kr + 1, 9):
                if board_81[r * 9 + kc] == 0:
                    out_buf[b_idx, 6, r, kc] = np.float32(1.0)
        clear = True
        for c in range(kc - 1, -1, -1):
            p = board_81[kr * 9 + c]
            if p != 0 and p != 4:
                clear = False
                break
        if clear and kc > 0:
            for c in range(kc - 1, -1, -1):
                if board_81[kr * 9 + c] == 0:
                    out_buf[b_idx, 6, kr, c] = np.float32(1.0)
        clear = True
        for c in range(kc + 1, 9):
            p = board_81[kr * 9 + c]
            if p != 0 and p != 4:
                clear = False
                break
        if clear and kc < 8:
            for c in range(kc + 1, 9):
                if board_81[kr * 9 + c] == 0:
                    out_buf[b_idx, 6, kr, c] = np.float32(1.0)

    turn_v = np.float32(1.0) if is_attacker else np.float32(0.0)
    att_v = np.float32(n_att) / np.float32(16.0)
    def_v = np.float32(n_def) / np.float32(8.0)
    for r in range(9):
        for c in range(9):
            out_buf[b_idx, 7, r, c] = turn_v
            out_buf[b_idx, 8, r, c] = att_v
            out_buf[b_idx, 9, r, c] = def_v


@njit(fastmath=True)
def _mcts_is_rep(cur_h, hist_u64, n_hist, path_u64, depth):
    for i in range(n_hist):
        if hist_u64[i] == cur_h:
            return True
    for d in range(depth):
        if path_u64[d] == cur_h:
            return True
    return False


@njit(fastmath=True)
def mcts_mcts_expand_node(
    nid, board_81, is_attacker, pol_logits_2592,
    node_state, node_first_edge, node_n_edges, node_term_val,
    edge_move, edge_child, edge_prior, edge_n, edge_w, edge_vloss,
    edge_top_arr, s_i8, s_i16, s_i32, s_f32, w_f32,
):
    for sq in range(81):
        s_i8[sq] = board_81[sq]
    _, _, ksq, _, _ = init_bb_packed(s_i8, s_i32, s_f32, w_f32)
    nm = generate_moves_packed(ksq, is_attacker, O16_MOVES, s_i32, s_i16)
    if nm == 0:
        node_state[nid] = MCTS_NODE_TERMINAL
        node_term_val[nid] = np.float32(0.0)
        return
    e0 = int(edge_top_arr[0])
    if e0 + nm > MCTS_MAX_EDGES:
        return
    edge_top_arr[0] = np.int32(e0 + nm)
    node_first_edge[nid] = np.int32(e0)
    node_n_edges[nid] = np.int16(nm)

    max_l = np.float32(-1e30)
    for i in range(nm):
        mv = int(s_i16[O16_MOVES + i])
        lv = pol_logits_2592[int(MCTS_MOVE_TO_POLICY[mv])]
        if lv > max_l:
            max_l = lv
        edge_move[e0 + i] = np.int16(mv)
        edge_child[e0 + i] = np.int32(-1)
        edge_n[e0 + i] = np.int32(0)
        edge_w[e0 + i] = np.float32(0.0)
        edge_vloss[e0 + i] = np.int16(0)

    sum_exp = np.float32(0.0)
    for i in range(nm):
        mv = int(edge_move[e0 + i])
        ev = np.float32(math.exp(float(pol_logits_2592[int(MCTS_MOVE_TO_POLICY[mv])] - max_l)))
        edge_prior[e0 + i] = ev
        sum_exp += ev
    inv_s = np.float32(1.0) / sum_exp if sum_exp > np.float32(1e-12) else np.float32(1.0 / nm)
    for i in range(nm):
        edge_prior[e0 + i] *= inv_s
    node_state[nid] = MCTS_NODE_EXPANDED


@njit(fastmath=True)
def mcts_mcts_collect_batch(
    batch_size, root_board_81, root_is_att, contempt_v, c_puct, fpu_red,
    hist_u64, n_hist,
    node_state, node_first_edge, node_n_edges, node_n, node_term_val,
    edge_move, edge_child, edge_prior, edge_n, edge_w, edge_vloss,
    node_top_arr,
    out_feats, out_boards, out_turns, out_leaf_nid, out_leaf_is_term, out_leaf_term_v,
    out_path_edges, out_path_len, path_u64,
    s_i8, s_i32, s_f32, w_f32,
):
    n_eval = 0
    for b in range(batch_size):
        for sq in range(81):
            s_i8[sq] = root_board_81[sq]
        h0, h1, ksq, na, nd = init_bb_packed(s_i8, s_i32, s_f32, w_f32)
        h0 = np.uint64(h0)
        h1 = np.uint64(h1)
        is_att = root_is_att
        nid = 0
        depth = 0
        path_u64[0] = h0 if is_att else h1

        while node_state[nid] == MCTS_NODE_EXPANDED and depth < MCTS_MAX_DEPTH - 2:
            e0 = int(node_first_edge[nid])
            nm = int(node_n_edges[nid])
            if nm <= 0:
                break
            p_visits = int(node_n[nid]) + 1
            sqrt_p = math.sqrt(float(p_visits))

            sum_w = np.float32(0.0)
            sum_n = 0
            for i in range(nm):
                en = int(edge_n[e0 + i])
                if en > 0:
                    sum_w += edge_w[e0 + i]
                    sum_n += en
            fpu_q = (float(sum_w) / float(sum_n) - fpu_red) if sum_n > 0 else (-fpu_red)
            if fpu_q < -1.0:
                fpu_q = -1.0

            best_e = e0
            best_u = -1e30
            for i in range(nm):
                ei = e0 + i
                en = int(edge_n[ei])
                vl = int(edge_vloss[ei])
                eff_n = en + vl
                if eff_n > 0:
                    q = (float(edge_w[ei]) - float(vl)) / float(eff_n)
                else:
                    q = fpu_q
                u = q + c_puct * float(edge_prior[ei]) * sqrt_p / float(1 + eff_n)
                if u > best_u:
                    best_u = u
                    best_e = ei

            edge_vloss[best_e] = np.int16(int(edge_vloss[best_e]) + 1)
            out_path_edges[b, depth] = np.int32(best_e)

            mv = int(edge_move[best_e])
            _, nh0, nh1, nksq, na2, nd2 = apply_move_packed(
                mv, 0, h0, h1, ksq, na, nd, False, s_i8, s_i32, s_f32, w_f32
            )
            h0 = np.uint64(nh0)
            h1 = np.uint64(nh1)
            ksq = nksq
            na = na2
            nd = nd2
            is_att = not is_att
            depth += 1
            cur_h = h0 if is_att else h1
            path_u64[depth] = cur_h

            cid = int(edge_child[best_e])
            if cid < 0:
                new_id = int(node_top_arr[0])
                if new_id >= MCTS_MAX_NODES:
                    out_path_len[b] = np.int16(depth)
                    out_leaf_nid[b] = np.int32(-1)
                    out_leaf_is_term[b] = np.int8(1)
                    out_leaf_term_v[b] = np.float32(0.0)
                    nid = -1
                    break
                node_top_arr[0] = np.int32(new_id + 1)
                edge_child[best_e] = np.int32(new_id)
                node_state[new_id] = MCTS_NODE_UNEXPANDED
                node_first_edge[new_id] = np.int32(-1)
                node_n_edges[new_id] = np.int16(0)
                node_n[new_id] = np.int32(0)
                node_term_val[new_id] = np.float32(0.0)
                cid = new_id

                if ksq == -1:
                    node_state[cid] = MCTS_NODE_TERMINAL
                    node_term_val[cid] = np.float32(1.0) if is_att else np.float32(-1.0)
                elif IS_EDGE[ksq] == 1 or na < 2:
                    node_state[cid] = MCTS_NODE_TERMINAL
                    node_term_val[cid] = np.float32(-1.0) if is_att else np.float32(1.0)
                elif _mcts_is_rep(cur_h, hist_u64, n_hist, path_u64, depth):
                    node_state[cid] = MCTS_NODE_TERMINAL
                    node_term_val[cid] = np.float32(contempt_v if (is_att == root_is_att) else -contempt_v)
                else:
                    ol, vc = check_king_immediate_status_packed(ksq, s_i8, s_i32)
                    if (not is_att and ol >= 1) or (is_att and vc == 1):
                        node_state[cid] = MCTS_NODE_TERMINAL
                        node_term_val[cid] = np.float32(0.995)

            nid = cid
            if node_state[nid] != MCTS_NODE_EXPANDED:
                break

        if nid < 0:
            continue
        out_path_len[b] = np.int16(depth)
        out_leaf_nid[b] = np.int32(nid)
        if node_state[nid] == MCTS_NODE_TERMINAL:
            out_leaf_is_term[b] = np.int8(1)
            out_leaf_term_v[b] = node_term_val[nid]
        else:
            out_leaf_is_term[b] = np.int8(0)
            mcts_encode_board_10x9x9_into(s_i8[:81], is_att, out_feats, n_eval)
            for sq in range(81):
                out_boards[n_eval, sq] = s_i8[sq]
            out_turns[n_eval] = np.int8(1 if is_att else 0)
            n_eval += 1
    return n_eval


@njit(fastmath=True)
def mcts_mcts_finish_batch(
    batch_size, gpu_pol_logits, gpu_val_stm,
    node_state, node_first_edge, node_n_edges, node_n, node_term_val,
    edge_move, edge_child, edge_prior, edge_n, edge_w, edge_vloss,
    edge_top_arr,
    out_boards, out_turns, out_leaf_nid, out_leaf_is_term, out_leaf_term_v,
    out_path_edges, out_path_len,
    s_i8, s_i16, s_i32, s_f32, w_f32,
):
    eval_i = 0
    for b in range(batch_size):
        nid = int(out_leaf_nid[b])
        plen = int(out_path_len[b])
        if out_leaf_is_term[b] == 1:
            v = float(out_leaf_term_v[b])
        else:
            v = float(gpu_val_stm[eval_i])
            if nid >= 0 and node_state[nid] == MCTS_NODE_UNEXPANDED:
                mcts_mcts_expand_node(
                    nid, out_boards[eval_i], out_turns[eval_i] != 0, gpu_pol_logits[eval_i],
                    node_state, node_first_edge, node_n_edges, node_term_val,
                    edge_move, edge_child, edge_prior, edge_n, edge_w, edge_vloss,
                    edge_top_arr, s_i8, s_i16, s_i32, s_f32, w_f32,
                )
            if nid >= 0 and node_state[nid] == MCTS_NODE_TERMINAL:
                v = float(node_term_val[nid])
            eval_i += 1

        if nid >= 0:
            node_n[nid] = np.int32(int(node_n[nid]) + 1)
        cur_v = -v
        for d in range(plen - 1, -1, -1):
            ei = int(out_path_edges[b, d])
            edge_vloss[ei] = np.int16(int(edge_vloss[ei]) - 1)
            edge_n[ei] = np.int32(int(edge_n[ei]) + 1)
            edge_w[ei] = np.float32(float(edge_w[ei]) + cur_v)
            if d > 0:
                p_nid = int(edge_child[int(out_path_edges[b, d - 1])])
                node_n[p_nid] = np.int32(int(node_n[p_nid]) + 1)
            else:
                node_n[0] = np.int32(int(node_n[0]) + 1)
            cur_v = -cur_v


if TORCH_AVAILABLE:
    def _mcts_fuse_conv_bn_eval(conv, bn):
        fused = nn.Conv2d(
            conv.in_channels, conv.out_channels,
            kernel_size=conv.kernel_size, stride=conv.stride,
            padding=conv.padding, dilation=conv.dilation,
            groups=conv.groups, bias=True,
        ).to(device=conv.weight.device, dtype=conv.weight.dtype)
        with torch.no_grad():
            w = conv.weight.detach().float()
            b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device, dtype=torch.float32)
            gamma = bn.weight.detach().float()
            beta = bn.bias.detach().float()
            mean = bn.running_mean.detach().float()
            var = bn.running_var.detach().float()
            inv_std = gamma / torch.sqrt(var + bn.eps)
            fused.weight.copy_((w * inv_std.reshape(-1, 1, 1, 1)).to(dtype=conv.weight.dtype))
            fused.bias.copy_((beta + (b - mean) * inv_std).to(dtype=conv.weight.dtype))
        return fused

    class _MCTSResBlock(nn.Module):
        def __init__(self, ch, use_gpool=False):
            super().__init__()
            self.use_gpool = use_gpool
            self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(ch)
            if use_gpool:
                self.g_ch = 32
                self.g_fc = nn.Linear(self.g_ch * 2, ch, bias=True)
            self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(ch)

        def forward(self, x):
            h = F.relu(self.bn1(self.conv1(x)), inplace=True)
            if self.use_gpool:
                g = h[:, : self.g_ch, :, :]
                g_mean = g.mean(dim=(2, 3))
                g_max = g.amax(dim=(2, 3))
                g_bias = self.g_fc(torch.cat([g_mean, g_max], dim=1)).unsqueeze(-1).unsqueeze(-1)
                h = h + g_bias
            h = self.bn2(self.conv2(h))
            return F.relu(x + h, inplace=True)

    class _MCTSTablutResNet(nn.Module):
        def __init__(self, in_planes=MCTS_IN_PLANES, channels=128, n_blocks=10):
            super().__init__()
            self.stem_conv = nn.Conv2d(in_planes, channels, kernel_size=3, padding=1, bias=False)
            self.stem_bn = nn.BatchNorm2d(channels)
            self.blocks = nn.ModuleList([_MCTSResBlock(channels, use_gpool=(i in (3, 7))) for i in range(n_blocks)])
            self.pol_conv1 = nn.Conv2d(channels, 64, kernel_size=1, bias=False)
            self.pol_bn1 = nn.BatchNorm2d(64)
            self.pol_conv2 = nn.Conv2d(64, MCTS_POLICY_CH, kernel_size=1, bias=True)
            self.val_conv = nn.Conv2d(channels, 16, kernel_size=1, bias=False)
            self.val_bn = nn.BatchNorm2d(16)
            self.val_fc1 = nn.Linear(16 * 81, 128)
            self.val_fc2 = nn.Linear(128, 3)

        def forward(self, x):
            h = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)
            for blk in self.blocks:
                h = blk(h)
            p = F.relu(self.pol_bn1(self.pol_conv1(h)), inplace=True)
            p_logits = self.pol_conv2(p).reshape(x.shape[0], MCTS_POLICY_SIZE)
            v = F.relu(self.val_bn(self.val_conv(h)), inplace=True)
            v = v.reshape(x.shape[0], 16 * 81)
            v = F.relu(self.val_fc1(v), inplace=True)
            wdl_logits = self.val_fc2(v)
            return p_logits, wdl_logits

        def load_from_npz_bytes(self, raw_bytes):
            sd = self.state_dict()
            new_sd = {}
            with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:
                for k, ref in sd.items():
                    arr = np.ascontiguousarray(data[k])
                    new_sd[k] = torch.from_numpy(arr).to(dtype=ref.dtype).reshape(ref.shape)
            self.load_state_dict(new_sd, strict=True)

        def fuse_bn_inplace(self):
            self.eval()
            if isinstance(self.stem_bn, nn.BatchNorm2d):
                self.stem_conv = _mcts_fuse_conv_bn_eval(self.stem_conv, self.stem_bn)
                self.stem_bn = nn.Identity()
            for blk in self.blocks:
                if isinstance(blk.bn1, nn.BatchNorm2d):
                    blk.conv1 = _mcts_fuse_conv_bn_eval(blk.conv1, blk.bn1)
                    blk.bn1 = nn.Identity()
                if isinstance(blk.bn2, nn.BatchNorm2d):
                    blk.conv2 = _mcts_fuse_conv_bn_eval(blk.conv2, blk.bn2)
                    blk.bn2 = nn.Identity()
            if isinstance(self.pol_bn1, nn.BatchNorm2d):
                self.pol_conv1 = _mcts_fuse_conv_bn_eval(self.pol_conv1, self.pol_bn1)
                self.pol_bn1 = nn.Identity()
            if isinstance(self.val_bn, nn.BatchNorm2d):
                self.val_conv = _mcts_fuse_conv_bn_eval(self.val_conv, self.val_bn)
                self.val_bn = nn.Identity()
            return self


class Player(MCTSThroughputRouting, _PVSCPUPlayer):
    """Team01 ResNet-MCTS: 10x128 2D ResNet + KataGo Global Pooling + Zero-NRT Numba GPU MCTS
    + Root 3-Ply Mate / 4-Ply Blunder Guard + Hardware-Invariant R_min Failover to Stage-1 CPU."""

    def __init__(
        self,
        weights_path=None,
        resnet_weights_path=None,
        force_cpu=False,
        throttle_mult=0.0,
        enable_mate_guard=True,
        mate_guard_ms=12.0,
        batch_size=32,
        c_puct=1.75,
        fpu_red=0.22,
    ):
        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        cpu_bytes = _load_weights_bytes(weights_path or _default_pvs_nnue_weights_path(), "PVS")
        self._resnet_bytes = _load_weights_bytes(resnet_weights_path or _default_mcts_resnet_weights_path(), "ResNet", _expected_resnet_shapes())
        try:
            super().__init__(weights_path=io.BytesIO(cpu_bytes))
        except Exception as exc:
            raise RuntimeError("Corrupt or invalid PVS weights: " + str(weights_path or _default_pvs_nnue_weights_path())) from exc
        self.batch_size = batch_size
        self.c_puct = float(c_puct)
        self.fpu_red = float(fpu_red)
        self.throttle_mult = float(throttle_mult)
        self.enable_mate_guard = bool(enable_mate_guard)
        self.mate_guard_sec = float(mate_guard_ms) / 1000.0
        self.mate_hits = 0
        self.blunder_saves = 0

        self._configure_throughput_routing(MCTS_R_MIN, MCTS_S_ABS_MIN, True)

        # Measure real grading-machine CPU PVS-NNUE throughput (nodes/sec) in untimed __init__!
        self.cpu_pvs_nps = self._benchmark_cpu_pvs_nps()

        self.use_gpu = False
        self.gpu_dev = None
        self.resnet = None
        self.infer_dtype = None
        self.use_nhwc = False
        self.use_cuda_graph = False
        self.cuda_graph = None
        self.cg_static_x = None
        self.cg_static_p32 = None
        self.cg_static_vatt = None
        self.cg_out_p_pin = None
        self.cg_out_v_pin = None
        self.cg_out_p_np = None
        self.cg_out_v_np = None
        self.b_feats_pin = None
        self.gpu_batch_ms = 2.0
        self.stop_margin_s = 0.015
        self.full_batch_s = 0.004
        self.init_gpu_sims_s = 0.0
        self.init_r_ratio = 0.0
        self.low_perf_streak = 0

        if (not force_cpu) and TORCH_AVAILABLE and NUMBA_AVAILABLE:
            self._init_gpu_engine()

    def _init_gpu_engine(self):
        try:
            torch.set_num_threads(1)
            if not torch.cuda.is_available():
                return
            dev = torch.device("cuda")
            self.gpu_dev = dev
            major, _ = torch.cuda.get_device_capability(dev)
            torch.backends.cudnn.benchmark = True
            if major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

            B = self.batch_size
            raw_npz = self._resnet_bytes
            m = _MCTSTablutResNet(in_planes=MCTS_IN_PLANES, channels=128, n_blocks=10)
            m.load_from_npz_bytes(raw_npz)
            m.fuse_bn_inplace()

            want_fp16 = (major >= 7)
            dtype_try = torch.float16 if want_fp16 else torch.float32
            m_gpu = m.to(device=dev, dtype=dtype_try).eval()
            dummy_nchw = torch.zeros((B, MCTS_IN_PLANES, 9, 9), device=dev, dtype=dtype_try)
            with torch.inference_mode():
                p0, v0 = m_gpu(dummy_nchw)
            if want_fp16 and not (torch.isfinite(p0).all() and torch.isfinite(v0).all()):
                dtype_try = torch.float32
                m_gpu = m.to(device=dev, dtype=torch.float32).eval()
                dummy_nchw = torch.zeros((B, MCTS_IN_PLANES, 9, 9), device=dev, dtype=torch.float32)
                with torch.inference_mode():
                    p0, v0 = m_gpu(dummy_nchw)
            if not (torch.isfinite(p0).all() and torch.isfinite(v0).all()):
                return
            self.infer_dtype = dtype_try

            # Auto-benchmark NCHW vs NHWC (channels_last)
            with torch.inference_mode():
                for _ in range(5):
                    _ = m_gpu(dummy_nchw)
                torch.cuda.synchronize(dev)
                ta = time.perf_counter()
                for _ in range(12):
                    _ = m_gpu(dummy_nchw)
                torch.cuda.synchronize(dev)
                nchw_ms = (time.perf_counter() - ta) * (1000.0 / 12.0)

                use_nhwc = False
                best_ms = nchw_ms
                try:
                    m_cl = m_gpu.to(memory_format=torch.channels_last)
                    dummy_cl = dummy_nchw.to(memory_format=torch.channels_last)
                    p_cl, v_cl = m_cl(dummy_cl)
                    if torch.isfinite(p_cl).all() and torch.isfinite(v_cl).all():
                        for _ in range(5):
                            _ = m_cl(dummy_cl)
                        torch.cuda.synchronize(dev)
                        tb = time.perf_counter()
                        for _ in range(12):
                            _ = m_cl(dummy_cl)
                        torch.cuda.synchronize(dev)
                        nhwc_ms = (time.perf_counter() - tb) * (1000.0 / 12.0)
                        if nhwc_ms < nchw_ms:
                            use_nhwc = True
                            best_ms = nhwc_ms
                            m_gpu = m_cl
                        else:
                            m_gpu = m_gpu.to(memory_format=torch.contiguous_format)
                    else:
                        m_gpu = m_gpu.to(memory_format=torch.contiguous_format)
                except Exception:
                    m_gpu = m_gpu.to(memory_format=torch.contiguous_format)
                    use_nhwc = False

            self.resnet = m_gpu
            self.use_nhwc = use_nhwc

            # Pre-allocate flat MCTS tree & batch buffers
            self.node_state = np.zeros(MCTS_MAX_NODES, dtype=np.int8)
            self.node_first_edge = np.full(MCTS_MAX_NODES, -1, dtype=np.int32)
            self.node_n_edges = np.zeros(MCTS_MAX_NODES, dtype=np.int16)
            self.node_n = np.zeros(MCTS_MAX_NODES, dtype=np.int32)
            self.node_term_val = np.zeros(MCTS_MAX_NODES, dtype=np.float32)
            self.edge_move = np.zeros(MCTS_MAX_EDGES, dtype=np.int16)
            self.edge_child = np.full(MCTS_MAX_EDGES, -1, dtype=np.int32)
            self.edge_prior = np.zeros(MCTS_MAX_EDGES, dtype=np.float32)
            self.edge_n = np.zeros(MCTS_MAX_EDGES, dtype=np.int32)
            self.edge_w = np.zeros(MCTS_MAX_EDGES, dtype=np.float32)
            self.edge_vloss = np.zeros(MCTS_MAX_EDGES, dtype=np.int16)
            self.node_top = np.zeros(1, dtype=np.int32)
            self.edge_top = np.zeros(1, dtype=np.int32)

            try:
                self.b_feats_pin = torch.zeros((B, MCTS_IN_PLANES, 9, 9), dtype=torch.float32, pin_memory=True)
                self.b_feats = self.b_feats_pin.numpy()
            except Exception:
                self.b_feats_pin = None
                self.b_feats = np.zeros((B, MCTS_IN_PLANES, 9, 9), dtype=np.float32)
            self.b_boards = np.zeros((B, 81), dtype=np.int8)
            self.b_turns = np.zeros(B, dtype=np.int8)
            self.b_leaf_nid = np.zeros(B, dtype=np.int32)
            self.b_leaf_term = np.zeros(B, dtype=np.int8)
            self.b_leaf_tv = np.zeros(B, dtype=np.float32)
            self.b_path_edges = np.zeros((B, MCTS_MAX_DEPTH), dtype=np.int32)
            self.b_path_len = np.zeros(B, dtype=np.int16)
            self.path_u64 = np.zeros(MCTS_MAX_DEPTH, dtype=np.uint64)
            self.hist_u64 = np.zeros(MAX_HIST, dtype=np.uint64)

            # Auto-verified static CUDA Graph capture (parity < 1e-4 & strictly faster!)
            try:
                if self.b_feats_pin is not None:
                    mf = torch.channels_last if self.use_nhwc else torch.contiguous_format
                    sx = torch.zeros((B, MCTS_IN_PLANES, 9, 9), device=dev, dtype=self.infer_dtype).to(memory_format=mf)
                    cg_s = torch.cuda.Stream(device=dev)
                    cg_s.wait_stream(torch.cuda.current_stream(device=dev))
                    with torch.cuda.stream(cg_s), torch.inference_mode():
                        for _ in range(5):
                            _p, _v = self.resnet(sx)
                    torch.cuda.current_stream(device=dev).wait_stream(cg_s)

                    g_cap = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_cap), torch.inference_mode():
                        sp, sv = self.resnet(sx)
                        swdl = F.softmax(sv.float(), dim=1)
                        svatt = swdl[:, 0] - swdl[:, 2]
                        sp32 = sp.float()

                    test_in = torch.linspace(0.0, 1.0, B * MCTS_IN_PLANES * 81, dtype=torch.float32).reshape(B, MCTS_IN_PLANES, 9, 9)
                    with torch.inference_mode():
                        te_g = test_in.to(device=dev, dtype=self.infer_dtype).to(memory_format=mf)
                        pe, ve = self.resnet(te_g)
                        we = F.softmax(ve.float(), dim=1)
                        ve_att = we[:, 0] - we[:, 2]
                        sx.copy_(test_in)
                        g_cap.replay()
                        torch.cuda.synchronize(dev)
                        ok_fin = bool(torch.isfinite(sp32).all() and torch.isfinite(svatt).all())
                        dp = float((sp32 - pe.float()).abs().max().item()) if ok_fin else 1e9
                        dv = float((svatt - ve_att).abs().max().item()) if ok_fin else 1e9

                    if ok_fin and dp < 1e-4 and dv < 1e-4:
                        out_p_pin = torch.empty((B, MCTS_POLICY_SIZE), dtype=torch.float32, pin_memory=True)
                        out_v_pin = torch.empty((B,), dtype=torch.float32, pin_memory=True)
                        sx.zero_()
                        with torch.inference_mode():
                            # Measure apples-to-apples Eager end-to-end (H2D + forward + softmax + D2H + sync)
                            for _ in range(5):
                                x_e = self.b_feats_pin.to(device=dev, dtype=self.infer_dtype, non_blocking=True)
                                if self.use_nhwc:
                                    x_e = x_e.to(memory_format=torch.channels_last)
                                p_e, v_e = self.resnet(x_e)
                                w_e = F.softmax(v_e.float(), dim=1)
                                _ = (w_e[:, 0] - w_e[:, 2]).cpu().numpy()
                                _ = p_e.float().cpu().numpy()
                                torch.cuda.synchronize(dev)
                            te0 = time.perf_counter()
                            for _ in range(15):
                                x_e = self.b_feats_pin.to(device=dev, dtype=self.infer_dtype, non_blocking=True)
                                if self.use_nhwc:
                                    x_e = x_e.to(memory_format=torch.channels_last)
                                p_e, v_e = self.resnet(x_e)
                                w_e = F.softmax(v_e.float(), dim=1)
                                _ = (w_e[:, 0] - w_e[:, 2]).cpu().numpy()
                                _ = p_e.float().cpu().numpy()
                                torch.cuda.synchronize(dev)
                            eager_e2e_ms = (time.perf_counter() - te0) * (1000.0 / 15.0)
                            best_ms = eager_e2e_ms

                            # Measure CUDA Graph end-to-end (H2D + replay + D2H + sync)
                            for _ in range(5):
                                sx.copy_(self.b_feats_pin, non_blocking=True)
                                g_cap.replay()
                                out_p_pin.copy_(sp32, non_blocking=True)
                                out_v_pin.copy_(svatt, non_blocking=True)
                                torch.cuda.synchronize(dev)
                            tc = time.perf_counter()
                            for _ in range(15):
                                sx.copy_(self.b_feats_pin, non_blocking=True)
                                g_cap.replay()
                                out_p_pin.copy_(sp32, non_blocking=True)
                                out_v_pin.copy_(svatt, non_blocking=True)
                                torch.cuda.synchronize(dev)
                            cg_ms = (time.perf_counter() - tc) * (1000.0 / 15.0)
                        if cg_ms < eager_e2e_ms * 0.95:
                            self.use_cuda_graph = True
                            self.cuda_graph = g_cap
                            self.cg_static_x = sx
                            self.cg_static_p32 = sp32
                            self.cg_static_vatt = svatt
                            self.cg_out_p_pin = out_p_pin
                            self.cg_out_v_pin = out_v_pin
                            self.cg_out_p_np = out_p_pin.numpy()
                            self.cg_out_v_np = out_v_pin.numpy()
                            best_ms = cg_ms
            except Exception:
                self.use_cuda_graph = False
                self.cuda_graph = None

            self.gpu_batch_ms = float(best_ms * (1.0 + self.throttle_mult))
            self.stop_margin_s = max(0.015, 2.5 * self.gpu_batch_ms / 1000.0)

            # Warmup Numba MCTS JIT & run realistic 12-batch end-to-end throughput check!
            self._warmup_mcts_jit()
            self.node_top[0] = 1
            self.edge_top[0] = 0
            self.node_state[0] = MCTS_NODE_UNEXPANDED
            self.node_n[0] = 0
            mcts_encode_board_10x9x9_into(INIT_ARR, True, self.b_feats, 0)
            self.b_turns[0] = np.int8(1)
            pr0, _ = self._gpu_eval_batch(1, self.b_turns)
            mcts_mcts_expand_node(
                0, INIT_ARR, True, pr0[0],
                self.node_state, self.node_first_edge, self.node_n_edges, self.node_term_val,
                self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                self.edge_top, self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
            )
            tb0 = time.perf_counter()
            n_bench_batches = 12
            for _ in range(n_bench_batches):
                n_ev = mcts_mcts_collect_batch(
                    B, INIT_ARR, True, 0.0, self.c_puct, self.fpu_red,
                    self.hist_u64, 0,
                    self.node_state, self.node_first_edge, self.node_n_edges, self.node_n, self.node_term_val,
                    self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                    self.node_top,
                    self.b_feats, self.b_boards, self.b_turns, self.b_leaf_nid, self.b_leaf_term, self.b_leaf_tv,
                    self.b_path_edges, self.b_path_len, self.path_u64,
                    self.s_i8, self.s_i32, self.s_f32, self.w_f32,
                )
                if n_ev > 0:
                    p_np, v_stm = self._gpu_eval_batch(n_ev, self.b_turns)
                else:
                    p_np = np.zeros((1, MCTS_POLICY_SIZE), dtype=np.float32)
                    v_stm = np.zeros(1, dtype=np.float32)
                mcts_mcts_finish_batch(
                    B, p_np, v_stm,
                    self.node_state, self.node_first_edge, self.node_n_edges, self.node_n, self.node_term_val,
                    self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                    self.edge_top,
                    self.b_boards, self.b_turns, self.b_leaf_nid, self.b_leaf_term, self.b_leaf_tv,
                    self.b_path_edges, self.b_path_len,
                    self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
                )
            dt_bench = max(1e-4, time.perf_counter() - tb0)
            self._apply_initial_throughput_gate(n_bench_batches, dt_bench)
        except Exception:
            self._release_gpu()

    def _warmup_mcts_jit(self):
        n_warm = min(2, self.batch_size)
        self.node_top[0] = 1
        self.edge_top[0] = 0
        self.node_state[0] = MCTS_NODE_UNEXPANDED
        self.node_n[0] = 0
        dummy_p = np.zeros(MCTS_POLICY_SIZE, dtype=np.float32)
        mcts_mcts_expand_node(
            0, INIT_ARR, True, dummy_p,
            self.node_state, self.node_first_edge, self.node_n_edges, self.node_term_val,
            self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
            self.edge_top, self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
        )
        n_ev = mcts_mcts_collect_batch(
            n_warm, INIT_ARR, True, 0.0, self.c_puct, self.fpu_red,
            self.hist_u64, 0,
            self.node_state, self.node_first_edge, self.node_n_edges, self.node_n, self.node_term_val,
            self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
            self.node_top,
            self.b_feats, self.b_boards, self.b_turns, self.b_leaf_nid, self.b_leaf_term, self.b_leaf_tv,
            self.b_path_edges, self.b_path_len, self.path_u64,
            self.s_i8, self.s_i32, self.s_f32, self.w_f32,
        )
        dp = np.zeros((max(1, n_ev), MCTS_POLICY_SIZE), dtype=np.float32)
        dv = np.zeros(max(1, n_ev), dtype=np.float32)
        mcts_mcts_finish_batch(
            n_warm, dp, dv,
            self.node_state, self.node_first_edge, self.node_n_edges, self.node_n, self.node_term_val,
            self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
            self.edge_top,
            self.b_boards, self.b_turns, self.b_leaf_nid, self.b_leaf_term, self.b_leaf_tv,
            self.b_path_edges, self.b_path_len,
            self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
        )

    def _gpu_eval_batch(self, n_eval, turns_arr):
        t0 = time.perf_counter()
        with torch.inference_mode():
            if self.use_cuda_graph and n_eval <= self.batch_size:
                self.cg_static_x[:n_eval].copy_(self.b_feats_pin[:n_eval], non_blocking=True)
                self.cuda_graph.replay()
                self.cg_out_p_pin[:n_eval].copy_(self.cg_static_p32[:n_eval], non_blocking=True)
                self.cg_out_v_pin[:n_eval].copy_(self.cg_static_vatt[:n_eval], non_blocking=True)
                torch.cuda.synchronize(self.gpu_dev)
                p_np = self.cg_out_p_np[:n_eval]
                v_att = self.cg_out_v_np[:n_eval]
            else:
                if self.b_feats_pin is not None:
                    x = self.b_feats_pin[:n_eval].to(device=self.gpu_dev, dtype=self.infer_dtype, non_blocking=True)
                else:
                    x = torch.from_numpy(self.b_feats[:n_eval]).to(device=self.gpu_dev, dtype=self.infer_dtype)
                if self.use_nhwc:
                    x = x.to(memory_format=torch.channels_last)
                p_log, v_log = self.resnet(x)
                wdl = F.softmax(v_log.float(), dim=1)
                v_att = (wdl[:, 0] - wdl[:, 2]).cpu().numpy()
                p_np = p_log.float().cpu().numpy()
        if self.throttle_mult > 0.0:
            time.sleep((time.perf_counter() - t0) * self.throttle_mult)
        v_stm = np.where(turns_arr[:n_eval] != 0, v_att, -v_att).astype(np.float32)
        return p_np, v_stm

    def _find_mate_in_3(self, arr, is_attacker, n_hist, budget_sec):
        self.s_i8[0:81] = arr
        dl = time.perf_counter() + budget_sec
        mv, sc, _, ab = search_root_packed(
            3, MATE_BOUND - 200, MATE_BOUND - 199,
            is_attacker, -30, n_hist, self.use_nnue, 0, dl,
            self.s_i8, self.s_i16, self.s_i32, self.s_u64, self.s_f32, self.w_f32,
        )
        if ab == 0 and int(mv) >= 0 and int(sc) >= MATE_BOUND - 200:
            return int(mv)
        return -1

    def _opponent_mate_in_3_state(self, arr, mv, is_attacker, n_hist, budget_sec):
        """Tri-state exact check after our move `mv`: 1=PROVEN_MATE, 0=PROVEN_SAFE, -1=TIMEOUT_UNKNOWN.
        Explicitly checks ALL 1-ply opponent wins (including n_moves==1!) before calling search_root_packed."""
        self.s_i8[0:81] = arr
        h0, h1, ksq, na, nd = init_bb_packed(self.s_i8, self.s_i32, self.s_f32, self.w_f32)
        h0, h1 = np.uint64(h0), np.uint64(h1)
        _, nh0, nh1, nksq, na2, nd2 = apply_move_packed(
            int(mv), 0, h0, h1, ksq, na, nd, False, self.s_i8, self.s_i32, self.s_f32, self.w_f32
        )
        if (is_attacker and nksq == -1) or (not is_attacker and ((nksq >= 0 and IS_EDGE[nksq] == 1) or na2 < 2)):
            return 0
        opp_att = not is_attacker
        post_h = np.uint64(nh0) if opp_att else np.uint64(nh1)
        for idx in range(n_hist):
            if self.s_u64[O64_HIST + idx] == post_h:
                return 0
        post_arr = self.s_i8[0:81].copy()

        # search_root_packed returns sc=0 when n_moves==1, so handle single-reply positions explicitly.
        nm_opp = generate_moves_packed(nksq, opp_att, O16_MOVES, self.s_i32, self.s_i16)
        if nm_opp == 0:
            return 0
        nh0_u = np.uint64(nh0)
        nh1_u = np.uint64(nh1)
        for i in range(nm_opp):
            omv = int(self.s_i16[O16_MOVES + i])
            nc2, _, _, nksq2, na3, _ = apply_move_packed(
                omv, 1, nh0_u, nh1_u, nksq, na2, nd2, False, self.s_i8, self.s_i32, self.s_f32, self.w_f32
            )
            undo_move_packed(omv, 1, nc2, self.s_i8, self.s_i32)
            if (opp_att and nksq2 == -1) or ((not opp_att) and ((nksq2 >= 0 and IS_EDGE[nksq2] == 1) or na3 < 2)):
                return 1
        if nm_opp == 1:
            omv = int(self.s_i16[O16_MOVES])
            apply_move_packed(
                omv, 0, nh0_u, nh1_u, nksq, na2, nd2, False, self.s_i8, self.s_i32, self.s_f32, self.w_f32
            )
            nh0_2, nh1_2, nksq2, na3, nd3 = init_bb_packed(self.s_i8, self.s_i32, self.s_f32, self.w_f32)
            self.s_f32[OF32_ACC + NNUE_H1 : OF32_ACC + 2 * NNUE_H1] = self.s_f32[OF32_ACC : OF32_ACC + NNUE_H1]
            # Append post_h so range(n_hist_post - 1) includes cur_hash in repetition checks.
            if n_hist < MAX_HIST:
                self.s_u64[O64_HIST + n_hist] = post_h
                n_hist_post = n_hist + 1
            else:
                self.s_u64[O64_HIST : O64_HIST + MAX_HIST - 1] = self.hist_u64[1:MAX_HIST]
                self.s_u64[O64_HIST + MAX_HIST - 1] = post_h
                n_hist_post = MAX_HIST
            self.s_u64[O64_PATH] = post_h
            self.s_u64[O64_NODES] = np.uint64(0)
            self.s_i8[O8_ABORT] = np.int8(0)
            dl = time.perf_counter() + budget_sec
            try:
                sc = -pvs_search_packed(
                    np.uint64(nh0_2), np.uint64(nh1_2), nksq2, na3, nd3,
                    2, -(MATE_BOUND - 199), -(MATE_BOUND - 200),
                    is_attacker, 1, -30, 3, omv, n_hist_post, self.use_nnue, 0, dl,
                    self.s_i8, self.s_i16, self.s_i32, self.s_u64, self.s_f32, self.w_f32,
                )
            finally:
                self.s_u64[O64_HIST : O64_HIST + n_hist] = self.hist_u64[:n_hist]
            if self.s_i8[O8_ABORT] != 0:
                return -1
            return 1 if int(sc) >= MATE_BOUND - 200 else 0

        if n_hist < MAX_HIST:
            self.s_u64[O64_HIST + n_hist] = post_h
            n_hist_post = n_hist + 1
        else:
            self.s_u64[O64_HIST : O64_HIST + MAX_HIST - 1] = self.hist_u64[1:MAX_HIST]
            self.s_u64[O64_HIST + MAX_HIST - 1] = post_h
            n_hist_post = MAX_HIST
        self.s_i8[0:81] = post_arr
        dl = time.perf_counter() + budget_sec
        try:
            _, sc, _, ab = search_root_packed(
                3, MATE_BOUND - 200, MATE_BOUND - 199,
                opp_att, -30, n_hist_post, self.use_nnue, 0, dl,
                self.s_i8, self.s_i16, self.s_i32, self.s_u64, self.s_f32, self.w_f32,
            )
        finally:
            self.s_u64[O64_HIST : O64_HIST + n_hist] = self.hist_u64[:n_hist]
        if ab != 0:
            return -1
        return 1 if int(sc) >= MATE_BOUND - 200 else 0

    def _reset_game_state(self, is_attacker):
        super()._reset_game_state(is_attacker)
        self.low_perf_streak = 0

    def _choose_move(self, board_2d, is_attacker):
        t0 = time.perf_counter()
        arr = board_to_array(board_2d)
        if self._detect_new_game(is_attacker, arr):
            self._reset_game_state(is_attacker)
            self.low_perf_streak = 0

        if not self.use_gpu:
            self.remaining_budget = max(0.0, self.remaining_budget - (time.perf_counter() - t0))
            return super()._choose_move(board_2d, is_attacker)

        cur_hash = compute_zobrist(arr, is_attacker, ZOBRIST_TABLE)
        if not self.game_history or self.game_history[-1] != cur_hash:
            self.game_history.append(cur_hash)

        n_hist = min(len(self.game_history), MAX_HIST)
        for idx in range(n_hist):
            h = self.game_history[len(self.game_history) - n_hist + idx]
            self.hist_u64[idx] = h
            self.s_u64[O64_HIST + idx] = h

        self.node_n[0] = np.int32(0)
        self.node_n_edges[0] = np.int16(0)
        self.node_first_edge[0] = np.int32(-1)

        self.s_i8[0:81] = arr
        h0, h1, ksq, na, nd = init_bb_packed(self.s_i8, self.s_i32, self.s_f32, self.w_f32)
        h0, h1 = np.uint64(h0), np.uint64(h1)
        nm = generate_moves_packed(ksq, is_attacker, O16_MOVES, self.s_i32, self.s_i16)
        if nm == 0:
            return [[0, 0], [0, 0]]
        first_legal_mv = int(self.s_i16[O16_MOVES])
        if nm == 1:
            self._finalize_move(arr, first_legal_mv, is_attacker, t0)
            return [[first_legal_mv // 81 // 9, (first_legal_mv // 81) % 9], [(first_legal_mv % 81) // 9, (first_legal_mv % 81) % 9]]
        legal_set = {int(self.s_i16[O16_MOVES + i]) for i in range(nm)}

        # 1. Exact 1-ply immediate win (0 ms)
        for i in range(nm):
            mv = int(self.s_i16[O16_MOVES + i])
            n_caps, _, _, nksq, na2, _ = apply_move_packed(
                mv, 0, h0, h1, ksq, na, nd, False, self.s_i8, self.s_i32, self.s_f32, self.w_f32
            )
            undo_move_packed(mv, 0, n_caps, self.s_i8, self.s_i32)
            if (is_attacker and nksq == -1) or (not is_attacker and ((nksq >= 0 and IS_EDGE[nksq] == 1) or na2 < 2)):
                self.last_eval = WIN_SCORE - 1
                self._finalize_move(arr, mv, is_attacker, t0)
                return [[mv // 81 // 9, (mv // 81) % 9], [(mv % 81) // 9, (mv % 81) % 9]]

        # Immediate wins were checked above; an exhausted clock needs no neural evaluation.
        if self.remaining_budget <= 0.02:
            mv = first_legal_mv
            self._finalize_move(arr, mv, is_attacker, t0)
            from_sq, to_sq = divmod(mv, 81)
            return [[from_sq // 9, from_sq % 9], [to_sq // 9, to_sq % 9]]

        # 2. Root Deterministic 3-Ply Mate-Only Guard (<= 5.5ms, gated by remaining_budget > 2.0s)
        if self.enable_mate_guard and self.remaining_budget > 2.0:
            mate_mv = self._find_mate_in_3(arr, is_attacker, n_hist, self.mate_guard_sec * 0.45)
            if mate_mv >= 0 and mate_mv in legal_set:
                self.mate_hits += 1
                self.last_eval = WIN_SCORE - 3
                self._finalize_move(arr, mate_mv, is_attacker, t0)
                return [[mate_mv // 81 // 9, (mate_mv // 81) % 9], [(mate_mv % 81) // 9, (mate_mv % 81) % 9]]

        soft_time, hard_time = self._allocate_time()
        deadline = t0 + soft_time
        hard_deadline = min(t0 + hard_time, t0 + max(0.0, self.remaining_budget - 0.005))
        # Strict zero-sum repetition value (0.0): beat dynamic contempt +26.1 Elo in 40g same-weights H2H!
        contempt_v = 0.0

        # 3. Batched GPU PUCT MCTS (entire GPU path protected by seamless hot-failover to PVS-NNUE CPU!)
        B = self.batch_size
        n_sims = 0
        stop_m = self.stop_margin_s
        is_emergency = (hard_time <= stop_m + 0.005) or (self.remaining_budget <= 1.2)
        est_batch_s = max(float(getattr(self, "full_batch_s", 0.002)), 1.5 * float(self.gpu_batch_ms) / 1000.0, 0.001)
        fin_reserve_s = 0.002

        # On every move, skip root inference if it and finalization cannot fit before the hard deadline.
        root_reserve = est_batch_s + fin_reserve_s
        if time.perf_counter() + root_reserve >= hard_deadline:
            self._finalize_move(arr, first_legal_mv, is_attacker, t0)
            return [[first_legal_mv // 81 // 9, (first_legal_mv // 81) % 9], [(first_legal_mv % 81) // 9, (first_legal_mv % 81) % 9]]

        self.node_top[0] = 1
        self.edge_top[0] = 0
        self.node_state[0] = MCTS_NODE_UNEXPANDED
        self.node_n[0] = 0
        mcts_encode_board_10x9x9_into(arr, is_attacker, self.b_feats, 0)
        self.b_turns[0] = np.int8(1 if is_attacker else 0)
        t_search0 = time.perf_counter()
        try:
            p_root, _ = self._gpu_eval_batch(1, self.b_turns)
            mcts_mcts_expand_node(
                0, arr, is_attacker, p_root[0],
                self.node_state, self.node_first_edge, self.node_n_edges, self.node_term_val,
                self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                self.edge_top, self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
            )

            while True:
                now = time.perf_counter()
                if self.node_top[0] >= MCTS_MAX_NODES - B - 4 or self.edge_top[0] >= MCTS_MAX_EDGES - 150 * B:
                    break
                if is_emergency:
                    if now + est_batch_s + fin_reserve_s >= hard_deadline:
                        break
                    if n_sims > 0 and now >= deadline:
                        break
                else:
                    if now >= hard_deadline - stop_m:
                        break
                    if now >= deadline:
                        e0 = int(self.node_first_edge[0])
                        ne = int(self.node_n_edges[0])
                        if ne >= 2 and n_sims >= 256:
                            ns = self.edge_n[e0 : e0 + ne]
                            top2 = np.partition(ns, -2)[-2:]
                            if top2[1] >= top2[0] * 1.45 or now >= t0 + soft_time * 1.35:
                                break
                        else:
                            break

                n_ev = mcts_mcts_collect_batch(
                    B, arr, is_attacker, contempt_v, self.c_puct, self.fpu_red,
                    self.hist_u64, n_hist,
                    self.node_state, self.node_first_edge, self.node_n_edges, self.node_n, self.node_term_val,
                    self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                    self.node_top,
                    self.b_feats, self.b_boards, self.b_turns, self.b_leaf_nid, self.b_leaf_term, self.b_leaf_tv,
                    self.b_path_edges, self.b_path_len, self.path_u64,
                    self.s_i8, self.s_i32, self.s_f32, self.w_f32,
                )
                if n_ev > 0:
                    p_np, v_stm = self._gpu_eval_batch(n_ev, self.b_turns)
                else:
                    p_np = np.zeros((1, MCTS_POLICY_SIZE), dtype=np.float32)
                    v_stm = np.zeros(1, dtype=np.float32)

                mcts_mcts_finish_batch(
                    B, p_np, v_stm,
                    self.node_state, self.node_first_edge, self.node_n_edges, self.node_n, self.node_term_val,
                    self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                    self.edge_top,
                    self.b_boards, self.b_turns, self.b_leaf_nid, self.b_leaf_term, self.b_leaf_tv,
                    self.b_path_edges, self.b_path_len,
                    self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
                )
                n_sims += B
        except Exception:
            # Release GPU first, then deduct FULL GPU + cleanup elapsed wall time before CPU fallback!
            self._release_gpu()
            self.remaining_budget = max(0.0, self.remaining_budget - (time.perf_counter() - t0))
            return super()._choose_move(board_2d, is_attacker)

        search_dt = time.perf_counter() - t_search0
        self._monitor_throughput(n_sims, search_dt)

        e0 = int(self.node_first_edge[0])
        ne = int(self.node_n_edges[0])
        if e0 < 0 or ne <= 0:
            self._finalize_move(arr, first_legal_mv, is_attacker, t0)
            return [[first_legal_mv // 81 // 9, (first_legal_mv // 81) % 9], [(first_legal_mv % 81) // 9, (first_legal_mv % 81) % 9]]

        best_e = e0
        best_key = (-1, -1e9, -1e9)
        for i in range(ne):
            ei = e0 + i
            en = int(self.edge_n[ei])
            q = float(self.edge_w[ei]) / float(en) if en > 0 else -2.0
            key = (en, q, float(self.edge_prior[ei]))
            if key > best_key:
                best_key = key
                best_e = ei

        best_move = int(self.edge_move[best_e])
        best_q = float(self.edge_w[best_e]) / float(max(1, int(self.edge_n[best_e])))

        # 4. Post-MCTS Deterministic 4-Ply Blunder Guard (tri-state safe proof: only switch to PROVEN_SAFE==0!)
        if self.enable_mate_guard and (self.remaining_budget - (time.perf_counter() - t0)) > 2.0 and ne >= 2 and n_sims > 0:
            if self._opponent_mate_in_3_state(arr, best_move, is_attacker, n_hist, self.mate_guard_sec * 0.22) == 1:
                ns = self.edge_n[e0 : e0 + ne]
                order = np.argsort(-ns)[:4]
                for off in order:
                    alt_mv = int(self.edge_move[e0 + int(off)])
                    if alt_mv == best_move or alt_mv not in legal_set:
                        continue
                    if self._opponent_mate_in_3_state(arr, alt_mv, is_attacker, n_hist, self.mate_guard_sec * 0.16) == 0:
                        self.blunder_saves += 1
                        best_move = alt_mv
                        alt_ei = e0 + int(off)
                        best_q = float(self.edge_w[alt_ei]) / float(max(1, int(self.edge_n[alt_ei])))
                        break

        p_cl = max(0.01, min(0.99, 0.5 * (best_q + 1.0)))
        self.last_eval = int(520.0 * math.log(p_cl / (1.0 - p_cl)))
        self._finalize_move(arr, best_move, is_attacker, t0)
        from_sq = best_move // 81
        to_sq = best_move % 81
        return [[from_sq // 9, from_sq % 9], [to_sq // 9, to_sq % 9]]
