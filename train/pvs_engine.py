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


@njit
def apply_move(board, move, cap_sq_buf, cap_piece_buf):
    """Standalone board-only apply_move helper for external scripts & tests."""
    s_i8 = np.zeros(O8_ABORT + 1, dtype=np.int8)
    for sq in range(81):
        s_i8[sq] = board[sq]
    s_i32 = np.zeros(64, dtype=np.int32)
    s_f32 = np.zeros(OF32_ACC + 2 * NNUE_H1, dtype=np.float32)
    w_f32 = np.zeros(OW_TOTAL, dtype=np.float32)
    n_caps, _, _, _, _, _ = apply_move_packed(
        int(move), 0, np.uint64(0), np.uint64(0), -1, 0, 0, False,
        s_i8, s_i32, s_f32, w_f32,
    )
    for sq in range(81):
        board[sq] = s_i8[sq]
    for i in range(n_caps):
        cap_sq_buf[i] = s_i8[O8_CAP_SQ + i]
        cap_piece_buf[i] = s_i8[O8_CAP_PC + i]
    return n_caps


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


class Player:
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
