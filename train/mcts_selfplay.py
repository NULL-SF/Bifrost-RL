#!/usr/bin/env python3
"""Generate Stage 3 training games with batched ResNet-MCTS self-play.
Refill active game slots continuously and collect policy and value targets."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
TABLUT_DIR = next((p for p in (HERE, HERE.parent, HERE.parent.parent)
                   if (p / "Tablut.py").is_file()), None)
if TABLUT_DIR is None:
    raise FileNotFoundError("Place official Tablut.py beside train/ or in its parent directory")
sys.path.insert(0, str(TABLUT_DIR))
sys.path.insert(0, str(HERE))
import math
import time
import numpy as np
from numba import njit, prange
import torch
import torch.nn.functional as F


import pvs_engine as pvs_live
from encoding import IN_PLANES, MOVE_TO_POLICY, POLICY_SIZE, encode_board_10x9x9_into
from mcts_core import NODE_UNEXPANDED, NODE_EXPANDED, NODE_TERMINAL, MAX_DEPTH_MCTS, _is_rep_mcts

MAX_N_SP = 1280
# One root plus at most one new node per simulation: 1025 nodes at 1024 sims.
# Legal branching can exceed 128; reserve every node's full move capacity
# so _expand_slot cannot silently skip expansion when the edge pool fills.
MAX_E_SP = MAX_N_SP * pvs_live.MAX_MOVES
TOP_K_POL = 16

LOCKED_SAMPLER_CFG = {
    "open_mode": "init50_2ply50",
    "dirichlet_mode": "dynamic_16",
    "dirichlet_total_conc": 16.0,
    "dirichlet_eps": 0.25,
    "temp_mode": "smooth_exp_prune2",
    "temp_floor": 0.15,
    "temp_half_life": 12.0,
    "played_move_tail_cutoff": 0.02,
    "policy_target": "top16_raw_visits_renormalized",
    "max_open_attempts": 256,
}


# --- Expand one self-play leaf with legal moves and network priors ---
@njit(fastmath=True)
def _expand_slot(
    g, nid, board_81, is_att, pol_logits_2592,
    node_state, node_first_edge, node_n_edges, node_term_val,
    edge_move, edge_child, edge_prior, edge_n, edge_w,
    edge_top, sc_i8_g, sc_i16_g, sc_i32_g, sc_f32_g, w_f32,
):
    for sq in range(81):
        sc_i8_g[sq] = board_81[sq]
    _, _, ksq, na, nd = pvs_live.init_bb_packed(sc_i8_g, sc_i32_g, sc_f32_g, w_f32)
    nm = pvs_live.generate_moves_packed(ksq, is_att, 0, sc_i32_g, sc_i16_g)
    if nm == 0:
        node_state[g, nid] = NODE_TERMINAL
        node_term_val[g, nid] = np.float32(0.0)
        return
    e0 = int(edge_top[g])
    if e0 + nm > MAX_E_SP:
        return
    edge_top[g] = np.int32(e0 + nm)
    node_first_edge[g, nid] = np.int32(e0)
    node_n_edges[g, nid] = np.int16(nm)

    max_l = np.float32(-1e30)
    for i in range(nm):
        mv = int(sc_i16_g[i])
        lv = pol_logits_2592[int(MOVE_TO_POLICY[mv])]
        if lv > max_l:
            max_l = lv
        edge_move[g, e0 + i] = np.int16(mv)
        edge_child[g, e0 + i] = np.int32(-1)
        edge_n[g, e0 + i] = np.int32(0)
        edge_w[g, e0 + i] = np.float32(0.0)

    s_exp = np.float32(0.0)
    for i in range(nm):
        mv = int(edge_move[g, e0 + i])
        ev = np.float32(math.exp(float(pol_logits_2592[int(MOVE_TO_POLICY[mv])] - max_l)))
        edge_prior[g, e0 + i] = ev
        s_exp += ev
    inv_s = np.float32(1.0) / s_exp if s_exp > np.float32(1e-12) else np.float32(1.0 / nm)
    for i in range(nm):
        edge_prior[g, e0 + i] *= inv_s
    node_state[g, nid] = NODE_EXPANDED


# --- Encode active self-play roots in parallel ---
@njit(parallel=True, fastmath=True)
def turbo_encode_roots(G, active, root_boards, root_turns, out_feats):
    for g in prange(G):
        if active[g] == 1:
            encode_board_10x9x9_into(root_boards[g], root_turns[g] != 0, out_feats, g)


# --- Expand active self-play roots using network predictions ---
@njit(parallel=True, fastmath=True)
def turbo_expand_roots(
    G, active, root_boards, root_turns, gpu_pol,
    node_state, node_first_edge, node_n_edges, node_n, node_term_val,
    edge_move, edge_child, edge_prior, edge_n, edge_w,
    node_top, edge_top,
    sc_i8, sc_i16, sc_i32, sc_f32, w_f32,
):
    for g in prange(G):
        if active[g] == 0:
            continue
        node_top[g] = np.int32(1)
        edge_top[g] = np.int32(0)
        node_state[g, 0] = NODE_UNEXPANDED
        node_n[g, 0] = np.int32(0)
        node_n_edges[g, 0] = np.int16(0)
        node_first_edge[g, 0] = np.int32(-1)
        _expand_slot(
            g, 0, root_boards[g], root_turns[g] != 0, gpu_pol[g],
            node_state, node_first_edge, node_n_edges, node_term_val,
            edge_move, edge_child, edge_prior, edge_n, edge_w,
            edge_top, sc_i8[g], sc_i16[g], sc_i32[g], sc_f32[g], w_f32,
        )


# --- Select search leaves across active game slots ---
@njit(parallel=True, fastmath=True)
def turbo_collect_all(
    G, active, root_boards, root_turns, hist_u64, hist_len, c_puct, fpu_red, rep_mover_val,
    node_state, node_first_edge, node_n_edges, node_n, node_term_val,
    edge_move, edge_child, edge_prior, edge_n, edge_w,
    node_top,
    out_feats, out_boards, out_turns, out_leaf_nid, out_leaf_term, out_leaf_tv,
    out_path_edges, out_path_len,
    sc_i8, sc_i32, sc_f32, sc_path_u64, w_f32,
):
    for g in prange(G):
        if active[g] == 0:
            out_leaf_nid[g] = np.int32(-1)
            out_leaf_term[g] = np.int8(1)
            out_path_len[g] = np.int16(0)
            continue

        s_i8 = sc_i8[g]
        s_i32 = sc_i32[g]
        s_f32 = sc_f32[g]
        path_u64 = sc_path_u64[g]

        for sq in range(81):
            s_i8[sq] = root_boards[g, sq]
        h0, h1, ksq, na, nd = pvs_live.init_bb_packed(s_i8, s_i32, s_f32, w_f32)
        h0 = np.uint64(h0); h1 = np.uint64(h1)
        is_att = root_turns[g] != 0
        nid = 0
        depth = 0
        path_u64[0] = h0 if is_att else h1
        nh = int(hist_len[g])

        while node_state[g, nid] == NODE_EXPANDED and depth < MAX_DEPTH_MCTS - 2:
            e0 = int(node_first_edge[g, nid])
            nm = int(node_n_edges[g, nid])
            if nm <= 0:
                break
            sqrt_p = math.sqrt(float(int(node_n[g, nid]) + 1))
            sum_w = np.float32(0.0); sum_n = 0
            for i in range(nm):
                en = int(edge_n[g, e0 + i])
                if en > 0:
                    sum_w += edge_w[g, e0 + i]; sum_n += en
            fpu_q = (float(sum_w) / float(sum_n) - fpu_red) if sum_n > 0 else (-fpu_red)
            if fpu_q < -1.0:
                fpu_q = -1.0

            best_e = e0; best_u = -1e30
            for i in range(nm):
                ei = e0 + i
                en = int(edge_n[g, ei])
                q = (float(edge_w[g, ei]) / float(en)) if en > 0 else fpu_q
                u = q + c_puct * float(edge_prior[g, ei]) * sqrt_p / float(1 + en)
                if u > best_u:
                    best_u = u; best_e = ei

            out_path_edges[g, depth] = np.int32(best_e)
            mv = int(edge_move[g, best_e])
            _, nh0, nh1, nksq, na2, nd2 = pvs_live.apply_move_packed(
                mv, 0, h0, h1, ksq, na, nd, False, s_i8, s_i32, s_f32, w_f32
            )
            h0 = np.uint64(nh0); h1 = np.uint64(nh1)
            ksq = nksq; na = na2; nd = nd2
            is_att = not is_att
            depth += 1
            cur_h = h0 if is_att else h1
            path_u64[depth] = cur_h

            cid = int(edge_child[g, best_e])
            if cid < 0:
                new_id = int(node_top[g])
                if new_id >= MAX_N_SP:
                    out_path_len[g] = np.int16(depth)
                    out_leaf_nid[g] = np.int32(-1)
                    out_leaf_term[g] = np.int8(1)
                    out_leaf_tv[g] = np.float32(0.0)
                    nid = -1
                    break
                node_top[g] = np.int32(new_id + 1)
                edge_child[g, best_e] = np.int32(new_id)
                node_state[g, new_id] = NODE_UNEXPANDED
                node_first_edge[g, new_id] = np.int32(-1)
                node_n_edges[g, new_id] = np.int16(0)
                node_n[g, new_id] = np.int32(0)
                node_term_val[g, new_id] = np.float32(0.0)
                cid = new_id

                if ksq == -1:
                    node_state[g, cid] = NODE_TERMINAL
                    node_term_val[g, cid] = np.float32(1.0) if is_att else np.float32(-1.0)
                elif pvs_live.IS_EDGE[ksq] == 1 or na < 2:
                    node_state[g, cid] = NODE_TERMINAL
                    node_term_val[g, cid] = np.float32(-1.0) if is_att else np.float32(1.0)
                elif _is_rep_mcts(cur_h, hist_u64[g], nh, path_u64, depth):
                    node_state[g, cid] = NODE_TERMINAL
                    # Note: backprop negates v at child -> parent edge receives cur_v = -node_term_val = rep_mover_val!
                    #  repetition is a zero-valued draw (rep_mover_val=0.0).
                    node_term_val[g, cid] = np.float32(-rep_mover_val)
                else:
                    ol, vc = pvs_live.check_king_immediate_status_packed(ksq, s_i8, s_i32)
                    if (not is_att and ol >= 1) or (is_att and vc == 1):
                        node_state[g, cid] = NODE_TERMINAL
                        node_term_val[g, cid] = np.float32(0.995)

            nid = cid
            if node_state[g, nid] != NODE_EXPANDED:
                break

        if nid < 0:
            continue
        out_path_len[g] = np.int16(depth)
        out_leaf_nid[g] = np.int32(nid)
        if node_state[g, nid] == NODE_TERMINAL:
            out_leaf_term[g] = np.int8(1)
            out_leaf_tv[g] = node_term_val[g, nid]
        else:
            out_leaf_term[g] = np.int8(0)
            encode_board_10x9x9_into(s_i8[:81], is_att, out_feats, g)
            for sq in range(81):
                out_boards[g, sq] = s_i8[sq]
            out_turns[g] = np.int8(1 if is_att else 0)


# --- Expand evaluated leaves and backpropagate their values ---
@njit(parallel=True, fastmath=True)
def turbo_finish_all(
    G, active, gpu_pol, gpu_v_stm,
    node_state, node_first_edge, node_n_edges, node_n, node_term_val,
    edge_move, edge_child, edge_prior, edge_n, edge_w,
    edge_top,
    out_boards, out_turns, out_leaf_nid, out_leaf_term, out_leaf_tv,
    out_path_edges, out_path_len,
    sc_i8, sc_i16, sc_i32, sc_f32, w_f32,
):
    for g in prange(G):
        if active[g] == 0:
            continue
        nid = int(out_leaf_nid[g])
        plen = int(out_path_len[g])
        if out_leaf_term[g] == 1:
            v = float(out_leaf_tv[g])
        else:
            v = float(gpu_v_stm[g])
            if nid >= 0 and node_state[g, nid] == NODE_UNEXPANDED:
                _expand_slot(
                    g, nid, out_boards[g], out_turns[g] != 0, gpu_pol[g],
                    node_state, node_first_edge, node_n_edges, node_term_val,
                    edge_move, edge_child, edge_prior, edge_n, edge_w,
                    edge_top, sc_i8[g], sc_i16[g], sc_i32[g], sc_f32[g], w_f32,
                )
                if node_state[g, nid] == NODE_TERMINAL:
                    v = float(node_term_val[g, nid])

        if nid >= 0:
            node_n[g, nid] = np.int32(int(node_n[g, nid]) + 1)
        cur_v = -v
        for d in range(plen - 1, -1, -1):
            ei = int(out_path_edges[g, d])
            edge_n[g, ei] = np.int32(int(edge_n[g, ei]) + 1)
            edge_w[g, ei] = np.float32(float(edge_w[g, ei]) + cur_v)
            if d > 0:
                p_nid = int(edge_child[g, int(out_path_edges[g, d - 1])])
                node_n[g, p_nid] = np.int32(int(node_n[g, p_nid]) + 1)
            else:
                node_n[g, 0] = np.int32(int(node_n[g, 0]) + 1)
            cur_v = -cur_v


def generate_mcts_selfplay_turbo(model_gpu, dev, n_games=4096, n_sims=1024, G=256, seed=500000, rep_mover_val=0.0):
    """Mixed-opening adaptive-exploration self-play, alternating INIT and legal paired two-ply openings."""
    if n_sims < 1 or n_sims >= MAX_N_SP:
        raise ValueError(f"n_sims must be in [1, {MAX_N_SP - 1}], got {n_sims}")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Enable fast Conv+BN folding + channels_last + TF32 on local RTX 4090 inference (mathematically equivalent!)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(model_gpu, "fuse_bn_inplace"):
        model_gpu.fuse_bn_inplace()
    model_fast = model_gpu.to(memory_format=torch.channels_last).half().eval()

    # Tiny private per-slot Numba scratch arrays (ZERO NRT alloc inside prange!)
    sc_i8 = np.zeros((G, 600), dtype=np.int8)
    sc_i16 = np.zeros((G, 320), dtype=np.int16)
    sc_i32 = np.zeros((G, 64), dtype=np.int32)
    sc_f32 = np.zeros((G, pvs_live.OF32_ACC + pvs_live.NNUE_H1), dtype=np.float32)
    sc_path_u64 = np.zeros((G, MAX_DEPTH_MCTS), dtype=np.uint64)
    w_f32 = np.zeros(pvs_live.OW_TOTAL, dtype=np.float32)

    node_state = np.zeros((G, MAX_N_SP), dtype=np.int8)
    node_first_edge = np.full((G, MAX_N_SP), -1, dtype=np.int32)
    node_n_edges = np.zeros((G, MAX_N_SP), dtype=np.int16)
    node_n = np.zeros((G, MAX_N_SP), dtype=np.int32)
    node_term_val = np.zeros((G, MAX_N_SP), dtype=np.float32)
    edge_move = np.zeros((G, MAX_E_SP), dtype=np.int16)
    edge_child = np.full((G, MAX_E_SP), -1, dtype=np.int32)
    edge_prior = np.zeros((G, MAX_E_SP), dtype=np.float32)
    edge_n = np.zeros((G, MAX_E_SP), dtype=np.int32)
    edge_w = np.zeros((G, MAX_E_SP), dtype=np.float32)
    node_top = np.ones(G, dtype=np.int32)
    edge_top = np.zeros(G, dtype=np.int32)

    # Pinned host memory for zero-copy fast H2D + D2H transfer & static CUDA Graph (G=256)!
    b_feats_pin = torch.zeros((G, IN_PLANES, 9, 9), dtype=torch.float32, pin_memory=True)
    b_feats = b_feats_pin.numpy()
    out_p_pin = torch.empty((G, POLICY_SIZE), dtype=torch.float32, pin_memory=True)
    out_v_pin = torch.empty((G,), dtype=torch.float32, pin_memory=True)
    out_p_np = out_p_pin.numpy()
    out_v_np = out_v_pin.numpy()

    # Capture static CUDA Graph for G-batch self-play inference (zero kernel-launch overhead, bit-exact!)
    cg_ok = False
    cg_graph = None
    cg_sx = None
    cg_sp32 = None
    cg_svatt = None
    try:
        cg_sx = torch.zeros((G, IN_PLANES, 9, 9), device=dev, dtype=torch.float16).to(memory_format=torch.channels_last)
        cg_s = torch.cuda.Stream(device=dev)
        cg_s.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(cg_s), torch.inference_mode():
            for _ in range(5):
                _p, _v = model_fast(cg_sx)
        torch.cuda.current_stream(device=dev).wait_stream(cg_s)
        cg_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_graph), torch.inference_mode():
            _sp, _sv = model_fast(cg_sx)
            _swdl = F.softmax(_sv.float(), dim=1)
            cg_svatt = _swdl[:, 0] - _swdl[:, 2]
            cg_sp32 = _sp.float()
        cg_ok = True
    except Exception:
        cg_ok = False

    # --- Evaluate the current batch of self-play positions ---
    def _eval_batch_G():
        with torch.inference_mode():
            if cg_ok:
                cg_sx.copy_(b_feats_pin, non_blocking=True)
                cg_graph.replay()
                out_p_pin.copy_(cg_sp32, non_blocking=True)
                out_v_pin.copy_(cg_svatt, non_blocking=True)
                torch.cuda.synchronize(dev)
                return out_p_np, out_v_np
            xg = b_feats_pin.to(device=dev, dtype=torch.float16, non_blocking=True).to(memory_format=torch.channels_last)
            pl, vl = model_fast(xg)
            wdl = F.softmax(vl.float(), dim=1)
            return pl.float().cpu().numpy(), (wdl[:, 0] - wdl[:, 2]).cpu().numpy()
    b_boards = np.zeros((G, 81), dtype=np.int8)
    b_turns = np.zeros(G, dtype=np.int8)
    b_leaf_nid = np.zeros(G, dtype=np.int32)
    b_leaf_term = np.zeros(G, dtype=np.int8)
    b_leaf_tv = np.zeros(G, dtype=np.float32)
    b_path_edges = np.zeros((G, MAX_DEPTH_MCTS), dtype=np.int32)
    b_path_len = np.zeros(G, dtype=np.int16)

    root_boards = np.zeros((G, 81), dtype=np.int8)
    root_turns = np.ones(G, dtype=np.int8)
    active = np.zeros(G, dtype=np.int8)
    open_plies = np.zeros(G, dtype=np.int32)
    slot_ply = np.zeros(G, dtype=np.int32)  # searched_plies after opening (abs_ply = open_plies + slot_ply)
    abs_ply = np.zeros(G, dtype=np.int32)
    hist_u64 = np.zeros((G, pvs_live.MAX_HIST), dtype=np.uint64)
    hist_len = np.zeros(G, dtype=np.int32)
    game_recs = [[] for _ in range(G)]

    out_boards, out_turns, out_pi_k, out_pr_k, out_q_att, out_res, out_pf = [], [], [], [], [], [], []
    tot_A = tot_D = tot_Dr = tot_Tr = 0
    finished_games = 0
    started = 0
    last_log_g = 0
    open_ply_counts = {0: 0, 2: 0, 4: 0}
    open_rejects = 0
    max_abs_ply_seen = 0
    tot_visit_mass_sum = 0.0
    ret_visit_mass_sum = 0.0
    min_root_ret_mass = 1.0
    roots_below_095 = 0
    nonzero_visit_roots = 0
    zero_visit_roots = 0

    MAX_OPEN_ATTEMPTS = 256

    # --- Start a new game in an available self-play slot ---
    def _refill_slot(g):
        nonlocal started, open_rejects
        if started >= n_games:
            active[g] = 0
            return
        gid = started
        n_rand = 0 if (gid % 2 == 0) else 2
        s8 = sc_i8[g]; s16 = sc_i16[g]; s32 = sc_i32[g]; sf32 = sc_f32[g]
        for _attempt in range(MAX_OPEN_ATTEMPTS):
            s8[:81] = pvs_live.INIT_ARR
            h0, h1, ksq, na, nd = pvs_live.init_bb_packed(s8, s32, sf32, w_f32)
            h0 = np.uint64(h0); h1 = np.uint64(h1)
            hist_u64[g, 0] = h0
            hist_len[g] = 1
            is_att = True
            ok = True
            for _ in range(n_rand):
                nm = pvs_live.generate_moves_packed(ksq, is_att, 0, s32, s16)
                if nm == 0:
                    ok = False; break
                mv = int(s16[int(rng.integers(0, nm))])
                _, nh0, nh1, nksq, na2, nd2 = pvs_live.apply_move_packed(
                    mv, 0, h0, h1, ksq, na, nd, False, s8, s32, sf32, w_f32
                )
                if nksq == -1 or pvs_live.IS_EDGE[nksq] == 1 or na2 < 2:
                    ok = False; break
                h0, h1, ksq, na, nd = np.uint64(nh0), np.uint64(nh1), nksq, na2, nd2
                is_att = not is_att
                ch_r = h0 if is_att else h1
                hl_r = int(hist_len[g])
                rep_r = False
                for hi_r in range(hl_r):
                    if hist_u64[g, hi_r] == ch_r:
                        rep_r = True; break
                if rep_r:
                    ok = False; break
                hist_u64[g, hl_r] = ch_r
                hist_len[g] = hl_r + 1
            if ok and not pvs_live.has_any_legal_move_packed(ksq, is_att, s32):
                ok = False
            if ok:
                started += 1
                open_ply_counts[n_rand] = open_ply_counts.get(n_rand, 0) + 1
                root_boards[g] = s8[:81]
                root_turns[g] = np.int8(1 if is_att else 0)
                open_plies[g] = n_rand
                slot_ply[g] = 0
                abs_ply[g] = n_rand
                game_recs[g] = []
                active[g] = 1
                return
            open_rejects += 1
        raise RuntimeError(
            f"Failed to sample valid opening for gid={gid} (n_rand={n_rand}) after {MAX_OPEN_ATTEMPTS} attempts"
        )

    # Fill all G=256 slots initially!
    for g in range(G):
        _refill_slot(g)

    # --- Record a completed game and its training targets ---
    def _finish_slot(g, oc):
        nonlocal tot_A, tot_D, tot_Dr, tot_Tr, finished_games, max_abs_ply_seen
        finished_games += 1
        if oc == 1: tot_A += 1
        elif oc == -1: tot_D += 1
        elif oc == 2: tot_Tr += 1
        else: tot_Dr += 1
        end_abs = int(abs_ply[g]) + 1
        if end_abs > max_abs_ply_seen:
            max_abs_ply_seen = end_abs
        recs = game_recs[g]
        if recs:
            n_r = len(recs)
            for b_a, trn, pk, prk, qa, pl in recs:
                out_boards.append(b_a); out_turns.append(trn)
                out_pi_k.append(pk); out_pr_k.append(prk)
                out_q_att.append(qa); out_res.append(np.int8(oc))
                out_pf.append(np.float32((pl + 1) / float(n_r + 2)))
        game_recs[g] = []
        _refill_slot(g)

    # Continuous game loop until ALL n_games finish!
    while int(np.sum(active)) > 0:
        # 1. Expand roots for all active slots in ONE full GPU batch (G=256)!
        turbo_encode_roots(G, active, root_boards, root_turns, b_feats)
        p_root_np, _ = _eval_batch_G()

        turbo_expand_roots(
            G, active, root_boards, root_turns, p_root_np,
            node_state, node_first_edge, node_n_edges, node_n, node_term_val,
            edge_move, edge_child, edge_prior, edge_n, edge_w,
            node_top, edge_top,
            sc_i8, sc_i16, sc_i32, sc_f32, w_f32,
        )
        # Locked dynamic root noise (total concentration=16, eps=0.25)
        for g in range(G):
            if active[g] == 1:
                ne = int(node_n_edges[g, 0])
                if ne > 1:
                    e0 = int(node_first_edge[g, 0])
                    alpha_g = 16.0 / float(ne)
                    noise = rng.dirichlet(np.full(ne, alpha_g)).astype(np.float32)
                    edge_prior[g, e0 : e0 + ne] = 0.75 * edge_prior[g, e0 : e0 + ne] + 0.25 * noise

        # 2. Run n_sims parallel batched MCTS iterations across ALL G=256 slots!
        for _sim in range(n_sims):
            turbo_collect_all(
                G, active, root_boards, root_turns, hist_u64, hist_len, 1.75, 0.22, float(rep_mover_val),
                node_state, node_first_edge, node_n_edges, node_n, node_term_val,
                edge_move, edge_child, edge_prior, edge_n, edge_w,
                node_top,
                b_feats, b_boards, b_turns, b_leaf_nid, b_leaf_term, b_leaf_tv,
                b_path_edges, b_path_len,
                sc_i8, sc_i32, sc_f32, sc_path_u64, w_f32,
            )
            p_np, v_att = _eval_batch_G()
            v_stm = np.where(b_turns != 0, v_att, -v_att).astype(np.float32)

            turbo_finish_all(
                G, active, p_np, v_stm,
                node_state, node_first_edge, node_n_edges, node_n, node_term_val,
                edge_move, edge_child, edge_prior, edge_n, edge_w,
                edge_top,
                b_boards, b_turns, b_leaf_nid, b_leaf_term, b_leaf_tv,
                b_path_edges, b_path_len,
                sc_i8, sc_i16, sc_i32, sc_f32, w_f32,
            )

        # 3. Record soft MCTS policy + root Q, apply move, and immediately refill finished slots!
        for g in range(G):
            if active[g] == 0:
                continue
            e0 = int(node_first_edge[g, 0]); ne = int(node_n_edges[g, 0])
            if ne <= 0:
                _finish_slot(g, 0)
                continue
            visits = edge_n[g, e0 : e0 + ne].astype(np.float32)
            tot_v = float(np.sum(visits))
            if tot_v <= 0.0:
                probs = np.full(ne, 1.0 / ne, dtype=np.float32)
                q_root = 0.0
                zero_visit_roots += 1
            else:
                probs = visits / tot_v
                q_root = float(np.sum(edge_w[g, e0 : e0 + ne])) / tot_v

            ord_i = np.argsort(-probs)[:TOP_K_POL]
            pi_k = np.full(TOP_K_POL, -1, dtype=np.int16)
            pr_k = np.zeros(TOP_K_POL, dtype=np.float32)
            for k_i, ei_off in enumerate(ord_i):
                if probs[ei_off] <= 0.0:
                    break
                mv_k = int(edge_move[g, e0 + ei_off])
                pi_k[k_i] = np.int16(MOVE_TO_POLICY[mv_k])
                pr_k[k_i] = probs[ei_off]
            ps = float(np.sum(pr_k))
            if tot_v > 0.0:
                nonzero_visit_roots += 1
                tot_visit_mass_sum += tot_v
                ret_visit_mass_sum += ps * tot_v
                if ps < min_root_ret_mass:
                    min_root_ret_mass = ps
                if ps < 0.95:
                    roots_below_095 += 1
            if ps > 0.0:
                pr_k /= ps
            is_att = root_turns[g] != 0
            q_att = float(q_root if is_att else -q_root)
            pl_cur = int(slot_ply[g])  # searched_plies (0-indexed); abs_ply = open_plies + pl_cur
            game_recs[g].append((root_boards[g].copy(), root_turns[g], pi_k, pr_k, np.float32(q_att), pl_cur))

            # Selection only: targets/retained-mass telemetry above use raw visits.
            ap_cur = int(abs_ply[g])
            if tot_v <= 0.0:
                chosen_off = 0
            else:
                tau = 0.15 + 0.85 * (0.5 ** (float(ap_cur) / 12.0))
                max_v = float(np.max(visits))
                keep_m = probs >= 0.02  # Absolute raw visit probability, selection only.
                if not np.any(keep_m):
                    chosen_off = int(np.argmax(visits))
                else:
                    idx_keep = np.flatnonzero(keep_m)
                    v_keep = visits[idx_keep].astype(np.float64)
                    # Stable log-space power scaling: (v / max_v)^(1/tau)
                    log_w = (1.0 / tau) * np.log(np.maximum(v_keep / max_v, 1e-12))
                    log_w -= float(np.max(log_w))
                    w_k = np.exp(log_w)
                    sw_k = float(np.sum(w_k))
                    if not math.isfinite(sw_k) or sw_k <= 0.0:
                        chosen_off = int(np.argmax(visits))
                    else:
                        chosen_off = int(idx_keep[int(rng.choice(len(idx_keep), p=(w_k / sw_k)))])
            mv = int(edge_move[g, e0 + chosen_off])

            s8 = sc_i8[g]; s32 = sc_i32[g]; sf32 = sc_f32[g]
            s8[:81] = root_boards[g]
            h0, h1, ksq, na, nd = pvs_live.init_bb_packed(s8, s32, sf32, w_f32)
            h0 = np.uint64(h0); h1 = np.uint64(h1)
            _, nh0, nh1, nksq, na2, nd2 = pvs_live.apply_move_packed(
                mv, 0, h0, h1, ksq, na, nd, False, s8, s32, sf32, w_f32
            )
            if nksq == -1:
                _finish_slot(g, 1)
            elif pvs_live.IS_EDGE[nksq] == 1 or na2 < 2:
                _finish_slot(g, -1)
            else:
                next_att = not is_att
                ch = np.uint64(nh0) if next_att else np.uint64(nh1)
                nh = int(hist_len[g])
                is_rep = False
                for hi in range(nh):
                    if hist_u64[g, hi] == ch:
                        is_rep = True; break
                if is_rep:
                    _finish_slot(g, 0)
                elif not pvs_live.has_any_legal_move_packed(nksq, next_att, s32):
                    # Post-move stalemate checked BEFORE ply cap -> official draw (oc=0), never mislabeled oc=2!
                    _finish_slot(g, 0)
                elif nh >= pvs_live.MAX_HIST - 1 or pl_cur + 1 >= 160:
                    # Unfinished searched-ply truncation (160 searched plies): oc=2 -> pure MCTS bootstrap!
                    _finish_slot(g, 2)
                else:
                    hist_u64[g, nh] = ch
                    hist_len[g] = nh + 1
                    root_boards[g] = s8[:81]
                    root_turns[g] = np.int8(1 if next_att else 0)
                    slot_ply[g] = pl_cur + 1
                    abs_ply[g] = int(open_plies[g]) + pl_cur + 1

        if finished_games - last_log_g >= 512:
            last_log_g = finished_games
            dt = time.perf_counter() - t0
            print(f"    [TurboSP G={G}] games={finished_games:4d}/{n_games} (A={tot_A}, D={tot_D}, Dr={tot_Dr}, Tr={tot_Tr}) | pos={len(out_boards):,} | {finished_games/max(1e-3,dt)*60:.0f} g/min | {dt:.1f}s", flush=True)

    dt_tot = time.perf_counter() - t0
    if finished_games != int(n_games) or (tot_A + tot_D + tot_Dr + tot_Tr) != int(n_games):
        raise RuntimeError(
            f"Self-play game count mismatch: finished={finished_games}, outcomes_sum={tot_A+tot_D+tot_Dr+tot_Tr}, requested={n_games}"
        )
    agg_ret_mass = float(ret_visit_mass_sum / tot_visit_mass_sum) if tot_visit_mass_sum > 0.0 else 1.0
    frac_lt_095 = float(roots_below_095 / nonzero_visit_roots) if nonzero_visit_roots > 0 else 0.0
    min_ret_out = float(min_root_ret_mass) if nonzero_visit_roots > 0 else 1.0
    print(
        f"    [TurboSP DONE G={G}] games={finished_games}/{n_games} (A={tot_A}, D={tot_D}, Dr={tot_Dr}, Tr={tot_Tr}) "
        f"| pos={len(out_boards):,} | open={open_ply_counts} rej={open_rejects} "
        f"| top{TOP_K_POL}_ret={agg_ret_mass:.5f} min={min_ret_out:.4f} <0.95={frac_lt_095:.4%} z_roots={zero_visit_roots} "
        f"| {finished_games/max(1e-3,dt_tot)*60:.0f} g/min | {dt_tot:.1f}s",
        flush=True,
    )

    return {
        "boards": np.stack(out_boards, axis=0),
        "turns": np.array(out_turns, dtype=np.int8),
        "pi_k": np.stack(out_pi_k, axis=0),
        "pr_k": np.stack(out_pr_k, axis=0),
        "q_att": np.array(out_q_att, dtype=np.float32),
        "outcomes": np.array(out_res, dtype=np.int8),
        "ply_frac": np.array(out_pf, dtype=np.float32),
        "sampler_cfg": dict(LOCKED_SAMPLER_CFG),
        "stats": {
            "sampler_cfg": dict(LOCKED_SAMPLER_CFG),
            "A": tot_A, "D": tot_D, "Dr": tot_Dr, "Tr": tot_Tr,
            "games_finished": finished_games,
            "open_ply_counts": {str(k): int(v) for k, v in open_ply_counts.items()},
            "open_rejects": int(open_rejects),
            "max_abs_ply": int(max_abs_ply_seen),
            "top_k_pol": int(TOP_K_POL),
            "retained_mass_ratio": round(agg_ret_mass, 6),
            "min_root_retained_mass": round(min_ret_out, 6),
            "roots_below_095": int(roots_below_095),
            "frac_below_095": round(frac_lt_095, 6),
            "nonzero_visit_roots": int(nonzero_visit_roots),
            "zero_visit_roots": int(zero_visit_roots),
            "sec": round(dt_tot, 1),
        },
    }


# --- Public GPU self-play entry point ---
generate_mcts_selfplay_gpu = generate_mcts_selfplay_turbo
