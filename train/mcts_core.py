#!/usr/bin/env python3
"""Implement batched ResNet-MCTS search for Stage 3 play and Stage 4 export.
Use packed search trees, repetition detection, tactical checks and CPU fallback."""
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
import os
import time
import numpy as np
from numba import njit
import torch
import torch.nn.functional as F


import pvs_engine as cpu_base
from encoding import IN_PLANES, MOVE_TO_POLICY, POLICY_SIZE, encode_board_10x9x9_into
from resnet import TablutResNet

MAX_NODES = 262144
MAX_EDGES = 8388608
MAX_DEPTH_MCTS = 96

# Edge / Node status codes
NODE_UNEXPANDED = np.int8(0)
NODE_EXPANDED = np.int8(1)
NODE_TERMINAL = np.int8(2)


# --- Check whether a search position repeats a game or search-path position ---
@njit(fastmath=True)
def _is_rep_mcts(h, hist_u64, n_hist, path_u64, depth):
    for i in range(n_hist):
        if hist_u64[i] == h:
            return True
    for i in range(depth):
        if path_u64[i] == h:
            return True
    return False


@njit(fastmath=True)
def mcts_expand_node(
    nid, board_81, is_att, pol_logits_2592,
    node_state, node_first_edge, node_n_edges, node_term_val,
    edge_move, edge_child, edge_prior, edge_n, edge_w, edge_vloss,
    edge_top_arr, s_i8, s_i16, s_i32, s_f32, w_f32,
):
    """Expand a leaf node using exact 9-bit bitboard legal moves & masked Policy softmax."""
    for sq in range(81):
        s_i8[sq] = board_81[sq]
    _, _, ksq, na, nd = cpu_base.init_bb_packed(s_i8, s_i32, s_f32, w_f32)
    nm = cpu_base.generate_moves_packed(ksq, is_att, cpu_base.O16_MOVES, s_i32, s_i16)
    if nm == 0:
        node_state[nid] = NODE_TERMINAL
        node_term_val[nid] = np.float32(0.0)
        return

    e0 = int(edge_top_arr[0])
    if e0 + nm > MAX_EDGES:
        # Edge pool full: keep unexpanded cleanly
        return
    edge_top_arr[0] = np.int32(e0 + nm)
    node_first_edge[nid] = np.int32(e0)
    node_n_edges[nid] = np.int16(nm)

    # Numerically stable masked softmax over exact legal moves
    max_l = np.float32(-1e30)
    for i in range(nm):
        mv = int(s_i16[cpu_base.O16_MOVES + i])
        pi = int(MOVE_TO_POLICY[mv])
        lv = pol_logits_2592[pi]
        if lv > max_l:
            max_l = lv
        edge_move[e0 + i] = np.int16(mv)
        edge_child[e0 + i] = np.int32(-1)
        edge_n[e0 + i] = np.int32(0)
        edge_w[e0 + i] = np.float32(0.0)
        edge_vloss[e0 + i] = np.int16(0)

    s_exp = np.float32(0.0)
    for i in range(nm):
        mv = int(edge_move[e0 + i])
        pi = int(MOVE_TO_POLICY[mv])
        ev = np.float32(math.exp(float(pol_logits_2592[pi] - max_l)))
        edge_prior[e0 + i] = ev
        s_exp += ev

    inv_s = np.float32(1.0) / s_exp if s_exp > np.float32(1e-12) else np.float32(1.0 / nm)
    for i in range(nm):
        edge_prior[e0 + i] *= inv_s

    node_state[nid] = NODE_EXPANDED


@njit(fastmath=True)
def mcts_collect_batch(
    batch_size, root_board_81, root_is_att, contempt_val, c_puct, fpu_red,
    hist_u64, n_hist,
    node_state, node_first_edge, node_n_edges, node_n, node_term_val,
    edge_move, edge_child, edge_prior, edge_n, edge_w, edge_vloss,
    node_top_arr,
    # Output batch buffers
    out_feats, out_boards, out_turns, out_leaf_nid, out_leaf_is_term, out_leaf_term_v,
    out_path_edges, out_path_len,
    # Reusable scratch packed arrays
    s_i8, s_i32, s_f32, w_f32,
):
    """Select leaves with virtual-loss PUCT and write their spatial features."""
    n_eval = 0
    path_u64 = np.empty(MAX_DEPTH_MCTS, dtype=np.uint64)

    for b in range(batch_size):
        # Reset board & bitboards to root
        for sq in range(81):
            s_i8[sq] = root_board_81[sq]
        h0, h1, ksq, na, nd = cpu_base.init_bb_packed(s_i8, s_i32, s_f32, w_f32)
        h0 = np.uint64(h0); h1 = np.uint64(h1)
        is_att = root_is_att
        nid = 0
        depth = 0
        path_u64[0] = h0 if is_att else h1

        while node_state[nid] == NODE_EXPANDED and depth < MAX_DEPTH_MCTS - 2:
            e0 = int(node_first_edge[nid])
            nm = int(node_n_edges[nid])
            if nm <= 0:
                break
            parent_n = int(node_n[nid])
            sqrt_p = math.sqrt(float(parent_n + 1))

            # Compute FPU (First Play Urgency): parent mean Q minus fpu_red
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
                tot_n = en + vl
                if tot_n > 0:
                    q = (float(edge_w[ei]) - float(vl)) / float(tot_n)
                else:
                    q = fpu_q
                u = q + c_puct * float(edge_prior[ei]) * sqrt_p / float(1 + tot_n)
                if u > best_u:
                    best_u = u
                    best_e = ei

            # Apply Virtual Loss & descend!
            edge_vloss[best_e] = np.int16(int(edge_vloss[best_e]) + 1)
            out_path_edges[b, depth] = np.int32(best_e)
            mv = int(edge_move[best_e])

            _, nh0, nh1, nksq, na2, nd2 = cpu_base.apply_move_packed(
                mv, 0, h0, h1, ksq, na, nd, False, s_i8, s_i32, s_f32, w_f32
            )
            h0 = np.uint64(nh0); h1 = np.uint64(nh1)
            ksq = nksq; na = na2; nd = nd2
            is_att = not is_att
            depth += 1
            cur_h = h0 if is_att else h1
            path_u64[depth] = cur_h

            cid = int(edge_child[best_e])
            if cid < 0:
                new_id = int(node_top_arr[0])
                if new_id >= MAX_NODES:
                    # Tree capacity hit: evaluate without allocating new node
                    out_path_len[b] = np.int16(depth)
                    out_leaf_nid[b] = np.int32(-1)
                    out_leaf_is_term[b] = np.int8(1)
                    out_leaf_term_v[b] = np.float32(0.0)
                    nid = -1
                    break
                node_top_arr[0] = np.int32(new_id + 1)
                edge_child[best_e] = np.int32(new_id)
                node_state[new_id] = NODE_UNEXPANDED
                node_first_edge[new_id] = np.int32(-1)
                node_n_edges[new_id] = np.int16(0)
                node_n[new_id] = np.int32(0)
                node_term_val[new_id] = np.float32(0.0)
                cid = new_id

                # Exact Terminal + 1st-Repetition + Exact 1-Ply Mate/Escape Solver!
                if ksq == -1:
                    node_state[cid] = NODE_TERMINAL
                    node_term_val[cid] = np.float32(1.0) if is_att else np.float32(-1.0)
                elif cpu_base.IS_EDGE[ksq] == 1 or na < 2:
                    node_state[cid] = NODE_TERMINAL
                    node_term_val[cid] = np.float32(-1.0) if is_att else np.float32(1.0)
                elif _is_rep_mcts(cur_h, hist_u64, n_hist, path_u64, depth):
                    node_state[cid] = NODE_TERMINAL
                    # Contempt from current side-to-move perspective (root is depth 0)
                    node_term_val[cid] = np.float32(contempt_val) if (depth & 1) == 0 else np.float32(-contempt_val)
                else:
                    open_lanes, ver_cap = cpu_base.check_king_immediate_status_packed(ksq, s_i8, s_i32)
                    if (not is_att and open_lanes >= 1) or (is_att and ver_cap == 1):
                        # Forced 1-ply win for side-to-move!
                        node_state[cid] = NODE_TERMINAL
                        node_term_val[cid] = np.float32(0.995)

            nid = cid
            if node_state[nid] != NODE_EXPANDED:
                break

        if nid < 0:
            continue

        out_path_len[b] = np.int16(depth)
        out_leaf_nid[b] = np.int32(nid)
        if node_state[nid] == NODE_TERMINAL:
            out_leaf_is_term[b] = np.int8(1)
            out_leaf_term_v[b] = node_term_val[nid]
        else:
            out_leaf_is_term[b] = np.int8(0)
            encode_board_10x9x9_into(s_i8[:81], is_att, out_feats, n_eval)
            for sq in range(81):
                out_boards[n_eval, sq] = s_i8[sq]
            out_turns[n_eval] = np.int8(1 if is_att else 0)
            n_eval += 1

    return n_eval


@njit(fastmath=True)
def mcts_finish_batch(
    batch_size,
    gpu_pol_logits, gpu_val_stm,
    node_state, node_first_edge, node_n_edges, node_n, node_term_val,
    edge_move, edge_child, edge_prior, edge_n, edge_w, edge_vloss,
    edge_top_arr,
    out_boards, out_turns, out_leaf_nid, out_leaf_is_term, out_leaf_term_v,
    out_path_edges, out_path_len,
    s_i8, s_i16, s_i32, s_f32, w_f32,
):
    """Expand evaluated leaves, clear virtual loss and backpropagate values."""
    eval_i = 0
    for b in range(batch_size):
        nid = int(out_leaf_nid[b])
        plen = int(out_path_len[b])
        if out_leaf_is_term[b] == 1:
            v = float(out_leaf_term_v[b])
        else:
            v = float(gpu_val_stm[eval_i])
            if nid >= 0 and node_state[nid] == NODE_UNEXPANDED:
                mcts_expand_node(
                    nid, out_boards[eval_i], out_turns[eval_i] != 0, gpu_pol_logits[eval_i],
                    node_state, node_first_edge, node_n_edges, node_term_val,
                    edge_move, edge_child, edge_prior, edge_n, edge_w, edge_vloss,
                    edge_top_arr, s_i8, s_i16, s_i32, s_f32, w_f32,
                )
            if nid >= 0 and node_state[nid] == NODE_TERMINAL:
                v = float(node_term_val[nid])
            eval_i += 1

        # Backpropagate from leaf up to root (negate value at every ply!)
        # Note: edge_w[e] stores value from the PARENT node's perspective!
        if nid >= 0:
            node_n[nid] = np.int32(int(node_n[nid]) + 1)
        cur_v = -v  # parent's value of taking edge to leaf
        for d in range(plen - 1, -1, -1):
            ei = int(out_path_edges[b, d])
            edge_vloss[ei] = np.int16(int(edge_vloss[ei]) - 1)
            edge_n[ei] = np.int32(int(edge_n[ei]) + 1)
            edge_w[ei] = np.float32(float(edge_w[ei]) + cur_v)
            if d > 0:
                # Increment parent node_n via previous edge's child
                p_nid = int(edge_child[int(out_path_edges[b, d - 1])])
                node_n[p_nid] = np.int32(int(node_n[p_nid]) + 1)
            else:
                node_n[0] = np.int32(int(node_n[0]) + 1)
            cur_v = -cur_v


class MCTSPlayer(cpu_base.Player):
    """Run batched GPU MCTS with a PVS-NNUE CPU fallback."""

    # --- Initialize buffers and configuration ---
    def __init__(
        self,
        cpu_weights_path=None,
        resnet_weights_path=str(HERE / "outputs" / "stage2" / "stage2_MCTS_ResNet_weights_pretrained.npz"),
        batch_size=32,
        c_puct=1.75,
        fpu_red=0.22,
        force_cpu=False,
        throttle_mult=0.0,
        channels=128,
        n_blocks=10,
        zero_contempt=True,
    ):
        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        super().__init__(weights_path=cpu_weights_path)
        self.batch_size = batch_size
        self.c_puct = float(c_puct)
        self.fpu_red = float(fpu_red)
        self.throttle_mult = float(throttle_mult)
        self.net_channels = int(channels)
        self.net_blocks = int(n_blocks)
        self.zero_contempt = bool(zero_contempt)

        # Pre-allocate flat MCTS tree arrays (~165 MiB RAM, 0 GC!)
        self.node_state = np.zeros(MAX_NODES, dtype=np.int8)
        self.node_first_edge = np.full(MAX_NODES, -1, dtype=np.int32)
        self.node_n_edges = np.zeros(MAX_NODES, dtype=np.int16)
        self.node_n = np.zeros(MAX_NODES, dtype=np.int32)
        self.node_term_val = np.zeros(MAX_NODES, dtype=np.float32)

        self.edge_move = np.zeros(MAX_EDGES, dtype=np.int16)
        self.edge_child = np.full(MAX_EDGES, -1, dtype=np.int32)
        self.edge_prior = np.zeros(MAX_EDGES, dtype=np.float32)
        self.edge_n = np.zeros(MAX_EDGES, dtype=np.int32)
        self.edge_w = np.zeros(MAX_EDGES, dtype=np.float32)
        self.edge_vloss = np.zeros(MAX_EDGES, dtype=np.int16)

        self.node_top = np.zeros(1, dtype=np.int32)
        self.edge_top = np.zeros(1, dtype=np.int32)

        # Reusable batch buffers (pinned host memory when CUDA available for fast zero-copy H2D!)
        B = self.batch_size
        self.b_feats_pin = None
        self.b_feats = np.zeros((B, IN_PLANES, 9, 9), dtype=np.float32)
        self.b_boards = np.zeros((B, 81), dtype=np.int8)
        self.b_turns = np.zeros(B, dtype=np.int8)
        self.b_leaf_nid = np.zeros(B, dtype=np.int32)
        self.b_leaf_term = np.zeros(B, dtype=np.int8)
        self.b_leaf_tv = np.zeros(B, dtype=np.float32)
        self.b_path_edges = np.zeros((B, MAX_DEPTH_MCTS), dtype=np.int32)
        self.b_path_len = np.zeros(B, dtype=np.int16)
        self.hist_u64 = np.zeros(cpu_base.MAX_HIST, dtype=np.uint64)

        self.use_gpu = False
        self.gpu_dev = None
        self.resnet = None
        self.infer_dtype = torch.float32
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
        self.gpu_batch_ms = 2.0
        self.stop_margin_s = 0.015

        if (not force_cpu) and resnet_weights_path and os.path.isfile(resnet_weights_path):
            try:
                torch.set_num_threads(1)
                if torch.cuda.is_available():
                    self.gpu_dev = torch.device("cuda")
                    major, _ = torch.cuda.get_device_capability(self.gpu_dev)
                    torch.backends.cudnn.benchmark = True
                    if major >= 8:
                        torch.backends.cuda.matmul.allow_tf32 = True
                        torch.backends.cudnn.allow_tf32 = True

                    # Load weights & fold all Conv2d+BatchNorm2d pairs into Conv2d(bias=True) (exact, +40% faster!)
                    m = TablutResNet(in_planes=IN_PLANES, channels=self.net_channels, n_blocks=self.net_blocks)
                    m.load_from_npz(resnet_weights_path)
                    m.fuse_bn_inplace()

                    # Capability-guarded FP16 with automatic finite-output fallback to FP32!
                    want_fp16 = (major >= 7)
                    dtype_try = torch.float16 if want_fp16 else torch.float32
                    m_gpu = m.to(device=self.gpu_dev, dtype=dtype_try).eval()
                    dummy_nchw = torch.zeros((B, IN_PLANES, 9, 9), device=self.gpu_dev, dtype=dtype_try)
                    with torch.inference_mode():
                        p0, v0 = m_gpu(dummy_nchw)
                    if want_fp16 and not (torch.isfinite(p0).all() and torch.isfinite(v0).all()):
                        dtype_try = torch.float32
                        m_gpu = m.to(device=self.gpu_dev, dtype=torch.float32).eval()
                        dummy_nchw = torch.zeros((B, IN_PLANES, 9, 9), device=self.gpu_dev, dtype=torch.float32)
                        with torch.inference_mode():
                            p0, v0 = m_gpu(dummy_nchw)
                    if not (torch.isfinite(p0).all() and torch.isfinite(v0).all()):
                        raise RuntimeError("Non-finite GPU warmup output")

                    self.infer_dtype = dtype_try

                    # Auto-benchmark NCHW vs NHWC (channels_last) in untimed __init__ (~20ms) & pick fastest finite layout!
                    with torch.inference_mode():
                        for _ in range(5):
                            _ = m_gpu(dummy_nchw)
                        torch.cuda.synchronize(self.gpu_dev)
                        ta = time.perf_counter()
                        for _ in range(12):
                            _ = m_gpu(dummy_nchw)
                        torch.cuda.synchronize(self.gpu_dev)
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
                                torch.cuda.synchronize(self.gpu_dev)
                                tb = time.perf_counter()
                                for _ in range(12):
                                    _ = m_cl(dummy_cl)
                                torch.cuda.synchronize(self.gpu_dev)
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

                    # Pinned host memory buffer for fast async H2D transfer (safe fallback if OS disallows pinning)
                    try:
                        self.b_feats_pin = torch.zeros((B, IN_PLANES, 9, 9), dtype=torch.float32, pin_memory=True)
                        self.b_feats = self.b_feats_pin.numpy()
                    except Exception:
                        self.b_feats_pin = None
                        self.b_feats = np.zeros((B, IN_PLANES, 9, 9), dtype=np.float32)

                    # Optional static CUDA Graph capture for batch=B (eliminates ~45 kernel launches/batch, ~2.4x faster!).
                    # Strictly guarded: requires parity < 1e-4 vs Eager, finite outputs, AND faster measured end-to-end time!
                    try:
                        if self.b_feats_pin is not None:
                            mf = torch.channels_last if self.use_nhwc else torch.contiguous_format
                            sx = torch.zeros((B, IN_PLANES, 9, 9), device=self.gpu_dev, dtype=self.infer_dtype).to(memory_format=mf)
                            cg_stream = torch.cuda.Stream(device=self.gpu_dev)
                            cg_stream.wait_stream(torch.cuda.current_stream(device=self.gpu_dev))
                            with torch.cuda.stream(cg_stream), torch.inference_mode():
                                for _ in range(5):
                                    _p, _v = self.resnet(sx)
                            torch.cuda.current_stream(device=self.gpu_dev).wait_stream(cg_stream)

                            g_cap = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_cap), torch.inference_mode():
                                sp, sv = self.resnet(sx)
                                swdl = F.softmax(sv.float(), dim=1)
                                svatt = swdl[:, 0] - swdl[:, 2]
                                sp32 = sp.float()

                            # Strict numerical parity verification on non-zero test tensor (incl. row 0 partial-batch invariance!)
                            test_in = torch.linspace(0.0, 1.0, B * IN_PLANES * 81, dtype=torch.float32).reshape(B, IN_PLANES, 9, 9)
                            with torch.inference_mode():
                                te_g = test_in.to(device=self.gpu_dev, dtype=self.infer_dtype).to(memory_format=mf)
                                pe, ve = self.resnet(te_g)
                                we = F.softmax(ve.float(), dim=1)
                                ve_att = we[:, 0] - we[:, 2]

                                sx.copy_(test_in)
                                g_cap.replay()
                                torch.cuda.synchronize(self.gpu_dev)

                                ok_fin = bool(torch.isfinite(sp32).all() and torch.isfinite(svatt).all())
                                dp = float((sp32 - pe.float()).abs().max().item()) if ok_fin else 1e9
                                dv = float((svatt - ve_att).abs().max().item()) if ok_fin else 1e9

                            if ok_fin and dp < 1e-4 and dv < 1e-4:
                                out_p_pin = torch.empty((B, POLICY_SIZE), dtype=torch.float32, pin_memory=True)
                                out_v_pin = torch.empty((B,), dtype=torch.float32, pin_memory=True)
                                sx.zero_()
                                with torch.inference_mode():
                                    for _ in range(5):
                                        x_e = self.b_feats_pin.to(device=self.gpu_dev, dtype=self.infer_dtype, non_blocking=True)
                                        if self.use_nhwc:
                                            x_e = x_e.to(memory_format=torch.channels_last)
                                        p_e, v_e = self.resnet(x_e)
                                        w_e = F.softmax(v_e.float(), dim=1)
                                        _ = (w_e[:, 0] - w_e[:, 2]).cpu().numpy()
                                        _ = p_e.float().cpu().numpy()
                                        torch.cuda.synchronize(self.gpu_dev)
                                    te0 = time.perf_counter()
                                    for _ in range(15):
                                        x_e = self.b_feats_pin.to(device=self.gpu_dev, dtype=self.infer_dtype, non_blocking=True)
                                        if self.use_nhwc:
                                            x_e = x_e.to(memory_format=torch.channels_last)
                                        p_e, v_e = self.resnet(x_e)
                                        w_e = F.softmax(v_e.float(), dim=1)
                                        _ = (w_e[:, 0] - w_e[:, 2]).cpu().numpy()
                                        _ = p_e.float().cpu().numpy()
                                        torch.cuda.synchronize(self.gpu_dev)
                                    eager_e2e_ms = (time.perf_counter() - te0) * (1000.0 / 15.0)
                                    best_ms = eager_e2e_ms

                                    for _ in range(5):
                                        sx.copy_(self.b_feats_pin, non_blocking=True)
                                        g_cap.replay()
                                        out_p_pin.copy_(sp32, non_blocking=True)
                                        out_v_pin.copy_(svatt, non_blocking=True)
                                        torch.cuda.synchronize(self.gpu_dev)
                                    tc = time.perf_counter()
                                    for _ in range(15):
                                        sx.copy_(self.b_feats_pin, non_blocking=True)
                                        g_cap.replay()
                                        out_p_pin.copy_(sp32, non_blocking=True)
                                        out_v_pin.copy_(svatt, non_blocking=True)
                                        torch.cuda.synchronize(self.gpu_dev)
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

                    self.use_gpu = True
                    # Warmup Numba MCTS JIT inside __init__ (0 cost to 60s clock!)
                    self._warmup_mcts_jit()
            except Exception:
                self.use_gpu = False
                self.resnet = None

    # --- Compile search kernels before timed play ---
    def _warmup_mcts_jit(self):
        n_warm = min(2, self.batch_size)
        self.node_top[0] = 1; self.edge_top[0] = 0
        self.node_state[0] = NODE_UNEXPANDED; self.node_n[0] = 0
        dummy_p = np.zeros(POLICY_SIZE, dtype=np.float32)
        mcts_expand_node(
            0, cpu_base.INIT_ARR, True, dummy_p,
            self.node_state, self.node_first_edge, self.node_n_edges, self.node_term_val,
            self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
            self.edge_top, self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
        )
        n_ev = mcts_collect_batch(
            n_warm, cpu_base.INIT_ARR, True, -0.05, self.c_puct, self.fpu_red,
            self.hist_u64, 0,
            self.node_state, self.node_first_edge, self.node_n_edges, self.node_n, self.node_term_val,
            self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
            self.node_top,
            self.b_feats, self.b_boards, self.b_turns, self.b_leaf_nid, self.b_leaf_term, self.b_leaf_tv,
            self.b_path_edges, self.b_path_len,
            self.s_i8, self.s_i32, self.s_f32, self.w_f32,
        )
        dp = np.zeros((max(1, n_ev), POLICY_SIZE), dtype=np.float32)
        dv = np.zeros(max(1, n_ev), dtype=np.float32)
        mcts_finish_batch(
            n_warm, dp, dv,
            self.node_state, self.node_first_edge, self.node_n_edges, self.node_n, self.node_term_val,
            self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
            self.edge_top,
            self.b_boards, self.b_turns, self.b_leaf_nid, self.b_leaf_term, self.b_leaf_tv,
            self.b_path_edges, self.b_path_len,
            self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
        )

    # --- Evaluate a feature batch with the policy and value network ---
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
                wdl = F.softmax(v_log.float(), dim=1)  # [Att, Draw, Def]
                v_att = (wdl[:, 0] - wdl[:, 2]).cpu().numpy()
                p_np = p_log.float().cpu().numpy()
        if self.throttle_mult > 0.0:
            time.sleep((time.perf_counter() - t0) * self.throttle_mult)
        # Convert Attacker value (P_att - P_def) to side-to-move perspective in [-1, +1]
        v_stm = np.where(turns_arr[:n_eval] != 0, v_att, -v_att).astype(np.float32)
        return p_np, v_stm

    # --- Choose a legal move using search and the remaining game clock ---
    def _choose_move(self, board_2d, is_attacker):
        t0 = time.perf_counter()
        arr = cpu_base.board_to_array(board_2d)
        if self._detect_new_game(is_attacker, arr):
            self._reset_game_state(is_attacker)

        # Seamless pure-CPU fallback strictly when GPU is unavailable/failed!
        # With an exhausted clock, return a legal move before neural evaluation.
        if not self.use_gpu:
            return super()._choose_move(board_2d, is_attacker)

        cur_hash = cpu_base.compute_zobrist(arr, is_attacker, cpu_base.ZOBRIST_TABLE)
        if not self.game_history or self.game_history[-1] != cur_hash:
            self.game_history.append(cur_hash)

        n_hist = min(len(self.game_history), cpu_base.MAX_HIST)
        for idx in range(n_hist):
            self.hist_u64[idx] = self.game_history[len(self.game_history) - n_hist + idx]

        # Always clear root MCTS tree metadata before any early return (prevents stale root reads!)
        self.node_n[0] = np.int32(0)
        self.node_n_edges[0] = np.int16(0)
        self.node_first_edge[0] = np.int32(-1)

        # Check legal moves & immediate 1-ply win!
        self.s_i8[:81] = arr
        h0, h1, ksq, na, nd = cpu_base.init_bb_packed(self.s_i8, self.s_i32, self.s_f32, self.w_f32)
        h0, h1 = np.uint64(h0), np.uint64(h1)
        nm = cpu_base.generate_moves_packed(ksq, is_attacker, cpu_base.O16_MOVES, self.s_i32, self.s_i16)
        if nm == 0:
            return [[0, 0], [0, 0]]
        if nm == 1:
            mv = int(self.s_i16[cpu_base.O16_MOVES])
            self._finalize_move(arr, mv, is_attacker, t0)
            return [[mv // 81 // 9, (mv // 81) % 9], [(mv % 81) // 9, (mv % 81) % 9]]

        # Immediate 1-ply winning move check (0 ms, cleanly undoing bitboards after every probe!)
        for i in range(nm):
            mv = int(self.s_i16[cpu_base.O16_MOVES + i])
            n_caps, _, _, nksq, na2, _ = cpu_base.apply_move_packed(
                mv, 0, h0, h1, ksq, na, nd, False, self.s_i8, self.s_i32, self.s_f32, self.w_f32
            )
            cpu_base.undo_move_packed(mv, 0, n_caps, self.s_i8, self.s_i32)
            if (is_attacker and nksq == -1) or (not is_attacker and ((nksq >= 0 and cpu_base.IS_EDGE[nksq] == 1) or na2 < 2)):
                self.last_eval = cpu_base.WIN_SCORE - 1
                self._finalize_move(arr, mv, is_attacker, t0)
                return [[mv // 81 // 9, (mv // 81) % 9], [(mv % 81) // 9, (mv % 81) % 9]]

        # Immediate wins were checked above; an exhausted clock needs no neural evaluation.
        if self.remaining_budget <= 0.02:
            mv = int(self.s_i16[cpu_base.O16_MOVES])
            self._finalize_move(arr, mv, is_attacker, t0)
            from_sq, to_sq = divmod(mv, 81)
            return [[from_sq // 9, from_sq % 9], [to_sq // 9, to_sq % 9]]

        fallback_mv = int(self.s_i16[cpu_base.O16_MOVES])

        soft_time, hard_time = self._allocate_time()
        deadline = t0 + soft_time
        hard_deadline = t0 + hard_time

        # Reserve measured root latency and finalization time before starting GPU work.
        est_batch_s = max(float(getattr(self, "full_batch_s", 0.002)),
                          1.5 * float(self.gpu_batch_ms) / 1000.0, 0.001)
        if time.perf_counter() + est_batch_s + 0.002 >= hard_deadline:
            self._finalize_move(arr, fallback_mv, is_attacker, t0)
            from_sq, to_sq = divmod(fallback_mv, 81)
            return [[from_sq // 9, from_sq % 9], [to_sq // 9, to_sq % 9]]

        # Dynamic contempt in [-1, +1] (or strict 0.0 zero-sum when zero_contempt=True)
        contempt_v = 0.0 if self.zero_contempt else (-0.14 if self.last_eval > 120 else (0.12 if self.last_eval < -280 else -0.05))

        # Reset tree & expand root via 1 GPU call (entire GPU path protected by hot-failover to PVS-NNUE CPU!)
        self.node_top[0] = 1; self.edge_top[0] = 0
        self.node_state[0] = NODE_UNEXPANDED; self.node_n[0] = 0
        encode_board_10x9x9_into(arr, is_attacker, self.b_feats, 0)
        self.b_turns[0] = np.int8(1 if is_attacker else 0)
        B = self.batch_size
        n_sims = 0
        stop_m = self.stop_margin_s
        is_emergency = (hard_time <= stop_m + 0.005) or (self.remaining_budget <= 1.2)
        try:
            p_root, v_root = self._gpu_eval_batch(1, self.b_turns)
            mcts_expand_node(
                0, arr, is_attacker, p_root[0],
                self.node_state, self.node_first_edge, self.node_n_edges, self.node_term_val,
                self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                self.edge_top, self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
            )

            # Batched GPU PUCT loop strictly bounded by real wall clock (dynamic stop margin!)
            while True:
                now = time.perf_counter()
                if self.node_top[0] >= MAX_NODES - B - 4 or self.edge_top[0] >= MAX_EDGES - 150 * B:
                    break
                if is_emergency:
                    if now + est_batch_s + 0.002 >= hard_deadline:
                        break
                else:
                    if now >= hard_deadline - stop_m:
                        break
                if now >= deadline:
                    # Check if top-2 moves are super close -> allow brief extension up to hard_deadline
                    e0 = int(self.node_first_edge[0]); ne = int(self.node_n_edges[0])
                    if ne >= 2 and n_sims >= 256:
                        ns = self.edge_n[e0 : e0 + ne]
                        top2 = np.partition(ns, -2)[-2:]
                        if top2[1] >= top2[0] * 1.45 or now >= t0 + soft_time * 1.35:
                            break
                    else:
                        break

                n_ev = mcts_collect_batch(
                    B, arr, is_attacker, contempt_v, self.c_puct, self.fpu_red,
                    self.hist_u64, n_hist,
                    self.node_state, self.node_first_edge, self.node_n_edges, self.node_n, self.node_term_val,
                    self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                    self.node_top,
                    self.b_feats, self.b_boards, self.b_turns, self.b_leaf_nid, self.b_leaf_term, self.b_leaf_tv,
                    self.b_path_edges, self.b_path_len,
                    self.s_i8, self.s_i32, self.s_f32, self.w_f32,
                )
                if n_ev > 0:
                    p_np, v_stm = self._gpu_eval_batch(n_ev, self.b_turns)
                else:
                    p_np = np.zeros((1, POLICY_SIZE), dtype=np.float32)
                    v_stm = np.zeros(1, dtype=np.float32)

                mcts_finish_batch(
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
            # Deduct elapsed GPU time before switching to PVS-NNUE after a CUDA error.
            self.remaining_budget = max(0.0, self.remaining_budget - (time.perf_counter() - t0))
            self.use_gpu = False
            self.resnet = None
            return super()._choose_move(board_2d, is_attacker)

        # Select move with highest visit count (tie-broken by highest mean Q, then highest policy prior!)
        e0 = int(self.node_first_edge[0]); ne = int(self.node_n_edges[0])
        if e0 < 0 or ne <= 0:
            self._finalize_move(arr, fallback_mv, is_attacker, t0)
            from_sq, to_sq = divmod(fallback_mv, 81)
            return [[from_sq // 9, from_sq % 9], [to_sq // 9, to_sq % 9]]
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
        p_cl = max(0.01, min(0.99, 0.5 * (best_q + 1.0)))
        self.last_eval = int(520.0 * math.log(p_cl / (1.0 - p_cl)))
        self._finalize_move(arr, best_move, is_attacker, t0)
        from_sq = best_move // 81
        to_sq = best_move % 81
        return [[from_sq // 9, from_sq % 9], [to_sq // 9, to_sq % 9]]
