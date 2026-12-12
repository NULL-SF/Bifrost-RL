#!/usr/bin/env python3
"""Stage 4: export the standalone player and companion CPU/ResNet weights.
Run five isolated audit gates covering compliance, weight parity and gameplay."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
TABLUT_DIR = next((p for p in (HERE, HERE.parent, HERE.parent.parent)
                   if (p / "Tablut.py").is_file()), None)
if TABLUT_DIR is None:
    raise FileNotFoundError("Place official Tablut.py beside train/ or in its parent directory")
sys.path.insert(0, str(TABLUT_DIR))
sys.path.insert(0, str(HERE))
import argparse
import ast
import base64
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import numpy as np

from pvs_engine import load_cpu_weights, pack_weights

MCTS_PVS_CLEAN_BASE = str(HERE / "pvs_engine.py")
CANDIDATE_PATH = str(HERE.parent / "Team01.py")
ROUTING_SOURCE = os.path.join(os.path.dirname(MCTS_PVS_CLEAN_BASE), "throughput.py")
STRICT_AUDIT_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_harness.py")
PYTHON_BIN = sys.executable

ALLOWED_IMPORTS = {
    "os", "io", "math", "time", "random", "contextlib",
    "numpy", "numba", "torch", "torch.nn", "torch.nn.functional",
}

MCTS_EXTENSION_TEMPLATE = r'''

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
MCTS_R_MIN = __MCTS_R_MIN__
MCTS_S_ABS_MIN = __MCTS_S_ABS_MIN__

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
'''


# --- Derive the companion archive path from the standalone player filename ---
def companion_mcts_resnet_weights_path(py_path):
    return str(Path(py_path).with_name(Path(py_path).stem + "_MCTS_ResNet_weights.npz"))


def companion_pvs_nnue_weights_path(py_path):
    return str(Path(py_path).with_name(Path(py_path).stem + "_PVS_NNUE_weights.npz"))


def companion_weight_paths(py_path):
    return companion_mcts_resnet_weights_path(py_path), companion_pvs_nnue_weights_path(py_path)


def _report_relative_paths(value, report_dir):
    """Copy report data with artifact values and hash-map keys relative to the report."""
    path_fields = {"out_py", "mcts_resnet_weights_path", "pvs_nnue_weights_path", "weights", "cpu_weights"}
    if isinstance(value, dict):
        return {(os.path.relpath(key, report_dir) if isinstance(key, str) and
                 (os.path.isabs(key) or key.endswith((".py", ".npz"))) else key):
                (os.path.relpath(item, report_dir) if key in path_fields and isinstance(item, str)
                 else _report_relative_paths(item, report_dir)) for key, item in value.items()}
    if isinstance(value, list):
        return [_report_relative_paths(item, report_dir) for item in value]
    return value


# --- Reject output paths that collide with inputs or protected source files ---
def _check_output_paths(weights, cpu_weights, out_py, out_json=None):
    protected = {p.resolve() for p in HERE.glob("*.py")}
    protected.update((folder / name).resolve()
                     for folder in (HERE, HERE.parent, HERE.parent.parent, TABLUT_DIR)
                     for name in ("Tablut.py", "Team00.py"))
    for folder in (TABLUT_DIR, HERE.parent.parent):
        if folder.resolve() != HERE.parent.resolve():
            protected.update(p.resolve() for p in folder.glob("Team*.py") if p.is_file())
    inputs = {Path(p).resolve() for p in (weights, cpu_weights) if p}
    outputs = [Path(p).resolve() for p in (out_py, *companion_weight_paths(out_py), out_json) if p]
    if len(set(outputs)) != len(outputs) or any(p in protected or p in inputs for p in outputs):
        raise ValueError("Output paths must be distinct artifacts and cannot overwrite protected files or inputs")


# --- Assemble the standalone player and atomically write its weight companion ---
def _install_files_atomic(destinations, payloads):
    """Install fsynced files, restoring the previous set on replacement errors."""
    destinations, payloads = tuple(map(str, destinations)), tuple(payloads)
    if len(destinations) != len(payloads) or len(set(destinations)) != len(destinations):
        raise ValueError("Expected distinct destinations and one payload per file")
    staged, backups, installed = [], {}, []
    try:
        for destination, payload in zip(destinations, payloads):
            parent = Path(destination).resolve().parent
            parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=".tmp_build_", dir=parent)
            staged.append(temporary)
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if os.path.exists(destination):
                fd, backup = tempfile.mkstemp(prefix=".tmp_backup_", dir=Path(destination).resolve().parent)
                os.close(fd)
                backups[destination] = backup
                shutil.copy2(destination, backup)
                with open(backup, "rb") as stream:
                    os.fsync(stream.fileno())
        for destination, temporary in zip(destinations, staged):
            os.replace(temporary, destination)
            installed.append(destination)
    except BaseException:
        for destination in reversed(installed):
            if destination in backups:
                os.replace(backups[destination], destination)
            else:
                os.unlink(destination)
        raise
    finally:
        for temporary in (*staged, *backups.values()):
            if os.path.exists(temporary):
                os.unlink(temporary)


def build_standalone_mcts(weights_npz, out_path, r_min, s_abs_min, cpu_weights_path=None):
    _check_output_paths(weights_npz, cpu_weights_path, out_path)
    if any(not math.isfinite(float(v)) or float(v) < 0 for v in (r_min, s_abs_min)):
        raise ValueError("Routing thresholds must be finite and nonnegative")
    with open(MCTS_PVS_CLEAN_BASE, "r", encoding="utf-8") as f:
        pvs_src = f.read()
    if "class Player:" not in pvs_src:
        raise RuntimeError("Could not locate class Player: in pvs_engine base!")
    if not ("O8_REP_TAINT" in pvs_src and "has_any_legal_move_packed" in pvs_src):
        raise RuntimeError("Path-aware repetition and stalemate handling missing from pvs_engine base!")
    # Strip the external-script helper only from the embedded engine copy.
    tree = ast.parse(pvs_src)
    lines = pvs_src.splitlines(True)
    for node in reversed(tree.body):
        if isinstance(node, ast.FunctionDef) and node.name == "apply_move":
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            del lines[start - 1:node.end_lineno]
    pvs_src = "".join(lines)
    if cpu_weights_path is None:
        raise ValueError("cpu_weights_path is required; no historical weights are bundled")
    with open(cpu_weights_path, "rb") as f:
        raw_cpu = f.read()
    pack_weights(**load_cpu_weights(io.BytesIO(raw_cpu)))
    pvs_renamed = pvs_src.replace("class Player:", "class _PVSCPUPlayer:", 1)
    raw_w = Path(weights_npz).read_bytes()
    for raw in (raw_cpu, raw_w):
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            for key in archive.files:
                archive[key]

    ext = (
        MCTS_EXTENSION_TEMPLATE
        .replace("__MCTS_R_MIN__", repr(float(r_min)))
        .replace("__MCTS_S_ABS_MIN__", repr(float(s_abs_min)))
    )
    header = (
        "# Team01.py - JC4004 Tablut AI (Group 01: ResNet-MCTS + PVS-NNUE)\n"
        "# 10x128 2D ResNet + KataGo Global Pooling + Exact Conv+BN Folding + Auto-Verified CUDA Graph\n"
        "# + Zero-NRT Numba Batched GPU MCTS + Root 3-Ply Mate / 4-Ply Blunder Guard\n"
        "# + Hardware-Invariant Relative Throughput Failover (R_min) to Stage-1 Pure CPU\n"
        "# Strict Official Compliance: stdlib + numpy + numba + torch ONLY, ZERO pickle, ZERO dynamic compilation\n\n"
    )
    with open(ROUTING_SOURCE, encoding="utf-8") as f:
        routing_src = f.read().replace("import pvs_engine as cpu\n", "").replace("cpu.", "")
    full_src = header + "import os\nimport io\n" + pvs_renamed + "\n" + routing_src + ext
    _install_files_atomic((*companion_weight_paths(out_path), str(out_path)),
                          (raw_w, raw_cpu, full_src.encode("utf-8")))
    sz_mb = os.path.getsize(out_path) / 1e6
    print(f"[BUILD] Generated {out_path} ({sz_mb:.2f} MB | weights={os.path.basename(weights_npz)} | R_min={r_min:.1f} | S_abs_min={s_abs_min:.1f})", flush=True)
    return sz_mb




# --- Check standalone imports, syntax and prohibited APIs ---
def check_ast_compliance(py_path):
    src = open(py_path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=py_path)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    if any(isinstance(node, ast.Assert) for node in ast.walk(tree)):
        raise RuntimeError("Standalone source contains assert")
    disallowed = imports - ALLOWED_IMPORTS
    if disallowed:
        raise RuntimeError(f"Disallowed imports found: {disallowed}")
    for banned in ("torch.save", "torch.load", "torch.compile", "bfloat16"):
        if banned in src:
            raise RuntimeError(f"Forbidden API found in source: {banned}")
    print(f"[PASS 1/5] AST Import Whitelist & Forbidden API Scan: imports={sorted(imports)} | 0 forbidden APIs!", flush=True)
    return sorted(imports)


def verify_embedded_cpu_weights(cand_path, cpu_weights_path=None):
    """Load the isolated standalone player and compare packed CPU weights exactly."""
    if cpu_weights_path is None:
        raise ValueError("cpu_weights_path is required")
    with open(cpu_weights_path, "rb") as f:
        raw = f.read()
    if Path(companion_pvs_nnue_weights_path(cand_path)).read_bytes() != raw:
        raise RuntimeError("PVS-NNUE companion bytes mismatch")
    expected = pack_weights(**load_cpu_weights(io.BytesIO(raw)))
    if expected.shape != (21938,):
        raise RuntimeError("Expected exactly 21,938 packed CPU float32 weights")
    digest = hashlib.sha256(raw).hexdigest()
    packed_digest = hashlib.sha256(expected.tobytes()).hexdigest()
    code = f'''
import base64, numpy as np, Team01
p = Team01.Player(force_cpu=True)
expected = np.frombuffer(base64.b64decode({base64.b64encode(expected.tobytes()).decode('ascii')!r}), dtype=np.float32)
if p.w_f32.shape != expected.shape or not np.array_equal(p.w_f32, expected):
    raise RuntimeError("Standalone CPU weights mismatch")
print("[PASS CPU weights] archive_sha256={digest} packed_sha256={packed_digest} exact_array=True")
'''
    return run_isolated_subprocess_audit(cand_path, "cpu_weights", {"CUDA_VISIBLE_DEVICES": ""}, code)


# --- Run an export audit in an isolated Python subprocess ---
def run_isolated_subprocess_audit(cand_path, mode_name, env_extra, test_code):
    tmpd = tempfile.mkdtemp(prefix=f"mcts_audit_{mode_name}_")
    try:
        shutil.copy2(str(TABLUT_DIR / 'Tablut.py'), os.path.join(tmpd, "Tablut.py"))
        shutil.copy2(cand_path, os.path.join(tmpd, "Team01.py"))
        for source, destination in zip(companion_weight_paths(cand_path), companion_weight_paths(os.path.join(tmpd, "Team01.py"))):
            shutil.copy2(source, destination)
        env = os.environ.copy()
        env.update(env_extra)
        env["OMP_NUM_THREADS"] = "1"
        env["PYTHONPATH"] = tmpd
        with open(STRICT_AUDIT_SOURCE, encoding="utf-8") as f:
            test_code = f.read() + "\n" + test_code
        proc = subprocess.run(
            [PYTHON_BIN, "-O", "-B", "-W", "error::DeprecationWarning", "-"],
            input=test_code, cwd=tmpd, env=env, capture_output=True, text=True, timeout=1800,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"[{mode_name} FAILED rc={proc.returncode}]\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        print(proc.stdout.strip(), flush=True)
        return proc.stdout.strip()
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


# --- Compute the SHA-256 digest of an exported artifact ---
def _sha256_file(path):
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


# --- Parse command-line paths and stage settings ---
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Build a standalone candidate and run five self-contained audit gates")
    ap.add_argument("--weights", required=True, help="Stage 3 stage3_MCTS_ResNet_weights_r*.npz selected archive")
    ap.add_argument("--cpu-weights", required=True, help="Stage 1 stage1_PVS_NNUE_weights_gen*.npz selected archive")
    ap.add_argument("--out-py", default=CANDIDATE_PATH)
    ap.add_argument("--r-min", type=float, default=2100.0)
    ap.add_argument("--s-abs-min", type=float, default=1500.0)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-dir", help="Output directory for stage artifacts")
    args = ap.parse_args(argv)
    if args.out_dir and not any(v.split("=")[0] == "--out-json" for v in (argv if argv is not None else sys.argv[1:])):
        args.out_json = str(Path(args.out_dir) / 'stage4_audit.json')
    elif not args.out_json:
        args.out_json = str(HERE / 'outputs' / 'stage4' / 'stage4_audit.json')

    if any(not math.isfinite(v) or v < 0 for v in (args.r_min, args.s_abs_min)):
        ap.error("Routing thresholds must be finite and nonnegative")
    try:
        _check_output_paths(args.weights, args.cpu_weights, args.out_py, args.out_json)
    except ValueError as exc:
        ap.error(str(exc))
    return args


def verify_embedded_resnet_weights(cand_path, weights_path):
    """Verify archive bytes and every loaded state tensor exactly, without a GPU."""
    raw = Path(weights_path).read_bytes()
    if Path(companion_mcts_resnet_weights_path(cand_path)).read_bytes() != raw:
        raise RuntimeError("MCTS-ResNet companion bytes mismatch")
    digest = hashlib.sha256(raw).hexdigest()
    code = f'''
import base64, io, numpy as np, torch, Team01
p = Team01.Player(force_cpu=True)
raw = p._resnet_bytes
if raw != base64.b64decode({base64.b64encode(raw).decode("ascii")!r}):
    raise RuntimeError("ResNet archive bytes mismatch")
model = Team01._MCTSTablutResNet().eval()
model.load_from_npz_bytes(raw)
with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
    for key, tensor in model.state_dict().items():
        expected = torch.from_numpy(np.ascontiguousarray(archive[key])).to(dtype=tensor.dtype).reshape(tensor.shape)
        if not torch.equal(tensor.cpu(), expected):
            raise RuntimeError("ResNet state tensor mismatch: " + key)
print("[PASS ResNet] exact archive and all state tensors; sha256={digest}")
'''
    return run_isolated_subprocess_audit(cand_path, "resnet_parity", {"CUDA_VISIBLE_DEVICES": ""}, code)


GATE3_CODE = '''
import Team01, Tablut
p1, p2 = Team01.Player(), Team01.Player()
if not (p1.use_gpu and p2.use_gpu):
    raise RuntimeError("Gate 3 requires an available GPU passing the configured routing thresholds")
for budget in (60.0, 2.5, 0.6):
    reset_player(p1, True)
    reset_player(p2, False)
    p1.remaining_budget = p2.remaining_budget = budget
    game = Tablut.Tablut()
    game.past_positions = [game.compute_zobrist_hash(True)]
    audit_continuation_game(game, p1, p2, budget=budget, max_plies=None)
print("[PASS Gate 3] uncapped Standard-INIT and low-clock torture; faults=0 overruns=0")
'''

GATE4_ROUTING_CODE = '''
import Team01
# Test the actual standalone routing implementation with measured-rate fixtures.
p = Team01.Player(force_cpu=True)
p._configure_throughput_routing(2100.0, 1500.0, True)
p.cpu_pvs_nps = 1e6
p._apply_initial_throughput_gate(100, 1.0)
if not p.use_gpu:
    raise RuntimeError("Above-threshold routing failed")
p._apply_initial_throughput_gate(1, 1.0)
if p.use_gpu:
    raise RuntimeError("Below-threshold routing failed")
p.use_gpu = True
p._monitor_throughput(100, 1.0)
if not p.use_gpu or p.low_perf_streak != 1:
    raise RuntimeError("First slow move must retain GPU")
p._monitor_throughput(4096, 1.0)
if p.low_perf_streak != 0:
    raise RuntimeError("Healthy move must reset slow streak")
p._monitor_throughput(100, 1.0)
p._monitor_throughput(100, 1.0)
if p.use_gpu or p.low_perf_streak != 2:
    raise RuntimeError("Two slow moves must release GPU")
print("[PASS Gate 4 routing] threshold boundary and two-slow-move failover")
'''

GATE4_CPU_CODE = '''
import Team01, Tablut
p1, p2 = Team01.Player(force_cpu=True), Team01.Player(force_cpu=True)
if p1.use_gpu or p2.use_gpu:
    raise RuntimeError("Forced No-GPU routing failed")
game = Tablut.Tablut()
game.past_positions = [game.compute_zobrist_hash(True)]
audit_continuation_game(game, p1, p2, budget=60.0, max_plies=None)
print("[PASS Gate 4 CPU] uncapped Official 60.0s; faults=0 overruns=0")
'''

GATE5_CODE = '''
_, gpu = load_standalone("Team01.py", require_gpu=True)
_, cpu = load_standalone("Team01.py", require_gpu=False, force_cpu=True)
standard = run_exclusive_fc_match("GPU vs own CPU Standard-INIT", gpu, cpu,
    n_pairs=1, budget_s=60.0, max_plies=None, start_mode="standard_init")
paired = run_exclusive_fc_match("GPU vs own CPU Paired-2ply", gpu, cpu,
    n_pairs=4, budget_s=60.0, max_plies=None, start_mode="paired_2ply")
for result in (standard, paired):
    if result["faults_c"] or result["faults_o"] or result["overruns"]:
        raise RuntimeError("Gate 5 match faults or overruns")
print("[PASS Gate 5] Standard-INIT=2 games Paired-2ply=8 games; faults=0 overruns=0")
'''


# --- Run the stage workflow from command-line arguments ---
def main(argv=None):
    args = parse_args(argv)
    t0 = time.perf_counter()
    input_hashes = {path: _sha256_file(path) for path in (args.weights, args.cpu_weights) if path}
    Path(args.out_py).resolve().parent.mkdir(parents=True, exist_ok=True)
    staging_dir = tempfile.mkdtemp(prefix=".stage4_", dir=Path(args.out_py).resolve().parent)
    candidate = str(Path(staging_dir) / Path(args.out_py).name)
    try:
        size = build_standalone_mcts(args.weights, candidate, args.r_min, args.s_abs_min, args.cpu_weights)
        candidate_sha = _sha256_file(candidate)
        resnet_weights_path, pvs_weights_path = companion_weight_paths(candidate)
        output_hashes = {path: _sha256_file(path) for path in (resnet_weights_path, pvs_weights_path)}
        gates = []
        imports = check_ast_compliance(candidate)
        isolated_import = run_isolated_subprocess_audit(candidate, "import", {"CUDA_VISIBLE_DEVICES": ""},
            'import Team01\nprint("[PASS isolated -O import]")')
        gates.append(dict(gate=1, passed=True, faults=0, imports=imports, output=isolated_import))
        cpu_parity = verify_embedded_cpu_weights(candidate, args.cpu_weights)
        resnet_parity = verify_embedded_resnet_weights(candidate, args.weights)
        gates.append(dict(gate=2, passed=True, faults=0, cpu_parity=cpu_parity, resnet_parity=resnet_parity))
        gpu_output = run_isolated_subprocess_audit(candidate, "gpu_clocks", {}, GATE3_CODE)
        gates.append(dict(gate=3, passed=True, faults=0, overruns=0, output=gpu_output))
        routing_output = run_isolated_subprocess_audit(candidate, "routing", {"CUDA_VISIBLE_DEVICES": ""}, GATE4_ROUTING_CODE)
        cpu_output = run_isolated_subprocess_audit(candidate, "no_gpu", {"CUDA_VISIBLE_DEVICES": ""}, GATE4_CPU_CODE)
        gates.append(dict(gate=4, passed=True, faults=0, overruns=0, routing=routing_output, output=cpu_output))
        benchmark = run_isolated_subprocess_audit(candidate, "gpu_cpu_benchmark", {}, GATE5_CODE)
        gates.append(dict(gate=5, passed=True, faults=0, overruns=0, output=benchmark))
        audited_hashes = {candidate: candidate_sha, **output_hashes, **input_hashes}
        if any(_sha256_file(path) != digest for path, digest in audited_hashes.items()):
            raise RuntimeError("Candidate, companion weights or build inputs changed during audit")
        final_paths = (*companion_weight_paths(args.out_py), args.out_py)
        staged_paths = (resnet_weights_path, pvs_weights_path, candidate)
        resnet_weights_path, pvs_weights_path = companion_weight_paths(args.out_py)
        report = dict(mcts_resnet_weights_path=resnet_weights_path, pvs_nnue_weights_path=pvs_weights_path,
                      mcts_resnet_weights_sha256=output_hashes[staged_paths[0]], pvs_nnue_weights_sha256=output_hashes[staged_paths[1]],
                      mcts_resnet_weights_size=os.path.getsize(staged_paths[0]), pvs_nnue_weights_size=os.path.getsize(staged_paths[1]),
                      gates=gates, candidate_sha256=candidate_sha, input_sha256=input_hashes,
                      out_py=args.out_py, file_mb=size, r_min=args.r_min, s_abs_min=args.s_abs_min,
                      elapsed_sec=round(time.perf_counter() - t0, 1))
        destination = Path(args.out_json).resolve()
        report = _report_relative_paths(report, destination.parent)
        report_payload = json.dumps(report, indent=2).encode("utf-8")
        _install_files_atomic((*final_paths, destination),
                              [Path(path).read_bytes() for path in staged_paths] + [report_payload])
        for final, staged in zip(final_paths, staged_paths):
            if _sha256_file(final) != audited_hashes[staged]:
                raise RuntimeError("Installed artifact differs from audited bundle")
        if destination.read_bytes() != report_payload:
            raise RuntimeError("Installed audit differs from written payload")
    finally:
        shutil.rmtree(staging_dir)
    print(f"ALL 5 GATES PASSED: {args.out_py}", flush=True)
    return report


if __name__ == "__main__":
    main()
