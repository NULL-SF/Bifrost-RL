"""Train and evaluate the Stage 3 ResNet-MCTS player.
Validate replay pools and share inference helpers with Stage 4 export."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
TABLUT_DIR = next((p for p in (HERE, HERE.parent, HERE.parent.parent)
                   if (p / "Tablut.py").is_file()), None)
if TABLUT_DIR is None:
    raise FileNotFoundError("Place official Tablut.py beside train/ or in its parent directory")
sys.path.insert(0, str(TABLUT_DIR))
sys.path.insert(0, str(HERE))
import json
import math
import os
import tempfile
import time
import numpy as np
import torch
import torch.nn.functional as F
import pvs_engine as pvs_live
from throughput import MCTSThroughputRouting
from encoding import IN_PLANES, POLICY_SIZE, D4_SQ_INV, D4_ACT_FWD, encode_batch_10x9x9, encode_board_10x9x9_into
from resnet import TablutResNet
from mcts_core import MCTSPlayer, NODE_UNEXPANDED, MAX_NODES, MAX_EDGES, mcts_expand_node, mcts_collect_batch, mcts_finish_batch

def validate_rl_pool_arrays(mp_d, src_desc="pool"):
    """Validate replay array shapes, ranges and finite values before dtype conversion."""
    for k in ("boards", "turns", "pi_k", "pr_k", "q_att", "outcomes", "ply_frac"):
        if k not in mp_d:
            raise ValueError(f"Missing key '{k}' in {src_desc}")
    boards = mp_d["boards"]
    turns = mp_d["turns"]
    pi_k = mp_d["pi_k"]
    pr_k = mp_d["pr_k"]
    q_att = mp_d["q_att"]
    outcomes = mp_d["outcomes"]
    ply_frac = mp_d["ply_frac"]
    n = len(boards)
    if n < 1:
        raise ValueError(f"Empty replay pool in {src_desc}")
    if boards.ndim != 2 or boards.shape != (n, 81) or not np.issubdtype(boards.dtype, np.integer):
        raise ValueError(f"Invalid boards shape/dtype in {src_desc}: {boards.shape} {boards.dtype}")
    if int(np.min(boards)) < 0 or int(np.max(boards)) > 4:
        raise ValueError(f"Board cells outside {{0..4}} in {src_desc}: [{np.min(boards)}, {np.max(boards)}]")
    if np.any(boards[:, :40] == 4) or np.any(boards[:, 41:] == 4):
        raise ValueError(f"CASTLE(4) found outside center square 40 in {src_desc}")
    if turns.shape != (n,) or not np.issubdtype(turns.dtype, np.integer) or not np.all((turns == 0) | (turns == 1)):
        raise ValueError(f"Invalid turns in {src_desc}: {turns.shape} {turns.dtype}")
    if outcomes.shape != (n,) or not np.issubdtype(outcomes.dtype, np.integer) or not np.all(np.isin(outcomes, [-1, 0, 1, 2])):
        raise ValueError(f"Invalid outcomes in {src_desc}: {outcomes.shape} {outcomes.dtype}")
    if pi_k.ndim != 2 or pi_k.shape[0] != n or pi_k.shape[1] < 1 or not np.issubdtype(pi_k.dtype, np.integer):
        raise ValueError(f"Invalid pi_k shape/dtype in {src_desc}: {pi_k.shape} {pi_k.dtype}")
    if pr_k.shape != pi_k.shape or not np.issubdtype(pr_k.dtype, np.number) or not np.all(np.isfinite(pr_k)):
        raise ValueError(f"Invalid/non-finite pr_k in {src_desc}: {pr_k.shape} {pr_k.dtype}")
    valid_pi = (pi_k == -1) | ((pi_k >= 0) & (pi_k < 2592))
    if not np.all(valid_pi):
        raise ValueError(f"Out-of-range/invalid sentinel in pi_k in {src_desc}: min={np.min(pi_k)}, max={np.max(pi_k)}")
    if float(np.min(pr_k)) < 0.0:
        raise ValueError(f"Negative policy probability in pr_k in {src_desc}: min={np.min(pr_k)}")
    if np.any(pr_k[pi_k == -1] != 0.0):
        raise ValueError(f"Non-zero probability on sentinel pi_k==-1 padding in {src_desc}")
    row_sums = np.sum(pr_k, axis=1)
    if not np.all(np.isfinite(row_sums)) or np.any(row_sums <= 0.0) or np.any(np.abs(row_sums - 1.0) > 1e-2):
        raise ValueError(f"Unnormalized pr_k row sums in {src_desc}: min={np.min(row_sums)}, max={np.max(row_sums)}")
    if q_att.shape != (n,) or not np.issubdtype(q_att.dtype, np.number) or not np.all(np.isfinite(q_att)):
        raise ValueError(f"Invalid/non-finite q_att in {src_desc}")
    if float(np.min(q_att)) < -1.001 or float(np.max(q_att)) > 1.001:
        raise ValueError(f"q_att out of [-1, 1] in {src_desc}: [{np.min(q_att)}, {np.max(q_att)}]")
    if ply_frac.shape != (n,) or not np.issubdtype(ply_frac.dtype, np.number) or not np.all(np.isfinite(ply_frac)):
        raise ValueError(f"Invalid/non-finite ply_frac in {src_desc}")
    if float(np.min(ply_frac)) < 0.0 or float(np.max(ply_frac)) > 1.0:
        raise ValueError(f"ply_frac out of [0, 1] in {src_desc}: [{np.min(ply_frac)}, {np.max(ply_frac)}]")

def finetune_wide_lowlr(base_npz, pools, out_npz, dev, lr=8e-5, epochs=6, unbiased_uniform=True, train_seed: int = 0):
    """Fine-tune with a low learning rate and uniform sample weights of 1.0."""
    if not unbiased_uniform:
        raise ValueError("Only uniform sample weights are supported")
    t0 = time.perf_counter()
    bs_l, ts_l, pk_l, pr_l, wdl_l, oc_l = [], [], [], [], [], []
    for p_idx, mp_d in enumerate(pools):
        validate_rl_pool_arrays(mp_d, src_desc=f"finetune_pool[{p_idx}]")
        bs_l.append(mp_d["boards"]); ts_l.append(mp_d["turns"])
        pk_l.append(mp_d["pi_k"]); pr_l.append(mp_d["pr_k"])
        qa = mp_d["q_att"].astype(np.float32)
        oc_int = mp_d["outcomes"].astype(np.int8)
        pf = mp_d["ply_frac"].astype(np.float32)
        q_cl = np.clip(qa, -1.0, 1.0).astype(np.float32)
        # Exact expectation-preserving WDL bootstrap: W + D + L == 1 and W - L == q_cl identically!
        d_q = np.minimum(0.14 * np.exp(-((q_cl / 0.55) ** 2)), 1.0 - np.abs(q_cl)).astype(np.float32)
        w_q = np.maximum(0.0, 0.5 * (1.0 - d_q + q_cl)).astype(np.float32)
        l_q = np.maximum(0.0, 0.5 * (1.0 - d_q - q_cl)).astype(np.float32)
        wq = np.stack([w_q, d_q, l_q], axis=1).astype(np.float32)
        wo = np.zeros((len(oc_int), 3), dtype=np.float32)
        wo[oc_int == 1, 0] = 1.0; wo[oc_int == 0, 1] = 1.0; wo[oc_int == -1, 2] = 1.0
        # oc==2 denotes unfinished 160-ply truncation (NOT an official draw!) -> lam=0.0 (100% MCTS bootstrap!)
        lam = np.where(oc_int == 2, 0.0, np.where(oc_int == 0, 0.40, np.clip(0.55 + 0.30 * pf, 0.55, 0.85))).astype(np.float32)
        wdl = (1.0 - lam[:, None]) * wq + lam[:, None] * wo
        wdl /= np.sum(wdl, axis=1, keepdims=True)
        wdl_l.append(wdl.astype(np.float32)); oc_l.append(oc_int)

    boards = np.concatenate(bs_l, axis=0)
    turns = np.concatenate(ts_l, axis=0)
    pi_k = np.concatenate(pk_l, axis=0).astype(np.int64)
    pr_k = np.concatenate(pr_l, axis=0).astype(np.float32)
    wdl_all = np.concatenate(wdl_l, axis=0)
    outcomes = np.concatenate(oc_l, axis=0)

    sw = np.ones(len(outcomes), dtype=np.float32)

    X_np = encode_batch_10x9x9(boards, turns)
    X_t = torch.from_numpy(X_np).to(device=dev, dtype=torch.float16)
    W_t = torch.from_numpy(wdl_all).to(device=dev, dtype=torch.float32)
    PK_t = torch.from_numpy(pi_k).to(device=dev, dtype=torch.long)
    PR_t = torch.from_numpy(pr_k).to(device=dev, dtype=torch.float32)
    SW_t = torch.from_numpy(sw).to(device=dev, dtype=torch.float32)
    del X_np

    d4_sq_inv_t = torch.from_numpy(D4_SQ_INV).to(device=dev, dtype=torch.long)
    d4_act_fwd_t = torch.from_numpy(D4_ACT_FWD).to(device=dev, dtype=torch.long)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = TablutResNet(in_planes=IN_PLANES, channels=128, n_blocks=10).to(dev)
    model.load_from_npz(base_npz)
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.15)
    scaler = torch.amp.GradScaler("cuda")

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(train_seed))
    n_tot = X_t.shape[0]; bs = 512
    last_vl = 0.0; last_pl = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tot, generator=gen, device=dev)
        sym_all = torch.randint(0, 8, (n_tot,), generator=gen, device=dev)
        vl_s = 0.0; pl_s = 0.0; steps = 0
        for s in range(0, n_tot, bs):
            idx = perm[s : s + bs]
            B = idx.shape[0]
            sym_b = sym_all[idx]
            idx_sq = d4_sq_inv_t[sym_b].unsqueeze(1).expand(B, IN_PLANES, 81)
            xb = torch.gather(X_t[idx].reshape(B, IN_PLANES, 81), 2, idx_sq).reshape(B, IN_PLANES, 9, 9).to(memory_format=torch.channels_last)

            pkb = PK_t[idx]; prb = PR_t[idx]
            valid = pkb >= 0
            pk_safe = torch.clamp(pkb, min=0)
            pk_aug = d4_act_fwd_t[sym_b.unsqueeze(1).expand_as(pk_safe), pk_safe]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p_log, v_log = model(xb)
                v_ce = -(W_t[idx] * F.log_softmax(v_log, dim=1)).sum(dim=1)
                v_loss = (v_ce * SW_t[idx]).mean()
                log_p = F.log_softmax(p_log, dim=1)
                p_ce = -(prb * valid.to(prb.dtype) * torch.gather(log_p, 1, pk_aug)).sum(dim=1)
                p_loss = (p_ce * SW_t[idx]).mean()
                loss = v_loss + 0.85 * p_loss

            if not (math.isfinite(float(v_loss.item())) and math.isfinite(float(p_loss.item())) and math.isfinite(float(loss.item()))):
                raise RuntimeError(f"Non-finite training loss at epoch {ep}: v={v_loss.item()} p={p_loss.item()}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            vl_s += float(v_loss.item()); pl_s += float(p_loss.item()); steps += 1
        sched.step()
        last_vl = vl_s / steps; last_pl = pl_s / steps
        if ep in (1, 3, epochs):
            print(f"    [MCTS-ResNet-Finetune ep {ep:2d}/{epochs}] v_loss={last_vl:.4f} | p_loss={last_pl:.4f} | n={n_tot:,} (wide {len(pools)}-pool)", flush=True)

    model.eval()
    for p_name, p_val in model.named_parameters():
        if not torch.isfinite(p_val).all():
            raise RuntimeError(f"Non-finite parameter '{p_name}' after fine-tuning!")
    out_dir = os.path.dirname(os.path.abspath(out_npz))
    fd, tmp_npz = tempfile.mkstemp(prefix=".tmp_ft_", suffix=".npz", dir=out_dir)
    os.close(fd)
    try:
        model.export_fp16_npz(tmp_npz)
        with np.load(tmp_npz, allow_pickle=False) as d_chk:
            for k in d_chk.files:
                if not np.all(np.isfinite(d_chk[k])):
                    raise RuntimeError(f"Non-finite exported fp16 tensor '{k}' in {tmp_npz}")
        os.replace(tmp_npz, out_npz)
    except Exception:
        if os.path.exists(tmp_npz):
            os.unlink(tmp_npz)
        raise
    del X_t, W_t, PK_t, PR_t, SW_t, model
    torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    print(f"  [Saved {out_npz}] ({os.path.getsize(out_npz)/1e6:.2f} MB) in {dt:.1f}s", flush=True)
    return {"v_loss": round(last_vl, 4), "p_loss": round(last_pl, 4), "n_pos": n_tot, "sec": round(dt, 1)}

def measure_pvs_cpu_nps(p_pvs):
    """Measure CPU search speed using the player's own engine and buffer layout."""
    eng = sys.modules[type(p_pvs).__module__]
    p_pvs.s_i8[:81] = eng.INIT_ARR
    p_pvs.s_u64[eng.O64_HIST] = eng.compute_zobrist(eng.INIT_ARR, True, eng.ZOBRIST_TABLE)
    t0 = time.perf_counter()
    _, _, nodes, _ = eng.search_root_packed(
        5, -eng.WIN_SCORE, eng.WIN_SCORE,
        True, -30, 1, p_pvs.use_nnue, 0, t0 + 0.5,
        p_pvs.s_i8, p_pvs.s_i16, p_pvs.s_i32, p_pvs.s_u64, p_pvs.s_f32, p_pvs.w_f32,
    )
    dt = max(1e-4, time.perf_counter() - t0)
    return float(nodes) / dt

class FullMCTSPlayer(MCTSThroughputRouting, MCTSPlayer):
    """Combine ResNet-MCTS inference, throughput routing and tactical move checks."""

    # --- Initialize buffers and configuration ---
    def __init__(self, resnet_weights_path, batch_size=32, mate_guard_ms=12.0, throttle_mult=0.0, zero_contempt=True,
                 cpu_weights_path=None, r_min=0.0, s_abs_min=0.0, enable_throughput_failover=False):
        self._configure_throughput_routing(r_min, s_abs_min, enable_throughput_failover)
        if cpu_weights_path is not None:
            pvs_live.load_cpu_weights(cpu_weights_path)
        super().__init__(
            cpu_weights_path=cpu_weights_path,
            resnet_weights_path=resnet_weights_path,
            batch_size=batch_size,
            throttle_mult=throttle_mult,
            channels=128,
            n_blocks=10,
            zero_contempt=zero_contempt,
        )
        self.mate_guard_sec = float(mate_guard_ms) / 1000.0
        self.mate_hits = 0
        self.blunder_saves = 0
        self.full_batch_s = max(0.002, 2.0 * float(getattr(self, "gpu_batch_ms", 2.0)) / 1000.0)
        if self.enable_throughput_failover:
            self.cpu_pvs_nps = self._benchmark_cpu_pvs_nps()
        if self.use_gpu:
            # Measure realistic end-to-end full batch latency (collect + GPU + finish) once!
            try:
                self.node_top[0] = 1
                self.edge_top[0] = 0
                self.node_state[0] = NODE_UNEXPANDED
                self.node_n[0] = 0
                encode_board_10x9x9_into(pvs_live.INIT_ARR, True, self.b_feats, 0)
                self.b_turns[0] = np.int8(1)
                pr0, _ = self._gpu_eval_batch(1, self.b_turns)
                mcts_expand_node(
                    0, pvs_live.INIT_ARR, True, pr0[0],
                    self.node_state, self.node_first_edge, self.node_n_edges, self.node_term_val,
                    self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                    self.edge_top, self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
                )
                B_w = self.batch_size
                n_wb = 12 if self.enable_throughput_failover else 4
                tb0 = time.perf_counter()
                for _ in range(n_wb):
                    n_ev = mcts_collect_batch(
                        B_w, pvs_live.INIT_ARR, True, 0.0, self.c_puct, self.fpu_red,
                        self.hist_u64, 0,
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
                        B_w, p_np, v_stm,
                        self.node_state, self.node_first_edge, self.node_n_edges, self.node_n, self.node_term_val,
                        self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                        self.edge_top,
                        self.b_boards, self.b_turns, self.b_leaf_nid, self.b_leaf_term, self.b_leaf_tv,
                        self.b_path_edges, self.b_path_len,
                        self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
                    )
                dt_wb = max(1e-4, time.perf_counter() - tb0)
                self.full_batch_s = max(0.001, dt_wb / float(n_wb))
                self._apply_initial_throughput_gate(n_wb, dt_wb)
            except Exception:
                self._release_gpu()

    # --- Search for a forced win within three plies ---
    def _find_mate_in_3(self, arr, is_attacker, n_hist, budget_sec):
        self.s_i8[:81] = arr
        dl = time.perf_counter() + budget_sec
        mv, sc, _, ab = pvs_live.search_root_packed(
            3, pvs_live.MATE_BOUND - 200, pvs_live.MATE_BOUND - 199,
            is_attacker, -30, n_hist, self.use_nnue, 0, dl,
            self.s_i8, self.s_i16, self.s_i32, self.s_u64, self.s_f32, self.w_f32,
        )
        if ab == 0 and int(mv) >= 0 and int(sc) >= pvs_live.MATE_BOUND - 200:
            return int(mv)
        return -1

    def _opponent_mate_in_3_state(self, arr, mv, is_attacker, n_hist, budget_sec):
        """Return 1 for a proven opponent win, 0 for safety or -1 for a timeout.
Check immediate wins before searching deeper continuations."""
        self.s_i8[:81] = arr
        h0, h1, ksq, na, nd = pvs_live.init_bb_packed(self.s_i8, self.s_i32, self.s_f32, self.w_f32)
        h0, h1 = np.uint64(h0), np.uint64(h1)
        _, nh0, nh1, nksq, na2, nd2 = pvs_live.apply_move_packed(
            int(mv), 0, h0, h1, ksq, na, nd, False, self.s_i8, self.s_i32, self.s_f32, self.w_f32
        )
        if (is_attacker and nksq == -1) or (not is_attacker and ((nksq >= 0 and pvs_live.IS_EDGE[nksq] == 1) or na2 < 2)):
            return 0
        opp_att = not is_attacker
        post_h = np.uint64(nh0) if opp_att else np.uint64(nh1)
        for idx in range(n_hist):
            if self.s_u64[pvs_live.O64_HIST + idx] == post_h:
                return 0
        post_arr = self.s_i8[:81].copy()

        # search_root_packed returns sc=0 when n_moves==1, so handle single-reply positions explicitly.
        nm_opp = pvs_live.generate_moves_packed(nksq, opp_att, pvs_live.O16_MOVES, self.s_i32, self.s_i16)
        if nm_opp == 0:
            return 0
        nh0_u = np.uint64(nh0); nh1_u = np.uint64(nh1)
        for i in range(nm_opp):
            omv = int(self.s_i16[pvs_live.O16_MOVES + i])
            nc2, _, _, nksq2, na3, _ = pvs_live.apply_move_packed(
                omv, 1, nh0_u, nh1_u, nksq, na2, nd2, False, self.s_i8, self.s_i32, self.s_f32, self.w_f32
            )
            pvs_live.undo_move_packed(omv, 1, nc2, self.s_i8, self.s_i32)
            if (opp_att and nksq2 == -1) or ((not opp_att) and ((nksq2 >= 0 and pvs_live.IS_EDGE[nksq2] == 1) or na3 < 2)):
                return 1
        if nm_opp == 1:
            # Forced non-winning opponent move -> re-init bitboards & fresh NNUE acc[1], then depth-2 PVS
            omv = int(self.s_i16[pvs_live.O16_MOVES])
            pvs_live.apply_move_packed(
                omv, 0, nh0_u, nh1_u, nksq, na2, nd2, False, self.s_i8, self.s_i32, self.s_f32, self.w_f32
            )
            nh0_2, nh1_2, nksq2, na3, nd3 = pvs_live.init_bb_packed(self.s_i8, self.s_i32, self.s_f32, self.w_f32)
            _a0 = pvs_live.OF32_ACC
            _h1 = pvs_live.NNUE_H1
            self.s_f32[_a0 + _h1 : _a0 + 2 * _h1] = self.s_f32[_a0 : _a0 + _h1]
            # Append post_h into scratch history (parity with live Team01.py) and restore in try/finally!
            if n_hist < pvs_live.MAX_HIST:
                self.s_u64[pvs_live.O64_HIST + n_hist] = post_h
                n_hist_post = n_hist + 1
            else:
                self.s_u64[pvs_live.O64_HIST : pvs_live.O64_HIST + pvs_live.MAX_HIST - 1] = self.hist_u64[1 : pvs_live.MAX_HIST]
                self.s_u64[pvs_live.O64_HIST + pvs_live.MAX_HIST - 1] = post_h
                n_hist_post = pvs_live.MAX_HIST
            self.s_u64[pvs_live.O64_PATH] = post_h
            self.s_u64[pvs_live.O64_NODES] = np.uint64(0)
            self.s_i8[pvs_live.O8_ABORT] = np.int8(0)
            dl = time.perf_counter() + budget_sec
            try:
                sc = -pvs_live.pvs_search_packed(
                    np.uint64(nh0_2), np.uint64(nh1_2), nksq2, na3, nd3,
                    2, -(pvs_live.MATE_BOUND - 199), -(pvs_live.MATE_BOUND - 200),
                    is_attacker, 1, -30, 3, omv, n_hist_post, self.use_nnue, 0, dl,
                    self.s_i8, self.s_i16, self.s_i32, self.s_u64, self.s_f32, self.w_f32,
                )
            finally:
                self.s_u64[pvs_live.O64_HIST : pvs_live.O64_HIST + n_hist] = self.hist_u64[:n_hist]
            if self.s_i8[pvs_live.O8_ABORT] != 0:
                return -1
            return 1 if int(sc) >= pvs_live.MATE_BOUND - 200 else 0

        if n_hist < pvs_live.MAX_HIST:
            self.s_u64[pvs_live.O64_HIST + n_hist] = post_h
            n_hist_post = n_hist + 1
        else:
            self.s_u64[pvs_live.O64_HIST : pvs_live.O64_HIST + pvs_live.MAX_HIST - 1] = self.hist_u64[1 : pvs_live.MAX_HIST]
            self.s_u64[pvs_live.O64_HIST + pvs_live.MAX_HIST - 1] = post_h
            n_hist_post = pvs_live.MAX_HIST
        self.s_i8[:81] = post_arr
        dl = time.perf_counter() + budget_sec
        try:
            _, sc, _, ab = pvs_live.search_root_packed(
                3, pvs_live.MATE_BOUND - 200, pvs_live.MATE_BOUND - 199,
                opp_att, -30, n_hist_post, self.use_nnue, 0, dl,
                self.s_i8, self.s_i16, self.s_i32, self.s_u64, self.s_f32, self.w_f32,
            )
        finally:
            self.s_u64[pvs_live.O64_HIST : pvs_live.O64_HIST + n_hist] = self.hist_u64[:n_hist]
        if ab != 0:
            return -1
        return 1 if int(sc) >= pvs_live.MATE_BOUND - 200 else 0

    # --- Clear search state and routing streak for an explicit game reset ---
    def _reset_game_state(self, is_attacker):
        super()._reset_game_state(is_attacker)
        self.low_perf_streak = 0

    def _choose_move(self, board_2d, is_attacker):
        """Exact production Team01.py ordering: 1-ply win -> Mate Guard -> GPU MCTS -> Blunder Guard -> single _finalize_move!"""
        t0 = time.perf_counter()
        arr = pvs_live.board_to_array(board_2d)
        if self._detect_new_game(is_attacker, arr):
            self._reset_game_state(is_attacker)
            self.low_perf_streak = 0
        if not self.use_gpu:
            self.remaining_budget = max(0.0, self.remaining_budget - (time.perf_counter() - t0))
            return pvs_live.Player._choose_move(self, board_2d, is_attacker)

        cur_hash = pvs_live.compute_zobrist(arr, is_attacker, pvs_live.ZOBRIST_TABLE)
        if not self.game_history or self.game_history[-1] != cur_hash:
            self.game_history.append(cur_hash)
        n_hist = min(len(self.game_history), pvs_live.MAX_HIST)
        for idx in range(n_hist):
            h = self.game_history[len(self.game_history) - n_hist + idx]
            self.hist_u64[idx] = h
            self.s_u64[pvs_live.O64_HIST + idx] = h

        self.node_n[0] = np.int32(0)
        self.node_n_edges[0] = np.int16(0)
        self.node_first_edge[0] = np.int32(-1)

        self.s_i8[:81] = arr
        h0, h1, ksq, na, nd = pvs_live.init_bb_packed(self.s_i8, self.s_i32, self.s_f32, self.w_f32)
        h0, h1 = np.uint64(h0), np.uint64(h1)
        nm = pvs_live.generate_moves_packed(ksq, is_attacker, pvs_live.O16_MOVES, self.s_i32, self.s_i16)
        if nm == 0:
            return [[0, 0], [0, 0]]
        first_legal_mv = int(self.s_i16[pvs_live.O16_MOVES])
        if nm == 1:
            self._finalize_move(arr, first_legal_mv, is_attacker, t0)
            return [[first_legal_mv // 81 // 9, (first_legal_mv // 81) % 9], [(first_legal_mv % 81) // 9, (first_legal_mv % 81) % 9]]
        legal_set = {int(self.s_i16[pvs_live.O16_MOVES + i]) for i in range(nm)}

        # 1. Exact 1-ply immediate win (0 ms)
        for i in range(nm):
            mv = int(self.s_i16[pvs_live.O16_MOVES + i])
            n_caps, _, _, nksq, na2, _ = pvs_live.apply_move_packed(
                mv, 0, h0, h1, ksq, na, nd, False, self.s_i8, self.s_i32, self.s_f32, self.w_f32
            )
            pvs_live.undo_move_packed(mv, 0, n_caps, self.s_i8, self.s_i32)
            if (is_attacker and nksq == -1) or (not is_attacker and ((nksq >= 0 and pvs_live.IS_EDGE[nksq] == 1) or na2 < 2)):
                self.last_eval = pvs_live.WIN_SCORE - 1
                self._finalize_move(arr, mv, is_attacker, t0)
                return [[mv // 81 // 9, (mv // 81) % 9], [(mv % 81) // 9, (mv % 81) % 9]]

        # Immediate wins were checked above; an exhausted clock needs no neural evaluation.
        if self.remaining_budget <= 0.02:
            mv = first_legal_mv
            self._finalize_move(arr, mv, is_attacker, t0)
            from_sq, to_sq = divmod(mv, 81)
            return [[from_sq // 9, from_sq % 9], [to_sq // 9, to_sq % 9]]

        # 2. Root Deterministic 3-Ply Mate-Only Guard (<= 5.5ms, gated by remaining_budget > 2.0s)
        if self.remaining_budget > 2.0:
            mate_mv = self._find_mate_in_3(arr, is_attacker, n_hist, self.mate_guard_sec * 0.45)
            if mate_mv >= 0 and mate_mv in legal_set:
                self.mate_hits += 1
                self.last_eval = pvs_live.WIN_SCORE - 3
                self._finalize_move(arr, mate_mv, is_attacker, t0)
                return [[mate_mv // 81 // 9, (mate_mv // 81) % 9], [(mate_mv % 81) // 9, (mate_mv % 81) % 9]]

        soft_time, hard_time = self._allocate_time()
        deadline = t0 + soft_time
        hard_deadline = min(t0 + hard_time, t0 + max(0.0, self.remaining_budget - 0.005))
        contempt_v = 0.0 if self.zero_contempt else (-0.14 if self.last_eval > 120 else (0.12 if self.last_eval < -280 else -0.05))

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

        # 3. Full CUDA-Graph Batched GPU MCTS (direct execution; single _finalize_move at end!)
        self.node_top[0] = 1
        self.edge_top[0] = 0
        self.node_state[0] = NODE_UNEXPANDED
        self.node_n[0] = 0
        encode_board_10x9x9_into(arr, is_attacker, self.b_feats, 0)
        self.b_turns[0] = np.int8(1 if is_attacker else 0)
        try:
            t_search0 = time.perf_counter()
            p_root, _ = self._gpu_eval_batch(1, self.b_turns)
            mcts_expand_node(
                0, arr, is_attacker, p_root[0],
                self.node_state, self.node_first_edge, self.node_n_edges, self.node_term_val,
                self.edge_move, self.edge_child, self.edge_prior, self.edge_n, self.edge_w, self.edge_vloss,
                self.edge_top, self.s_i8, self.s_i16, self.s_i32, self.s_f32, self.w_f32,
            )

            while True:
                now = time.perf_counter()
                if self.node_top[0] >= MAX_NODES - B - 4 or self.edge_top[0] >= MAX_EDGES - 150 * B:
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
                        e0_c = int(self.node_first_edge[0])
                        ne_c = int(self.node_n_edges[0])
                        if ne_c >= 2 and n_sims >= 256:
                            ns_c = self.edge_n[e0_c : e0_c + ne_c]
                            top2 = np.partition(ns_c, -2)[-2:]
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
            self._release_gpu()
            self.remaining_budget = max(0.0, self.remaining_budget - (time.perf_counter() - t0))
            return pvs_live.Player._choose_move(self, board_2d, is_attacker)

        self._monitor_throughput(n_sims, time.perf_counter() - t_search0)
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

        # 4. Post-MCTS 4-Ply Blunder Guard BEFORE single _finalize_move (exact Team01.py parity!)
        if (self.remaining_budget - (time.perf_counter() - t0)) > 2.0 and ne >= 2 and n_sims > 0:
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

# --- Save self-play arrays as an uncompressed np.savez replay archive ---
def _save_pool(path, pool, meta=None):
    tmp_path = path[:-4] + ".tmp.npz" if path.endswith(".npz") else (path + ".tmp.npz")
    payload = dict(
        boards=pool["boards"],
        turns=pool["turns"],
        pi_k=pool["pi_k"],
        pr_k=pool["pr_k"],
        q_att=pool["q_att"],
        outcomes=pool["outcomes"],
        ply_frac=pool["ply_frac"],
        stats_json=np.array(json.dumps(pool["stats"])),
    )
    if meta is not None:
        payload["meta_json"] = np.array(json.dumps(meta))
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, path)
