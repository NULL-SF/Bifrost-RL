#!/usr/bin/env python3
"""Stage 2: initialize the ResNet policy and value heads from teacher targets.
Split by D4 equivalence, handle unfinished games and apply symmetry augmentation.
Export supervised weights for Stage 3 ResNet-MCTS training."""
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
import hashlib
import json
import math
import os
import tempfile
import time
import numpy as np
import torch
import torch.nn.functional as F


from encoding import (
    IN_PLANES, POLICY_SIZE, D4_SQ_INV, D4_ACT_FWD,
    encode_batch_10x9x9, run_d4_policy_bijection_test,
)
from resnet import TablutResNet
import pvs_engine as pvs_clean

POLICY_CLEAN_NPZ = str(HERE / "outputs" / "stage2" / "stage2_policy_dataset.npz")
OUT_NPZ = str(HERE / "outputs" / "stage2" / "stage2_MCTS_ResNet_weights_pretrained.npz")
OUT_JSON = str(HERE / "outputs" / "stage2" / "stage2_MCTS_ResNet_results.json")


def build_wdl_targets_clean(q_att, outcomes, ply_frac):
    """Build attacker/draw/defender targets, using search values for unfinished games."""
    K = 520.0
    p_q = 1.0 / (1.0 + np.exp(-np.clip(q_att / K, -20.0, 20.0)))
    d_q = 0.16 * np.exp(-((q_att / 380.0) ** 2))
    wdl_q = np.stack([p_q * (1.0 - d_q), d_q, (1.0 - p_q) * (1.0 - d_q)], axis=1).astype(np.float32)

    wdl_o = np.zeros((len(outcomes), 3), dtype=np.float32)
    wdl_o[outcomes == 1, 0] = 1.0
    wdl_o[outcomes == 0, 1] = 1.0
    wdl_o[outcomes == -1, 2] = 1.0

    # oc==2 (unfinished truncation) -> lam=0.0 (100% pure search-value target, ZERO fake draw label!)
    lam = np.where(
        outcomes == 2,
        0.0,
        np.where(outcomes == 0, 0.35, np.clip(0.50 + 0.35 * ply_frac, 0.50, 0.85)),
    ).astype(np.float32)
    wdl = ((1.0 - lam[:, None]) * wdl_q + lam[:, None] * wdl_o).astype(np.float32)
    wdl /= np.sum(wdl, axis=1, keepdims=True)
    p_scalar = (wdl[:, 0] + 0.5 * wdl[:, 1]).astype(np.float32)
    return wdl, p_scalar


def compute_unbiased_weights_clean(outcomes_train):
    """Return uniform sample weights for calibrated probability training."""
    if len(outcomes_train) == 0:
        raise RuntimeError("Empty training outcomes array!")
    return np.ones(len(outcomes_train), dtype=np.float32)


def compute_d4_canonical_keys(boards, turns):
    """Compute exact D4-equivalence-class key for every (board, turn) row (vectorized over all 8 symmetries)."""
    n = len(boards)
    # Apply all 8 symmetries: shape (8, n, 81) -> min lexicographic bytes per row!
    # Convert to uint8 for clean lexicographic bytes comparison
    b_u8 = boards.astype(np.uint8)
    t_u8 = turns.astype(np.uint8)
    # Build all 8 transformed views: (n, 8, 81)
    sym_b = np.stack([b_u8[:, D4_SQ_INV[s]] for s in range(8)], axis=1)
    canon_keys = []
    for i in range(n):
        best_b = min(sym_b[i, s].tobytes() for s in range(8))
        canon_keys.append(best_b + bytes((int(t_u8[i]),)))
    return canon_keys


def split_by_d4_equivalence(boards, turns, val_frac=0.10, seed=2026, pin_init_train=True):
    """Strict D4-equivalence-class train/val split guaranteeing ZERO exact and ZERO D4-symmetric leakage!

    When pin_init_train=True, removes the official INIT (board, attacker-to-move) D4 equivalence class
    from val_cls_set before constructing masks so tournament Move-1 is always in training.
    """
    canon_keys = compute_d4_canonical_keys(boards, turns)
    uniq_keys = sorted(set(canon_keys))
    if len(uniq_keys) < 2:
        raise RuntimeError(f"Need at least 2 distinct D4 classes for train/val split, got {len(uniq_keys)}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq_keys))
    n_val_cls = max(1, int(len(uniq_keys) * val_frac))
    val_cls_set = {uniq_keys[idx] for idx in perm[:n_val_cls]}
    if pin_init_train:
        init_key = compute_d4_canonical_keys(
            pvs_clean.INIT_ARR.reshape(1, 81), np.array([1], dtype=np.int8)
        )[0]
        if init_key in val_cls_set:
            val_cls_set.discard(init_key)
            if not val_cls_set:
                for idx in perm:
                    cand = uniq_keys[idx]
                    if cand != init_key:
                        val_cls_set.add(cand)
                        break
    vm = np.array([k in val_cls_set for k in canon_keys], dtype=bool)
    tm = ~vm
    # Hard mathematical zero-leakage verification (immune to python -O)!
    tr_set = {canon_keys[i] for i in range(len(canon_keys)) if tm[i]}
    va_set = {canon_keys[i] for i in range(len(canon_keys)) if vm[i]}
    overlap = tr_set & va_set
    if len(overlap) != 0:
        raise RuntimeError(f"FATAL D4 leakage detected: {len(overlap)} classes!")
    if not np.any(tm) or not np.any(vm):
        raise RuntimeError(f"Empty train/val split: train={int(tm.sum())}, val={int(vm.sum())}")
    return tm, vm, len(uniq_keys)


# --- Apply sampled D4 transforms to board planes and policy targets ---
def gpu_d4_augment(x_bchw, pi_b, sym_b, d4_sq_inv_t, d4_act_fwd_t):
    B, C, H, W = x_bchw.shape
    x_flat = x_bchw.reshape(B, C, 81)
    idx_sq = d4_sq_inv_t[sym_b].unsqueeze(1).expand(B, C, 81)
    x_aug = torch.gather(x_flat, 2, idx_sq).reshape(B, C, 9, 9)
    pi_aug = d4_act_fwd_t[sym_b, torch.clamp(pi_b, min=0)]
    return x_aug, pi_aug


# --- Parse command-line paths and stage settings ---
def parse_args():
    ap = argparse.ArgumentParser(description="Zero-Leakage From-Scratch Gen-0 Supervised ResNet-10x128 Distillation")
    ap.add_argument("--data-npz", type=str, default=POLICY_CLEAN_NPZ, help="Input teacher policy+WDL dataset .npz")
    ap.add_argument("--out-npz", type=str, default=OUT_NPZ, help="Output fp16 ResNet .npz weights path")
    ap.add_argument("--out-json", type=str, default=OUT_JSON, help="Output results .json path")
    ap.add_argument("--epochs", type=int, default=50, help="Training epochs")
    ap.add_argument("--seed", type=int, default=42, help="Model RNG seed")
    ap.add_argument("--split-seed", type=int, default=2026, help="D4 train/val split RNG seed")
    ap.add_argument("--out-dir", help="Output directory for stage artifacts")
    args = ap.parse_args()
    if args.out_dir and not any(v.split("=")[0] == "--out-npz" for v in sys.argv[1:]):
        args.out_npz = str(Path(args.out_dir) / 'stage2_MCTS_ResNet_weights_pretrained.npz')
    if args.out_dir and not any(v.split("=")[0] == "--out-json" for v in sys.argv[1:]):
        args.out_json = str(Path(args.out_dir) / 'stage2_MCTS_ResNet_results.json')
    return args


def _validate_dataset_arrays(boards, turns, best_pi, q_att, outcomes, ply_frac):
    """Validate dataset shapes, values and ranges before dtype conversion."""
    n = len(boards)
    if n < 2:
        raise ValueError(f"Dataset must have at least 2 rows, got {n}")
    if boards.ndim != 2 or boards.shape != (n, 81) or not np.issubdtype(boards.dtype, np.integer):
        raise ValueError(f"Invalid boards shape/dtype: {boards.shape} {boards.dtype}")
    if int(np.min(boards)) < 0 or int(np.max(boards)) > 4:
        raise ValueError(f"Invalid boards cell values outside {{0,1,2,3,4}}: min={np.min(boards)}, max={np.max(boards)}")
    if np.any(boards[:, :40] == 4) or np.any(boards[:, 41:] == 4):
        raise ValueError("Invalid CASTLE(4) cell found outside center throne square 40!")
    if turns.shape != (n,) or not np.issubdtype(turns.dtype, np.integer) or not np.all((turns == 0) | (turns == 1)):
        raise ValueError(f"Invalid turns shape/dtype/values: {turns.shape} {turns.dtype}")
    if best_pi.shape != (n,) or not np.issubdtype(best_pi.dtype, np.integer):
        raise ValueError(f"Invalid best_pi shape/dtype: {best_pi.shape} {best_pi.dtype}")
    if int(np.min(best_pi)) < 0 or int(np.max(best_pi)) >= POLICY_SIZE:
        raise ValueError(f"Invalid best_pi range: min={np.min(best_pi)}, max={np.max(best_pi)}")
    if q_att.shape != (n,) or not np.issubdtype(q_att.dtype, np.number) or not np.all(np.isfinite(q_att)):
        raise ValueError(f"Invalid/non-finite q_att: {q_att.shape} {q_att.dtype}")
    if outcomes.shape != (n,) or not np.issubdtype(outcomes.dtype, np.integer) or not np.all(np.isin(outcomes, [-1, 0, 1, 2])):
        raise ValueError(f"Invalid outcomes shape/dtype/values: {outcomes.shape} {outcomes.dtype}")
    if ply_frac.shape != (n,) or not np.issubdtype(ply_frac.dtype, np.number) or not np.all(np.isfinite(ply_frac)):
        raise ValueError(f"Invalid/non-finite ply_frac: {ply_frac.shape} {ply_frac.dtype}")
    if float(np.min(ply_frac)) < 0.0 or float(np.max(ply_frac)) > 1.0:
        raise ValueError(f"Invalid ply_frac outside [0,1]: min={np.min(ply_frac)}, max={np.max(ply_frac)}")


# --- Run the stage workflow from command-line arguments ---
def main():
    args = parse_args()
    t0 = time.perf_counter()
    data_npz = os.path.realpath(args.data_npz)
    out_npz = os.path.realpath(args.out_npz)
    out_json = os.path.realpath(args.out_json)
    if not out_npz.endswith(".npz"):
        raise ValueError(f"--out-npz must end with '.npz', got: {out_npz}")
    if len({data_npz, out_npz, out_json}) != 3:
        raise ValueError(f"Input/output paths must be distinct: data={data_npz}, out_npz={out_npz}, out_json={out_json}")
    epochs = int(args.epochs)
    if epochs <= 0:
        raise ValueError(f"--epochs must be > 0, got {epochs}")
    if int(args.seed) < 0 or int(args.split_seed) < 0:
        raise ValueError(f"Seeds must be >= 0, got seed={args.seed}, split_seed={args.split_seed}")

    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    print(f"=== STAGE 2: ZERO-LEAK FROM-SCRATCH GEN-0 SUPERVISED RESNET-10x128 ({epochs} ep) ===", flush=True)
    run_d4_policy_bijection_test()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        raise RuntimeError("CUDA required for Gen-0-Clean training!")
    torch.backends.cudnn.benchmark = True

    if not os.path.isfile(data_npz):
        raise FileNotFoundError(f"Dataset missing: {data_npz}")
    data_sha256 = hashlib.sha256(open(data_npz, "rb").read()).hexdigest()
    with np.load(data_npz, allow_pickle=False) as dp:
        raw_boards = dp["boards"]
        raw_turns = dp["turns"]
        raw_best_pi = dp["best_pi"]
        raw_q_att = dp["q_att"]
        raw_outcomes = dp["outcomes"]
        raw_ply_frac = dp["ply_frac"]
    _validate_dataset_arrays(raw_boards, raw_turns, raw_best_pi, raw_q_att, raw_outcomes, raw_ply_frac)
    boards = raw_boards.astype(np.int8)
    turns = raw_turns.astype(np.int8)
    best_pi = raw_best_pi.astype(np.int64)
    q_att = raw_q_att.astype(np.float32)
    outcomes = raw_outcomes.astype(np.int8)
    ply_frac = raw_ply_frac.astype(np.float32)

    t_sp = time.perf_counter()
    tm, vm, n_d4_cls = split_by_d4_equivalence(boards, turns, val_frac=0.10, seed=int(args.split_seed))
    print(f"  Zero-Leak D4 Split ({time.perf_counter()-t_sp:.1f}s): total={len(boards):,} | D4_classes={n_d4_cls:,} | train={int(tm.sum()):,} | val={int(vm.sum()):,} | D4_overlap=0!", flush=True)

    wdl_all, psc_all = build_wdl_targets_clean(q_att, outcomes, ply_frac)
    # Pure unbiased uniform sample weights (sw=1.0, zero outcome-label Bayes odds shift!)
    out_tr = outcomes[tm]
    sw_tr = compute_unbiased_weights_clean(out_tr)
    print(f"  Outcome breakdown: A={int((outcomes==1).sum()):,} D={int((outcomes==-1).sum()):,} Dr={int((outcomes==0).sum()):,} Tr(oc=2)={int((outcomes==2).sum()):,}", flush=True)
    print(f"  Sample Weighting: uniform_unbiased_1.0 (Train A={int((out_tr==1).sum()):,} D={int((out_tr==-1).sum()):,} Dr={int((out_tr==0).sum()):,} Tr={int((out_tr==2).sum()):,})", flush=True)

    X_all = encode_batch_10x9x9(boards, turns)
    X_tr = torch.from_numpy(X_all[tm]).to(device=dev, dtype=torch.float16)
    W_tr = torch.from_numpy(wdl_all[tm]).to(device=dev, dtype=torch.float32)
    P_tr = torch.from_numpy(best_pi[tm]).to(device=dev, dtype=torch.long)
    SW_tr = torch.from_numpy(sw_tr).to(device=dev, dtype=torch.float32)

    X_va = torch.from_numpy(X_all[vm]).to(device=dev, dtype=torch.float16)
    P_va = torch.from_numpy(best_pi[vm]).to(device=dev, dtype=torch.long)
    PSC_va = psc_all[vm]
    OUT_va = outcomes[vm]
    del X_all

    d4_sq_inv_t = torch.from_numpy(D4_SQ_INV).to(device=dev, dtype=torch.long)
    d4_act_fwd_t = torch.from_numpy(D4_ACT_FWD).to(device=dev, dtype=torch.long)

    torch.manual_seed(int(args.seed))
    model = TablutResNet(in_planes=IN_PLANES, channels=128, n_blocks=10).to(dev)
    bs = 512
    lr = 1.5e-3
    pol_weight = 0.65
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
    scaler = torch.amp.GradScaler("cuda")

    n_tr = X_tr.shape[0]
    n_va = X_va.shape[0]
    best_score = 1e9
    best_metrics = None
    best_sd = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        sym_all = torch.randint(0, 8, (n_tr,), device=dev)
        tr_vl_sum = 0.0; tr_pl_sum = 0.0; n_steps = 0

        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb, pib = gpu_d4_augment(X_tr[idx], P_tr[idx], sym_all[idx], d4_sq_inv_t, d4_act_fwd_t)
            wb = W_tr[idx]; swb = SW_tr[idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p_log, v_log = model(xb)
                v_ce = -(wb * F.log_softmax(v_log, dim=1)).sum(dim=1)
                v_loss = (v_ce * swb).mean()
                p_ce = F.cross_entropy(p_log, pib, reduction="none")
                p_loss = (p_ce * swb).mean()
                loss = v_loss + pol_weight * p_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            tr_vl_sum += float(v_loss.item())
            tr_pl_sum += float(p_loss.item())
            n_steps += 1
        sched.step()

        model.eval()
        v_probs_list = []
        p_ce_sum = 0.0; p_cnt = 0; top1 = 0; top3 = 0; top5 = 0
        with torch.inference_mode():
            for s in range(0, n_va, 1024):
                xb = X_va[s : s + 1024]
                pib = P_va[s : s + 1024]
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p_log, v_log = model(xb)
                vp = F.softmax(v_log.float(), dim=1)
                v_probs_list.append(vp.cpu().numpy())
                pl_m = p_log.float()
                p_ce_sum += float(F.cross_entropy(pl_m, pib, reduction="sum").item())
                p_cnt += int(pib.shape[0])
                _, tk = torch.topk(pl_m, k=5, dim=1)
                eq = tk.eq(pib.unsqueeze(1))
                top1 += int(eq[:, :1].any(dim=1).sum().item())
                top3 += int(eq[:, :3].any(dim=1).sum().item())
                top5 += int(eq[:, :5].any(dim=1).sum().item())

        v_probs = np.concatenate(v_probs_list, axis=0)
        p_pred = np.clip(v_probs[:, 0] + 0.5 * v_probs[:, 1], 1e-6, 1.0 - 1e-6)
        val_bce = float(-np.mean(PSC_va * np.log(p_pred) + (1.0 - PSC_va) * np.log(1.0 - p_pred)))
        nz = (OUT_va == 1) | (OUT_va == -1)
        sign_acc = float(np.mean((p_pred[nz] > 0.5) == (OUT_va[nz] > 0)) * 100.0) if np.any(nz) else 0.0
        pol_ce = p_ce_sum / max(1, p_cnt)
        t1 = 100.0 * top1 / max(1, p_cnt)
        t3 = 100.0 * top3 / max(1, p_cnt)
        t5 = 100.0 * top5 / max(1, p_cnt)
        comb = val_bce + 0.30 * pol_ce

        if math.isfinite(comb) and comb < best_score:
            best_score = comb
            best_metrics = {
                "epoch": ep,
                "val_bce": round(val_bce, 5),
                "sign_acc": round(sign_acc, 2),
                "pol_ce": round(pol_ce, 4),
                "top1": round(t1, 2),
                "top3": round(t3, 2),
                "top5": round(t5, 2),
            }
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 5, 10, 20, 30, 40, epochs) or comb == best_score:
            print(f"  [Gen0-Clean ep {ep:2d}/{epochs}] tr_v={tr_vl_sum/n_steps:.4f} tr_p={tr_pl_sum/n_steps:.4f} | val_bce={val_bce:.5f} sign={sign_acc:.2f}% | pol_ce={pol_ce:.4f} top1={t1:.2f}% top3={t3:.2f}% top5={t5:.2f}%", flush=True)

    if best_sd is None:
        raise RuntimeError("No valid finite validation checkpoint produced during training!")
    model.load_state_dict(best_sd)
    model.eval()

    # Export to unique temp file and VERIFY reload parity & finiteness BEFORE atomic publish!
    out_dir = os.path.dirname(out_npz)
    fd, tmp_npz = tempfile.mkstemp(prefix=".tmp_w_", suffix=".npz", dir=out_dir)
    os.close(fd)
    try:
        model.export_fp16_npz(tmp_npz)
        m2 = TablutResNet(in_planes=IN_PLANES, channels=128, n_blocks=10).to(dev).eval()
        m2.load_from_npz(tmp_npz)
        with torch.inference_mode():
            n_chk = min(64, int(X_va.shape[0]))
            p1, v1 = model(X_va[:n_chk].float())
            p2, v2 = m2(X_va[:n_chk].float())
            if not (torch.isfinite(p1).all() and torch.isfinite(v1).all() and torch.isfinite(p2).all() and torch.isfinite(v2).all()):
                raise RuntimeError("Non-finite output detected during fp16 reload verification!")
            pdiff = float((p1 - p2).abs().max().item())
            vdiff = float((v1 - v2).abs().max().item())
            if not (math.isfinite(pdiff) and math.isfinite(vdiff)) or pdiff > 0.25 or vdiff > 0.05:
                raise RuntimeError(f"fp16 reload parity check failed: pdiff={pdiff:.6f}, vdiff={vdiff:.6f}")
        os.replace(tmp_npz, out_npz)
    except Exception:
        if os.path.exists(tmp_npz):
            os.unlink(tmp_npz)
        raise

    h = hashlib.sha256(open(out_npz, "rb").read()).hexdigest()
    res = {
        "data_npz": os.path.relpath(data_npz, os.path.dirname(out_json)),
        "data_sha256": data_sha256,
        "epochs": epochs,
        "params": int(model.count_params()),
        "npz_bytes": int(os.path.getsize(out_npz)),
        "weights_sha256": h,
        "train_pos": int(n_tr),
        "val_pos": int(n_va),
        "d4_classes": int(n_d4_cls),
        "d4_val_overlap": 0,
        "sample_weighting": "uniform_unbiased_1.0",
        "best_metrics": best_metrics,
        "fp16_reload_diff": {"policy": round(pdiff, 6), "value": round(vdiff, 6)},
        "weights_path": os.path.relpath(out_npz, os.path.dirname(out_json)),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    json_dir = os.path.dirname(out_json)
    fd_j, tmp_j = tempfile.mkstemp(prefix=".tmp_res_", suffix=".json", dir=json_dir)
    os.close(fd_j)
    try:
        with open(tmp_j, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        os.replace(tmp_j, out_json)
    except Exception:
        if os.path.exists(tmp_j):
            os.unlink(tmp_j)
        raise
    print(f"\n=== GEN-0-CLEAN COMPLETE in {res['elapsed_sec']}s | best={best_metrics} | sha256={h[:16]} -> {out_npz} ===", flush=True)


if __name__ == "__main__":
    main()
