#!/usr/bin/env python3
"""Stage 3: improve the ResNet with MCTS self-play and sliding replay training.
Use self-anchor early stopping while advancing the training checkpoint each round.
Select weights with full-clock matches for Stage 4 export."""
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
import copy
import hashlib
import json
import math
import os
import time
import numpy as np
import torch

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", str(min(8, max(1, (os.cpu_count() or 2) // 2))))


import Tablut as official
from eval_harness import generate_openings
from encoding import IN_PLANES
from resnet import TablutResNet
from mcts_selfplay import generate_mcts_selfplay_gpu, LOCKED_SAMPLER_CFG, MAX_N_SP
from mcts_trainer import finetune_wide_lowlr, measure_pvs_cpu_nps, validate_rl_pool_arrays
from mcts_trainer import FullMCTSPlayer, _save_pool
import pvs_engine as cpu_engine

TARGET_VERSION = "wdl_exact_v2"
POLICY_ENCODING = "rook_32x81_v1"
SAMPLER_CFG = {
    **LOCKED_SAMPLER_CFG,
    "n_games": 4096,
    "n_sims": 1024,
    "c_puct": 1.75,
    "fpu_red": 0.22,
    "max_searched_plies": 160,
    "top_k_pol": 16,
    "rep_mover_val": 0.0,
}

ARENA_PROMOTE_PCT = 55.0       # >= 55.0% (+35 Elo, AlphaGo Zero threshold) promotes & resets fails!
ARENA_PROTECT_MIN_PCT = 52.5   # [52.5%, 55.0%) micro-gain protect; < 52.5% fails!
ARENA_MAX_FAILS = 4            # Every-round Arena (100g 120ms): 4 failed challenges (< 52.5%) after min_stop_round!
ARENA_N_PAIRS = 50             # 50 paired 2-ply openings = 100 games (100% unified with PVS-NNUE!)
ARENA_MOVE_MS = 120.0          # 120 ms/move (~6.5k-7.5k sims/move on RTX 4090, 100% unified with PVS-NNUE!)


class _FixedMoveTimeMCTSPlayer(FullMCTSPlayer):
    """Run the production MCTS player and tactical checks with a fixed move budget."""

    # --- Initialize buffers and configuration ---
    def __init__(self, resnet_weights_path, move_ms=120.0, batch_size=32, mate_guard_ms=12.0, zero_contempt=True,
                 cpu_weights_path=None, r_min=0.0, s_abs_min=0.0):
        super().__init__(
            resnet_weights_path=resnet_weights_path,
            batch_size=batch_size,
            mate_guard_ms=mate_guard_ms,
            zero_contempt=zero_contempt,
            cpu_weights_path=cpu_weights_path,
            r_min=r_min,
            s_abs_min=s_abs_min,
        )
        if not self.use_gpu:
            raise RuntimeError(f"GPU failed to activate for FixedMoveTimeMCTSPlayer: {resnet_weights_path}")
        self.fixed_move_sec = max(0.02, float(move_ms) / 1000.0)

    # --- Allocate a move budget from the remaining game clock ---
    def _allocate_time(self):
        # mcts_core stops at hard_deadline - stop_margin_s => adding stop_margin_s yields exact fixed_move_sec MCTS!
        t = self.fixed_move_sec + self.stop_margin_s
        return t, t


def run_fixed_move_time_match(label, p_cand, p_opp, n_pairs=50, move_ms=120.0, seed=1850000):
    """Play paired fixed-time games with official rules and exclusive GPU access."""
    t_start = time.perf_counter()
    ops = generate_openings(n_pairs=n_pairs, seed=seed)
    W = D = L = Tr = AW = AL = DW = DL = 0
    faults_c = faults_o = 0
    move_times_c = []

    for m1, m2 in ops:
        for c_att in (True, False):
            reset_player(p_cand, c_att)
            reset_player(p_opp, not c_att)
            p_cand.remaining_budget = 60.0
            p_opp.remaining_budget = 60.0

            g = official.Tablut()
            g.past_positions = [g.compute_zobrist_hash(True)]
            for ia, mv in [(True, m1), (False, m2)]:
                f, t = mv // 81, mv % 81
                if not g.make_move(ia, [[f // 9, f % 9], [t // 9, t % 9]]):
                    raise RuntimeError(f"Illegal opening move in 120ms match: ia={ia}, mv={mv}")
                g.past_positions.append(g.compute_zobrist_hash(not ia))

            p_cand.game_history = [int(h) for h in g.past_positions]
            p_opp.game_history = [int(h) for h in g.past_positions]
            p_cand.last_role = c_att; p_opp.last_role = not c_att
            p_cand.last_post_board = None; p_opp.last_post_board = None

            finished = False
            for _ in range(300):  # 300 full rounds = 600 plies anti-infinite-loop fuse (unified with PVS-NNUE 120ms Arena!)
                p_cand.remaining_budget = 60.0
                p_opp.remaining_budget = 60.0
                b_copy = copy.deepcopy(g.board)
                t0 = time.perf_counter()
                try:
                    mv = p_cand.play_attacker(b_copy) if c_att else p_opp.play_attacker(b_copy)
                    dt_mv = time.perf_counter() - t0
                    if c_att:
                        move_times_c.append(dt_mv)
                    ok_mv = bool(g.make_move(True, mv))
                except Exception:
                    ok_mv = False
                if not ok_mv:
                    g.winner = "D"
                    if c_att: faults_c += 1
                    else: faults_o += 1
                    finished = True; break
                if g.check_if_game_over(False):
                    finished = True; break

                p_cand.remaining_budget = 60.0
                p_opp.remaining_budget = 60.0
                b_copy = copy.deepcopy(g.board)
                t0 = time.perf_counter()
                try:
                    mv = p_opp.play_defender(b_copy) if c_att else p_cand.play_defender(b_copy)
                    dt_mv = time.perf_counter() - t0
                    if not c_att:
                        move_times_c.append(dt_mv)
                    ok_mv = bool(g.make_move(False, mv))
                except Exception:
                    ok_mv = False
                if not ok_mv:
                    g.winner = "A"
                    if c_att: faults_o += 1
                    else: faults_c += 1
                    finished = True; break
                if g.check_if_game_over(True):
                    finished = True; break

            if not finished:
                Tr += 1
            else:
                wnr = g.winner
                if wnr is None:
                    D += 1
                elif (wnr == "A" and c_att) or (wnr == "D" and not c_att):
                    W += 1
                    if c_att: AW += 1
                    else: DW += 1
                else:
                    L += 1
                    if c_att: AL += 1
                    else: DL += 1

    decided = W + D + L
    tot = decided + Tr
    pct = ((W * 2 + D) / (2.0 * decided) * 100.0) if decided > 0 else 0.0
    elo = (-400.0 * math.log10(1.0 / max(0.01, min(0.99, pct / 100.0)) - 1.0)) if decided > 0 else 0.0
    dt = time.perf_counter() - t_start
    avg_ms = (1000.0 * sum(move_times_c) / len(move_times_c)) if move_times_c else 0.0
    print(
        f"  [{tot:3d}g {move_ms:.0f}ms] {label:42s}: {W:2d}W-{D:2d}D-{L:2d}L Tr={Tr} "
        f"({pct:5.2f}%, {elo:+6.1f} Elo) | A:{AW}-{AL} D:{DW}-{DL} | avg={avg_ms:.1f}ms faults={faults_c}/{faults_o} | {dt:.1f}s",
        flush=True,
    )
    return {
        "games": tot, "decided": decided, "W": W, "D": D, "L": L, "Tr": Tr,
        "pct": round(pct, 2), "elo": round(elo, 1),
        "A_W": AW, "A_L": AL, "D_W": DW, "D_L": DL,
        "move_ms": float(move_ms), "avg_move_ms": round(avg_ms, 1),
        "faults_c": faults_c, "faults_o": faults_o, "sec": round(dt, 1),
    }


# --- Reset per-game player state for the requested side ---
def reset_player(player, is_attacker):
    player._reset_game_state(is_attacker)


# --- Compute a short SHA-256 identifier for a file ---
def _sha256_prefix(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# --- Record the source hashes defining production throughput routing ---
def production_routing_provenance(cpu_weights, r_min, s_abs_min):
    if any(not math.isfinite(float(v)) or float(v) < 0 for v in (r_min, s_abs_min)):
        raise ValueError("Routing thresholds must be finite and nonnegative")
    digest = "embedded"
    if cpu_weights is not None:
        cpu_engine.load_cpu_weights(cpu_weights)
        with open(cpu_weights, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
    return dict(cpu_weights_sha256=digest, r_min=float(r_min), s_abs_min=float(s_abs_min))


# --- Check that training metadata matches the expected inference configuration ---
def validate_training_provenance(prov, routing):
    expected = dict(target_version=TARGET_VERSION, policy_encoding=POLICY_ENCODING,
                    sampler_cfg=SAMPLER_CFG, **routing)
    if not isinstance(prov, dict) or any(prov.get(k) != value for k, value in expected.items()):
        raise RuntimeError(f"Training provenance mismatch on resume: expected {expected!r}, got {prov!r}")


# --- Write JSON metadata using an atomic file replacement ---
def _artifact_paths(value, base_dir, *, resolve=False):
    """Convert nested artifact paths at the JSON boundary, without mutating runtime records.

    Saved paths are relative to the results directory; resume resolves them
    against its current location, including references to adjacent stages.
    """
    if isinstance(value, dict):
        return {k: _artifact_paths(v, base_dir, resolve=resolve) for k, v in value.items()}
    if isinstance(value, list):
        return [_artifact_paths(v, base_dir, resolve=resolve) for v in value]
    if isinstance(value, str) and value.endswith((".npz", ".json")):
        if resolve:
            return os.path.normpath(os.path.join(base_dir, value))
        return os.path.relpath(os.path.abspath(value), base_dir)
    return value


def _select_finalists(records, champion, index_key, baseline_record=None,
                      n_challengers=4):
    """Select the final champion and up to four directly ranked challengers."""
    unique = {int(r[index_key]): r for r in records}
    baseline_idx = int(baseline_record[index_key]) if baseline_record is not None else None
    promoted = sorted(i for i in unique if unique[i].get("arena_promoted") is True)
    # Stage 3 starts at Round 0; Stage 1 anchors its inaugural champion at zero Elo.
    chain = [0] if index_key == "round" and baseline_idx == 0 else promoted[:1]
    if not chain:
        chain = [champion]
    cur_champ = chain[0]
    anchored_elo = {cur_champ: 0.0}
    for idx in sorted(unique):
        r = unique[idx]
        ar = r.get("arena_vs_champ_100g_120ms")
        if isinstance(ar, dict):
            anchored_elo[idx] = anchored_elo[cur_champ] + float(ar.get("elo", 0.0))
        if r.get("arena_promoted"):
            anchored_elo.setdefault(idx, anchored_elo[cur_champ])
            cur_champ = idx

    champ_rec = baseline_record if champion == 0 and baseline_idx == 0 else unique[champion]
    chosen = [champ_rec]
    challengers = [r for idx, r in unique.items() if idx > champion
                   and isinstance(r.get("arena_vs_champ_100g_120ms"), dict)]
    def score(r):
        ar = r["arena_vs_champ_100g_120ms"]
        return float(ar["pct"]), float(ar.get("elo", 0.0)), int(r[index_key])
    chosen.extend(sorted(challengers, key=score, reverse=True)[:n_challengers])
    excluded = {int(r[index_key]) for r in chosen}
    remaining = sorted((i for i in unique if i < champion and i not in excluded),
                       key=lambda i: (anchored_elo.get(i, -1e9), i), reverse=True)
    chosen.extend(unique[i] for i in remaining[:max(0, 1 + n_challengers - len(chosen))])
    return chosen


def _save_json_atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_artifact_paths(payload, os.path.dirname(os.path.abspath(path))), f, indent=2)
    os.replace(tmp, path)


# --- Choose the learning rate and epoch count for a training round ---
def _lr_epochs(rnd):
    if rnd == 1:
        return 2.5e-4, 10
    if rnd == 2:
        return 1.5e-4, 8
    if rnd == 3:
        return 8.0e-5, 6
    if rnd <= 5:
        return 5.0e-5, 6
    if rnd == 6:
        return 3.0e-5, 6
    if rnd <= 8:
        return 2.0e-5, 6
    if rnd <= 10:
        return 1.5e-5, 6
    if rnd <= 12:
        return 1.2e-5, 6
    if rnd <= 16:
        return 1.0e-5, 6
    return 8.0e-6, 6


# --- Run paired selection games with official 60-second clocks ---
def run_official_60s_match(label, p_cand, p_opp, n_pairs=6, seed=1900000, budget_s=60.0, start_mode="paired_2ply"):
    from eval_harness import run_exclusive_fc_match
    return run_exclusive_fc_match(label, p_cand, p_opp, n_pairs=n_pairs, seed=seed,
                                  budget_s=budget_s, max_plies=None, start_mode=start_mode)


def _load_pool_strict(pp, expected_meta):
    """Load replay arrays and check metadata with explicit exceptions."""
    if not os.path.isfile(pp):
        raise FileNotFoundError(f"Missing required self-play pool: {pp}")
    if expected_meta.get("sampler_cfg") != SAMPLER_CFG:
        raise RuntimeError("Pool loader requires locked mixed-opening adaptive-exploration sampler metadata")
    for key in ("cpu_weights_sha256", "r_min", "s_abs_min"):
        if key not in expected_meta or expected_meta[key] is None:
            raise RuntimeError(f"Pool loader requires routing metadata: {key}")
    with np.load(pp, allow_pickle=False) as d:
        if "meta_json" not in d:
            raise RuntimeError(f"Pool missing meta_json: {pp}")
        meta = json.loads(str(d["meta_json"].item()))
        if not isinstance(meta, dict):
            raise RuntimeError(f"Pool meta_json must contain a metadata dictionary: {pp}")
        for k, v in expected_meta.items():
            if meta.get(k) != v:
                raise RuntimeError(f"Pool metadata mismatch on '{k}' in {pp}: got {meta.get(k)!r}, expected {v!r}")
        pool = {
            "boards": d["boards"].copy(),
            "turns": d["turns"].copy(),
            "pi_k": d["pi_k"].copy(),
            "pr_k": d["pr_k"].copy(),
            "q_att": d["q_att"].copy(),
            "outcomes": d["outcomes"].copy(),
            "ply_frac": d["ply_frac"].copy(),
            "stats": json.loads(str(d["stats_json"].item())),
            "meta": meta,
        }
    if pool["stats"].get("sampler_cfg") != LOCKED_SAMPLER_CFG:
        raise RuntimeError(f"Pool stats missing locked mixed-opening adaptive-exploration sampler metadata: {pp}")
    pool["sampler_cfg"] = dict(LOCKED_SAMPLER_CFG)
    validate_rl_pool_arrays(pool, src_desc=pp)
    return pool


def _update_self_anchor_champion(arena_res, rnd, cand_w, champ_rnd, champ_w, fail_streak):
    """Exact self-anchor early stopping update: >=55.0% promotes & resets fails; [52.5, 55.0) protects; <52.5% (or decided==0) fails."""
    if int(arena_res["decided"]) > 0 and float(arena_res["pct"]) >= ARENA_PROMOTE_PCT:
        return rnd, cand_w, 0, "promoted"
    if int(arena_res["decided"]) > 0 and float(arena_res["pct"]) >= ARENA_PROTECT_MIN_PCT:
        return champ_rnd, champ_w, fail_streak, "protected"
    return champ_rnd, champ_w, fail_streak + 1, "failed"


# --- Run the stage workflow from command-line arguments ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0-weights", required=True, help="Stage 2 stage2_MCTS_ResNet_weights_pretrained.npz")
    ap.add_argument("--out-dir", required=True, help="Output directory for pools, weights, and JSON")
    ap.add_argument("--tag-prefix", default="stage3_MCTS_ResNet", help="Stage 3 run label for logs and provenance")
    ap.add_argument("--seed-base", type=int, default=3200000, help="Base RNG seed for self-play")
    ap.add_argument("--inaugural-round", type=int, default=0, help="Inaugural Arena champion round (0 uses --gen0-weights; challenges start at round 1)")
    ap.add_argument("--min-stop-round", type=int, default=12, help="Minimum round before self-anchor early stopping stop allowed")
    ap.add_argument("--max-rounds", type=int, default=40, help="Safety ceiling; stops strictly via self-anchor early stopping Arena")
    ap.add_argument("--cpu-weights", required=True, help="Stage 1 outputs/stage1/stage1_PVS_NNUE_weights_gen*.npz for CPU search and guards")
    ap.add_argument("--r-min", type=float, default=2100.0)
    ap.add_argument("--s-abs-min", type=float, default=1500.0)
    ap.add_argument("--n-games", type=int, default=4096)
    ap.add_argument("--n-sims", type=int, default=1024)
    ap.add_argument("--G", type=int, default=256)
    args = ap.parse_args()
    if min(args.n_games, args.n_sims, args.G) < 1:
        ap.error("--n-games, --n-sims and --G must be positive")
    if args.n_sims >= MAX_N_SP:
        ap.error(f"--n-sims must be <= {MAX_N_SP - 1}, got {args.n_sims}")
    SAMPLER_CFG.update(n_games=args.n_games, n_sims=args.n_sims, G=args.G)
    routing_provenance = production_routing_provenance(args.cpu_weights, args.r_min, args.s_abs_min)
    production_player_kwargs = dict(cpu_weights_path=args.cpu_weights, r_min=args.r_min, s_abs_min=args.s_abs_min)
    if args.max_rounds < 1 or args.max_rounds > 40:
        raise ValueError(f"--max-rounds must be in [1, 40], got {args.max_rounds}")
    if args.inaugural_round < 0 or args.inaugural_round > args.max_rounds:
        raise ValueError(f"--inaugural-round must be in [0, {args.max_rounds}], got {args.inaugural_round}")
    if args.min_stop_round < args.inaugural_round or args.min_stop_round > args.max_rounds:
        raise ValueError(f"--min-stop-round must be in [{args.inaugural_round}, {args.max_rounds}], got {args.min_stop_round}")

    t0 = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "stage3_results.json")
    if not os.path.isfile(args.gen0_weights):
        raise FileNotFoundError(f"Missing Gen-0 weights: {args.gen0_weights}")
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    p_cpu = cpu_engine.Player(weights_path=args.cpu_weights)
    cpu_nps = measure_pvs_cpu_nps(p_cpu)
    print(f"=== STAGE 3 MCTS RL ({args.tag_prefix}) | max_rounds={args.max_rounds} | min_stop=R{args.min_stop_round} | sims={args.n_sims} | G={args.G} ===", flush=True)
    print(f"  [Baseline CPU PVS-NNUE NPS] {cpu_nps:,.0f} nodes/sec | Gen-0={os.path.basename(args.gen0_weights)}", flush=True)

    # --- Construct the replay archive path for a training round ---
    def _pool_path(rnd):
        return os.path.join(args.out_dir, f"stage3_MCTS_ResNet_pool_r{rnd:02d}.npz")

    # --- Construct the weight archive path for a training round ---
    def _weights_path(rnd):
        return os.path.join(args.out_dir, f"stage3_MCTS_ResNet_weights_r{rnd:02d}.npz")

    # --- Build replay provenance metadata for a training round ---
    def _pool_meta(rnd, w_path):
        return {
            "protocol": f"{args.tag_prefix}_self_anchor_rep0_fixed{args.n_sims}",
            "target_version": TARGET_VERSION,
            "policy_encoding": POLICY_ENCODING,
            "sampler_cfg": SAMPLER_CFG,
            **routing_provenance,
            "round": int(rnd),
            "n_games": args.n_games,
            "n_sims": args.n_sims,
            "G": args.G,
            "rep_mover_val": 0.0,
            "seed": int(args.seed_base + rnd * 10000),
            "weights": os.path.basename(w_path),
            "weights_sha256": _sha256_prefix(w_path),
        }

    # --- Reuse a validated replay pool or generate self-play games ---
    def _gen_or_load_pool(rnd, w_path):
        pp = _pool_path(rnd)
        meta = _pool_meta(rnd, w_path)
        if os.path.isfile(pp):
            pool = _load_pool_strict(pp, expected_meta=meta)
            print(f"    [Loaded verified pool {os.path.basename(pp)}] pos={len(pool['boards']):,}", flush=True)
            return pool
        m_sp = TablutResNet(in_planes=IN_PLANES, channels=128, n_blocks=10).to(dev)
        m_sp.load_from_npz(w_path)
        pool = generate_mcts_selfplay_gpu(
            m_sp, dev, n_games=args.n_games, n_sims=args.n_sims, G=args.G,
            seed=args.seed_base + rnd * 10000, rep_mover_val=0.0,
        )
        del m_sp
        torch.cuda.empty_cache()
        if (pool.get("sampler_cfg") != LOCKED_SAMPLER_CFG
                or pool.get("stats", {}).get("sampler_cfg") != LOCKED_SAMPLER_CFG):
            raise RuntimeError("Generated pool sampler differs from locked mixed-opening adaptive-exploration")
        _save_pool(pp, pool, meta=meta)
        print(f"    [Saved pool {os.path.basename(pp)}]", flush=True)
        return pool

    # Load or initialize state (fail-closed SHA-256 verification on resume!)
    done_rnds = set()
    pools = []
    if os.path.isfile(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            out = _artifact_paths(json.load(f), os.path.dirname(os.path.abspath(out_json)), resolve=True)
        if out.get("protocol") != f"{args.tag_prefix}_self_anchor_rep0_fixed{args.n_sims}":
            raise RuntimeError(f"Protocol mismatch on resume: {out.get('protocol')}")
        prov = out.get("training_provenance", {})
        validate_training_provenance(prov, routing_provenance)
        if _sha256_prefix(args.gen0_weights) != out.get("gen0_weights_sha256"):
            raise RuntimeError("Gen-0 SHA-256 mismatch on resume!")
        saved_rule = out.get("arena_rule", {})
        if int(saved_rule.get("inaugural_champ_round", -1)) != int(args.inaugural_round):
            raise RuntimeError(f"inaugural_round mismatch on resume: {saved_rule.get('inaugural_champ_round')} vs {args.inaugural_round}")
        if int(saved_rule.get("min_stop_round", -1)) != int(args.min_stop_round):
            raise RuntimeError(f"min_stop_round mismatch on resume: {saved_rule.get('min_stop_round')} vs {args.min_stop_round}")
        if (
            int(saved_rule.get("arena_every_n_rounds", -1)) != 1
            or int(saved_rule.get("arena_games_120ms", -1)) != ARENA_N_PAIRS * 2
            or not (abs(float(saved_rule.get("arena_move_ms", -1.0)) - ARENA_MOVE_MS) <= 1e-6)
            or not (abs(float(saved_rule.get("promote_pct", -1.0)) - ARENA_PROMOTE_PCT) <= 1e-6)
            or not (abs(float(saved_rule.get("fail_lt_pct", -1.0)) - ARENA_PROTECT_MIN_PCT) <= 1e-6)
            or saved_rule.get("protect_band") != "[52.5, 55.0)"
            or saved_rule.get("sample_weighting") != "uniform_unbiased_1.0"
            or int(saved_rule.get("max_consecutive_arena_fails", -1)) != ARENA_MAX_FAILS
            or int(saved_rule.get("max_rounds_ceiling", -1)) != int(args.max_rounds)
        ):
            raise RuntimeError(f"Saved arena_rule mismatch on resume: {saved_rule}")
        arena_champ_rnd = 0
        arena_champ_w = args.gen0_weights

        fail_streak = 0
        prev_r = 0
        converged_seen = False
        for rec in out.get("rounds", []):
            r = int(rec["round"])
            if r != prev_r + 1:
                raise RuntimeError(f"Non-contiguous round {r} after {prev_r} in {out_json}")
            if r > args.max_rounds:
                raise RuntimeError(f"Saved round R{r} exceeds max_rounds={args.max_rounds}!")
            if converged_seen:
                raise RuntimeError(f"Saved round R{r} appears after convergence was already reached!")
            prev_r = r
            rw = rec["weights"]
            if not os.path.isfile(rw) or _sha256_prefix(rw) != rec["weights_sha256"]:
                raise RuntimeError(f"SHA-256 verification failed on resume for R{r}: {rw}")
            if r <= args.inaugural_round:
                arena_champ_rnd, arena_champ_w, fail_streak = r, rw, 0
            else:
                ar = rec.get("arena_vs_champ_100g_120ms")
                if not isinstance(ar, dict):
                    raise RuntimeError(f"Missing Arena match on R{r} during resume (every-round 100g 120ms Arena required)!")
                w_cnt, d_cnt, l_cnt, tr_cnt = int(ar["W"]), int(ar["D"]), int(ar["L"]), int(ar["Tr"])
                dec_cnt = int(ar["decided"])
                if (
                    int(ar["games"]) != ARENA_N_PAIRS * 2
                    or not (abs(float(ar["move_ms"]) - ARENA_MOVE_MS) <= 1e-6)
                    or w_cnt < 0 or d_cnt < 0 or l_cnt < 0 or tr_cnt < 0
                    or (w_cnt + d_cnt + l_cnt) != dec_cnt
                    or (dec_cnt + tr_cnt) != int(ar["games"])
                ):
                    raise RuntimeError(f"Malformed/non-100g-120ms Arena record on R{r} during resume: {ar}")
                exp_pct = round(((w_cnt * 2 + d_cnt) / (2.0 * dec_cnt) * 100.0), 2) if dec_cnt > 0 else 0.0
                if not (abs(float(ar["pct"]) - exp_pct) <= 0.02):
                    raise RuntimeError(f"Inconsistent Arena pct on R{r}: {ar['pct']} vs expected {exp_pct}")

                arena_champ_rnd, arena_champ_w, fail_streak, st_res = _update_self_anchor_champion(
                    ar, r, rw, arena_champ_rnd, arena_champ_w, fail_streak
                )

            # Older results store promotion as arena_status rather than a boolean.
            rec["arena_promoted"] = (r == args.inaugural_round if r <= args.inaugural_round
                                     else st_res == "promoted")
            done_rnds.add(r)
            if r >= args.min_stop_round and fail_streak >= ARENA_MAX_FAILS:
                converged_seen = True
        last_r = max(done_rnds) if done_rnds else 0
        cur_w = out["rounds"][-1]["weights"] if last_r > 0 else args.gen0_weights
        for rh in sorted(done_rnds)[-2:]:
            w_src = args.gen0_weights if rh == 1 else out["rounds"][rh - 2]["weights"]
            pools.append(_load_pool_strict(_pool_path(rh), expected_meta=_pool_meta(rh, w_src)))
        print(
            f"  [RESUME VERIFIED] Loaded {len(done_rnds)} round(s) + {len(pools)} pool(s) | "
            f"cur=R{last_r} | champ=R{arena_champ_rnd} (fails={fail_streak}/{ARENA_MAX_FAILS})",
            flush=True,
        )
    else:
        arena_champ_rnd = 0
        arena_champ_w = args.gen0_weights

        fail_streak = 0
        cur_w = args.gen0_weights
        out = {
            "protocol": f"{args.tag_prefix}_self_anchor_rep0_fixed{args.n_sims}",
            "training_provenance": {
                "target_version": TARGET_VERSION,
                "policy_encoding": POLICY_ENCODING,
                "sampler_cfg": SAMPLER_CFG,
                **routing_provenance,
            },
            "arena_rule": {
                "progression": "ungated_cur_eq_cand",
                "sample_weighting": "uniform_unbiased_1.0",
                "inaugural_champ_round": args.inaugural_round,
                "arena_every_n_rounds": 1,
                "arena_games_120ms": ARENA_N_PAIRS * 2,
                "arena_move_ms": ARENA_MOVE_MS,
                "promote_pct": ARENA_PROMOTE_PCT,
                "protect_band": "[52.5, 55.0)",
                "fail_lt_pct": ARENA_PROTECT_MIN_PCT,
                "min_stop_round": args.min_stop_round,
                "max_consecutive_arena_fails": ARENA_MAX_FAILS,
                "max_rounds_ceiling": args.max_rounds,
            },
            "gen0_weights": args.gen0_weights,
            "gen0_weights_sha256": _sha256_prefix(args.gen0_weights),
            "rounds": [],
            "arena_champ_round": 0,
            "arena_champ_weights": args.gen0_weights,
            "arena_fail_streak": 0,
        }
        _save_json_atomic(out_json, out)

    if done_rnds and max(done_rnds) >= args.min_stop_round and fail_streak >= ARENA_MAX_FAILS:
        print(f"  [CONVERGED ON RESUME] {fail_streak} self-anchor Arena fails vs R{arena_champ_rnd}!", flush=True)
    else:
        for rnd in range(1, args.max_rounds + 1):
            if rnd in done_rnds:
                continue
            lr_cur, ep_cur = _lr_epochs(rnd)
            print(
                f"\n--- {args.tag_prefix} Round R{rnd}/{args.max_rounds} | sims={args.n_sims} | rep=0.0 | "
                f"lr={lr_cur:.1e} ep={ep_cur} | from={os.path.basename(cur_w)} | champ=R{arena_champ_rnd} (fails={fail_streak}/{ARENA_MAX_FAILS}) ---",
                flush=True,
            )
            pool = _gen_or_load_pool(rnd, cur_w)
            pools.append(pool)
            if len(pools) > 3:
                pools.pop(0)

            cand_w = _weights_path(rnd)
            train_seed = int(args.seed_base * 1000 + rnd * 17 + 7)
            ft_info = finetune_wide_lowlr(cur_w, pools, cand_w, dev, lr=lr_cur, epochs=ep_cur, unbiased_uniform=True, train_seed=train_seed)

            # --- Self-anchor selection: 100 games at 120 ms per move after initialization ---
            arena_res = None
            arena_status = "warmup"
            if rnd <= args.inaugural_round:
                arena_champ_rnd, arena_champ_w, fail_streak = rnd, cand_w, 0
                arena_status = "inaugural" if rnd == args.inaugural_round else "warmup"
            else:
                p_ch = _FixedMoveTimeMCTSPlayer(resnet_weights_path=cand_w, move_ms=ARENA_MOVE_MS, batch_size=32, mate_guard_ms=12.0, **production_player_kwargs)
                p_cp = _FixedMoveTimeMCTSPlayer(resnet_weights_path=arena_champ_w, move_ms=ARENA_MOVE_MS, batch_size=32, mate_guard_ms=12.0, **production_player_kwargs)
                arena_res = run_fixed_move_time_match(
                    f"SELF-ARENA 100g 120ms: R{rnd} vs Champ_R{arena_champ_rnd}",
                    p_ch, p_cp, n_pairs=ARENA_N_PAIRS, move_ms=ARENA_MOVE_MS, seed=1850000 + rnd * 100,
                )
                del p_ch, p_cp
                torch.cuda.empty_cache()

                arena_champ_rnd, arena_champ_w, fail_streak, arena_status = _update_self_anchor_champion(
                    arena_res, rnd, cand_w, arena_champ_rnd, arena_champ_w, fail_streak
                )

                print(
                    f"  [ARENA {arena_status.upper()}] R{rnd} ({arena_res['pct']:.2f}%) | "
                    f"champ=R{arena_champ_rnd} | fails={fail_streak}/{ARENA_MAX_FAILS}",
                    flush=True,
                )

            cur_w = cand_w
            sp = pool["stats"]
            n_sp_tot = max(1, sp["A"] + sp["D"] + sp["Dr"] + sp.get("Tr", 0))
            out["rounds"].append({
                "round": rnd, "train_seed": train_seed, "lr": lr_cur, "epochs": ep_cur,
                "selfplay_stats": sp,
                "sp_draw_pct": round(100.0 * sp["Dr"] / n_sp_tot, 2),
                "sp_trunc_pct": round(100.0 * sp.get("Tr", 0) / n_sp_tot, 2),
                "new_pos": int(len(pool["boards"])),
                "finetune": ft_info,
                "weights": cand_w, "weights_sha256": _sha256_prefix(cand_w),
                "arena_vs_champ_100g_120ms": arena_res,
                "arena_status": arena_status,
                "arena_promoted": arena_status in ("inaugural", "promoted"),
                "arena_champ_round_after": arena_champ_rnd,
                "arena_fail_streak_after": fail_streak,
            })
            out["arena_champ_round"] = arena_champ_rnd
            out["arena_champ_weights"] = arena_champ_w
            out["arena_fail_streak"] = fail_streak
            _save_json_atomic(out_json, out)

            if rnd >= args.min_stop_round and fail_streak >= ARENA_MAX_FAILS:
                print(
                    f"  [CONVERGED BY SELF-ANCHOR ARENA] {fail_streak} failed Arena challenges (<{ARENA_PROTECT_MIN_PCT}%) "
                    f"vs Champ R{arena_champ_rnd} -> running Official 60.0s 5-finalist Round-Robin Final!",
                    flush=True,
                )
                break


    # Final Official 60.0s Full-Clock 5-finalist Round-Robin Final!
    finalists = _select_finalists(out.get("rounds", []), arena_champ_rnd, "round",
                                   baseline_record={"round": 0, "weights": args.gen0_weights})

    sel_rnd, sel_w = arena_champ_rnd, arena_champ_w
    if len(finalists) >= 2:
        print(f"\n=== OFFICIAL 60.0s FULL-CLOCK FINAL ({len(finalists)} FINALISTS): {[int(r['round']) for r in finalists]} ===", flush=True)
        rr_pts = {int(r["round"]): 0.0 for r in finalists}
        rr_dec = {int(r["round"]): 0 for r in finalists}
        rr_matches = []
        p_idx = 0
        for i in range(len(finalists)):
            for j in range(i + 1, len(finalists)):
                ra, wa = int(finalists[i]["round"]), finalists[i]["weights"]
                rb, wb = int(finalists[j]["round"]), finalists[j]["weights"]
                pa = FullMCTSPlayer(resnet_weights_path=wa, batch_size=32, mate_guard_ms=12.0, **production_player_kwargs)
                pb = FullMCTSPlayer(resnet_weights_path=wb, batch_size=32, mate_guard_ms=12.0, **production_player_kwargs)
                res_ij = run_official_60s_match(
                    f"60s FINAL RR: R{ra} vs R{rb}", pa, pb, n_pairs=6, seed=1900000 + p_idx * 1000, budget_s=60.0
                )
                del pa, pb
                torch.cuda.empty_cache()
                p_idx += 1
                rr_matches.append({"round_a": ra, "round_b": rb, "res": res_ij})
                rr_pts[ra] += res_ij["W"] + 0.5 * res_ij["D"]
                rr_pts[rb] += res_ij["L"] + 0.5 * res_ij["D"]
                rr_dec[ra] += res_ij["decided"]
                rr_dec[rb] += res_ij["decided"]
        rr_table = [
            {
                "round": int(r["round"]),
                "weights": r["weights"],
                "pts": rr_pts[int(r["round"])],
                "decided": rr_dec[int(r["round"])],
                "pct": round(100.0 * rr_pts[int(r["round"])] / rr_dec[int(r["round"])], 2) if rr_dec[int(r["round"])] > 0 else 0.0,
            }
            for r in finalists
        ]
        rr_table.sort(key=lambda x: (x["pct"], x["pts"], 1 if x["round"] == arena_champ_rnd else 0, x["round"]), reverse=True)
        out["final_official_60s_round_robin"] = {"finalists": finalists, "standings": rr_table, "matches": rr_matches}
        if rr_table[0]["decided"] > 0:
            sel_rnd, sel_w = int(rr_table[0]["round"]), rr_table[0]["weights"]
        print(f"  [60s FINAL WINNER] R{sel_rnd} ({rr_table[0]['pct']:.2f}%, {rr_table[0]['pts']:.1f}/{rr_table[0]['decided']})", flush=True)

    out["selected_round"] = sel_rnd
    out["selected_weights"] = sel_w
    _save_json_atomic(out_json, out)

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    _save_json_atomic(out_json, out)
    print(f"\n=== UNIFIED self-anchor ResNet-MCTS ARENA COMPLETE in {out['elapsed_sec']}s | CHAMPION={os.path.basename(sel_w)} -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
