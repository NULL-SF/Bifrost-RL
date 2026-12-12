#!/usr/bin/env python3
"""Stage 2: generate deterministic PVS-NNUE policy and win/draw/loss targets.
Search balanced openings at depth 8 with a fixed node budget.
Save deduplicated training positions and a lossless companion game archive."""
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
import io
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_env] = "1"

import numpy as np


import pvs_engine as pvs_clean
from encoding import MOVE_TO_POLICY, POLICY_SIZE, run_d4_policy_bijection_test
from openings import build_opening_schedule, CAT_UHO_3PLY


OUT_NPZ = str(HERE / "outputs" / "stage2" / "stage2_policy_dataset.npz")
OUT_META = str(HERE / "outputs" / "stage2" / "stage2_distill_meta.json")

# Termination reason codes stored in lossless archive:
TERM_KING_CAPTURED = 0     # outcome = 1
TERM_KING_ESCAPED = 1      # outcome = -1
TERM_ATTACKERS_LT2 = 2     # outcome = -1
TERM_REPETITION_DRAW = 3   # outcome = 0
TERM_STALEMATE_DRAW = 4    # outcome = 0
TERM_PLY_CAP_TRUNC = 5     # outcome = 2

_EXPECTED_SHAPES = {
    "tac_w": (32,),
    "psq_w": (243, 64),
    "psq_b": (64,),
    "fc1_w": (2, 32, 96),
    "fc1_b": (2, 32),
    "fc2_w": (2, 32),
    "fc2_b": (2,),
}

_BOT = None


def _read_and_validate_weights_snapshot(weights_path):
    """Read and validate an immutable teacher-weight snapshot."""
    if not weights_path:
        raise ValueError("Teacher weights_path is required")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Teacher weights not found: {weights_path}")
    with open(weights_path, "rb") as f:
        raw_bytes = f.read()
    src_desc = weights_path
    w_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as d:
        arrays = {}
        for k, shp in _EXPECTED_SHAPES.items():
            if k not in d:
                raise ValueError(f"Missing key '{k}' in {src_desc}")
            arr = np.array(d[k], dtype=np.float32, copy=True)
            if arr.shape != shp or not np.all(np.isfinite(arr)):
                raise ValueError(f"Invalid tensor '{k}' shape={arr.shape} in {src_desc}")
            arrays[k] = arr
        if "nn_scale" not in d:
            raise ValueError(f"Missing key 'nn_scale' in {src_desc}")
        nn_scale = float(np.asarray(d["nn_scale"]).item())
        if not math.isfinite(nn_scale) or nn_scale < 0.0:
            raise ValueError(f"Teacher nn_scale must be >= 0, got {nn_scale} in {src_desc}")
    return (arrays, nn_scale), w_sha256


def _load_strict_player(mod, weights_snapshot):
    """Construct a player directly from a validated weight snapshot."""
    arrays, nn_scale = weights_snapshot
    pl = mod.Player.__new__(mod.Player)
    for k, arr in arrays.items():
        setattr(pl, k, arr.copy())
    pl.nn_scale = np.float32(nn_scale)
    pl.use_nnue = bool(nn_scale > 0.0)
    pl.w_f32 = mod.pack_weights(
        pl.tac_w, pl.psq_w, pl.psq_b, pl.fc1_w, pl.fc1_b,
        pl.fc2_w, pl.fc2_b, pl.nn_scale,
    )
    if not np.all(np.isfinite(pl.w_f32)):
        raise RuntimeError("Packed w_f32 contains non-finite values!")
    pl.s_i8 = np.zeros(mod.O8_TOTAL, dtype=np.int8)
    pl.s_i16 = np.zeros(mod.O16_TOTAL, dtype=np.int16)
    pl.s_i32 = np.zeros(mod.O32_TOTAL, dtype=np.int32)
    pl.s_u64 = np.zeros(mod.O64_TOTAL, dtype=np.uint64)
    pl.s_f32 = np.zeros(mod.OF32_TOTAL, dtype=np.float32)
    pl.s_i16[mod.O16_KILLERS : mod.O16_KILLERS + mod.MAX_PLY * 2] = -1
    pl.s_i16[mod.O16_CM : mod.O16_CM + 6561] = -1
    pl.game_history = []
    pl.last_role = None
    pl.last_post_board = None
    pl.moves_played = 0
    pl.remaining_budget = 56.5
    pl.nps_estimate = 3000000.0
    pl.last_eval = 0
    pl._warmup_jit()
    return pl


# --- Initialize a distillation worker with the shared weight snapshot ---
def _init_worker(weights_snapshot):
    global _BOT
    for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_env] = "1"
    sys.path.insert(0, str(HERE))
    import pvs_engine as mod
    _BOT = _load_strict_player(mod, weights_snapshot)


def _build_uho_opening_schedule(total_games, bot, seed_base, uho_window_cp=300.0):
    """Compatibility entry point; both stages use the shared balanced UHO builder."""
    return build_opening_schedule(total_games, seed_base, window_cp=uho_window_cp, bot=bot)


# --- Generate teacher targets and game records for one batch of openings ---
def _play_chunk(args):
    game_items, max_depth, node_cap = args
    bot = _BOT

    # Flat training arrays (backward compatible with stage2_train_resnet.py)
    boards_out = []
    turns_out = []
    best_pi_out = []
    q_att_out = []
    outcomes_out = []
    ply_frac_out = []
    gids_out = []
    flat_is_uho_out = []

    # Lossless full-game CSR arrays (preserves EVERY game, opening moves + continuation from INIT!)
    g_open_plies = []
    g_open_cat = []
    g_outcome = []
    g_term_reason = []
    g_move_counts = []
    arch_played_mv = []
    arch_best_pi = []
    arch_q_att = []
    arch_depth = []
    arch_valid = []

    depth_hist = [0] * (max_depth + 1)
    cnt_A = cnt_D = cnt_Dr = cnt_Tr = 0
    pref_games = 0
    uho_games = 0

    for gid, open_cat, move_seq in game_items:
        is_uho = 1 if open_cat >= CAT_UHO_3PLY else 0
        if is_uho:
            uho_games += 1
        else:
            pref_games += 1

        bot._reset_game_state(True)
        bot.s_i8[:81] = pvs_clean.INIT_ARR
        h0, h1, ksq, na, nd = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
        h0, h1 = np.uint64(h0), np.uint64(h1)
        hist = [np.uint64(h0)]
        hist_set = {int(h0)}
        is_att = True

        # Replay opening moves & log them losslessly as unsearched prefix moves
        game_moves_n = 0
        for mv_op in move_seq:
            _, nh0, nh1, nksq, natt, ndef = pvs_clean.apply_move_packed(
                int(mv_op), 0, h0, h1, ksq, na, nd, False, bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32
            )
            if nksq == -1 or pvs_clean.IS_EDGE[nksq] == 1 or natt < 2:
                raise RuntimeError(f"Pre-validated opening move became terminal: gid={gid}, seq={move_seq}")
            h0, h1, ksq, na, nd = np.uint64(nh0), np.uint64(nh1), nksq, natt, ndef
            is_att = not is_att
            ch = h0 if is_att else h1
            if int(ch) in hist_set:
                raise RuntimeError(f"Pre-validated opening move triggered repetition: gid={gid}, seq={move_seq}")
            hist.append(ch)
            hist_set.add(int(ch))
            arch_played_mv.append(np.int16(mv_op))
            arch_best_pi.append(np.int16(-1))
            arch_q_att.append(np.float32(0.0))
            arch_depth.append(np.int8(0))
            arch_valid.append(np.uint8(0))
            game_moves_n += 1

        game_recs = []
        outcome = 2
        term_reason = TERM_PLY_CAP_TRUNC
        max_plies = 160
        game_plies = 0

        for ply in range(max_plies):
            game_plies = ply + 1
            arr_cur = bot.s_i8[:81].copy()
            nm = pvs_clean.generate_moves_packed(ksq, is_att, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
            if nm == 0:
                outcome = 0
                term_reason = TERM_STALEMATE_DRAW
                break
            if nm == 1:
                best_mv = int(bot.s_i16[pvs_clean.O16_MOVES])
                best_sc = 0
                completed_depth = 0
                rec_pi = -1
                rec_q_att = 0.0
                rec_valid = 0
            else:
                n_hist = min(len(hist), pvs_clean.MAX_HIST)
                for hi in range(n_hist):
                    bot.s_u64[pvs_clean.O64_HIST + hi] = hist[len(hist) - n_hist + hi]
                bot.s_i32[pvs_clean.O32_HIST_TBL : pvs_clean.O32_HIST_TBL + 2 * 6561] >>= 1
                bot.s_i16[pvs_clean.O16_KILLERS : pvs_clean.O16_KILLERS + pvs_clean.MAX_PLY * 2] = -1

                best_mv = int(bot.s_i16[pvs_clean.O16_MOVES])
                best_sc = 0
                completed_depth = 0
                for depth in range(1, max_depth + 1):
                    ncap_d = 0 if depth == 1 else node_cap
                    bot.s_i8[:81] = arr_cur
                    mv_try, sc_try, _, ab = pvs_clean.search_root_packed(
                        depth, -pvs_clean.INF, pvs_clean.INF, is_att, 0, n_hist, True, ncap_d, 0.0,
                        bot.s_i8, bot.s_i16, bot.s_i32, bot.s_u64, bot.s_f32, bot.w_f32,
                    )
                    if ab == 0 and int(mv_try) >= 0:
                        best_mv = int(mv_try)
                        best_sc = int(sc_try)
                        completed_depth = depth
                        if abs(best_sc) >= pvs_clean.MATE_BOUND:
                            break
                    else:
                        break

                depth_hist[completed_depth] += 1
                pi = int(MOVE_TO_POLICY[best_mv])
                rec_q_att = float(best_sc if is_att else -best_sc)
                rec_pi = pi if (completed_depth >= 1 and 0 <= pi < POLICY_SIZE) else -1
                # Valid flat training row requires completed_depth >= 2 (matching PVS-NNUE!) and non-mate strategic score
                if completed_depth >= 2 and 0 <= pi < POLICY_SIZE and abs(best_sc) < pvs_clean.MATE_BOUND - 500:
                    rec_valid = 1
                    game_recs.append((arr_cur, np.int8(1 if is_att else 0), np.int16(pi), np.float32(rec_q_att), ply))
                else:
                    rec_valid = 0

            arch_played_mv.append(np.int16(best_mv))
            arch_best_pi.append(np.int16(rec_pi))
            arch_q_att.append(np.float32(rec_q_att))
            arch_depth.append(np.int8(completed_depth))
            arch_valid.append(np.uint8(rec_valid))
            game_moves_n += 1

            bot.s_i8[:81] = arr_cur
            h0, h1, ksq, na, nd = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
            h0, h1 = np.uint64(h0), np.uint64(h1)
            _, nh0, nh1, nksq, natt, ndef = pvs_clean.apply_move_packed(
                best_mv, 0, h0, h1, ksq, na, nd, False, bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32
            )
            h0, h1, ksq, na, nd = np.uint64(nh0), np.uint64(nh1), nksq, natt, ndef
            if ksq == -1:
                outcome = 1
                term_reason = TERM_KING_CAPTURED
                break
            if pvs_clean.IS_EDGE[ksq] == 1:
                outcome = -1
                term_reason = TERM_KING_ESCAPED
                break
            if na < 2:
                outcome = -1
                term_reason = TERM_ATTACKERS_LT2
                break
            is_att = not is_att
            ch = h0 if is_att else h1
            if int(ch) in hist_set:
                outcome = 0
                term_reason = TERM_REPETITION_DRAW
                break
            hist.append(ch)
            hist_set.add(int(ch))
            nm_next = pvs_clean.generate_moves_packed(ksq, is_att, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
            if nm_next == 0:
                outcome = 0
                term_reason = TERM_STALEMATE_DRAW
                break

        if outcome == 1:
            cnt_A += 1
        elif outcome == -1:
            cnt_D += 1
        elif outcome == 0:
            cnt_Dr += 1
        else:
            cnt_Tr += 1

        g_open_plies.append(np.int8(len(move_seq)))
        g_open_cat.append(np.int8(open_cat))
        g_outcome.append(np.int8(outcome))
        g_term_reason.append(np.int8(term_reason))
        g_move_counts.append(np.int32(game_moves_n))

        tot_p = max(1, game_plies)
        for b_arr, trn, pi, qa, pl in game_recs:
            boards_out.append(b_arr)
            turns_out.append(trn)
            best_pi_out.append(pi)
            q_att_out.append(qa)
            outcomes_out.append(np.int8(outcome))
            ply_frac_out.append(np.float32(min(1.0, (pl + 1) / float(tot_p + 2))))
            gids_out.append(np.int32(gid))
            flat_is_uho_out.append(np.int8(is_uho))

    flat_pack = None
    if boards_out:
        flat_pack = (
            np.stack(boards_out, axis=0),
            np.array(turns_out, dtype=np.int8),
            np.array(best_pi_out, dtype=np.int16),
            np.array(q_att_out, dtype=np.float32),
            np.array(outcomes_out, dtype=np.int8),
            np.array(ply_frac_out, dtype=np.float32),
            np.array(gids_out, dtype=np.int32),
            np.array(flat_is_uho_out, dtype=np.int8),
        )
    arch_pack = (
        np.array(g_open_plies, dtype=np.int8),
        np.array(g_open_cat, dtype=np.int8),
        np.array(g_outcome, dtype=np.int8),
        np.array(g_term_reason, dtype=np.int8),
        np.array(g_move_counts, dtype=np.int32),
        np.array(arch_played_mv, dtype=np.int16),
        np.array(arch_best_pi, dtype=np.int16),
        np.array(arch_q_att, dtype=np.float32),
        np.array(arch_depth, dtype=np.int8),
        np.array(arch_valid, dtype=np.uint8),
    )
    return (flat_pack, arch_pack, cnt_A, cnt_D, cnt_Dr, cnt_Tr, pref_games, uho_games, depth_hist)


# --- Parse command-line paths and stage settings ---
def parse_args():
    ap = argparse.ArgumentParser(description="From-Scratch Pure Deterministic Depth-8 Policy + WDL Dataset & Lossless Archive Generator")
    ap.add_argument("--weights", type=str, required=True, help="Stage 1 selected_weights .npz teacher archive")
    ap.add_argument("--n-games", type=int, default=16000, help="Total self-play games to generate")
    ap.add_argument("--n-workers", type=int, default=16, help="Number of CPU worker processes")
    ap.add_argument("--chunks", type=int, default=128, help="Number of parallel chunks")
    ap.add_argument("--max-depth", type=int, default=8, help="Fixed deterministic search depth (matching Stage-1 PVS-NNUE)")
    ap.add_argument("--node-cap", type=int, default=280000, help="Deterministic per-depth node cap (0 = unlimited; 280,000 matches Stage-1 PVS-NNUE)")
    ap.add_argument("--uho-window-cp", type=float, default=300.0, help="Single broad Depth-2 attacker-perspective UHO window (cp)")
    ap.add_argument("--seed-base", type=int, default=810000, help="Base RNG seed")
    ap.add_argument("--out-npz", type=str, default=OUT_NPZ, help="Output flat .npz dataset path")
    ap.add_argument("--out-archive", dest="out_games", type=str, default="", help="Companion lossless full-game CSR archive .npz path (default: <out-npz>_games_lossless.npz)")
    ap.add_argument("--out-meta", type=str, default=OUT_META, help="Output .json metadata path")
    ap.add_argument("--out-dir", help="Output directory for stage artifacts")
    args = ap.parse_args()
    if args.out_dir and not any(v.split("=")[0] == "--out-npz" for v in sys.argv[1:]):
        args.out_npz = str(Path(args.out_dir) / "stage2_policy_dataset.npz")
    if args.out_dir and not any(v.split("=")[0] == "--out-meta" for v in sys.argv[1:]):
        args.out_meta = str(Path(args.out_dir) / "stage2_distill_meta.json")
    return args


# --- Save an uncompressed np.savez archive with atomic replacement ---
def _atomic_savez(out_npz, **kwargs):
    out_dir = os.path.dirname(os.path.abspath(out_npz))
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_ds_", suffix=".npz", dir=out_dir)
    os.close(fd)
    try:
        np.savez(tmp_path, **kwargs)
        os.replace(tmp_path, out_npz)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


# --- Save JSON metadata with atomic replacement ---
def _atomic_write_json(out_json, payload):
    out_dir = os.path.dirname(os.path.abspath(out_json))
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_meta_", suffix=".json", dir=out_dir)
    os.close(fd)
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, out_json)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


# --- Run the stage workflow from command-line arguments ---
def main():
    args = parse_args()
    t0 = time.perf_counter()
    out_npz = os.path.realpath(args.out_npz)
    out_meta = os.path.realpath(args.out_meta)
    if not out_npz.endswith(".npz"):
        raise ValueError(f"--out-npz must end with '.npz', got: {out_npz}")
    out_games_raw = args.out_games if args.out_games else (out_npz[:-4] + "_games_lossless.npz")
    out_games = os.path.realpath(out_games_raw)
    if not out_games.endswith(".npz"):
        raise ValueError(f"--out-archive must end with '.npz', got: {out_games}")
    if len({out_npz, out_games, out_meta}) != 3:
        raise ValueError(f"Output paths must all be distinct: npz={out_npz}, archive={out_games}, meta={out_meta}")

    if args.weights and os.path.realpath(args.weights) in {out_npz, out_games, out_meta}:
        raise ValueError("Output paths must not overwrite the --weights input archive")

    total_games = int(args.n_games)
    if total_games <= 0:
        raise ValueError(f"--n-games must be > 0, got {total_games}")
    n_workers = int(args.n_workers)
    if n_workers <= 0:
        raise ValueError(f"--n-workers must be > 0, got {n_workers}")
    chunks_req = int(args.chunks)
    if chunks_req <= 0:
        raise ValueError(f"--chunks must be > 0, got {chunks_req}")
    max_depth = int(args.max_depth)
    if max_depth < 2 or max_depth > 20:
        raise ValueError(f"--max-depth must be in [2, 20], got {max_depth}")
    node_cap = int(args.node_cap)
    if node_cap < 0:
        raise ValueError(f"--node-cap must be >= 0, got {node_cap}")
    uho_window_cp = float(args.uho_window_cp)
    if not math.isfinite(uho_window_cp) or uho_window_cp <= 0.0:
        raise ValueError(f"--uho-window-cp must be finite and > 0, got {uho_window_cp}")
    seed_base = int(args.seed_base)
    if seed_base < 0:
        raise ValueError(f"--seed-base must be >= 0, got {seed_base}")

    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    os.makedirs(os.path.dirname(out_games), exist_ok=True)
    os.makedirs(os.path.dirname(out_meta), exist_ok=True)

    # Read & validate teacher weights ONCE into an immutable snapshot BEFORE building schedule & spawning workers
    weights_snapshot, w_sha256 = _read_and_validate_weights_snapshot(args.weights)
    main_bot = _load_strict_player(pvs_clean, weights_snapshot)

    print(
        f"=== STAGE 2 DISTILLATION (v2 ZERO-COLLISION UHO + LOSSLESS ARCHIVE): DEPTH-{max_depth} (cap={node_cap:,}, rep=0) "
        f"({total_games:,} GAMES, {n_workers} CORES, weights={args.weights}) ===",
        flush=True,
    )
    run_d4_policy_bijection_test()

    sched, sched_stats = _build_uho_opening_schedule(total_games, main_bot, seed_base, uho_window_cp=uho_window_cp)
    del main_bot
    print(f"  [Opening Schedule Built in {sched_stats['elapsed_sec']}s] {json.dumps(sched_stats)}", flush=True)

    chunks = min(chunks_req, total_games)
    base_per, rem = divmod(total_games, chunks)
    tasks = []
    cursor = 0
    for i in range(chunks):
        cnt = base_per + (1 if i < rem else 0)
        tasks.append((sched[cursor : cursor + cnt], max_depth, node_cap))
        cursor += cnt

    ctx = mp.get_context("spawn")
    all_b, all_t, all_p, all_q, all_o, all_pf, all_g, all_uho = [], [], [], [], [], [], [], []
    ag_op, ag_cat, ag_oc, ag_tr, ag_mc = [], [], [], [], []
    am_mv, am_pi, am_q, am_dp, am_vm = [], [], [], [], []
    tot_A = tot_D = tot_Dr = tot_Tr = 0
    tot_pref_g = tot_uho_g = 0
    tot_depth_hist = [0] * (max_depth + 1)
    done_chunks = 0

    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=ctx, initializer=_init_worker, initargs=(weights_snapshot,)
    ) as ex:
        for res in ex.map(_play_chunk, tasks):
            done_chunks += 1
            flat_pack, arch_pack, cA, cD, cDr, cTr, pg, ug, d_hist = res
            if flat_pack is not None:
                all_b.append(flat_pack[0]); all_t.append(flat_pack[1]); all_p.append(flat_pack[2])
                all_q.append(flat_pack[3]); all_o.append(flat_pack[4]); all_pf.append(flat_pack[5])
                all_g.append(flat_pack[6]); all_uho.append(flat_pack[7])
            ag_op.append(arch_pack[0]); ag_cat.append(arch_pack[1]); ag_oc.append(arch_pack[2])
            ag_tr.append(arch_pack[3]); ag_mc.append(arch_pack[4])
            am_mv.append(arch_pack[5]); am_pi.append(arch_pack[6]); am_q.append(arch_pack[7])
            am_dp.append(arch_pack[8]); am_vm.append(arch_pack[9])
            tot_A += cA; tot_D += cD; tot_Dr += cDr; tot_Tr += cTr
            tot_pref_g += pg; tot_uho_g += ug
            for di in range(max_depth + 1):
                tot_depth_hist[di] += d_hist[di]
            if done_chunks % 8 == 0 or done_chunks == chunks:
                n_pos = sum(len(x) for x in all_b)
                dt = time.perf_counter() - t0
                print(
                    f"  [{done_chunks:2d}/{chunks}] games={tot_A+tot_D+tot_Dr+tot_Tr:5d}/{total_games} "
                    f"(A={tot_A}, D={tot_D}, Dr={tot_Dr}, Tr={tot_Tr}) | raw_pos={n_pos:,} | {dt:.1f}s",
                    flush=True,
                )

    games_total = int(tot_A + tot_D + tot_Dr + tot_Tr)
    if games_total != total_games:
        raise RuntimeError(f"Generated game count mismatch: {games_total} != {total_games}")

    # Assemble & atomically save companion LOSSLESS CSR full-game archive (ALWAYS saved, even if 0 flat rows)
    game_open_plies = np.concatenate(ag_op, axis=0)
    game_open_cat = np.concatenate(ag_cat, axis=0)
    game_outcome = np.concatenate(ag_oc, axis=0)
    game_term_reason = np.concatenate(ag_tr, axis=0)
    game_move_counts = np.concatenate(ag_mc, axis=0)
    game_offsets = np.zeros(games_total + 1, dtype=np.int32)
    np.cumsum(game_move_counts, out=game_offsets[1:])
    played_moves = np.concatenate(am_mv, axis=0) if am_mv else np.zeros(0, dtype=np.int16)
    teacher_best_pi = np.concatenate(am_pi, axis=0) if am_pi else np.zeros(0, dtype=np.int16)
    teacher_q_att = np.concatenate(am_q, axis=0) if am_q else np.zeros(0, dtype=np.float32)
    teacher_depth = np.concatenate(am_dp, axis=0) if am_dp else np.zeros(0, dtype=np.int8)
    valid_mask = np.concatenate(am_vm, axis=0) if am_vm else np.zeros(0, dtype=np.uint8)

    archive_meta = {
        "schema": "tablut_lossless_csr_v2",
        "termination_codes": {"king_captured": 0, "king_escaped": 1, "attackers_lt2": 2,
                              "repetition_draw": 3, "stalemate_draw": 4, "ply_cap_truncation": 5},
        "pvs_engine": "pvs_engine.py (path-aware search)",
        "teacher_weights": os.path.relpath(os.path.abspath(args.weights), os.path.dirname(out_games)),
        "teacher_weights_sha256": w_sha256,
        "policy_encoding": "rook_32x81_v1",
        "max_depth": max_depth,
        "node_cap": node_cap,
        "rep_score": 0,
        "max_searched_plies": 160,
        "seed_base": seed_base,
        "opening_schedule": sched_stats,
    }
    _atomic_savez(
        out_games,
        game_offsets=game_offsets,
        game_open_plies=game_open_plies,
        game_open_cat=game_open_cat,
        game_outcome=game_outcome,
        game_term_reason=game_term_reason,
        played_moves=played_moves,
        teacher_best_pi=teacher_best_pi,
        teacher_q_att=teacher_q_att,
        teacher_depth=teacher_depth,
        valid_mask=valid_mask,
        meta_json=np.array(json.dumps(archive_meta)),
    )
    archive_sha256 = hashlib.sha256(open(out_games, "rb").read()).hexdigest()

    if not all_b:
        raise RuntimeError(f"No valid flat training positions collected! Lossless archive saved to {out_games}")

    boards_raw = np.concatenate(all_b, axis=0)
    turns_raw = np.concatenate(all_t, axis=0)
    best_pi_raw = np.concatenate(all_p, axis=0)
    q_att_raw = np.concatenate(all_q, axis=0)
    outcomes_raw = np.concatenate(all_o, axis=0)
    ply_frac_raw = np.concatenate(all_pf, axis=0)
    gids_raw = np.concatenate(all_g, axis=0)
    is_uho_raw = np.concatenate(all_uho, axis=0)

    raw_pos_total = int(len(boards_raw))
    raw_pos_prefix = int(np.sum(is_uho_raw == 0))
    raw_pos_uho = int(np.sum(is_uho_raw == 1))

    # Deduplicate exact (board, turn) keeping first occurrence (backward-compatible flat trainer interface!)
    keys = np.concatenate([boards_raw, turns_raw.reshape(-1, 1)], axis=1)
    _, uniq_idx = np.unique(keys, axis=0, return_index=True)
    uniq_idx.sort()

    boards = boards_raw[uniq_idx]
    turns = turns_raw[uniq_idx]
    best_pi = best_pi_raw[uniq_idx]
    q_att = q_att_raw[uniq_idx]
    outcomes = outcomes_raw[uniq_idx]
    ply_frac = ply_frac_raw[uniq_idx]
    gids = gids_raw[uniq_idx]
    is_uho_uniq = is_uho_raw[uniq_idx]

    _atomic_savez(
        out_npz,
        boards=boards, turns=turns, best_pi=best_pi,
        q_att=q_att, outcomes=outcomes, ply_frac=ply_frac, gids=gids,
    )
    dataset_sha256 = hashlib.sha256(open(out_npz, "rb").read()).hexdigest()

    meta = {
        "generator": "stage2_distill.py (v2_uho_zero_collision_lossless)",
        "pvs_engine": "pvs_engine.py (path-aware search)",
        "teacher_weights": os.path.relpath(os.path.abspath(args.weights), os.path.dirname(out_meta)),
        "teacher_weights_sha256": w_sha256,
        "policy_encoding": "rook_32x81_v1",
        "seed_base": seed_base,
        "max_depth": max_depth,
        "node_cap": node_cap,
        "rep_score": 0,
        "deterministic_no_wallclock": True,
        "max_searched_plies": 160,
        "min_valid_completed_depth": 2,
        "opening_schedule": sched_stats,
        "games_requested": total_games,
        "games_total": games_total,
        "games_prefix_block": int(tot_pref_g),
        "games_uho_block": int(tot_uho_g),
        "games_A": int(tot_A),
        "games_D": int(tot_D),
        "games_Dr": int(tot_Dr),
        "games_Tr": int(tot_Tr),
        "raw_pos_total": raw_pos_total,
        "raw_pos_prefix_block": raw_pos_prefix,
        "raw_pos_uho_block": raw_pos_uho,
        "unique_pos": int(len(boards)),
        "unique_pos_prefix_block": int(np.sum(is_uho_uniq == 0)),
        "unique_pos_uho_block": int(np.sum(is_uho_uniq == 1)),
        "pos_A_win": int(np.sum(outcomes == 1)),
        "pos_D_win": int(np.sum(outcomes == -1)),
        "pos_Draw": int(np.sum(outcomes == 0)),
        "pos_Trunc": int(np.sum(outcomes == 2)),
        "completed_depth_hist": {str(d): int(tot_depth_hist[d]) for d in range(max_depth + 1)},
        "archive_total_moves": int(len(played_moves)),
        "archive_path": os.path.relpath(out_games, os.path.dirname(out_meta)),
        "archive_sha256": archive_sha256,
        "dataset_sha256": dataset_sha256,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    _atomic_write_json(out_meta, meta)
    print(
        f"\n=== STAGE 2 CLEAN DATASET + LOSSLESS ARCHIVE READY ===\n"
        f"  Flat dataset : {out_npz} | raw={raw_pos_total:,} -> unique={len(boards):,} "
        f"(prefix={meta['unique_pos_prefix_block']:,}, uho={meta['unique_pos_uho_block']:,})\n"
        f"  Lossless CSR : {out_games} | games={games_total:,} | total_moves={len(played_moves):,}\n"
        f"  Elapsed      : {meta['elapsed_sec']}s | Tr={tot_Tr}",
        flush=True,
    )


if __name__ == "__main__":
    main()
