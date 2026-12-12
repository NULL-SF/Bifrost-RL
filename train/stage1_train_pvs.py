#!/usr/bin/env python3
"""Stage 1: train PVS-NNUE from handcrafted weights and balanced self-play.
Select CPU checkpoints with self-anchor early stopping and full-clock matches.
Record the selected weights for Stage 2 distillation and later CPU fallback."""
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
import multiprocessing as mp
import os
import random
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_env] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


import Tablut as official
import pvs_engine as pvs_clean
# Shared deterministic encoding and opening sampler.
from encoding import D4_SQ_INV
from openings import (
    UHO_SAMPLER_VERSION, build_opening_schedule, _canon_d4_key, _replay_opening_seq,
)

OUT_DIR = str(HERE / "outputs" / "stage1")
OUT_JSON = os.path.join(OUT_DIR, "stage1_results.json")


PROTOCOL_ID = "stage1_pvs_d8_280k_sw1_self_anchor_100g120ms_uho_v2"


def sampling_protocol(source_gen):
    """source_gen identifies the player generating games, not the next trained checkpoint."""
    if isinstance(source_gen, bool) or int(source_gen) != source_gen or source_gen < 0:
        raise ValueError("source_gen must be a nonnegative integer")
    return {
        "version": 2, "uho_sampler_version": UHO_SAMPLER_VERSION,
        "source_gen": int(source_gen), "uho_window_cp": 450.0 if source_gen == 0 else 300.0,
        "include_prefix": True, "exhaustive_prefix_states": 561, "ply3_frac": 0.25,
        "min_valid_completed_depth": 2, "init_pinned_train": True,
        "random_ply1_override": False, "rollout": "deterministic_completed_best_move",
        "rep_score": 0, "max_searched_plies": 160,
        "recording_view": "quiet_nonmate_nnue", "sample_weight": 1.0,
    }


def _validate_pool_provenance(meta, src_desc):
    """Reject mismatched pools even when the caller supplies no expected_meta."""
    if not isinstance(meta, dict) or meta.get("protocol") != PROTOCOL_ID:
        raise RuntimeError(f"Pool protocol mismatch in {src_desc}")
    gen = meta.get("gen")
    if not isinstance(gen, int) or gen < 1:
        raise RuntimeError(f"Missing/invalid pool generation in {src_desc}")
    expected = sampling_protocol(gen - 1)
    if meta.get("sampling_protocol") != expected:
        raise RuntimeError(f"Sampling provenance mismatch in {src_desc}")
    prov = meta.get("training_provenance", {})
    if not isinstance(prov, dict) or prov.get("version") != 2 or prov.get("sampling_protocol") != expected:
        raise RuntimeError(f"Training provenance mismatch in {src_desc}")
    schedule = prov.get("opening_schedule", {})
    if not isinstance(schedule, dict):
        raise RuntimeError(f"Invalid opening provenance in {src_desc}")
    n = meta.get("n_games", 0)
    if not isinstance(n, int) or n < 1:
        raise RuntimeError(f"Invalid provenance game count in {src_desc}")
    pref = min(n, 561)
    rem = n - pref
    if (prov.get("prefix_games") != pref or prov.get("uho_games") != rem
            or schedule.get("prefix_count") != pref
            or schedule.get("uho_ply3_count") != rem // 4
            or schedule.get("uho_ply4_count") != rem - rem // 4
            or schedule.get("window_cp") != expected["uho_window_cp"]
            or schedule.get("uho_sampler_version") != UHO_SAMPLER_VERSION
            or schedule.get("unique_open_states") != n
            or schedule.get("out_of_window_fallbacks") != 0
            or prov.get("src_weights_sha256") != meta.get("src_weights_sha256")
            or not isinstance(schedule.get("schedule_sha256"), str)
            or len(schedule["schedule_sha256"]) != 64):
        raise RuntimeError(f"Opening provenance mismatch in {src_desc}")
    for field in ("completed_depth_hist", "recorded_completed_depth_hist"):
        hist = prov.get(field)
        if not isinstance(hist, dict) or not hist or any(
                not str(k).isdigit() or not isinstance(v, int) or v < 0 for k, v in hist.items()):
            raise RuntimeError(f"Missing/invalid {field} in {src_desc}")
    max_depth = meta.get("max_depth")
    node_cap = meta.get("node_cap")
    if (not isinstance(max_depth, int) or not 2 <= max_depth <= 20
            or not isinstance(node_cap, int) or node_cap < 0):
        raise RuntimeError(f"Invalid search provenance in {src_desc}")
    searched = prov["completed_depth_hist"]
    recorded = prov["recorded_completed_depth_hist"]
    expected_depths = {str(d) for d in range(max_depth + 1)}
    if (set(searched) != expected_depths or set(recorded) != expected_depths
            or any(recorded[d] > searched[d] for d in expected_depths)
            or any(not isinstance(prov.get(k), int) or prov[k] < 0 for k in ("prefix_positions", "uho_positions"))
            or sum(recorded.values()) != prov["prefix_positions"] + prov["uho_positions"]):
        raise RuntimeError(f"Inconsistent completed-depth provenance in {src_desc}")
    if any(int(k) < 2 and v for k, v in prov["recorded_completed_depth_hist"].items()):
        raise RuntimeError(f"Incomplete-depth training labels in {src_desc}")
    return prov


# --- Check checkpoint metadata against the expected training protocol ---
def _validate_checkpoint_provenance(path, gen_num, expected_pools=None):
    with np.load(path, allow_pickle=False) as d:
        if "meta_json" not in d:
            raise RuntimeError(f"Checkpoint missing v2 provenance: {path}")
        meta = json.loads(str(d["meta_json"].item()))
    if not isinstance(meta, dict) or meta.get("protocol") != PROTOCOL_ID or meta.get("gen") != gen_num:
        raise RuntimeError(f"Checkpoint provenance mismatch: {path}")
    if gen_num == 0:
        if meta.get("sampling_protocol") != sampling_protocol(0) or meta.get("training_provenance") != {"version": 2, "kind": "handcrafted_seed"}:
            raise RuntimeError(f"Gen-0 provenance mismatch: {path}")
    else:
        prov = meta.get("training_provenance", {})
        if not isinstance(prov, dict):
            raise RuntimeError(f"Invalid checkpoint training provenance: {path}")
        pools = prov.get("pools", [])
        if not isinstance(pools, list) or any(not isinstance(m, dict) for m in pools):
            raise RuntimeError(f"Invalid checkpoint pool provenance: {path}")
        if (prov.get("version") != 2 or prov.get("init_pinned_train") is not True
                or prov.get("random_ply1_override") is not False
                or meta.get("sampling_protocol") != sampling_protocol(gen_num - 1)
                or [m.get("gen") for m in pools] != list(range(max(1, gen_num - 2), gen_num + 1))):
            raise RuntimeError(f"Checkpoint training provenance mismatch: {path}")
        for pool_meta in pools:
            _validate_pool_provenance(pool_meta, path)
        if expected_pools is not None and pools != expected_pools:
            raise RuntimeError(f"Checkpoint source-pool mismatch: {path}")
    return meta


def generate_openings(n_pairs=50, seed=7777):
    """Self-contained paired 2-ply legal Tablut opening generator using pvs_engine."""
    rng = random.Random(seed)
    s_i8 = np.zeros(pvs_clean.O8_TOTAL, dtype=np.int8)
    s_i16 = np.zeros(pvs_clean.O16_TOTAL, dtype=np.int16)
    s_i32 = np.zeros(pvs_clean.O32_TOTAL, dtype=np.int32)
    s_f32 = np.zeros(pvs_clean.OF32_TOTAL, dtype=np.float32)
    w_f32 = np.zeros(pvs_clean.OW_TOTAL, dtype=np.float32)
    cs = np.empty(4, dtype=np.int8)
    cp = np.empty(4, dtype=np.int8)
    ops = []
    seen = set()
    while len(ops) < n_pairs:
        arr = pvs_clean.INIT_ARR.copy()
        s_i8[:81] = arr
        _, _, ksq, _, _ = pvs_clean.init_bb_packed(s_i8, s_i32, s_f32, w_f32)
        na = int(pvs_clean.generate_moves_packed(ksq, True, pvs_clean.O16_MOVES, s_i32, s_i16))
        if na <= 0:
            raise RuntimeError("No attacker moves from initial position!")
        m1 = int(s_i16[pvs_clean.O16_MOVES + rng.randrange(na)])
        pvs_clean.apply_move(arr, np.int16(m1), cs, cp)
        s_i8[:81] = arr
        _, _, ksq2, na2, _ = pvs_clean.init_bb_packed(s_i8, s_i32, s_f32, w_f32)
        if ksq2 == -1 or pvs_clean.IS_EDGE[ksq2] == 1 or na2 < 2:
            continue
        nd = int(pvs_clean.generate_moves_packed(ksq2, False, pvs_clean.O16_MOVES, s_i32, s_i16))
        if nd <= 0:
            continue
        m2 = int(s_i16[pvs_clean.O16_MOVES + rng.randrange(nd)])
        if (m1, m2) not in seen:
            seen.add((m1, m2))
            ops.append((m1, m2))
    return ops

# Pure handcrafted 32-dim tactical heuristic baseline (ZERO prior NNUE weights!)
HANDCRAFTED_TAC_W_32 = np.array([
    1760.0, -1840.0, -850.0, -260.0, -1500.0, -160.0, -420.0, -420.0,
    -960.0, 280.0, -260.0, 40.0, 10.0, 380.0, -140.0, 240.0,
    600.0, 320.0, -360.0, 260.0, -200.0, 280.0, 180.0, 160.0,
    140.0, -100.0, -35.0, 180.0, -160.0, -80.0, 0.0, 35.0,
], dtype=np.float32)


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


ARENA_PROTECT_MIN_PCT = 52.5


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
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".tmp_json_", suffix=".json", dir=d)
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_artifact_paths(payload, os.path.dirname(os.path.abspath(path))), f, indent=2)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# --- Write NumPy arrays using an atomic file replacement ---
def _save_npz_atomic(path, **arrays):
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".tmp_npz_", suffix=".npz", dir=d)
    os.close(fd)
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# --- Compute a short SHA-256 identifier for a file ---
def _sha256_prefix(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


_EXPECTED_SHAPES = {
    "tac_w": (32,),
    "psq_w": (243, 64),
    "psq_b": (64,),
    "fc1_w": (2, 32, 96),
    "fc1_b": (2, 32),
    "fc2_w": (2, 32),
    "fc2_b": (2,),
}


def load_strict_clean_player(mod, w_path):
    """Validate tensor shapes and finite values, then verify exact loading."""
    if not w_path or not os.path.isfile(w_path):
        raise FileNotFoundError(f"Required input weights missing: {w_path}")
    with np.load(w_path, allow_pickle=False) as d:
        arrays = {}
        for k, shp in _EXPECTED_SHAPES.items():
            if k not in d:
                raise ValueError(f"Missing key '{k}' in {w_path}")
            arr = d[k].astype(np.float32)
            if arr.shape != shp or not np.all(np.isfinite(arr)):
                raise ValueError(f"Invalid tensor '{k}' shape={arr.shape} in {w_path}")
            arrays[k] = arr
        if "nn_scale" not in d:
            raise ValueError(f"Missing key 'nn_scale' in {w_path}")
        nn_scale = float(d["nn_scale"].item())
        if not math.isfinite(nn_scale) or nn_scale < 0.0:
            raise ValueError(f"Invalid nn_scale={nn_scale} in {w_path}")
    pl = mod.Player(weights_path=w_path)
    for k, arr in arrays.items():
        if not np.array_equal(getattr(pl, k), arr):
            raise RuntimeError(f"Fail-closed load mismatch on '{k}' from {w_path} (fallback suspected!)")
    if float(pl.nn_scale) != nn_scale or bool(pl.use_nnue) != (nn_scale > 0.0):
        raise RuntimeError(f"Fail-closed nn_scale/use_nnue mismatch from {w_path}")
    return pl


def write_handcrafted_gen0_npz(path):
    """Create handcrafted initial weights with zero neural contribution."""
    _save_npz_atomic(
        path,
        tac_w=HANDCRAFTED_TAC_W_32.copy(),
        psq_w=np.zeros((243, 64), dtype=np.float32),
        psq_b=np.zeros(64, dtype=np.float32),
        fc1_w=np.zeros((2, 32, 96), dtype=np.float32),
        fc1_b=np.zeros((2, 32), dtype=np.float32),
        fc2_w=np.zeros((2, 32), dtype=np.float32),
        fc2_b=np.zeros(2, dtype=np.float32),
        nn_scale=np.float32(0.0),
        meta_json=np.array(json.dumps({"protocol": PROTOCOL_ID, "gen": 0,
            "sampling_protocol": sampling_protocol(0),
            "training_provenance": {"version": 2, "kind": "handcrafted_seed"}})),
    )


class CleanKing2NNUE(nn.Module):
    """Exact PyTorch mirror of pvs_engine.evaluate_nnue_packed (King2 2-bucket SCReLU NNUE)."""

    # --- Initialize buffers and configuration ---
    def __init__(self, nn_scale=2200.0, dropout=0.05):
        super().__init__()
        self.nn_scale = float(nn_scale)
        self.psq_w = nn.Parameter(torch.randn(243, 64) * (1.0 / math.sqrt(25.0)))
        self.psq_b = nn.Parameter(torch.zeros(64))
        self.drop = nn.Dropout(p=dropout)
        self.tac_w = nn.Parameter(torch.tensor(HANDCRAFTED_TAC_W_32, dtype=torch.float32))
        self.register_buffer("tac_anchor", torch.tensor(HANDCRAFTED_TAC_W_32, dtype=torch.float32))
        self.fc1_w = nn.Parameter(torch.randn(2, 32, 96) * 0.1)
        self.fc1_b = nn.Parameter(torch.zeros(2, 32))
        self.fc2_w = nn.Parameter(torch.randn(2, 32) * 0.1)
        self.fc2_b = nn.Parameter(torch.zeros(2))

    # --- Load NNUE parameters from a NumPy archive ---
    def load_npz(self, path):
        with np.load(path, allow_pickle=False) as d:
            for k, shp in _EXPECTED_SHAPES.items():
                if k not in d or d[k].shape != shp:
                    raise ValueError(f"Invalid warm-start tensor '{k}' in {path}")
            parent_scale = float(d["nn_scale"].item())
            with torch.no_grad():
                self.tac_w.copy_(torch.tensor(d["tac_w"], dtype=torch.float32))
                if parent_scale > 0.0:
                    self.psq_w.copy_(torch.tensor(d["psq_w"], dtype=torch.float32))
                    self.psq_b.copy_(torch.tensor(d["psq_b"], dtype=torch.float32))
                    self.fc1_w.copy_(torch.tensor(d["fc1_w"], dtype=torch.float32))
                    self.fc1_b.copy_(torch.tensor(d["fc1_b"], dtype=torch.float32))
                    self.fc2_w.copy_(torch.tensor(d["fc2_w"], dtype=torch.float32))
                    self.fc2_b.copy_(torch.tensor(d["fc2_b"], dtype=torch.float32))
            return parent_scale > 0.0

    # --- Export NNUE parameters to a NumPy archive ---
    def export_npz(self, path, metadata):
        _save_npz_atomic(
            path,
            tac_w=self.tac_w.detach().cpu().numpy().astype(np.float32),
            psq_w=self.psq_w.detach().cpu().numpy().astype(np.float32),
            psq_b=self.psq_b.detach().cpu().numpy().astype(np.float32),
            fc1_w=self.fc1_w.detach().cpu().numpy().astype(np.float32),
            fc1_b=self.fc1_b.detach().cpu().numpy().astype(np.float32),
            fc2_w=self.fc2_w.detach().cpu().numpy().astype(np.float32),
            fc2_b=self.fc2_b.detach().cpu().numpy().astype(np.float32),
            nn_scale=np.float32(self.nn_scale),
            meta_json=np.array(json.dumps(metadata)),
        )

    # --- Compute the NNUE cohesion regularization term ---
    def cohesion_reg(self):
        return (
            torch.mean((self.fc1_w[0] - self.fc1_w[1]) ** 2)
            + torch.mean((self.fc1_b[0] - self.fc1_b[1]) ** 2)
            + torch.mean((self.fc2_w[0] - self.fc2_w[1]) ** 2)
            + torch.mean((self.fc2_b[0] - self.fc2_b[1]) ** 2)
        )

    # --- Compute the NNUE position score ---
    def forward_score(self, boards_i8, tacs_f32, forks_f32, buckets_i64):
        # Exact attacker-perspective score matching evaluate_nnue_packed!
        base = torch.matmul(tacs_f32, self.tac_w) + forks_f32
        # Build 243-dim sparse PSQ indicator: [att(0..80), def(81..161), king(162..242)]
        x_a = (boards_i8 == 1).float()
        x_d = (boards_i8 == 2).float()
        x_k = (boards_i8 == 3).float()
        x_psq = torch.cat([x_a, x_d, x_k], dim=1)
        acc = torch.matmul(x_psq, self.psq_w) + self.psq_b
        h1 = torch.clamp(acc, 0.0, 1.0) ** 2
        x96 = torch.cat([self.drop(h1), tacs_f32], dim=1)  # (B, 96)
        # Gather bucket weights for each sample
        w1 = self.fc1_w[buckets_i64]  # (B, 32, 96)
        b1 = self.fc1_b[buckets_i64]  # (B, 32)
        w2 = self.fc2_w[buckets_i64]  # (B, 32)
        b2 = self.fc2_b[buckets_i64]  # (B,)
        z1 = torch.bmm(w1, x96.unsqueeze(2)).squeeze(2) + b1
        h2 = torch.clamp(z1, 0.0, 1.0) ** 2
        out = torch.sum(h2 * w2, dim=1) + b2
        return base + torch.tanh(out) * self.nn_scale


# --- Generate self-play games in one CPU worker ---
def _sp_worker(args):
    gen_num, w_path, game_items, max_depth, node_cap = args
    for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_env] = "1"
    sys.path.insert(0, str(HERE))
    import pvs_engine as m

    bot = load_strict_clean_player(m, w_path)
    cap_sq = np.zeros(4, dtype=np.int8)
    cap_pc = np.zeros(4, dtype=np.int8)

    all_b, all_t, all_f, all_q, all_o, all_pf, all_g = [], [], [], [], [], [], []
    cnt_A = cnt_D = cnt_Dr = cnt_Tr = 0
    depth_hist = [0] * (max_depth + 1)
    recorded_depth_hist = [0] * (max_depth + 1)
    pref_games = uho_games = pref_rows = uho_rows = 0

    for schedule_gid, open_cat, move_seq in game_items:
        gid = gen_num * 100000 + schedule_gid
        is_uho = open_cat >= 3
        pref_games += int(not is_uho)
        uho_games += int(is_uho)
        bot._reset_game_state(True)
        ok, arr, is_att, hist = _replay_opening_seq(bot, move_seq)
        if not ok:
            raise RuntimeError(f"Pre-validated self-play opening failed: gid={gid}, seq={move_seq}")
        hist_set = {int(h) for h in hist}

        records = []
        outcome = 2  # Default: unfinished truncation (ONLY set to 1/-1/0 on true official end!)
        game_plies = 0
        max_plies = 160
        for ply in range(max_plies):
            game_plies = ply + 1
            bot.s_i8[:81] = arr
            _, _, ksq, na, nd = m.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
            n_mv = m.generate_moves_packed(ksq, is_att, m.O16_MOVES, bot.s_i32, bot.s_i16)
            if n_mv == 0:
                outcome = 0  # Official stalemate draw
                break
            completed_depth = 0
            if n_mv == 1:
                mv = int(bot.s_i16[m.O16_MOVES])
                is_recordable = False
            else:
                n_h = min(len(hist), m.MAX_HIST)
                for hi in range(n_h):
                    bot.s_u64[m.O64_HIST + hi] = hist[len(hist) - n_h + hi]
                bot.s_i32[m.O32_HIST_TBL : m.O32_HIST_TBL + 2 * 6561] >>= 1
                bot.s_i16[m.O16_KILLERS : m.O16_KILLERS + m.MAX_PLY * 2] = -1
                mv = int(bot.s_i16[m.O16_MOVES])
                sc = 0
                for d in range(1, max_depth + 1):
                    bot.s_i8[:81] = arr
                    ncap_d = 0 if d == 1 else node_cap
                    mv_t, sc_t, _, ab = m.search_root_packed(
                        d, -m.INF, m.INF, is_att, 0, n_h, bot.use_nnue, ncap_d, 0.0,
                        bot.s_i8, bot.s_i16, bot.s_i32, bot.s_u64, bot.s_f32, bot.w_f32,
                    )
                    if ab == 0 and int(mv_t) >= 0:
                        mv = int(mv_t); sc = int(sc_t); completed_depth = d
                        if abs(sc) >= m.MATE_BOUND:
                            break
                    else:
                        break
                is_recordable = (completed_depth >= 2) and (abs(sc) < m.MATE_BOUND - 200)
                depth_hist[completed_depth] += 1

            if is_recordable:
                bot.s_i8[:81] = arr
                _, _, ksq_r, na_r, nd_r = m.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
                ol, vcap = m.extract_tactical_features_packed(ksq_r, na_r, nd_r, is_att, bot.s_i8, bot.s_i32, bot.s_f32)
                if not ((not is_att and ol >= 1) or (is_att and vcap == 1)):
                    tac_c = bot.s_f32[m.OF32_TAC : m.OF32_TAC + 32].copy()
                    fk = -2800.0 if (is_att and ol >= 2) else (900.0 if ((not is_att) and vcap == 1) else 0.0)
                    q_att = float(sc) if is_att else -float(sc)
                    records.append((arr.copy(), tac_c, fk, q_att, ply))
                    recorded_depth_hist[completed_depth] += 1
                    pref_rows += int(not is_uho)
                    uho_rows += int(is_uho)

            m.apply_move(arr, np.int16(mv), cap_sq, cap_pc)
            ksq_a = -1; na_a = 0
            for sq in range(81):
                if arr[sq] == m.KING: ksq_a = sq
                elif arr[sq] == m.ATTACKER: na_a += 1
            if ksq_a == -1:
                outcome = 1; break
            if m.IS_EDGE[ksq_a] == 1 or na_a < 2:
                outcome = -1; break
            is_att = not is_att
            nh = np.uint64(m.compute_zobrist(arr, is_att, m.ZOBRIST_TABLE))
            if int(nh) in hist_set:
                outcome = 0; break
            bot.s_i8[:81] = arr
            _, _, ksq_chk, _, _ = m.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
            if not m.has_any_legal_move_packed(ksq_chk, is_att, bot.s_i32):
                outcome = 0; break
            hist.append(nh); hist_set.add(int(nh))

        if outcome == 1: cnt_A += 1
        elif outcome == -1: cnt_D += 1
        elif outcome == 0: cnt_Dr += 1
        else: cnt_Tr += 1

        tot_p = max(1, game_plies)
        for b_arr, tf, fk, qa, r_ply in records:
            all_b.append(b_arr); all_t.append(tf); all_f.append(fk); all_q.append(qa)
            all_o.append(np.int8(outcome))
            all_pf.append(np.float32(min(1.0, (r_ply + 1) / float(tot_p + 2))))
            all_g.append(np.int32(gid))

    return (
        np.stack(all_b, axis=0) if all_b else np.empty((0, 81), dtype=np.int8),
        np.stack(all_t, axis=0) if all_t else np.empty((0, 32), dtype=np.float32),
        np.array(all_f, dtype=np.float32), np.array(all_q, dtype=np.float32),
        np.array(all_o, dtype=np.int8), np.array(all_pf, dtype=np.float32),
        np.array(all_g, dtype=np.int32), cnt_A, cnt_D, cnt_Dr, cnt_Tr,
        depth_hist, recorded_depth_hist, pref_games, uho_games, pref_rows, uho_rows,
    )


def generate_clean_selfplay(gen_num, w_path, n_games, max_depth, node_cap, n_workers=24, *, source_gen=None):
    """Build one global schedule; main passes source_gen=target_gen-1 explicitly.

    gen_num identifies the target checkpoint; source_gen defaults to its parent.
    The initial handcrafted source is initial checkpoint, including the first training pool.
    """
    t0 = time.perf_counter()
    if n_workers < 1 or max_depth < 2 or node_cap < 0:
        raise ValueError("Self-play requires workers>=1, max_depth>=2, node_cap>=0")
    source_gen = max(0, gen_num - 1) if source_gen is None else source_gen
    if source_gen != max(0, gen_num - 1):
        raise ValueError("Self-play source generation must be the target checkpoint's parent")
    protocol = sampling_protocol(source_gen)
    _validate_checkpoint_provenance(w_path, source_gen)
    bot = load_strict_clean_player(pvs_clean, w_path)
    sched, sched_stats = build_opening_schedule(
        n_games, 900000 + source_gen * 10000,
        window_cp=protocol["uho_window_cp"], bot=bot,
    )
    del bot
    chunks = min(n_workers, n_games)
    per_w, rem = divmod(n_games, chunks)
    tasks = []
    cursor = 0
    for wid in range(chunks):
        count = per_w + int(wid < rem)
        tasks.append((gen_num, w_path, sched[cursor:cursor + count], max_depth, node_cap))
        cursor += count
    ctx = mp.get_context("spawn")
    bs, ts, fs, qs, os_, pfs, gs = [], [], [], [], [], [], []
    tot_A = tot_D = tot_Dr = tot_Tr = 0
    depth_hist = np.zeros(max_depth + 1, dtype=np.int64)
    recorded_depth_hist = np.zeros(max_depth + 1, dtype=np.int64)
    pref_games = uho_games = pref_rows = uho_rows = 0
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for res in ex.map(_sp_worker, tasks):
            bs.append(res[0]); ts.append(res[1]); fs.append(res[2]); qs.append(res[3])
            os_.append(res[4]); pfs.append(res[5]); gs.append(res[6])
            tot_A += res[7]; tot_D += res[8]; tot_Dr += res[9]; tot_Tr += res[10]
            depth_hist += res[11]; recorded_depth_hist += res[12]
            pref_games += res[13]; uho_games += res[14]
            pref_rows += res[15]; uho_rows += res[16]
    if tot_A + tot_D + tot_Dr + tot_Tr != n_games or pref_games != sched_stats["prefix_count"] or uho_games != sched_stats["n_uho_block"]:
        raise RuntimeError("Self-play schedule game accounting mismatch")
    if not bs or not any(len(b) for b in bs):
        raise RuntimeError(f"No self-play positions recorded in CleanSP Gen-{gen_num}!")
    provenance = {
        "version": 2, "sampling_protocol": protocol, "opening_schedule": sched_stats,
        "src_weights_sha256": _sha256_prefix(w_path),
        "prefix_games": pref_games, "uho_games": uho_games,
        "prefix_positions": pref_rows, "uho_positions": uho_rows,
        "completed_depth_hist": {str(d): int(v) for d, v in enumerate(depth_hist)},
        "recorded_completed_depth_hist": {str(d): int(v) for d, v in enumerate(recorded_depth_hist)},
    }
    pool = {
        "boards": np.concatenate(bs, axis=0),
        "tacs": np.concatenate(ts, axis=0),
        "forks": np.concatenate(fs, axis=0),
        "q_att": np.concatenate(qs, axis=0),
        "outcomes": np.concatenate(os_, axis=0),
        "ply_frac": np.concatenate(pfs, axis=0),
        "gids": np.concatenate(gs, axis=0),
        "stats": {"A": tot_A, "D": tot_D, "Dr": tot_Dr, "Tr": tot_Tr, "sec": round(time.perf_counter() - t0, 1),
            **provenance},
        "sampling_protocol": protocol, "training_provenance": provenance,
    }
    print(
        f"  [CleanSP Gen-{gen_num} d={max_depth}] games={tot_A+tot_D+tot_Dr+tot_Tr} "
        f"(A={tot_A}, D={tot_D}, Dr={tot_Dr}, Tr={tot_Tr}) | pos={len(pool['boards']):,} | {pool['stats']['sec']}s",
        flush=True,
    )
    return pool


def split_by_d4_equivalence(boards, turns, val_frac=0.12, seed=2026):
    """Permanent hash split with INIT pinned to train; seed cannot change class assignment.

    A seed argument is accepted for caller compatibility; hashes stay fixed across
    generations to preserve zero leakage when the sliding training window changes.
    """
    b_u8 = boards.astype(np.uint8)
    t_u8 = turns.astype(np.uint8)
    sym_b = np.stack([b_u8[:, D4_SQ_INV[s]] for s in range(8)], axis=1)
    canon_keys = [min(sym_b[i, s].tobytes() for s in range(8)) + bytes((int(t_u8[i]),)) for i in range(len(boards))]
    uniq_keys = sorted(set(canon_keys))
    if len(uniq_keys) < 2:
        raise RuntimeError(f"Need at least 2 D4 equivalence classes to split, got {len(uniq_keys)}")
    thresh = max(1, min(999, int(round(val_frac * 1000.0))))
    key_is_val = {}
    for k in uniq_keys:
        hv = int.from_bytes(hashlib.blake2b(k, digest_size=8, person=b"tablutS1").digest(), "little")
        key_is_val[k] = (hv % 1000) < thresh
    # Keep permanent hashes across generations/seeds; pin the entire INIT class.
    key_is_val[_canon_d4_key(pvs_clean.INIT_ARR, True)] = False
    vm = np.array([key_is_val[k] for k in canon_keys], dtype=bool)
    if not np.any(vm) or np.all(vm):
        raise RuntimeError(f"Permanent D4 hash split produced empty train or val set (n_classes={len(uniq_keys)})")
    tm = ~vm
    if len({canon_keys[i] for i in range(len(canon_keys)) if tm[i]} & {canon_keys[i] for i in range(len(canon_keys)) if vm[i]}) != 0:
        raise RuntimeError("FATAL D4 overlap detected between train and val!")
    return tm, vm, len(uniq_keys)


# --- Train the NNUE model on symmetry-separated replay data ---
def train_clean_king2(gen_num, pools, warm_path, out_npz, lr_nn=1.2e-3, epochs=22):
    t0 = time.perf_counter()
    pool_metas = []
    for pool in pools:
        meta = pool.get("meta", {})
        prov = _validate_pool_provenance(meta, "training input pool")
        _validate_pvs_pool_arrays(pool, "training input pool")
        if len(pool["boards"]) != sum(prov["recorded_completed_depth_hist"].values()):
            raise RuntimeError("Training pool row count disagrees with provenance")
        pool_metas.append(meta)
    if [m["gen"] for m in pool_metas] != list(range(max(1, gen_num - 2), gen_num + 1)):
        raise RuntimeError("Training pool generation window mismatch")
    if warm_path is not None:
        _validate_checkpoint_provenance(warm_path, gen_num - 1)
    checkpoint_meta = {
        "protocol": PROTOCOL_ID, "gen": gen_num,
        "sampling_protocol": sampling_protocol(gen_num - 1),
        "training_provenance": {"version": 2, "init_pinned_train": True,
            "random_ply1_override": False, "pools": pool_metas},
    }
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Merge sliding window keeping NEWEST occurrence of each exact (board, turn)
    boards = np.concatenate([p["boards"] for p in pools], axis=0)
    tacs = np.concatenate([p["tacs"] for p in pools], axis=0)
    forks = np.concatenate([p["forks"] for p in pools], axis=0)
    q_att = np.concatenate([p["q_att"] for p in pools], axis=0)
    outcomes = np.concatenate([p["outcomes"] for p in pools], axis=0)
    ply_frac = np.concatenate([p["ply_frac"] for p in pools], axis=0)
    turns = (tacs[:, 31] > 0.0).astype(np.uint8)

    seen = set()
    keep = np.zeros(len(boards), dtype=bool)
    for i in range(len(boards) - 1, -1, -1):
        key = boards[i].tobytes() + bytes((int(turns[i]),))
        if key not in seen:
            seen.add(key)
            keep[i] = True
            if len(seen) >= 420000:
                break
    boards, tacs, forks, q_att, outcomes, ply_frac, turns = (
        boards[keep], tacs[keep], forks[keep], q_att[keep], outcomes[keep], ply_frac[keep], turns[keep]
    )

    K = 520.0
    p_q = 1.0 / (1.0 + np.exp(-np.clip(q_att / K, -20.0, 20.0)))
    p_o = np.where(outcomes == 1, 1.0, np.where(outcomes == -1, 0.0, 0.5)).astype(np.float32)
    # oc==2 (unfinished truncation) -> lam=0.0 (100% pure search score, ZERO fake draw bias!)
    lam = np.where(
        outcomes == 2, 0.0,
        np.where(outcomes == 0, 0.25, np.clip(0.50 + 0.35 * ply_frac, 0.50, 0.85)),
    ).astype(np.float32)
    y_all = ((1.0 - lam) * p_q + lam * p_o).astype(np.float32)

    ksqs = np.argmax(boards == 3, axis=1)
    buckets = pvs_clean.IS_CASTLE_ZONE[ksqs].astype(np.int64)

    tm, vm, n_d4 = split_by_d4_equivalence(boards, turns, val_frac=0.12)

    # Pure unbiased uniform sample weights (sw=1.0, proper scoring rule matching AlphaZero/KataGo/ResNet-MCTS — ZERO outcome-label odds shift!)
    out_tr = outcomes[tm]
    sw_tr_np = np.ones(len(out_tr), dtype=np.float32)

    b_tr = torch.tensor(boards[tm], dtype=torch.int8, device=dev)
    t_tr = torch.tensor(tacs[tm], dtype=torch.float32, device=dev)
    f_tr = torch.tensor(forks[tm], dtype=torch.float32, device=dev)
    y_tr = torch.tensor(y_all[tm], dtype=torch.float32, device=dev)
    sw_tr = torch.tensor(sw_tr_np, dtype=torch.float32, device=dev)
    bk_tr = torch.tensor(buckets[tm], dtype=torch.long, device=dev)

    b_va = torch.tensor(boards[vm], dtype=torch.int8, device=dev)
    t_va = torch.tensor(tacs[vm], dtype=torch.float32, device=dev)
    f_va = torch.tensor(forks[vm], dtype=torch.float32, device=dev)
    y_va = torch.tensor(y_all[vm], dtype=torch.float32, device=dev)
    bk_va = torch.tensor(buckets[vm], dtype=torch.long, device=dev)
    out_va = outcomes[vm]
    d4_inv_t = torch.tensor(D4_SQ_INV, dtype=torch.long, device=dev)

    torch.manual_seed(42 + gen_num)
    model = CleanKing2NNUE(nn_scale=2200.0, dropout=0.05).to(dev)
    warmed_nn = False
    if warm_path is not None:
        warmed_nn = model.load_npz(warm_path)

    nn_params = [p for n, p in model.named_parameters() if n != "tac_w"]
    opt = torch.optim.AdamW([
        {"params": nn_params, "lr": lr_nn, "weight_decay": 7e-4},
        {"params": [model.tac_w], "lr": 0.25 if warmed_nn else 0.40, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_nn * 0.03)

    n_tr = b_tr.shape[0]; bs = 2048
    best_vb = 1e9; best_st = None; best_sacc = 0.0
    for _ in range(epochs):
        model.train()
        for _ in range(2):
            perm = torch.randperm(n_tr, device=dev)
            sk = torch.randint(0, 8, (n_tr,), device=dev)
            for s in range(0, n_tr, bs):
                idx = perm[s : s + bs]
                bb = torch.gather(b_tr[idx], 1, d4_inv_t[sk[idx]])
                opt.zero_grad(set_to_none=True)
                sc = model.forward_score(bb, t_tr[idx], f_tr[idx], bk_tr[idx])
                bce = F.binary_cross_entropy_with_logits(sc / K, y_tr[idx], reduction="none")
                loss = (
                    (bce * sw_tr[idx]).mean()
                    + 1e-6 * torch.mean((model.tac_w - model.tac_anchor) ** 2)
                    + 0.02 * model.cohesion_reg()
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            v_sc = model.forward_score(b_va, t_va, f_va, bk_va)
            vb = float(F.binary_cross_entropy_with_logits(v_sc / K, y_va).item())
            vp = v_sc.cpu().numpy()
            nz = (out_va == 1) | (out_va == -1)
            sacc = float(np.mean(np.sign(vp[nz]) == out_va[nz])) if np.any(nz) else 0.0
            if vb < best_vb:
                best_vb = vb; best_sacc = sacc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    # Stage to temporary file first; publish atomically ONLY AFTER compiled Numba parity passes!
    staged_npz = out_npz[:-4] + ".staged.npz" if out_npz.endswith(".npz") else (out_npz + ".staged.npz")
    model.export_npz(staged_npz, checkpoint_meta)

    # Exact PyTorch <-> compiled Numba 0-1 cp parity verification on up to 200 non-mate validation boards!
    p_chk = load_strict_clean_player(pvs_clean, staged_npz)
    if not p_chk.use_nnue:
        raise RuntimeError(f"Staged checkpoint has use_nnue=False: {staged_npz}")
    model.eval()
    with torch.no_grad():
        val_pred = model.forward_score(b_va[:200], t_va[:200], f_va[:200], bk_va[:200]).cpu().numpy()
    max_diff = 0.0
    n_checked = 0
    for idx in range(min(200, len(val_pred))):
        bd = boards[vm][idx]
        ia = bool(tacs[vm][idx, 31] > 0.0)
        p_chk.s_i8[:81] = bd
        _, _, ksq, na, nd = pvs_clean.init_bb_packed(p_chk.s_i8, p_chk.s_i32, p_chk.s_f32, p_chk.w_f32)
        ev = int(pvs_clean.evaluate_nnue_packed(ksq, na, nd, ia, 0, p_chk.s_i8, p_chk.s_i32, p_chk.s_f32, p_chk.w_f32))
        if abs(ev) >= pvs_clean.MATE_BOUND - 200:
            continue
        pt = int(val_pred[idx])
        pt = max(-(pvs_clean.MATE_BOUND - 100), min(pvs_clean.MATE_BOUND - 100, pt))
        max_diff = max(max_diff, abs(ev - (pt if ia else -pt)))
        n_checked += 1
    if n_checked == 0 or max_diff > 1.0:
        os.remove(staged_npz)
        raise RuntimeError(f"King2 parity failed: checked={n_checked}, max_diff={max_diff} cp!")
    os.replace(staged_npz, out_npz)

    dt = time.perf_counter() - t0
    print(
        f"  [Trained Stage-1 PVS-NNUE Gen-{gen_num}] n={len(boards):,} (D4={n_d4:,}, overlap=0) | "
        f"val_bce={best_vb:.5f} | sign={best_sacc*100:.2f}% | parity={max_diff:.1f}cp | {dt:.1f}s",
        flush=True,
    )
    return {
        "n_pos": int(len(boards)), "d4_classes": int(n_d4),
        "val_bce": round(best_vb, 5), "sign_acc": round(best_sacc * 100.0, 2),
        "parity_cp": round(max_diff, 2), "sec": round(dt, 1),
        "sampling_protocol": checkpoint_meta["sampling_protocol"],
        "training_provenance": checkpoint_meta["training_provenance"],
    }


# --- Play paired fixed-time CPU selection games in one worker ---
def _blitz_worker(args):
    pair_list, cand_mod_name, cand_w, opp_mod_name, opp_w, move_ms = args
    for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_env] = "1"
    sys.path.insert(0, str(HERE))
    import copy, Tablut as official
    m_c = __import__(cand_mod_name)
    m_o = __import__(opp_mod_name)
    p_c = load_strict_clean_player(m_c, cand_w) if cand_w is not None else m_c.Player(weights_path=None)
    p_o = load_strict_clean_player(m_o, opp_w) if opp_w is not None else m_o.Player(weights_path=None)
    move_s = move_ms / 1000.0

    # --- Choose a move with a fixed search-time budget ---
    def _pick_fixed_time(pl, mod, board_2d, is_att):
        arr = mod.board_to_array(board_2d)
        pl.s_i8[:81] = arr
        h0, h1, ksq, na, nd = mod.init_bb_packed(pl.s_i8, pl.s_i32, pl.s_f32, pl.w_f32)
        nm = mod.generate_moves_packed(ksq, is_att, mod.O16_MOVES, pl.s_i32, pl.s_i16)
        if nm == 0:
            return [[0, 0], [0, 0]]
        if nm == 1:
            mv = int(pl.s_i16[mod.O16_MOVES])
            return [[mv // 81 // 9, (mv // 81) % 9], [(mv % 81) // 9, (mv % 81) % 9]]
        n_h = min(len(pl.game_history), mod.MAX_HIST)
        for hi in range(n_h):
            pl.s_u64[mod.O64_HIST + hi] = np.uint64(pl.game_history[len(pl.game_history) - n_h + hi])
        pl.s_i32[mod.O32_HIST_TBL : mod.O32_HIST_TBL + 2 * 6561] >>= 1
        pl.s_i16[mod.O16_KILLERS : mod.O16_KILLERS + mod.MAX_PLY * 2] = -1
        dl = time.perf_counter() + move_s
        best_mv = int(pl.s_i16[mod.O16_MOVES])
        for d in range(1, 20):
            if d >= 2 and time.perf_counter() >= dl - 0.003:
                break
            pl.s_i8[:81] = arr
            mv_t, sc_t, _, ab = mod.search_root_packed(
                d, -mod.INF, mod.INF, is_att, 0, n_h, pl.use_nnue, 0, 0.0 if d == 1 else dl,
                pl.s_i8, pl.s_i16, pl.s_i32, pl.s_u64, pl.s_f32, pl.w_f32,
            )
            if ab == 0 and int(mv_t) >= 0:
                best_mv = int(mv_t)
                if abs(int(sc_t)) >= mod.MATE_BOUND:
                    break
            else:
                break
        return [[best_mv // 81 // 9, (best_mv // 81) % 9], [(best_mv % 81) // 9, (best_mv % 81) % 9]]

    # --- Append the current position hashes to engine history ---
    def _append_engine_hashes(board_2d, is_att_turn):
        arr_c = m_c.board_to_array(board_2d)
        arr_o = m_o.board_to_array(board_2d)
        p_c.game_history.append(np.uint64(m_c.compute_zobrist(arr_c, is_att_turn, m_c.ZOBRIST_TABLE)))
        p_o.game_history.append(np.uint64(m_o.compute_zobrist(arr_o, is_att_turn, m_o.ZOBRIST_TABLE)))

    W = D = L = Tr = AW = AL = DW = DL = 0
    for m1, m2 in pair_list:
        for c_att in (True, False):
            p_c._reset_game_state(c_att)
            p_o._reset_game_state(not c_att)
            p_c.game_history = []
            p_o.game_history = []
            g = official.Tablut()
            g.past_positions = [g.compute_zobrist_hash(True)]
            _append_engine_hashes(g.board, True)
            for ia, mv in [(True, m1), (False, m2)]:
                f, t = mv // 81, mv % 81
                if not g.make_move(ia, [[f // 9, f % 9], [t // 9, t % 9]]):
                    raise RuntimeError(f"Illegal opening move in blitz worker: ia={ia}, mv={mv}")
                g.past_positions.append(g.compute_zobrist_hash(not ia))
                _append_engine_hashes(g.board, not ia)

            finished = False
            for _ in range(300):
                mv = _pick_fixed_time(p_c, m_c, g.board, True) if c_att else _pick_fixed_time(p_o, m_o, g.board, True)
                if not g.make_move(True, mv):
                    raise RuntimeError(f"Illegal attacker move in blitz worker: {mv}")
                _append_engine_hashes(g.board, False)
                if g.check_if_game_over(False):
                    finished = True; break
                mv = _pick_fixed_time(p_o, m_o, g.board, False) if c_att else _pick_fixed_time(p_c, m_c, g.board, False)
                if not g.make_move(False, mv):
                    raise RuntimeError(f"Illegal defender move in blitz worker: {mv}")
                _append_engine_hashes(g.board, True)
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
    return W, D, L, Tr, AW, AL, DW, DL


# --- Aggregate fixed-time selection games across CPU workers ---
def run_parallel_blitz(label, cand_mod, cand_w, opp_mod, opp_w, n_pairs=50, move_ms=120.0, seed=510000, n_workers=20):
    t0 = time.perf_counter()
    ops = generate_openings(n_pairs=n_pairs, seed=seed)
    chunks = [ops[i::n_workers] for i in range(n_workers) if ops[i::n_workers]]
    tasks = [(ch, cand_mod, cand_w, opp_mod, opp_w, move_ms) for ch in chunks]
    ctx = mp.get_context("spawn")
    W = D = L = Tr = AW = AL = DW = DL = 0
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        for res in ex.map(_blitz_worker, tasks):
            W += res[0]; D += res[1]; L += res[2]; Tr += res[3]
            AW += res[4]; AL += res[5]; DW += res[6]; DL += res[7]
    dec = W + D + L
    pct = ((W * 2 + D) / (2.0 * dec) * 100.0) if dec > 0 else 0.0
    elo = (-400.0 * math.log10(1.0 / max(0.01, min(0.99, pct / 100.0)) - 1.0)) if dec > 0 else 0.0
    dt = time.perf_counter() - t0
    print(f"  [{dec+Tr:3d}g {move_ms:.0f}ms] {label:42s}: {W:3d}W-{D:2d}D-{L:3d}L Tr={Tr} ({pct:5.2f}%, {elo:+6.1f} Elo) | A:{AW}-{AL} D:{DW}-{DL} | {dt:.1f}s", flush=True)
    return {
        "games": dec + Tr, "decided": dec, "W": W, "D": D, "L": L, "Tr": Tr,
        "pct": round(pct, 2), "elo": round(elo, 1), "A_W": AW, "A_L": AL, "D_W": DW, "D_L": DL, "sec": round(dt, 1),
    }


def _fc60_worker(args):
    """Parallel official 60.0s full-clock worker using Tablut.py rules and Player.play_attacker/play_defender."""
    pair_list, cand_mod_name, cand_w, opp_mod_name, opp_w, budget_s = args
    for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_env] = "1"
    sys.path.insert(0, str(HERE))
    import copy
    import Tablut as official
    m_c = __import__(cand_mod_name)
    m_o = __import__(opp_mod_name)
    p_c = load_strict_clean_player(m_c, cand_w) if cand_w is not None else m_c.Player(weights_path=None)
    p_o = load_strict_clean_player(m_o, opp_w) if opp_w is not None else m_o.Player(weights_path=None)

    W = D = L = Tr = AW = AL = DW = DL = 0
    faults_c = faults_o = 0
    max_tc = max_to = 0.0
    for m1, m2 in pair_list:
        for c_att in (True, False):
            p_c._reset_game_state(c_att)
            p_o._reset_game_state(not c_att)
            p_c.remaining_budget = budget_s - 3.5
            p_o.remaining_budget = budget_s - 3.5
            g = official.Tablut()
            g.past_positions = [g.compute_zobrist_hash(True)]
            for ia, mv in [(True, m1), (False, m2)]:
                f, t = mv // 81, mv % 81
                if not g.make_move(ia, [[f // 9, f % 9], [t // 9, t % 9]]):
                    raise RuntimeError(f"Illegal opening move in fc60 worker: ia={ia}, mv={mv}")
                g.past_positions.append(g.compute_zobrist_hash(not ia))
            p_c.game_history = [int(h) for h in g.past_positions]
            p_o.game_history = [int(h) for h in g.past_positions]
            p_c.last_role = c_att; p_o.last_role = not c_att
            p_c.last_post_board = None; p_o.last_post_board = None

            tA = tD = 0.0
            finished = False
            while True:  # Official 60.0s total clock: no artificial ply cap (100% unified with ResNet-MCTS & official Tablut.py!)
                b_copy = copy.deepcopy(g.board)
                t0 = time.perf_counter()
                try:
                    mv = p_c.play_attacker(b_copy) if c_att else p_o.play_attacker(b_copy)
                    tA += time.perf_counter() - t0
                    ok_mv = (tA <= budget_s) and bool(g.make_move(True, mv))
                except Exception:
                    tA += time.perf_counter() - t0
                    ok_mv = False
                if not ok_mv:
                    g.winner = "D"
                    if c_att: faults_c += 1
                    else: faults_o += 1
                    finished = True; break
                if g.check_if_game_over(False):
                    finished = True; break

                b_copy = copy.deepcopy(g.board)
                t0 = time.perf_counter()
                try:
                    mv = p_o.play_defender(b_copy) if c_att else p_c.play_defender(b_copy)
                    tD += time.perf_counter() - t0
                    ok_mv = (tD <= budget_s) and bool(g.make_move(False, mv))
                except Exception:
                    tD += time.perf_counter() - t0
                    ok_mv = False
                if not ok_mv:
                    g.winner = "A"
                    if c_att: faults_o += 1
                    else: faults_c += 1
                    finished = True; break
                if g.check_if_game_over(True):
                    finished = True; break

            max_tc = max(max_tc, tA if c_att else tD)
            max_to = max(max_to, tD if c_att else tA)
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
    return W, D, L, Tr, AW, AL, DW, DL, faults_c, faults_o, max_tc, max_to


# --- Run official full-clock CPU selection games in parallel ---
def run_parallel_official_fc(label, cand_mod, cand_w, opp_mod, opp_w, n_pairs=6, budget_s=60.0, seed=640000, n_workers=6):
    t0 = time.perf_counter()
    ops = generate_openings(n_pairs=n_pairs, seed=seed)
    nw = min(n_workers, len(ops))
    chunks = [ops[i::nw] for i in range(nw) if ops[i::nw]]
    tasks = [(ch, cand_mod, cand_w, opp_mod, opp_w, budget_s) for ch in chunks]
    ctx = mp.get_context("spawn")
    W = D = L = Tr = AW = AL = DW = DL = fc = fo = 0
    max_tc = max_to = 0.0
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        for res in ex.map(_fc60_worker, tasks):
            W += res[0]; D += res[1]; L += res[2]; Tr += res[3]
            AW += res[4]; AL += res[5]; DW += res[6]; DL += res[7]
            fc += res[8]; fo += res[9]
            max_tc = max(max_tc, res[10]); max_to = max(max_to, res[11])
    dec = W + D + L
    pct = ((W * 2 + D) / (2.0 * dec) * 100.0) if dec > 0 else 0.0
    elo = (-400.0 * math.log10(1.0 / max(0.01, min(0.99, pct / 100.0)) - 1.0)) if dec > 0 else 0.0
    dt = time.perf_counter() - t0
    print(
        f"  [{dec+Tr:2d}g FC {budget_s:.0f}s] {label:42s}: {W:2d}W-{D:2d}D-{L:2d}L Tr={Tr} "
        f"({pct:5.2f}%, {elo:+6.1f} Elo) | A:{AW}-{AL} D:{DW}-{DL} | peak={max_tc:.1f}s faults={fc}/{fo} | {dt:.1f}s",
        flush=True,
    )
    return {
        "games": dec + Tr, "decided": dec, "W": W, "D": D, "L": L, "Tr": Tr,
        "pct": round(pct, 2), "elo": round(elo, 1),
        "A_W": AW, "A_L": AL, "D_W": DW, "D_L": DL,
        "peak_c": round(max_tc, 2), "peak_o": round(max_to, 2),
        "faults_c": fc, "faults_o": fo, "sec": round(dt, 1),
    }


def _gen_schedule_params(gen_num):
    """Use depth 8 and a 280,000-node cap for every training generation."""
    lr_table = {
        1:  (1.5e-3, 24),
        2:  (1.0e-3, 22),
        3:  (6.0e-4, 20),
        4:  (4.0e-4, 20),
        5:  (3.0e-4, 18),
        6:  (2.2e-4, 18),
        7:  (1.8e-4, 18),
        8:  (1.5e-4, 18),
        9:  (1.2e-4, 18),
        10: (1.0e-4, 18),
        11: (9.0e-5, 18),
        12: (8.0e-5, 18),
        13: (7.0e-5, 18),
        14: (6.0e-5, 18),
        15: (5.0e-5, 18),
        16: (4.0e-5, 18),
    }
    if gen_num in lr_table:
        lr, ep = lr_table[gen_num]
        return (3200, 8, 280000, lr, ep)
    lr = max(3.0e-5, round(4.0e-5 * (0.92 ** (gen_num - 16)), 7))
    return (3200, 8, 280000, lr, 18)


def _validate_pvs_pool_arrays(pool, src_desc):
    """Validate PVS-NNUE replay arrays before dtype conversion."""
    for k in ("boards", "tacs", "forks", "q_att", "outcomes", "ply_frac", "gids"):
        if k not in pool:
            raise ValueError(f"Missing key '{k}' in {src_desc}")
    boards = pool["boards"]
    tacs = pool["tacs"]
    forks = pool["forks"]
    q_att = pool["q_att"]
    outcomes = pool["outcomes"]
    ply_frac = pool["ply_frac"]
    gids = pool["gids"]
    n = len(boards)
    if n < 1:
        raise ValueError(f"Empty pool in {src_desc}")
    if boards.ndim != 2 or boards.shape != (n, 81) or not np.issubdtype(boards.dtype, np.integer):
        raise ValueError(f"Invalid boards in {src_desc}: {boards.shape} {boards.dtype}")
    if int(np.min(boards)) < 0 or int(np.max(boards)) > 4:
        raise ValueError(f"Board cells outside {{0..4}} in {src_desc}")
    if np.any(boards[:, :40] == 4) or np.any(boards[:, 41:] == 4):
        raise ValueError(f"CASTLE(4) outside center square 40 in {src_desc}")
    if tacs.shape != (n, 32) or not np.issubdtype(tacs.dtype, np.number) or not np.all(np.isfinite(tacs)):
        raise ValueError(f"Invalid/non-finite tacs in {src_desc}")
    if forks.shape != (n,) or not np.issubdtype(forks.dtype, np.number) or not np.all(np.isfinite(forks)):
        raise ValueError(f"Invalid/non-finite forks in {src_desc}")
    if q_att.shape != (n,) or not np.issubdtype(q_att.dtype, np.number) or not np.all(np.isfinite(q_att)):
        raise ValueError(f"Invalid/non-finite q_att in {src_desc}")
    if outcomes.shape != (n,) or not np.issubdtype(outcomes.dtype, np.integer) or not np.all(np.isin(outcomes, [-1, 0, 1, 2])):
        raise ValueError(f"Invalid outcomes in {src_desc}")
    if ply_frac.shape != (n,) or not np.issubdtype(ply_frac.dtype, np.number) or not np.all(np.isfinite(ply_frac)):
        raise ValueError(f"Invalid/non-finite ply_frac in {src_desc}")
    if float(np.min(ply_frac)) < 0.0 or float(np.max(ply_frac)) > 1.0:
        raise ValueError(f"ply_frac outside [0,1] in {src_desc}")
    if gids.shape != (n,) or not np.issubdtype(gids.dtype, np.integer):
        raise ValueError(f"Invalid gids in {src_desc}")


# --- Load replay arrays and verify their provenance ---
def _load_saved_pool(pool_path, expected_meta=None):
    if not os.path.isfile(pool_path):
        raise FileNotFoundError(f"Missing saved self-play pool for resume: {pool_path}")
    with np.load(pool_path, allow_pickle=False) as d:
        if "meta_json" not in d:
            raise RuntimeError(f"Saved pool missing provenance meta_json: {pool_path}")
        meta = json.loads(str(d["meta_json"].item()))
        _validate_pool_provenance(meta, pool_path)
        if expected_meta is not None:
            for k, v in expected_meta.items():
                if meta.get(k) != v:
                    raise RuntimeError(f"Pool provenance mismatch on '{k}' in {pool_path}: got {meta.get(k)!r}, expected {v!r}")
        pool = {
            "boards": d["boards"].copy(),
            "tacs": d["tacs"].copy(),
            "forks": d["forks"].copy(),
            "q_att": d["q_att"].copy(),
            "outcomes": d["outcomes"].copy(),
            "ply_frac": d["ply_frac"].copy(),
            "gids": d["gids"].copy(),
            "stats": json.loads(str(d["stats_json"].item())),
            "meta": meta, "sampling_protocol": meta["sampling_protocol"],
            "training_provenance": meta["training_provenance"],
        }
    _validate_pvs_pool_arrays(pool, pool_path)
    prov = meta["training_provenance"]
    if (len(pool["boards"]) != sum(prov["recorded_completed_depth_hist"].values())
            or any(pool["stats"].get(k) != v for k, v in prov.items())):
        raise RuntimeError(f"Pool row/stats provenance mismatch in {pool_path}")
    return pool


# --- Run the stage workflow from command-line arguments ---
def main():
    global OUT_DIR, OUT_JSON
    ap = argparse.ArgumentParser(description="100% From-Scratch Unbiased From-Scratch Stage-1 PVS-NNUE (Depth-8/280k, sw=1.0, self-anchor early stopping)")
    ap.add_argument("--out-dir", type=str, default=OUT_DIR, help="Output directory for pools, weights, and results JSON")
    ap.add_argument("--n-workers", type=int, default=16, help="CPU worker count for self-play and 120ms Arena")
    ap.add_argument("--fc-workers", type=int, default=8, help="CPU worker count for Official 60.0s full-clock matches")
    args = ap.parse_args()
    if args.n_workers < 1 or args.fc_workers < 1:
        raise ValueError(f"Worker counts must be >= 1, got n_workers={args.n_workers}, fc_workers={args.fc_workers}")
    OUT_DIR = os.path.abspath(args.out_dir)
    OUT_JSON = os.path.join(OUT_DIR, "stage1_results.json")
    nw = int(args.n_workers)
    fc_nw = int(args.fc_workers)

    t0 = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"=== 100% FROM-SCRATCH Stage-1 PVS-NNUE (out={OUT_DIR} | nw={nw} | fc_nw={fc_nw}) ===", flush=True)

    gen0_w = os.path.join(OUT_DIR, "stage1_PVS_NNUE_weights_gen0_handcrafted.npz")
    if not os.path.isfile(gen0_w):
        write_handcrafted_gen0_npz(gen0_w)
    _validate_checkpoint_provenance(gen0_w, 0)

    max_gens = 40  # Bound the run while allowing self-anchor early stopping after four failed challenges.
    schedule = [(g, *_gen_schedule_params(g)) for g in range(1, max_gens + 1)]
    MIN_ARENA_STOP_GEN = 10
    ARENA_PROMOTE_PCT = 55.0       # >= 55.0% (+35 Elo, AlphaGo Zero threshold) promotes & resets fails!
    ARENA_MAX_FAILS = 4  # Test each generation; protected results extend the earliest stopping generation.

    pools = []
    done_gens = set()
    if os.path.isfile(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            out = _artifact_paths(json.load(f), os.path.dirname(os.path.abspath(OUT_JSON)), resolve=True)
        if out.get("protocol") != PROTOCOL_ID or out.get("selection_schema") != "internal_only_v2":
            raise RuntimeError(f"Protocol/schema mismatch on resume in {OUT_JSON}: got {out.get('protocol')!r}, expected {PROTOCOL_ID!r}")
        if out.get("sampling_protocol") != sampling_protocol(0) or out.get("training_provenance") != {"version": 2, "init_pinned_train": True, "random_ply1_override": False}:
            raise RuntimeError(f"Run sampling/training provenance mismatch in {OUT_JSON}")
        if out.get("gen0_weights_sha256") != _sha256_prefix(gen0_w):
            raise RuntimeError(f"Gen-0 SHA-256 mismatch on resume: {out.get('gen0_weights_sha256')} vs {_sha256_prefix(gen0_w)}")
        saved_rule = out.get("arena_rule", {})
        if (
            saved_rule.get("progression") != "ungated_cur_eq_cand"
            or saved_rule.get("sample_weighting") != "uniform_unbiased_1.0"
            or int(saved_rule.get("max_depth", -1)) != 8
            or int(saved_rule.get("node_cap", -1)) != 280000
            or int(saved_rule.get("inaugural_champ_gen", -1)) != 4
            or int(saved_rule.get("arena_every_n_gens", -1)) != 1
            or int(saved_rule.get("arena_games", -1)) != 100
            or not (abs(float(saved_rule.get("arena_move_ms", -1.0)) - 120.0) <= 1e-6)
            or not (abs(float(saved_rule.get("promote_pct", -1.0)) - ARENA_PROMOTE_PCT) <= 1e-6)
            or saved_rule.get("protect_band") != "[52.5, 55.0)"
            or not (abs(float(saved_rule.get("fail_lt_pct", -1.0)) - ARENA_PROTECT_MIN_PCT) <= 1e-6)
            or int(saved_rule.get("min_stop_gen", -1)) != MIN_ARENA_STOP_GEN
            or int(saved_rule.get("max_consecutive_arena_fails", -1)) != ARENA_MAX_FAILS
            or int(saved_rule.get("max_gens_ceiling", -1)) != max_gens
        ):
            raise RuntimeError(f"Saved arena_rule mismatch on resume: {saved_rule}")
        arena_champ_gen = 0
        arena_champ_w = gen0_w
        arena_fail_streak = 0
        prev_g = 0
        converged_seen = False
        for rec in out.get("generations", []):
            g = int(rec["gen"])
            if g != prev_g + 1:
                raise RuntimeError(f"Non-contiguous saved generation {g} after {prev_g} in {OUT_JSON}")
            if g > max_gens:
                raise RuntimeError(f"Saved generation Gen-{g} exceeds max_gens={max_gens}!")
            if converged_seen:
                raise RuntimeError(f"Saved generation Gen-{g} appears after convergence was already reached!")
            if int(rec.get("max_depth", -1)) != 8 or int(rec.get("node_cap", -1)) != 280000:
                raise RuntimeError(f"Saved Gen-{g} violates locked d=8/cap=280000: d={rec.get('max_depth')} cap={rec.get('node_cap')}")
            prev_g = g
            w_p = rec["weights"]
            if not os.path.isfile(w_p) or _sha256_prefix(w_p) != rec["weights_sha256"]:
                raise RuntimeError(f"SHA-256 verification failed on resume for Gen-{g}: {w_p}")
            checkpoint_meta = _validate_checkpoint_provenance(w_p, g)
            if (rec.get("sampling_protocol") != sampling_protocol(g - 1)
                    or rec.get("training_provenance") != checkpoint_meta["training_provenance"]):
                raise RuntimeError(f"Saved Gen-{g} training provenance mismatch")
            for source_pool in checkpoint_meta["training_provenance"]["pools"]:
                source_g = source_pool["gen"]
                source_w = gen0_w if source_g == 1 else out["generations"][source_g - 2]["weights"]
                ng, md, nc, _, _ = _gen_schedule_params(source_g)
                if (source_pool.get("src_weights_sha256") != _sha256_prefix(source_w)
                        or source_pool.get("n_games") != ng or source_pool.get("max_depth") != md
                        or source_pool.get("node_cap") != nc):
                    raise RuntimeError(f"Saved Gen-{g} source-pool provenance mismatch")
            if g <= 4:
                arena_champ_gen = g
                arena_champ_w = w_p
                arena_fail_streak = 0
            else:
                ar = rec.get("arena_vs_champ_100g_120ms")
                if not isinstance(ar, dict):
                    raise RuntimeError(f"Missing Arena match on Gen-{g} during resume (every-gen 100g 120ms Arena required)!")
                w_cnt, d_cnt, l_cnt, tr_cnt = int(ar["W"]), int(ar["D"]), int(ar["L"]), int(ar["Tr"])
                dec_cnt = int(ar["decided"])
                if (
                    int(ar["games"]) != 100
                    or w_cnt < 0 or d_cnt < 0 or l_cnt < 0 or tr_cnt < 0
                    or (w_cnt + d_cnt + l_cnt) != dec_cnt
                    or (dec_cnt + tr_cnt) != int(ar["games"])
                ):
                    raise RuntimeError(f"Malformed Arena record on Gen-{g} during resume: {ar}")
                exp_pct = round(((w_cnt * 2 + d_cnt) / (2.0 * dec_cnt) * 100.0), 2) if dec_cnt > 0 else 0.0
                if not (abs(float(ar["pct"]) - exp_pct) <= 0.02):
                    raise RuntimeError(f"Inconsistent Arena pct on Gen-{g}: {ar['pct']} vs expected {exp_pct}")
                if dec_cnt > 0 and float(ar["pct"]) >= ARENA_PROMOTE_PCT:
                    arena_champ_gen = g
                    arena_champ_w = w_p
                    arena_fail_streak = 0
                elif dec_cnt > 0 and float(ar["pct"]) >= ARENA_PROTECT_MIN_PCT:
                    pass  # self-anchor early stopping micro-gain protection zone [52.5%, 55.0%): retain champ, do NOT increment fails!
                else:
                    arena_fail_streak += 1
            done_gens.add(g)
            if g >= MIN_ARENA_STOP_GEN and arena_fail_streak >= ARENA_MAX_FAILS:
                converged_seen = True
        for g in sorted(done_gens)[-3:]:
            w_src = gen0_w if g == 1 else out["generations"][g - 2]["weights"]
            n_g_exp, d_exp, cap_exp, _, _ = _gen_schedule_params(g)
            exp_meta = {
                "protocol": PROTOCOL_ID,
                "gen": g,
                "src_weights_sha256": _sha256_prefix(w_src),
                "n_games": n_g_exp,
                "max_depth": d_exp,
                "node_cap": cap_exp,
                "sampling_protocol": sampling_protocol(g - 1),
                "training_provenance": out["generations"][g - 1]["training_provenance"]["pools"][-1]["training_provenance"],
            }
            pools.append(_load_saved_pool(os.path.join(OUT_DIR, f"stage1_PVS_NNUE_pool_gen{g:02d}.npz"), expected_meta=exp_meta))
        cur_w = out["generations"][-1]["weights"] if out.get("generations") else gen0_w
        print(
            f"  [RESUME VERIFIED] Loaded {len(done_gens)} saved gen(s) + {len(pools)} pool(s) | "
            f"arena_champ=Gen-{arena_champ_gen} (fails={arena_fail_streak}/{ARENA_MAX_FAILS}) | "
            f"next=Gen-{len(done_gens)+1}",
            flush=True,
        )
    else:
        out = {
            "protocol": PROTOCOL_ID,
            "sampling_protocol": sampling_protocol(0),
            "training_provenance": {"version": 2, "init_pinned_train": True, "random_ply1_override": False},
            "gen0_weights_sha256": _sha256_prefix(gen0_w),
            "arena_rule": {
                "progression": "ungated_cur_eq_cand",
                "sample_weighting": "uniform_unbiased_1.0",
                "max_depth": 8,
                "node_cap": 280000,
                "inaugural_champ_gen": 4,
                "arena_every_n_gens": 1,
                "arena_games": 100,
                "arena_move_ms": 120.0,
                "promote_pct": ARENA_PROMOTE_PCT,
                "protect_band": "[52.5, 55.0)",
                "fail_lt_pct": ARENA_PROTECT_MIN_PCT,
                "min_stop_gen": MIN_ARENA_STOP_GEN,
                "max_consecutive_arena_fails": ARENA_MAX_FAILS,
                "max_gens_ceiling": max_gens,
            },
            "selection_schema": "internal_only_v2",
            "generations": [],
            "arena_champ_gen": 0,
            "arena_champ_weights": gen0_w,
            "arena_fail_streak": 0,
        }
        _save_json_atomic(OUT_JSON, out)
        cur_w = gen0_w
        arena_champ_gen = 0
        arena_champ_w = gen0_w
        arena_fail_streak = 0

    if done_gens and max(done_gens) >= MIN_ARENA_STOP_GEN and arena_fail_streak >= ARENA_MAX_FAILS:
        print(
            f"  [CONVERGED ON RESUME] {arena_fail_streak} failed Self-Arena challenges (<{ARENA_PROTECT_MIN_PCT}%) "
            f"vs Arena Champion Gen-{arena_champ_gen}!",
            flush=True,
        )
    else:
        for gen_num, n_games, max_depth, node_cap, lr_nn, epochs in schedule:
            if gen_num in done_gens:
                continue

            print(
                f"\n--- Stage-1 PVS-NNUE UNGATED-ARENA Gen {gen_num}/{max_gens} | d={max_depth} cap={node_cap:,} "
                f"| from={os.path.basename(cur_w)} | champ=G{arena_champ_gen} (fails={arena_fail_streak}/{ARENA_MAX_FAILS}) ---",
                flush=True,
            )
            pool = generate_clean_selfplay(gen_num, cur_w, n_games=n_games, max_depth=max_depth, node_cap=node_cap, n_workers=nw, source_gen=gen_num - 1)
            pool_meta = {
                "protocol": PROTOCOL_ID,
                "gen": gen_num,
                "src_weights_sha256": _sha256_prefix(cur_w),
                "n_games": n_games,
                "max_depth": max_depth,
                "node_cap": node_cap,
                "sampling_protocol": pool["sampling_protocol"],
                "training_provenance": pool["training_provenance"],
            }
            _validate_pool_provenance(pool_meta, "new self-play pool")
            pool["meta"] = pool_meta
            pool_path = os.path.join(OUT_DIR, f"stage1_PVS_NNUE_pool_gen{gen_num:02d}.npz")
            _save_npz_atomic(
                pool_path,
                boards=pool["boards"], tacs=pool["tacs"], forks=pool["forks"],
                q_att=pool["q_att"], outcomes=pool["outcomes"], ply_frac=pool["ply_frac"],
                gids=pool["gids"], stats_json=np.array(json.dumps(pool["stats"])),
                meta_json=np.array(json.dumps(pool_meta)),
            )
            pools.append(pool)
            if len(pools) > 3:
                pools.pop(0)

            cand_w = os.path.join(OUT_DIR, f"stage1_PVS_NNUE_weights_gen{gen_num:02d}.npz")
            warm = None if gen_num == 1 else cur_w
            tr_info = train_clean_king2(gen_num, pools, warm_path=warm, out_npz=cand_w, lr_nn=lr_nn, epochs=epochs)

            # --- Self-anchor selection: initialize at generation 4, then test each generation ---
            arena_res = None
            arena_promoted = False
            if gen_num <= 4:
                arena_champ_gen = gen_num
                arena_champ_w = cand_w
                arena_fail_streak = 0
                arena_promoted = (gen_num == 4)
            else:
                arena_res = run_parallel_blitz(
                    f"SELF-ARENA 100g: G{gen_num} vs Champ_G{arena_champ_gen}",
                    "pvs_engine", cand_w, "pvs_engine", arena_champ_w,
                    n_pairs=50, move_ms=120.0, seed=590000 + gen_num * 100, n_workers=nw,
                )
                if arena_res["decided"] > 0 and arena_res["pct"] >= ARENA_PROMOTE_PCT:
                    arena_champ_gen = gen_num
                    arena_champ_w = cand_w
                    arena_fail_streak = 0
                    arena_promoted = True
                    print(f"  [NEW ARENA CHAMPION] Gen-{gen_num} promoted ({arena_res['pct']:.2f}% >= {ARENA_PROMOTE_PCT}%)!", flush=True)
                elif arena_res["decided"] > 0 and arena_res["pct"] >= ARENA_PROTECT_MIN_PCT:
                    print(
                        f"  [ARENA PROTECTED] Gen-{gen_num} micro-gain ({arena_res['pct']:.2f}% in [{ARENA_PROTECT_MIN_PCT}, {ARENA_PROMOTE_PCT})) -> "
                        f"retain Champ Gen-{arena_champ_gen}, fail_streak unchanged ({arena_fail_streak}/{ARENA_MAX_FAILS})",
                        flush=True,
                    )
                else:
                    arena_fail_streak += 1
                    print(
                        f"  [ARENA FAILED] Champ Gen-{arena_champ_gen} holds vs Gen-{gen_num} ({arena_res['pct']:.2f}% < {ARENA_PROTECT_MIN_PCT}%) | "
                        f"fail_streak={arena_fail_streak}/{ARENA_MAX_FAILS}",
                        flush=True,
                    )

            # Strictly ungated progression (never roll back cur_w!)
            cur_w = cand_w
            rec_out = {
                "gen": gen_num, "max_depth": max_depth, "node_cap": node_cap,
                "selfplay_stats": pool["stats"], "new_pos": int(len(pool["boards"])),
                "sampling_protocol": tr_info["sampling_protocol"],
                "training_provenance": tr_info["training_provenance"],
                "train": tr_info, "weights": cand_w, "weights_sha256": _sha256_prefix(cand_w),
                "arena_vs_champ_100g_120ms": arena_res, "arena_promoted": arena_promoted,
                "arena_champ_gen_after": arena_champ_gen, "arena_fail_streak_after": arena_fail_streak,
            }
            out["generations"].append(rec_out)
            out["arena_champ_gen"] = arena_champ_gen
            out["arena_champ_weights"] = arena_champ_w
            out["arena_fail_streak"] = arena_fail_streak
            _save_json_atomic(OUT_JSON, out)

            if gen_num >= MIN_ARENA_STOP_GEN and arena_fail_streak >= ARENA_MAX_FAILS:
                print(
                    f"  [CONVERGED BY SELF-ARENA] {arena_fail_streak} failed Arena challenges (<{ARENA_PROTECT_MIN_PCT}%) "
                    f"vs Champion Gen-{arena_champ_gen} -> running Official 60.0s 5-finalist Round-Robin Final!",
                    flush=True,
                )
                break

    # Internal Official 60.0s 5-finalist round-robin.
    finalists = _select_finalists(out.get("generations", []), arena_champ_gen, "gen",
                                   baseline_record={"gen": 0, "weights": gen0_w})

    sel_gen, sel_w = arena_champ_gen, arena_champ_w
    if len(finalists) >= 2:
        print(f"\n=== OFFICIAL 60.0s FULL-CLOCK FINAL ({len(finalists)} FINALISTS): {[int(r['gen']) for r in finalists]} ===", flush=True)
        rr_points = {int(r["gen"]): 0.0 for r in finalists}
        rr_decided = {int(r["gen"]): 0 for r in finalists}
        rr_matches = []
        pair_idx = 0
        for i in range(len(finalists)):
            for j in range(i + 1, len(finalists)):
                ga, wa = int(finalists[i]["gen"]), finalists[i]["weights"]
                gb, wb = int(finalists[j]["gen"]), finalists[j]["weights"]
                res_ij = run_parallel_official_fc(
                    f"60s FINAL RR: G{ga} vs G{gb}",
                    "pvs_engine", wa, "pvs_engine", wb,
                    n_pairs=6, budget_s=60.0, seed=640000 + pair_idx * 1000, n_workers=min(fc_nw, 6),
                )
                pair_idx += 1
                rr_matches.append({"gen_a": ga, "gen_b": gb, "res": res_ij})
                rr_points[ga] += res_ij["W"] + 0.5 * res_ij["D"]
                rr_points[gb] += res_ij["L"] + 0.5 * res_ij["D"]
                rr_decided[ga] += res_ij["decided"]
                rr_decided[gb] += res_ij["decided"]
        rr_table = [
            {
                "gen": int(r["gen"]),
                "weights": r["weights"],
                "pts": rr_points[int(r["gen"])],
                "decided": rr_decided[int(r["gen"])],
                "pct": round(100.0 * rr_points[int(r["gen"])] / rr_decided[int(r["gen"])], 2) if rr_decided[int(r["gen"])] > 0 else 0.0,
            }
            for r in finalists
        ]
        rr_table.sort(key=lambda x: (x["pct"], x["pts"], 1 if x["gen"] == arena_champ_gen else 0, x["gen"]), reverse=True)
        out["final_official_60s_round_robin"] = {"finalists": finalists, "standings": rr_table, "matches": rr_matches}
        if rr_table[0]["decided"] > 0:
            sel_gen, sel_w = int(rr_table[0]["gen"]), rr_table[0]["weights"]
        print(f"  [60s FINAL WINNER] Gen-{sel_gen} ({rr_table[0]['pct']:.2f}%, {rr_table[0]['pts']:.1f}/{rr_table[0]['decided']})", flush=True)
    out["selected_gen"] = sel_gen
    out["selected_weights"] = sel_w
    _save_json_atomic(OUT_JSON, out)

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    _save_json_atomic(OUT_JSON, out)
    print(f"\n=== Stage-1 PVS-NNUE FROM SCRATCH COMPLETE in {out['elapsed_sec']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
