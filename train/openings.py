"""Sample balanced starting positions for Stage 1 self-play and Stage 2 distillation.
Combine D4-unique opening prefixes with depth-2 score filtering and family quotas."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
TABLUT_DIR = next((p for p in (HERE, HERE.parent, HERE.parent.parent)
                   if (p / "Tablut.py").is_file()), None)
if TABLUT_DIR is None:
    raise FileNotFoundError("Place official Tablut.py beside train/ or in its parent directory")
sys.path.insert(0, str(TABLUT_DIR))
sys.path.insert(0, str(HERE))
import hashlib
import json
import math
import time
from typing import NamedTuple
from types import SimpleNamespace

import numpy as np

import pvs_engine as pvs_clean
from encoding import D4_SQ_INV

UHO_SAMPLER_VERSION = "uho_zero_collision_v2"
CAT_STD_INIT = 0
CAT_PREFIX_1PLY = 1
CAT_PREFIX_2PLY = 2
CAT_UHO_3PLY = 3
CAT_UHO_4PLY = 4


# --- Store an opening position, its history and sampling category ---
class Opening(NamedTuple):
    gid: int
    open_cat: int
    move_seq: tuple


def _canon_d4_key(arr_i8, is_att):
    """Canonical D4-equivalence key for (board, side_to_move)."""
    b_u8 = arr_i8.astype(np.uint8, copy=False)
    best_b = min(b_u8[D4_SQ_INV[s]].tobytes() for s in range(8))
    return best_b + bytes((1 if is_att else 0,))


def _eval_depth2_attacker_cp(bot, board_81, is_att, hist_list):
    """Completed Depth-2 attacker-perspective evaluation using same teacher snapshot & rep=0 convention.
    Returns (ok_completed, sc_att_float).
    """
    n_h = min(len(hist_list), pvs_clean.MAX_HIST)
    for hi in range(n_h):
        bot.s_u64[pvs_clean.O64_HIST + hi] = hist_list[len(hist_list) - n_h + hi]
    bot.s_i32[pvs_clean.O32_HIST_TBL : pvs_clean.O32_HIST_TBL + 2 * 6561] = 0
    bot.s_i16[pvs_clean.O16_KILLERS : pvs_clean.O16_KILLERS + pvs_clean.MAX_PLY * 2] = -1
    bot.s_i8[:81] = board_81
    mv_t, sc_t, _, ab = pvs_clean.search_root_packed(
        2, -pvs_clean.INF, pvs_clean.INF, is_att, 0, n_h, bot.use_nnue, 50000, 0.0,
        bot.s_i8, bot.s_i16, bot.s_i32, bot.s_u64, bot.s_f32, bot.w_f32,
    )
    if ab != 0 or int(mv_t) < 0:
        return False, 0.0
    sc_att = float(sc_t) if is_att else -float(sc_t)
    return True, sc_att


def _replay_opening_seq(bot, move_seq):
    """Replay opening move_seq from INIT_ARR; return (ok, board_81, is_att, hist_list)."""
    bot.s_i8[:81] = pvs_clean.INIT_ARR
    h0, h1, ksq, na, nd = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
    h0, h1 = np.uint64(h0), np.uint64(h1)
    hist = [np.uint64(h0)]
    hist_set = {int(h0)}
    is_att = True
    for mv in move_seq:
        _, nh0, nh1, nksq, natt, ndef = pvs_clean.apply_move_packed(
            int(mv), 0, h0, h1, ksq, na, nd, False, bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32
        )
        if nksq == -1 or pvs_clean.IS_EDGE[nksq] == 1 or natt < 2:
            return False, None, False, None
        h0, h1, ksq, na, nd = np.uint64(nh0), np.uint64(nh1), nksq, natt, ndef
        is_att = not is_att
        ch = h0 if is_att else h1
        if int(ch) in hist_set:
            return False, None, False, None
        hist.append(ch)
        hist_set.add(int(ch))
    if not pvs_clean.has_any_legal_move_packed(ksq, is_att, bot.s_i32):
        return False, None, False, None
    return True, bot.s_i8[:81].copy(), is_att, hist


def _build_schedule(total_games, bot, seed_base, uho_window_cp, ply3_frac, include_prefix, eval_fn, ref_ply3_att_cp, ref_ply4_att_cp):
    """Build deterministic pre-dispatch schedule of `total_games` D4-unique starting positions.

    Returns (schedule_list, sched_stats) where each entry is (gid, open_cat, move_seq_tuple).
    """
    t_sched0 = time.perf_counter()
    rng = np.random.default_rng(int(seed_base) + 77777)
    seen_keys = set()

    # 1. Ply-0 (INIT)
    arr0 = pvs_clean.INIT_ARR.copy()
    k0 = _canon_d4_key(arr0, True)
    seen_keys.add(k0)
    ply0_item = (CAT_STD_INIT, ())

    # 2. Exhaustive Ply-1 (10 D4-unique families, Defender to move next)
    bot.s_i8[:81] = arr0
    h0, h1, ksq, na, nd = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
    nm1 = pvs_clean.generate_moves_packed(ksq, True, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
    mvs1 = [int(bot.s_i16[pvs_clean.O16_MOVES + i]) for i in range(nm1)]
    ply1_items = []  # list of (fam_id, board_81, hist, move_seq)
    for mv1 in mvs1:
        ok, b1, att1, hist1 = _replay_opening_seq(bot, (mv1,))
        if not ok:
            continue
        k1 = _canon_d4_key(b1, att1)
        if k1 not in seen_keys:
            seen_keys.add(k1)
            ply1_items.append((len(ply1_items), b1, hist1, (mv1,)))

    if len(ply1_items) != 10:
        raise RuntimeError(f"Expected 10 first-move families, got {len(ply1_items)}")
    if include_prefix and total_games <= 1:
        sched = [(0, ply0_item[0], ply0_item[1])]
        return sched, {
            "total_games": 1, "n_std": 1, "n_ply1": 0, "n_ply2": 0, "n_ply3_uho": 0, "n_ply4_uho": 0,
            "uho_window_cp": float(uho_window_cp), "ref_ply3_att_cp": None, "ref_ply4_att_cp": None,
            "elapsed_sec": round(time.perf_counter() - t_sched0, 2),
        }

    if include_prefix and total_games <= 1 + len(ply1_items):
        raw_items = [ply0_item] + [(CAT_PREFIX_1PLY, it[3]) for it in ply1_items[: total_games - 1]]
        sched = [(gid, cat, seq) for gid, (cat, seq) in enumerate(raw_items)]
        return sched, {
            "total_games": len(sched), "n_std": 1, "n_ply1": len(sched) - 1, "n_ply2": 0,
            "n_ply3_uho": 0, "n_ply4_uho": 0, "uho_window_cp": float(uho_window_cp),
            "ref_ply3_att_cp": None, "ref_ply4_att_cp": None,
            "elapsed_sec": round(time.perf_counter() - t_sched0, 2),
        }

    # 3. Exhaustive Ply-2 (550 D4-unique boards, Attacker to move next)
    ply2_by_fam = [[] for _ in range(len(ply1_items))]
    ply2_all = []
    for fam_id, b1, hist1, seq1 in ply1_items:
        bot.s_i8[:81] = b1
        _, _, ksq1, _, _ = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
        nm2 = pvs_clean.generate_moves_packed(ksq1, False, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
        mvs2 = [int(bot.s_i16[pvs_clean.O16_MOVES + i]) for i in range(nm2)]
        for mv2 in mvs2:
            seq2 = (seq1[0], mv2)
            ok, b2, att2, hist2 = _replay_opening_seq(bot, seq2)
            if not ok:
                continue
            k2 = _canon_d4_key(b2, att2)
            if k2 not in seen_keys:
                seen_keys.add(k2)
                rec2 = (fam_id, b2, hist2, seq2)
                ply2_by_fam[fam_id].append(rec2)
                ply2_all.append(rec2)

    n_prefix_full = 1 + len(ply1_items) + len(ply2_all)
    if len(ply1_items) != 10 or len(ply2_all) != 550:
        raise RuntimeError(f"Exhaustive prefix changed: ply1={len(ply1_items)}, ply2={len(ply2_all)}")
    if include_prefix and total_games <= n_prefix_full:
        need2 = total_games - 1 - len(ply1_items)
        idx2 = rng.permutation(len(ply2_all))[:need2]
        raw_items = [ply0_item] + [(CAT_PREFIX_1PLY, it[3]) for it in ply1_items]
        for ii in idx2:
            raw_items.append((CAT_PREFIX_2PLY, ply2_all[int(ii)][3]))
        sched = [(gid, cat, seq) for gid, (cat, seq) in enumerate(raw_items)]
        return sched, {
            "total_games": len(sched), "n_std": 1, "n_ply1": len(ply1_items), "n_ply2": int(need2),
            "n_ply3_uho": 0, "n_ply4_uho": 0, "uho_window_cp": float(uho_window_cp),
            "ref_ply3_att_cp": None, "ref_ply4_att_cp": None,
            "elapsed_sec": round(time.perf_counter() - t_sched0, 2),
        }

    # 4. Remaining (N - 561) split 25% D4-unique ply-3 UHO + 75% D4-unique ply-4 UHO
    n_rem = total_games - (n_prefix_full if include_prefix else 0)
    n3_req = int(n_rem * ply3_frac)
    n4_req = n_rem - n3_req
    n_fams = len(ply1_items)

    # --- Divide opening samples among the opening families ---
    def _family_quotas(total_q):
        base_q, extra_q = divmod(total_q, n_fams)
        return [base_q + (1 if f < extra_q else 0) for f in range(n_fams)]

    # 4a. Ply-3 UHO (Defender to move next): draw balanced D4-unique candidates per family, score D2, filter |sc - ref_3| <= uho_window_cp
    q3_fams = _family_quotas(n3_req)
    ply3_cands_by_fam = [[] for _ in range(n_fams)]
    ply3_d2_scores = []
    ply3_attempts = 0
    if n3_req > 0:
        for fam_id in range(n_fams):
            p2_list = ply2_by_fam[fam_id]
            if not p2_list:
                continue
            target_cands = max(q3_fams[fam_id] * 4, 80)
            p2_order = rng.permutation(len(p2_list))
            fam_seen_local = 0
            for p2_idx in p2_order:
                if fam_seen_local >= target_cands:
                    break
                _, b2, _, seq2 = p2_list[int(p2_idx)]
                bot.s_i8[:81] = b2
                _, _, ksq2, _, _ = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
                nm3 = pvs_clean.generate_moves_packed(ksq2, True, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
                mvs3 = [int(bot.s_i16[pvs_clean.O16_MOVES + i]) for i in range(nm3)]
                m3_perm = rng.permutation(len(mvs3))
                for mi in m3_perm:
                    if fam_seen_local >= target_cands:
                        break
                    ply3_attempts += 1
                    seq3 = (seq2[0], seq2[1], mvs3[int(mi)])
                    ok, b3, att3, hist3 = _replay_opening_seq(bot, seq3)
                    if not ok:
                        continue
                    k3 = _canon_d4_key(b3, att3)
                    if k3 in seen_keys:
                        continue
                    ok_d2, sc_att = eval_fn(b3, att3, hist3)
                    if not ok_d2:
                        continue
                    seen_keys.add(k3)
                    ply3_cands_by_fam[fam_id].append((sc_att, seq3))
                    ply3_d2_scores.append(sc_att)
                    fam_seen_local += 1

    ref_3 = ref_ply3_att_cp if ref_ply3_att_cp is not None else (float(np.median(ply3_d2_scores)) if ply3_d2_scores else 0.0)
    ply3_by_fam = [[] for _ in range(n_fams)]
    ply3_leftover_in_win = []
    for fam_id in range(n_fams):
        in_win = [seq for sc, seq in ply3_cands_by_fam[fam_id] if abs(sc - ref_3) <= uho_window_cp]
        take = min(q3_fams[fam_id], len(in_win))
        ply3_by_fam[fam_id].extend(in_win[:take])
        ply3_leftover_in_win.extend(in_win[take:])

    # Strict IN-WINDOW bounded refill (NEVER admit outside-window ply-3 candidates!)
    if n3_req > 0:
        for fam_id in range(n_fams):
            if len(ply3_by_fam[fam_id]) >= q3_fams[fam_id]:
                continue
            p2_list = ply2_by_fam[fam_id]
            if not p2_list:
                continue
            p2_order = rng.permutation(len(p2_list))
            max_refill_att = max(1000, (q3_fams[fam_id] - len(ply3_by_fam[fam_id])) * 40)
            att_r = 0
            for p2_idx in p2_order:
                if len(ply3_by_fam[fam_id]) >= q3_fams[fam_id] or att_r >= max_refill_att:
                    break
                _, b2, _, seq2 = p2_list[int(p2_idx)]
                bot.s_i8[:81] = b2
                _, _, ksq2, _, _ = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
                nm3 = pvs_clean.generate_moves_packed(ksq2, True, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
                mvs3 = [int(bot.s_i16[pvs_clean.O16_MOVES + i]) for i in range(nm3)]
                for mi in rng.permutation(len(mvs3)):
                    if len(ply3_by_fam[fam_id]) >= q3_fams[fam_id] or att_r >= max_refill_att:
                        break
                    att_r += 1
                    ply3_attempts += 1
                    seq3 = (seq2[0], seq2[1], mvs3[int(mi)])
                    ok, b3, att3, hist3 = _replay_opening_seq(bot, seq3)
                    if not ok:
                        continue
                    k3 = _canon_d4_key(b3, att3)
                    if k3 in seen_keys:
                        continue
                    ok_d2, sc_att = eval_fn(b3, att3, hist3)
                    if not ok_d2:
                        continue
                    seen_keys.add(k3)
                    if abs(sc_att - ref_3) <= uho_window_cp:
                        ply3_by_fam[fam_id].append(seq3)

    ply3_accepted = []
    for fam_id in range(n_fams):
        ply3_accepted.extend(ply3_by_fam[fam_id])
    if len(ply3_accepted) < n3_req and ply3_leftover_in_win:
        need = n3_req - len(ply3_accepted)
        perm_l = rng.permutation(len(ply3_leftover_in_win))[:need]
        for ii in perm_l:
            ply3_accepted.append(ply3_leftover_in_win[int(ii)])
    # Final bounded cross-family IN-WINDOW refill if any small family exhausted its ply-3 universe
    if len(ply3_accepted) < n3_req:
        max_cf_att = max(2000, (n3_req - len(ply3_accepted)) * 40)
        cf_att = 0
        for p2_idx in rng.permutation(len(ply2_all)):
            if len(ply3_accepted) >= n3_req or cf_att >= max_cf_att:
                break
            _, b2, _, seq2 = ply2_all[int(p2_idx)]
            bot.s_i8[:81] = b2
            _, _, ksq2, _, _ = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
            nm3 = pvs_clean.generate_moves_packed(ksq2, True, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
            mvs3 = [int(bot.s_i16[pvs_clean.O16_MOVES + i]) for i in range(nm3)]
            for mi in rng.permutation(len(mvs3)):
                if len(ply3_accepted) >= n3_req or cf_att >= max_cf_att:
                    break
                cf_att += 1
                ply3_attempts += 1
                seq3 = (seq2[0], seq2[1], mvs3[int(mi)])
                ok, b3, att3, hist3 = _replay_opening_seq(bot, seq3)
                if not ok:
                    continue
                k3 = _canon_d4_key(b3, att3)
                if k3 in seen_keys:
                    continue
                ok_d2, sc_att = eval_fn(b3, att3, hist3)
                if not ok_d2:
                    continue
                seen_keys.add(k3)
                if abs(sc_att - ref_3) <= uho_window_cp:
                    ply3_accepted.append(seq3)
    ply3_fallback_out_win = 0
    if len(ply3_accepted) != n3_req:
        raise RuntimeError(
            f"Unable to satisfy strict in-window ply-3 UHO quota (|sc - {ref_3:.1f}| <= {uho_window_cp}): "
            f"got {len(ply3_accepted)} / {n3_req} (attempts={ply3_attempts})"
        )

    # 4b. Ply-4 UHO (Attacker to move next): calibrate ref_4 on balanced sample, then fill exact family quotas within |sc - ref_4| <= uho_window_cp
    q4_fams = _family_quotas(n4_req)
    ply4_accepted = []
    ply4_attempts = 0
    ply4_in_win_evals = 0
    ply4_total_evals = 0
    ref_4 = None
    if n4_req > 0:
        # Step 1: Calibration sample across all 10 families to establish exact same-depth same-ply ref_4
        calib_target = min(max(600, n4_req // 4), 2500)
        calib_cands = []  # (fam_id, sc_att, seq4)
        calib_max_att = calib_target * 20
        c_att_cnt = 0
        fam_cursor = 0
        while len(calib_cands) < calib_target and c_att_cnt < calib_max_att:
            c_att_cnt += 1
            ply4_attempts += 1
            fam_id = fam_cursor % n_fams
            fam_cursor += 1
            p2_list = ply2_by_fam[fam_id]
            if not p2_list:
                continue
            _, b2, _, seq2 = p2_list[int(rng.integers(0, len(p2_list)))]
            bot.s_i8[:81] = b2
            _, _, ksq2, _, _ = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
            nm3 = pvs_clean.generate_moves_packed(ksq2, True, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
            if nm3 == 0:
                continue
            mv3 = int(bot.s_i16[pvs_clean.O16_MOVES + int(rng.integers(0, nm3))])
            ok3, b3, att3, _ = _replay_opening_seq(bot, (seq2[0], seq2[1], mv3))
            if not ok3:
                continue
            bot.s_i8[:81] = b3
            _, _, ksq3, _, _ = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
            nm4 = pvs_clean.generate_moves_packed(ksq3, False, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
            if nm4 == 0:
                continue
            mv4 = int(bot.s_i16[pvs_clean.O16_MOVES + int(rng.integers(0, nm4))])
            seq4 = (seq2[0], seq2[1], mv3, mv4)
            ok4, b4, att4, hist4 = _replay_opening_seq(bot, seq4)
            if not ok4:
                continue
            k4 = _canon_d4_key(b4, att4)
            if k4 in seen_keys:
                continue
            ok_d2, sc_att = eval_fn(b4, att4, hist4)
            if not ok_d2:
                continue
            seen_keys.add(k4)
            ply4_total_evals += 1
            calib_cands.append((fam_id, sc_att, seq4))

        if not calib_cands:
            raise RuntimeError(f"Ply-4 UHO calibration produced 0 candidates in {c_att_cnt} attempts!")
        ref_4 = ref_ply4_att_cp if ref_ply4_att_cp is not None else float(np.median([x[1] for x in calib_cands]))

        # Seed family buckets from calibration candidates that fall within uho_window_cp
        ply4_by_fam = [[] for _ in range(n_fams)]
        ply4_extra_in_win = []
        for fam_id, sc_att, seq4 in calib_cands:
            if abs(sc_att - ref_4) <= uho_window_cp:
                ply4_in_win_evals += 1
                if len(ply4_by_fam[fam_id]) < q4_fams[fam_id]:
                    ply4_by_fam[fam_id].append(seq4)
                else:
                    ply4_extra_in_win.append(seq4)

        # Step 2: Bounded refill for each family up to its exact quota
        for fam_id in range(n_fams):
            p2_list = ply2_by_fam[fam_id]
            if not p2_list:
                continue
            need_f = q4_fams[fam_id] - len(ply4_by_fam[fam_id])
            max_att_f = max(500, need_f * 25)
            att_f = 0
            while len(ply4_by_fam[fam_id]) < q4_fams[fam_id] and att_f < max_att_f:
                att_f += 1
                ply4_attempts += 1
                _, b2, _, seq2 = p2_list[int(rng.integers(0, len(p2_list)))]
                bot.s_i8[:81] = b2
                _, _, ksq2, _, _ = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
                nm3 = pvs_clean.generate_moves_packed(ksq2, True, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
                if nm3 == 0:
                    continue
                mv3 = int(bot.s_i16[pvs_clean.O16_MOVES + int(rng.integers(0, nm3))])
                ok3, b3, _, _ = _replay_opening_seq(bot, (seq2[0], seq2[1], mv3))
                if not ok3:
                    continue
                bot.s_i8[:81] = b3
                _, _, ksq3, _, _ = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
                nm4 = pvs_clean.generate_moves_packed(ksq3, False, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
                if nm4 == 0:
                    continue
                mv4 = int(bot.s_i16[pvs_clean.O16_MOVES + int(rng.integers(0, nm4))])
                seq4 = (seq2[0], seq2[1], mv3, mv4)
                ok4, b4, att4, hist4 = _replay_opening_seq(bot, seq4)
                if not ok4:
                    continue
                k4 = _canon_d4_key(b4, att4)
                if k4 in seen_keys:
                    continue
                ok_d2, sc_att = eval_fn(b4, att4, hist4)
                if not ok_d2:
                    continue
                seen_keys.add(k4)
                ply4_total_evals += 1
                if abs(sc_att - ref_4) <= uho_window_cp:
                    ply4_in_win_evals += 1
                    ply4_by_fam[fam_id].append(seq4)

        for fam_id in range(n_fams):
            ply4_accepted.extend(ply4_by_fam[fam_id])
        if len(ply4_accepted) < n4_req and ply4_extra_in_win:
            need_ex = n4_req - len(ply4_accepted)
            ply4_accepted.extend(ply4_extra_in_win[:need_ex])
        if len(ply4_accepted) != n4_req:
            raise RuntimeError(
                f"Unable to fill ply-4 UHO quota: got {len(ply4_accepted)} / {n4_req} "
                f"(evals={ply4_total_evals}, in_win={ply4_in_win_evals}, attempts={ply4_attempts}, ref_4={ref_4:.1f})"
            )

    raw_items = []
    if include_prefix:
        raw_items = [ply0_item]
        raw_items.extend((CAT_PREFIX_1PLY, it[3]) for it in ply1_items)
        raw_items.extend((CAT_PREFIX_2PLY, it[3]) for it in ply2_all)
    raw_items.extend((CAT_UHO_3PLY, seq) for seq in ply3_accepted)
    raw_items.extend((CAT_UHO_4PLY, seq) for seq in ply4_accepted)
    if len(raw_items) != total_games:
        raise RuntimeError(f"Opening schedule length mismatch: {len(raw_items)} != {total_games}")

    sched = [(gid, cat, seq) for gid, (cat, seq) in enumerate(raw_items)]
    stats = {
        "total_games": total_games,
        "n_std": 1,
        "n_ply1": len(ply1_items),
        "n_ply2": len(ply2_all),
        "n_prefix_block": n_prefix_full,
        "n_ply3_uho": len(ply3_accepted),
        "n_ply4_uho": len(ply4_accepted),
        "n_uho_block": len(ply3_accepted) + len(ply4_accepted),
        "uho_window_cp": float(uho_window_cp),
        "ref_ply3_att_cp": float(ref_3) if n3_req > 0 else None,
        "ref_ply4_att_cp": float(ref_4) if ref_4 is not None else None,
        "ply3_attempts": int(ply3_attempts),
        "ply3_fallback_out_win": int(ply3_fallback_out_win),
        "ply4_attempts": int(ply4_attempts),
        "ply4_evals": int(ply4_total_evals),
        "ply4_in_win_rate": round(ply4_in_win_evals / max(1, ply4_total_evals), 4) if n4_req > 0 else None,
        "elapsed_sec": round(time.perf_counter() - t_sched0, 2),
    }
    return sched, stats


def build_opening_schedule(n_games, seed, window_cp=300.0, ply3_frac=0.25,
                           eval_fn=None, include_prefix=True, *, bot=None,
                           ref_ply3_att_cp=None, ref_ply4_att_cp=None):
    """Return (list[Opening], telemetry), deterministic for fixed engine/weights/seed.

    bot supplies engine buffers and weights (defaults to zero-weight rules buffers).
    eval_fn(board_81, is_att, history) -> (completed, attacker_cp) may override
    the completed-depth-2 evaluator. References default to same-ply sample medians.
    Small runs slice the prefix; include_prefix=False requests only UHO leaves.
    """
    if isinstance(n_games, bool) or int(n_games) != n_games or n_games <= 0:
        raise ValueError("n_games must be a positive integer")
    if isinstance(seed, bool) or int(seed) != seed or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not math.isfinite(window_cp) or window_cp <= 0:
        raise ValueError("window_cp must be finite and positive")
    if not math.isfinite(ply3_frac) or not 0 <= ply3_frac <= 1:
        raise ValueError("ply3_frac must be in [0, 1]")
    for ref in (ref_ply3_att_cp, ref_ply4_att_cp):
        if ref is not None and not math.isfinite(ref):
            raise ValueError("references must be finite")
    if bot is None:
        # Standalone scratch state without historical weights.
        bot = SimpleNamespace(
            s_i8=np.zeros(pvs_clean.O8_TOTAL, dtype=np.int8),
            s_i16=np.zeros(pvs_clean.O16_TOTAL, dtype=np.int16),
            s_i32=np.zeros(pvs_clean.O32_TOTAL, dtype=np.int32),
            s_u64=np.zeros(pvs_clean.O64_TOTAL, dtype=np.uint64),
            s_f32=np.zeros(pvs_clean.OF32_TOTAL, dtype=np.float32),
            w_f32=np.zeros(pvs_clean.OW_TOTAL, dtype=np.float32),
            use_nnue=False,
        )
    evaluator = eval_fn if eval_fn is not None else lambda b, a, h: _eval_depth2_attacker_cp(bot, b, a, h)
    scores = {}

    # --- Evaluate an opening while tracking completed searches ---
    def checked_eval(board, is_att, hist):
        ok, score = evaluator(board, is_att, hist)
        if ok:
            score = float(score)
            if not math.isfinite(score):
                raise ValueError("Completed UHO evaluation returned a non-finite score")
            scores[_canon_d4_key(board, is_att)] = score
        return bool(ok), score

    sched, stats = _build_schedule(int(n_games), bot, int(seed), float(window_cp),
                                   float(ply3_frac), include_prefix, checked_eval,
                                   ref_ply3_att_cp, ref_ply4_att_cp)
    schedule = [Opening(*item) for item in sched]
    keys = set()
    families = {}
    family_keys = {}
    # Recover canonical first-move family identities independently of which prefix
    # entries are included in this schedule (including UHO-only and sliced runs).
    bot.s_i8[:81] = pvs_clean.INIT_ARR
    _, _, ksq, _, _ = pvs_clean.init_bb_packed(bot.s_i8, bot.s_i32, bot.s_f32, bot.w_f32)
    nm = pvs_clean.generate_moves_packed(ksq, True, pvs_clean.O16_MOVES, bot.s_i32, bot.s_i16)
    first_moves = bot.s_i16[pvs_clean.O16_MOVES:pvs_clean.O16_MOVES + nm].copy()
    for mv in first_moves:
        ok, board, att, _ = _replay_opening_seq(bot, (int(mv),))
        if ok:
            key = _canon_d4_key(board, att)
            if key not in family_keys:
                family_keys[key] = len(family_keys)
            families[int(mv)] = family_keys[key]
    family_counts = {str(i): {"prefix": 0, "ply3": 0, "ply4": 0, "total": 0} for i in range(10)}
    counts = [0] * 5
    max_delta = {3: 0.0, 4: 0.0}
    for item in schedule:
        ok, board, att, _ = _replay_opening_seq(bot, item.move_seq)
        if not ok:
            raise RuntimeError(f"Invalid scheduled opening: {item}")
        key = _canon_d4_key(board, att)
        if key in keys:
            raise RuntimeError("D4 opening collision in emitted schedule")
        keys.add(key)
        counts[item.open_cat] += 1
        if item.move_seq:
            fc = family_counts[str(families[item.move_seq[0]])]
            fc["prefix" if item.open_cat < 3 else f"ply{item.open_cat}"] += 1
            fc["total"] += 1
        if item.open_cat >= 3:
            ref = stats[f"ref_ply{item.open_cat}_att_cp"]
            delta = abs(scores[key] - ref)
            if delta > window_cp:
                raise RuntimeError(f"Out-of-window scheduled opening: delta={delta}, window={window_cp}")
            max_delta[item.open_cat] = max(max_delta[item.open_cat], delta)
    prefix_count = sum(counts[:3])
    stats.update({
        "uho_sampler_version": UHO_SAMPLER_VERSION,
        "seed": int(seed), "include_prefix": bool(include_prefix), "ply3_frac": float(ply3_frac),
        "prefix_count": prefix_count, "n_prefix_block": prefix_count,
        "n_std": counts[0], "n_ply1": counts[1], "n_ply2": counts[2],
        "uho_ply3_count": counts[3], "n_ply3_uho": counts[3],
        "uho_ply4_count": counts[4], "n_ply4_uho": counts[4],
        "n_uho_block": counts[3] + counts[4],
        "window_cp": float(window_cp), "out_of_window_fallbacks": 0,
        "unique_open_states": len(keys), "family_counts": family_counts,
        "max_ply3_delta_cp": max_delta[3], "max_ply4_delta_cp": max_delta[4],
        "schedule_sha256": hashlib.sha256(json.dumps(schedule, separators=(",", ":")).encode()).hexdigest(),
    })
    return schedule, stats


if __name__ == "__main__":
    schedule, stats = build_opening_schedule(561, seed=0)
    if (stats["n_std"], stats["n_ply1"], stats["n_ply2"]) != (1, 10, 550):
        raise RuntimeError("Unexpected D4 opening prefix counts")
    print(f"[PASS] Opening prefix check: {len(schedule)} unique positions; no weight files required")
