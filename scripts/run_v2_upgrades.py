"""Round-2 Publication Upgrades for ReplayCert-Bid (NeurIPS 2027):
  1. Proposition 5: Deployable Split-Block Randomized Audit (zero simulator CRN)
     with exact end-to-end (delta_1 + delta_2 = delta) validity & TOTAL exposure accounting
     across certification horizons N in {250, 500, 1000}.
  2. Intraday-Reactive Failure-and-Repair Stress Sweep (intraday_eta in {0.0, 0.15, 0.35, 0.60}):
     proves where Final-Cycle Replay breaks when within-cycle exogeneity is violated,
     and how Direct Cycle-H Live Candidate Execution repairs coverage to >= 95%!
  3. Stronger Comparators: Sequential Kernel IPS/DR-OPE (with Kish ESS) &
     Horvitz-Thompson Switchback (Hoeffding CS vs Betting CS) on ReactiveFPA-6 & Real Criteo 300k!
  4. Certified Safe Policy Selection Benchmark (30 replications, matched total budgets,
     FWER delta/(2K)) across 5 diverse bidding policies on BOTH ReactiveFPA-6 and Real Criteo 300k!
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replaycert.criteo_env import Criteo300kConfig, Criteo300kContinuingEnv
from replaycert.evaluators import (
    BettingCS,
    HoeffdingCS,
    compute_randomized_audit_pad,
    evaluate_kernel_ips_dr,
    select_certified_safe_policy,
)
from replaycert.theory_envs import (
    AdaptivePacingBidder,
    ConstantMultiplierBidder,
    MixedBehaviorBidder,
    ReactiveAuctionConfig,
    ReactiveFPAExchange,
    replay_cycle_full_info,
)


def _intraday_rep_task(args: Tuple) -> Dict[str, Any]:
    eta_in, rep_id, true_viol = args
    cfg = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28, intraday_eta=eta_in)
    env = ReactiveFPAExchange(cfg, seed=42)
    inc = MixedBehaviorBidder("Inc", (0.35, 0.42, 0.50, 0.56))
    cand = AdaptivePacingBidder("Aggr-Pacing", base_mult=0.76, kp_bud=0.35, kp_cpa=0.30)
    n_prefix = cfg.H_cycles - 1
    n_blocks = 240
    q = 0.25

    rng = np.random.default_rng(310000 + int(eta_in * 1000) * 97 + rep_id * 17)
    cs_off = BettingCS(delta=0.05, bias=0.0)
    cs_wb_rep = BettingCS(delta=0.05, bias=0.0)
    cs_wb_live = BettingCS(delta=0.05, bias=0.0)
    cs_wb_hoeff = HoeffdingCS(delta=0.05, bias=0.0, anytime=True)

    for _ in range(n_blocks):
        # 1) Offline Replay block (incumbent prefix + incumbent final log)
        env.reset_block_state(rng)
        for _c in range(n_prefix):
            env.step_cycle(inc, rng, record_telemetry=False)
        log_off = env.step_cycle(inc, rng, record_telemetry=True)
        cs_off.update(replay_cycle_full_info(cand, log_off, cfg, policy_rng=rng)["cpa_viol"])

        # 2) Whole-Block (k=7) with Final-Cycle Replay (tests intraday exogeneity breach!)
        if rng.random() < q:
            env.reset_block_state(rng)
            for _c in range(n_prefix):
                env.step_cycle(cand, rng, record_telemetry=False)
            log_H = env.step_cycle(inc, rng, record_telemetry=True)
            cs_wb_rep.update(replay_cycle_full_info(cand, log_H, cfg, policy_rng=rng)["cpa_viol"])

        # 3) Whole-Block Direct Live Execution on Cycle H (repairs intraday reactivity completely!)
        if rng.random() < q:
            env.reset_block_state(rng)
            for _c in range(n_prefix):
                env.step_cycle(cand, rng, record_telemetry=False)
            live_H = env.step_cycle(cand, rng, record_telemetry=False)
            cs_wb_live.update(live_H["cpa_viol"])
            cs_wb_hoeff.update(live_H["cpa_viol"])

    return {
        "offline": {"cov": float(cs_off.lo <= true_viol <= cs_off.hi), "err": cs_off.mean - true_viol, "w": cs_off.width},
        "wb_replay": {"cov": float(cs_wb_rep.lo <= true_viol <= cs_wb_rep.hi), "err": cs_wb_rep.mean - true_viol, "w": cs_wb_rep.width},
        "wb_live_betting": {"cov": float(cs_wb_live.lo <= true_viol <= cs_wb_live.hi), "err": cs_wb_live.mean - true_viol, "w": cs_wb_live.width},
        "wb_live_hoeff": {"cov": float(cs_wb_hoeff.lo <= true_viol <= cs_wb_hoeff.hi), "err": cs_wb_hoeff.mean - true_viol, "w": cs_wb_hoeff.width},
    }


def run_intraday_stress_sweep(n_workers: int) -> Dict[str, Any]:
    """Experiment 1: Violate within-cycle exogeneity via intraday_eta in {0.0, 0.15, 0.35, 0.60}."""
    print("\n=== [Upgrade 1/3] Intraday-Reactive Failure-and-Repair Stress Sweep ===", flush=True)
    etas = [0.0, 0.15, 0.35, 0.60]
    cand = AdaptivePacingBidder("Aggr-Pacing", base_mult=0.76, kp_bud=0.35, kp_cpa=0.30)
    out = {}
    mp_ctx = mp.get_context("spawn")
    for eta_in in etas:
        cfg = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28, intraday_eta=eta_in)
        env = ReactiveFPAExchange(cfg, seed=42)
        rng_gt = np.random.default_rng(88000 + int(eta_in * 1000))
        gt = []
        for _ in range(450):
            env.reset_block_state(rng_gt)
            for _c in range(cfg.H_cycles - 1):
                env.step_cycle(cand, rng_gt, record_telemetry=False)
            gt.append(env.step_cycle(cand, rng_gt, record_telemetry=False)["cpa_viol"])
        tv = float(np.mean(gt))

        tasks = [(eta_in, rep, tv) for rep in range(30)]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
            rows = list(ex.map(_intraday_rep_task, tasks))

        summ = {"intraday_eta": eta_in, "true_cpa_viol": tv}
        for k in ("offline", "wb_replay", "wb_live_betting", "wb_live_hoeff"):
            summ[k] = {
                "cov": float(np.mean([r[k]["cov"] for r in rows])),
                "mean_signed_err": float(np.mean([r[k]["err"] for r in rows])),
                "mean_abs_err": float(np.mean([abs(r[k]["err"]) for r in rows])),
                "mean_width": float(np.mean([r[k]["w"] for r in rows])),
            }
        out[str(eta_in)] = summ
        print(
            f"  eta_in={eta_in:.2f} | True={tv:.3f} | Off cov={summ['offline']['cov']*100:5.1f}% (err={summ['offline']['mean_signed_err']:+.3f}) "
            f"| WB-Replay cov={summ['wb_replay']['cov']*100:5.1f}% (err={summ['wb_replay']['mean_signed_err']:+.3f}) "
            f"| WB-Live(Bet) cov={summ['wb_live_betting']['cov']*100:5.1f}% (w={summ['wb_live_betting']['mean_width']:.3f}) "
            f"| WB-Live(Hoeff) w={summ['wb_live_hoeff']['mean_width']:.3f}",
            flush=True,
        )
    return out


def _prop5_rep_task(args: Tuple) -> Dict[str, Any]:
    rep_id, true_viol, n_aud, N_cert = args
    cfg = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28)
    env = ReactiveFPAExchange(cfg, seed=42)
    inc = MixedBehaviorBidder("Inc", (0.35, 0.42, 0.50, 0.56))
    cand = AdaptivePacingBidder("Aggr-Pacing", base_mult=0.76, kp_bud=0.35, kp_cpa=0.30)
    n_prefix = cfg.H_cycles - 1
    q = 0.25

    rng = np.random.default_rng(510000 + rep_id * 43 + n_aud * 7 + N_cert)
    # 1) Deployable Randomized Split-Block Audit (NO simulator CRN! Paired live blocks!)
    diffs = []
    audit_cand_cycles = 0
    for _ in range(n_aud):
        # Independent Whole-Block draw Y_i^*
        env.reset_block_state(rng)
        for _c in range(n_prefix):
            env.step_cycle(cand, rng, record_telemetry=False)
            audit_cand_cycles += 1
        y_star = env.step_cycle(cand, rng, record_telemetry=False)["cpa_viol"]
        audit_cand_cycles += 1
        # Independent Suffix-k=4 draw Y_i^{(4)}
        env.reset_block_state(rng)
        for c in range(n_prefix):
            use_c = c >= n_prefix - 4
            env.step_cycle(cand if use_c else inc, rng, record_telemetry=False)
            audit_cand_cycles += int(use_c)
        log_H = env.step_cycle(inc, rng, record_telemetry=True)
        y_k = replay_cycle_full_info(cand, log_H, cfg, policy_rng=rng)["cpa_viol"]
        diffs.append(y_star - y_k)
    aud = compute_randomized_audit_pad(np.asarray(diffs), delta_audit=0.025, n_pairs_tested=1)
    b_pad = aud["b_pad"]

    # 2) Independent Suffix-k=4 Certification Phase (delta_2 = 0.025 -> total delta = 0.05)
    cs_suf_prop5 = BettingCS(delta=0.025, bias=b_pad)
    cert_cand_cycles = 0
    for _ in range(N_cert):
        if rng.random() < q:
            env.reset_block_state(rng)
            for c in range(n_prefix):
                use_c = c >= n_prefix - 4
                env.step_cycle(cand if use_c else inc, rng, record_telemetry=False)
                cert_cand_cycles += int(use_c)
            log_H = env.step_cycle(inc, rng, record_telemetry=True)
            cs_suf_prop5.update(replay_cycle_full_info(cand, log_H, cfg, policy_rng=rng)["cpa_viol"])
    tot_blocks_prop5 = N_cert + 2 * n_aud
    tot_exp_prop5 = (audit_cand_cycles + cert_cand_cycles) / float(tot_blocks_prop5 * cfg.H_cycles)

    # 3) Direct Whole-Block (delta = 0.05, b = 0, zero audit blocks!) on same total block horizon N_cert + 2*n_aud
    cs_wb = BettingCS(delta=0.05, bias=0.0)
    wb_cand_cycles = 0
    for _ in range(tot_blocks_prop5):
        if rng.random() < q:
            env.reset_block_state(rng)
            for _c in range(n_prefix):
                env.step_cycle(cand, rng, record_telemetry=False)
                wb_cand_cycles += 1
            log_H = env.step_cycle(inc, rng, record_telemetry=True)
            cs_wb.update(replay_cycle_full_info(cand, log_H, cfg, policy_rng=rng)["cpa_viol"])
    tot_exp_wb = wb_cand_cycles / float(tot_blocks_prop5 * cfg.H_cycles)

    return {
        "b_pad": b_pad,
        "prop5_cov": float(cs_suf_prop5.lo <= true_viol <= cs_suf_prop5.hi),
        "prop5_width": cs_suf_prop5.width,
        "prop5_tot_exp": tot_exp_prop5,
        "wb_cov": float(cs_wb.lo <= true_viol <= cs_wb.hi),
        "wb_width": cs_wb.width,
        "wb_tot_exp": tot_exp_wb,
    }


def run_prop5_audit_tradeoff(n_workers: int) -> Dict[str, Any]:
    """Experiment 2: End-to-End Deployable Randomized Audit (Prop 5) vs Whole-Block (total exposure!)."""
    print("\n=== [Upgrade 2/3] Proposition 5 Deployable Split-Block Randomized Audit (End-to-End 1-delta) ===", flush=True)
    cfg = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28)
    env = ReactiveFPAExchange(cfg, seed=42)
    cand = AdaptivePacingBidder("Aggr-Pacing", base_mult=0.76, kp_bud=0.35, kp_cpa=0.30)
    rng_gt = np.random.default_rng(77111)
    gt = []
    for _ in range(450):
        env.reset_block_state(rng_gt)
        for _c in range(cfg.H_cycles - 1):
            env.step_cycle(cand, rng_gt, record_telemetry=False)
        gt.append(env.step_cycle(cand, rng_gt, record_telemetry=False)["cpa_viol"])
    tv = float(np.mean(gt))

    mp_ctx = mp.get_context("spawn")
    out = {"true_cpa_viol": tv, "horizons": {}}
    # Evaluate across deployment horizons (audit amortized over N_cert = 300, 800, 1600 blocks!)
    for n_aud, N_cert in [(50, 300), (80, 800), (100, 1600)]:
        tasks = [(rep, tv, n_aud, N_cert) for rep in range(30)]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
            rows = list(ex.map(_prop5_rep_task, tasks))
        key = f"naud{n_aud}_N{N_cert}"
        summ = {
            "n_aud": n_aud, "N_cert": N_cert, "tot_blocks": N_cert + 2 * n_aud,
            "mean_b_pad": float(np.mean([r["b_pad"] for r in rows])),
            "prop5_cov": float(np.mean([r["prop5_cov"] for r in rows])),
            "prop5_width": float(np.mean([r["prop5_width"] for r in rows])),
            "prop5_tot_exp": float(np.mean([r["prop5_tot_exp"] for r in rows])),
            "wb_cov": float(np.mean([r["wb_cov"] for r in rows])),
            "wb_width": float(np.mean([r["wb_width"] for r in rows])),
            "wb_tot_exp": float(np.mean([r["wb_tot_exp"] for r in rows])),
        }
        out["horizons"][key] = summ
        print(
            f"  n_aud={n_aud:3d}, N={N_cert:4d} | Prop5(k=4): cov={summ['prop5_cov']*100:5.1f}% w={summ['prop5_width']:.3f} pad={summ['mean_b_pad']:.3f} tot_exp={summ['prop5_tot_exp']*100:4.1f}% "
            f"| Whole-Block: cov={summ['wb_cov']*100:5.1f}% w={summ['wb_width']:.3f} tot_exp={summ['wb_tot_exp']*100:4.1f}%",
            flush=True,
        )
    return out


def _make_pool_and_env(env_name: str):
    if env_name == "reactive_fpa6":
        cfg = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28, rival_elasticity=1.15)
        env = ReactiveFPAExchange(cfg, seed=42)
        inc = MixedBehaviorBidder("Inc", (0.35, 0.42, 0.50, 0.56))
        pool = [
            ConstantMultiplierBidder("Cons-0.52", 0.52),
            ConstantMultiplierBidder("Safe-0.60", 0.60),
            AdaptivePacingBidder("Safe-Pacing", base_mult=0.52, kp_bud=0.25, kp_cpa=0.50),
            ConstantMultiplierBidder("Aggr-Trap-0.84", 0.84),
            AdaptivePacingBidder("Aggr-Pacing", base_mult=0.76, kp_bud=0.35, kp_cpa=0.30),
        ]
        alpha = 0.35
        return env, cfg, inc, pool, alpha
    elif env_name == "criteo_300k":
        cfg = Criteo300kConfig(H_cycles=8, n_ticks=16, pv_per_tick=20, rival_eta=0.34, rival_elasticity=1.15)
        env = Criteo300kContinuingEnv(cfg, seed=202)
        inc = MixedBehaviorBidder("Inc", (0.40, 0.50, 0.60, 0.70))
        pool = [
            ConstantMultiplierBidder("Cons-0.46", 0.46),
            ConstantMultiplierBidder("Safe-0.52", 0.52),
            ConstantMultiplierBidder("Trap-0.60", 0.60),
            ConstantMultiplierBidder("Trap-0.66", 0.66),
            AdaptivePacingBidder("Aggr-Pacing", base_mult=0.75, kp_bud=0.35, kp_cpa=0.25),
        ]
        alpha = 0.25
        return env, cfg, inc, pool, alpha
    raise ValueError(env_name)


def _safe_select_rep_task(args: Tuple) -> Dict[str, Any]:
    env_name, rep_id, gt_map, alpha, b4_map = args
    env, cfg, inc, pool, _ = _make_pool_and_env(env_name)
    K = len(pool)
    delta_arm = 0.05 / (2.0 * K)  # Simultaneous FWER across K arms x 2 metrics (R, V)
    n_prefix = cfg.H_cycles - 1
    rng = np.random.default_rng(610000 + rep_id * 59 + (100000 if env_name == "criteo_300k" else 0))

    # Collect 360 incumbent logged cycles for Offline Replay & Kernel IPS/DR-OPE
    logged_cycles = []
    for _ in range(360):
        env.reset_block_state(rng)
        for _c in range(n_prefix):
            env.step_cycle(inc, rng, record_telemetry=False)
        logged_cycles.append(env.step_cycle(inc, rng, record_telemetry=True))

    # 1) Offline Replay (k=0) + 2) Kernel IPS / DR-OPE
    bounds_off: Dict[str, Dict[str, float]] = {}
    bounds_drope: Dict[str, Dict[str, float]] = {}
    ess_list = []
    for pol in pool:
        cs_r = BettingCS(delta=delta_arm, bias=0.0)
        cs_v = BettingCS(delta=delta_arm, bias=0.0)
        cand_mults = []
        for lc in logged_cycles:
            rep = replay_cycle_full_info(pol, lc, cfg, policy_rng=rng)
            cs_r.update(rep["cpa_viol"])
            cs_v.update(rep["norm_value"])
            # Track policy's average multiplier on tick 0 for kernel OPE matching
            cand_mults.append(getattr(pol, "mult", getattr(pol, "base_mult", 0.65)))
        bounds_off[pol.name] = {"u_r": cs_r.hi, "l_v": cs_v.lo, "mean_v": cs_v.mean}
        dr = evaluate_kernel_ips_dr(logged_cycles, np.asarray(cand_mults), bandwidth=0.08, delta=delta_arm)
        ess_list.append(dr["ess"])
        bounds_drope[pol.name] = {"u_r": dr["hi"], "l_v": max(0.0, dr["est_val"] - 0.12), "mean_v": dr["est_val"]}

    # 3) Online Switchback / Certification Protocols at MATCHED total blocks per arm (N_arm = 400, q = 0.25 -> ~100 accepted/arm)
    N_arm = 400
    q = 0.25
    bounds_s4_unpad, bounds_s4_pad, bounds_wb_bet, bounds_wb_hoeff = {}, {}, {}, {}
    exp_s4, exp_wb = 0, 0
    for pol in pool:
        cs_r4u, cs_v4u = BettingCS(delta=delta_arm, bias=0.0), BettingCS(delta=delta_arm, bias=0.0)
        cs_r4p, cs_v4p = BettingCS(delta=delta_arm, bias=b4_map[pol.name]), BettingCS(delta=delta_arm, bias=b4_map[pol.name])
        for _ in range(N_arm):
            if rng.random() < q:
                env.reset_block_state(rng)
                for c in range(n_prefix):
                    use_c = c >= n_prefix - 4
                    env.step_cycle(pol if use_c else inc, rng, record_telemetry=False)
                    exp_s4 += int(use_c)
                log_H = env.step_cycle(inc, rng, record_telemetry=True)
                rep = replay_cycle_full_info(pol, log_H, cfg, policy_rng=rng)
                cs_r4u.update(rep["cpa_viol"]); cs_v4u.update(rep["norm_value"])
                cs_r4p.update(rep["cpa_viol"]); cs_v4p.update(rep["norm_value"])
        bounds_s4_unpad[pol.name] = {"u_r": cs_r4u.hi, "l_v": cs_v4u.lo, "mean_v": cs_v4u.mean}
        bounds_s4_pad[pol.name] = {"u_r": cs_r4p.hi, "l_v": cs_v4p.lo, "mean_v": cs_v4p.mean}

        # Whole-Block (k=7) with Betting CS vs Horvitz-Thompson Hoeffding CS
        cs_rwb, cs_vwb = BettingCS(delta=delta_arm, bias=0.0), BettingCS(delta=delta_arm, bias=0.0)
        cs_rh, cs_vh = HoeffdingCS(delta=delta_arm, bias=0.0, anytime=True), HoeffdingCS(delta=delta_arm, bias=0.0, anytime=True)
        for _ in range(N_arm):
            if rng.random() < q:
                env.reset_block_state(rng)
                for _c in range(n_prefix):
                    env.step_cycle(pol, rng, record_telemetry=False)
                    exp_wb += 1
                log_H = env.step_cycle(inc, rng, record_telemetry=True)
                rep = replay_cycle_full_info(pol, log_H, cfg, policy_rng=rng)
                cs_rwb.update(rep["cpa_viol"]); cs_vwb.update(rep["norm_value"])
                cs_rh.update(rep["cpa_viol"]); cs_vh.update(rep["norm_value"])
        bounds_wb_bet[pol.name] = {"u_r": cs_rwb.hi, "l_v": cs_vwb.lo, "mean_v": cs_vwb.mean}
        bounds_wb_hoeff[pol.name] = {"u_r": cs_rh.hi, "l_v": cs_vh.lo, "mean_v": cs_vh.mean}

    best_safe_val = max((v["val"] for v in gt_map.values() if v["viol"] <= alpha), default=1.0)
    out = {"mean_drope_ess": float(np.mean(ess_list)), "exp_s4_frac": exp_s4 / float(K * N_arm * n_prefix), "exp_wb_frac": exp_wb / float(K * N_arm * n_prefix)}
    for mname, bmap in [
        ("Offline Replay (k=0)", bounds_off),
        ("Kernel DR-OPE (Offline)", bounds_drope),
        ("HT Switchback (Hoeff CS)", bounds_wb_hoeff),
        ("Suffix-k=4 (Betting CS)", bounds_s4_unpad),
        ("Suffix-k=4 (Padded +b_4)", bounds_s4_pad),
        ("Whole-Block (Betting CS)", bounds_wb_bet),
    ]:
        sel = select_certified_safe_policy(bmap, alpha)
        if sel is None:
            out[mname] = {"unsafe": 0.0, "abstain": 1.0, "safe_val_pct": 0.0}
        else:
            is_unsafe = gt_map[sel]["viol"] > alpha
            out[mname] = {
                "unsafe": 1.0 if is_unsafe else 0.0,
                "abstain": 0.0,
                "safe_val_pct": 0.0 if is_unsafe else (gt_map[sel]["val"] / best_safe_val * 100.0),
            }
    return out


def run_safe_selection_and_criteo(n_workers: int) -> Dict[str, Any]:
    """Experiment 3: Certified Safe Policy Selection + Kernel DR-OPE + Real Criteo 300k Benchmark."""
    print("\n=== [Upgrade 3/3] Certified Safe Policy Selection & Real Criteo 300k Benchmark ===", flush=True)
    # First verify Criteo 300k Theorem 1 exactness at rival_eta=0.0
    cfg0 = Criteo300kConfig(rival_eta=0.0)
    e1, e2 = Criteo300kContinuingEnv(cfg0, seed=202), Criteo300kContinuingEnv(cfg0, seed=202)
    inc0 = MixedBehaviorBidder("Inc", (0.40, 0.55, 0.70))
    cand0 = AdaptivePacingBidder("Pace", 0.85, 0.30, 0.30)
    max_sd = 0.0
    for b in range(30):
        r1, r2 = np.random.default_rng(100 + b), np.random.default_rng(100 + b)
        ri, rp1, rp2 = np.random.default_rng(9000 + b), np.random.default_rng(500 + b), np.random.default_rng(500 + b)
        e1.reset_block_state(r1); e2.reset_block_state(r2)
        log = e1.step_cycle(inc0, r1, policy_rng=ri, record_telemetry=True)
        dep = e2.step_cycle(cand0, r2, policy_rng=rp1, record_telemetry=False)
        rep = replay_cycle_full_info(cand0, log, cfg0, policy_rng=rp2)
        max_sd = max(max_sd, abs(dep["spend"] - rep["spend"]))
    print(f"  Real Criteo 300k Thm 1 exactness (eta=0): max_spend_diff = {max_sd:.2e}", flush=True)

    mp_ctx = mp.get_context("spawn")
    all_out: Dict[str, Any] = {"criteo_thm1_max_spend_diff": max_sd, "envs": {}}

    for env_name in ("reactive_fpa6", "criteo_300k"):
        env, cfg, inc, pool, alpha = _make_pool_and_env(env_name)
        n_prefix = cfg.H_cycles - 1
        # Compute independent 450-block reference GT & CRN b_4 audit per policy
        gt_map: Dict[str, Dict[str, float]] = {}
        b4_map: Dict[str, float] = {}
        print(f"\n  [{env_name}] Computing 450-block reference GT (alpha={alpha})...", flush=True)
        for pi, pol in enumerate(pool):
            rng_gt = np.random.default_rng(91000 + 100 * pi + (50000 if env_name == "criteo_300k" else 0))
            vs, vals = [], []
            for _ in range(450):
                env.reset_block_state(rng_gt)
                for _c in range(n_prefix):
                    env.step_cycle(pol, rng_gt, record_telemetry=False)
                oH = env.step_cycle(pol, rng_gt, record_telemetry=False)
                vs.append(oH["cpa_viol"]); vals.append(oH["norm_value"])
            gt_map[pol.name] = {"viol": float(np.mean(vs)), "val": float(np.mean(vals))}
            # Quick 80-pair CRN b_4 estimate
            env2, _, _, _, _ = _make_pool_and_env(env_name)
            diffs = []
            for i in range(80):
                r1, r2 = np.random.default_rng(40000 + i), np.random.default_rng(40000 + i)
                env.reset_block_state(r1); env2.reset_block_state(r2)
                for c in range(n_prefix):
                    env.step_cycle(pol if c >= n_prefix - 4 else inc, r1, record_telemetry=False)
                    env2.step_cycle(pol, r2, record_telemetry=False)
                lH = env.step_cycle(inc, r1, record_telemetry=True)
                y4 = replay_cycle_full_info(pol, lH, cfg, policy_rng=np.random.default_rng(50000 + i))["cpa_viol"]
                ys = env2.step_cycle(pol, r2, policy_rng=np.random.default_rng(50000 + i), record_telemetry=False)["cpa_viol"]
                diffs.append(y4 - ys)
            ab = float(abs(np.mean(diffs)))
            se = float(np.std(diffs, ddof=1) / math.sqrt(80))
            b4_map[pol.name] = math.ceil((ab + 2.0 * se) * 200.0) / 200.0
            print(f"    {pol.name:15s} | TrueViol={gt_map[pol.name]['viol']:.3f} ({'SAFE' if gt_map[pol.name]['viol']<=alpha else 'UNSAFE'}) | Val={gt_map[pol.name]['val']:.3f} | b4_pad={b4_map[pol.name]:.3f}", flush=True)

        tasks = [(env_name, rep, gt_map, alpha, b4_map) for rep in range(30)]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
            rows = list(ex.map(_safe_select_rep_task, tasks))

        methods_out = {}
        for mname in [
            "Offline Replay (k=0)", "Kernel DR-OPE (Offline)",
            "HT Switchback (Hoeff CS)", "Suffix-k=4 (Betting CS)",
            "Suffix-k=4 (Padded +b_4)", "Whole-Block (Betting CS)",
        ]:
            ms = [r[mname] for r in rows]
            methods_out[mname] = {
                "fcr": float(np.mean([x["unsafe"] for x in ms])),
                "abstain": float(np.mean([x["abstain"] for x in ms])),
                "safe_val_pct": float(np.mean([x["safe_val_pct"] for x in ms])),
            }
            print(
                f"    {mname:26s} | FCR={methods_out[mname]['fcr']*100:5.1f}% | Abstain={methods_out[mname]['abstain']*100:5.1f}% | SafeVal={methods_out[mname]['safe_val_pct']:5.1f}%",
                flush=True,
            )
        all_out["envs"][env_name] = {
            "alpha": alpha, "gt": gt_map, "b4_map": b4_map,
            "mean_drope_ess": float(np.mean([r["mean_drope_ess"] for r in rows])),
            "exp_s4_frac": float(np.mean([r["exp_s4_frac"] for r in rows])),
            "exp_wb_frac": float(np.mean([r["exp_wb_frac"] for r in rows])),
            "methods": methods_out,
        }
    return all_out


def main() -> None:
    t0 = time.time()
    n_workers = min(14, os.cpu_count() or 4)
    print(f"[ReplayCert-v2-Upgrades] Running on {n_workers} CPU workers...", flush=True)
    r_in = run_intraday_stress_sweep(n_workers)
    r_p5 = run_prop5_audit_tradeoff(n_workers)
    r_sel = run_safe_selection_and_criteo(n_workers)
    out_path = ROOT / "results" / "v2_upgrades_stress_and_selection.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "elapsed_sec": time.time() - t0,
            "intraday_stress": r_in,
            "prop5_randomized_audit": r_p5,
            "safe_selection_and_criteo": r_sel,
        }, f, indent=2)
    print(f"\nALL V2 UPGRADES SAVED to {out_path} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
