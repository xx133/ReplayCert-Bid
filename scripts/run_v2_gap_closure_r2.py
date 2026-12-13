"""Final Round-2 Gap-Closure Experiments addressing all 4 P-Accept Round-1 priorities:
  A. Continuous Non-Resetting Market Audit (no independent block resets!): verifies
     Suffix-k=4 & Whole-Block coverage when rival state X carries across consecutive blocks.
  B. Missing Counterfactual Conversions Audit (calibrated Bernoulli pCVR substitution
     with mis-specification shift delta_cal in {0.00, 0.05, 0.15}).
  C. Matched-Width Stopping Exposure Comparison (target CS width <= 0.25) comparing
     HT Switchback (Hoeffding CS), Whole-Block (Betting CS), Suffix-k=4 (Betting CS),
     and Prop-5 Audited Suffix-k=4, verified against 2,000-block reference ground truth (SE < 0.011)!
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replaycert.evaluators import BettingCS, HoeffdingCS
from replaycert.theory_envs import (
    AdaptivePacingBidder,
    ConstantMultiplierBidder,
    MixedBehaviorBidder,
    ReactiveAuctionConfig,
    ReactiveFPAExchange,
    replay_cycle_full_info,
)


def replay_with_imputed_conversions(
    bidder: Any,
    telemetry: Dict[str, Any],
    cfg: ReactiveAuctionConfig,
    policy_rng: np.random.Generator,
    imp_rng: np.random.Generator,
    cal_shift: float = 0.0,
) -> Dict[str, float]:
    """Full-info replay when unobserved counterfactual conversions are missing and imputed
    via a calibrated (or shifted by +cal_shift relative bias) Bernoulli(obs_pcvr) model."""
    obs_pcvr = telemetry["obs_pcvr"]
    p_imp = np.clip(obs_pcvr * (1.0 + cal_shift), 0.005, 0.95)
    conv_imp = (imp_rng.random(len(obs_pcvr)) < p_imp).astype(np.int8)
    tel_mod = dict(telemetry)
    tel_mod["conv_realized"] = conv_imp
    return replay_cycle_full_info(bidder, tel_mod, cfg, policy_rng=policy_rng)


def _continuous_nonreset_rep(args: Tuple) -> Dict[str, Any]:
    rep_id, stat_true_viol = args
    cfg = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28)
    inc = MixedBehaviorBidder("Inc", (0.35, 0.42, 0.50, 0.56))
    cand = AdaptivePacingBidder("Aggr-Pacing", base_mult=0.76, kp_bud=0.35, kp_cpa=0.30)
    n_prefix = cfg.H_cycles - 1
    n_blocks = 280
    q = 0.25

    out = {}
    for pname, k_len, q_use, b_pad in [
        ("Offline (k=0)", 0, 1.0, 0.0),
        ("Suffix-k=4 (unpad)", 4, q, 0.0),
        ("Suffix-k=4 (+b4)", 4, q, 0.08),
        ("Whole-Block (k=7)", n_prefix, q, 0.0),
    ]:
        env = ReactiveFPAExchange(cfg, seed=42)
        rng = np.random.default_rng(740000 + rep_id * 53 + k_len * 11)
        env.reset_block_state(rng)  # Reset ONCE at start of entire stream — NO per-block reset!
        cs = BettingCS(delta=0.05, bias=b_pad)
        for _ in range(n_blocks):
            do_cand = True if k_len == 0 else (rng.random() < q_use)
            for c in range(n_prefix):
                use_c = do_cand and (c >= n_prefix - k_len)
                env.step_cycle(cand if use_c else inc, rng, record_telemetry=False)
            log_H = env.step_cycle(inc, rng, record_telemetry=True)
            if do_cand:
                cs.update(replay_cycle_full_info(cand, log_H, cfg, policy_rng=rng)["cpa_viol"])
        out[pname] = {
            "cov": float(cs.lo <= stat_true_viol <= cs.hi),
            "err": cs.mean - stat_true_viol,
            "w": cs.width,
        }
    return out


def _missing_conv_rep(args: Tuple) -> Dict[str, Any]:
    rep_id, true_viol, cal_shift = args
    cfg = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28)
    env = ReactiveFPAExchange(cfg, seed=42)
    inc = MixedBehaviorBidder("Inc", (0.35, 0.42, 0.50, 0.56))
    cand = AdaptivePacingBidder("Aggr-Pacing", base_mult=0.76, kp_bud=0.35, kp_cpa=0.30)
    n_prefix = cfg.H_cycles - 1
    rng = np.random.default_rng(850000 + rep_id * 41 + int(cal_shift * 1000))
    cs_rep_imp = BettingCS(delta=0.05, bias=0.0)
    cs_live = BettingCS(delta=0.05, bias=0.0)
    for _ in range(280):
        if rng.random() < 0.25:
            env.reset_block_state(rng)
            for _c in range(n_prefix):
                env.step_cycle(cand, rng, record_telemetry=False)
            log_H = env.step_cycle(inc, rng, record_telemetry=True)
            rep = replay_with_imputed_conversions(cand, log_H, cfg, policy_rng=rng, imp_rng=rng, cal_shift=cal_shift)
            cs_rep_imp.update(rep["cpa_viol"])

            env.reset_block_state(rng)
            for _c in range(n_prefix):
                env.step_cycle(cand, rng, record_telemetry=False)
            live = env.step_cycle(cand, rng, record_telemetry=False)
            cs_live.update(live["cpa_viol"])
    return {
        "rep_imp": {"cov": float(cs_rep_imp.lo <= true_viol <= cs_rep_imp.hi), "err": cs_rep_imp.mean - true_viol, "w": cs_rep_imp.width},
        "live": {"cov": float(cs_live.lo <= true_viol <= cs_live.hi), "err": cs_live.mean - true_viol, "w": cs_live.width},
    }


def _matched_width_rep(args: Tuple) -> Dict[str, Any]:
    rep_id, true_viol, target_width = args
    cfg = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28)
    inc = MixedBehaviorBidder("Inc", (0.35, 0.42, 0.50, 0.56))
    cand = AdaptivePacingBidder("Aggr-Pacing", base_mult=0.76, kp_bud=0.35, kp_cpa=0.30)
    n_prefix = cfg.H_cycles - 1
    max_blocks = 1200
    q = 0.25

    res = {}
    for pname, kind, k_len, b_pad in [
        ("HT Switchback (Hoeff CS)", "hoeff", n_prefix, 0.0),
        ("Whole-Block (Betting CS)", "bet", n_prefix, 0.0),
        ("Suffix-k=4 (Betting, unpad)", "bet", 4, 0.0),
        ("Suffix-k=4 (Betting, +b=0.03)", "bet", 4, 0.03),
    ]:
        env = ReactiveFPAExchange(cfg, seed=42)
        rng = np.random.default_rng(960000 + rep_id * 71 + k_len * 13 + (500 if kind == "hoeff" else 0))
        cs = HoeffdingCS(delta=0.05, bias=b_pad, anytime=True) if kind == "hoeff" else BettingCS(delta=0.05, bias=b_pad)
        cand_cycles = 0
        blocks_used = 0
        reached = False
        for b in range(1, max_blocks + 1):
            blocks_used = b
            if rng.random() < q:
                env.reset_block_state(rng)
                for c in range(n_prefix):
                    use_c = c >= n_prefix - k_len
                    env.step_cycle(cand if use_c else inc, rng, record_telemetry=False)
                    cand_cycles += int(use_c)
                log_H = env.step_cycle(inc, rng, record_telemetry=True)
                cs.update(replay_cycle_full_info(cand, log_H, cfg, policy_rng=rng)["cpa_viol"])
                if cs.width <= target_width:
                    reached = True
                    break
        res[pname] = {
            "reached": float(reached),
            "blocks_used": float(blocks_used),
            "cand_cycles": float(cand_cycles),
            "final_width": cs.width,
            "cov": float(cs.lo <= true_viol <= cs.hi),
        }
    return res


def main() -> None:
    t0 = time.time()
    n_workers = min(14, os.cpu_count() or 4)
    mp_ctx = mp.get_context("spawn")
    cfg = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28)
    cand = AdaptivePacingBidder("Aggr-Pacing", base_mult=0.76, kp_bud=0.35, kp_cpa=0.30)

    # 0. High-precision 2,000-block reference GT (both reset and stationary non-reset!)
    print("[0/3] Computing 2,000-block ultra-precise reference ground truths (SE < 0.011)...", flush=True)
    env = ReactiveFPAExchange(cfg, seed=42)
    rng_gt = np.random.default_rng(123456)
    gt_reset = []
    for _ in range(2000):
        env.reset_block_state(rng_gt)
        for _c in range(cfg.H_cycles - 1):
            env.step_cycle(cand, rng_gt, record_telemetry=False)
        gt_reset.append(env.step_cycle(cand, rng_gt, record_telemetry=False)["cpa_viol"])
    true_reset = float(np.mean(gt_reset))
    se_reset = float(np.std(gt_reset, ddof=1) / math.sqrt(len(gt_reset)))

    env.reset_block_state(rng_gt)
    for _ in range(40):
        env.step_cycle(cand, rng_gt, record_telemetry=False)
    gt_stat = [env.step_cycle(cand, rng_gt, record_telemetry=False)["cpa_viol"] for _ in range(2000)]
    true_stat = float(np.mean(gt_stat))
    se_stat = float(np.std(gt_stat, ddof=1) / math.sqrt(len(gt_stat)))
    print(f"  2000-block GT reset={true_reset:.4f} (SE={se_reset:.4f}) | stationary={true_stat:.4f} (SE={se_stat:.4f})", flush=True)

    # A. Continuous Non-Resetting Market Audit (30 reps)
    print("\n[1/3] Continuous Non-Resetting Stream Audit (30 reps, zero per-block reset)...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
        cont_rows = list(ex.map(_continuous_nonreset_rep, [(r, true_stat) for r in range(30)]))
    cont_out = {}
    for pname in cont_rows[0].keys():
        cont_out[pname] = {
            "cov": float(np.mean([x[pname]["cov"] for x in cont_rows])),
            "mean_signed_err": float(np.mean([x[pname]["err"] for x in cont_rows])),
            "mean_width": float(np.mean([x[pname]["w"] for x in cont_rows])),
        }
        print(f"  {pname:22s} | cov={cont_out[pname]['cov']*100:5.1f}% | err={cont_out[pname]['mean_signed_err']:+.3f} | w={cont_out[pname]['mean_width']:.3f}", flush=True)

    # B. Missing Counterfactual Conversions (Calibrated Bernoulli Substitution)
    print("\n[2/3] Missing Counterfactual Conversions Audit (30 reps, cal_shift in {0.0, 0.05, 0.15})...", flush=True)
    miss_out = {}
    for cs_val in [0.0, 0.05, 0.15]:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
            mrows = list(ex.map(_missing_conv_rep, [(r, true_reset, cs_val) for r in range(30)]))
        miss_out[str(cs_val)] = {
            "cal_shift": cs_val,
            "rep_imp_cov": float(np.mean([x["rep_imp"]["cov"] for x in mrows])),
            "rep_imp_err": float(np.mean([x["rep_imp"]["err"] for x in mrows])),
            "live_cov": float(np.mean([x["live"]["cov"] for x in mrows])),
            "live_err": float(np.mean([x["live"]["err"] for x in mrows])),
        }
        mo = miss_out[str(cs_val)]
        print(f"  cal_shift={cs_val:+.2f} | Replay(imputed): cov={mo['rep_imp_cov']*100:5.1f}% (err={mo['rep_imp_err']:+.3f}) | WB-Live: cov={mo['live_cov']*100:5.1f}% (err={mo['live_err']:+.3f})", flush=True)

    # C. Matched-Width Stopping Exposure Comparison (target width <= 0.25, 30 reps)
    print("\n[3/3] Matched-Width Stopping Exposure Comparison (target width <= 0.25, 30 reps)...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
        mw_rows = list(ex.map(_matched_width_rep, [(r, true_reset, 0.25) for r in range(30)]))
    mw_out = {}
    for pname in mw_rows[0].keys():
        mw_out[pname] = {
            "reach_rate": float(np.mean([x[pname]["reached"] for x in mw_rows])),
            "mean_blocks": float(np.mean([x[pname]["blocks_used"] for x in mw_rows])),
            "mean_cand_cycles": float(np.mean([x[pname]["cand_cycles"] for x in mw_rows])),
            "mean_final_width": float(np.mean([x[pname]["final_width"] for x in mw_rows])),
            "cov": float(np.mean([x[pname]["cov"] for x in mw_rows])),
        }
        m = mw_out[pname]
        print(f"  {pname:32s} | reached={m['reach_rate']*100:5.1f}% | cand_cyc={m['mean_cand_cycles']:6.1f} | blocks={m['mean_blocks']:6.1f} | w={m['mean_final_width']:.3f} | cov={m['cov']*100:5.1f}%", flush=True)

    out_path = ROOT / "results" / "v2_gap_closure_r2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "elapsed_sec": time.time() - t0,
            "gt_2000": {"reset": true_reset, "reset_se": se_reset, "stationary": true_stat, "stat_se": se_stat},
            "continuous_nonreset": cont_out,
            "missing_conversions": miss_out,
            "matched_width_025": mw_out,
        }, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
