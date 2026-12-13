"""January Go/No-Go Validation Suite for Paper #2 (`ReplayCert-Bid`):
  Gate 1 (Theorem 1): Exact own-budget full-information replay under exogenous thresholds.
  Gate 2 (Theorem 2): Exact q^{-(H-1)} vs q^{-1} exponential separation + TV & Betting CS.
  Gate 3A (Theorem 3): Minimal Two-Market Contractive Shift-Register exact validation.
  Gate 3B (Realistic Pacing Go/No-Go): Material offline full-info replay failure under
          plausible projected dual-pacing feedback + Suffix-k geometric bias decay.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replaycert.evaluators import BettingCS, exact_theorem2_tv
from replaycert.theory_envs import (
    AdaptivePacingBidder,
    ConstantMultiplierBidder,
    MixedBehaviorBidder,
    ReactiveAuctionConfig,
    ReactiveFPAExchange,
    ShiftRegisterConfig,
    TwoMarketHardConfig,
    replay_cycle_full_info,
    shift_register_exact_targets,
    simulate_shift_register_block,
    simulate_two_market_hard_block,
)


def run_gate1_exogenous_replay() -> Dict[str, Any]:
    """Verify Theorem 1: exact own-budget replay under exogenous thresholds (rival_eta=0)."""
    cfg = ReactiveAuctionConfig(H_cycles=1, rival_eta=0.0)
    env_log = ReactiveFPAExchange(cfg, seed=11)
    env_dep = ReactiveFPAExchange(cfg, seed=11)
    incumbent = MixedBehaviorBidder("Incumbent", (0.38, 0.46, 0.54, 0.62))
    cand = AdaptivePacingBidder("Cand-Pacing", base_mult=0.88, kp_bud=0.45, kp_cpa=0.35)

    n_blocks = 800
    rng_log = np.random.default_rng(101)
    rng_dep = np.random.default_rng(101)  # CRN coupled exogenous stream!
    rng_inc = np.random.default_rng(555)  # Separate policy rng for incumbent!
    rng_p1 = np.random.default_rng(777)
    rng_p2 = np.random.default_rng(777)

    max_abs_diff_viol = 0.0
    max_abs_diff_val = 0.0
    max_abs_diff_spend = 0.0
    rep_viols, dep_viols, rep_vals, dep_vals = [], [], [], []
    for _ in range(n_blocks):
        x0 = np.full(cfg.n_rivals, -0.25)
        env_log.reset_block_state(x0=x0)
        env_dep.reset_block_state(x0=x0)
        # Incumbent logs full telemetry (with its own independent policy rng)
        log_out = env_log.step_cycle(incumbent, rng_log, policy_rng=rng_inc)
        # Replay candidate on incumbent's logged telemetry
        rep_out = replay_cycle_full_info(cand, log_out, cfg, policy_rng=rng_p1)
        # Actually deploy candidate on the SAME exogenous stream
        dep_out = env_dep.step_cycle(cand, rng_dep, policy_rng=rng_p2)

        max_abs_diff_viol = max(max_abs_diff_viol, abs(rep_out["cpa_viol"] - dep_out["cpa_viol"]))
        max_abs_diff_val = max(max_abs_diff_val, abs(rep_out["norm_value"] - dep_out["norm_value"]))
        max_abs_diff_spend = max(max_abs_diff_spend, abs(rep_out["spend"] - dep_out["spend"]))
        rep_viols.append(rep_out["cpa_viol"])
        dep_viols.append(dep_out["cpa_viol"])
        rep_vals.append(rep_out["norm_value"])
        dep_vals.append(dep_out["norm_value"])

    return {
        "n_blocks": n_blocks,
        "max_pointwise_diff_cpa_viol": max_abs_diff_viol,
        "max_pointwise_diff_norm_value": max_abs_diff_val,
        "max_pointwise_diff_spend": max_abs_diff_spend,
        "mean_cpa_viol": float(np.mean(dep_viols)),
        "mean_norm_value": float(np.mean(dep_vals)),
        "PASS": max_abs_diff_spend < 1e-10 and max_abs_diff_viol == 0.0,
    }


def run_gate2_thm2_separation() -> Dict[str, Any]:
    """Verify Theorem 2: q^{-(H-1)} vs q^{-1} separation, exact TV, and Betting CS width."""
    q = 0.25
    delta_gap = 0.20
    N_blocks = 1200
    H_list = [2, 3, 4, 5, 6]
    rows = []
    for H in H_list:
        cfg = TwoMarketHardConfig(H=H, delta_gap=delta_gap)
        r_per = q ** (H - 1)
        r_blk = q
        tv_per = exact_theorem2_tv(N_blocks, r_per, delta_gap)
        tv_blk = exact_theorem2_tv(N_blocks, r_blk, delta_gap)

        # Monte Carlo verification over 40 trials of N_blocks each
        rng = np.random.default_rng(2000 + H)
        per_inf_counts, blk_inf_counts = [], []
        per_widths, blk_widths = [], []
        per_cov, blk_cov = [], []
        true_mu = 0.5 + delta_gap
        for _ in range(40):
            cs_per = BettingCS(delta=0.05)
            cs_blk = BettingCS(delta=0.05)
            c_per, c_blk = 0, 0
            for _i in range(N_blocks):
                o1 = simulate_two_market_hard_block(cfg, +1, "per_round", q, rng)
                if o1["prefix_all_cand"] == 1:
                    c_per += 1
                    cs_per.update(o1["replayed_cand_win"])
                o2 = simulate_two_market_hard_block(cfg, +1, "whole_block", q, rng)
                if o2["whole_block_cand"] == 1:
                    c_blk += 1
                    cs_blk.update(o2["replayed_cand_win"])
            per_inf_counts.append(c_per)
            blk_inf_counts.append(c_blk)
            per_widths.append(cs_per.width)
            blk_widths.append(cs_blk.width)
            per_cov.append(1.0 if cs_per.lo <= true_mu <= cs_per.hi else 0.0)
            blk_cov.append(1.0 if cs_blk.lo <= true_mu <= cs_blk.hi else 0.0)

        rows.append({
            "H": H,
            "r_per_exact": r_per,
            "r_blk_exact": r_blk,
            "emp_inf_per": float(np.mean(per_inf_counts)),
            "emp_inf_blk": float(np.mean(blk_inf_counts)),
            "exact_tv_per": tv_per,
            "exact_tv_blk": tv_blk,
            "betting_cs_width_per": float(np.mean(per_widths)),
            "betting_cs_width_blk": float(np.mean(blk_widths)),
            "betting_cs_cov_per": float(np.mean(per_cov)),
            "betting_cs_cov_blk": float(np.mean(blk_cov)),
        })
    return {"q": q, "delta_gap": delta_gap, "N_blocks": N_blocks, "by_H": rows}


def run_gate3a_shift_register() -> Dict[str, Any]:
    """Verify Theorem 3 exact contractive shift-register two-market Go/No-Go test."""
    cfg = ShiftRegisterConfig(H=8, gamma=0.65, L=3)
    exact = shift_register_exact_targets(cfg)
    rng = np.random.default_rng(303)
    n_mc = 12000

    # 1. Recover exact hybrid means mu_{k, m} for m in {0, 1}, k in 0..7
    by_k = []
    for k in range(cfg.H):
        emp = {}
        for m in (0, 1):
            scores = [simulate_shift_register_block(cfg, m, "offline_k", k, 1.0, rng)["score"] for _ in range(n_mc)]
            emp[m] = float(np.mean(scores))
        by_k.append({
            "k": k,
            "exact_m0": exact["mu_k"][0][k],
            "emp_m0": emp[0],
            "exact_m1": exact["mu_k"][1][k],
            "emp_m1": emp[1],
            "exact_bias_m1": exact["mu_star"][1] - exact["mu_k"][1][k],
            "emp_bias_m1": exact["mu_star"][1] - emp[1],
        })

    # 2. Informative gate-hit rate & distinguishing accuracy at q=0.25 across protocols
    q = 0.25
    N_dist = 8000
    rate_check = {}
    for proto, k_use in [("per_round_all", cfg.L), ("suffix_single_coin", cfg.L - 1), ("suffix_single_coin", cfg.L)]:
        key = f"{proto}_k{k_use}"
        hits = []
        acc_m0, acc_m1 = [], []
        for _ in range(N_dist):
            o0 = simulate_shift_register_block(cfg, 0, proto, k_use, q, rng)
            o1 = simulate_shift_register_block(cfg, 1, proto, k_use, q, rng)
            hits.append(o1["gate_hit"])
            if o0["accepted"]:
                acc_m0.append(o0["score"])
            if o1["accepted"]:
                acc_m1.append(o1["score"])
        rate_check[key] = {
            "gate_hit_rate": float(np.mean(hits)),
            "expected_gate_rate": (q ** cfg.L) if proto == "per_round_all" else (0.0 if k_use < cfg.L else q),
            "n_acc_m1": len(acc_m1),
            "emp_diff_m1_minus_m0": float(np.mean(acc_m1) - np.mean(acc_m0)) if acc_m1 and acc_m0 else 0.0,
            "true_delta": exact["delta"],
        }
    return {"config": cfg.__dict__, "delta": exact["delta"], "mu_star": exact["mu_star"], "by_k": by_k, "rate_check": rate_check}


def run_gate3b_reactive_pacing_gonogo() -> Dict[str, Any]:
    """Realistic Go/No-Go Test: Does full-info offline replay suffer MATERIAL error under
    plausible projected dual-pacing response, and does Suffix-k Windowed Replay fix it?
    """
    cfg = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28, rival_elasticity=1.15)
    incumbent = MixedBehaviorBidder("Incumbent-Mix", (0.36, 0.44, 0.52, 0.60))
    cand_safe = AdaptivePacingBidder("Cand-SafePacing", base_mult=0.64, kp_bud=0.35, kp_cpa=0.30)
    cand_trap = ConstantMultiplierBidder("Cand-AggrTrap-0.84", 0.84)

    def eval_hybrid_k(cand: Any, k: int, n_blocks: int, seed: int) -> Dict[str, float]:
        env = ReactiveFPAExchange(cfg, seed=42)
        rng = np.random.default_rng(seed)
        viols, vals, pens = [], [], []
        n_prefix = cfg.H_cycles - 1
        for _ in range(n_blocks):
            env.reset_block_state(rng)
            # Run incumbent for (n_prefix - k) cycles, candidate for k cycles
            for c in range(n_prefix):
                pol = incumbent if c < (n_prefix - k) else cand
                env.step_cycle(pol, rng, record_telemetry=False)
            # Final cycle H: incumbent logs telemetry, evaluator replays candidate!
            # (Theorem 3 exact: because within-cycle rival thresholds depend only on X_H!)
            log_H = env.step_cycle(incumbent, rng, record_telemetry=True)
            rep_H = replay_cycle_full_info(cand, log_H, cfg, policy_rng=rng)
            viols.append(rep_H["cpa_viol"])
            vals.append(rep_H["norm_value"])
            pens.append(rep_H["pen_value"])
        return {
            "cpa_viol": float(np.mean(viols)),
            "cpa_viol_se": float(np.std(viols, ddof=1) / np.sqrt(n_blocks)),
            "norm_value": float(np.mean(vals)),
            "pen_value": float(np.mean(pens)),
        }

    # Exact target mu_* corresponds to k = H - 1 = 7 (all 7 prefix cycles under candidate + final cycle!)
    results: Dict[str, Any] = {}
    for cand in [cand_safe, cand_trap]:
        gt = eval_hybrid_k(cand, k=cfg.H_cycles - 1, n_blocks=500, seed=9001)
        curve = []
        for k in [0, 1, 2, 3, 4, 5, 7]:
            st = eval_hybrid_k(cand, k=k, n_blocks=300, seed=5000 + 100 * k)
            st["k"] = k
            st["abs_err_cpa_viol"] = abs(st["cpa_viol"] - gt["cpa_viol"])
            st["signed_err_cpa_viol"] = st["cpa_viol"] - gt["cpa_viol"]
            st["abs_err_norm_val"] = abs(st["norm_value"] - gt["norm_value"])
            curve.append(st)
        results[cand.name] = {"ground_truth_k7": gt, "suffix_curve": curve}

    return {"config": cfg.__dict__, "candidates": results}


def main() -> None:
    t0 = time.time()
    print("=== Gate 1: Theorem 1 Exogenous Own-Budget Replay ===", flush=True)
    g1 = run_gate1_exogenous_replay()
    print(f"  PASS={g1['PASS']} | max_spend_diff={g1['max_pointwise_diff_spend']:.2e} | max_viol_diff={g1['max_pointwise_diff_cpa_viol']:.2e}", flush=True)

    print("\n=== Gate 2: Theorem 2 Exact (H-1) Exponential Separation ===", flush=True)
    g2 = run_gate2_thm2_separation()
    for r in g2["by_H"]:
        print(
            f"  H={r['H']} | Inf(PerRound)={r['emp_inf_per']:6.1f} vs Inf(Block)={r['emp_inf_blk']:6.1f} "
            f"| TV(Per)={r['exact_tv_per']:.3f} vs TV(Blk)={r['exact_tv_blk']:.3f} "
            f"| CS_Width(Per)={r['betting_cs_width_per']:.3f} vs (Blk)={r['betting_cs_width_blk']:.3f}",
            flush=True,
        )

    print("\n=== Gate 3A: Theorem 3 Exact Shift-Register Two-Market Benchmark ===", flush=True)
    g3a = run_gate3a_shift_register()
    print(f"  mu_star(m=0)={g3a['mu_star'][0]:.5f}, mu_star(m=1)={g3a['mu_star'][1]:.5f}, Delta={g3a['delta']:.5f}", flush=True)
    for r in g3a["by_k"]:
        print(f"  k={r['k']} | m1 exact={r['exact_m1']:.4f} emp={r['emp_m1']:.4f} | bias exact={r['exact_bias_m1']:.4f} emp={r['emp_bias_m1']:.4f}", flush=True)
    for kname, v in g3a["rate_check"].items():
        print(f"  [{kname:22s}] gate_rate={v['gate_hit_rate']:.4f} (exp={v['expected_gate_rate']:.4f}) | emp_diff={v['emp_diff_m1_minus_m0']:+.4f} (true Delta={v['true_delta']:.4f})", flush=True)

    print("\n=== Gate 3B: Realistic Reactive Dual-Pacing Exchange Go/No-Go ===", flush=True)
    g3b = run_gate3b_reactive_pacing_gonogo()
    for cname, cd in g3b["candidates"].items():
        gt = cd["ground_truth_k7"]
        print(f"  Candidate {cname}: True H=8 CPA Viol={gt['cpa_viol']:.3f} (SE={gt['cpa_viol_se']:.3f}), Val={gt['norm_value']:.3f}", flush=True)
        for pt in cd["suffix_curve"]:
            print(f"    k={pt['k']} | CPA_Viol={pt['cpa_viol']:.3f} (signed_err={pt['signed_err_cpa_viol']:+.3f}) | Val={pt['norm_value']:.3f} (err={pt['abs_err_norm_val']:.3f})", flush=True)

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gonogo_validation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"gate1": g1, "gate2": g2, "gate3a": g3a, "gate3b": g3b}, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
