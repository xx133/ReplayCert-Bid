"""Unit & Integration Tests for ReplayCert-Bid (Theorems 1–3, AuctionNet-48, Neural Bidders)."""
from __future__ import annotations

import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replaycert.auctionnet_env import AuctionNet48Config, AuctionNet48ContinuingEnv, replay_auctionnet_full_info
from replaycert.criteo_env import Criteo300kConfig, Criteo300kContinuingEnv
from replaycert.evaluators import BettingCS, HoeffdingCS, compute_randomized_audit_pad, select_certified_safe_policy
from replaycert.theory_envs import (
    AdaptivePacingBidder,
    MixedBehaviorBidder,
    ReactiveAuctionConfig,
    ReactiveFPAExchange,
    replay_cycle_full_info,
)

try:
    import torch  # noqa: F401
    from scripts.run_full_paper2_colab_gpu import _eval_one_bidder_task, train_neural_suite_gpu
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def test_theorem1_exactness_both_markets() -> None:
    inc = MixedBehaviorBidder("Inc", (0.38, 0.48, 0.58))
    cand = AdaptivePacingBidder("Pace", 0.80, 0.35, 0.30)

    # ReactiveFPA-6 exogenous
    cfg0 = ReactiveAuctionConfig(rival_eta=0.0)
    e1, e2 = ReactiveFPAExchange(cfg0, seed=42), ReactiveFPAExchange(cfg0, seed=42)
    for b in range(25):
        r1, r2 = np.random.default_rng(100 + b), np.random.default_rng(100 + b)
        ri = np.random.default_rng(9000 + b)
        rp1, rp2 = np.random.default_rng(500 + b), np.random.default_rng(500 + b)
        e1.reset_block_state(r1)
        e2.reset_block_state(r2)
        log = e1.step_cycle(inc, r1, policy_rng=ri, record_telemetry=True)
        dep = e2.step_cycle(cand, r2, policy_rng=rp1, record_telemetry=False)
        rep = replay_cycle_full_info(cand, log, cfg0, policy_rng=rp2)
        assert abs(dep["spend"] - rep["spend"]) < 1e-9
        assert abs(dep["cpa_viol"] - rep["cpa_viol"]) < 1e-12

    # AuctionNet-48 exogenous
    acfg0 = AuctionNet48Config(rival_eta=0.0)
    a1, a2 = AuctionNet48ContinuingEnv(acfg0, seed=48), AuctionNet48ContinuingEnv(acfg0, seed=48)
    for b in range(25):
        r1, r2 = np.random.default_rng(200 + b), np.random.default_rng(200 + b)
        ri = np.random.default_rng(9100 + b)
        rp1, rp2 = np.random.default_rng(600 + b), np.random.default_rng(600 + b)
        a1.reset_block_state(r1)
        a2.reset_block_state(r2)
        log = a1.step_cycle(inc, r1, policy_rng=ri, record_telemetry=True)
        dep = a2.step_cycle(cand, r2, policy_rng=rp1, record_telemetry=False)
        rep = replay_auctionnet_full_info(cand, log, acfg0, policy_rng=rp2)
        assert abs(dep["spend"] - rep["spend"]) < 1e-9
        assert abs(dep["cpa_viol"] - rep["cpa_viol"]) < 1e-12
    print("PASS test_theorem1_exactness_both_markets", flush=True)


def test_betting_cs_validity() -> None:
    rng = np.random.default_rng(42)
    miss = 0
    for _ in range(100):
        cs = BettingCS(delta=0.05, bias=0.0)
        ok = True
        for _t in range(120):
            cs.update(float(rng.random() < 0.35))
            if not (cs.lo <= 0.35 <= cs.hi):
                ok = False
        if not ok:
            miss += 1
    assert miss <= 8, f"Too many CS misses: {miss}/100"
    print(f"PASS test_betting_cs_validity (empirical miscoverage={miss}/100, width={cs.width:.3f})", flush=True)


def test_neural_suite_and_spawn_eval_smoke() -> None:
    if not HAS_TORCH:
        print("SKIP test_neural_suite_and_spawn_eval_smoke (PyTorch not installed locally; runs on Colab GPU)", flush=True)
        return
    for mname, cfg_d, sh in [
        ("reactive_fpa6", asdict(ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28)), (0.35, 0.42, 0.50, 0.56)),
        ("auctionnet_48", asdict(AuctionNet48Config(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.30)), (0.38, 0.46, 0.54, 0.62)),
    ]:
        suite = train_neural_suite_gpu(mname, cfg_d, seed=1, device="cpu")
        tasks = [(mname, 1, "reactive", cfg_d, b, sh, 20, 0.25, 40, 1000 + i) for i, b in enumerate(suite)]
        with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as ex:
            for _, _, _, p in ex.map(_eval_one_bidder_task, tasks):
                ev0 = p["evaluators"]["Offline Replay (k=0)"]
                ev7 = p["evaluators"]["Whole-Block (k=7, q=0.25)"]
                print(
                    f"  {mname:13s} | {p['bidder']:15s} | TrueViol={p['true_cpa_viol']:.3f} TrueVal={p['true_norm_val']:.3f} "
                    f"| Off={ev0['est_cpa_viol']:.3f} (err={ev0['signed_err_cpa_viol']:+.3f}) | WB={ev7['est_cpa_viol']:.3f} cov={ev7['covered_true_viol']}",
                    flush=True,
                )
    print("PASS test_neural_suite_and_spawn_eval_smoke", flush=True)


def test_prop5_audit_and_safe_selector() -> None:
    rng = np.random.default_rng(7)
    diffs = rng.choice([-1.0, 0.0, 1.0], size=80, p=[0.2, 0.6, 0.2])
    aud = compute_randomized_audit_pad(diffs, delta_audit=0.025, n_pairs_tested=2)
    assert 0.0 < aud["b_pad"] <= 1.0
    hcs = HoeffdingCS(delta=0.05, bias=0.0, anytime=True)
    for _ in range(50):
        hcs.update(float(rng.random() < 0.3))
    assert hcs.lo <= hcs.hi
    sel = select_certified_safe_policy(
        {"safe_lo": {"u_r": 0.15, "l_v": 0.30, "mean_v": 0.40},
         "safe_hi": {"u_r": 0.22, "l_v": 0.55, "mean_v": 0.65},
         "unsafe": {"u_r": 0.40, "l_v": 0.90, "mean_v": 0.95}},
        alpha=0.25,
    )
    assert sel == "safe_hi"
    assert select_certified_safe_policy({"u": {"u_r": 0.30, "l_v": 0.8, "mean_v": 0.9}}, alpha=0.25) is None
    print("PASS test_prop5_audit_and_safe_selector", flush=True)


if __name__ == "__main__":
    test_theorem1_exactness_both_markets()
    test_betting_cs_validity()
    test_prop5_audit_and_safe_selector()
    test_neural_suite_and_spawn_eval_smoke()
