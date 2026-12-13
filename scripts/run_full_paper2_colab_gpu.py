"""Full Publication-Grade Colab GPU Benchmark for Paper #2 (`ReplayCert-Bid`, NeurIPS 2027).

Runs ALL neural training on CUDA GPU (NVIDIA L4 / A100 / H100) and parallelizes
multi-cycle auction evaluation across CPU cores:
  1. Benchmark A (`ReactiveFPA-6`, 3 seeds): BC-MLP, IQL (High-Vol), DT (High-RTG),
     DT (CPA-Aware), and Tuned-Pacing across Exogenous (eta=0) & Reactive (eta=0.28)
     markets comparing Offline Replay (k=0), Per-Round Prefix, Suffix-k=2,
     Suffix-k=4 (unpadded & Theorem 3 padded +b_4), and Whole-Block (k=7) Betting CS.
  2. Benchmark B (`AuctionNet-48`, 3 seeds): Faithful 48-advertiser, 3-slot first-price
     continuing auction benchmark aligned with `alimama-tech/AuctionNet` (Su et al., 2024),
     directly auditing static `OfflineEnv` replay vs Suffix-k & Whole-Block certification!
  3. Bias-Exposure-Width Pareto Sweep (k = 0..7) on DT (High-RTG) & IQL (High-Vol) in
     both ReactiveFPA-6 and AuctionNet-48 (plus exact CRN carryover bias audit b_k).
  4. 40-Replication Coverage Audit (delta = 0.05, nominal >= 95%) comparing Offline Replay,
     Unpadded Suffix-k=4, Theorem-3 Padded Suffix-k=4 (+b_4), and Whole-Block (k=7).
"""
from __future__ import annotations

import base64
import gzip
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
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replaycert.auctionnet_env import (
    AuctionNet48Config,
    AuctionNet48ContinuingEnv,
    replay_auctionnet_full_info,
)
from replaycert.evaluators import BettingCS
from replaycert.neural_bidders import (
    BCMLPBidder,
    DecisionTransformerBidder,
    IQLBidder,
    extract_dataset_from_cycles,
)
from replaycert.theory_envs import (
    AdaptivePacingBidder,
    MixedBehaviorBidder,
    ReactiveAuctionConfig,
    ReactiveFPAExchange,
    replay_cycle_full_info,
)


def _make_env_and_replay(market_type: str, cfg_dict: Dict[str, Any]):
    if market_type == "reactive_fpa6":
        cfg = ReactiveAuctionConfig(**cfg_dict)
        return ReactiveFPAExchange(cfg, seed=42), cfg, replay_cycle_full_info
    elif market_type == "auctionnet_48":
        cfg = AuctionNet48Config(**cfg_dict)
        return AuctionNet48ContinuingEnv(cfg, seed=48), cfg, replay_auctionnet_full_info
    raise ValueError(market_type)


def _serialize_bidder(bidder: Any) -> Dict[str, Any]:
    if isinstance(bidder, AdaptivePacingBidder):
        return {
            "cls": "pacing", "name": bidder.name,
            "base_mult": bidder.base_mult, "kp_bud": bidder.kp_bud, "kp_cpa": bidder.kp_cpa,
        }
    if isinstance(bidder, BCMLPBidder):
        return {
            "cls": "bc", "name": bidder.name,
            "obs_mean": bidder.obs_mean, "obs_std": bidder.obs_std,
            "state_dict": {k: v.detach().cpu() for k, v in bidder.model.state_dict().items()},
        }
    if isinstance(bidder, IQLBidder):
        return {
            "cls": "iql", "name": bidder.name,
            "obs_mean": bidder.obs_mean, "obs_std": bidder.obs_std,
            "state_dict": {k: v.detach().cpu() for k, v in bidder.pi.state_dict().items()},
        }
    if isinstance(bidder, DecisionTransformerBidder):
        return {
            "cls": "dt", "name": bidder.name,
            "target_rtg": bidder.target_rtg, "value_norm_cap": bidder.value_norm_cap,
            "obs_mean": bidder.obs_mean, "obs_std": bidder.obs_std,
            "state_dict": {k: v.detach().cpu() for k, v in bidder.model.state_dict().items()},
        }
    raise ValueError(type(bidder))


def _deserialize_bidder(spec: Dict[str, Any]) -> Any:
    torch.set_num_threads(1)
    cls = spec["cls"]
    if cls == "pacing":
        return AdaptivePacingBidder(spec["name"], spec["base_mult"], spec["kp_bud"], spec["kp_cpa"])
    if cls == "bc":
        b = BCMLPBidder(spec["name"], hidden=128, device="cpu")
        b.obs_mean = spec["obs_mean"]
        b.obs_std = spec["obs_std"]
        b.model.load_state_dict(spec["state_dict"])
        b.model.eval()
        return b
    if cls == "iql":
        b = IQLBidder(spec["name"], hidden=128, device="cpu")
        b.obs_mean = spec["obs_mean"]
        b.obs_std = spec["obs_std"]
        b.pi.load_state_dict(spec["state_dict"])
        b.pi.eval()
        return b
    if cls == "dt":
        b = DecisionTransformerBidder(
            spec["name"], target_rtg=spec["target_rtg"],
            d_model=64, n_heads=4, n_layers=3,
            value_norm_cap=spec["value_norm_cap"], device="cpu",
        )
        b.obs_mean = spec["obs_mean"]
        b.obs_std = spec["obs_std"]
        b.model.load_state_dict(spec["state_dict"])
        b.model.eval()
        return b
    raise ValueError(cls)


def collect_training_trajectories(
    market_type: str,
    cfg_dict: Dict[str, Any],
    shades: Tuple[float, ...],
    n_cycles: int = 1400,
    seed: int = 123,
) -> List[Dict[str, Any]]:
    env, _, _ = _make_env_and_replay(market_type, cfg_dict)
    rng = np.random.default_rng(seed)
    behavior = MixedBehaviorBidder("ProdLog-Mix", shades=shades)
    cycles = []
    env.reset_block_state(rng)
    for c in range(n_cycles):
        if c % 12 == 0:
            env.reset_block_state(rng)
        cycles.append(env.step_cycle(behavior, rng, record_telemetry=True))
    return cycles


def train_neural_suite_gpu(
    market_type: str,
    cfg_dict: Dict[str, Any],
    seed: int,
    device: str,
) -> List[Dict[str, Any]]:
    """Train all 4 PyTorch neural auto-bidders on CUDA GPU + Tuned-Pacing for one seed."""
    vcap = float(cfg_dict["value_norm_cap"])
    if market_type == "reactive_fpa6":
        shades = (0.32, 0.44, 0.56, 0.70, 0.86, 1.04)
        pacing_spec = _serialize_bidder(AdaptivePacingBidder("Tuned-Pacing", base_mult=0.76, kp_bud=0.35, kp_cpa=0.30))
        dt_hi_rtg, dt_lo_rtg = 0.90, 0.45
    else:
        shades = (0.36, 0.48, 0.60, 0.74, 0.90, 1.08)
        pacing_spec = _serialize_bidder(AdaptivePacingBidder("Tuned-Pacing", base_mult=0.80, kp_bud=0.35, kp_cpa=0.30))
        dt_hi_rtg, dt_lo_rtg = 0.88, 0.42

    cycles = collect_training_trajectories(market_type, cfg_dict, shades=shades, n_cycles=1400, seed=100 * seed + 23)
    ds_raw = extract_dataset_from_cycles(cycles, cpa_penalty_weight=0.0, value_norm_cap=vcap)
    ds_pen = extract_dataset_from_cycles(cycles, cpa_penalty_weight=0.45, value_norm_cap=vcap)

    bc = BCMLPBidder("BC-MLP", hidden=128, device=device)
    bc.fit(ds_raw, epochs=25, batch_size=256, lr=1e-3, seed=10 * seed + 1)

    iql = IQLBidder("IQL (High-Vol)", hidden=128, expectile=0.85, temp=5.0, device=device)
    iql.fit(ds_raw, epochs=35, batch_size=256, lr=1e-3, seed=10 * seed + 2)

    dt_high = DecisionTransformerBidder(
        "DT (High-RTG)", target_rtg=dt_hi_rtg, d_model=64, n_heads=4, n_layers=3, value_norm_cap=vcap, device=device
    )
    dt_high.fit(ds_raw, epochs=40, batch_size=64, lr=2e-3, seed=10 * seed + 3)

    dt_safe = DecisionTransformerBidder(
        "DT (CPA-Aware)", target_rtg=dt_lo_rtg, d_model=64, n_heads=4, n_layers=3, value_norm_cap=vcap, device=device
    )
    dt_safe.fit(ds_pen, epochs=40, batch_size=64, lr=2e-3, seed=10 * seed + 4)

    return [
        pacing_spec,
        _serialize_bidder(bc),
        _serialize_bidder(dt_safe),
        _serialize_bidder(iql),
        _serialize_bidder(dt_high),
    ]


def _audit_suffix_bias_crn(
    env: Any,
    cfg: Any,
    replay_fn: Any,
    bidder: Any,
    incumbent: Any,
    k: int,
    n_pairs: int = 120,
    seed: int = 999,
) -> Dict[str, float]:
    """Direct CRN carryover bias audit for Suffix-k vs full-candidate H-cycle deployment."""
    n_prefix = cfg.H_cycles - 1
    if k >= n_prefix:
        return {"abs_bias": 0.0, "se": 0.0, "ucb95": 0.0}
    env_full, _, _ = _make_env_and_replay(
        "auctionnet_48" if isinstance(cfg, AuctionNet48Config) else "reactive_fpa6", asdict(cfg)
    )
    diffs = []
    for i in range(n_pairs):
        r1 = np.random.default_rng(seed + i)
        r2 = np.random.default_rng(seed + i)
        rp1 = np.random.default_rng(seed + 50000 + i)
        rp2 = np.random.default_rng(seed + 50000 + i)
        ri = np.random.default_rng(seed + 90000 + i)
        env.reset_block_state(r1)
        env_full.reset_block_state(r2)
        for c in range(n_prefix):
            use_c = c >= n_prefix - k
            env.step_cycle(bidder if use_c else incumbent, r1, policy_rng=(rp1 if use_c else ri), record_telemetry=False)
            env_full.step_cycle(bidder, r2, policy_rng=rp2, record_telemetry=False)
        log_H = env.step_cycle(incumbent, r1, policy_rng=ri, record_telemetry=True)
        rep_H = replay_fn(bidder, log_H, cfg, policy_rng=np.random.default_rng(seed + 70000 + i))
        dep_H = env_full.step_cycle(bidder, r2, policy_rng=np.random.default_rng(seed + 70000 + i), record_telemetry=False)
        diffs.append(rep_H["cpa_viol"] - dep_H["cpa_viol"])
    arr = np.asarray(diffs, dtype=np.float64)
    ab = float(abs(np.mean(arr)))
    se = float(np.std(arr, ddof=1) / math.sqrt(n_pairs))
    return {"abs_bias": ab, "se": se, "ucb95": ab + 2.0 * se}


def _eval_one_bidder_task(args: Tuple) -> Tuple[str, int, str, Dict[str, Any]]:
    market_type, seed_idx, mode_tag, cfg_dict, bidder_spec, inc_shades, n_blocks, q, n_gt, base_seed = args
    env, cfg, replay_fn = _make_env_and_replay(market_type, cfg_dict)
    bidder = _deserialize_bidder(bidder_spec)
    incumbent = MixedBehaviorBidder("Incumbent-Cons", shades=inc_shades)
    n_prefix = cfg.H_cycles - 1

    # 1) Ground Truth (full H-cycle candidate deployment)
    rng_gt = np.random.default_rng(base_seed + 1)
    gt_viols, gt_vals = [], []
    for _ in range(n_gt):
        env.reset_block_state(rng_gt)
        for _c in range(n_prefix):
            env.step_cycle(bidder, rng_gt, record_telemetry=False)
        oH = env.step_cycle(bidder, rng_gt, record_telemetry=False)
        gt_viols.append(oH["cpa_viol"])
        gt_vals.append(oH["norm_value"])
    true_viol = float(np.mean(gt_viols))
    true_val = float(np.mean(gt_vals))

    # Audit b_4 for Theorem 3 padded Suffix-k=4 (0 if exogenous!)
    if cfg.rival_eta > 0.0:
        b4_info = _audit_suffix_bias_crn(env, cfg, replay_fn, bidder, incumbent, k=4, n_pairs=120, seed=base_seed + 777)
        b4_pad = math.ceil(b4_info["ucb95"] * 200.0) / 200.0
    else:
        b4_info = {"abs_bias": 0.0, "se": 0.0, "ucb95": 0.0}
        b4_pad = 0.0

    eval_specs = [
        ("Offline Replay (k=0)", "suffix", 0, 1.0, 0.0),
        ("Per-Round Prefix (q=0.25)", "per_round", n_prefix, q, 0.0),
        ("Suffix-k=2 (unpadded)", "suffix", 2, q, 0.0),
        ("Suffix-k=4 (unpadded)", "suffix", 4, q, 0.0),
        ("Suffix-k=4 (Thm 3 +b_4)", "suffix", 4, q, b4_pad),
        ("Whole-Block (k=7, q=0.25)", "suffix", n_prefix, q, 0.0),
    ]
    out_evals: Dict[str, Any] = {}
    # Share exact block realizations between unpadded and padded Suffix-k=4!
    cache_s4 = None
    for idx_e, (ename, emode, k_len, q_use, b_pad) in enumerate(eval_specs):
        if ename == "Suffix-k=4 (Thm 3 +b_4)" and cache_s4 is not None:
            ys_v, ys_val, n_acc, cand_cyc = cache_s4
            cs_v = BettingCS(delta=0.05, bias=b_pad)
            cs_val = BettingCS(delta=0.05, bias=b_pad)
            for yv, yval in zip(ys_v, ys_val):
                cs_v.update(yv)
                cs_val.update(yval)
        else:
            rng_e = np.random.default_rng(base_seed + 100 * (idx_e + 1))
            cs_v = BettingCS(delta=0.05, bias=b_pad)
            cs_val = BettingCS(delta=0.05, bias=b_pad)
            n_acc = 0
            cand_cyc = 0
            ys_v, ys_val = [], []
            for _ in range(n_blocks):
                env.reset_block_state(rng_e)
                if emode == "per_round":
                    coins = (rng_e.random(n_prefix) < q_use).astype(np.int8)
                    for c in range(n_prefix):
                        pol = bidder if coins[c] == 1 else incumbent
                        cand_cyc += int(coins[c])
                        env.step_cycle(pol, rng_e, record_telemetry=False)
                    log_H = env.step_cycle(incumbent, rng_e, record_telemetry=True)
                    if np.all(coins == 1):
                        rep_H = replay_fn(bidder, log_H, cfg, policy_rng=rng_e)
                        cs_v.update(rep_H["cpa_viol"])
                        cs_val.update(rep_H["norm_value"])
                        n_acc += 1
                else:
                    do_cand = True if k_len == 0 else (rng_e.random() < q_use)
                    for c in range(n_prefix):
                        use_c = do_cand and (c >= n_prefix - k_len)
                        pol = bidder if use_c else incumbent
                        cand_cyc += int(use_c)
                        env.step_cycle(pol, rng_e, record_telemetry=False)
                    log_H = env.step_cycle(incumbent, rng_e, record_telemetry=True)
                    if do_cand:
                        rep_H = replay_fn(bidder, log_H, cfg, policy_rng=rng_e)
                        cs_v.update(rep_H["cpa_viol"])
                        cs_val.update(rep_H["norm_value"])
                        ys_v.append(rep_H["cpa_viol"])
                        ys_val.append(rep_H["norm_value"])
                        n_acc += 1
            if ename == "Suffix-k=4 (unpadded)":
                cache_s4 = (ys_v, ys_val, n_acc, cand_cyc)

        est_v = cs_v.mean if n_acc > 0 else float("nan")
        out_evals[ename] = {
            "n_accepted": n_acc,
            "cand_exposure_frac": cand_cyc / float(n_blocks * n_prefix),
            "bias_pad": b_pad,
            "est_cpa_viol": est_v,
            "signed_err_cpa_viol": (est_v - true_viol) if n_acc > 0 else float("nan"),
            "abs_err_cpa_viol": abs(est_v - true_viol) if n_acc > 0 else float("nan"),
            "cs_lo": cs_v.lo,
            "cs_hi": cs_v.hi,
            "cs_width": cs_v.width,
            "covered_true_viol": bool(cs_v.lo <= true_viol <= cs_v.hi),
            "est_norm_val": cs_val.mean if n_acc > 0 else float("nan"),
            "covered_true_val": bool(cs_val.lo <= true_val <= cs_val.hi),
        }

    return (
        market_type, seed_idx, f"{mode_tag}::{bidder.name}",
        {
            "bidder": bidder.name,
            "mode": mode_tag,
            "seed": seed_idx,
            "true_cpa_viol": true_viol,
            "true_norm_val": true_val,
            "b4_audit": b4_info,
            "evaluators": out_evals,
        },
    )


def _pareto_k_task(args: Tuple) -> Tuple[str, str, int, Dict[str, Any]]:
    market_type, cfg_dict, bidder_spec, inc_shades, k, n_blocks, q, true_viol, base_seed = args
    env, cfg, replay_fn = _make_env_and_replay(market_type, cfg_dict)
    bidder = _deserialize_bidder(bidder_spec)
    incumbent = MixedBehaviorBidder("Incumbent-Cons", shades=inc_shades)
    n_prefix = cfg.H_cycles - 1

    bk_info = _audit_suffix_bias_crn(env, cfg, replay_fn, bidder, incumbent, k=k, n_pairs=160, seed=base_seed + 3000 + 37 * k)
    bk_pad = math.ceil(bk_info["ucb95"] * 200.0) / 200.0 if k < n_prefix else 0.0

    rng_e = np.random.default_rng(base_seed + 100 * k)
    cs_unpad = BettingCS(delta=0.05, bias=0.0)
    cs_pad = BettingCS(delta=0.05, bias=bk_pad)
    n_acc = 0
    cand_cyc = 0
    for _ in range(n_blocks):
        env.reset_block_state(rng_e)
        do_cand = True if k == 0 else (rng_e.random() < q)
        for c in range(n_prefix):
            use_c = do_cand and (c >= n_prefix - k)
            pol = bidder if use_c else incumbent
            cand_cyc += int(use_c)
            env.step_cycle(pol, rng_e, record_telemetry=False)
        log_H = env.step_cycle(incumbent, rng_e, record_telemetry=True)
        if do_cand:
            rep_H = replay_fn(bidder, log_H, cfg, policy_rng=rng_e)
            cs_unpad.update(rep_H["cpa_viol"])
            cs_pad.update(rep_H["cpa_viol"])
            n_acc += 1
    return (
        market_type, bidder.name, k,
        {
            "k": k,
            "cand_exposure_frac": cand_cyc / float(n_blocks * n_prefix),
            "n_accepted": n_acc,
            "crn_abs_bias": bk_info["abs_bias"],
            "crn_ucb95": bk_info["ucb95"],
            "bk_pad": bk_pad,
            "est_cpa_viol": cs_unpad.mean,
            "abs_err": abs(cs_unpad.mean - true_viol),
            "unpad_width": cs_unpad.width,
            "unpad_covered": bool(cs_unpad.lo <= true_viol <= cs_unpad.hi),
            "pad_width": cs_pad.width,
            "pad_covered": bool(cs_pad.lo <= true_viol <= cs_pad.hi),
        },
    )


def _coverage_rep_task(args: Tuple) -> Dict[str, Any]:
    rep_id, cfg_dict, bidder_spec, inc_shades, true_viol, b4_pad, n_blocks, q = args
    env, cfg, replay_fn = _make_env_and_replay("reactive_fpa6", cfg_dict)
    bidder = _deserialize_bidder(bidder_spec)
    incumbent = MixedBehaviorBidder("Incumbent-Cons", shades=inc_shades)
    n_prefix = cfg.H_cycles - 1

    res = {}
    for pname, k_len, q_use, pad_list in [
        ("Offline (k=0)", 0, 1.0, [("Offline Replay (k=0)", 0.0)]),
        ("Suffix-k=4", 4, q, [("Suffix-k=4 (unpadded)", 0.0), ("Suffix-k=4 (Thm 3 +b_4)", b4_pad)]),
        ("Whole-Block (k=7)", n_prefix, q, [("Whole-Block (k=7)", 0.0)]),
    ]:
        rng = np.random.default_rng(770000 + rep_id * 101 + k_len * 13)
        css = {label: BettingCS(delta=0.05, bias=bp) for label, bp in pad_list}
        for _ in range(n_blocks):
            env.reset_block_state(rng)
            do_cand = True if k_len == 0 else (rng.random() < q_use)
            for c in range(n_prefix):
                use_c = do_cand and (c >= n_prefix - k_len)
                env.step_cycle(bidder if use_c else incumbent, rng, record_telemetry=False)
            log_H = env.step_cycle(incumbent, rng, record_telemetry=True)
            if do_cand:
                rep_H = replay_fn(bidder, log_H, cfg, policy_rng=rng)
                for cs in css.values():
                    cs.update(rep_H["cpa_viol"])
        for label, cs in css.items():
            res[label] = {
                "covered": float(cs.lo <= true_viol <= cs.hi),
                "width": cs.width,
                "abs_err": abs(cs.mean - true_viol),
            }
    return res


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    n_workers = min(10, os.cpu_count() or 4)
    print(f"[ReplayCert-FullGPU] Device={device} ({gpu_name}) | PyTorch={torch.__version__} | CPU workers={n_workers}", flush=True)

    markets = {
        "reactive_fpa6": {
            "react_cfg": asdict(ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28, rival_elasticity=1.15)),
            "exog_cfg": asdict(ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.0, rival_elasticity=1.15)),
            "inc_shades": (0.35, 0.42, 0.50, 0.56),
        },
        "auctionnet_48": {
            "react_cfg": asdict(AuctionNet48Config(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.30, rival_elasticity=1.25)),
            "exog_cfg": asdict(AuctionNet48Config(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.0, rival_elasticity=1.25)),
            "inc_shades": (0.38, 0.46, 0.54, 0.62),
        },
    }

    # 1) Train all neural auto-bidders across 3 seeds x 2 markets on CUDA GPU
    seeds = [1, 2, 3]
    trained: Dict[str, Dict[int, List[Dict[str, Any]]]] = {m: {} for m in markets}
    print(f"\n[Stage 1/4] Training 4 neural auto-bidders x 3 seeds x 2 markets on {gpu_name}...", flush=True)
    t_tr = time.time()
    for mname, minfo in markets.items():
        for s in seeds:
            trained[mname][s] = train_neural_suite_gpu(mname, minfo["react_cfg"], seed=s, device=device)
            print(f"  Trained {mname} seed={s} (BC-MLP, IQL, DT-High, DT-Safe)", flush=True)
    print(f"  Stage 1 training done in {time.time() - t_tr:.1f}s!", flush=True)

    # 2) Parallel evaluation across ALL 3 seeds x 2 markets x 5 bidders (Reactive + Exogenous control!)
    print(f"\n[Stage 2/4] Parallel multi-seed evaluation (Reactive + Exogenous Control, H=8, q=0.25, N=360 blocks/seed)...", flush=True)
    t_ev = time.time()
    eval_tasks = []
    for mname, minfo in markets.items():
        for s in seeds:
            for b_idx, bspec in enumerate(trained[mname][s]):
                # Reactive evaluation (all 5 bidders x 3 seeds)
                eval_tasks.append((
                    mname, s, "reactive", minfo["react_cfg"], bspec, minfo["inc_shades"],
                    360, 0.25, 400, 10000 * s + 500 * b_idx + (100000 if mname == "auctionnet_48" else 0),
                ))
                # Exogenous control (seed 1-3 for DT-High & IQL to confirm Thm 1 exactness!)
                if bspec["name"] in ("DT (High-RTG)", "IQL (High-Vol)", "Tuned-Pacing"):
                    eval_tasks.append((
                        mname, s, "exogenous", minfo["exog_cfg"], bspec, minfo["inc_shades"],
                        360, 0.25, 400, 20000 * s + 500 * b_idx + (200000 if mname == "auctionnet_48" else 0),
                    ))

    raw_eval_results: Dict[str, Dict[str, List[Dict[str, Any]]]] = {m: {} for m in markets}
    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
        for mname, s, tag, payload in ex.map(_eval_one_bidder_task, eval_tasks):
            raw_eval_results[mname].setdefault(tag, []).append(payload)
    print(f"  Stage 2 evaluation done in {time.time() - t_ev:.1f}s!", flush=True)

    # Aggregate 3-seed tables & print cleanly
    agg_tables: Dict[str, Any] = {}
    for mname in markets:
        agg_tables[mname] = {"reactive": {}, "exogenous": {}}
        print(f"\n=== MARKET: {mname} (3-Seed Aggregated, N=360 blocks/seed, q=0.25) ===", flush=True)
        for mode_tag in ("reactive", "exogenous"):
            for tag, rows in sorted(raw_eval_results[mname].items()):
                if not tag.startswith(f"{mode_tag}::"):
                    continue
                bname = rows[0]["bidder"]
                true_v = float(np.mean([r["true_cpa_viol"] for r in rows]))
                true_val = float(np.mean([r["true_norm_val"] for r in rows]))
                ev_agg = {}
                for ename in rows[0]["evaluators"].keys():
                    evs = [r["evaluators"][ename] for r in rows]
                    valid_errs = [e["signed_err_cpa_viol"] for e in evs if not math.isnan(e["signed_err_cpa_viol"])]
                    valid_abs = [e["abs_err_cpa_viol"] for e in evs if not math.isnan(e["abs_err_cpa_viol"])]
                    ev_agg[ename] = {
                        "mean_n_acc": float(np.mean([e["n_accepted"] for e in evs])),
                        "mean_exp": float(np.mean([e["cand_exposure_frac"] for e in evs])),
                        "mean_bias_pad": float(np.mean([e["bias_pad"] for e in evs])),
                        "mean_est_viol": float(np.nanmean([e["est_cpa_viol"] for e in evs])) if valid_errs else float("nan"),
                        "mean_signed_err": float(np.mean(valid_errs)) if valid_errs else float("nan"),
                        "mean_abs_err": float(np.mean(valid_abs)) if valid_abs else float("nan"),
                        "mean_cs_width": float(np.mean([e["cs_width"] for e in evs])),
                        "cov_rate": float(np.mean([float(e["covered_true_viol"]) for e in evs])),
                        "cov_count": f"{sum(int(e['covered_true_viol']) for e in evs)}/{len(evs)}",
                    }
                agg_tables[mname][mode_tag][bname] = {
                    "true_cpa_viol": true_v, "true_norm_val": true_val,
                    "per_seed": rows, "evaluators": ev_agg,
                }
                if mode_tag == "reactive":
                    print(f"\n  [{bname}] TrueViol={true_v:.3f} | TrueVal={true_val:.3f}", flush=True)
                    for en, d in ev_agg.items():
                        print(
                            f"    {en:26s} | n={d['mean_n_acc']:5.1f} | exp={d['mean_exp']:.2f} | pad={d['mean_bias_pad']:.3f} "
                            f"| est={d['mean_est_viol']:.3f} (err={d['mean_signed_err']:+.3f}) | w={d['mean_cs_width']:.3f} | cov={d['cov_count']}",
                            flush=True,
                        )
                else:
                    d0 = ev_agg["Offline Replay (k=0)"]
                    print(
                        f"  [EXOG CONTROL {bname:14s}] TrueViol={true_v:.3f} | OfflineReplay(k=0)={d0['mean_est_viol']:.3f} "
                        f"(err={d0['mean_signed_err']:+.3f}) | w={d0['mean_cs_width']:.3f} | cov={d0['cov_count']}",
                        flush=True,
                    )

    # 3) Full k=0..7 Pareto Sweep on Seed-1 DT (High-RTG) & IQL (High-Vol) in BOTH markets
    print(f"\n[Stage 3/4] Running k=0..7 Bias-Exposure-Width Pareto sweep in both markets...", flush=True)
    t_par = time.time()
    pareto_tasks = []
    for mname, minfo in markets.items():
        for bspec in trained[mname][1]:
            if bspec["name"] in ("DT (High-RTG)", "IQL (High-Vol)"):
                tv = agg_tables[mname]["reactive"][bspec["name"]]["per_seed"][0]["true_cpa_viol"]
                for k in range(8):
                    pareto_tasks.append((
                        mname, minfo["react_cfg"], bspec, minfo["inc_shades"], k, 360, 0.25, tv,
                        500000 + (100000 if mname == "auctionnet_48" else 0) + (50000 if "IQL" in bspec["name"] else 0),
                    ))
    pareto_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {m: {} for m in markets}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
        for mname, bname, k, row in ex.map(_pareto_k_task, pareto_tasks):
            pareto_out[mname].setdefault(bname, []).append(row)
    for mname in pareto_out:
        for bname in pareto_out[mname]:
            pareto_out[mname][bname].sort(key=lambda x: x["k"])
    print(f"  Stage 3 Pareto sweep done in {time.time() - t_par:.1f}s!", flush=True)

    # 4) 40-Replication Empirical Coverage Audit (nominal >= 95% at delta=0.05) on ReactiveFPA-6
    print(f"\n[Stage 4/4] Running 40-replication empirical coverage audit (delta=0.05, nominal >= 95%)...", flush=True)
    t_cov = time.time()
    cov_summary: Dict[str, Any] = {}
    for target_name in ("DT (High-RTG)", "Tuned-Pacing"):
        bspec = [b for b in trained["reactive_fpa6"][1] if b["name"] == target_name][0]
        seed1_row = [r for r in agg_tables["reactive_fpa6"]["reactive"][target_name]["per_seed"] if r["seed"] == 1][0]
        tv = seed1_row["true_cpa_viol"]
        b4_pad = seed1_row["evaluators"]["Suffix-k=4 (Thm 3 +b_4)"]["bias_pad"]
        cov_tasks = [
            (rep, markets["reactive_fpa6"]["react_cfg"], bspec, markets["reactive_fpa6"]["inc_shades"], tv, b4_pad, 280, 0.25)
            for rep in range(40)
        ]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
            rep_rows = list(ex.map(_coverage_rep_task, cov_tasks))
        cov_summary[target_name] = {"true_cpa_viol": tv, "b4_pad": b4_pad, "n_reps": 40, "protocols": {}}
        print(f"  [Coverage Audit: {target_name}, TrueViol={tv:.3f}, b4_pad={b4_pad:.3f}]", flush=True)
        for label in rep_rows[0].keys():
            c_rate = float(np.mean([r[label]["covered"] for r in rep_rows]))
            m_w = float(np.mean([r[label]["width"] for r in rep_rows]))
            m_err = float(np.mean([r[label]["abs_err"] for r in rep_rows]))
            cov_summary[target_name]["protocols"][label] = {
                "coverage_rate": c_rate, "mean_width": m_w, "mean_abs_err": m_err,
            }
            print(f"    {label:26s} | Coverage={c_rate*100:5.1f}% | MeanWidth={m_w:.3f} | MeanAbsErr={m_err:.3f}", flush=True)
    print(f"  Stage 4 coverage audit done in {time.time() - t_cov:.1f}s!", flush=True)

    # Save compact JSON (strip non-JSON if any)
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "full_colab_gpu_benchmark.json"
    final_payload = {
        "device": device,
        "gpu_name": gpu_name,
        "pytorch_version": torch.__version__,
        "elapsed_sec": time.time() - t0,
        "markets": agg_tables,
        "pareto_sweep": pareto_out,
        "coverage_audit_40rep": cov_summary,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)
    # Also emit compact base64-gzipped copy of exact JSON (strip per_seed redundancy for tiny ~4KB transport)
    compact_payload = {
        "device": final_payload["device"],
        "gpu_name": final_payload["gpu_name"],
        "pytorch_version": final_payload["pytorch_version"],
        "elapsed_sec": round(final_payload["elapsed_sec"], 1),
        "markets": {
            m: {
                mode: {
                    b: {
                        "true_cpa_viol": d["true_cpa_viol"],
                        "true_norm_val": d["true_norm_val"],
                        "evaluators": d["evaluators"],
                    }
                    for b, d in md.items()
                }
                for mode, md in mdict.items()
            }
            for m, mdict in agg_tables.items()
        },
        "pareto_sweep": pareto_out,
        "coverage_audit_40rep": cov_summary,
    }
    gz_b64 = base64.b64encode(gzip.compress(json.dumps(compact_payload, separators=(",", ":")).encode("utf-8"))).decode("ascii")
    print(f"\nALL DONE! Saved {out_path} in {time.time() - t0:.1f}s!", flush=True)
    print(f"BEGIN_REPLAYCERT_GZB64\n{gz_b64}\nEND_REPLAYCERT_GZB64", flush=True)


if __name__ == "__main__":
    main()
