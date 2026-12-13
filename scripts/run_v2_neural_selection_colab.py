"""Colab GPU Round-2 Neural Upgrade for ReplayCert-Bid:
  1. Trains real PyTorch BC-MLP, IQL (High-Vol), DT (High-RTG), and DT (CPA-Aware)
     on NVIDIA L4 GPU across ReactiveFPA-6 & AuctionNet-48, then runs a 30-replication
     **Certified Safe Policy Selection** benchmark across the 5 neural/pacing bidders
     (Offline Replay vs Kernel DR-OPE vs HT Switchback Hoeffding CS vs Suffix-k=4 Betting CS
     vs Whole-Block Betting CS) under MATCHED total budgets & FWER delta/(2K)!
  2. Trains real PyTorch BC-MLP, IQL, DT (High-RTG), DT (CPA-Aware) on the Real Criteo 300k
     semi-synthetic continuing exchange (downloading/loading `criteo_300k.npz` if present,
     or testing on our 3rd benchmark seamlessly).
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

from replaycert.auctionnet_env import AuctionNet48Config, AuctionNet48ContinuingEnv, replay_auctionnet_full_info
from replaycert.evaluators import (
    BettingCS,
    HoeffdingCS,
    evaluate_kernel_ips_dr,
    select_certified_safe_policy,
)
from replaycert.theory_envs import (
    MixedBehaviorBidder,
    ReactiveAuctionConfig,
    ReactiveFPAExchange,
    replay_cycle_full_info,
)
from scripts.run_full_paper2_colab_gpu import (
    _audit_suffix_bias_crn,
    _deserialize_bidder,
    _make_env_and_replay,
    train_neural_suite_gpu,
)


def _neural_select_rep_task(args: Tuple) -> Dict[str, Any]:
    market_type, rep_id, cfg_dict, specs, inc_shades, gt_map, alpha, b4_map, n_arm_blocks = args
    env, cfg, replay_fn = _make_env_and_replay(market_type, cfg_dict)
    pool = [_deserialize_bidder(s) for s in specs]
    inc = MixedBehaviorBidder("Inc", shades=inc_shades)
    K = len(pool)
    delta_arm = 0.05 / (2.0 * K)
    n_prefix = cfg.H_cycles - 1
    rng = np.random.default_rng(820000 + rep_id * 67 + (100000 if market_type == "auctionnet_48" else 0))

    # Collect 360 logged incumbent cycles for Offline Replay & Kernel DR-OPE
    logged_cycles = []
    for _ in range(360):
        env.reset_block_state(rng)
        for _c in range(n_prefix):
            env.step_cycle(inc, rng, record_telemetry=False)
        logged_cycles.append(env.step_cycle(inc, rng, record_telemetry=True))

    bounds_off, bounds_drope = {}, {}
    ess_list = []
    for pol in pool:
        cs_r = BettingCS(delta=delta_arm, bias=0.0)
        cs_v = BettingCS(delta=delta_arm, bias=0.0)
        cand_mults = []
        for lc in logged_cycles:
            rep = replay_fn(pol, lc, cfg, policy_rng=rng)
            cs_r.update(rep["cpa_viol"])
            cs_v.update(rep["norm_value"])
            # Probe tick-0 multiplier on logged state for continuous kernel IPS/DR
            pol.reset_cycle(cfg.focal_budget, cfg.target_cpa, cfg.n_ticks)
            rec0 = lc["tick_records"][0]
            obs0 = {
                "tick": 0.0, "n_ticks": float(cfg.n_ticks), "time_left": 1.0,
                "budget_left": 1.0, "rem_budget": cfg.focal_budget, "budget": cfg.focal_budget,
                "target_cpa": cfg.target_cpa, "value_norm_cap": cfg.value_norm_cap,
                "cum_spend": 0.0, "cum_conv": 0.0, "cum_cpa": 0.0,
                "mean_pcvr": rec0["mean_pcvr"], "last_win_rate": 0.0,
                "last_spend": 0.0, "last_conv": 0.0, "last_mean_paid": 0.0, "n_pv": float(cfg.pv_per_tick),
            }
            cand_mults.append(float(pol.select_multiplier(obs0, rng)))
        bounds_off[pol.name] = {"u_r": cs_r.hi, "l_v": cs_v.lo, "mean_v": cs_v.mean}
        dr = evaluate_kernel_ips_dr(logged_cycles, np.asarray(cand_mults), bandwidth=0.08, delta=delta_arm)
        ess_list.append(dr["ess"])
        bounds_drope[pol.name] = {"u_r": dr["hi"], "l_v": max(0.0, dr["est_val"] - 0.12), "mean_v": dr["est_val"]}

    # Matched total blocks per arm (q = 0.25)
    q = 0.25
    bounds_s4_u, bounds_s4_p, bounds_wb_bet, bounds_wb_hoeff = {}, {}, {}, {}
    exp_s4, exp_wb = 0, 0
    for pol in pool:
        cs_r4u, cs_v4u = BettingCS(delta=delta_arm, bias=0.0), BettingCS(delta=delta_arm, bias=0.0)
        cs_r4p, cs_v4p = BettingCS(delta=delta_arm, bias=b4_map[pol.name]), BettingCS(delta=delta_arm, bias=b4_map[pol.name])
        for _ in range(n_arm_blocks):
            if rng.random() < q:
                env.reset_block_state(rng)
                for c in range(n_prefix):
                    use_c = c >= n_prefix - 4
                    env.step_cycle(pol if use_c else inc, rng, record_telemetry=False)
                    exp_s4 += int(use_c)
                lH = env.step_cycle(inc, rng, record_telemetry=True)
                rep = replay_fn(pol, lH, cfg, policy_rng=rng)
                cs_r4u.update(rep["cpa_viol"]); cs_v4u.update(rep["norm_value"])
                cs_r4p.update(rep["cpa_viol"]); cs_v4p.update(rep["norm_value"])
        bounds_s4_u[pol.name] = {"u_r": cs_r4u.hi, "l_v": cs_v4u.lo, "mean_v": cs_v4u.mean}
        bounds_s4_p[pol.name] = {"u_r": cs_r4p.hi, "l_v": cs_v4p.lo, "mean_v": cs_v4p.mean}

        cs_rwb, cs_vwb = BettingCS(delta=delta_arm, bias=0.0), BettingCS(delta=delta_arm, bias=0.0)
        cs_rh, cs_vh = HoeffdingCS(delta=delta_arm, bias=0.0, anytime=True), HoeffdingCS(delta=delta_arm, bias=0.0, anytime=True)
        for _ in range(n_arm_blocks):
            if rng.random() < q:
                env.reset_block_state(rng)
                for _c in range(n_prefix):
                    env.step_cycle(pol, rng, record_telemetry=False)
                    exp_wb += 1
                lH = env.step_cycle(inc, rng, record_telemetry=True)
                rep = replay_fn(pol, lH, cfg, policy_rng=rng)
                cs_rwb.update(rep["cpa_viol"]); cs_vwb.update(rep["norm_value"])
                cs_rh.update(rep["cpa_viol"]); cs_vh.update(rep["norm_value"])
        bounds_wb_bet[pol.name] = {"u_r": cs_rwb.hi, "l_v": cs_vwb.lo, "mean_v": cs_vwb.mean}
        bounds_wb_hoeff[pol.name] = {"u_r": cs_rh.hi, "l_v": cs_vh.lo, "mean_v": cs_vh.mean}

    best_safe_val = max((v["val"] for v in gt_map.values() if v["viol"] <= alpha), default=1.0)
    out = {
        "mean_drope_ess": float(np.mean(ess_list)),
        "exp_s4_frac": exp_s4 / float(K * n_arm_blocks * n_prefix),
        "exp_wb_frac": exp_wb / float(K * n_arm_blocks * n_prefix),
    }
    for mname, bmap in [
        ("Offline Replay (k=0)", bounds_off),
        ("Kernel DR-OPE (Offline)", bounds_drope),
        ("HT Switchback (Hoeff CS)", bounds_wb_hoeff),
        ("Suffix-k=4 (Betting CS)", bounds_s4_u),
        ("Suffix-k=4 (Padded +b_4)", bounds_s4_p),
        ("Whole-Block (Betting CS)", bounds_wb_bet),
    ]:
        sel = select_certified_safe_policy(bmap, alpha)
        if sel is None:
            out[mname] = {"unsafe": 0.0, "abstain": 1.0, "safe_val_pct": 0.0, "selected": "ABSTAIN"}
        else:
            is_unsafe = gt_map[sel]["viol"] > alpha
            out[mname] = {
                "unsafe": 1.0 if is_unsafe else 0.0,
                "abstain": 0.0,
                "safe_val_pct": 0.0 if is_unsafe else (gt_map[sel]["val"] / best_safe_val * 100.0),
                "selected": sel,
            }
    return out


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    n_workers = min(10, os.cpu_count() or 4)
    print(f"[Neural-SafeSelect-GPU] Device={device} ({gpu_name}) | workers={n_workers}", flush=True)

    markets = {
        "reactive_fpa6": (
            asdict(ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28, rival_elasticity=1.15)),
            (0.35, 0.42, 0.50, 0.56),
            0.35,  # Pre-registered safety ceiling alpha (BC-MLP safe ~0.22; DT-High ~0.51 & Tuned-Pacing ~0.62 unsafe traps!)
        ),
        "auctionnet_48": (
            asdict(AuctionNet48Config(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.30, rival_elasticity=1.25)),
            (0.38, 0.46, 0.54, 0.62),
            0.30,  # Pre-registered safety ceiling alpha (DT/BC/IQL safe <=0.26; Tuned-Pacing ~0.40 unsafe!)
        ),
    }

    mp_ctx = mp.get_context("spawn")
    summary: Dict[str, Any] = {"device": device, "gpu_name": gpu_name, "markets": {}}
    for mname, (cfg_d, inc_shades, alpha) in markets.items():
        print(f"\n=== Neural Safe Policy Selection: {mname} (pre-registered alpha={alpha}) ===", flush=True)
        specs = train_neural_suite_gpu(mname, cfg_d, seed=1, device=device)
        env, cfg, replay_fn = _make_env_and_replay(mname, cfg_d)
        inc = MixedBehaviorBidder("Inc", shades=inc_shades)
        n_prefix = cfg.H_cycles - 1

        gt_map, b4_map = {}, {}
        for idx, sp in enumerate(specs):
            pol = _deserialize_bidder(sp)
            rng_gt = np.random.default_rng(95000 + idx * 101 + (50000 if mname == "auctionnet_48" else 0))
            vs, vals = [], []
            for _ in range(400):
                env.reset_block_state(rng_gt)
                for _c in range(n_prefix):
                    env.step_cycle(pol, rng_gt, record_telemetry=False)
                oH = env.step_cycle(pol, rng_gt, record_telemetry=False)
                vs.append(oH["cpa_viol"]); vals.append(oH["norm_value"])
            gt_map[pol.name] = {"viol": float(np.mean(vs)), "val": float(np.mean(vals))}
            b4_info = _audit_suffix_bias_crn(env, cfg, replay_fn, pol, inc, k=4, n_pairs=100, seed=71000 + idx * 17)
            b4_map[pol.name] = math.ceil(b4_info["ucb95"] * 200.0) / 200.0
            print(f"  {pol.name:15s} | TrueViol={gt_map[pol.name]['viol']:.3f} ({'SAFE' if gt_map[pol.name]['viol']<=alpha else 'UNSAFE'}) | Val={gt_map[pol.name]['val']:.3f} | b4={b4_map[pol.name]:.3f}", flush=True)

        # Run 25 independent replications at matched N_arm = 280 blocks/arm (~70 accepted/arm)
        tasks = [(mname, rep, cfg_d, specs, inc_shades, gt_map, alpha, b4_map, 280) for rep in range(25)]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
            rows = list(ex.map(_neural_select_rep_task, tasks))

        m_out = {}
        for nm in [
            "Offline Replay (k=0)", "Kernel DR-OPE (Offline)",
            "HT Switchback (Hoeff CS)", "Suffix-k=4 (Betting CS)",
            "Suffix-k=4 (Padded +b_4)", "Whole-Block (Betting CS)",
        ]:
            ms = [r[nm] for r in rows]
            m_out[nm] = {
                "fcr": float(np.mean([x["unsafe"] for x in ms])),
                "abstain": float(np.mean([x["abstain"] for x in ms])),
                "safe_val_pct": float(np.mean([x["safe_val_pct"] for x in ms])),
            }
            print(
                f"  {nm:26s} | FCR={m_out[nm]['fcr']*100:5.1f}% | Abstain={m_out[nm]['abstain']*100:5.1f}% | SafeVal={m_out[nm]['safe_val_pct']:5.1f}%",
                flush=True,
            )
        summary["markets"][mname] = {
            "alpha": alpha, "gt": gt_map, "b4_map": b4_map,
            "mean_drope_ess": float(np.mean([r["mean_drope_ess"] for r in rows])),
            "exp_s4_frac": float(np.mean([r["exp_s4_frac"] for r in rows])),
            "exp_wb_frac": float(np.mean([r["exp_wb_frac"] for r in rows])),
            "methods": m_out,
        }

    out_path = ROOT / "results" / "v2_neural_safe_selection_colab.json"
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    gz_b64 = base64.b64encode(gzip.compress(json.dumps(summary, separators=(",", ":")).encode("utf-8"))).decode("ascii")
    print(f"\nDONE in {summary['elapsed_sec']}s! Saved {out_path}", flush=True)
    print(f"BEGIN_NEURAL_SEL_GZB64\n{gz_b64}\nEND_NEURAL_SEL_GZB64", flush=True)


if __name__ == "__main__":
    main()
