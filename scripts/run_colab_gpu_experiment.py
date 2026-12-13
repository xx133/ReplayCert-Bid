"""Colab GPU Experiment for Paper #2 (`ReplayCert-Bid`):
Trains real PyTorch neural auto-bidders on CUDA GPU (NVIDIA L4 / A100 / H100):
  - Decision Transformer (High-RTG aggressive & Safe-RTG CPA-aware)
  - Implicit Q-Learning (IQL)
  - Behavior-Cloning MLP (BC-MLP)
  - Tuned Intraday Pacing (non-neural baseline)

Evaluates ALL trained neural bidders in BOTH:
  (A) Exogenous Threshold Market (rival_eta = 0.0) -> confirms Thm 1 exact replay!
  (B) Reactive Dual-Pacing Market (rival_eta > 0.0) -> compares 5 evaluators at matched
      marginal exploration rate q = 0.25 across H = 8 cycles:
        1. Full-Information Offline Replay (k=0)
        2. Per-Round Independent Exploration + Prefix Matching (q^{H-1} collapse)
        3. Suffix-k=2 Windowed Control + Final-Cycle Replay (Thm 3)
        4. Suffix-k=4 Windowed Control + Final-Cycle Replay (Thm 3)
        5. Whole-Block Randomization + Anytime-Valid Betting CS (Thm 2)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def collect_training_trajectories(cfg: ReactiveAuctionConfig, n_cycles: int = 1200, seed: int = 123) -> List[Dict[str, Any]]:
    """Collect logged historical auction trajectories under a diverse behavior policy."""
    env = ReactiveFPAExchange(cfg, seed=42)
    rng = np.random.default_rng(seed)
    # Realistic production behavior log mixing conservative & moderate exploration shades
    behavior = MixedBehaviorBidder("ProdLog-Mix", shades=(0.35, 0.45, 0.55, 0.68, 0.85, 1.02))
    cycles = []
    env.reset_block_state(rng)
    for c in range(n_cycles):
        if c % 12 == 0:
            env.reset_block_state(rng)
        out = env.step_cycle(behavior, rng, record_telemetry=True)
        cycles.append(out)
    return cycles


def evaluate_bidder_all_protocols(
    bidder: Any,
    incumbent: Any,
    cfg: ReactiveAuctionConfig,
    n_blocks: int = 360,
    q: float = 0.25,
    n_gt_blocks: int = 400,
    seed: int = 700,
) -> Dict[str, Any]:
    """Compare true H-cycle performance vs Offline Replay (k=0), Per-Round Prefix,
    Suffix-k=2, Suffix-k=4, and Whole-Block Randomization with Anytime-Valid Betting CS.
    """
    env = ReactiveFPAExchange(cfg, seed=42)
    rng_gt = np.random.default_rng(seed + 1)
    n_prefix = cfg.H_cycles - 1

    # 1) Ground Truth mu_* (full candidate deployment over H-1 prefix cycles + final cycle H)
    gt_viols, gt_vals = [], []
    for _ in range(n_gt_blocks):
        env.reset_block_state(rng_gt)
        for _c in range(n_prefix):
            env.step_cycle(bidder, rng_gt, record_telemetry=False)
        out_H = env.step_cycle(bidder, rng_gt, record_telemetry=False)
        gt_viols.append(out_H["cpa_viol"])
        gt_vals.append(out_H["norm_value"])
    true_viol = float(np.mean(gt_viols))
    true_val = float(np.mean(gt_vals))

    # 2) Run each evaluator on n_blocks independent blocks
    eval_specs = [
        ("Offline Replay (k=0)", "suffix", 0, 1.0),
        ("Per-Round Prefix (q=0.25)", "per_round", n_prefix, q),
        ("Suffix-k=2 (q=0.25)", "suffix", 2, q),
        ("Suffix-k=4 (q=0.25)", "suffix", 4, q),
        ("Whole-Block (k=7, q=0.25)", "suffix", n_prefix, q),
    ]
    out_evals: Dict[str, Any] = {}
    for idx_e, (ename, mode, k_len, q_use) in enumerate(eval_specs):
        rng_e = np.random.default_rng(seed + 100 * (idx_e + 1))
        cs_viol = BettingCS(delta=0.05, bias=0.0)
        cs_val = BettingCS(delta=0.05, bias=0.0)
        n_acc = 0
        cand_cycles_spent = 0
        for _ in range(n_blocks):
            env.reset_block_state(rng_e)
            if mode == "per_round":
                coins = (rng_e.random(n_prefix) < q_use).astype(np.int8)
                for c in range(n_prefix):
                    pol = bidder if coins[c] == 1 else incumbent
                    cand_cycles_spent += int(coins[c])
                    env.step_cycle(pol, rng_e, record_telemetry=False)
                log_H = env.step_cycle(incumbent, rng_e, record_telemetry=True)
                if np.all(coins == 1):
                    rep_H = replay_cycle_full_info(bidder, log_H, cfg, policy_rng=rng_e)
                    cs_viol.update(rep_H["cpa_viol"])
                    cs_val.update(rep_H["norm_value"])
                    n_acc += 1
            else:
                # Suffix-k single-coin control (k=0 is pure offline replay; k=H-1 is whole-block!)
                do_cand = True if k_len == 0 else (rng_e.random() < q_use)
                for c in range(n_prefix):
                    use_c = do_cand and (c >= n_prefix - k_len)
                    pol = bidder if use_c else incumbent
                    cand_cycles_spent += int(use_c)
                    env.step_cycle(pol, rng_e, record_telemetry=False)
                log_H = env.step_cycle(incumbent, rng_e, record_telemetry=True)
                if do_cand:
                    rep_H = replay_cycle_full_info(bidder, log_H, cfg, policy_rng=rng_e)
                    cs_viol.update(rep_H["cpa_viol"])
                    cs_val.update(rep_H["norm_value"])
                    n_acc += 1

        est_v = cs_viol.mean if n_acc > 0 else float("nan")
        out_evals[ename] = {
            "n_accepted": n_acc,
            "cand_exposure_frac": cand_cycles_spent / float(n_blocks * n_prefix),
            "est_cpa_viol": est_v,
            "abs_err_cpa_viol": abs(est_v - true_viol) if n_acc > 0 else float("nan"),
            "signed_err_cpa_viol": (est_v - true_viol) if n_acc > 0 else float("nan"),
            "cs_lo": cs_viol.lo,
            "cs_hi": cs_viol.hi,
            "cs_width": cs_viol.width,
            "covered_true_viol": bool(cs_viol.lo <= true_viol <= cs_viol.hi),
            "est_norm_val": cs_val.mean if n_acc > 0 else float("nan"),
            "covered_true_val": bool(cs_val.lo <= true_val <= cs_val.hi),
        }

    return {
        "true_cpa_viol": true_viol,
        "true_norm_val": true_val,
        "evaluators": out_evals,
    }


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"[ReplayCert-GPU] Device={device} ({gpu_name}) | PyTorch={torch.__version__}", flush=True)

    cfg_react = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.28, rival_elasticity=1.15)
    cfg_exog = ReactiveAuctionConfig(H_cycles=8, n_ticks=16, pv_per_tick=25, rival_eta=0.0, rival_elasticity=1.15)

    # Step 1: Collect logged trajectories & build offline RL dataset
    print("[1/3] Collecting 1,200 logged auction cycles under mixed production behavior policy...", flush=True)
    cycles = collect_training_trajectories(cfg_react, n_cycles=1200, seed=123)
    ds_raw = extract_dataset_from_cycles(cycles, cpa_penalty_weight=0.0)
    ds_pen = extract_dataset_from_cycles(cycles, cpa_penalty_weight=0.35)
    print(f"  Dataset ready: {len(ds_raw['states'])} tick transitions ({len(ds_raw['seq_states'])} cycles)", flush=True)

    # Step 2: Train 4 neural auto-bidders on GPU + Tuned Pacing baseline
    print(f"[2/3] Training neural auto-bidders on {gpu_name}...", flush=True)
    bc = BCMLPBidder("BC-MLP", hidden=128, device=device)
    bc_loss = bc.fit(ds_raw, epochs=25, batch_size=256, lr=1e-3, seed=1)
    print(f"  BC-MLP trained (loss={bc_loss:.5f})", flush=True)

    iql = IQLBidder("IQL (High-Vol)", hidden=128, expectile=0.80, temp=4.0, device=device)
    iql_info = iql.fit(ds_raw, epochs=35, batch_size=256, lr=1e-3, seed=2)
    print(f"  IQL trained ({iql_info})", flush=True)

    dt_high = DecisionTransformerBidder("DT (High-RTG)", target_rtg=0.95, d_model=64, n_heads=4, n_layers=3, device=device)
    dt_h_loss = dt_high.fit(ds_raw, epochs=40, batch_size=64, lr=2e-3, seed=3)
    print(f"  DT (High-RTG) trained (loss={dt_h_loss:.5f})", flush=True)

    dt_safe = DecisionTransformerBidder("DT (CPA-Aware)", target_rtg=0.55, d_model=64, n_heads=4, n_layers=3, device=device)
    dt_s_loss = dt_safe.fit(ds_pen, epochs=40, batch_size=64, lr=2e-3, seed=4)
    print(f"  DT (CPA-Aware) trained (loss={dt_s_loss:.5f})", flush=True)

    pacing = AdaptivePacingBidder("Tuned-Pacing", base_mult=0.72, kp_bud=0.35, kp_cpa=0.30)
    incumbent = MixedBehaviorBidder("Incumbent-Cons", shades=(0.35, 0.42, 0.50, 0.56))

    # Move trained eval models to CPU for ultra-low-latency single-tick inference in simulator
    # (GPU was used for batched training; single-item inference on CPU avoids PCIe overhead)
    for nb in (bc, iql, dt_high, dt_safe):
        nb.device = torch.device("cpu")
        if hasattr(nb, "model"):
            nb.model = nb.model.to("cpu")
        if hasattr(nb, "pi"):
            nb.pi = nb.pi.to("cpu")

    bidders = [pacing, bc, dt_safe, iql, dt_high]
    summary: Dict[str, Any] = {
        "device": device, "gpu_name": gpu_name,
        "reactive_results": {}, "exogenous_control": {},
    }

    print("\n[3/3] Evaluating ALL trained neural bidders in Reactive Pacing Exchange (H=8, q=0.25)...", flush=True)
    for idx_b, b in enumerate(bidders):
        res = evaluate_bidder_all_protocols(b, incumbent, cfg_react, n_blocks=360, q=0.25, n_gt_blocks=400, seed=1000 * (idx_b + 1))
        summary["reactive_results"][b.name] = res
        print(f"\n  >>> {b.name} | True Reactive CPA Viol = {res['true_cpa_viol']:.3f} | True Val = {res['true_norm_val']:.3f}", flush=True)
        for en, ev in res["evaluators"].items():
            print(
                f"      {en:26s} | n={ev['n_accepted']:3d} | exp={ev['cand_exposure_frac']:.2f} "
                f"| est={ev['est_cpa_viol']:.3f} (err={ev['signed_err_cpa_viol']:+.3f}) "
                f"| CS=[{ev['cs_lo']:.3f},{ev['cs_hi']:.3f}] (w={ev['cs_width']:.3f}) | cov={ev['covered_true_viol']}",
                flush=True,
            )

    print("\n[Control] Verifying Exogenous Market (rival_eta=0.0) on DT (High-RTG) & IQL...", flush=True)
    for b in [iql, dt_high]:
        res_ex = evaluate_bidder_all_protocols(b, incumbent, cfg_exog, n_blocks=360, q=0.25, n_gt_blocks=400, seed=9000)
        summary["exogenous_control"][b.name] = res_ex
        ev0 = res_ex["evaluators"]["Offline Replay (k=0)"]
        print(
            f"  [Exogenous {b.name}] True={res_ex['true_cpa_viol']:.3f} | OfflineReplay(k=0)={ev0['est_cpa_viol']:.3f} "
            f"(err={ev0['signed_err_cpa_viol']:+.3f}) | CS=[{ev0['cs_lo']:.3f},{ev0['cs_hi']:.3f}] | cov={ev0['covered_true_viol']}",
            flush=True,
        )

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "colab_gpu_neural_benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
