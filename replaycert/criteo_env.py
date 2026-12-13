"""Real Criteo 300k Continuing First-Price Ad Exchange Benchmark for ReplayCert-Bid.

Streams 300,000 real live display advertising impressions, real normalized costs,
real out-of-fold pCTR estimates, and real binary click outcomes from the public
Criteo Attribution Modeling dataset (Diemert et al., AdKDD 2017), paired with
5 continuing projected dual-pacing competitors (note: cross-cycle competitor pacing
updates are simulated since static logs cannot observe counterfactual rival responses).

Supports:
  - Exact Theorem 1 own-budget full-information replay (`0.00e+00` error when `rival_eta=0.0`),
  - Full training/evaluation of PyTorch neural auto-bidders (Decision Transformer, IQL, BC-MLP)
    sharing the exact `BaseTickBidder` API.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from replaycert.theory_envs import BaseTickBidder


@dataclass
class Criteo300kConfig:
    data_path: str = "data/criteo_300k.npz"
    H_cycles: int = 8
    n_ticks: int = 16
    pv_per_tick: int = 20          # 320 real Criteo impressions / cycle
    n_rivals: int = 5
    focal_budget: float = 480.0
    target_cpa: float = 5.6        # Target Cost-Per-Click (CPC) on real Criteo clicks
    value_norm_cap: float = 95.0
    rival_eta: float = 0.34        # Smooth projected dual-pacing step (0.0 => strictly exogenous!)
    rival_elasticity: float = 1.15
    rival_shared_budget: float = 95.0
    rival_bg_budget: float = 90.0
    x_min: float = -0.75
    x_max: float = 0.75
    price_noise_std: float = 0.16


class Criteo300kContinuingEnv:
    """Real Criteo 300k log-driven continuing FPA exchange with full clearing telemetry."""

    def __init__(self, cfg: Criteo300kConfig, seed: int = 202) -> None:
        self.cfg = cfg
        path = Path(cfg.data_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        if not path.exists():
            # Fallback to sibling FPA-Cert cache if present locally
            alt = Path(__file__).resolve().parents[2] / "FPA-Cert" / "data" / "criteo_300k.npz"
            if alt.exists():
                path = alt
        raw = np.load(path)
        self.norm_costs = raw["norm_costs"].astype(np.float64)
        self.pctr = raw["pctr"].astype(np.float64)
        self.clicks = raw["clicks"].astype(np.int8)
        self.n_rows = len(self.norm_costs)

        self.rival_base_scale = np.linspace(0.64, 1.02, cfg.n_rivals).astype(np.float64)
        self.rival_shared_budgets = (cfg.rival_shared_budget * np.linspace(0.85, 1.15, cfg.n_rivals)).astype(np.float64)
        self.rival_bg_budgets = (cfg.rival_bg_budget * np.linspace(0.90, 1.10, cfg.n_rivals)).astype(np.float64)
        self.rival_total_budgets = self.rival_shared_budgets + self.rival_bg_budgets
        self.x_rivals = np.zeros(cfg.n_rivals, dtype=np.float64)

    def reset_block_state(self, rng: Optional[np.random.Generator] = None, x0: Optional[np.ndarray] = None) -> np.ndarray:
        if x0 is not None:
            self.x_rivals = np.clip(np.asarray(x0, dtype=np.float64), self.cfg.x_min, self.cfg.x_max).copy()
        elif rng is not None:
            self.x_rivals = rng.uniform(-0.45, -0.08, size=self.cfg.n_rivals).astype(np.float64)
        else:
            self.x_rivals = np.full(self.cfg.n_rivals, -0.25, dtype=np.float64)
        return self.x_rivals.copy()

    def step_cycle(
        self,
        bidder: BaseTickBidder,
        rng: np.random.Generator,
        policy_rng: Optional[np.random.Generator] = None,
        record_telemetry: bool = True,
    ) -> Dict[str, Any]:
        cfg = self.cfg
        T, N = cfg.n_ticks, cfg.pv_per_tick
        H = T * N
        p_rng = rng if policy_rng is None else policy_rng

        # Empirical bootstrap slice of H real Criteo impressions
        idx = rng.integers(0, self.n_rows, size=H)
        base_costs = self.norm_costs[idx]
        obs_pcvr = self.pctr[idx]
        conv_realized = self.clicks[idx]

        # Competitors partially observe true click quality -> authentic real-log adverse selection
        qual_boost = 0.72 + 0.58 * conv_realized.astype(np.float64)
        rival_mult = self.rival_base_scale * np.exp(cfg.rival_elasticity * self.x_rivals)
        rival_noise = np.exp(rng.normal(0.0, cfg.price_noise_std, size=(H, cfg.n_rivals)))
        rival_bids_all = (base_costs * qual_boost)[:, None] * rival_mult[None, :] * rival_noise
        bg_noise = np.exp(rng.normal(0.0, 0.04, size=cfg.n_rivals))

        max_rival_bids = np.max(rival_bids_all, axis=1)
        win_rival_idx = np.argmax(rival_bids_all, axis=1)

        bidder.reset_cycle(budget=cfg.focal_budget, target_cpa=cfg.target_cpa, n_ticks=T)
        focal_rem = cfg.focal_budget
        focal_spend = 0.0
        focal_conv = 0
        focal_wins = 0
        rival_shared_spend = np.zeros(cfg.n_rivals, dtype=np.float64)

        last_win_rate = 0.0
        last_spend = 0.0
        last_conv = 0.0
        last_mean_paid = 0.0

        obs_list = obs_pcvr.tolist()
        p_list = max_rival_bids.tolist()
        w_r_list = win_rival_idx.tolist()
        c_list = conv_realized.tolist()

        tick_records: List[Dict[str, float]] = []
        for t in range(T):
            s0, s1 = t * N, (t + 1) * N
            mean_pcvr_t = float(np.mean(obs_pcvr[s0:s1]))
            obs_dict = {
                "tick": float(t),
                "n_ticks": float(T),
                "time_left": (T - t) / float(T),
                "budget_left": focal_rem / cfg.focal_budget,
                "rem_budget": focal_rem,
                "budget": cfg.focal_budget,
                "target_cpa": cfg.target_cpa,
                "value_norm_cap": cfg.value_norm_cap,
                "cum_spend": focal_spend,
                "cum_conv": float(focal_conv),
                "cum_cpa": focal_spend / max(focal_conv, 1.0),
                "mean_pcvr": mean_pcvr_t,
                "last_win_rate": last_win_rate,
                "last_spend": last_spend,
                "last_conv": last_conv,
                "last_mean_paid": last_mean_paid,
                "n_pv": float(N),
            }
            mult_t = max(0.0, float(bidder.select_multiplier(obs_dict, p_rng)))
            t_wins = 0
            t_spend = 0.0
            t_conv = 0
            bid_scale = mult_t * cfg.target_cpa
            for i in range(s0, s1):
                f_bid = bid_scale * obs_list[i] if focal_rem > 1e-6 else 0.0
                if f_bid > focal_rem:
                    f_bid = 0.0
                p_i = p_list[i]
                if f_bid > 0.0 and f_bid >= p_i:
                    focal_rem -= f_bid
                    focal_spend += f_bid
                    t_spend += f_bid
                    t_wins += 1
                    focal_wins += 1
                    ci = c_list[i]
                    focal_conv += ci
                    t_conv += ci
                else:
                    rival_shared_spend[w_r_list[i]] += p_i

            last_win_rate = t_wins / float(N)
            last_spend = t_spend
            last_conv = float(t_conv)
            last_mean_paid = t_spend / max(1, t_wins)
            if record_telemetry:
                tick_records.append({
                    "tick": float(t),
                    "time_left": obs_dict["time_left"],
                    "budget_left": obs_dict["budget_left"],
                    "cum_spend_norm": obs_dict["cum_spend"] / cfg.focal_budget,
                    "cum_conv_norm": obs_dict["cum_conv"] / cfg.value_norm_cap,
                    "cum_cpa_ratio": min(3.0, obs_dict["cum_cpa"] / cfg.target_cpa),
                    "mean_pcvr": mean_pcvr_t,
                    "last_win_rate": obs_dict["last_win_rate"],
                    "last_mean_paid_norm": obs_dict["last_mean_paid"] / cfg.target_cpa,
                    "action_mult": mult_t,
                    "tick_conv": float(t_conv),
                    "tick_spend": t_spend,
                    "value_norm_cap": cfg.value_norm_cap,
                })

        x_before = self.x_rivals.copy()
        if cfg.rival_eta > 0.0:
            rival_bg_spend = self.rival_bg_budgets * np.exp(0.95 * self.x_rivals) * bg_noise
            tot_r_spend = rival_shared_spend + rival_bg_spend
            spend_gap = (self.rival_total_budgets - tot_r_spend) / self.rival_total_budgets
            self.x_rivals = np.clip(self.x_rivals + cfg.rival_eta * spend_gap, cfg.x_min, cfg.x_max)

        cpa_viol = 1.0 if (focal_spend > cfg.target_cpa * focal_conv + 1e-12) else 0.0
        norm_value = float(min(1.0, focal_conv / cfg.value_norm_cap))
        res: Dict[str, Any] = {
            "cpa_viol": cpa_viol,
            "norm_value": norm_value,
            "spend": focal_spend,
            "conv": float(focal_conv),
            "win_rate": focal_wins / float(H),
            "x_before": x_before,
            "x_after": self.x_rivals.copy(),
        }
        if record_telemetry:
            res["obs_pcvr"] = obs_pcvr
            res["thresholds"] = max_rival_bids
            res["conv_realized"] = conv_realized
            res["tick_records"] = tick_records
        return res
