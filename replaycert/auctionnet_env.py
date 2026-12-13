"""AuctionNet-48 Continuing Multi-Slot First-Price Ad Exchange Benchmark.

Modeled directly after Alibaba's open-source `alimama-tech/AuctionNet` (Su et al., NeurIPS 2024):
  - 48 total advertisers (1 focal auto-bidder + 47 heterogeneous adaptive competitors across 6 categories)
  - Multi-slot first-price auction (`NUM_SLOTS = 3`, slot exposure multipliers `(1.00, 0.72, 0.48)`,
    `reserve_pv_price = 0.01`, log-normal/gamma `pValues` + `pValueSigmas`)
  - Logs full multi-slot clearing thresholds `(P_t^(1), P_t^(2), P_t^(3))` (where `P_t^(3)` is
    AuctionNet's `leastWinningCosts`), supporting:
      (1) Exact Theorem 1 Multi-Slot Own-Budget Full-Information Replay (0.00e+00 error when
          competitors are exogenous, `rival_eta = 0.0`), AND
      (2) Direct audit of `AuctionNet`'s static `OfflineEnv` replay failure when the 47 competing
          advertisers adapt pacing multipliers across cycles (`rival_eta > 0.0`)!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from replaycert.theory_envs import BaseTickBidder


@dataclass
class AuctionNet48Config:
    H_cycles: int = 8              # Cycles per block (focal resets budget each cycle; 47 rivals persist)
    n_ticks: int = 16              # Intraday ticks per cycle
    pv_per_tick: int = 25          # 400 multi-slot auctions / cycle
    n_rivals: int = 47             # 1 focal + 47 competitors = 48 AuctionNet advertisers
    num_slots: int = 3             # AuctionNet NUM_SLOTS = 3
    slot_exposures: Tuple[float, ...] = (1.00, 0.72, 0.48)
    reserve_pv_price: float = 0.01 # AuctionNet reserve_pv_price = 0.01
    focal_budget: float = 540.0
    target_cpa: float = 12.0
    value_norm_cap: float = 65.0
    rival_eta: float = 0.30        # Dual-pacing step size (0.0 => strictly exogenous!)
    rival_elasticity: float = 1.25 # Sensitivity of rival bid multipliers to pacing state x_r
    rival_shared_budget: float = 34.0
    rival_bg_budget: float = 28.0
    x_min: float = -0.80
    x_max: float = 0.80
    pcvr_mean: float = 0.22
    pvalue_sigma_std: float = 0.26
    bid_noise_std: float = 0.16


class AuctionNet48ContinuingEnv:
    """48-advertiser, 3-slot first-price continuing auction exchange aligned with AuctionNet."""

    def __init__(self, cfg: AuctionNet48Config, seed: int = 48) -> None:
        self.cfg = cfg
        init_rng = np.random.default_rng(seed)
        nr = cfg.n_rivals
        # 6 advertiser categories across 47 competitors (matching AuctionNet's multi-category structure)
        self.rival_cat = np.arange(nr) % 6
        cat_base = np.array([0.36, 0.41, 0.46, 0.51, 0.56, 0.61], dtype=np.float64)
        self.rival_base_mult = cat_base[self.rival_cat] * init_rng.uniform(0.92, 1.08, size=nr)
        self.rival_shared_budgets = (cfg.rival_shared_budget * init_rng.uniform(0.80, 1.20, size=nr)).astype(np.float64)
        self.rival_bg_budgets = (cfg.rival_bg_budget * init_rng.uniform(0.85, 1.15, size=nr)).astype(np.float64)
        self.rival_total_budgets = self.rival_shared_budgets + self.rival_bg_budgets
        # Category-by-impression-segment valuation preferences (6 categories x 4 segments)
        self.rival_seg_pref = init_rng.uniform(0.75, 1.28, size=(nr, 4))
        self.x_rivals = np.zeros(nr, dtype=np.float64)

    def reset_block_state(self, rng: Optional[np.random.Generator] = None, x0: Optional[np.ndarray] = None) -> np.ndarray:
        if x0 is not None:
            self.x_rivals = np.clip(np.asarray(x0, dtype=np.float64), self.cfg.x_min, self.cfg.x_max).copy()
        elif rng is not None:
            self.x_rivals = rng.uniform(-0.48, -0.08, size=self.cfg.n_rivals).astype(np.float64)
        else:
            self.x_rivals = np.full(self.cfg.n_rivals, -0.28, dtype=np.float64)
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
        K_slots = cfg.num_slots
        exposures = np.asarray(cfg.slot_exposures, dtype=np.float64)
        p_rng = rng if policy_rng is None else policy_rng

        # Exogenous impression stream (pValues + pValueSigmas + coupled uniform U for exact multi-slot replay)
        segs = rng.integers(0, 4, size=H)
        seg_mult = np.array([0.80, 0.96, 1.08, 1.24], dtype=np.float64)[segs]
        obs_pcvr = np.clip(rng.gamma(shape=3.4, scale=cfg.pcvr_mean / 3.4, size=H) * seg_mult, 0.015, 0.72)
        qual_shock = np.exp(rng.normal(0.0, cfg.pvalue_sigma_std, size=H))
        true_pcvr = np.clip(obs_pcvr * qual_shock, 0.005, 0.92)
        u_conv = rng.random(H)
        # Slot-specific latent conversions (coupled via u_conv so winning a higher slot dominates conversion!)
        conv_by_slot = (u_conv[:, None] < (true_pcvr[:, None] * exposures[None, :])).astype(np.int8)  # (H, 3)

        # 47 competing advertisers generate bids vectorized
        rival_cvr_est = 0.30 * obs_pcvr + 0.70 * true_pcvr
        rival_mult = self.rival_base_mult * np.exp(cfg.rival_elasticity * self.x_rivals)
        seg_pref_mat = self.rival_seg_pref[:, segs].T  # (H, 47)
        rival_noise = np.exp(rng.normal(0.0, cfg.bid_noise_std, size=(H, cfg.n_rivals)))
        rival_bids = (rival_cvr_est[:, None] * cfg.target_cpa) * rival_mult[None, :] * seg_pref_mat * rival_noise
        bg_noise = np.exp(rng.normal(0.0, 0.04, size=cfg.n_rivals))

        # Extract top-3 rival bids & indices per impression using fast np.argpartition
        top_part = np.argpartition(rival_bids, -K_slots, axis=1)[:, -K_slots:]  # (H, 3) unsorted
        top_vals = np.take_along_axis(rival_bids, top_part, axis=1)
        order = np.argsort(-top_vals, axis=1)  # descending: slot 0, 1, 2
        top3_idx = np.take_along_axis(top_part, order, axis=1)  # (H, 3)
        top3_bids = np.maximum(cfg.reserve_pv_price, np.take_along_axis(top_vals, order, axis=1))  # (H, 3)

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
        p0_list = top3_bids[:, 0].tolist()
        p1_list = top3_bids[:, 1].tolist()
        p2_list = top3_bids[:, 2].tolist()
        r0_list = top3_idx[:, 0].tolist()
        r1_list = top3_idx[:, 1].tolist()
        r2_list = top3_idx[:, 2].tolist()
        c0_list = conv_by_slot[:, 0].tolist()
        c1_list = conv_by_slot[:, 1].tolist()
        c2_list = conv_by_slot[:, 2].tolist()
        e0, e1, e2 = cfg.slot_exposures[0], cfg.slot_exposures[1], cfg.slot_exposures[2]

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
                p0, p1, p2 = p0_list[i], p1_list[i], p2_list[i]
                if f_bid >= p0 and f_bid > 0.0:
                    # Focal wins slot 0; rivals r0, r1 shift to slots 1, 2 (r2 displaced!)
                    cost = e0 * f_bid
                    if cost <= focal_rem:
                        focal_rem -= cost
                        focal_spend += cost
                        t_spend += cost
                        t_wins += 1
                        focal_wins += 1
                        ci = c0_list[i]
                        focal_conv += ci
                        t_conv += ci
                        rival_shared_spend[r0_list[i]] += e1 * p0
                        rival_shared_spend[r1_list[i]] += e2 * p1
                        continue
                if f_bid >= p1 and f_bid > 0.0:
                    cost = e1 * f_bid
                    if cost <= focal_rem:
                        focal_rem -= cost
                        focal_spend += cost
                        t_spend += cost
                        t_wins += 1
                        focal_wins += 1
                        ci = c1_list[i]
                        focal_conv += ci
                        t_conv += ci
                        rival_shared_spend[r0_list[i]] += e0 * p0
                        rival_shared_spend[r1_list[i]] += e2 * p1
                        continue
                if f_bid >= p2 and f_bid > 0.0:
                    cost = e2 * f_bid
                    if cost <= focal_rem:
                        focal_rem -= cost
                        focal_spend += cost
                        t_spend += cost
                        t_wins += 1
                        focal_wins += 1
                        ci = c2_list[i]
                        focal_conv += ci
                        t_conv += ci
                        rival_shared_spend[r0_list[i]] += e0 * p0
                        rival_shared_spend[r1_list[i]] += e1 * p1
                        continue
                # Focal loses all 3 slots -> top 3 rivals take slots 0, 1, 2
                rival_shared_spend[r0_list[i]] += e0 * p0
                rival_shared_spend[r1_list[i]] += e1 * p1
                rival_shared_spend[r2_list[i]] += e2 * p2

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

        # 47-competitor cross-cycle projected dual-pacing update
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
            res["slot_thresholds"] = top3_bids         # (H, 3): (P^(1), P^(2), P^(3)=leastWinningCosts)
            res["least_winning_costs"] = top3_bids[:, 2]
            res["conv_by_slot"] = conv_by_slot         # (H, 3)
            res["tick_records"] = tick_records
        return res


def replay_auctionnet_full_info(
    bidder: BaseTickBidder,
    telemetry: Dict[str, Any],
    cfg: AuctionNet48Config,
    policy_rng: np.random.Generator,
) -> Dict[str, float]:
    """Exact Theorem 1 multi-slot own-budget full-information replay on AuctionNet-48 telemetry."""
    T, N = cfg.n_ticks, cfg.pv_per_tick
    obs_pcvr = telemetry["obs_pcvr"]
    top3_bids = telemetry["slot_thresholds"]
    conv_by_slot = telemetry["conv_by_slot"]
    e0, e1, e2 = cfg.slot_exposures[0], cfg.slot_exposures[1], cfg.slot_exposures[2]

    obs_list = obs_pcvr.tolist()
    p0_list = top3_bids[:, 0].tolist()
    p1_list = top3_bids[:, 1].tolist()
    p2_list = top3_bids[:, 2].tolist()
    c0_list = conv_by_slot[:, 0].tolist()
    c1_list = conv_by_slot[:, 1].tolist()
    c2_list = conv_by_slot[:, 2].tolist()

    bidder.reset_cycle(budget=cfg.focal_budget, target_cpa=cfg.target_cpa, n_ticks=T)
    focal_rem = cfg.focal_budget
    focal_spend = 0.0
    focal_conv = 0
    focal_wins = 0
    last_win_rate = 0.0
    last_spend = 0.0
    last_conv = 0.0
    last_mean_paid = 0.0

    for t in range(T):
        s0, s1 = t * N, (t + 1) * N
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
            "mean_pcvr": float(np.mean(obs_pcvr[s0:s1])),
            "last_win_rate": last_win_rate,
            "last_spend": last_spend,
            "last_conv": last_conv,
            "last_mean_paid": last_mean_paid,
            "n_pv": float(N),
        }
        mult_t = max(0.0, float(bidder.select_multiplier(obs_dict, policy_rng)))
        t_wins = 0
        t_spend = 0.0
        t_conv = 0
        bid_scale = mult_t * cfg.target_cpa
        for i in range(s0, s1):
            f_bid = bid_scale * obs_list[i] if focal_rem > 1e-6 else 0.0
            if f_bid > focal_rem:
                f_bid = 0.0
            if f_bid >= p0_list[i] and f_bid > 0.0 and e0 * f_bid <= focal_rem:
                cost = e0 * f_bid
                focal_rem -= cost
                focal_spend += cost
                t_spend += cost
                t_wins += 1
                focal_wins += 1
                ci = c0_list[i]
                focal_conv += ci
                t_conv += ci
            elif f_bid >= p1_list[i] and f_bid > 0.0 and e1 * f_bid <= focal_rem:
                cost = e1 * f_bid
                focal_rem -= cost
                focal_spend += cost
                t_spend += cost
                t_wins += 1
                focal_wins += 1
                ci = c1_list[i]
                focal_conv += ci
                t_conv += ci
            elif f_bid >= p2_list[i] and f_bid > 0.0 and e2 * f_bid <= focal_rem:
                cost = e2 * f_bid
                focal_rem -= cost
                focal_spend += cost
                t_spend += cost
                t_wins += 1
                focal_wins += 1
                ci = c2_list[i]
                focal_conv += ci
                t_conv += ci
        last_win_rate = t_wins / float(N)
        last_spend = t_spend
        last_conv = float(t_conv)
        last_mean_paid = t_spend / max(1, t_wins)

    cpa_viol = 1.0 if (focal_spend > cfg.target_cpa * focal_conv + 1e-12) else 0.0
    norm_value = float(min(1.0, focal_conv / cfg.value_norm_cap))
    return {
        "cpa_viol": cpa_viol,
        "norm_value": norm_value,
        "spend": focal_spend,
        "conv": float(focal_conv),
    }
