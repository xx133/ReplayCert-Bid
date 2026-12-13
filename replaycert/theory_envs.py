"""ReplayCert-Bid: When Can Auction Logs Certify a New Bidder?

Exact theoretical verification environments (Theorems 1–3) + Multi-Cycle Reactive
First-Price Ad Auction Benchmark for neural auto-bidders (Decision Transformer, IQL, BC-MLP).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# 1. Theorem 2 Exact Two-Market Hard Construction (H-1 Exponential Separation)
# =============================================================================
@dataclass
class TwoMarketHardConfig:
    H: int = 5
    delta_gap: float = 0.20  # Delta in (0, 0.25]; mu_+ = 0.5 + Delta, mu_- = 0.5 - Delta


def simulate_two_market_hard_block(
    cfg: TwoMarketHardConfig,
    market_sign: int,  # +1 for M_+, -1 for M_-
    assignment_mode: str,  # 'per_round', 'whole_block', 'always_candidate', 'always_incumbent'
    q: float,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Exact Theorem 2 construction:
    - H >= 2 auctions, budget 1, known value 1, candidate bid=1, incumbent bid=0.
    - Prefix thresholds P_t = 2 for all t < H (zero prefix wins or budget drain).
    - G = 1{b_1 = ... = b_{H-1} = 1}.
    - Terminal threshold P_H = 0.5 if Y=1 else 2.0, where:
        Y | G=1 ~ Bern(0.5 + market_sign * Delta),
        Y | G=0 ~ Bern(0.5).
    - Full telemetry logged: assignment coins, executed bids, all thresholds P_1..P_H.
    - Terminal score for candidate (bid=1) is 1{1 >= P_H} = Y.
    """
    assert market_sign in (-1, 1)
    H = cfg.H
    if assignment_mode == "per_round":
        coins = (rng.random(H) < q).astype(np.int8)
    elif assignment_mode == "whole_block":
        a = int(rng.random() < q)
        coins = np.full(H, a, dtype=np.int8)
    elif assignment_mode == "always_candidate":
        coins = np.ones(H, dtype=np.int8)
    elif assignment_mode == "always_incumbent":
        coins = np.zeros(H, dtype=np.int8)
    else:
        raise ValueError(assignment_mode)

    executed_bids = coins.astype(np.float64)  # candidate bids 1, incumbent bids 0
    prefix_all_cand = int(np.all(executed_bids[: H - 1] == 1.0))

    p_y = 0.5 + (market_sign * cfg.delta_gap if prefix_all_cand == 1 else 0.0)
    y = int(rng.random() < p_y)
    thresholds = np.full(H, 2.0, dtype=np.float64)
    thresholds[H - 1] = 0.5 if y == 1 else 2.0

    # Replayed candidate score on terminal auction (always valid when prefix_all_cand == 1)
    replayed_cand_win = float(1.0 >= thresholds[H - 1])
    return {
        "coins": coins,
        "executed_bids": executed_bids,
        "thresholds": thresholds,
        "prefix_all_cand": prefix_all_cand,
        "whole_block_cand": int(coins[0] == 1 and np.all(coins == 1)),
        "replayed_cand_win": replayed_cand_win,
        "true_mean": 0.5 + market_sign * cfg.delta_gap,
    }


# =============================================================================
# 2. Theorem 3 Exact Contractive Shift-Register Two-Market Go/No-Go Benchmark
# =============================================================================
@dataclass
class ShiftRegisterConfig:
    H: int = 8            # H cycles per block (n = H - 1 prefix cycles + 1 final cycle)
    gamma: float = 0.65   # Exact contraction factor in (0, 1)
    L: int = 3            # Informative gate length (1 <= L <= H - 1)


def shift_register_exact_targets(cfg: ShiftRegisterConfig) -> Dict[str, Any]:
    """Analytic ground-truth targets for Theorem 3's contractive shift-register benchmark."""
    n = cfg.H - 1
    g = cfg.gamma
    w_L = (1.0 - g) * (g ** (cfg.L - 1))
    delta = w_L / 8.0
    targets: Dict[str, Any] = {"n": n, "w_L": w_L, "delta": delta, "mu_star": {}, "mu_k": {}}
    for m in (0, 1):
        targets["mu_star"][m] = 0.5 + (1.0 - g ** n) / 8.0 + m * delta
        targets["mu_k"][m] = {
            k: 0.5 + (1.0 - g ** k) / 8.0 + (m * delta if k >= cfg.L else 0.0)
            for k in range(cfg.H)
        }
    return targets


def simulate_shift_register_block(
    cfg: ShiftRegisterConfig,
    market_m: int,           # 0 or 1
    protocol: str,           # 'offline_k', 'suffix_single_coin', 'suffix_iid_coins', 'per_round_all', 'full_cand'
    k: int,                  # suffix length in 0..H-1
    q: float,                # exploration probability
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Exact Theorem 3 Go/No-Go shift-register two-market simulation.
    - n = H - 1 prefix cycles; register x = (x_1, ..., x_n) initialized at 0,
      where x_1 is the most recent submitted bid (newest bit).
    - Weights w_j = (1 - gamma) * gamma^{j-1}, s(x) = sum_j w_j x_j.
    - Market 0: p_0(x) = 0.5 + s(x)/8.
    - Market 1: p_1(x) = p_0(x) + Delta * 1{x_1 = ... = x_L = 1}, Delta = w_L / 8.
    - Final cycle threshold P_H = 0.5 w.p. p_m(x), else 2.0. Replayed candidate win = 1{1 >= P_H}.
    """
    n = cfg.H - 1
    assert market_m in (0, 1)
    assert 0 <= k <= n
    weights = (1.0 - cfg.gamma) * (cfg.gamma ** np.arange(n, dtype=np.float64))
    delta = weights[cfg.L - 1] / 8.0

    # Determine prefix bids (chronological b_1, ..., b_n) and whether block is accepted for estimator
    accepted = 0
    if protocol == "full_cand":
        bids = np.ones(n, dtype=np.int8)
        accepted = 1
    elif protocol == "offline_k":
        # Deterministic hybrid: incumbent (0) for n-k cycles, candidate (1) for k suffix cycles
        bids = np.zeros(n, dtype=np.int8)
        if k > 0:
            bids[n - k :] = 1
        accepted = 1
    elif protocol == "suffix_single_coin":
        # Incumbent prefix n-k cycles; one coin (prob q) controls entire k-cycle suffix
        bids = np.zeros(n, dtype=np.int8)
        coin = int(rng.random() < q)
        if coin == 1 and k > 0:
            bids[n - k :] = 1
        accepted = 1 if (k == 0 or coin == 1) else 0
    elif protocol == "suffix_iid_coins":
        # Incumbent prefix n-k cycles; independent coins (prob q) on each of the k suffix cycles
        bids = np.zeros(n, dtype=np.int8)
        if k > 0:
            coins = (rng.random(k) < q).astype(np.int8)
            bids[n - k :] = coins
            accepted = int(np.all(coins == 1))
        else:
            accepted = 1
    elif protocol == "per_round_all":
        # Independent per-round coin q across ALL n prefix cycles; accepted if last k suffix cycles are 1
        bids = (rng.random(n) < q).astype(np.int8)
        accepted = 1 if (k == 0 or np.all(bids[n - k :] == 1)) else 0
    else:
        raise ValueError(protocol)

    # Newest bit is x_1 = bids[n-1], oldest is x_n = bids[0]
    x_reg = bids[::-1].astype(np.float64)
    s_val = float(np.dot(weights, x_reg))
    gate_hit = int(np.all(x_reg[: cfg.L] == 1.0))
    p_low = 0.5 + s_val / 8.0 + (market_m * delta * gate_hit)
    y = int(rng.random() < p_low)
    p_H = 0.5 if y == 1 else 2.0
    score = float(1.0 >= p_H)

    return {
        "accepted": accepted,
        "gate_hit": gate_hit,
        "score": score,
        "p_H": p_H,
        "cand_exposure_frac": float(np.mean(bids)) if n > 0 else 0.0,
    }


# =============================================================================
# 3. Realistic Multi-Cycle Reactive First-Price Auction Exchange
#    (AuctionNet-style tick trajectories + continuing dual-pacing rivals!)
# =============================================================================
@dataclass
class ReactiveAuctionConfig:
    H_cycles: int = 8              # Cycles per block (focal resets budget each cycle; rivals persist!)
    n_ticks: int = 16              # Intraday ticks per cycle (AuctionNet-style sequential decision steps)
    pv_per_tick: int = 25          # Impressions per tick -> 400 impressions / cycle
    n_rivals: int = 6              # Adaptive dual-pacing competitors
    focal_budget: float = 540.0    # Per-cycle focal budget (resets each cycle)
    target_cpa: float = 12.0       # Target CPA ceiling C
    value_norm_cap: float = 60.0   # Normalization cap for value score
    rival_eta: float = 0.28        # Smooth monotone dual-pacing step size (0.0 => strictly exogenous!)
    intraday_eta: float = 0.0      # Optional within-cycle intraday rival adaptation (stress test!)
    rival_elasticity: float = 1.15 # Sensitivity of rival bids to pacing multiplier x_r
    rival_shared_budget: float = 95.0
    rival_bg_budget: float = 85.0
    x_min: float = -0.80
    x_max: float = 0.80
    pcvr_mean: float = 0.22
    quality_noise_std: float = 0.28
    price_noise_std: float = 0.20


class BaseTickBidder:
    """Common bidder interface shared by Pacing, BC-MLP, IQL, and Decision Transformer."""

    name: str = "base"

    def reset_cycle(self, budget: float, target_cpa: float, n_ticks: int) -> None:
        pass

    def select_multiplier(self, obs: Dict[str, float], rng: np.random.Generator) -> float:
        raise NotImplementedError


class ConstantMultiplierBidder(BaseTickBidder):
    def __init__(self, name: str, mult: float) -> None:
        self.name = name
        self.mult = float(mult)

    def select_multiplier(self, obs: Dict[str, float], rng: np.random.Generator) -> float:
        return self.mult


class AdaptivePacingBidder(BaseTickBidder):
    """Intraday PID-like budget & CPA pacing controller (strong non-neural baseline)."""

    def __init__(self, name: str, base_mult: float = 0.72, kp_bud: float = 0.45, kp_cpa: float = 0.35) -> None:
        self.name = name
        self.base_mult = float(base_mult)
        self.kp_bud = float(kp_bud)
        self.kp_cpa = float(kp_cpa)
        self.curr_mult = float(base_mult)

    def reset_cycle(self, budget: float, target_cpa: float, n_ticks: int) -> None:
        self.curr_mult = self.base_mult

    def select_multiplier(self, obs: Dict[str, float], rng: np.random.Generator) -> float:
        t_left = obs["time_left"]
        b_left = obs["budget_left"]
        bud_err = b_left - t_left
        cpa_ratio = obs["cum_cpa"] / max(obs["target_cpa"], 1e-6) if obs["cum_conv"] > 0 else 0.85
        cpa_err = 1.0 - cpa_ratio
        self.curr_mult = float(np.clip(self.curr_mult * np.exp(self.kp_bud * bud_err + self.kp_cpa * cpa_err), 0.15, 1.55))
        return self.curr_mult


class MixedBehaviorBidder(BaseTickBidder):
    """Incumbent logging policy sampling a shade per cycle (realistic production log mix)."""

    def __init__(self, name: str = "Incumbent-Mix", shades: Tuple[float, ...] = (0.38, 0.46, 0.54, 0.62)) -> None:
        self.name = name
        self.shades = shades
        self._curr = shades[0]

    def reset_cycle(self, budget: float, target_cpa: float, n_ticks: int) -> None:
        self._curr = self.shades[0]

    def select_multiplier(self, obs: Dict[str, float], rng: np.random.Generator) -> float:
        if obs["tick"] == 0:
            self._curr = float(rng.choice(self.shades))
        return self._curr


class ReactiveFPAExchange:
    """Multi-cycle reactive First-Price Ad Exchange with full clearing-threshold telemetry.

    Supports both:
      - Exogenous market mode (`rival_eta = 0.0`): clearing thresholds invariant to focal bids ->
        Theorem 1 full-information own-budget replay is EXACT!
      - Reactive market mode (`rival_eta > 0.0`): projected dual-pacing competitors adapt x_r
        across cycles based on lost impressions & shared budget drain ->
        Offline full-information replay breaks with large systematic bias, while Suffix-k
        Windowed Replay & Whole-Block Randomization recover exact certificates!
    """

    def __init__(self, cfg: ReactiveAuctionConfig, seed: int = 0) -> None:
        self.cfg = cfg
        init_rng = np.random.default_rng(seed)
        self.rival_base_mult = np.linspace(0.50, 0.82, cfg.n_rivals).astype(np.float64)
        self.rival_shared_budgets = (cfg.rival_shared_budget * np.linspace(0.85, 1.15, cfg.n_rivals)).astype(np.float64)
        self.rival_bg_budgets = (cfg.rival_bg_budget * np.linspace(0.90, 1.10, cfg.n_rivals)).astype(np.float64)
        self.rival_total_budgets = self.rival_shared_budgets + self.rival_bg_budgets
        self.rival_seg_pref = init_rng.uniform(0.82, 1.22, size=(cfg.n_rivals, 3))
        self.x_rivals = np.zeros(cfg.n_rivals, dtype=np.float64)

    def reset_block_state(self, rng: Optional[np.random.Generator] = None, x0: Optional[np.ndarray] = None) -> np.ndarray:
        if x0 is not None:
            self.x_rivals = np.clip(np.asarray(x0, dtype=np.float64), self.cfg.x_min, self.cfg.x_max).copy()
        elif rng is not None:
            # Start from incumbent-typical relaxed distribution around [-0.45, -0.05]
            self.x_rivals = rng.uniform(-0.45, -0.05, size=self.cfg.n_rivals).astype(np.float64)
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
        """Run one cycle of T ticks x N impressions; returns full telemetry + tick trajectory."""
        cfg = self.cfg
        T, N = cfg.n_ticks, cfg.pv_per_tick
        H = T * N
        p_rng = rng if policy_rng is None else policy_rng

        # Exogenous impression & latent conversion stream
        segs = rng.integers(0, 3, size=H)
        seg_mult = np.array([0.82, 1.00, 1.24], dtype=np.float64)[segs]
        obs_pcvr = np.clip(rng.gamma(shape=3.2, scale=cfg.pcvr_mean / 3.2, size=H) * seg_mult, 0.015, 0.72)
        qual_shock = np.exp(rng.normal(0.0, cfg.quality_noise_std, size=H))
        true_pcvr = np.clip(obs_pcvr * qual_shock, 0.005, 0.92)
        conv_realized = (rng.random(H) < true_pcvr).astype(np.int8)

        # Competitor base bids (before optional intraday adaptation)
        rival_cvr_est = 0.35 * obs_pcvr + 0.65 * true_pcvr
        seg_pref_mat = self.rival_seg_pref[:, segs].T  # (H, n_rivals)
        rival_noise = np.exp(rng.normal(0.0, cfg.price_noise_std, size=(H, cfg.n_rivals)))
        bg_noise = np.exp(rng.normal(0.0, 0.04, size=cfg.n_rivals))
        base_rival_bids = (rival_cvr_est[:, None] * cfg.target_cpa) * self.rival_base_mult[None, :] * seg_pref_mat * rival_noise

        x_intraday = self.x_rivals.copy()
        if cfg.intraday_eta == 0.0:
            rival_bids_all = base_rival_bids * np.exp(cfg.rival_elasticity * self.x_rivals)[None, :]
            max_rival_bids = np.max(rival_bids_all, axis=1)
            win_rival_idx = np.argmax(rival_bids_all, axis=1)
        else:
            max_rival_bids = np.zeros(H, dtype=np.float64)
            win_rival_idx = np.zeros(H, dtype=np.int64)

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
        c_list = conv_realized.tolist()
        if cfg.intraday_eta == 0.0:
            p_list = max_rival_bids.tolist()
            w_r_list = win_rival_idx.tolist()
        else:
            p_list = [0.0] * H
            w_r_list = [0] * H

        tick_records: List[Dict[str, float]] = []
        for t in range(T):
            s0, s1 = t * N, (t + 1) * N
            if cfg.intraday_eta > 0.0:
                rb_t = base_rival_bids[s0:s1] * np.exp(cfg.rival_elasticity * x_intraday)[None, :]
                mr_t = np.max(rb_t, axis=1)
                wi_t = np.argmax(rb_t, axis=1)
                max_rival_bids[s0:s1] = mr_t
                win_rival_idx[s0:s1] = wi_t
                p_list[s0:s1] = mr_t.tolist()
                w_r_list[s0:s1] = wi_t.tolist()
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
            t_rival_spend = np.zeros(cfg.n_rivals, dtype=np.float64)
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
                    r_w = w_r_list[i]
                    rival_shared_spend[r_w] += p_i
                    if cfg.intraday_eta > 0.0:
                        t_rival_spend[r_w] += p_i
            if cfg.intraday_eta > 0.0:
                target_tick = self.rival_shared_budgets / float(T)
                gap_t = (target_tick - t_rival_spend) / np.maximum(target_tick, 1e-6)
                x_intraday = np.clip(x_intraday + cfg.intraday_eta * gap_t, cfg.x_min, cfg.x_max)

            last_win_rate = t_wins / float(N)
            last_spend = t_spend
            last_conv = float(t_conv)
            last_mean_paid = t_spend / max(1, t_wins)
            if record_telemetry:
                # Strictly pre-tick observations (exact match with select_multiplier obs_dict; zero leakage!)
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

        # Rival cross-cycle projected dual-pacing update (Proposition 3 contraction!)
        x_before = self.x_rivals.copy()
        if cfg.rival_eta > 0.0:
            rival_bg_spend = self.rival_bg_budgets * np.exp(0.95 * self.x_rivals) * bg_noise
            tot_r_spend = rival_shared_spend + rival_bg_spend
            spend_gap = (self.rival_total_budgets - tot_r_spend) / self.rival_total_budgets
            self.x_rivals = np.clip(self.x_rivals + cfg.rival_eta * spend_gap, cfg.x_min, cfg.x_max)

        cpa_viol = 1.0 if (focal_spend > cfg.target_cpa * focal_conv + 1e-12) else 0.0
        norm_value = float(min(1.0, focal_conv / cfg.value_norm_cap))
        # Penalized score (AuctionNet-style smooth CPA-gated reward in [0, 1])
        if focal_conv > 0:
            real_cpa = focal_spend / focal_conv
            pen = min(1.0, (cfg.target_cpa / max(real_cpa, 1e-9)) ** 2)
        else:
            pen = 0.0
        pen_value = float(min(1.0, (focal_conv * pen) / cfg.value_norm_cap))

        res: Dict[str, Any] = {
            "cpa_viol": cpa_viol,
            "norm_value": norm_value,
            "pen_value": pen_value,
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


def replay_cycle_full_info(
    bidder: BaseTickBidder,
    telemetry: Dict[str, Any],
    cfg: ReactiveAuctionConfig,
    policy_rng: np.random.Generator,
) -> Dict[str, float]:
    """Exact Theorem 1 full-information own-budget replay on a logged cycle's telemetry.

    Uses ONLY the logged (obs_pcvr, thresholds P_t, conv_realized) and reconstructs
    the candidate's exact evolving budget B_t, wins W_t, payments b_t W_t, and
    within-cycle feedback observations without ever leaking thresholds to the bidder.
    """
    T, N = cfg.n_ticks, cfg.pv_per_tick
    obs_pcvr = telemetry["obs_pcvr"]
    thresholds = telemetry["thresholds"]
    conv_realized = telemetry["conv_realized"]

    obs_list = obs_pcvr.tolist()
    p_list = thresholds.tolist()
    c_list = conv_realized.tolist()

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
            if f_bid > 0.0 and f_bid >= p_list[i]:
                focal_rem -= f_bid
                focal_spend += f_bid
                t_spend += f_bid
                t_wins += 1
                focal_wins += 1
                ci = c_list[i]
                focal_conv += ci
                t_conv += ci
        last_win_rate = t_wins / float(N)
        last_spend = t_spend
        last_conv = float(t_conv)
        last_mean_paid = t_spend / max(1, t_wins)

    cpa_viol = 1.0 if (focal_spend > cfg.target_cpa * focal_conv + 1e-12) else 0.0
    norm_value = float(min(1.0, focal_conv / cfg.value_norm_cap))
    if focal_conv > 0:
        real_cpa = focal_spend / focal_conv
        pen = min(1.0, (cfg.target_cpa / max(real_cpa, 1e-9)) ** 2)
    else:
        pen = 0.0
    pen_value = float(min(1.0, (focal_conv * pen) / cfg.value_norm_cap))
    return {
        "cpa_viol": cpa_viol,
        "norm_value": norm_value,
        "pen_value": pen_value,
        "spend": focal_spend,
        "conv": float(focal_conv),
    }
