"""Anytime-valid betting & Hoeffding confidence sequences, randomized split-block
carryover audit (Proposition 5), certified safe policy selection, and OPE/Switchback
comparators (Sequential IPS/DR-OPE with ESS, Horvitz-Thompson Switchback).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class BettingCS:
    """Exact anytime-valid predictable-betting confidence sequence for [0, 1] scores.

    Supports Theorem 2, Theorem 3, and Corollary 4 block-level certification with
    zero grid union-bound penalty (conservative Delta-grid inversion + Ville's inequality).
    """

    def __init__(self, delta: float = 0.05, bias: float = 0.0, n_grid: int = 401, c_cap: float = 0.85) -> None:
        self.delta = float(delta)
        self.bias = float(bias)
        self.log_thresh = math.log(2.0 / self.delta)
        self.grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
        self.grid_step = 1.0 / (n_grid - 1)
        self.c_cap = float(c_cap)
        self.max_lam_hi = np.where(self.grid < 1.0, self.c_cap / np.maximum(1.0 - self.grid, 1e-6), 50.0)
        self.max_lam_lo = np.where(self.grid > 0.0, self.c_cap / np.maximum(self.grid, 1e-6), 50.0)
        self.log_w_lo = np.zeros(n_grid, dtype=np.float64)
        self.log_w_hi = np.zeros(n_grid, dtype=np.float64)
        self.rej_lo = np.zeros(n_grid, dtype=bool)
        self.rej_hi = np.zeros(n_grid, dtype=bool)
        self.t = 0
        self.sum_y = 0.0
        self.sum_sq_resid = 0.0
        self.lo = 0.0
        self.hi = 1.0

    def update(self, y: float) -> Tuple[float, float]:
        y = float(np.clip(y, 0.0, 1.0))
        yhat = (0.5 + self.sum_y) / (1.0 + self.t)
        vhat = (0.05 + self.sum_sq_resid) / (1.0 + self.t)

        # Lower-bound supermartingale (tests H0: E[Y] <= g)
        d_lo = yhat - self.grid
        lam_lo = np.clip(d_lo / (vhat + d_lo * d_lo + 0.005), 0.0, self.max_lam_lo)
        self.log_w_lo += np.log(np.maximum(1e-12, 1.0 + lam_lo * (y - self.grid)))
        self.rej_lo |= self.log_w_lo >= self.log_thresh

        # Upper-bound supermartingale (tests H0: E[Y] >= g)
        d_hi = self.grid - yhat
        lam_hi = np.clip(d_hi / (vhat + d_hi * d_hi + 0.005), 0.0, self.max_lam_hi)
        self.log_w_hi += np.log(np.maximum(1e-12, 1.0 + lam_hi * (self.grid - y)))
        self.rej_hi |= self.log_w_hi >= self.log_thresh

        self.t += 1
        self.sum_y += y
        self.sum_sq_resid += (y - yhat) ** 2

        unrej_lo = np.where(~self.rej_lo)[0]
        unrej_hi = np.where(~self.rej_hi)[0]
        g_lo = float(self.grid[unrej_lo[0]]) if len(unrej_lo) > 0 else 1.0
        g_hi = float(self.grid[unrej_hi[-1]]) if len(unrej_hi) > 0 else 0.0
        self.lo = max(self.lo, max(0.0, g_lo - self.grid_step - self.bias))
        self.hi = min(self.hi, min(1.0, g_hi + self.grid_step + self.bias))
        return self.lo, self.hi

    @property
    def mean(self) -> float:
        return self.sum_y / self.t if self.t > 0 else 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.hi - self.lo)


class HoeffdingCS:
    """Standard anytime-valid Hoeffding confidence sequence (polynomial union bound
    delta_t = delta / (t*(t+1)) -> exact sum_{t>=1} 1/(t(t+1)) = 1) + fixed-time CI."""

    def __init__(self, delta: float = 0.05, bias: float = 0.0, anytime: bool = True) -> None:
        self.delta = float(delta)
        self.bias = float(bias)
        self.anytime = bool(anytime)
        self.t = 0
        self.sum_y = 0.0
        self.lo = 0.0
        self.hi = 1.0

    def update(self, y: float) -> Tuple[float, float]:
        self.t += 1
        self.sum_y += float(np.clip(y, 0.0, 1.0))
        mu = self.sum_y / self.t
        if self.anytime:
            dt = self.delta / (self.t * (self.t + 1.0))
            rad = math.sqrt(math.log(2.0 / dt) / (2.0 * self.t))
            self.lo = max(self.lo, max(0.0, mu - rad - self.bias))
            self.hi = min(self.hi, min(1.0, mu + rad + self.bias))
        else:
            rad = math.sqrt(math.log(2.0 / self.delta) / (2.0 * self.t))
            self.lo = max(0.0, mu - rad - self.bias)
            self.hi = min(1.0, mu + rad + self.bias)
        return self.lo, self.hi

    @property
    def mean(self) -> float:
        return self.sum_y / self.t if self.t > 0 else 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.hi - self.lo)


def compute_randomized_audit_pad(
    diffs: np.ndarray,
    delta_audit: float = 0.025,
    n_pairs_tested: int = 1,
) -> Dict[str, float]:
    """Proposition 5 (Deployable Randomized Split-Block Audit, zero simulator CRN needed).

    Given n independent paired differences D_i = Y_i^* - Y_i^{(k)} in [-1, 1]
    (where Y_i^* comes from a Whole-Block draw and Y_i^{(k)} from an independent Suffix-k draw),
    Hoeffding's inequality + union bound over J = n_pairs_tested audited pairs yields
        bar_b = min(1, |mean(D)| + sqrt(2 * log(2*J / delta_audit) / n)),
    valid simultaneously with probability >= 1 - delta_audit.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n_aud": 0, "abs_mean": 1.0, "hoeff_rad": 1.0, "b_pad": 1.0}
    abs_mean = float(abs(np.mean(arr)))
    hoeff_rad = math.sqrt(2.0 * math.log(2.0 * max(1, n_pairs_tested) / delta_audit) / n)
    b_pad = min(1.0, abs_mean + hoeff_rad)
    return {
        "n_aud": n,
        "abs_mean": abs_mean,
        "se": float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 1.0,
        "hoeff_rad": hoeff_rad,
        "b_pad": b_pad,
    }


def evaluate_kernel_ips_dr(
    logged_cycles: List[Dict[str, Any]],
    candidate_mults: np.ndarray,
    bandwidth: float = 0.08,
    delta: float = 0.05,
) -> Dict[str, float]:
    """Smooth Kernel IPS & Doubly-Robust Off-Policy Evaluator over logged cycles.

    Computes importance weights w_i = K_h(a_cand_i - a_log_i) / mean(K_h) on cycle-mean
    bidding multipliers, Kish Effective Sample Size ESS = (sum w_i)^2 / sum(w_i^2),
    and normal/ESS confidence interval for CPA violation risk under the logged (static) market.
    """
    log_a = np.array([np.mean([r["action_mult"] for r in c["tick_records"]]) for c in logged_cycles], dtype=np.float64)
    log_y = np.array([c["cpa_viol"] for c in logged_cycles], dtype=np.float64)
    log_v = np.array([c["norm_value"] for c in logged_cycles], dtype=np.float64)
    n = len(log_a)
    cand_a = np.asarray(candidate_mults, dtype=np.float64)
    if len(cand_a) != n:
        cand_a = np.full(n, float(np.mean(cand_a)), dtype=np.float64)

    # Gaussian kernel weights for continuous multiplier matching (standard smooth IPS/DR-OPE)
    diff = (cand_a - log_a) / max(bandwidth, 1e-4)
    raw_w = np.exp(-0.5 * np.minimum(diff * diff, 80.0))
    w_sum = float(np.sum(raw_w))
    if w_sum < 1e-10:
        return {
            "ess": 0.0, "est_ips": float("nan"), "est_dr": float("nan"),
            "est_val": float("nan"), "lo": 0.0, "hi": 1.0, "width": 1.0,
        }
    w_norm = raw_w / w_sum
    ess = float(1.0 / np.sum(w_norm * w_norm))
    est_ips = float(np.sum(w_norm * log_y))
    est_val = float(np.sum(w_norm * log_v))

    # Outcome regression q_hat(a) via quadratic ridge fit on logged (log_a, log_y)
    X_log = np.column_stack([np.ones(n), log_a, log_a * log_a])
    coef = np.linalg.lstsq(X_log.T @ X_log + 1e-2 * np.eye(3), X_log.T @ log_y, rcond=None)[0]
    q_log = np.clip(X_log @ coef, 0.0, 1.0)
    X_cand = np.column_stack([np.ones(n), cand_a, cand_a * cand_a])
    q_cand = np.clip(X_cand @ coef, 0.0, 1.0)
    est_dr = float(np.clip(np.mean(q_cand) + np.sum(w_norm * (log_y - q_log)), 0.0, 1.0))

    # Conservative ESS-based Hoeffding/Empirical CI
    z = 1.96 if abs(delta - 0.05) < 1e-6 else math.sqrt(2.0 * math.log(2.0 / delta))
    var_dr = float(np.sum((w_norm ** 2) * ((log_y - q_log) ** 2))) + float(np.var(q_cand)) / max(n, 1)
    half = max(z * math.sqrt(max(var_dr, 1e-6)), math.sqrt(math.log(2.0 / delta) / max(2.0 * ess, 1.0)) * 0.5)
    lo = max(0.0, est_dr - half)
    hi = min(1.0, est_dr + half)
    return {
        "ess": ess,
        "est_ips": est_ips,
        "est_dr": est_dr,
        "est_val": est_val,
        "lo": lo,
        "hi": hi,
        "width": max(0.0, hi - lo),
    }


def select_certified_safe_policy(
    arm_bounds: Dict[str, Dict[str, float]],
    alpha: float,
) -> Optional[str]:
    """Certified safe policy selection: declare safe iff U_R <= alpha, pick argmax L_V (or abstain)."""
    safe_arms = [name for name, b in arm_bounds.items() if b["u_r"] <= alpha]
    if not safe_arms:
        return None
    safe_arms.sort(key=lambda nm: (arm_bounds[nm]["l_v"], arm_bounds[nm]["mean_v"]), reverse=True)
    return safe_arms[0]


def exact_tv_binomial(n: int, p1: float, p2: float) -> float:
    """Exact total variation distance TV(Bin(n, p1), Bin(n, p2)) via log-binomial PMF."""
    if n <= 0:
        return 0.0
    from math import lgamma, log, exp

    ks = np.arange(n + 1)
    lg_n = lgamma(n + 1)
    pmf1 = np.array([exp(lg_n - lgamma(k + 1) - lgamma(n - k + 1) + k * log(p1) + (n - k) * log(1.0 - p1)) for k in ks])
    pmf2 = np.array([exp(lg_n - lgamma(k + 1) - lgamma(n - k + 1) + k * log(p2) + (n - k) * log(1.0 - p2)) for k in ks])
    return 0.5 * float(np.sum(np.abs(pmf1 - pmf2)))


def exact_theorem2_tv(N: int, r: float, delta_gap: float) -> float:
    """Exact TV(P_+^N, P_-^N) = E_{J ~ Bin(N, r)}[TV(Bin(J, 0.5+Delta), Bin(J, 0.5-Delta))]."""
    from math import lgamma, log, exp

    p1, p2 = 0.5 + delta_gap, 0.5 - delta_gap
    if N * r > 120.0:
        mu = N * r
        sd = math.sqrt(max(1.0, N * r * (1.0 - r)))
        j_lo = max(0, int(mu - 6 * sd))
        j_hi = min(N, int(mu + 6 * sd))
    else:
        j_lo, j_hi = 0, N
    lg_N = lgamma(N + 1)
    tot = 0.0
    for j in range(j_lo, j_hi + 1):
        if j == 0:
            continue
        log_pj = lg_N - lgamma(j + 1) - lgamma(N - j + 1) + j * log(r) + (N - j) * log(1.0 - r)
        if log_pj < -30.0:
            continue
        tot += exp(log_pj) * exact_tv_binomial(j, p1, p2)
    return tot
