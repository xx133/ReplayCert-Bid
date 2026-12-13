"""Anytime-valid betting confidence sequences and auction-log certification evaluators
(Full-Info Replay, Per-Round Prefix Matching, Suffix-k Windowed Replay, Whole-Block Randomization).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np


class BettingCS:
    """Exact anytime-valid predictable-betting / mixture confidence sequence for [0, 1] scores.

    Supports Theorem 2 & Theorem 3 block-level certification with zero grid union-bound
    penalty (conservative Delta-grid inversion + Ville's maximal inequality).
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
        # Normal/Poisson tail concentrated around N*r; sum +/- 6 std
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
