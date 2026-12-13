# ReplayCert-Bid: When Can Auction Logs Certify a New Bidder?

Research codebase for **When Can Auction Logs Certify a New Bidder? Replay, Endogenous Market Response, and Block Randomization** (Paper #2, companion to [FPA-Cert](https://github.com/xx133/FPA-Cert)).

## Core Theoretical Results
1. **Theorem 1 (Exact Own-Budget Full-Information Replay under Exogenous Thresholds)**: Under exogenous clearing thresholds, full-threshold telemetry identifies any adaptive budget-constrained bidder's entire $H$-step trajectory (including nonlinear CPA violation indicators and own-budget depletion) with zero bias and $O(\varepsilon^{-2})$ sample complexity independent of $H$ and logging support.
2. **Theorem 2 (Exact $(H-1)$ Exponential Sample-Complexity Separation)**: Under reactive market feedback with full clearing-price telemetry, independent per-round exploration at marginal rate $q$ requires $\Theta(q^{-(H-1)}\varepsilon^{-2})$ blocks, whereas whole-block randomization at the identical marginal rate $q$ achieves $\Theta(q^{-1}\varepsilon^{-2})$ blocks with anytime-valid betting confidence sequences.
3. **Theorem 3 (Suffix-$k$ Control + Final-Cycle Replay under Contractive Market Feedback)**: Under $W_1$-contractive closed-loop rival kernels ($\gamma \in (0, 1)$) and per-cycle focal budget reset, running incumbent $\pi_0$ for $H-k-1$ cycles, candidate $\pi$ for $k$ suffix cycles, and replaying $\pi$ in cycle $H$ incurs bias bounded by $b_k \le L_g D_k \gamma^k$ ($b_{H-1}=0$), tracing a minimax bias–exposure Pareto frontier between offline replay ($k=0$) and full-block deployment ($k=H-1$).

## Quick Start
```bash
# 1. Run Go/No-Go theory & reactive pacing validation (Gates 1, 2, 3A, 3B)
python scripts/run_gonogo_validation.py

# 2. Train PyTorch Decision Transformer, IQL, and BC-MLP bidders on GPU & benchmark all evaluators
python scripts/run_colab_gpu_experiment.py
```
