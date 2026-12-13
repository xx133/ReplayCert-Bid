# ReplayCert-Bid: When Can Auction Logs Certify a New Bidder?

**Replay, Endogenous Market Response, and Block Randomization** *(Prepared for NeurIPS 2027)*

## Paper & Blind P-Accept Verification

- **Full Manuscript (v2):** [`paper/main.pdf`](paper/main.pdf) (`paper/main.tex`, `paper/references.bib`, 21 pages including complete proofs of Theorems 1–3, Corollary 4, Proposition 5, and Remark 1).
- **Blind Standard-Protocol `P-Accept` Evaluation (NeurIPS 2026, $K=10$ prior-year accepted NeurIPS 2025 peers, $M=3$ permutations, dual-model ensemble `codex:gpt-6.2-sol + codex:gpt-6.2-astra`):**
  - **Round 1 (v1):** [`paper/p_accept_neurips2026_r1.pdf`](paper/p_accept_neurips2026_r1.pdf) — **Accept**, $P(\text{Accept}) = \mathbf{86.8\%}$ (90% CI `[72.5%, 96.0%]`), Single-Shot `67.9%`, Champion Defense `weak`.
  - **Round 2 (v2):** [`paper/p_accept_neurips2026_r2.pdf`](paper/p_accept_neurips2026_r2.pdf) — **Strong Accept**, $P(\text{Accept}) = \mathbf{91.7\%}$ (90% CI `[78.5%, 97.7%]`, **3.56×** NeurIPS base rate), Single-Shot `73.4%`, **Rank 1.00 / 11 (100.0% percentile)** in Novelty, Methodology, Experiments, Veto Resistance, and Overall ($\sigma_{\mathrm{perm}} = 0.000$, Champion Defense `solid`, `1W-2T-0L` pairwise).

## Main Theoretical Results

1. **Theorem 1 (Exact Own-Budget Full-Information Replay):** Under exogenous within-cycle clearing thresholds, own-budget full-information replay reproduces any focal candidate's exact evolving budget, wins, spend, and discontinuous CPA violation indicator pointwise under CRN (`0.00e+00` max error across `ReactiveFPA-6`, 3-slot `AuctionNet-48`, and semi-synthetic `Criteo-300k`) without propensity overlap or horizon penalty.
2. **Theorem 2 (Exponential Adaptive Per-Round vs. Whole-Block Separation):** Under endogenous market response, even with 100% complete auction telemetry, **any** adaptive round-level exploration algorithm satisfying $\mathbb{P}(A_{j,t}=1 \mid \mathcal{F}_{j,t-1}) \le q \le 1/2$ faces a minimax lower bound of $\frac{3}{32 q^{H-1}\Delta^2}\ln\frac{1}{4\delta}$ blocks, whereas block-correlated **Whole-Block Randomization** achieves fixed-sample $O(q^{-1}\Delta^{-2}\log(1/\delta))$ at the exact same marginal exposure $q$ with zero carryover or within-cycle exogeneity assumptions (under independent reset blocks) and anytime-valid predictable betting certification.
3. **Theorem 3, Corollary 4, Proposition 5 & Remark 1 (Suffix-$k$ Control, Deployable Zero-Oracle Audit, Safe Selection & Matched-Width Crossover):** Under $W_1$-contractive continuing competitor dynamics ($\gamma \in (0,1)$), single-coin Suffix-$k$ control maintains constant acceptance rate $q$, cuts traffic exposure to $\frac{k}{H-1}q$, decays carryover bias geometrically as $\beta_k \le \min(1, L_g D_k \gamma^k)$ ($\beta_{H-1}=0$), admits a matching contractive shift-register identifiability threshold at gate depth $L$, and yields anytime-valid $1-\delta$ coverage via predictable betting supermartingales with zero grid union-bound penalty. **Proposition 5** provides a deployable zero-oracle split-block randomized audit and FWER-controlled safe policy selection ($\mathbb{P}(\exists t: \hat{\pi}_t \neq \bot, R^*(\hat{\pi}_t) > \alpha) \le \delta$), while **Remark 1** derives the equal-variance matched-width crossover heuristic $\bar{b}_k < \varepsilon(1 - \sqrt{k/(H-1)})$.

## Key Verified Empirical Results

- **Colab NVIDIA L4 GPU 3-Seed Neural Benchmark (`results/full_colab_gpu_benchmark.json`, `PyTorch 2.14.1+cu130`):** Trained **BC-MLP**, **IQL (High-Vol)**, **Decision Transformer (High-RTG)**, and **Decision Transformer (CPA-Aware)** + **Tuned-Pacing** across `ReactiveFPA-6` and 48-advertiser 3-slot `AuctionNet-48`:
  - Exogenous Control ($\eta=0$): Offline Replay achieves **18/18 (100%) coverage** ($|\text{err}| \le 0.016$).
  - Reactive Markets ($\eta>0, H=8, q=0.25$): Offline Replay collapses to **0/18 coverage** on Decision Transformers and Tuned-Pacing (up to **$-0.418$** error on `ReactiveFPA-6` and **$-0.166$** on `AuctionNet-48`); Per-Round Prefix yields $\le 0.33$ accepted blocks and vacuous width `1.000`; `Suffix-k=4` and `Whole-Block` restore **95%–100% coverage** across 40-replication audits (Offline = `0.0%`).
- **Assumption-Boundary Stress Tests, Matched-Width Stopping & Safe Policy Selection (`results/v2_upgrades_stress_and_selection.json`, `results/v2_gap_closure_r2.json`, `results/v2_neural_safe_selection_colab.json`):**
  - **Intraday Reactivity ($\eta_{\mathrm{intra}} \in \{0.15, 0.35, 0.60\}$):** `WB + Final Replay` breaks (`0.0%` cov, `-0.618` err); `WB-Live (Betting CS)` restores `90.0%–100.0%` coverage with up to `3.2×` tighter width than union-bounded Hoeffding (`0.102` vs `0.326`).
  - **Continuous Non-Resetting Stream (no block resets, vs 2,000-cycle stationary GT `0.6090 ± 0.0109`):** Offline collapses (`0.0%` cov, `-0.415` err), while `Suffix-k=4` (`100.0%`) and `Whole-Block` (`96.7%`) maintain nominal empirical coverage.
  - **Missing Counterfactual Conversions ($\Delta_{\mathrm{cal}} \in \{0.00, +0.05, +0.15\}$):** Winner's-curse adverse selection breaks imputed replay even at zero marginal miscalibration (`6.7%` cov, `-0.266` err); `WB-Live Execution` restores `96.7%–100.0%` coverage.
  - **Matched-Width Stopping ($\le 0.25$, vs 2,000-block GT `0.6235 ± 0.0108`):** `HT Switchback (Hoeff CS)` fails to reach target (`0%` reached after `2,107.9` cand cycles); `Whole-Block (Betting CS)` reaches `100%` in `903.9` cand cycles (`96.7%` cov, `>2.3×` reduction); diagnostic `Suffix-k=4 (unpad)` reaches in `573.2` cycles (`3.7×` reduction), while fixed `+b=0.03` takes `952.3` cycles near Remark 1's `0.0305` benchmark.
  - **Deployable Prop. 5 Audit & Certified Safe Policy Selection (`ReactiveFPA-6`, semi-synthetic `Criteo-300k`, and Colab GPU Neural Pools):** Prop. 5 achieves `100.0%` observed end-to-end coverage without oracles while showing transparently why zero-carryover Whole-Block is tighter for one-shot uncalibrated runs; in safe selection across 110 runs, `Kernel DR-OPE` incurs `20%–100%` FCR and `HT Switchback (Hoeff CS)` abstains `100%`, while Betting `Whole-Block` and `Suffix-k=4` maintain **`0.0%` FCR** across all 110 runs.

## Reproducing All Experiments & Figures

```bash
# 1. Unit tests (Theorem 1 exactness on both markets + Betting CS + Prop. 5 audit/selector)
python tests/test_replaycert.py

# 2. Exact theoretical verification (Theorems 1–3 -> results/gonogo_validation.json)
python scripts/run_gonogo_validation.py

# 3. Full 3-seed GPU neural benchmark (CUDA GPU recommended -> results/full_colab_gpu_benchmark.json)
python scripts/run_full_paper2_colab_gpu.py

# 4. Round-2 stress tests, Prop. 5 audit, Criteo-300k & matched-width stopping
python scripts/run_v2_upgrades.py
python scripts/run_v2_gap_closure_r2.py
python scripts/run_v2_neural_selection_colab.py

# 5. Regenerate all 5 vector figures (paper/figures/fig1..fig5.{pdf,png})
python scripts/make_figures.py
python scripts/make_fig5_v2.py
```
