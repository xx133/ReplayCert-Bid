# ReplayCert-Bid: When Can Auction Logs Certify a New Bidder?

**Replay, Endogenous Market Response, and Block Randomization** *(Prepared for NeurIPS 2027)*

## Paper & Key Results

- **Full Manuscript:** [`paper/main.pdf`](paper/main.pdf) (`paper/main.tex`, `paper/references.bib`, 17 pages including complete proofs of Theorems 1–3 and Corollary 4).
- **Main Theoretical Results:**
  1. **Theorem 1 (Exact Own-Budget Full-Information Replay):** Under exogenous within-cycle clearing thresholds, own-budget full-information replay reproduces any focal candidate's exact evolving budget, wins, spend, and discontinuous CPA violation indicator pointwise under CRN (`0.00e+00` max error in both single-slot `ReactiveFPA-6` and 3-slot `AuctionNet-48`) without propensity overlap or horizon penalty.
  2. **Theorem 2 (Exponential Per-Round vs. Whole-Block Separation):** Under endogenous market response, even with 100% complete auction telemetry, per-round i.i.d. exploration ($q \le 1/2$) faces a minimax lower bound of $\Omega(q^{-(H-1)}\Delta^{-2}\log(1/\delta))$ blocks, whereas Whole-Block Randomization achieves $O(q^{-1}\Delta^{-2}\log(1/\delta))$ at the exact same marginal exposure $q$.
  3. **Theorem 3 & Corollary 4 (Suffix-$k$ Windowed Control + Final-Cycle Replay & Padded Betting CS):** Under $W_1$-contractive continuing competitor dynamics ($\gamma \in (0,1)$), single-coin Suffix-$k$ control maintains constant acceptance rate $q$, cuts traffic exposure to $\frac{k}{H-1}q$, decays carryover bias geometrically as $b_k \le \min(1, L_g D_k \gamma^k)$ ($b_{H-1}=0$), admits a matching contractive shift-register identifiability threshold at gate depth $L$, and yields anytime-valid $1-\delta$ coverage via predictable betting supermartingales with zero grid union-bound penalty.

## Verified Colab NVIDIA L4 GPU Benchmark (`results/full_colab_gpu_benchmark.json`)

Trained PyTorch **BC-MLP**, **IQL (High-Vol)**, **Decision Transformer (High-RTG)**, and **Decision Transformer (CPA-Aware)** across **3 independent seeds** on **NVIDIA L4 GPU (`PyTorch 2.14.1+cu130`)** + **Tuned-Pacing** across both `ReactiveFPA-6` (6 continuing dual-pacing rivals) and `AuctionNet-48` (48 advertisers, 3 slots, aligned with `alimama-tech/AuctionNet`):

- **Exogenous Control ($\eta=0$):** Offline Replay achieves **18/18 (100%) coverage** ($|\text{err}| \le 0.016$).
- **Reactive Markets ($\eta>0, H=8, q=0.25$):**
  - **Offline Replay ($k=0$):** Collapses to **0/18 coverage** on Decision Transformers and Tuned-Pacing across both markets (underestimating CPA violation by up to **$-0.418$** on `ReactiveFPA-6` and **$-0.166$** on 48-advertiser `AuctionNet-48`).
  - **Per-Round Prefix ($q=0.25$):** Averages $\le 0.33$ accepted blocks out of 360 and produces **vacuous Betting CS width $= 1.000$** everywhere.
  - **Suffix-$k=4$ (`13%–15%` exposure) & Whole-Block ($k=7$, `24%–26%` exposure):** Cut error by 80%–98% and achieve **95%–100% empirical coverage** across 40-replication audits ($\delta=0.05$; Offline Replay = **0.0%**).

## Reproducing All Experiments & Figures

```bash
# 1. Unit tests (Theorem 1 exactness on both markets + Betting CS validity)
python tests/test_replaycert.py

# 2. Exact theoretical verification (Theorems 1–3, Gates 1–3B -> results/gonogo_validation.json)
python scripts/run_gonogo_validation.py

# 3. Full 3-seed GPU neural benchmark (CUDA GPU recommended -> results/full_colab_gpu_benchmark.json)
python scripts/run_full_paper2_colab_gpu.py

# 4. Regenerate all 4 vector figures (paper/figures/fig1..fig4.{pdf,png})
python scripts/make_figures.py
```
