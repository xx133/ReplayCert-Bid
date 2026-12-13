# P-Accept Evaluation Report: main.pdf

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.047`

## Executive Verdict & Positioning

### Positioning: **Accept**  |  $P(\text{Accept}) = \mathbf{86.8\%}$ *(90% CI: [72.5%, 96.0%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{67.9\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ ★ ACCEPT ★ ] ── [ Strong Accept ]
```

> **Takeaway:** Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers.

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **86.8%** *(90% CI: 72.5%–96.0%)* | **3.37×** the NeurIPS base rate (25.8%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **67.9%** *(90% CI: 56.2%–80.0%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Accept** (`+2.94` log-odds lift) | Cutoffs at NeurIPS: Rej `<10%` · B-Rej `<21%` · B-Acc `<46%` · Acc `<76%` · Strong `≥76%` |
| **Target Venue** | **NeurIPS** ($\pi_v = 25.8\%$ · review noise $v=2.85, m=3.5$ ($\gamma_v=0.970$)) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `codex-cli:gpt-6.2-sol` + `codex-cli:gpt-6.2-astra` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `95.3%` · Direct Pairwise `51.5%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |

---

## Dimension Standing vs. 10 Accepted NeurIPS Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |
| **Methodology** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Experiments** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |
| **Clarity** | **96.7%** | `████████████` | 1.33 | Top quartile of accepted |
| **Veto Resistance** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Overall** | **96.7%** | `████████████` | 1.33 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+3.258`
- **Cohort-Anchored Relative Score Z-Score:** `+1.59` (candidate `7.30` vs. ref mean `4.71`)
- **Permutation Stability ($\sigma_{perm}$):** `0.058`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **2W-1T-0L** (`83%`, mean dominance margin `+1.50` on $[-3, +3]$) · A/B+B/A swap-consistent `67%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `NEURIPS2025_NEURIPS2025_qgi5TfBXBw` | **WIN** | `+2.0` | A establishes an information-theoretic separation at matched exposure and derives an experimental design from it, with exact whole-block certification available when the suffix bias cannot be bounded. B's benchmark gains are credible, but the soft penalty and policy extraction leave the central link between its geometric theory and its learned policy unproved. |
| `NEURIPS2025_lcUpF96w7Z` | **WIN** | `+2.5` | A establishes an information limit and an experimental design that overcomes it at matched exposure, with its empirical limitations concentrated in the reduced-exposure guarantee. B offers a competitive offline RL heuristic, but its theory leaves the implemented guidance error uncontrolled and its benchmarks do not isolate the contribution of the analytic approximation. |
| `NEURIPS2025_NEURIPS2025_LqgWOxDlrI` | **TIE (order-flip)** | `+0.0` | B narrowly wins because its displayed matroid and knapsack constructions furnish the report-conditional guarantees that its general black-box statement lacks, supporting concrete advances in sequential revenue approximation. A's minimax separation is substantive, but its main practical gain in exposure depends on a carryover bound that the evaluation only estimates. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`weak`):** I would withhold active support for acceptance. The theoretical separation is worth discussing, but the operational advantage depends on telemetry and bias calibration that the evaluation does not establish.
- **Veto Risk / Fatal Flaw Audit (`major`):** The traffic-saving certification claim depends on a valid carryover bound for k < H − 1. The experiments use simulator-only common-random-number diagnostics without a simultaneous calibration guarantee, leaving the advertised anytime-valid deployment procedure unverified.

### Where Your Draft Beats Accepted Peers
- Figure 2c isolates the predicted identifiability threshold at gate depth 3. The gate-hit rate is 0 at k = 2 and 0.2448 at k = 3, versus 0.0140 under independent per-round assignment.
- The 800-block exogenous coupling check reports zero pointwise discrepancies in spend, conversions, and CPA violation across both simulated auction formats.
- Table 1 exposes a practically large reactive replay error. For Tuned-Pacing in ReactiveFPA-6, signed CPA-risk error falls from −0.418 with offline replay to −0.008 with k = 4.
- Figure 4 shows where unpadded intervals miss at k ≤ 2, making residual carryover visible even when a suffix produces accepted samples at a constant rate.

### Highest-Leverage Gaps & Revision Priorities
1. The experiments supply no deployment-feasible way to validate the carryover bound required for anytime coverage with a short suffix.
2. Neither simulator tests missing counterfactual slot conversions, bid-dependent within-cycle clearing thresholds, or a continuous market without independent resets.
3. The evaluation omits a strong carryover-aware estimator baseline and an exposure comparison at a common interval half-width.
4. Coverage is measured against noisy 400-block Monte Carlo references, with 40 replications on only two bidders in the dedicated audit.

### Blind Comparative Standing Notes
1. The suffix identifiability result and replay checks establish a substantive contribution, with production certification still contingent on an unvalidated carryover bound.
2. A precise identifiability result and targeted simulation checks make this the strongest paper, though traffic-saving certification still depends on an unvalidated carryover bound.
3. The suffix-replay design combines a substantive identifiability result with controlled simulator evidence, but short-suffix certification still requires a carryover bound the evaluation does not establish.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Pages | Topic Sim |
| :---: | :--- | :---: | :---: |
| 1 | Mechanism Design for LLM Fine-tuning with Multiple Reward Models | 36 | `0.032` |
| 2 | Learning Counterfactual Outcomes Under Rank Preservation | 30 | `0.048` |
| 3 | NEURIPS2025_8P3QNSckMp | — | `0.000` |
| 4 | NEURIPS2025_dH6KDsG5GK | 44 | `0.032` |
| 5 | Analytic Energy-Guided Policy Optimization for Offline Reinforcement Learning | 26 | `0.065` |
| 6 | NEURIPS2025_NEURIPS2025_LqgWOxDlrI | 32 | `0.016` |
| 7 | Adaptive Neighborhood-Constrained Q Learning for Offline Reinforcement Learning | 27 | `0.078` |
| 8 | No-Regret Online Autobidding Algorithms in First-price Auctions | 35 | `0.136` |
| 9 | Efficient Preference-Based Reinforcement Learning: Randomized Exploration Meets Experimental Design | 37 | `0.039` |
| 10 | Design-Based Bandits Under Network Interference: Trade-Off Between Regret and Statistical Inference | 24 | `0.021` |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
