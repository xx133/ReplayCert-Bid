# P-Accept Evaluation Report: main.pdf

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.057`

## Executive Verdict & Positioning

### Positioning: **Strong Accept**  |  $P(\text{Accept}) = \mathbf{91.7\%}$ *(90% CI: [78.5%, 97.7%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{73.4\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ Accept ] ── [ ★ STRONG ACCEPT ★ ]
```

> **Takeaway:** Top-tier standing well above accepted peers (competitive for Oral / Spotlight / Best Paper recognition).

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **91.7%** *(90% CI: 78.5%–97.7%)* | **3.56×** the NeurIPS base rate (25.8%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **73.4%** *(90% CI: 60.6%–83.8%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Strong Accept** (`+3.46` log-odds lift) | Cutoffs at NeurIPS: Rej `<10%` · B-Rej `<21%` · B-Acc `<46%` · Acc `<76%` · Strong `≥76%` |
| **Target Venue** | **NeurIPS** ($\pi_v = 25.8\%$ · review noise $v=2.85, m=3.5$ ($\gamma_v=0.970$)) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `codex-cli:gpt-6.2-sol` + `codex-cli:gpt-6.2-astra` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `98.8%` · Direct Pairwise `34.5%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |

---

## Dimension Standing vs. 10 Accepted NeurIPS Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Methodology** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Experiments** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Clarity** | **96.7%** | `████████████` | 1.33 | Top quartile of accepted |
| **Veto Resistance** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Overall** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+4.044`
- **Cohort-Anchored Relative Score Z-Score:** `+2.03` (candidate `8.20` vs. ref mean `4.90`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **1W-2T-0L** (`67%`, mean dominance margin `+0.83` on $[-3, +3]$) · A/B+B/A swap-consistent `33%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `NEURIPS2025_qEfgajdKea` | **WIN** | `+2.0` | A’s identifiability results explain when complete logs suffice and when coherent intervention is necessary, and the live whole-block guarantee survives the practical limits of suffix auditing. B’s preference-free reduction is a substantive advance, but its main practical extension has an unresolved mismatch between the information it counts and the labels it collects. |
| `NEURIPS2025_NEURIPS2025_xL5kQNdN6k` | **TIE (order-flip)** | `+0.0` | B closes the full-feedback benchmark gap for first-price bidding by competing with the optimal randomized hindsight policy at the near-optimal rate. A establishes a meaningful identification result, and its strongest certified matched-width traffic savings come from using established betting confidence sequences on the same whole-block assignment as its Hoeffding baseline. |
| `NEURIPS2025_NEURIPS2025_LqgWOxDlrI` | **TIE (order-flip)** | `+0.5` | B narrowly wins because its concrete matroid and knapsack constructions supply report-conditional retention, preserving the substance of its sequential revenue guarantees despite the gap in the general theorem. A establishes a credible minimax separation, but its deployable audit does not demonstrate a suffix exposure advantage at matched certification precision. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** I would support Accept on the strength of the adaptive minimax separation, the contractive identifiability construction, and the experiments that expose where replay fails. The demonstrated operating advantage belongs primarily to whole-block betting, which limits the case for an award.
- **Veto Risk / Fatal Flaw Audit (`major`):** The biggest veto risk is the failure to demonstrate a traffic advantage for deployable, audited suffix certification at matched precision. The unpaired audit produces widths of 0.846–0.989, and even a fixed padding of 0.03 erases the measured advantage over whole-block betting.

### Where Your Draft Beats Accepted Peers
- Figure 2 isolates the exposure-cap mechanism with complete telemetry, showing exact total variation falling from 1.000 to 0.296 under per-round assignment while remaining 1.000 under whole-block assignment.
- The shift-register experiment gives a sharp check on identifiability, with zero gate hits below depth 3 and hit rates of 0.2448 for suffix control and 0.0140 for independent assignments at depth 3.
- Table 1 shows 18/18 coverage in the exogenous controls and a practically consequential reactive replay error of −0.418 for Tuned-Pacing.
- The missing-conversion stress test identifies a concrete adverse-selection failure, with 6.7% coverage even at zero marginal miscalibration and 96.7%–100% after live evaluation.

### Highest-Leverage Gaps & Revision Priorities
1. The deployable audit consumes whole-block candidate traffic and yields carryover bounds of 0.359–0.499, far above the 0.0305 idealized crossover for total width 0.25.
2. Every tested competitor response is simulated, including in Criteo-300k. The non-resetting experiment covers one modeled market and leaves the independent-reset assumptions unvalidated in live traffic.
3. The operational comparison uses kernel doubly robust evaluation and a union-bounded Hoeffding switchback. A carryover-aware assignment design with comparably tight sequential inference is missing, and the main switchback comparison keeps assignment fixed while changing the interval construction.
4. Theorem 2 establishes a worst-case separation between two different exposure constraints. The benchmark uses independent prefix matching and leaves open how much information adaptive assignments can recover in structured reactive markets.

### Blind Comparative Standing Notes
1. The adaptive minimax separation and sharp identifiability threshold have convincing controlled support, with the demonstrated traffic advantage confined to whole-block testing.
2. The adaptive minimax separation and sharp identifiability threshold have the strongest combined theoretical and experimental support in the cohort, with the traffic advantage disappearing when audit costs are included.
3. The assignment-design minimax separation and sharp carryover threshold stand out, even though the deployable audit erased the measured suffix traffic savings.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Pages | Topic Sim |
| :---: | :--- | :---: | :---: |
| 1 | Mechanism Design for LLM Fine-tuning with Multiple Reward Models | 36 | `0.023` |
| 2 | Learning Counterfactual Outcomes Under Rank Preservation | 30 | `0.071` |
| 3 | NEURIPS2025_dH6KDsG5GK | 44 | `0.033` |
| 4 | Analytic Energy-Guided Policy Optimization for Offline Reinforcement Learning | 26 | `0.070` |
| 5 | NEURIPS2025_NEURIPS2025_LqgWOxDlrI | 32 | `0.016` |
| 6 | Adaptive Neighborhood-Constrained Q Learning for Offline Reinforcement Learning | 27 | `0.094` |
| 7 | No-Regret Online Autobidding Algorithms in First-price Auctions | 35 | `0.137` |
| 8 | Efficient Preference-Based Reinforcement Learning: Randomized Exploration Meets Experimental Design | 37 | `0.045` |
| 9 | Design-Based Bandits Under Network Interference: Trade-Off Between Regret and Statistical Inference | 24 | `0.024` |
| 10 | Improved Regret Bounds for Linear Bandits with Heavy-Tailed Rewards | 25 | `0.055` |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
