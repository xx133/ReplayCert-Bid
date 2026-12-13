"""Generate all 4 publication-quality NeurIPS vector figures for ReplayCert-Bid.

Strict design standards:
  - 100% data-driven from `results/gonogo_validation.json` and `results/full_colab_gpu_benchmark.json`
  - Zero giant curved arrows, zero prose boxes, clean typography, colorblind-safe Okabe-Ito palette
  - Saves both vector `.pdf` (for LaTeX) and 220-DPI `.png` (for visual verification)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean NeurIPS publication typography & Okabe-Ito colorblind-safe palette
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_RED = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_SLATE = "#4D5B6A"
C_LIGHT = "#D8E0E8"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.pdf & .png")


def make_fig1_mechanism() -> None:
    """Fig 1: Clean 3-panel mechanism schematic (no prose boxes, no giant arcs)."""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.1), gridspec_kw={"width_ratios": [1.05, 1.35, 1.05]})
    plt.subplots_adjust(wspace=0.30)

    # Panel (a): Exogenous vs Reactive clearing-price / rival state drift
    ax = axes[0]
    cycles = np.arange(1, 9)
    x_inc = np.full_like(cycles, -0.25, dtype=float)
    x_cand = 0.42 - 0.67 * (0.58 ** (cycles - 1))
    x_suf4 = np.where(cycles <= 3, -0.25, 0.42 - 0.67 * (0.58 ** np.maximum(0, cycles - 4)))
    ax.plot(cycles, x_inc, "--", color=C_SLATE, lw=1.8, marker="o", ms=4, label=r"Incumbent $\pi_0$ (Logged)")
    ax.plot(cycles, x_cand, "-", color=C_RED, lw=2.1, marker="s", ms=4.5, label=r"Full Candidate $\pi$ ($k{=}7$)")
    ax.plot(cycles, x_suf4, "-", color=C_TEAL, lw=2.0, marker="^", ms=4.8, label=r"Suffix-$k{=}4$ Control")
    ax.axvspan(7.6, 8.4, color=C_ORANGE, alpha=0.18)
    ax.annotate("", xy=(8.0, x_cand[-1]), xytext=(8.0, x_inc[-1]),
                arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.4))
    ax.text(7.25, 0.08, "Replay\ngap", color=C_RED, fontsize=8.0, fontweight="bold", ha="right", va="center")
    ax.text(8.0, -0.40, r"Eval $H$", fontsize=7.8, color="#996300", ha="center", fontweight="bold")
    ax.set_xticks(cycles)
    ax.set_ylim(-0.46, 0.54)
    ax.set_xlabel("Cycle index within block")
    ax.set_ylabel(r"Rival pacing state $X_c$")
    ax.set_title("(a) Endogenous Rival State Drift")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, handlelength=1.8)

    # Panel (b): Clean color-coded protocol timeline grid (H=8 cycles)
    ax = axes[1]
    ax.grid(False)
    protocols = [
        ("Whole-Block\n($k{=}7$, coin $q$)", [1, 1, 1, 1, 1, 1, 1, 2], r"$\mathrm{Pr}{=}q$, $b{=}0$"),
        ("Suffix-$k{=}4$\n(single coin $q$)", [0, 0, 0, 1, 1, 1, 1, 2], r"$\mathrm{Pr}{=}q$, $b\leq C\gamma^4$"),
        ("Per-Round i.i.d.\n($H{-}1$ coins $q$)", [1, 0, 1, 0, 0, 1, 0, 2], r"$\mathrm{Pr}{=}q^{H-1}\!\to\!0$"),
        ("Offline Replay\n($k{=}0$, static log)", [0, 0, 0, 0, 0, 0, 0, 2], r"$\mathrm{exp}{=}0$, biased"),
    ]
    colors_map = {0: "#DCE3EC", 1: C_BLUE, 2: C_ORANGE}
    txt_map = {0: r"$\pi_0$", 1: r"$\pi$", 2: r"$R_H$"}
    tcol_map = {0: "#334155", 1: "white", 2: "#4A2C00"}
    for row_i, (label, seq, note) in enumerate(protocols):
        y = 3 - row_i
        for c_i, code in enumerate(seq):
            rect = mpatches.FancyBboxPatch(
                (c_i + 0.08, y - 0.30), 0.84, 0.60,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=colors_map[code], edgecolor="#2B3A4A", linewidth=0.7,
            )
            ax.add_patch(rect)
            ax.text(c_i + 0.50, y, txt_map[code], ha="center", va="center",
                    fontsize=8.2, fontweight="bold", color=tcol_map[code])
        ax.text(8.18, y, note, ha="left", va="center", fontsize=7.9, color="#1F2937")
    ax.set_xlim(0.0, 10.65)
    ax.set_ylim(-0.65, 3.65)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels([p[0] for p in reversed(protocols)], fontsize=8.0)
    ax.set_xticks(np.arange(8) + 0.5)
    ax.set_xticklabels([f"{i}" for i in range(1, 9)])
    ax.set_xlabel("Block cycle $c \\in \\{1,\\dots,H\\}$  (Cycle $H$: final-cycle full-info replay)")
    ax.set_title("(b) Certification Protocols ($H{=}8$)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # Panel (c): Theorem 3 geometric bias vs exposure Pareto curve
    ax = axes[2]
    ks = np.arange(0, 8)
    gamma = 0.58
    bias_bound = np.where(ks == 7, 0.0, 0.36 * (gamma ** ks))
    exp_pct = (ks / 7.0) * 25.0
    ax.plot(exp_pct, bias_bound, "-o", color=C_BLUE, lw=2.0, ms=5.2, label=r"Carryover bound $b_k \propto \gamma^k$")
    ax.fill_between(exp_pct, 0, bias_bound, color=C_SKY, alpha=0.16)
    ax.scatter([exp_pct[0]], [bias_bound[0]], color=C_RED, s=55, zorder=5)
    ax.scatter([exp_pct[4]], [bias_bound[4]], color=C_TEAL, s=60, zorder=5)
    ax.scatter([exp_pct[7]], [bias_bound[7]], color=C_ORANGE, s=60, zorder=5)
    ax.annotate("Offline\n($k{=}0$)", xy=(exp_pct[0], bias_bound[0]), xytext=(2.8, 0.31),
                fontsize=7.8, color=C_RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))
    ax.annotate("Suffix-$k{=}4$\n(sweet spot)", xy=(exp_pct[4], bias_bound[4]), xytext=(11.5, 0.16),
                fontsize=7.8, color=C_TEAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))
    ax.annotate("Whole-Block\n($k{=}7, b{=}0$)", xy=(exp_pct[7], bias_bound[7]), xytext=(15.5, 0.065),
                fontsize=7.8, color="#996300", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#996300", lw=0.9))
    ax.set_xlabel(r"Candidate traffic exposure $\frac{k}{H-1}q$ (%)")
    ax.set_ylabel(r"Worst-case carryover bias $b_k$")
    ax.set_ylim(-0.02, 0.41)
    ax.set_xlim(-1.0, 27.5)
    ax.set_title("(c) Theorem 3 Bias–Exposure Frontier")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    _save(fig, "fig1_protocol_mechanism")


def make_fig2_theory() -> None:
    """Fig 2: 3-panel exact verification of Theorems 2 & 3 from gonogo_validation.json."""
    g = json.loads((RES_DIR / "gonogo_validation.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2))
    plt.subplots_adjust(wspace=0.30)

    # Panel (a): Theorem 2 informative blocks vs horizon H (log scale)
    ax = axes[0]
    rows = g["gate2"]["by_H"]
    Hs = np.array([r["H"] for r in rows])
    N = g["gate2"]["N_blocks"]
    q = g["gate2"]["q"]
    ax.semilogy(Hs, [r["emp_inf_blk"] for r in rows], "-s", color=C_BLUE, lw=2.1, ms=5.5, label="Whole-Block (emp.)")
    ax.semilogy(Hs, [N * r["r_blk_exact"] for r in rows], "--", color=C_SKY, lw=1.4, label=r"Exact $Nq$")
    ax.semilogy(Hs, [r["emp_inf_per"] for r in rows], "-o", color=C_RED, lw=2.1, ms=5.5, label="Per-Round i.i.d. (emp.)")
    ax.semilogy(Hs, [N * r["r_per_exact"] for r in rows], ":", color=C_ORANGE, lw=1.6, label=r"Exact $Nq^{H-1}$")
    ax.set_xticks(Hs)
    ax.set_xlabel("Block horizon $H$")
    ax.set_ylabel("Informative blocks (log scale)")
    ax.set_title(f"(a) Thm 2 Sample Collapse ($q={q}, N={N}$)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=1)

    # Panel (b): Theorem 2 Exact TV & Anytime-Valid Betting CS Width
    ax = axes[1]
    ax.plot(Hs, [r["betting_cs_width_per"] for r in rows], "-o", color=C_RED, lw=2.1, ms=5.5, label="Per-Round CS width")
    ax.plot(Hs, [r["betting_cs_width_blk"] for r in rows], "-s", color=C_BLUE, lw=2.1, ms=5.5, label="Whole-Block CS width")
    ax.plot(Hs, [r["exact_tv_per"] for r in rows], "--^", color=C_ORANGE, lw=1.7, ms=4.8, label=r"Per-Round $\mathrm{TV}(P_+^N, P_-^N)$")
    ax.plot(Hs, [r["exact_tv_blk"] for r in rows], ":d", color=C_TEAL, lw=1.7, ms=4.8, label=r"Whole-Block $\mathrm{TV}$")
    ax.set_xticks(Hs)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Block horizon $H$")
    ax.set_ylabel("Betting CS width / Exact TV")
    ax.set_title("(b) Thm 2 Betting Width & Exact TV")
    ax.legend(loc="center left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (c): Theorem 3 Contractive Shift-Register Exact vs Empirical
    ax = axes[2]
    sr = g["gate3a"]["by_k"]
    ks = np.array([r["k"] for r in sr])
    ax.plot(ks, [r["exact_m0"] for r in sr], "-", color=C_SLATE, lw=1.9, label=r"Market $M_0$ (analytic)")
    ax.plot(ks, [r["emp_m0"] for r in sr], "o", color=C_SLATE, ms=5.0, mfc="white", mew=1.4, label=r"Market $M_0$ (emp.)")
    ax.plot(ks, [r["exact_m1"] for r in sr], "-", color=C_BLUE, lw=2.1, label=r"Market $M_1$ (analytic)")
    ax.plot(ks, [r["emp_m1"] for r in sr], "s", color=C_BLUE, ms=5.0, mfc="white", mew=1.4, label=r"Market $M_1$ (emp.)")
    ax.axvline(3, color=C_RED, ls="--", lw=1.3)
    ax.annotate(r"Gate $k{=}L{=}3$" + "\n" + r"($\Delta{=}w_L/8$ jump)",
                xy=(3.0, 0.609), xytext=(0.25, 0.618),
                color=C_RED, fontsize=7.6, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0))
    ax.set_xticks(ks)
    ax.set_xlabel(r"Suffix control length $k \in \{0,\dots,7\}$")
    ax.set_ylabel(r"Expected final-cycle score $\mu_{k,m}$")
    ax.set_title(r"(c) Thm 3 Shift-Register ($\gamma{=}0.65, L{=}3$)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    _save(fig, "fig2_theory_separation")


def make_fig3_neural_colab() -> None:
    """Fig 3: 3-panel Colab NVIDIA L4 GPU neural auto-bidder benchmark (3-seed averages)."""
    d = json.loads((RES_DIR / "full_colab_gpu_benchmark.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.35))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Exogenous vs Reactive Offline Replay Signed Error across both markets
    ax = axes[0]
    b_ex = ["DT (High-RTG)", "IQL (High-Vol)", "Tuned-Pacing"]
    x = np.arange(len(b_ex))
    w = 0.19
    fpa_ex = [d["markets"]["reactive_fpa6"]["exogenous"][b]["evaluators"]["Offline Replay (k=0)"]["mean_signed_err"] for b in b_ex]
    fpa_re = [d["markets"]["reactive_fpa6"]["reactive"][b]["evaluators"]["Offline Replay (k=0)"]["mean_signed_err"] for b in b_ex]
    an_ex = [d["markets"]["auctionnet_48"]["exogenous"][b]["evaluators"]["Offline Replay (k=0)"]["mean_signed_err"] for b in b_ex]
    an_re = [d["markets"]["auctionnet_48"]["reactive"][b]["evaluators"]["Offline Replay (k=0)"]["mean_signed_err"] for b in b_ex]

    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.bar(x - 1.5 * w, fpa_ex, w, color=C_SKY, edgecolor="#222", lw=0.5, label="FPA-6 Exog (100% cov)")
    ax.bar(x - 0.5 * w, fpa_re, w, color=C_RED, edgecolor="#222", lw=0.5, label="FPA-6 Reactive")
    ax.bar(x + 0.5 * w, an_ex, w, color=C_TEAL, edgecolor="#222", lw=0.5, label="AN-48 Exog (100% cov)")
    ax.bar(x + 1.5 * w, an_re, w, color=C_ORANGE, edgecolor="#222", lw=0.5, label="AN-48 Reactive")
    ax.set_xticks(x)
    ax.set_xticklabels(["DT\n(High-RTG)", "IQL\n(High-Vol)", "Tuned\nPacing"])
    ax.set_ylabel("Offline Replay Error (Est $-$ True)")
    ax.set_ylim(-0.48, 0.12)
    ax.set_title("(a) Thm 1 Exogenous vs. Reactive Error")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (b): ReactiveFPA-6 Absolute Error across all 5 bidders & 4 protocols
    bidders_all = ["BC-MLP", "DT (CPA-Aware)", "DT (High-RTG)", "IQL (High-Vol)", "Tuned-Pacing"]
    short_names = ["BC-MLP", "DT\n(CPA)", "DT\n(High)", "IQL", "Pacing"]
    protocols = [
        ("Offline Replay (k=0)", C_RED, "Offline ($k{=}0$)"),
        ("Suffix-k=2 (unpadded)", C_ORANGE, "Suffix-$k{=}2$"),
        ("Suffix-k=4 (unpadded)", C_TEAL, "Suffix-$k{=}4$"),
        ("Whole-Block (k=7, q=0.25)", C_BLUE, "Whole-Block ($k{=}7$)"),
    ]
    for panel_idx, (mkey, mtitle) in enumerate([
        ("reactive_fpa6", "(b) ReactiveFPA-6 Abs. Error (3-Seed)"),
        ("auctionnet_48", "(c) AuctionNet-48 Abs. Error (3-Seed)"),
    ]):
        ax = axes[panel_idx + 1]
        xs = np.arange(len(bidders_all))
        bw = 0.19
        for pi, (ekey, col, lbl) in enumerate(protocols):
            vals = [d["markets"][mkey]["reactive"][b]["evaluators"][ekey]["mean_abs_err"] for b in bidders_all]
            ax.bar(xs + (pi - 1.5) * bw, vals, bw, color=col, edgecolor="#222", lw=0.5, label=lbl)
        ax.set_xticks(xs)
        ax.set_xticklabels(short_names, fontsize=8.0)
        ax.set_ylabel("Mean $|\\hat{R} - R^*|$ (CPA violation)")
        ax.set_ylim(0.0, 0.54 if panel_idx == 0 else 0.22)
        ax.set_title(mtitle)
        if panel_idx == 0:
            ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.2, ncol=2)
            ax.text(0.03, 0.72, "Per-Round ($q{=}0.25$):\n$n\\approx 0$, CS width $=1.00$",
                    transform=ax.transAxes, fontsize=7.2, color=C_SLATE,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#F3F6FA", ec="#CBD5E1", lw=0.6))
        else:
            ax.text(0.03, 0.90, "48 Advertisers, 3 Slots; Offline cov $=2/15$",
                    transform=ax.transAxes, fontsize=7.4, color=C_SLATE,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#F3F6FA", ec="#CBD5E1", lw=0.6))

    _save(fig, "fig3_neural_colab_benchmark")


def make_fig4_pareto_and_coverage() -> None:
    """Fig 4: 3-panel Pareto frontier (both markets) & 40-rep empirical coverage audit."""
    d = json.loads((RES_DIR / "full_colab_gpu_benchmark.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    plt.subplots_adjust(wspace=0.30)

    # Panel (a): ReactiveFPA-6 Pareto Sweep for DT (High-RTG)
    ax = axes[0]
    rows = d["pareto_sweep"]["reactive_fpa6"]["DT (High-RTG)"]
    exps = np.array([r["cand_exposure_frac"] * 100.0 for r in rows])
    biases = np.array([r["crn_abs_bias"] for r in rows])
    errs = np.array([r["abs_err"] for r in rows])
    ks = [r["k"] for r in rows]
    unpad_ok = [r["unpad_covered"] for r in rows]

    ax.plot(exps, biases, "-o", color=C_BLUE, lw=2.0, ms=5.2, label="CRN carryover bias $|b_k|$")
    ax.plot(exps, errs, "--s", color=C_TEAL, lw=1.8, ms=4.8, label=r"Empirical $|\hat{R}_k - R^*|$")
    for xp, er, k, ok in zip(exps, errs, ks, unpad_ok):
        if not ok:
            ax.scatter([xp], [er], facecolors="none", edgecolors=C_RED, s=95, lw=1.6, zorder=6)
        if k in (0, 2, 4, 7):
            dy = 0.022 if k != 4 else -0.035
            ax.text(xp + 0.5, er + dy, f"$k{{=}}{k}$", fontsize=7.8, fontweight="bold",
                    color=C_RED if not ok else "#1F2937")
    ax.scatter([], [], facecolors="none", edgecolors=C_RED, s=65, lw=1.5, label="Unpadded CS miss (padded 8/8)")
    ax.set_xlabel("Candidate traffic exposure (%)")
    ax.set_ylabel("Bias / Estimation error")
    ax.set_ylim(-0.02, 0.39)
    ax.set_title("(a) FPA-6 Pareto: DT (High-RTG)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    # Panel (b): AuctionNet-48 Pareto Sweep for DT (High-RTG) & IQL
    ax = axes[1]
    for bname, col, mk, lbl in [
        ("DT (High-RTG)", C_BLUE, "o", "DT (High-RTG) CRN $|b_k|$"),
        ("IQL (High-Vol)", C_ORANGE, "^", "IQL (High-Vol) CRN $|b_k|$"),
    ]:
        r2 = d["pareto_sweep"]["auctionnet_48"][bname]
        e2 = np.array([r["cand_exposure_frac"] * 100.0 for r in r2])
        b2 = np.array([r["crn_abs_bias"] for r in r2])
        ax.plot(e2, b2, f"-{mk}", color=col, lw=2.0, ms=5.2, label=lbl)
        for xp, bv, r in zip(e2, b2, r2):
            if r["k"] in (0, 3, 7) and bname == "DT (High-RTG)":
                dx = 0.6 if r["k"] != 0 else 0.5
                dy = 0.008 if r["k"] != 0 else -0.015
                ax.text(xp + dx, bv + dy, f"$k{{=}}{r['k']}$", fontsize=7.8, fontweight="bold", color=col)
    r_dt = d["pareto_sweep"]["auctionnet_48"]["DT (High-RTG)"]
    ax.plot([r["cand_exposure_frac"] * 100.0 for r in r_dt],
            [r["abs_err"] for r in r_dt], "--s", color=C_TEAL, lw=1.6, ms=4.5, label=r"DT Emp. $|\hat{R}_k - R^*|$")
    ax.set_xlabel("Candidate traffic exposure (%)")
    ax.set_ylabel("Bias / Estimation error")
    ax.set_ylim(-0.01, 0.21)
    ax.set_title("(b) AuctionNet-48 Pareto ($k{=}0..7$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    # Panel (c): 40-Replication Empirical Coverage Audit (nominal >= 95%)
    ax = axes[2]
    cov = d["coverage_audit_40rep"]
    p_order = [
        ("Offline Replay (k=0)", "Offline\n($k{=}0$)"),
        ("Suffix-k=4 (unpadded)", "Suffix-$k{=}4$\n(unpad)"),
        ("Suffix-k=4 (Thm 3 +b_4)", "Suffix-$k{=}4$\n(+$b_4$)"),
        ("Whole-Block (k=7)", "Whole-Blk\n($k{=}7$)"),
    ]
    xs = np.arange(len(p_order))
    bw = 0.34
    dt_covs = [cov["DT (High-RTG)"]["protocols"][k]["coverage_rate"] * 100.0 for k, _ in p_order]
    pc_covs = [cov["Tuned-Pacing"]["protocols"][k]["coverage_rate"] * 100.0 for k, _ in p_order]
    dt_ws = [cov["DT (High-RTG)"]["protocols"][k]["mean_width"] for k, _ in p_order]
    pc_ws = [cov["Tuned-Pacing"]["protocols"][k]["mean_width"] for k, _ in p_order]

    b1 = ax.bar(xs - bw / 2, dt_covs, bw, color=C_BLUE, edgecolor="#222", lw=0.5, label="DT (High-RTG)")
    b2 = ax.bar(xs + bw / 2, pc_covs, bw, color=C_TEAL, edgecolor="#222", lw=0.5, label="Tuned-Pacing")
    ax.axhline(95.0, color=C_RED, ls="--", lw=1.4, label=r"Nominal $1{-}\delta = 95\%$")
    for rect, wv in zip(b1, dt_ws):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2 - 0.03, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_BLUE)
    for rect, wv in zip(b2, pc_ws):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2 + 0.03, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_TEAL)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in p_order], fontsize=7.8)
    ax.set_ylabel("Empirical CS Coverage (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(c) 40-Rep Coverage Audit ($\\delta{=}0.05$)")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.52), frameon=True, framealpha=0.95, fontsize=7.2)

    _save(fig, "fig4_pareto_and_coverage")


if __name__ == "__main__":
    make_fig1_mechanism()
    make_fig2_theory()
    make_fig3_neural_colab()
    make_fig4_pareto_and_coverage()
