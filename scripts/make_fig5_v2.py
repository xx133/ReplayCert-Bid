"""Generate Figure 5 (v2 upgrades): Intraday Failure-and-Repair, Prop 5 Audit Tradeoff,
and Certified Safe Policy Selection (incl. Kernel DR-OPE, HT Hoeffding, Real Criteo 300k).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.5,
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
C_SLATE = "#4D5B6A"
C_SKY = "#56B4E9"


def make_fig5_v2() -> None:
    v2 = json.loads((RES_DIR / "v2_upgrades_stress_and_selection.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    plt.subplots_adjust(wspace=0.30)

    # Panel (a): Intraday-Reactive Failure-and-Repair Stress Sweep
    ax = axes[0]
    in_d = v2["intraday_stress"]
    etas = [0.0, 0.15, 0.35, 0.60]
    ekeys = ["0.0", "0.15", "0.35", "0.6"]
    off_c = [in_d[k]["offline"]["cov"] * 100 for k in ekeys]
    wbr_c = [in_d[k]["wb_replay"]["cov"] * 100 for k in ekeys]
    wbl_c = [in_d[k]["wb_live_betting"]["cov"] * 100 for k in ekeys]
    wbl_w = [in_d[k]["wb_live_betting"]["mean_width"] for k in ekeys]
    wbh_w = [in_d[k]["wb_live_hoeff"]["mean_width"] for k in ekeys]

    ax.axhline(95.0, color=C_SLATE, ls="--", lw=1.1, label=r"Nominal $95\%$")
    ax.plot(etas, wbl_c, "-s", color=C_BLUE, lw=2.2, ms=5.5, label="WB-Live Exec. (Betting)")
    ax.plot(etas, wbr_c, "-o", color=C_ORANGE, lw=2.1, ms=5.5, label="WB + Final Replay (breaks!)")
    ax.plot(etas, off_c, ":^", color=C_RED, lw=1.9, ms=5.2, label="Offline Replay ($k{=}0$)")
    ax.annotate(f"Betting $w={wbl_w[-1]:.2f}$\nvs Hoeff $w={wbh_w[-1]:.2f}$",
                xy=(0.60, wbl_c[-1]), xytext=(0.24, 72),
                fontsize=7.3, color=C_BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
                bbox=dict(boxstyle="round,pad=0.22", fc="#F0F7FF", ec=C_BLUE, lw=0.6))
    ax.set_xticks(etas)
    ax.set_ylim(-6, 112)
    ax.set_xlabel(r"Intraday rival reactivity $\eta_{\mathrm{intra}}$")
    ax.set_ylabel("Empirical CS Coverage (%)")
    ax.set_title("(a) Intraday Breach & Live-Exec Repair")
    ax.legend(loc="center left", bbox_to_anchor=(0.13, 0.38), frameon=True, framealpha=0.95, fontsize=7.0)

    # Panel (b): Proposition 5 Deployable Randomized Audit vs Whole-Block (Total Cost!)
    ax = axes[1]
    p5 = v2["prop5_randomized_audit"]["horizons"]
    hkeys = ["naud50_N300", "naud80_N800", "naud100_N1600"]
    labels = ["$N{=}300$\n($n_{\\mathrm{aud}}{=}50$)", "$N{=}800$\n($n_{\\mathrm{aud}}{=}80$)", "$N{=}1600$\n($n_{\\mathrm{aud}}{=}100$)"]
    xs = np.arange(len(hkeys))
    bw = 0.34
    p5_w = [p5[k]["prop5_width"] for k in hkeys]
    wb_w = [p5[k]["wb_width"] for k in hkeys]
    p5_e = [p5[k]["prop5_tot_exp"] * 100 for k in hkeys]
    wb_e = [p5[k]["wb_tot_exp"] * 100 for k in hkeys]

    b1 = ax.bar(xs - bw / 2, p5_w, bw, color=C_ORANGE, edgecolor="#222", lw=0.5, label="Prop. 5 Audited Suffix-$k{=}4$")
    b2 = ax.bar(xs + bw / 2, wb_w, bw, color=C_BLUE, edgecolor="#222", lw=0.5, label="Whole-Block ($k{=}7, b{=}0$)")
    for r1, e1 in zip(b1, p5_e):
        ax.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 0.02, f"exp\n{e1:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#8A5600", fontweight="bold")
    for r2, e2 in zip(b2, wb_e):
        ax.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 0.02, f"exp\n{e2:.1f}%", ha="center", va="bottom", fontsize=6.8, color=C_BLUE, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("End-to-End CS Width (100% / 97% cov)")
    ax.set_title("(b) Prop. 5 Unpaired Audit vs. Whole-Block")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.2)

    # Panel (c): Certified Safe Policy Selection (ReactiveFPA-6 & Real Criteo 300k, matched total budget)
    ax = axes[2]
    m1 = v2["safe_selection_and_criteo"]["envs"]["reactive_fpa6"]["methods"]
    m2 = v2["safe_selection_and_criteo"]["envs"]["criteo_300k"]["methods"]
    lbl_a, lbl_b = "ReactiveFPA-6", "Real Criteo-300k"

    meths = [
        ("Offline Replay (k=0)", "Offline\nReplay"),
        ("Kernel DR-OPE (Offline)", "Kernel\nDR-OPE"),
        ("HT Switchback (Hoeff CS)", "HT-SB\n(Hoeff)"),
        ("Suffix-k=4 (Betting CS)", "Suffix-4\n(Betting)"),
        ("Whole-Block (Betting CS)", "Whole-Blk\n(Betting)"),
    ]
    xs = np.arange(len(meths))
    bw = 0.34
    fcr1 = [m1[k]["fcr"] * 100 for k, _ in meths]
    sv1 = [m1[k]["safe_val_pct"] for k, _ in meths]
    sv2 = [m2[k]["safe_val_pct"] for k, _ in meths]
    fcr2 = [m2[k]["fcr"] * 100 for k, _ in meths]

    ax.bar(xs - bw / 2, sv1, bw, color=C_BLUE, edgecolor="#222", lw=0.5, label=f"{lbl_a} SafeVal%")
    ax.bar(xs + bw / 2, sv2, bw, color=C_TEAL, edgecolor="#222", lw=0.5, label=f"{lbl_b} SafeVal%")
    for i, (f1, f2, s1, s2) in enumerate(zip(fcr1, fcr2, sv1, sv2)):
        if f1 > 5.0:
            ax.text(i - bw / 2, max(s1, 4) + 3, f"FCR\n{f1:.0f}%", ha="center", va="bottom", fontsize=6.6, color=C_RED, fontweight="bold")
        if f2 > 5.0:
            ax.text(i + bw / 2, max(s2, 4) + 3, f"FCR\n{f2:.0f}%", ha="center", va="bottom", fontsize=6.6, color=C_RED, fontweight="bold")
        if i == 2:
            ax.text(i, 7, "100%\nabstain\n(0% FCR)", ha="center", va="bottom", fontsize=6.5, color=C_SLATE, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in meths], fontsize=7.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Certified Safe Value (% Oracle)")
    ax.set_title("(c) Certified Safe Policy Selection")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)

    fig.savefig(FIG_DIR / "fig5_v2_stress_and_selection.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / "fig5_v2_stress_and_selection.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig5_v2_stress_and_selection.pdf & .png")


if __name__ == "__main__":
    make_fig5_v2()
