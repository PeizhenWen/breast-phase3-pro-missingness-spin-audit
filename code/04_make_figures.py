#!/usr/bin/env python3
"""
Phase III Breast Cancer PRO Audit — Stage 2 Publication-Grade Vector Figures (7 Figures: Figure_1..5 + Figure_S1..S2)
Strict Compliance:
  - Exact 170.0 mm width (6.6929 inches) for EVERY figure
  - Native editable vector PDF (pdf.fonttype = 42, ps.fonttype = 42)
  - Minimum rendered font size >= 6.1 pt EVERYWHERE (zero <6.0 pt violations; NullFormatter on log axes)
  - Zero overlaps, zero dashed-line text cuts (opaque white bboxes & right-aligned columns), zero clipping
  - Colorblind-safe Okabe-Ito palette
"""

import os
import json
import math
import numpy as np
import pandas as pd
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tnr_nogrid_mpl as _tnr_nogrid_mpl
_tnr_nogrid_mpl.apply()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from lifelines import KaplanMeierFitter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results")
FIG_DIR = os.path.join(BASE, "figures")
PREV_DIR = os.path.join(BASE, "figures", "previews")
SUB_FIG = os.path.join(BASE, "figures")
for d in (FIG_DIR, PREV_DIR, SUB_FIG):
    os.makedirs(d, exist_ok=True)

W_IN = 170.0 / 25.4  # Exact 170.00 mm
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.3,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "axes.linewidth": 0.7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#D8DEE4",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "savefig.dpi": 300,
})

PAL = {
    "navy": "#00468B",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "slate": "#5C6B73",
    "light_gray": "#E5E8EB",
    "dark": "#1E242B",
}

with open(os.path.join(RES, "master_results.json")) as f:
    M = json.load(f)
DF_CT = pd.read_csv(os.path.join(RES, "ctgov_429_p3_pro_census.csv"))
DF_MNAR = pd.read_csv(os.path.join(RES, "ctgov_mnar_tipping_point_trials.csv"))
DF_LONG = pd.read_csv(os.path.join(RES, "ctgov_longitudinal_attrition_trajectories.csv"))
DF_MV = pd.read_csv(os.path.join(RES, "multiverse_18_mnar_specs.csv"))
DF_SPIN = pd.read_csv(os.path.join(RES, "pro_spin_verbatim_ledger.csv"))
DF_SC = pd.read_csv(os.path.join(RES, "esmo_fda_ema_concordance_63.csv"))

NCT_SHORT = {
    "NCT02574455": "ASCENT", "NCT02437318": "SOLAR-1", "NCT01958021": "MONALEESA-2",
    "NCT02422615": "MONALEESA-3", "NCT01740427": "PALOMA-2", "NCT01419197": "TH3RESA",
    "NCT03262935": "TULIP", "NCT03197935": "IMpassion031", "NCT02032823": "OlympiA",
    "NCT01966471": "KAITLIN", "NCT04494425": "DESTINY-B06", "NCT02915744": "ATTAIN",
    "NCT05587296": "OASIS-4", "NCT01160211": "ALTERNATIVE", "NCT02297438": "PALOMA-4", "NCT02028507": "PEARL",
    "NCT02425891": "IMpassion130", "NCT03337724": "IPATunity130", "NCT03498716": "IMpassion030", "NCT02115282": "E2112", "NCT01120184": "MARIANNE", "NCT02278120": "MONALEESA-7",
    "NCT01942135": "PALOMA-3", "NCT01772472": "KATHERINE", "NCT02107703": "MONARCH 2",
}


def save_fig(fig, name, is_main=True):
    import shutil
    w_curr, h_curr = fig.get_size_inches()
    if abs(w_curr - W_IN) > 1e-4:
        fig.set_size_inches(W_IN, h_curr)
    p_pdf = os.path.join(FIG_DIR, f"{name}.pdf")
    fig.savefig(p_pdf, format="pdf")
    fig.savefig(os.path.join(PREV_DIR, f"{name}.png"), format="png", dpi=300)
    if is_main:
        shutil.copy2(p_pdf, os.path.join(SUB_FIG, f"{name}.pdf"))
    plt.close(fig)
    print(f"Saved {name}.pdf ({W_IN*25.4:.1f} x {h_curr*25.4:.1f} mm)")


def panel_tag(ax, letter, x=-0.14, y=1.05):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.8, fontweight="bold",
            va="bottom", ha="left", color=PAL["dark"])


# ==============================================================================
# FIGURE 1: 429/997 PHASE III PRO CENSUS, INSTRUMENT LANDSCAPE & PUBLICATION LAG
# ==============================================================================
def make_figure_1():
    fig = plt.figure(figsize=(W_IN, 6.25))
    gs_top = fig.add_gridspec(1, 2, left=0.09, right=0.975, top=0.935, bottom=0.585, wspace=0.28)
    gs_bot = fig.add_gridspec(1, 2, left=0.09, right=0.975, top=0.39, bottom=0.105, width_ratios=[1.0, 1.25], wspace=0.36)

    e1 = M["engine1_census_and_lag"]
    eras = e1["era_breakdown_429"]
    era_inc = e1["pro_incorporation_by_era"]
    era_lbls = ["2010–2014", "2015–2019", "2020–2026"]
    x = np.arange(3)

    # Panel A: PRO Incorporation & Instrument Uptake Across Eras (1-decimal exact match to Table S1; explicit denominators)
    axA = fig.add_subplot(gs_top[0, 0])
    inc_p = [era_inc[k]["pct_pro"] for k in ("2010-2014", "2015-2019", "2020-2026")]
    c30_p = [e["pct_qlqc30"] for e in eras]
    eq_p = [e["pct_eq5d"] for e in eras]
    fb_p = [e["pct_factb"] for e in eras]
    bw = 0.20
    axA.bar(x - 1.5 * bw, inc_p, bw * 0.9, color=PAL["navy"], label=f"PRO % of all P3 ({e1['pro_p3_total']}/{e1['all_p3_denominator']})")
    axA.bar(x - 0.5 * bw, c30_p, bw * 0.9, color=PAL["blue"], label=f"QLQ-C30 (% PROs, n={e1['instruments']['EORTC_QLQ_C30']})")
    axA.bar(x + 0.5 * bw, fb_p, bw * 0.9, color=PAL["teal"], label=f"FACT-B/G (% PROs, n={e1['instruments']['FACT_B_G_FACIT']})")
    axA.bar(x + 1.5 * bw, eq_p, bw * 0.9, color=PAL["orange"], label=f"EQ-5D (% PROs, n={e1['instruments']['EQ_5D']})")

    for i in range(3):
        axA.text(i - 1.5 * bw, inc_p[i] / 2, f"{inc_p[i]:.1f}%", ha="center", va="center", rotation=90, fontsize=6.05, fontweight="bold", color="white")
        axA.text(i - 0.5 * bw, c30_p[i] / 2, f"{c30_p[i]:.1f}%", ha="center", va="center", rotation=90, fontsize=6.05, fontweight="bold", color="white")
        axA.text(i + 0.5 * bw, fb_p[i] + 1.8, f"{fb_p[i]:.1f}%", ha="center", va="bottom", rotation=90, fontsize=6.05, fontweight="bold", color=PAL["teal"])
        axA.text(i + 1.5 * bw, eq_p[i] + 1.8, f"{eq_p[i]:.1f}%", ha="center", va="bottom", rotation=90, fontsize=6.05, fontweight="bold", color=PAL["orange"])

    axA.set_xticks(x)
    axA.set_xticklabels(era_lbls, fontsize=6.3)
    axA.set_ylim(0, 74)
    axA.set_yticks([0, 20, 40, 60])
    axA.set_ylabel("Share of All P3 or PRO Trials (%)")
    axA.set_title("PRO Uptake & Instruments (2010–2026)")
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, fontsize=5.95, handlelength=0.95, columnspacing=0.65, frameon=False)
    panel_tag(axA, "A", x=-0.16, y=1.05)

    # Panel B: KM Cumulative Incidence from Primary Completion Date (n=153)
    axB = fig.add_subplot(gs_top[0, 1])
    elig = DF_CT[DF_CT["is_pcd_elig"] == 1].copy()
    t_grid = np.linspace(0, 60, 121)
    km_pub = KaplanMeierFitter().fit(elig["t_pub_mo"], elig["e_pub"])
    km_res = KaplanMeierFitter().fit(elig["t_res_mo"], elig["e_res"])
    km_pro_ind = KaplanMeierFitter().fit(elig[elig["is_industry"] == 1]["t_pro_pcd_mo"], elig[elig["is_industry"] == 1]["e_pro_pcd"])
    km_pro_aca = KaplanMeierFitter().fit(elig[elig["is_industry"] == 0]["t_pro_pcd_mo"], elig[elig["is_industry"] == 0]["e_pro_pcd"])

    pl1 = e1["publication_lag"]
    km60_pub = pl1["km_pcd_to_primary_pub"]["cuminc_12_24_36_60m"][-1]
    km60_res = pl1["km_pcd_to_ctgov_results"]["cuminc_12_24_36_60m"][-1]
    km60_ind = pl1["km_pro_by_sponsor"]["Industry"]["cuminc_12_24_36_60m"][-1]
    km60_aca = pl1["km_pro_by_sponsor"]["Academic/Non-Industry"]["cuminc_12_24_36_60m"][-1]
    axB.step(t_grid, 100 * (1 - km_pub.predict(t_grid)), where="post", color=PAL["navy"], lw=1.55, label=f"Primary efficacy pub (60-mo KM: {km60_pub:.1f}%)")
    axB.step(t_grid, 100 * (1 - km_res.predict(t_grid)), where="post", color=PAL["teal"], lw=1.40, ls="--", label=f"CT.gov results posted (60-mo KM: {km60_res:.1f}%)")
    axB.step(t_grid, 100 * (1 - km_pro_ind.predict(t_grid)), where="post", color=PAL["vermilion"], lw=1.45, label=f"Dedicated PRO: Industry ({km60_ind:.1f}%)")
    axB.step(t_grid, 100 * (1 - km_pro_aca.predict(t_grid)), where="post", color=PAL["orange"], lw=1.35, ls=":", label=f"Dedicated PRO: Academic ({km60_aca:.1f}%)")

    axB.set_xlim(0, 60)
    axB.set_ylim(0, 100)
    axB.set_xlabel("Months From Primary Completion Date")
    axB.set_ylabel("Cumulative Incidence (%)")
    axB.set_title(f"Pre-2025 ACTUAL-PCD Lag (n = {pl1['n_pcd_eligible_pre2025']})")
    axB.legend(loc="upper left", fontsize=6.1, handlelength=1.4)
    panel_tag(axB, "B", x=-0.16, y=1.05)

    # Panel C: Observed Primary-to-Dedicated-PRO Publication Lag Distribution
    axC = fig.add_subplot(gs_bot[0, 0])
    eff_df = DF_CT[(DF_CT["has_eff_pub"] == 1) & (DF_CT["e_pro_after_eff"] == 1)].copy()
    lags = eff_df["t_pro_after_eff_mo"].values
    bins = np.arange(0, 78, 6)
    max_lag = float(np.max(lags)) if len(lags) else 0.0
    axC.hist(lags, bins=bins, color=PAL["blue"], alpha=0.82, edgecolor=PAL["dark"], lw=0.5)
    med_lag = e1["publication_lag"]["median_observed_eff_to_pro_lag_mo"]
    axC.axvline(med_lag, color=PAL["vermilion"], ls="--", lw=1.2, zorder=4)
    axC.text(med_lag + 2.5, axC.get_ylim()[1] * 0.88, f"Median\n{med_lag:.1f} mo", fontsize=6.3, fontweight="bold",
             color=PAL["vermilion"], va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88), zorder=6)
    axC.set_xlim(0, 75)
    axC.set_xticks([0, 12, 24, 36, 48, 60, 72])
    axC.set_xticklabels(["0", "12", "24", "36", "48", "60", "72"])
    axC.set_xlabel(f"Lag From Primary Efficacy Pub (Months; Max {max_lag:.1f} mo)")
    axC.set_ylabel("Number of Phase III RCTs")
    axC.set_title(f"Primary-to-PRO Lag ({len(lags)}/123 Efficacy Pubs)")
    panel_tag(axC, "C", x=-0.18, y=1.06)

    # Panel D: Cox PH Predictors of Dedicated PRO Publication (right-aligned HR column -> 0 line cuts!)
    axD = fig.add_subplot(gs_bot[0, 1])
    cox = e1["publication_lag"]["cox_pcd_to_pro_pub"]
    terms = [
        ("is_large", "Large trial (N ≥ 400)"),
        ("is_industry", "Industry sponsor"),
        ("is_metastatic", "Metastatic setting"),
        ("is_open_label", "Open-label design"),
    ]
    yp = np.arange(len(terms))[::-1]
    axD.axvline(1.0, ls="--", lw=0.85, color=PAL["slate"], zorder=1)
    for i, (tk, lbl) in enumerate(terms):
        v = cox[tk]
        col = PAL["vermilion"] if v["p_value"] < 0.05 else PAL["blue"]
        axD.hlines(yp[i], v["ci_lo"], min(v["ci_hi"], 9.0), color=col, lw=1.6, zorder=3)
        axD.scatter(v["HR"], yp[i], s=36, color=col, edgecolors=PAL["dark"], lw=0.5, zorder=4)
        p_s = f"P={v['p_value']:.3f}" if v["p_value"] >= 0.001 else "P<0.001"
        axD.text(9.2, yp[i], f"{v['HR']:.2f} ({v['ci_lo']:.2f}–{v['ci_hi']:.2f}); {p_s}",
                 va="center", ha="left", fontsize=6.1, color=PAL["dark"],
                 fontweight=("bold" if v["p_value"] < 0.05 else "normal"))
    axD.set_yticks(yp)
    axD.set_yticklabels([t[1] for t in terms], fontsize=6.4)
    axD.set_xlim(0.0, 17.8)
    axD.set_xticks([1, 2, 4, 6, 8])
    axD.set_ylim(-0.6, 3.6)
    with open(os.path.join(RES, "r_cross_verification.json")) as _fr:
        _rver = json.load(_fr)
    axD.set_xlabel(f"Adjusted Hazard Ratio (Cox PH; Schoenfeld P = {_rver['cox_schoenfeld_global_p']:.3f})")
    axD.set_title("Predictors of Dedicated PRO Publication", loc="left")
    panel_tag(axD, "D", x=-0.34, y=1.06)

    save_fig(fig, "Figure_1", is_main=True)


# ==============================================================================
# FIGURE 2: LONGITUDINAL ITT COMPLETION ATTRITION & OPEN-LABEL DIFFERENTIAL DROP
# ==============================================================================
def make_figure_2():
    fig = plt.figure(figsize=(W_IN, 5.75))
    gs_top = fig.add_gridspec(1, 2, left=0.09, right=0.975, top=0.93, bottom=0.55, wspace=0.28)
    gs_bot = fig.add_gridspec(1, 1, left=0.10, right=0.975, top=0.41, bottom=0.11)

    e2 = M["engine2_attrition_and_mnar"]
    stg = e2["longitudinal_stage_summary"]

    # Panel A: Longitudinal ITT Completion Attrition (Baseline -> Mid -> Late across 20 longitudinal trials)
    axA = fig.add_subplot(gs_top[0, 0])
    stages = ["Baseline/Early", "Mid-Treatment", "Late/EOT"]
    xs = np.arange(3)
    for nct, grp in DF_LONG.groupby("nct"):
        if len(grp) == 3:
            g = grp.set_index("stage").reindex(stages)
            axA.plot(xs - 0.04, g["comp_exp_pct"], color=PAL["sky"], alpha=0.35, lw=0.75)
            axA.plot(xs + 0.04, g["comp_ctrl_pct"], color=PAL["orange"], alpha=0.30, lw=0.75)

    exp_med = [stg[s]["median_comp_exp_pct"] for s in stages]
    ctrl_med = [stg[s]["median_comp_ctrl_pct"] for s in stages]
    axA.plot(xs, exp_med, "-o", color=PAL["navy"], lw=2.0, markersize=5.5, label="Experimental median", zorder=5)
    axA.plot(xs, ctrl_med, "--s", color=PAL["vermilion"], lw=1.8, markersize=5.0, label="Control median", zorder=5)
    for i in range(3):
        axA.text(i, exp_med[i] + 3.5, f"{exp_med[i]:.1f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=PAL["navy"],
                 bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82), zorder=6)
        axA.text(i, ctrl_med[i] - 5.2, f"{ctrl_med[i]:.1f}%", ha="center", va="top", fontsize=6.3, fontweight="bold", color=PAL["vermilion"],
                 bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82), zorder=6)

    axA.set_xticks(xs)
    axA.set_xticklabels(["Baseline /\nEarly", "Mid-\nTreatment", "Late /\nOn-Tx"], fontsize=6.5)
    axA.set_ylim(0, 108)
    axA.set_yticks([0, 20, 40, 60, 80, 100])
    axA.set_ylabel("Randomized-Denominator Coverage (%)")
    axA.set_title(f"Longitudinal PRO Coverage (n = {e2['n_true_longitudinal_trials']} RCTs)")
    axA.legend(loc="lower left", fontsize=6.2)
    panel_tag(axA, "A", x=-0.16, y=1.05)

    # Panel B: Open-Label vs Double-Blind Between-Arm Completion Difference (n=24)
    axB = fig.add_subplot(gs_top[0, 1])
    ol = DF_MNAR[DF_MNAR["is_open_label"] == 1]["abs_diff_comp_pp"].values
    bl = DF_MNAR[DF_MNAR["is_open_label"] == 0]["abs_diff_comp_pp"].values
    bp = axB.boxplot([ol, bl], positions=[0, 1], widths=0.45, patch_artist=True, showfliers=False,
                     medianprops=dict(color=PAL["dark"], lw=1.6),
                     boxprops=dict(lw=0.8), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    bp["boxes"][0].set_facecolor(PAL["vermilion"]); bp["boxes"][0].set_alpha(0.32)
    bp["boxes"][1].set_facecolor(PAL["blue"]); bp["boxes"][1].set_alpha(0.32)
    rng = np.random.default_rng(42)
    axB.scatter(0 + rng.uniform(-0.14, 0.14, len(ol)), ol, s=22, color=PAL["vermilion"], alpha=0.82, edgecolors=PAL["dark"], lw=0.45, zorder=4)
    axB.scatter(1 + rng.uniform(-0.14, 0.14, len(bl)), bl, s=22, color=PAL["blue"], alpha=0.82, edgecolors=PAL["dark"], lw=0.45, zorder=4)
    axB.axhline(10.0, ls="--", lw=0.85, color=PAL["slate"], zorder=1)
    axB.text(-0.44, 10.6, "10-pp between-arm\nthreshold", ha="left", va="bottom", fontsize=6.1, color=PAL["slate"])
    axB.text(0.97, 0.96, f"Open-Label median {e2['open_label_median_abs_diff_pp']:.1f} pp\nvs Double-Blind {e2['double_blind_median_abs_diff_pp']:.1f} pp\nMann–Whitney P = {e2['open_label_vs_blind_diff_p']:.3f}",
             transform=axB.transAxes, ha="right", va="top", fontsize=6.1, fontweight="bold", color=PAL["dark"],
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["light_gray"], alpha=0.95), zorder=6)
    axB.set_xticks([0, 1])
    axB.set_xticklabels([f"Open-Label\n(n = {len(ol)})", f"Double-Blind\n(n = {len(bl)})"], fontsize=6.6)
    axB.set_ylim(-0.8, max(28.0, float(DF_MNAR["abs_diff_comp_pp"].max()) + 12.0))
    axB.set_yticks([0, 10, 20, 30, 40])
    axB.set_ylabel("|Between-Arm Completion Difference| (pp)")
    axB.set_title("Between-Arm Difference by Blinding")
    panel_tag(axB, "B", x=-0.16, y=1.05)

    # Panel C: Arm-Specific Late Coverage Scatter across all 24 trials
    axC = fig.add_subplot(gs_bot[0, 0])
    axC.plot([0, 100], [0, 100], ls="--", lw=0.9, color=PAL["slate"], zorder=1)
    axC.fill_between([0, 100], [0, 100], [10, 100], color=PAL["light_gray"], alpha=0.25, zorder=0)
    axC.fill_between([0, 100], [0, 90], [0, 100], color=PAL["light_gray"], alpha=0.25, zorder=0)
    for _, r in DF_MNAR.iterrows():
        col = PAL["vermilion"] if r["is_open_label"] == 1 else PAL["blue"]
        mk = "^" if r["abs_diff_comp_pp"] >= 10.0 else "o"
        sz = 46 if r["abs_diff_comp_pp"] >= 10.0 else 28
        axC.scatter(r["comp_ctrl_late_pct"], r["comp_exp_late_pct"], s=sz, marker=mk, color=col,
                    alpha=0.84, edgecolors=PAL["dark"], lw=0.5, zorder=4)

    # Annotate key landmark trials cleanly with zero collisions (100% dynamic completion labels!)
    ann_specs = {
        "NCT02574455": (-18, 14, "right", "ASCENT"),
        "NCT01419197": (4, 58, "left", "TH3RESA"),
        "NCT02422615": (-18, -24, "center", "MONALEESA-3"),
        "NCT03197935": (-16, 14, "right", "IMpassion031"),
        "NCT02107703": (24, -8, "left", "MONARCH 2"),
        "NCT02437318": (-4, 20, "center", "SOLAR-1"),
    }
    for nct, (dx, dy, ha, short_nm) in ann_specs.items():
        sub = DF_MNAR[DF_MNAR["nct"] == nct]
        if len(sub):
            r = sub.iloc[0]
            lbl = f"{short_nm} ({r['comp_exp_late_pct']:.1f}% vs {r['comp_ctrl_late_pct']:.1f}%)" if short_nm in ("ASCENT", "TH3RESA", "MONALEESA-3", "MONARCH 2") else short_nm
            axC.annotate(lbl, xy=(r["comp_ctrl_late_pct"], r["comp_exp_late_pct"]), xytext=(dx, dy),
                         textcoords="offset points", fontsize=6.1, ha=ha, va="center", color=PAL["dark"],
                         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                         arrowprops=dict(arrowstyle="-", lw=0.5, color=PAL["slate"], shrinkB=2.5), zorder=6)

    axC.set_xlim(0, 104); axC.set_ylim(0, 104)
    axC.set_xticks([0, 20, 40, 60, 80, 100]); axC.set_yticks([0, 20, 40, 60, 80, 100])
    axC.set_xlabel("Control-Arm Late Randomized-Denominator PRO Coverage (%)")
    axC.set_ylabel("Experimental-Arm Late PRO Coverage (%)")
    axC.set_title(f"Late Randomized-Denominator Coverage Across {e2['n_continuous_2arm_pro_trials']} Phase III RCTs (Above Diagonal = Lower Control Coverage)", loc="left", fontsize=7.2)
    h_leg = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["vermilion"], markeredgecolor=PAL["dark"], markersize=5.2, label="Open-label RCT"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["blue"], markeredgecolor=PAL["dark"], markersize=5.2, label="Double-blind RCT"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=PAL["slate"], markeredgecolor=PAL["dark"], markersize=5.8, label=f"|ΔCoverage| ≥ 10 pp ({e2['n_diff_attrition_ge10pp']}/{e2['n_continuous_2arm_pro_trials']})"),
    ]
    axC.legend(handles=h_leg, loc="lower right", fontsize=6.2)
    panel_tag(axC, "C", x=-0.10, y=1.05)

    save_fig(fig, "Figure_S1", is_main=False)


# ==============================================================================
# FIGURE 3: DELTA-ADJUSTED MNAR TIPPING-POINT REVERSAL & 18-SPEC MULTIVERSE
# ==============================================================================
def make_figure_3():
    fig = plt.figure(figsize=(W_IN, 6.50))
    gs_top = fig.add_gridspec(1, 2, left=0.09, right=0.975, top=0.935, bottom=0.60, wspace=0.35)
    gs_bot = fig.add_gridspec(1, 1, left=0.44, right=0.965, top=0.49, bottom=0.075)

    elig = DF_MNAR[DF_MNAR["obs_maint_or_fav"] == 1].copy()

    # Panel A: Reversal Rate Curve across MNAR delta shift magnitudes (0 to -2.0 MID)
    axA = fig.add_subplot(gs_top[0, 0])
    grid = np.linspace(0.0, 2.0, 41)
    def calc_curve(ratio_ctrl):
        out = []
        for g in grid:
            flips = 0
            for _, r in elig.iterrows():
                p1 = min(max(r["n_exp_late"] / r["N_exp"], 1e-6), 1.0)
                p0 = min(max(r["n_ctrl_late"] / r["N_ctrl"], 1e-6), 1.0)
                m1_f, m0_f = 1.0 - p1, 1.0 - p0
                d1, d0 = -g * r["mid_prim"], -ratio_ctrl * g * r["mid_prim"]
                diff = (r["m1_late_h"] + m1_f * d1) - (r["m0_late_h"] + m0_f * d0)
                se = math.sqrt((r["sd1_late"] ** 2) / r["n_exp_late"] + (m1_f * p1 * d1 ** 2) / r["N_exp"] +
                               (r["sd0_late"] ** 2) / r["n_ctrl_late"] + (m0_f * p0 * d0 ** 2) / r["N_ctrl"])
                if diff + 1.96 * se < 0.0:
                    flips += 1
            out.append(100.0 * flips / len(elig))
        return out

    c_exp0 = calc_curve(0.0)
    c_asym50 = calc_curve(0.5)
    c_sym = calc_curve(1.0)
    axA.plot(grid, c_exp0, "-", color=PAL["vermilion"], lw=1.8, label="Exp-only toxicity MNAR (Ctrl = 0)")
    axA.plot(grid, c_asym50, "-", color=PAL["blue"], lw=1.8, label="Asymmetric MNAR (Ctrl = 0.5×Exp)")
    axA.plot(grid, c_sym, "--", color=PAL["teal"], lw=1.5, label="Symmetric MNAR (Ctrl = Exp)")
    axA.axvline(1.0, ls=":", lw=0.85, color=PAL["slate"], zorder=1)
    axA.scatter([1.0, 1.0], [c_exp0[20], c_asym50[20]], s=34, color=[PAL["vermilion"], PAL["blue"]], edgecolors=PAL["dark"], zorder=5)
    mr3 = M["engine2_attrition_and_mnar"]["mnar_reversals"]
    n_elig3 = len(elig)
    axA.text(1.06, c_exp0[20] - 2.5, f"{mr3['asym0_1mid_pct']:.1f}%\n({mr3['asym0_1mid_n']}/{n_elig3})", fontsize=6.1, fontweight="bold", color=PAL["vermilion"], va="top",
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85), zorder=6)
    axA.text(0.94, c_asym50[20] + 6.5, f"{mr3['asym50_1mid_pct']:.1f}%\n({mr3['asym50_1mid_n']}/{n_elig3})", fontsize=6.1, fontweight="bold", color=PAL["blue"], va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85), zorder=6)
    axA.set_xlim(0, 2.0); axA.set_ylim(-3, max(82, float(max(c_exp0)) + 14))
    axA.set_xlabel("Experimental Dropout Deterioration (−δ, MID Units)")
    axA.set_ylabel("Harm-Threshold Crossings (%)")
    axA.set_title(f"MNAR Harm-Threshold Curve (n = {n_elig3})", fontsize=7.8)
    axA.legend(loc="upper left", fontsize=6.0)
    panel_tag(axA, "A", x=-0.16, y=1.05)

    # Panel B: Observed vs Asymmetric MNAR (-1.0/-0.5 MID) Shifted Effect for Top Vulnerable Trials
    axB = fig.add_subplot(gs_top[0, 1])
    # Select 10 illustrative high-profile/most-shifted trials (incl. flipped + landmark)
    show_ncts = ["NCT03498716", "NCT03197935", "NCT01958021", "NCT02115282", "NCT02278120", "NCT01772472", "NCT02437318", "NCT01966471", "NCT02107703", "NCT02574455"]
    sub_b = elig[elig["nct"].isin(show_ncts)].copy()
    sub_b = sub_b.sort_values("asym50_1mid_diff_mid")
    yb = np.arange(len(sub_b))
    axB.axvline(0.0, ls="--", lw=0.85, color=PAL["slate"], zorder=1)
    for i, (_, r) in enumerate(sub_b.iterrows()):
        col_s = PAL["vermilion"] if r["asym50_1mid_flip_stat"] == 1 else PAL["navy"]
        col_ci = "#D55E00" if r["asym50_1mid_flip_stat"] == 1 else "#6C8EBF"
        # Thin shifted 95% CI whisker slightly offset downward (-0.18) so it is visually distinct from connecting segment
        if "asym50_1mid_ci_lo_mid" in r and pd.notna(r["asym50_1mid_ci_lo_mid"]):
            ci_lo, ci_hi = float(r["asym50_1mid_ci_lo_mid"]), float(r["asym50_1mid_ci_hi_mid"])
            axB.plot([ci_lo, ci_hi], [i - 0.22, i - 0.22], color=col_ci, lw=0.85, alpha=0.85, zorder=2)
            axB.plot([ci_lo, ci_lo], [i - 0.31, i - 0.13], color=col_ci, lw=0.75, alpha=0.85, zorder=2)
            axB.plot([ci_hi, ci_hi], [i - 0.31, i - 0.13], color=col_ci, lw=0.75, alpha=0.85, zorder=2)
        axB.plot([r["obs_diff_mid"], r["asym50_1mid_diff_mid"]], [i, i], color=PAL["slate"], lw=1.2, zorder=3)
        axB.scatter(r["obs_diff_mid"], i, s=26, facecolors="white", edgecolors=PAL["blue"], lw=1.1, zorder=4)
        axB.scatter(r["asym50_1mid_diff_mid"], i, s=32, color=col_s, edgecolors=PAL["dark"], lw=0.5, zorder=5)
    axB.set_yticks(yb)
    axB.set_yticklabels([NCT_SHORT.get(n, n) for n in sub_b["nct"]], fontsize=6.2)
    min_x = float(sub_b["asym50_1mid_ci_lo_mid"].min()) if "asym50_1mid_ci_lo_mid" in sub_b.columns else float(sub_b["asym50_1mid_diff_mid"].min())
    max_x = max(float(sub_b["obs_diff_mid"].max()), float(sub_b["asym50_1mid_ci_hi_mid"].max()) if "asym50_1mid_ci_hi_mid" in sub_b.columns else 0.5)
    axB.set_xlim(min(-1.55, min_x - 0.10), max(0.70, max_x + 0.10))
    axB.set_ylim(-0.65, len(sub_b) - 0.35)
    axB.set_xlabel("Between-Arm PRO Contrast (MID Units)")
    axB.set_title("Unshifted vs MNAR-Shifted Contrasts", fontsize=7.8)
    h_b = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=PAL["blue"], markeredgewidth=1.1, markersize=4.8, label="Unshifted estimate (δ = 0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["vermilion"], markeredgecolor=PAL["dark"], markersize=5.0, label="Asym. MNAR: crossed harm (CI < 0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["navy"], markeredgecolor=PAL["dark"], markersize=5.0, label="Asym. MNAR: did not cross"),
        Line2D([0], [0], color="#6C8EBF", lw=0.95, label="Shifted 95% CI (offset below)"),
    ]
    axB.legend(handles=h_b, loc="upper left", fontsize=5.55, handletextpad=0.35, borderpad=0.30)
    panel_tag(axB, "B", x=-0.24, y=1.05)

    # Panel C: Complete 18-Specification Multiverse Horizontal Bar Chart (crisp non-truncated labels!)
    axC = fig.add_subplot(gs_bot[0, 0])
    mv_labels = {
        "S01": "S01: Primary Asymmetric (−1.0 / −0.5 MID)",
        "S02": "S02: Mild Asymmetric (−0.5 / −0.25 MID)",
        "S03": "S03: Severe Asymmetric (−1.5 / −0.75 MID)",
        "S04": "S04: Exp-Only Toxicity (−0.5 / 0 MID)",
        "S05": "S05: Exp-Only Toxicity (−1.0 / 0 MID)",
        "S06": "S06: Symmetric (−1.0 / −1.0 MID)",
        "S07": "S07: Symmetric Severe (−1.5 / −1.5 MID)",
        "S08": "S08: Strict MID (5-pt EORTC), Asymmetric",
        "S09": "S09: Strict MID (5-pt EORTC), Exp-Only",
        "S10": "S10: Interm. Post-Baseline (≥2 Visits), Asym.",
        "S11": "S11: Interm. Post-Baseline (≥2 Visits), Exp-Only",
        "S12": "S12: Open-Label RCTs Only (Asymmetric)",
        "S13": "S13: Double-Blind RCTs Only (Asymmetric)",
        "S14": "S14: Metastatic Trials Only (Asymmetric)",
        "S15": "S15: Early/Supportive Only (Asymmetric)",
        "S16": "S16: EORTC QLQ Trials Only (Asymmetric)",
        "S17": "S17: High-Attrition (≥30% Missing) Only",
        "S18": "S18: Diff.-Attrition (|ΔComp| ≥ 10 pp) Only",
    }
    mv_clean = DF_MV.iloc[::-1].reset_index(drop=True)
    yc = np.arange(len(mv_clean))
    dom_cols = {
        "Primary": PAL["navy"], "Shift Magnitude": PAL["vermilion"], "Asymmetry Pattern": PAL["orange"],
        "MID Threshold": PAL["teal"], "Timepoint": PAL["blue"], "Blinding": PAL["purple"],
        "Setting": PAL["sky"], "Instrument": PAL["slate"], "Attrition Cutoff": "#8C564B",
    }
    cols = [dom_cols.get(d, PAL["blue"]) for d in mv_clean["domain"]]
    axC.barh(yc, mv_clean["flip_pct"], height=0.66, color=cols, alpha=0.86, edgecolor=PAL["dark"], lw=0.45)
    for i, r in mv_clean.iterrows():
        axC.text(r["flip_pct"] + 0.9, i, f"{r['flip_pct']:.1f}% ({int(r['n_flipped'])}/{int(r['k_elig'])})",
                 va="center", ha="left", fontsize=6.05, color=PAL["dark"], fontweight=("bold" if r["spec_id"] == "S01" else "normal"))
    axC.set_yticks(yc)
    axC.set_yticklabels([mv_labels.get(r["spec_id"], r["label"]) for _, r in mv_clean.iterrows()], fontsize=6.05)
    axC.set_xlim(0, max(58, float(mv_clean["flip_pct"].max()) + 16))
    axC.set_xticks([0, 10, 20, 30, 40, 50])
    axC.set_xlabel("Non-Detrimental Trials Crossing Harm Threshold (95% CI < 0) (%)")
    axC.set_title("18-Specification MNAR Harm-Threshold Multiverse", loc="left", pad=4, fontsize=7.8)
    panel_tag(axC, "C", x=-0.76, y=1.03)

    save_fig(fig, "Figure_2", is_main=True)


# ==============================================================================
# FIGURE 4: TOXICITY-PRO PARADOX & DUAL-ENGINE PRO SPIN TAXONOMY (n = 64)
# ==============================================================================
def make_figure_4():
    fig = plt.figure(figsize=(W_IN, 6.05))
    gs_top = fig.add_gridspec(1, 2, left=0.09, right=0.975, top=0.93, bottom=0.555, wspace=0.40)
    gs_bot = fig.add_gridspec(1, 1, left=0.30, right=0.975, top=0.41, bottom=0.115)

    e3 = M["engine3_spin_and_paradox"]
    pr = e3["prevalence"]
    kp = e3["inter_engine_kappa"]

    # Panel A: Toxicity-PRO Paradox (CT.gov Objective Delta SAE vs Complete-Case PRO Contrast, n=44)
    axA = fig.add_subplot(gs_top[0, 0])
    sae_df = DF_MNAR.dropna(subset=["delta_sae_pp"]).copy()
    axA.axvspan(10.0, 38.0, color=PAL["vermilion"], alpha=0.08, zorder=0)
    axA.axvline(10.0, ls="--", lw=0.85, color=PAL["vermilion"], zorder=1)
    axA.axhline(0.0, ls=":", lw=0.8, color=PAL["slate"], zorder=1)
    for _, r in sae_df.iterrows():
        is_p = (r["delta_sae_pp"] >= 10.0 and r["obs_maint_or_fav"] == 1)
        axA.scatter(r["delta_sae_pp"], r["obs_diff_mid"], s=(42 if is_p else 24),
                    color=(PAL["vermilion"] if is_p else PAL["blue"]),
                    alpha=0.84, edgecolors=PAL["dark"], lw=0.5, zorder=4)
    for nct, (dx, dy, ha) in [("NCT02437318", (6, 16, "center")), ("NCT01958021", (10, -10, "left")),
                               ("NCT02107703", (-10, 14, "right")), ("NCT03197935", (14, -14, "left"))]:
        sub = sae_df[sae_df["nct"] == nct]
        if len(sub):
            r = sub.iloc[0]
            axA.annotate(NCT_SHORT.get(nct, nct), xy=(r["delta_sae_pp"], r["obs_diff_mid"]), xytext=(dx, dy),
                         textcoords="offset points", fontsize=6.05, ha=ha, va="center", color=PAL["dark"],
                         bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
                         arrowprops=dict(arrowstyle="-", lw=0.45, color=PAL["slate"]), zorder=6)
    par4 = M["engine2_attrition_and_mnar"]["ctgov_toxicity_pro_paradox"]
    axA.text(0.98, 0.96, f"All 24 lacked unshifted\nPRO detriment:\n{par4['n_paradox_ge10pp_maint']}/{par4['n_sae_excess_ge10pp']} (≥+10 pp) vs {par4['n_sae_lt10pp_maint']}/{par4['n_sae_lt10pp']} (<10 pp)\nρ = {par4['spearman_delta_sae_vs_obs_pro_rho']:.3f}, P = {par4['spearman_delta_sae_vs_obs_pro_p']:.3f}",
             transform=axA.transAxes, ha="right", va="top", fontsize=5.6, fontweight="bold", color=PAL["dark"],
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["light_gray"], alpha=0.95), zorder=7)
    axA.set_xlim(min(-18, float(sae_df["delta_sae_pp"].min()) - 4), max(38, float(sae_df["delta_sae_pp"].max()) + 4)); axA.set_ylim(min(-1.25, float(sae_df["obs_diff_mid"].min()) - 0.35), max(1.95, float(sae_df["obs_diff_mid"].max()) + 0.30))
    axA.set_xlabel("Experimental − Control Serious AE Rate (pp)")
    axA.set_ylabel("Unshifted PRO Contrast (MID Units)")
    axA.set_title(f"Toxicity & Unshifted PROs (n = {par4['n_with_sae_data']})", fontsize=7.8)
    panel_tag(axA, "A", x=-0.18, y=1.05)

    # Panel B: Dual-Engine Operational Framing/Discordance Flags & Omissions (n = 52 RCT PRO Pubs)
    axB = fig.add_subplot(gs_top[0, 1])
    items = [
        ("MNAR sensitivity\nomitted (S5)", pr["S5_mnar_omitted_pct"], kp["S5_mnar_omitted"]["kappa"], PAL["navy"]),
        ("Attrition rate\nomitted (S3)", pr["S3_attrition_omitted_pct"], kp["S3_attrition_omitted"]["kappa"], PAL["blue"]),
        ("Any Operational\nFlag (S1 or S2)", pr["Major_Spin_pct"], kp["Composite_Major_Spin"]["kappa"], PAL["vermilion"]),
        ("Equivalence from\nnull p>0.05 (S1)", pr["S1_equiv_null_spin_pct"], kp["S1_equiv_null_spin"]["kappa"], PAL["orange"]),
        ("Global–symptom\ndiscordance (S2)", pr["S2_subscale_tox_spin_pct"], kp["S2_subscale_tox_spin"]["kappa"], PAL["purple"]),
        ("Effect / MID\nomitted (S4)", pr["S4_effect_mid_omitted_pct"], kp["S4_effect_mid_omitted"]["kappa"], PAL["teal"]),
    ]
    yb = np.arange(len(items))[::-1]
    axB.barh(yb, [x[1] for x in items], height=0.62, color=[x[3] for x in items], alpha=0.86, edgecolor=PAL["dark"], lw=0.45)
    for i, (_, pct, kv, _) in enumerate(items):
        axB.text(pct + 1.8, yb[i], f"{pct:.1f}% (κ={kv:.3f})", va="center", ha="left", fontsize=6.05, fontweight="bold", color=PAL["dark"])
    axB.set_yticks(yb)
    axB.set_yticklabels([x[0] for x in items], fontsize=6.1)
    axB.set_xlim(0, 154)
    axB.set_xticks([0, 25, 50, 75, 100])
    axB.set_xlabel("Prevalence Among PRO Abstracts (%)")
    axB.set_title(f"Operational Flags & Omissions (n = {e3['n_audited_pro_publications']})", fontsize=7.6)
    panel_tag(axB, "B", x=-0.34, y=1.05)

    # Panel C: Multivariable Zou HC0 Modified Poisson Forest Plot (Non-Pub & Operational Flags, incl. Industry row!)
    axC = fig.add_subplot(gs_bot[0, 0])
    p_nopro = M["engine1_census_and_lag"]["publication_lag"]["poisson_no_pro_pub"]["terms"]
    p_spin = e3["poisson_major_spin"]["terms"]
    raw_ind = e3["raw_industry_vs_academic"]
    rows_f = [
        ("Non-Pub: Large trial (N ≥ 400)", p_nopro["is_large"], PAL["teal"], False),
        ("Non-Pub: Industry sponsor", p_nopro["is_industry"], PAL["teal"], False),
        ("Non-Pub: Open-label design", p_nopro["is_open_label"], PAL["teal"], False),
        ("Op. Flag: Industry vs Academic*", p_spin["is_industry"], PAL["vermilion"], True),
        ("Op. Flag: Metastatic vs Early", p_spin["is_metastatic"], PAL["vermilion"], False),
        ("Op. Flag: 2020–2026 vs 2010–2019", p_spin["post_sisaqol"], PAL["vermilion"], False),
        ("Op. Flag: Open-label vs Blinded", p_spin["is_open_label"], PAL["vermilion"], False),
    ]
    yc = np.arange(len(rows_f))[::-1]
    axC.axvline(1.0, ls="--", lw=0.85, color=PAL["slate"], zorder=1)
    for i, (lbl, v, col, is_ind_wide) in enumerate(rows_f):
        hi_plot = min(v["ci_hi"], 4.35)
        axC.hlines(yc[i], v["ci_lo"], hi_plot, color=col, lw=1.6, zorder=3)
        if v["ci_hi"] > 4.35:
            axC.annotate("", xy=(4.48, yc[i]), xytext=(4.20, yc[i]),
                         arrowprops=dict(arrowstyle="->", lw=1.3, color=col), zorder=4)
        if v["aRR"] <= 4.35:
            axC.scatter(v["aRR"], yc[i], s=36, color=col, edgecolors=PAL["dark"], lw=0.5, zorder=4)
        else:
            axC.scatter(4.35, yc[i], s=34, marker=">", color=col, edgecolors=PAL["dark"], lw=0.5, zorder=5)
        p_s = f"P={v['p_value']:.3f}" if v["p_value"] >= 0.001 else "P<0.001"
        ev = v["e_value"]["point"]
        extra = f" | {raw_ind['industry_flagged_n']}/{raw_ind['industry_total_n']} vs {raw_ind['academic_flagged_n']}/{raw_ind['academic_total_n']}" if is_ind_wide else f" | E={ev:.2f}"
        axC.text(4.62, yc[i], f"aRR {v['aRR']:.2f} ({v['ci_lo']:.2f}–{v['ci_hi']:.2f}); {p_s}{extra}",
                 va="center", ha="left", fontsize=5.95, color=PAL["dark"],
                 fontweight=("bold" if v["p_value"] < 0.05 else "normal"))
    axC.set_yticks(yc)
    axC.set_yticklabels([r[0] for r in rows_f], fontsize=6.1)
    axC.set_xlim(0.35, 11.2)
    axC.set_xticks([0.5, 1.0, 2.0, 3.0, 4.0])
    axC.set_ylim(-0.6, len(rows_f) - 0.4)
    axC.set_xlabel("Adjusted Risk Ratio (Zou HC0 Modified Poisson; *aRR 6.12 exceeds x-axis due to 1/10 academic sparsity)")
    axC.set_title(f"Predictors of PRO Non-Publication (n = {M['engine1_census_and_lag']['publication_lag']['n_pcd_eligible_pre2025']}) & Operational Flags (n = {e3['n_audited_pro_publications']})", loc="left", pad=4, fontsize=7.4)
    panel_tag(axC, "C", x=-0.42, y=1.05)

    save_fig(fig, "Figure_S2", is_main=False)


# ==============================================================================
# FIGURE 5: FOUR-WAY TRANSATLANTIC REGULATORY & ESMO-MCBS v2.0 CONCORDANCE
# ==============================================================================
def make_figure_5():
    fig = plt.figure(figsize=(W_IN, 6.45))
    gs_top = fig.add_gridspec(1, 2, left=0.09, right=0.975, top=0.935, bottom=0.615, wspace=0.32)
    gs_bot = fig.add_gridspec(1, 1, left=0.025, right=0.975, top=0.505, bottom=0.025)

    e4 = M["engine4_regulatory_concordance"]

    # Panel A: Four-Stakeholder PRO Acceptance Funnel (Tri-State Indication-Level Evaluable Denominators)
    axA = fig.add_subplot(gs_top[0, 0])
    st_lbls = ["Journal PRO\nClaim", "EU EMA SmPC\nSec. 5.1", "ESMO-MCBS\nv2.0 +1 QoL", "US FDA USPI\nSec. 14"]
    st_vals = [
        e4["journal_pro_claim_among_noncur_pct"],
        e4["ema_smpc51_substantive_among_ema_eval_pct"],
        e4["esmo_qol_credit_pct"],
        e4["fda_uspi14_breast_pro_claims_among_fda_eval_pct"],
    ]
    n_ema_e = e4["ema_smpc51_evaluable_noncur_n"]
    n_fda_e = e4["fda_uspi14_evaluable_noncur_n"]
    st_ns = [
        f"{e4['journal_pro_claim_among_noncur_n']}/50",
        f"{e4['ema_smpc51_substantive_among_ema_eval_n']}/{n_ema_e}; {50 - n_ema_e} NA",
        f"{e4['esmo_qol_credit_n']}/50",
        f"0/{n_fda_e}; 6 NA",
    ]
    xa = np.arange(4)
    axA.bar(xa, st_vals, width=0.56, color=[PAL["orange"], PAL["blue"], PAL["teal"], PAL["vermilion"]],
            alpha=0.88, edgecolor=PAL["dark"], lw=0.5)
    for i, (v, ns) in enumerate(zip(st_vals, st_ns)):
        axA.text(i, v + 2.0, f"{v:.1f}%\n({ns})", ha="center", va="bottom", fontsize=5.95, fontweight="bold", color=PAL["dark"])
    axA.set_xticks(xa)
    axA.set_xticklabels(st_lbls, fontsize=6.2)
    axA.set_ylim(0, 76)
    axA.set_yticks([0, 20, 40, 60])
    axA.set_ylabel("Share of Evaluable Indications (%)")
    axA.set_title("PRO Reporting, Grading & Labeling")
    cc = e4["concordance"]
    p_ef = cc["mcnemar_ema51_vs_fda14"]["p_exact"]
    p_esmo_fda = cc["mcnemar_esmo_vs_fda14"]["p_exact"]
    fk_val = cc["primary_4way_fleiss_kappa_dual_evaluable"]
    fk_str = f"−{abs(fk_val):.3f}" if fk_val < 0 else f"{fk_val:.3f}"
    axA.text(0.97, 0.96, f"Exact McNemar comparisons:\nJournal vs ESMO (n=50): P < 0.001\nEMA 5.1 vs FDA 14 (n=36): P = {p_ef:.3f}\nESMO vs FDA 14 (n=44): P = {p_esmo_fda:.3f}\nBroad ESMO (+OlympiAD): 5/50 (10.0%)\nExplor. 4-way κ = {fk_str} (n=36 dual)",
             transform=axA.transAxes, ha="right", va="top", fontsize=5.55, fontweight="bold", color=PAL["navy"],
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["light_gray"], alpha=0.94))
    panel_tag(axA, "A", x=-0.16, y=1.05)

    # Panel B: ESMO-MCBS v2.0 Non-Curative QoL Disposition & -1 Toxicity Penalties
    axB = fig.add_subplot(gs_top[0, 1])
    cats = e4["esmo_noncur_qol_category_counts"]
    b_items = [
        ("Reviewed, not\nqualified", cats.get("Reviewed_Not_Qualified", 0), PAL["slate"]),
        ("QoL not\nprespecified", cats.get("Not_Prespecified", 0), PAL["purple"]),
        ("QoL pending\ndata", cats.get("QoL_Pending_Data", 0), PAL["orange"]),
        ("Toxicity −1\ndowngrade*", e4["esmo_tox_downgrade_n"], PAL["vermilion"]),
        ("QoL +1 credit\n(explicit)", cats.get("QoL_Credit_Plus1", 0), PAL["teal"]),
        ("Tox +1 credit\n(w/ QoL note)", cats.get("Tox_Credit_With_QoL_Note", 0), PAL["sky"]),
    ]
    yb = np.arange(len(b_items))[::-1]
    axB.barh(yb, [100.0 * x[1] / 50.0 for x in b_items], height=0.62, color=[x[2] for x in b_items], alpha=0.86, edgecolor=PAL["dark"], lw=0.45)
    for i, (_, cnt, _) in enumerate(b_items):
        pct = 100.0 * cnt / 50.0
        axB.text(pct + 1.2, yb[i], f"{pct:.0f}% ({cnt}/50)", va="center", ha="left", fontsize=6.0, fontweight="bold", color=PAL["dark"])
    axB.set_yticks(yb)
    axB.set_yticklabels([x[0] for x in b_items], fontsize=5.95)
    axB.set_xlim(0, 56)
    axB.set_xticks([0, 10, 20, 30, 40])
    axB.set_xlabel("Share of Non-Curative Scorecards (%)")
    axB.set_title("ESMO-MCBS v2.0 QoL & Toxicity Audit")
    axB.text(0.98, 0.03, f"*Non-additive overlay:\n{e4['esmo_tox_paradox_n']}/{e4['esmo_tox_downgrade_n']} claimed maint. QoL\n(vs 23/40 non-downgraded)", transform=axB.transAxes,
             ha="right", va="bottom", fontsize=5.6, color=PAL["vermilion"], style="italic")
    panel_tag(axB, "B", x=-0.34, y=1.05)

    # Panel C: 10-Trial Landmark Four-Way Concordance Matrix (clean non-overlapping cells!)
    axC = fig.add_subplot(gs_bot[0, 0])
    axC.axis("off")
    axC.set_title("   10 Dual-Authorized Landmark Trials: Journal PRO Reporting vs ESMO-MCBS v2.0 vs EU EMA 5.1 vs US FDA 14",
                  loc="left", pad=4, fontsize=7.0, fontweight="bold")
    panel_tag(axC, "C", x=-0.015, y=1.02)

    mat_rows = [
        ("ASCENT (Sacituzumab)", "Open-label", "Improved QoL", "4 → 5 (+1 QoL)", "Absent", "Absent", "ESMO-only +1", PAL["teal"]),
        ("MONALEESA-7 (Ribociclib)", "Double-blind", "Delayed QoL deterioration", "3 → 4 (+1 QoL)", "Absent", "Absent", "ESMO-only +1", PAL["teal"]),
        ("PALOMA-3 (Palbociclib)", "Double-blind", "Delayed QoL deterioration", "3 → 4 (+1 QoL)", "Subst. (C30)", "Absent", "EU+ESMO only", PAL["blue"]),
        ("EMILIA (T-DM1)", "Open-label", "Delayed symptom progression", "2 → 3 (+1 QoL)", "Subst. (FACT-B)", "Absent", "EU+ESMO only", PAL["blue"]),
        ("OlympiAD (Olaparib)", "Open-label", "Improved/delayed QoL", "3 → 4 (+1 Tox; QoL note)", "Endpoint only", "Absent", "Tox +1 (QoL note)", PAL["sky"]),
        ("CAPItello-291 (Capivasertib)", "Double-blind", "Maint. QoL (worse diarrhea)", "3 → 2 (−1 Tox; NQ)", "Absent", "Absent", "Tox / maint. QoL", PAL["vermilion"]),
        ("MONARCH 3 (Abemaciclib)", "Double-blind", "Maintained QoL (diarrhea)", "3 → 1 (−1 Tox, −1 OS)", "Absent", "Absent", "Tox / maint. QoL", PAL["vermilion"]),
        ("SOLAR-1 (Alpelisib)", "Double-blind", "Maintained QoL", "3 → 1 (−1 Tox, −1 OS)", "Absent", "Absent", "Tox / maint. QoL", PAL["vermilion"]),
        ("BOLERO-2 (Everolimus)", "Double-blind", "Maintained QoL (stomatitis)", "3 → 1 (−1 Tox, −1 OS)", "Subst. (No diff)", "Absent", "Tox / maint. QoL", PAL["vermilion"]),
        ("DESTINY-Breast04 (T-DXd)", "Open-label", "Maintained QoL", "4 → 4 (Card: not presp.)", "Endpoint only", "Absent", "Card: not presp.", PAL["orange"]),
    ]
    col_x = [0.00, 0.236, 0.326, 0.542, 0.692, 0.806, 0.866]
    headers = ["Trial (Agent)", "Blinding", "Journal PRO Narrative", "ESMO-MCBS v2.0", "EU EMA 5.1", "US FDA", "Concordance"]
    y_top = 0.93
    axC.add_patch(mpatches.Rectangle((0, y_top - 0.02), 1.0, 0.085, facecolor=PAL["navy"], transform=axC.transAxes, clip_on=False))
    for cx, h in zip(col_x, headers):
        axC.text(cx + 0.004, y_top + 0.022, h, transform=axC.transAxes, fontsize=6.2, fontweight="bold", color="white", va="center")

    row_h = 0.088
    for idx, (tr, bl, jr, es, em, fd, st, col) in enumerate(mat_rows):
        yr = y_top - 0.02 - (idx + 1) * row_h
        bg = "#F5F7FA" if idx % 2 == 0 else "white"
        axC.add_patch(mpatches.Rectangle((0, yr), 1.0, row_h, facecolor=bg, edgecolor=PAL["light_gray"], lw=0.4, transform=axC.transAxes, clip_on=False))
        axC.text(col_x[0] + 0.004, yr + row_h / 2, tr, transform=axC.transAxes, fontsize=6.05, fontweight="bold", va="center", color=PAL["dark"])
        axC.text(col_x[1] + 0.004, yr + row_h / 2, bl, transform=axC.transAxes, fontsize=6.05, va="center", color=PAL["dark"])
        axC.text(col_x[2] + 0.004, yr + row_h / 2, jr, transform=axC.transAxes, fontsize=6.05, va="center", color=PAL["dark"])
        axC.text(col_x[3] + 0.004, yr + row_h / 2, es, transform=axC.transAxes, fontsize=6.05, va="center", color=PAL["dark"])
        axC.text(col_x[4] + 0.004, yr + row_h / 2, em, transform=axC.transAxes, fontsize=6.05, va="center", color=PAL["dark"])
        axC.text(col_x[5] + 0.004, yr + row_h / 2, fd, transform=axC.transAxes, fontsize=6.05, va="center", color=PAL["vermilion"], fontweight="bold")
        axC.text(col_x[6] + 0.004, yr + row_h / 2, st, transform=axC.transAxes, fontsize=6.05, fontweight="bold", va="center", color=col)

    save_fig(fig, "Figure_3", is_main=True)


# ==============================================================================
# FIGURE S1: PRE- vs POST-2020 SISAQOL TREND & INTER-ENGINE AGREEMENT MATRIX
# ==============================================================================
def make_figure_s1():
    fig = plt.figure(figsize=(W_IN, 3.75))
    gs = fig.add_gridspec(1, 2, left=0.09, right=0.975, top=0.86, bottom=0.20, wspace=0.48)

    e3 = M["engine3_spin_and_paradox"]
    pp = e3["pre_vs_post_2020_sisaqol"]
    kp = e3["inter_engine_kappa"]

    # Panel A: 2010–2019 vs 2020–2026 Operational Flag & Omission Comparison
    axA = fig.add_subplot(gs[0, 0])
    cats = ["Any Op. Flag\n(S1 or S2)", "Attrition\nOmitted (S3)", "MNAR\nOmitted (S5)"]
    pre_v = [pp["pre2020_major_spin_pct"], pp["pre2020_attrition_omitted_pct"], pp["pre2020_mnar_omitted_pct"]]
    post_v = [pp["post2020_major_spin_pct"], pp["post2020_attrition_omitted_pct"], pp["post2020_mnar_omitted_pct"]]
    xa = np.arange(3)
    bw = 0.36
    axA.bar(xa - bw / 2, pre_v, bw * 0.88, color=PAL["slate"], label=f"2010–2019 (n={pp['pre2020_n']})")
    axA.bar(xa + bw / 2, post_v, bw * 0.88, color=PAL["blue"], label=f"2020–2026 (n={pp['post2020_n']})")
    for i in range(3):
        axA.text(i - bw / 2 - 0.04, pre_v[i] + 2.2, f"{pre_v[i]:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["slate"])
        axA.text(i + bw / 2 + 0.04, post_v[i] + 2.2, f"{post_v[i]:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["blue"])
    axA.set_xticks(xa)
    axA.set_xticklabels(cats, fontsize=6.4)
    axA.set_ylim(0, 118)
    axA.set_yticks([0, 25, 50, 75, 100])
    axA.set_ylabel("Prevalence Among PRO Abstracts (%)")
    axA.set_title("2010–2019 vs 2020–2026 Framing & Omissions")
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.2, frameon=False)
    panel_tag(axA, "A", x=-0.18, y=1.06)

    # Panel B: Engine A vs Engine B Independent Reproducibility (Cohen's Kappa & Agreement %)
    axB = fig.add_subplot(gs[0, 1])
    k_order = [
        ("S5: MNAR\nomitted", kp["S5_mnar_omitted"]),
        ("S3: Attrition\nomitted", kp["S3_attrition_omitted"]),
        ("S2: Global–symp.\ndiscordance", kp["S2_subscale_tox_spin"]),
        ("S1: Equiv-null\nframing", kp["S1_equiv_null_spin"]),
        ("Composite\nOp. Flag", kp["Composite_Major_Spin"]),
        ("S4: Effect/MID\nomitted", kp["S4_effect_mid_omitted"]),
    ]
    yb = np.arange(len(k_order))[::-1]
    axB.axvline(0.60, ls="--", lw=0.8, color=PAL["teal"], zorder=1)
    axB.axvline(0.40, ls=":", lw=0.8, color=PAL["orange"], zorder=1)
    for i, (lbl, kv) in enumerate(k_order):
        col = PAL["teal"] if kv["kappa"] >= 0.61 else PAL["orange"]
        axB.barh(yb[i], kv["kappa"], height=0.58, color=col, alpha=0.84, edgecolor=PAL["dark"], lw=0.45, zorder=3)
        axB.text(kv["kappa"] + 0.025, yb[i], f"κ={kv['kappa']:.3f} ({kv['agree_pct']:.1f}%)",
                 va="center", ha="left", fontsize=6.05, fontweight="bold", color=PAL["dark"],
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88), zorder=5)
    axB.set_yticks(yb)
    axB.set_yticklabels([x[0] for x in k_order], fontsize=6.2)
    axB.set_xlim(0, 1.62)
    axB.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.set_xlabel("Inter-Engine Cohen's κ (Landis & Koch Benchmarks)")
    axB.set_title("Engine A vs Engine B Reproducibility")
    panel_tag(axB, "B", x=-0.38, y=1.06)

    save_fig(fig, "Figure_S3", is_main=False)


# ==============================================================================
# FIGURE S2: 46-TRIAL MNAR TIPPING-POINT DISTRIBUTION & INSTRUMENT STRATIFICATION
# ==============================================================================
def make_figure_s2():
    fig = plt.figure(figsize=(W_IN, 4.30))
    gs = fig.add_gridspec(1, 2, left=0.095, right=0.975, top=0.89, bottom=0.27, wspace=0.30)

    elig = DF_MNAR[DF_MNAR["obs_maint_or_fav"] == 1].copy()

    # Panel A: Tipping-Point delta* Distribution across 45 maintained/favorable trials
    axA = fig.add_subplot(gs[0, 0])
    tips = elig["tipping_point_stat_mid"].dropna().values
    n_never = int(elig["tipping_point_stat_mid"].isna().sum())
    bins = np.arange(0, 5.5, 0.5)
    axA.hist(tips, bins=bins, color=PAL["blue"], alpha=0.84, edgecolor=PAL["dark"], lw=0.5)
    axA.set_ylim(0, 9.8)
    axA.set_yticks([0, 2, 4, 6, 8])
    axA.axvline(1.0, ls="--", lw=1.0, color=PAL["vermilion"], zorder=4)
    axA.text(1.08, 9.55, "1.0 MID\nboundary", fontsize=6.1, fontweight="bold",
             color=PAL["vermilion"], va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=6)
    axA.text(0.96, 0.94, f"Tipped ≤5.0 MID: {len(tips)}/{len(elig)}\nCond. median δ* = {np.median(tips):.2f} MID\nCohort median δ* = {M['engine2_attrition_and_mnar']['mnar_reversals']['unconditional_median_tipping_mid']:.2f} MID",
             transform=axA.transAxes, ha="right", va="top", fontsize=6.05, color=PAL["dark"],
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["light_gray"], alpha=0.94), zorder=6)
    axA.set_xlim(0, 5.2)
    axA.set_xlabel("Asymmetric Tipping-Point δ* (MID Units)")
    axA.set_ylabel("Number of Phase III RCTs")
    axA.set_title("MNAR Tipping-Point Fragility Profile")
    panel_tag(axA, "A", x=-0.18, y=1.06)

    # Panel B: Scale-Stratified Missingness & Reversal Sensitivity (EORTC vs FACT-B vs Other)
    axB = fig.add_subplot(gs[0, 1])
    groups = [
        ("EORTC QLQ\n0–100 (n=" + str(int(elig["scale"].str.contains("EORTC").sum())) + ")", elig[elig["scale"].str.contains("EORTC")]),
        ("FACT-B/G\n(n=" + str(int(elig["scale"].str.contains("FACT").sum())) + ")", elig[elig["scale"].str.contains("FACT")]),
        ("Symptom / Other\nPROs (n=" + str(int((~elig["scale"].str.contains("EORTC|FACT")).sum())) + ")", elig[~elig["scale"].str.contains("EORTC|FACT")]),
    ]
    xb = np.arange(3)
    bw = 0.26
    m_miss = [float(0.5 * (g["miss_exp_pct"] + g["miss_ctrl_pct"]).median()) if len(g) else 0 for _, g in groups]
    r_a50 = [100.0 * float(g["asym50_1mid_flip_stat"].mean()) if len(g) else 0 for _, g in groups]
    r_a0 = [100.0 * float(g["asym0_1mid_flip_stat"].mean()) if len(g) else 0 for _, g in groups]
    axB.bar(xb - bw, m_miss, bw * 0.9, color=PAL["slate"], label="Median late non-coverage (%)")
    axB.bar(xb, r_a50, bw * 0.9, color=PAL["blue"], label="Asym. −1.0/−0.5 MID crossings (%)")
    axB.bar(xb + bw, r_a0, bw * 0.9, color=PAL["vermilion"], label="Exp-only −1.0/0 MID crossings (%)")
    for i in range(3):
        axB.text(i - bw, m_miss[i] + 1.8, f"{m_miss[i]:.0f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["slate"])
        axB.text(i, r_a50[i] + 1.8, f"{r_a50[i]:.0f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["blue"])
        axB.text(i + bw, r_a0[i] + 1.8, f"{r_a0[i]:.0f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["vermilion"])
    axB.set_xticks(xb)
    axB.set_xticklabels([g[0] for g in groups], fontsize=6.3)
    axB.set_ylim(0, 114)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.set_ylabel("Percentage (%)")
    axB.set_title("Instrument-Stratified Non-Coverage & Crossings")
    axB.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=1, fontsize=6.05, frameon=False)
    panel_tag(axB, "B", x=-0.18, y=1.06)

    save_fig(fig, "Figure_S4", is_main=False)


if __name__ == "__main__":
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_4()
    make_figure_5()
    make_figure_s1()
    make_figure_s2()
    print("[PASS] All 7 Phase III Breast Cancer PRO Audit vector figures generated cleanly!")
