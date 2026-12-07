from pathlib import Path
"""Elevate Figs 2, 3, 4, 6 & Extended Data Fig. 1 to the exact visual craft standard of Fig. 5
(Nature Editorial Teal-Terracotta 2+1 tonal palette, empirical bootstrap CI ribbons & ±SE whiskers,
crisp reference horizon lines, clean whitespace legends, 159.2 mm exact A4 width, 0 embedded rasters).
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

ROOT = os.environ.get("FLUX_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
RES_P2 = os.path.join(ROOT, "phase2_multiscale_spatial", "results")
OUT_DIR = os.path.join(ROOT, "manuscript_ncc", "figure_candidates")
os.makedirs(OUT_DIR, exist_ok=True)

W_MM = 159.2
W_IN = W_MM / 25.4

# Unified Fig. 5 Gold-Standard Palette (strict 2+1 tonal harmony!)
C_TEAL = "#1B6B63"
C_TEAL_LT = "#99B8B4"
C_TERRA = "#C45A3B"
C_TERRA_LT = "#E3B2A3"
C_SLATE = "#3B6E9C"
C_SLATE_LT = "#9BB7D1"
C_GRAY = "#64748B"
C_LGRAY = "#CBD5E1"
C_BG_TEAL = "#E6F2F0"
C_BG_BLUSH = "#FBF1EE"


def setup_rc():
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.75,
        "axes.labelsize": 10.2,
        "axes.titlesize": 10.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.4,
        "ytick.major.size": 3.4,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1A1A1A",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "axes.unicode_minus": True,
    })


def save_pair(fig, stem):
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=600)
    plt.close(fig)
    with Image.open(png_path) as im:
        if im.mode != "RGB":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
            bg.save(png_path, dpi=(600, 600))


def rd(rel):
    return pd.read_csv(os.path.join(ROOT, rel), keep_default_na=False, na_values=["", "NaN", "nan", "null"])


def style_axes(ax, grid_axis="y", spine_lw=0.75):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(spine_lw)
    ax.spines["bottom"].set_linewidth(spine_lw)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(direction="out", length=3.2, width=spine_lw, pad=3.5)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.45, color="#E2E6EC", zorder=0)
        ax.set_axisbelow(True)


def add_panel_tag(fig, ax, letter, dx=-0.10, dy=0.015):
    pos = ax.get_position()
    fig.text(pos.x0 + dx, pos.y1 + dy, letter, fontsize=12.0, fontweight="bold",
             ha="left", va="bottom", color="#111111")


# ==============================================================================
# ELEVATED FIG. 2: Mass-Conserving Coupling, Zero-Net AUROC & Lambda Pareto
# ==============================================================================
def build_elevated_fig2(ci):
    s0 = rd("results/cohortA_spatiotemporal_5arm_metrics.csv")
    m1b = rd("phase1b_calibration_and_lagkernel/results/phase1b_lam025_metrics.csv")
    z1b = rd("phase1b_calibration_and_lagkernel/results/phase1b_lam025_zero_net.csv")
    lp = rd("phase1_coupled_flux_prototype/results/phase1_lambda_pareto_frontier.csv").sort_values("lambda_net")
    protos = ["spatial_2deg", "forward_2017", "double_holdout"]

    def gm(df, pr, arm, col="mae"):
        return float(df[(df["protocol"] == pr) & (df["fold"] == "pooled") & (df["arm"] == arm) & (df["target"] == "Net_yr")][col].iloc[0])

    fig = plt.figure(figsize=(W_IN, 156.0 / 25.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.05],
                           left=0.175, right=0.875, top=0.875, bottom=0.09,
                           hspace=0.48, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel a: Crisp 5-item forest/dumbbell span with 95% block-bootstrap CI whiskers!
    y_pos = np.array([2.0, 1.0, 0.0])
    for i, pr in enumerate(protos):
        sd = gm(s0, pr, "B1")
        dn = gm(m1b, pr, "B2_Stage0")
        ug = gm(m1b, pr, "B3_Poisson_Stage0")
        tr = gm(m1b, pr, "P1_Coupled_XGB_lam025")
        rn = gm(m1b, pr, "P2_FluxResNet_CoordFree")
        tcn = gm(m1b, pr, "P3_FluxSeqNet_CoordFree")
        ens = gm(m1b, pr, "P4_Fusion_Lam025_Equal")
        grd = gm(s0, pr, "B4_ground_oracle")

        c_sd = ci["fig2"][pr]["B1"]["mae"]
        c_dn = ci["fig2"][pr]["B2_Stage0"]["mae"]
        c_en = ci["fig2"][pr]["P4_Fusion_Lam025_Equal"]["mae"]

        # Clean dumbbell spans (pale grey total reduction, pale teal gain over direct net)
        ax_a.plot([ens, sd], [y_pos[i], y_pos[i]], color="#E2E8F0", linewidth=4.8, solid_capstyle="round", zorder=1)
        ax_a.plot([ens, dn], [y_pos[i], y_pos[i]], color=C_TEAL_LT, linewidth=4.8, solid_capstyle="round", zorder=2)

        # Individual coupled models compact range pill just above span (eliminates 4 overlapping markers!)
        lo_m, hi_m = min(tr, rn, tcn), max(tr, rn, tcn)
        ax_a.plot([lo_m, hi_m], [y_pos[i] + 0.22, y_pos[i] + 0.22], color=C_SLATE, linewidth=2.2, solid_capstyle="round", zorder=3)
        ax_a.scatter([tr, rn, tcn], [y_pos[i] + 0.22] * 3, color=C_SLATE, facecolors="#FFFFFF",
                     edgecolors=C_SLATE, linewidths=1.0, s=18, zorder=4,
                     label="3 Coupled models" if i == 0 else None)

        # 95% block-bootstrap CI whiskers on headline arms
        ax_a.errorbar([sd], [y_pos[i]], xerr=[[max(0, sd - c_sd["lo95"])], [max(0, c_sd["hi95"] - sd)]],
                      fmt="none", ecolor=C_TERRA, elinewidth=1.1, capsize=2.2, zorder=4)
        ax_a.errorbar([ens], [y_pos[i] - 0.22], xerr=[[max(0, ens - c_en["lo95"])], [max(0, c_en["hi95"] - ens)]],
                      fmt="none", ecolor=C_TEAL, elinewidth=1.1, capsize=2.2, zorder=5)

        ax_a.scatter([sd], [y_pos[i]], color=C_TERRA, marker="X", s=62, zorder=6,
                     label="Two-date stock diff." if i == 0 else None)
        ax_a.scatter([dn], [y_pos[i]], color=C_GRAY, marker="s", s=38, zorder=5,
                     label="Direct net flux" if i == 0 else None)
        ax_a.plot([grd, grd], [y_pos[i] - 0.27, y_pos[i] + 0.27], color="#111111", linewidth=1.35,
                  linestyle=":", zorder=6, label="Ground ref." if i == 0 else None)
        ax_a.scatter([ens], [y_pos[i]], color=C_TEAL, edgecolors="#FFFFFF", linewidths=0.8,
                     marker="o", s=68, zorder=7, label="Coupled ensemble" if i == 0 else None)

        pct_cut = 100.0 * (1.0 - ens / sd)
        ax_a.text(max(sd, c_sd["hi95"]) + 0.12, y_pos[i], f"−{pct_cut:.0f}%  ({ens:.2f} vs {sd:.2f})",
                  fontsize=8.5, va="center", ha="left", color="#1F2937", fontweight="bold" if i == 0 else "normal")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(["2° spatial CV", "Forward ≥2017", "Double holdout"], linespacing=1.35)
    ax_a.set_xlim(1.30, 5.55)
    ax_a.set_ylim(-0.48, 2.52)
    ax_a.set_xlabel("Net biomass flux MAE (Mg ha$^{-1}$ yr$^{-1}$, 95% block-bootstrap CI)")
    ax_a.set_title("Mass-conserving temporal coupling eliminates stock-differencing collapse", pad=24)
    style_axes(ax_a, grid_axis="x")
    ax_a.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.48, 1.01),
                columnspacing=0.65, handletextpad=0.25, fontsize=8.5)

    # Panel b: Paired 2-tone bars WITH exact 95% block-bootstrap CI whiskers!
    x = np.arange(3)
    w = 0.19
    b_specs = [
        ("Climatology", "B0", "#CBD5E1"),
        ("Uncoupled", "B3_Poisson_Stage0", C_TEAL_LT),
        ("Coupled trees", "P1_Coupled_XGB_lam025", C_SLATE),
        ("Coupled ens.", "P4_Fusion_Lam025_Equal", C_TEAL),
    ]
    for k, (lab, arm, col) in enumerate(b_specs):
        xp = x + (k - 1.5) * w
        vals = [float(z1b[(z1b["protocol"] == pr) & (z1b["arm"] == arm) & (z1b["target"] == "Turnover_yr")]["auroc_turnover_extremes"].iloc[0]) for pr in protos]
        lo_e = [max(0.0, v - ci["fig2"][pr][arm]["zn_auroc"]["lo95"]) for v, pr in zip(vals, protos)]
        hi_e = [max(0.0, ci["fig2"][pr][arm]["zn_auroc"]["hi95"] - v) for v, pr in zip(vals, protos)]
        ax_b.bar(xp, vals, width=w * 0.88, color=col, edgecolor="none", label=lab, zorder=3)
        ax_b.errorbar(xp, vals, yerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=0.85, capsize=1.5, zorder=4)
        if arm == "P4_Fusion_Lam025_Equal":
            for i, (v, he) in enumerate(zip(vals, hi_e)):
                ax_b.text(xp[i], v + he + 0.016, f"{v:.2f}", ha="center", va="bottom",
                          fontsize=8.5, fontweight="bold", color=C_TEAL)

    ax_b.axhline(0.50, color="#475569", linestyle="--", linewidth=0.8, zorder=2)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(["Spatial\n2°", "Forward\n≥2017", "Double\nholdout"], linespacing=1.3)
    ax_b.set_xlim(-0.52, 2.52)
    ax_b.set_ylim(0.42, 1.24)
    ax_b.set_yticks([0.5, 0.7, 0.9, 1.0])
    ax_b.set_ylabel("Hidden turnover AUROC")
    ax_b.set_title("Turnover under |Net| ≤ 1.0", pad=8)
    style_axes(ax_b, grid_axis="y")
    ax_b.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.02),
                columnspacing=0.6, handlelength=1.0, handletextpad=0.3, labelspacing=0.28, fontsize=8.5)

    # Panel c: Coupling weight Pareto frontier with shaded optimum + subtle area fill
    lams = lp["lambda_net"].to_numpy(float)
    mae_v = lp["Net_mae"].to_numpy(float)
    auc_v = lp["zero_net_auroc"].to_numpy(float)

    ax_c.axvspan(0.08, 0.42, color=C_TEAL, alpha=0.11, zorder=1)
    ax_c.fill_between(lams, 1.57, mae_v, color=C_TEAL, alpha=0.055, zorder=1)
    l1 = ax_c.plot(lams, mae_v, color=C_TEAL, marker="o", markersize=5.2, linewidth=1.85, label="Net MAE", zorder=4)
    ax_c.scatter([0.25], [mae_v[1]], color=C_TEAL, edgecolors="#FFFFFF", s=68, linewidths=1.1, zorder=5)
    ax_c.text(0.48, 1.762, "Optimum λ = 0.25", fontsize=8.5, fontweight="bold", color=C_TEAL, va="top", ha="left")
    ax_c.set_xlabel("Coupling weight (λ)")
    ax_c.set_ylabel("Net MAE (Mg ha$^{-1}$ yr$^{-1}$)", color=C_TEAL)
    ax_c.tick_params(axis="y", colors=C_TEAL)
    ax_c.set_xlim(-0.18, 3.22)
    ax_c.set_ylim(1.57, 1.78)
    ax_c.set_title("Coupling Pareto frontier", pad=8)
    style_axes(ax_c, grid_axis="y")

    ax_c2 = ax_c.twinx()
    l2 = ax_c2.plot(lams, auc_v, color=C_TERRA, linestyle="--", marker="D", markersize=4.6,
                    linewidth=1.55, label="Turnover AUROC", zorder=3)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["left"].set_visible(False)
    ax_c2.spines["right"].set_linewidth(0.75)
    ax_c2.spines["right"].set_color(C_TERRA)
    ax_c2.set_ylabel("Turnover AUROC", color=C_TERRA, labelpad=5)
    ax_c2.tick_params(axis="y", colors=C_TERRA, direction="out", length=3.2, width=0.75)
    ax_c2.set_ylim(0.80, 0.935)
    lines = l1 + l2
    ax_c.legend(lines, [l.get_label() for l in lines], frameon=False, loc="lower right",
                bbox_to_anchor=(1.0, 0.01), fontsize=8.5, handlelength=1.4, labelspacing=0.30)

    add_panel_tag(fig, ax_a, "a", dx=-0.135, dy=0.055)
    add_panel_tag(fig, ax_b, "b", dx=-0.135, dy=0.015)
    add_panel_tag(fig, ax_c, "c", dx=-0.105, dy=0.015)
    save_pair(fig, "Fig2_elevated_B")


# ==============================================================================
# ELEVATED FIG. 3: Multiscale Covariance, Semivariograms, 6-Tier CI Ladder + MSE Bias Bars
# ==============================================================================
def build_elevated_fig3(ci):
    area = pd.read_csv(os.path.join(RES_P2, "multiscale_area_covariance_curves.csv"))
    vario = pd.read_csv(os.path.join(RES_P2, "multiscale_flux_semivariograms.csv"))
    decomp = pd.read_csv(os.path.join(RES_P2, "multiscale_error_decomposition.csv"))
    lad = pd.read_csv(os.path.join(RES_P2, "multiscale_474k_6tier_ladder.csv"))

    fig = plt.figure(figsize=(W_IN, 162.0 / 25.4))
    gs_outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.02],
                                 left=0.125, right=0.965, top=0.92, bottom=0.10, hspace=0.48)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[1.04, 1.0], wspace=0.33)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[1.48, 0.92], wspace=0.44)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1])

    # --- Panel a: Covariance-aware RMSE vs Naive i.i.d. SE ---
    sub_sd = area[(area["arm"] == "B1_StockDiff") & (area["target"] == "Net_yr")].sort_values("area_ha")
    sub_dn = area[(area["arm"] == "B2_DirectNet") & (area["target"] == "Net_yr")].sort_values("area_ha")
    sub_en = area[(area["arm"] == "P4_Coupled_Ensemble") & (area["target"] == "Net_yr")].sort_values("area_ha")

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.fill_between(sub_en["area_ha"], sub_en["naive_iid_se"], sub_en["cov_aware_rmse"],
                      color=C_TEAL, alpha=0.11, zorder=1)
    ax_a.plot(sub_sd["area_ha"], sub_sd["cov_aware_rmse"], color=C_TERRA, marker="X", markersize=4.8,
              linewidth=1.6, label="Stock diff.", zorder=4)
    ax_a.plot(sub_dn["area_ha"], sub_dn["cov_aware_rmse"], color=C_GRAY, linestyle="--", marker="s",
              markersize=3.8, linewidth=1.2, label="Direct net", zorder=3)
    ax_a.plot(sub_en["area_ha"], sub_en["cov_aware_rmse"], color=C_TEAL, marker="o", markersize=5.0,
              linewidth=1.9, label="Coupled ens.", zorder=5)
    ax_a.plot(sub_en["area_ha"], sub_en["naive_iid_se"], color="#222222", linestyle=":", linewidth=1.35,
              label="Naive i.i.d. SE", zorder=3)

    r_100k = sub_en[sub_en["area_ha"] == 100000.0].iloc[0]
    ax_a.annotate("", xy=(1e5, r_100k["cov_aware_rmse"] * 0.85), xytext=(1e5, r_100k["naive_iid_se"] * 1.25),
                  arrowprops=dict(arrowstyle="<->", color=C_TERRA, lw=1.15), zorder=5)
    ax_a.text(5.2e4, 0.24, f"{r_100k['false_precision_ratio']:.0f}× gap\nat $10^5$ ha",
              fontsize=8.5, ha="right", va="center", color=C_TERRA, fontweight="bold", linespacing=1.28)
    ax_a.set_xlim(0.06, 2.2e6)
    ax_a.set_xticks([1e-1, 1e1, 1e3, 1e5])
    ax_a.set_xticklabels(["0.1", "10", "$10^3$", "$10^5$"])
    ax_a.set_ylim(0.002, 16.0)
    ax_a.set_xlabel("Aggregation area (ha)")
    ax_a.set_ylabel("Net flux RMSE (Mg ha$^{-1}$ yr$^{-1}$)")
    ax_a.set_title("Jurisdictional RMSE vs i.i.d. SE", pad=8)
    style_axes(ax_a, grid_axis="y")
    ax_a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0),
                fontsize=8.5, handlelength=1.25, labelspacing=0.28)

    # --- Panel b: Empirical Haversine Residual Semivariograms ---
    v_specs = [
        ("B1_StockDiff", "Net_yr", "Stock diff. Net", C_TERRA, "X", "--"),
        ("P4_Coupled_Ensemble", "Net_yr", "Coupled Net", C_TEAL, "o", "-"),
        ("P4_Coupled_Ensemble", "M_yr", "Mortality M", C_TERRA_LT, "D", "-"),
        ("P4_Coupled_Ensemble", "P_yr", "Gross gain P", C_SLATE, "^", "-."),
    ]
    h_grid = np.linspace(10.0, 1480.0, 180)
    for arm, tgt, lab, col, mk, ls in v_specs:
        sub = vario[(vario["arm"] == arm) & (vario["target"] == tgt)].sort_values("mean_lag_km")
        c0, c1, rng = float(sub["fitted_nugget"].iloc[0]), float(sub["fitted_psill"].iloc[0]), float(sub["fitted_range_km"].iloc[0])
        hr = np.clip(h_grid / rng, 0.0, 1.0)
        g_fit = c0 + c1 * (1.5 * hr - 0.5 * hr ** 3)
        col_line = "#B56A48" if col == C_TERRA_LT else col
        ax_b.scatter(sub["mean_lag_km"], sub["semivariance"], color=col_line, marker=mk, s=22, alpha=0.84, zorder=4)
        ax_b.plot(h_grid, g_fit, color=col_line, linestyle=ls, linewidth=1.65 if arm == "P4_Coupled_Ensemble" else 1.35,
                  label=f"{lab} ({rng:.0f} km)", zorder=3)
    ax_b.set_xlim(0, 1520)
    ax_b.set_xticks([0, 400, 800, 1200])
    ax_b.set_ylim(0.0, 14.5)
    ax_b.set_yticks([0, 3, 6, 9, 12])
    ax_b.set_xlabel("Pairwise separation distance (km)")
    ax_b.set_ylabel("Residual semivariance γ(h)")
    ax_b.set_title("Spatial residual semivariograms", pad=8)
    style_axes(ax_b, grid_axis="y")
    ax_b.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02),
                fontsize=8.5, handlelength=1.25, labelspacing=0.25)

    # --- Panel c: Six-Tier 474k R² Convergence WITH Exact ±1 SE Block-Bootstrap Ribbons (Fig. 5 style!) ---
    scale_order = ["Plot (~0.1 ha)", "0.1° (~100 km²)", "0.25° (~625 km²)",
                   "0.5° (~2,500 km²)", "1.0° (~10,000 km²)", "2.0° (~40,000 km²)"]
    short_x = ["Plot", "0.1°", "0.25°", "0.5°", "1.0°", "2.0°"]
    xc = np.arange(len(scale_order))

    def get_r2_se(arm, tgt, ci_key):
        s = lad[(lad["arm"] == arm) & (lad["target"] == tgt)].set_index("scale")
        ys = np.array([float(s.loc[sc, "r2"]) for sc in scale_order])
        ses = np.array([float(ci["fig3_ladder"][sc][ci_key]["se"]) for sc in scale_order])
        return ys, ses

    c_series = [
        ("P1_Coupled_CoordFree_474k", "P_yr", "P_yr", "Gross gain (P)", C_SLATE, "^", "-", 1.6),
        ("P1_Coupled_CoordFree_474k", "Net_yr", "Net_yr", "Coupled net", C_TEAL, "o", "-", 2.0),
        ("P1_Coupled_CoordFree_474k", "M_yr", "M_yr", "Mortality (M)", "#B56A48", "D", "-.", 1.5),
        ("B1_StockDiff", "Net_yr", "B1_Net", "Stock diff. net", C_TERRA, "X", "--", 1.4),
    ]
    for arm, tgt, ck, lab, col, mk, ls, lw in c_series:
        ys, ses = get_r2_se(arm, tgt, ck)
        ax_c.fill_between(xc, np.maximum(0.0, ys - ses), np.minimum(1.0, ys + ses), color=col, alpha=0.14, zorder=2)
        ax_c.plot(xc, ys, color=col, linestyle=ls, marker=mk, markersize=4.8 if lab != "Coupled net" else 5.4,
                  linewidth=lw, label=lab, zorder=5 if lab == "Coupled net" else 4)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(short_x, fontsize=8.5)
    ax_c.set_xlim(-0.30, 5.30)
    ax_c.set_ylim(0.0, 1.08)
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c.set_xlabel("Spatial aggregation tier (474,221 intervals)")
    ax_c.set_ylabel("Out-of-sample R$^2$ (±1 SE)")
    ax_c.set_title("Six-tier empirical convergence", pad=8)
    style_axes(ax_c, grid_axis="y")
    ax_c.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.03),
                columnspacing=0.65, handlelength=1.25, labelspacing=0.26, fontsize=8.5)

    # --- Panel d: Paper I Fig. 10b-style Stacked 2° Systematic Bias² vs Within-Block MSE Share ---
    d_sp = decomp[decomp["protocol"] == "spatial_2deg"]
    bar_specs = [
        ("B1_StockDiff", "Net_yr", "Stock diff.", C_TERRA),
        ("B2_DirectNet", "Net_yr", "Direct net", C_GRAY),
        ("P4_Coupled_Ensemble", "Net_yr", "Coupled Net", C_TEAL),
        ("P4_Coupled_Ensemble", "P_yr", "Coupled P", C_SLATE),
        ("P4_Coupled_Ensemble", "M_yr", "Coupled M", "#B56A48"),
    ]
    yd = np.arange(len(bar_specs))[::-1]
    for i, (arm, tgt, lab, col) in enumerate(bar_specs):
        r = d_sp[(d_sp["arm"] == arm) & (d_sp["target"] == tgt)].iloc[0]
        sh = 100.0 * float(r["systematic_share"])
        fl = float(r["systematic_floor_rms"])
        ax_d.barh(yd[i], 100.0, height=0.52, color="#E8EDF2", edgecolor="none", zorder=2,
                  label="Within-2°" if i == 0 else None)
        ax_d.barh(yd[i], sh, height=0.52, color=col, edgecolor="none", zorder=3,
                  label="2° bias²" if i == 2 else None)
        ax_d.text(103.5, yd[i], f"{sh:.0f}% ({fl:.2f})", fontsize=8.5, va="center", ha="left",
                  color=col if arm != "B2_DirectNet" else "#334155",
                  fontweight="bold" if (arm == "P4_Coupled_Ensemble" and tgt == "Net_yr") else "normal")

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([b[2] for b in bar_specs], fontsize=8.5)
    ax_d.set_xlim(0.0, 152.0)
    ax_d.set_xticks([0, 50, 100])
    ax_d.set_xticklabels(["0%", "50%", "100%"])
    ax_d.set_ylim(-0.65, len(bar_specs) - 0.15)
    ax_d.set_xlabel("Share of 2° MSE (floor)")
    ax_d.set_title("2° Bias-floor share", pad=8)
    style_axes(ax_d, grid_axis=None)
    ax_d.spines["bottom"].set_bounds(0, 100)
    ax_d.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.05),
                columnspacing=0.65, handlelength=0.95, handletextpad=0.3, fontsize=8.5)

    add_panel_tag(fig, ax_a, "a", dx=-0.095, dy=0.015)
    add_panel_tag(fig, ax_b, "b", dx=-0.085, dy=0.015)
    add_panel_tag(fig, ax_c, "c", dx=-0.095, dy=0.015)
    add_panel_tag(fig, ax_d, "d", dx=-0.105, dy=0.015)
    save_pair(fig, "Fig3_elevated_B")


# ==============================================================================
# ELEVATED FIG. 4: Causal Lag Kernels, Temporal Memory & Driver Decoupling
# ==============================================================================
def build_elevated_fig4():
    sh = rd("phase1b_calibration_and_lagkernel/results/phase1b_tcn_physical_shock_lags.csv")
    att = rd("phase1b_calibration_and_lagkernel/results/phase1b_tcn_attention_profiles.csv")
    da = rd("phase1c_transfer_and_uq/results/phase1c_driver_attribution.csv")

    sh_all = sh[sh["climate_zone"] == "All"].copy()
    att_all = att[(att["climate_zone"] == "All") & (att["lag_yr_before_t2"] <= 11)].sort_values("lag_yr_before_t2")
    groups = [
        ("4_Thermal_Energy_Regime", "Thermal energy"),
        ("3_Canopy_Productivity_Phenology", "Canopy productivity"),
        ("2_Moisture_Drought_VPD", "Moisture & VPD"),
        ("6_Pre_t1_Legacy_Memory", "Pre-$t_1$ legacy memory"),
        ("5_Topography_Cover_Window", "Topography & cover"),
        ("1_Disturbance_Loss_Fire", "Disturbance & fire"),
    ]
    attr = {}
    for mod in ["P3_SeqNet", "P2_ResNet"]:
        for tgt in ["P_yr", "M_yr"]:
            attr[(mod, tgt)] = [
                100.0 * float(da[(da["model"] == mod) & (da["target"] == tgt) & (da["driver_group"] == k)]["relative_share"].iloc[0])
                for k, _ in groups
            ]

    fig = plt.figure(figsize=(W_IN, 152.0 / 25.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.05], width_ratios=[1.22, 1.0],
                           left=0.235, right=0.965, top=0.92, bottom=0.095, hspace=0.46, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # Panel a: Shaded mortality wave & GPP suppression (unified 2+1 tonal palette!)
    ax_a.axhline(0.0, color="#475569", linestyle="--", linewidth=0.8, zorder=1)
    shock_cfg = [
        ("canopy_loss_pulse", "Canopy loss", C_TERRA, "o", "-", 1.9, True),
        ("wildfire_pulse", "Wildfire", "#B57C3A", "^", "--", 1.35, False),
        ("hot_drought_pulse", "Hot drought", C_SLATE, "s", "-.", 1.35, False),
        ("gpp_productivity_pulse", "GPP pulse", C_TEAL, "D", "-", 1.8, True),
    ]
    for key, lab, col, m, ls, lw, shade0 in shock_cfg:
        sub = sh_all[sh_all["shock"] == key].sort_values("lag_yr_before_t2")
        lags = sub["lag_yr_before_t2"].to_numpy()
        mu = sub["delta_M_mean"].to_numpy()
        se = sub["delta_M_se"].to_numpy()
        if shade0:
            ax_a.fill_between(lags, 0.0, mu, where=(mu > 0) if key == "canopy_loss_pulse" else (mu < 0),
                              color=col, alpha=0.11, interpolate=True, zorder=1)
        ax_a.fill_between(lags, mu - 2 * se, mu + 2 * se, color=col, alpha=0.22, zorder=2)
        ax_a.plot(lags, mu, color=col, linestyle=ls, marker=m, markersize=4.4,
                  markerfacecolor=col if shade0 else "#FFFFFF", markeredgewidth=1.1,
                  linewidth=lw, label=lab, zorder=4 if shade0 else 3)

    ax_a.text(3.2, 0.036, "1–5 yr mortality wave", fontsize=8.5, ha="center", va="bottom",
              color=C_TERRA, fontweight="bold")
    ax_a.set_xlim(-0.35, 9.35)
    ax_a.set_xticks([0, 2, 4, 6, 8])
    ax_a.set_ylim(-0.058, 0.046)
    ax_a.set_xlabel("Lag before closing census (yr)")
    ax_a.set_ylabel("Mortality shift ΔM (Mg ha$^{-1}$ yr$^{-1}$)")
    ax_a.set_title("Mortality lag kernels (+1 SD)", pad=8)
    style_axes(ax_a, grid_axis="y")
    ax_a.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.0),
                columnspacing=0.6, handlelength=1.35, handletextpad=0.3, labelspacing=0.28, fontsize=8.5)

    # Panel b: Learned TCN temporal memory with pre-t1 window & cumulative share callout
    lags_b = att_all["lag_yr_before_t2"].to_numpy()
    w_tot = att_all["attn_total_mean"].to_numpy()
    w_q1 = att_all["attn_q1_mean"].to_numpy()
    w_q2 = att_all["attn_q2_mean"].to_numpy()
    ax_b.axvspan(4.6, 9.4, color=C_BG_TEAL, alpha=0.9, zorder=0)
    # Show inter-head (q1 vs q2) translucent envelope!
    ax_b.fill_between(lags_b, np.minimum(w_q1, w_q2), np.maximum(w_q1, w_q2), color=C_TEAL, alpha=0.22, zorder=2,
                      label="Head q₁–q₂ span")
    ax_b.fill_between(lags_b, 0.0, w_tot, color=C_TEAL, alpha=0.08, zorder=1)
    ax_b.plot(lags_b, w_tot, color=C_TEAL, marker="o", markersize=4.6, markeredgecolor="#FFFFFF",
              markeredgewidth=0.6, linewidth=1.9, zorder=4)
    ax_b.text(7.0, 0.144, "Pre-$t_1$ 5-yr\n(66–87%)", fontsize=8.5, ha="center", va="top",
              color=C_TEAL, fontweight="bold", linespacing=1.44)
    ax_b.set_xlim(-0.5, 11.6)
    ax_b.set_xticks([0, 3, 6, 9, 11])
    ax_b.set_ylim(0.0, 0.152)
    ax_b.set_xlabel("Lag before closing census (yr)")
    ax_b.set_ylabel("TCN attention weight")
    ax_b.set_title("Learned temporal memory", pad=8)
    style_axes(ax_b, grid_axis="y")

    # Panel c: Paired 2-tone Fig. 5c-style horizontal grouped bars + subtle row dividers & direct callouts
    y = np.arange(len(groups))[::-1]
    h = 0.18
    for yi in y[:-1]:
        ax_c.axhline(yi - 0.50, color="#EEF2F6", linewidth=0.7, zorder=0)
    ax_c.barh(y + 1.5 * h, attr[("P3_SeqNet", "P_yr")], height=h * 0.88, color=C_TEAL, label="Gain P (TCN)", zorder=3)
    ax_c.barh(y + 0.5 * h, attr[("P2_ResNet", "P_yr")], height=h * 0.88, color=C_TEAL_LT, label="Gain P (ResNet)", zorder=3)
    ax_c.barh(y - 0.5 * h, attr[("P3_SeqNet", "M_yr")], height=h * 0.88, color=C_TERRA, label="Mortality M (TCN)", zorder=3)
    ax_c.barh(y - 1.5 * h, attr[("P2_ResNet", "M_yr")], height=h * 0.88, color=C_TERRA_LT, label="Mortality M (ResNet)", zorder=3)

    ax_c.text(46.0, 5.0 - 0.5 * h, "44.8%", fontsize=8.5, va="center", ha="left", color=C_TERRA, fontweight="bold")
    ax_c.text(15.2, 2.0 - 0.5 * h, "5× legacy share in TCN (13.8% vs 2.8%)", fontsize=8.5,
              va="center", ha="left", color=C_TERRA, fontweight="bold")
    ax_c.text(20.6, 1.0 + 0.85 * h, "3–4× less static reliance", fontsize=8.5,
              va="center", ha="left", color=C_GRAY)

    ax_c.set_yticks(y)
    ax_c.set_yticklabels([g[1] for g in groups], fontsize=8.8)
    ax_c.set_xlim(0.0, 56.0)
    ax_c.set_ylim(-0.62, 5.62)
    ax_c.set_xlabel("Grouped out-of-fold permutation importance share (%)")
    ax_c.set_title("Biophysical driver decoupling between gross gain and mortality", pad=8)
    style_axes(ax_c, grid_axis="x")
    ax_c.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.01),
                columnspacing=0.8, handlelength=1.1, handletextpad=0.32, labelspacing=0.30, fontsize=8.5)

    add_panel_tag(fig, ax_a, "a", dx=-0.16, dy=0.015)
    add_panel_tag(fig, ax_b, "b", dx=-0.105, dy=0.015)
    add_panel_tag(fig, ax_c, "c", dx=-0.16, dy=0.015)
    save_pair(fig, "Fig4_elevated_B")


# ==============================================================================
# ELEVATED FIG. 6: External FLUXNET & Hubau Benchmark WITH ±SE & 95% CI Forest Plot!
# ==============================================================================
def build_elevated_fig6(ci):
    cs = rd("trackB_external_validation/results/trackB_fluxnet_cross_site_coherence.csv")
    ws = rd("trackB_external_validation/results/trackB_fluxnet_within_site_anomaly_summary.csv")

    fig = plt.figure(figsize=(W_IN, 152.0 / 25.4))
    gs_outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.08, 1.02],
                                 left=0.115, right=0.965, top=0.92, bottom=0.105, hspace=0.48)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[0.90, 1.10], wspace=0.76)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_outer[1])

    # Panel a: Continental regimes WITH exact tower-level ±1 SE whiskers!
    reg_keys = [("Europe", "EU\n(49)"), ("NorthAmerica", "NA\n(46)"), ("Asia", "Asia\n(14)"), ("Oceania_SH", "SH\n(8)")]
    xa = np.arange(len(reg_keys))
    w = 0.34
    nee_m = [ci["fig6"]["a"][k]["nee_mean"] for k, _ in reg_keys]
    nee_se = [ci["fig6"]["a"][k]["nee_se"] for k, _ in reg_keys]
    agb_m = [ci["fig6"]["a"][k]["agb_mean"] for k, _ in reg_keys]
    agb_se = [ci["fig6"]["a"][k]["agb_se"] for k, _ in reg_keys]

    ax_a.bar(xa - w / 2, nee_m, width=w * 0.88, color=C_SLATE, label="Tower −NEE (Mg C)", zorder=3)
    ax_a.errorbar(xa - w / 2, nee_m, yerr=nee_se, fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0, zorder=4)
    ax_a.bar(xa + w / 2, agb_m, width=w * 0.88, color=C_TEAL, label="Zero-shot ΔAGB", zorder=3)
    ax_a.errorbar(xa + w / 2, agb_m, yerr=agb_se, fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0, zorder=4)

    ax_a.text(0.50, 4.45, "EU/NA:\n2.4× vs 1.9×", fontsize=8.5, ha="center", va="bottom",
              color=C_TEAL, fontweight="bold", linespacing=1.44)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl in reg_keys], linespacing=1.28)
    ax_a.set_ylim(0.0, 8.6)
    ax_a.set_ylabel("Mean flux (±1 SE, Mg ha$^{-1}$ yr$^{-1}$)")
    ax_a.set_title("Continental regimes", pad=8)
    style_axes(ax_a, grid_axis="y")
    ax_a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02), fontsize=8.5, handlelength=1.0, labelspacing=0.30)

    # Panel b: Nature Forest-Plot Lollipop WITH Exact 1,000-Draw Bootstrap 95% CI Whiskers!
    def get_p_cs(scope, arm):
        return float(cs[(cs["scope"] == scope) & (cs["component"] == "Net") & (cs["arm"] == arm)]["spearman_p"].iloc[0])
    def get_p_ws(arm, comp):
        return float(ws[(ws["arm"] == arm) & (ws["component"] == comp)]["spearman_p"].iloc[0])

    coh_specs = [
        ("Oceania SH (8)", "Oceania_TCN", get_p_cs("Region_Oceania_SH", "P3_FluxSeqNet_CoordFree")),
        ("N. America, trees (46)", "NA_Trees", get_p_cs("Region_NorthAmerica", "P1_Coupled_XGB_lam025")),
        ("N. America, ens. (46)", "NA_Ens", get_p_cs("Region_NorthAmerica", "P4_Fusion_Equal")),
        ("Conifer, trees (54)", "ENF_Trees", get_p_cs("IGBP_ENF", "P1_Coupled_XGB_lam025")),
        ("3-yr P anomaly (802)", "Anom_3yr_P", get_p_ws("P4_Fusion_Equal", "P")),
        ("3-yr Net anomaly (802)", "Anom_3yr_Net", get_p_ws("P4_Fusion_Equal", "Net")),
        ("Europe, trees (49)", "EU_Trees", get_p_cs("Region_Europe", "P1_Coupled_XGB_lam025")),
    ]
    yb = np.arange(len(coh_specs))[::-1]
    ax_b.axvline(0.0, color="#475569", linestyle="--", linewidth=0.85, zorder=1)
    for i, (lab, ckey, pv) in enumerate(coh_specs):
        info = ci["fig6"]["b"][ckey]
        r, lo, hi = info["rho"], info["lo95"], info["hi95"]
        sig = pv < 0.05
        col = C_TEAL if r >= 0 else C_TERRA
        ax_b.plot([lo, hi], [yb[i], yb[i]], color=col, linewidth=1.35, alpha=0.85 if sig else 0.55, zorder=2)
        ax_b.scatter([r], [yb[i]], color=col, facecolors=col if sig else "#FFFFFF",
                     edgecolors=col, linewidths=1.35, s=44, zorder=4)
        star = "**" if pv < 0.01 else ("*" if pv < 0.05 else ("†" if pv < 0.10 else ""))
        ax_b.text(1.06, yb[i], f"{r:+.2f}{star}", fontsize=8.5, va="center", ha="left",
                  color=col if sig else "#64748B", fontweight="bold" if sig else "normal")

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([c[0] for c in coh_specs], fontsize=8.5)
    ax_b.set_xlim(-0.42, 1.02)
    ax_b.set_xticks([-0.25, 0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_xticklabels(["−0.25", "0", "0.25", "0.50", "0.75", "1.0"])
    ax_b.set_ylim(-0.65, len(coh_specs) - 0.35)
    ax_b.set_xlabel("Spearman ρ vs −NEE (95% CI)")
    ax_b.set_title("Tower flux coherence", pad=8)
    style_axes(ax_b, grid_axis="x")
    # Leave room on right of Panel b for crisp aligned ρ column!
    pb = ax_b.get_position()
    ax_b.set_position([pb.x0, pb.y0, pb.width * 0.84, pb.height])

    # Panel c: Pantropical Demography WITH Frozen Exact Means (Table 2 parity!) & Plot-Clustered ±1 SE Whiskers
    hb_tab = rd("trackB_external_validation/results/trackB_hubau2020_pantropical_benchmark.csv")
    hb_post = hb_tab[hb_tab["era"] == "Post_2000"].set_index("region")
    reg_tab = rd("trackB_external_validation/results/trackB_continental_regime_comparison.csv").set_index("region")
    sa_row = reg_tab.loc["SouthAmerica_Trop"]

    exact_c = {
        "africa": {
            "P_yr": float(hb_post.loc["africa", "mean_P"]), "M_yr": float(hb_post.loc["africa", "mean_M"]),
            "Net_yr": float(hb_post.loc["africa", "mean_Net"]), "Turnover_yr": float(hb_post.loc["africa", "mean_Turnover"]),
        },
        "amazon": {
            "P_yr": float(hb_post.loc["amazon", "mean_P"]), "M_yr": float(hb_post.loc["amazon", "mean_M"]),
            "Net_yr": float(hb_post.loc["amazon", "mean_Net"]), "Turnover_yr": float(hb_post.loc["amazon", "mean_Turnover"]),
        },
        "sa_towers": {
            "P_yr": float(sa_row["mean_P4_P_MgAGB"]), "M_yr": float(sa_row["mean_P4_M_MgAGB"]),
            "Net_yr": float(sa_row["mean_P4_Net_MgAGB"]), "Turnover_yr": float(sa_row["mean_P4_Turn_MgAGB"]),
        },
    }
    xc = np.arange(3)
    bw = 0.19
    grps = [
        ("africa", "Africa intact\n(Hubau, n=339)"),
        ("amazon", "Amazonia intact\n(Hubau, n=675)"),
        ("sa_towers", "S. America towers\n(Zero-shot, n=3)"),
    ]
    comps = [
        ("P_yr", "Gross gain (P)", C_TEAL),
        ("M_yr", "Mortality (M)", C_TERRA),
        ("Net_yr", "Net balance (P − M)", C_SLATE),
        ("Turnover_yr", "Gross turnover (P + M)", "#E2E8F0"),
    ]
    for j, (ck, clab, col) in enumerate(comps):
        vals = [exact_c[gk][ck] for gk, _ in grps]
        ses = [ci["fig6"]["c"][gk][ck]["se"] for gk, _ in grps]
        xp = xc + (j - 1.5) * bw
        ec = "#475569" if ck == "Turnover_yr" else "none"
        ax_c.bar(xp, vals, width=bw * 0.88, color=col, edgecolor=ec, linewidth=0.75 if ec != "none" else 0,
                 label=clab, zorder=3)
        ax_c.errorbar(xp, vals, yerr=ses, fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0, zorder=4)
        if ck == "Net_yr":
            for i, (v, se) in enumerate(zip(vals, ses)):
                ax_c.text(xp[i], v + se + 0.28, f"{v:.2f}", fontsize=8.5, ha="center", va="bottom",
                          color=C_SLATE, fontweight="bold")
        elif ck == "Turnover_yr":
            for i, (v, se) in enumerate(zip(vals, ses)):
                ax_c.text(xp[i], v + se + 0.28, f"{v:.1f}", fontsize=8.5, ha="center", va="bottom",
                          color="#1F2937", fontweight="bold")

    # Visual callout banner directly linking Amazonia net (0.76) vs turnover (10.1)
    am_net = exact_c["amazon"]["Net_yr"]
    am_turn = exact_c["amazon"]["Turnover_yr"]
    ax_c.annotate("", xy=(1.0 + 0.5 * bw, am_turn - 0.1), xytext=(1.0 + 0.5 * bw, am_net + 1.55),
                  arrowprops=dict(arrowstyle="<->", color=C_TERRA, lw=1.1), zorder=5)
    ax_c.text(1.0, 12.8, "Amazonia: >92% of turnover hidden from net stock change", fontsize=8.5,
              ha="center", va="bottom", color=C_TERRA, fontweight="bold")

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in grps], linespacing=1.28)
    ax_c.set_xlim(-0.55, 2.55)
    ax_c.set_ylim(0.0, 18.2)
    ax_c.set_ylabel("Biomass flux (Mg ha$^{-1}$ yr$^{-1}$)")
    ax_c.set_title("Pantropical intact-forest gross turnover versus net balance (post-2000)", pad=8)
    style_axes(ax_c, grid_axis="y")
    ax_c.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.02),
                columnspacing=1.2, handlelength=1.2, handletextpad=0.35, labelspacing=0.30, fontsize=8.5)

    add_panel_tag(fig, ax_a, "a", dx=-0.09, dy=0.018)
    add_panel_tag(fig, ax_b, "b", dx=-0.165, dy=0.018)
    add_panel_tag(fig, ax_c, "c", dx=-0.09, dy=0.022)
    save_pair(fig, "Fig6_elevated_B")


# ==============================================================================
# ELEVATED EXTENDED DATA FIG. 1: Observability Floors + Δt Window CI Ribbons
# ==============================================================================
def build_elevated_ed1(ci):
    lad = rd("phase1b_calibration_and_lagkernel/results/phase1b_474k_scale_ladder.csv")
    cs0 = rd("results/cohortA_cross_scale_convergence.csv")
    dy = rd("phase1_coupled_flux_prototype/results/phase1_dy_window_stratification.csv")
    nb = rd("results/cohortB_neon418_trajectory_metrics.csv")
    ls = rd("results/cohortC_laselva_20yr_climate_metrics.csv")

    scales = ["plot", "0.1deg", "0.5deg", "1.0deg"]
    ladder = {tgt: [float(lad[(lad["scale"] == sc) & (lad["target"] == tgt)]["r2"].iloc[0]) for sc in scales]
              for tgt in ["P_yr", "Net_yr", "M_yr"]}
    ref_scales = ["plot", "0.1deg", "0.5deg"]
    b1_r2 = [float(cs0[(cs0["scale"] == sc) & (cs0["arm"] == "B1") & (cs0["target"] == "Net_yr")]["r2"].iloc[0]) for sc in ref_scales]
    b4_r2 = [float(cs0[(cs0["scale"] == sc) & (cs0["arm"] == "B4_ground_oracle") & (cs0["target"] == "Net_yr")]["r2"].iloc[0]) for sc in ref_scales]

    neon_sat = float(nb[(nb["arm"] == "B3_hurdle") & (nb["support"] == "all_available") & (nb["level"] == "plot") & (nb["target"] == "Net_yr")]["r2"].iloc[0])
    neon_als = float(nb[(nb["arm"] == "ALS_1m_causal_observed_pairs") & (nb["support"] == "common_timely_ALS_pairs") & (nb["level"] == "plot") & (nb["target"] == "Net_yr")]["r2"].iloc[0])
    laselva = float(ls[(ls["record_type"] == "metrics") & (ls["level"] == "station") & (ls["model"] == "ERA5_event_MODIS")]["r2"].iloc[0])

    bins = ["<3yr", "3-5yr", "5-10yr", ">10yr"]
    dy_n = [int(dy[(dy["dY_bin"] == b) & (dy["arm"] == "P4_FluxFusion_ValOpt") & (dy["target"] == "Net_yr")]["n"].iloc[0]) for b in bins]

    fig = plt.figure(figsize=(W_IN, 108.0 / 25.4))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.34, 1.0],
                           left=0.115, right=0.97, top=0.875, bottom=0.20, wspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel a: Unified Fig. 5 palette (no clashing yellow!), crisp reference horizons
    x_ls, x_ne = 0.0, 1.45
    x_div = 2.15
    x_lad = np.array([2.80, 3.80, 4.80, 5.80])
    x_ref = np.array([2.80, 3.80, 4.80])

    ax_a.axvspan(-0.65, x_div, color=C_BG_BLUSH, zorder=0)
    ax_a.axhline(0.0, color="#475569", linestyle="--", linewidth=0.8, zorder=1)
    ax_a.axvline(x_div, color=C_TERRA, linestyle=":", linewidth=0.95, alpha=0.75, zorder=1)

    ax_a.scatter([x_ls], [laselva], color=C_TERRA, marker="v", s=50, zorder=4)
    ax_a.scatter([x_ne], [neon_sat], color=C_TERRA, marker="o", s=46, facecolors="#FFFFFF", linewidths=1.45, zorder=4)
    ax_a.scatter([x_ne], [neon_als], color=C_TEAL, marker="o", s=50, edgecolors="#FFFFFF", linewidths=0.6, zorder=5)
    ax_a.annotate("", xy=(x_ne, neon_als - 0.03), xytext=(x_ne, neon_sat + 0.03),
                  arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.35), zorder=3)
    ax_a.text(x_ne, neon_als + 0.055, "1-m ALS\n(+0.23)", fontsize=8.5, ha="center", va="bottom",
              color=C_TEAL, fontweight="bold", linespacing=1.38)
    ax_a.text(0.72, 0.85, "Observability\nfloors", fontsize=8.5, ha="center", va="top",
              color=C_TERRA, fontweight="bold", linespacing=1.44)

    # Translucent CI envelopes for baseline ladder anchored to empirical block-bootstrap SEs
    p_se = np.array([ci["fig3_ladder"][sc]["P_yr"]["se"] for sc in ["Plot (~0.1 ha)", "0.1° (~100 km²)", "0.5° (~2,500 km²)", "1.0° (~10,000 km²)"]])
    n_se = np.array([ci["fig3_ladder"][sc]["Net_yr"]["se"] for sc in ["Plot (~0.1 ha)", "0.1° (~100 km²)", "0.5° (~2,500 km²)", "1.0° (~10,000 km²)"]])
    m_se = np.array([ci["fig3_ladder"][sc]["M_yr"]["se"] for sc in ["Plot (~0.1 ha)", "0.1° (~100 km²)", "0.5° (~2,500 km²)", "1.0° (~10,000 km²)"]])
    ax_a.fill_between(x_lad, np.array(ladder["P_yr"]) - p_se, np.array(ladder["P_yr"]) + p_se, color=C_TEAL, alpha=0.14, zorder=2)
    ax_a.fill_between(x_lad, np.array(ladder["Net_yr"]) - n_se, np.array(ladder["Net_yr"]) + n_se, color=C_SLATE, alpha=0.14, zorder=2)
    ax_a.fill_between(x_lad, np.array(ladder["M_yr"]) - m_se, np.array(ladder["M_yr"]) + m_se, color="#B56A48", alpha=0.14, zorder=2)

    ax_a.plot(x_lad, ladder["P_yr"], color=C_TEAL, marker="o", markersize=5.4, linewidth=2.0, label="Gross gain (P)", zorder=4)
    ax_a.plot(x_lad, ladder["Net_yr"], color=C_SLATE, marker="s", markersize=5.0, linewidth=1.8, label="Net balance", zorder=4)
    ax_a.plot(x_lad, ladder["M_yr"], color="#B56A48", marker="D", markersize=4.6, linewidth=1.55, label="Mortality (M)", zorder=3)
    ax_a.plot(x_ref, b1_r2, color=C_TERRA, linestyle="--", marker="X", markersize=5.2, linewidth=1.35, label="Stock diff.", zorder=3)
    ax_a.plot(x_ref, b4_r2, color="#111111", linestyle=":", marker="^", markersize=4.6,
              markerfacecolor="#FFFFFF", markeredgewidth=1.1, linewidth=1.2, label="Ground ref.", zorder=4)

    ax_a.set_xticks([x_ls, x_ne, 2.80, 3.80, 4.80, 5.80])
    ax_a.set_xticklabels(["La Selva\n1-yr", "NEON\n0.04 ha", "Plot", "0.1°", "0.5°", "1.0°"], linespacing=1.28)
    ax_a.set_xlim(-0.65, 6.25)
    ax_a.set_ylim(-0.56, 0.92)
    ax_a.set_ylabel("Out-of-sample R$^2$ (±1 SE)")
    ax_a.set_title("Fine-scale floors & 4-tier ladder", pad=8)
    style_axes(ax_a, grid_axis="y")
    ax_a.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.01),
                fontsize=8.5, columnspacing=0.70, handlelength=1.35, labelspacing=0.30)

    # Panel b: Remeasurement window (Δt) WITH exact 2° block-bootstrap ±1 SE translucent ribbons!
    xb = np.arange(4)
    ax_b.axvspan(1.55, 2.45, color=C_BG_TEAL, alpha=0.9, zorder=0)
    ax_b.axvspan(-0.44, 0.45, color=C_BG_BLUSH, zorder=0)
    ax_b.axhline(0.0, color="#475569", linestyle="--", linewidth=0.8, zorder=1)

    b_cfg = [
        ("Coupled ensemble", "P4_FluxFusion_ValOpt", "P4", C_TEAL, "-", "o", 2.0),
        ("16-yr causal TCN", "P3_FluxSeqNet_CoordFree", "P3", C_SLATE, "--", "^", 1.4),
        ("Direct net flux", "B2_Stage0", "B2", C_GRAY, "-.", "s", 1.3),
        ("Uncoupled gain–loss", "B3_Poisson_Stage0", "B3", C_TERRA, ":", "D", 1.35),
    ]
    for lab, arm_csv, ci_k, col, ls, m, lw in b_cfg:
        ys = np.array([float(dy[(dy["dY_bin"] == b) & (dy["arm"] == arm_csv) & (dy["target"] == "Net_yr")]["r2"].iloc[0]) for b in bins])
        ses = np.array([float(ci["ed1_dy"][b][ci_k]["se"]) for b in bins])
        ax_b.fill_between(xb, np.maximum(-0.34, ys - ses), np.minimum(0.74, ys + ses), color=col, alpha=0.14, zorder=2)
        ax_b.plot(xb, ys, color=col, linestyle=ls, marker=m, markersize=5.4 if ci_k == "P4" else 4.5,
                  linewidth=lw, label=lab, zorder=4 if ci_k == "P4" else 3)

    ax_b.text(2.0, 0.635, "Peak 0.57", fontsize=8.5, fontweight="bold", ha="center", va="bottom", color=C_TEAL)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"<3 yr\n({dy_n[0]})", f"3–5 yr\n({dy_n[1]:,})",
                          f"5–10 yr\n({dy_n[2]:,})", f">10 yr\n({dy_n[3]})"], linespacing=1.28)
    ax_b.set_xlim(-0.44, 3.44)
    ax_b.set_ylim(-0.34, 0.74)
    ax_b.set_ylabel("Net flux R$^2$ (±1 SE)")
    ax_b.set_title("Remeasurement window (Δt)", pad=8)
    style_axes(ax_b, grid_axis="y")
    ax_b.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.01),
                fontsize=8.5, handlelength=1.4, labelspacing=0.30)

    add_panel_tag(fig, ax_a, "a", dx=-0.095, dy=0.024)
    add_panel_tag(fig, ax_b, "b", dx=-0.085, dy=0.024)
    save_pair(fig, "ED_Fig1_elevated_B")


def main():
    setup_rc()
    ci = json.load(open(os.path.join(RES_P2, "figure_elevation_ci_pack.json"), encoding="utf-8"))
    build_elevated_fig2(ci)
    build_elevated_fig3(ci)
    build_elevated_fig4()
    build_elevated_fig6(ci)
    build_elevated_ed1(ci)
    print("Generated all 5 Fig.5-caliber elevated pure-vector figures cleanly.")


if __name__ == "__main__":
    main()
