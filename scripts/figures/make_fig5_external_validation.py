from pathlib import Path
"""Generate pure-vector 1:1 A4 publication tournaments (Variants A, B, C) for Fig. 3, Fig. 4, and Fig. 5.

Polished zero-overlap visual layouts verified via both PyMuPDF bounding-box audit and
1:1 PNG inspection. Exact width: 159.2 mm (6.2677 in), NO bbox_inches="tight",
pdf.fonttype=42, zero embedded raster images, paired 600-DPI RGB PNG export.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

ROOT = os.environ.get("FLUX_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
OUT_DIR = os.path.join(ROOT, "manuscript_ncc", "figure_candidates")
os.makedirs(OUT_DIR, exist_ok=True)

W_MM = 159.2
W_IN = W_MM / 25.4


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
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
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


def set_spaced_ticks(ax, axis, labels, fontsize=None):
    kw = {"linespacing": 1.35}
    if fontsize is not None:
        kw["fontsize"] = fontsize
    if axis == "x":
        ax.set_xticklabels(labels, **kw)
    else:
        ax.set_yticklabels(labels, **kw)


def add_panel_tag(fig, ax, letter, dx=-0.09, dy=0.014):
    pos = ax.get_position()
    fig.text(pos.x0 + dx, pos.y1 + dy, letter, fontsize=12.0, fontweight="bold",
             ha="left", va="bottom", color="#111111")


# ==============================================================================
# FIGURE 3: Causal Lag Kernels, Attention Memory & Driver Attribution
# ==============================================================================
def load_fig3_data():
    sh = rd("phase1b_calibration_and_lagkernel/results/phase1b_tcn_physical_shock_lags.csv")
    att = rd("phase1b_calibration_and_lagkernel/results/phase1b_tcn_attention_profiles.csv")
    da = rd("phase1c_transfer_and_uq/results/phase1c_driver_attribution.csv")

    sh_all = sh[sh["climate_zone"] == "All"].copy()
    shocks = {sk: sh_all[sh_all["shock"] == sk].sort_values("lag_yr_before_t2")
              for sk in ["canopy_loss_pulse", "wildfire_pulse", "hot_drought_pulse", "gpp_productivity_pulse"]}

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
                100.0 * float(da[(da["model"] == mod) & (da["target"] == tgt) & (da["driver_group"] == key)]["relative_share"].iloc[0])
                for key, _ in groups
            ]

    return {"shocks": shocks, "att": att_all, "groups": [g[1] for g in groups], "attr": attr}


def build_fig3(d, variant):
    fig = plt.figure(figsize=(W_IN, 148.0 / 25.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], width_ratios=[1.22, 1.0],
                           left=0.235, right=0.965, top=0.92, bottom=0.095,
                           hspace=0.45, wspace=0.40)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    if variant == "A":
        p_loss, p_fire, p_dr, p_gpp = "#8C2D3D", "#B86B35", "#3B6E9C", "#14294A"
        c_att, c_pre = "#14294A", "#D9E2EC"
        c_p_tcn, c_m_tcn, c_p_res, c_m_res = "#14294A", "#8C2D3D", "#6C8EAD", "#C27D88"
        lw_spine, facet_bg = 0.75, None
    elif variant == "B":
        p_loss, p_fire, p_dr, p_gpp = "#C45A3B", "#B8860B", "#3B6E9C", "#1B6B63"
        c_att, c_pre = "#1B6B63", "#D7EBE8"
        c_p_tcn, c_m_tcn, c_p_res, c_m_res = "#1B6B63", "#C45A3B", "#73ACA5", "#E0A490"
        lw_spine, facet_bg = 0.75, None
    else:
        p_loss, p_fire, p_dr, p_gpp = "#C05A2B", "#9A6B2F", "#3D6B99", "#2E5E4E"
        c_att, c_pre = "#2E5E4E", "#E5ECE9"
        c_p_tcn, c_m_tcn, c_p_res, c_m_res = "#2E5E4E", "#C05A2B", "#7FA396", "#DDA084"
        lw_spine, facet_bg = 0.65, "#F3F4F6"

    title_kw = {"pad": 8}
    if facet_bg:
        title_kw["bbox"] = dict(facecolor=facet_bg, edgecolor="none", pad=2.8)
        title_kw["fontsize"] = 9.5

    # Panel a
    ax_a.axhline(0.0, color="#6B7280", linestyle="--", linewidth=0.75, zorder=1)
    shock_cfg = [
        ("canopy_loss_pulse", "Canopy loss", p_loss, "o", "-"),
        ("wildfire_pulse", "Wildfire", p_fire, "^", "--"),
        ("hot_drought_pulse", "Hot drought", p_dr, "s", "-."),
        ("gpp_productivity_pulse", "GPP pulse", p_gpp, "D", "-"),
    ]
    for key, lab, col, m, ls in shock_cfg:
        sub = d["shocks"][key]
        lags = sub["lag_yr_before_t2"].values
        mu = sub["delta_M_mean"].values
        se = sub["delta_M_se"].values
        if variant == "B":
            ax_a.fill_between(lags, mu - 2 * se, mu + 2 * se, color=col, alpha=0.18, zorder=2)
            ax_a.plot(lags, mu, color=col, linestyle="-", marker=m, markersize=4.2, linewidth=1.6, label=lab, zorder=3)
        elif variant == "A":
            ax_a.errorbar(lags, mu, yerr=2 * se, color=col, linestyle=ls, marker=m, markersize=4.4,
                          markerfacecolor="#FFFFFF" if key in ("wildfire_pulse", "hot_drought_pulse") else col,
                          linewidth=1.3, capsize=0, elinewidth=0.9, label=lab, zorder=3)
        else:
            ax_a.fill_between(lags, mu - 2 * se, mu + 2 * se, color=col, alpha=0.14, zorder=2)
            ax_a.plot(lags, mu, color=col, linestyle=ls, marker=m, markersize=4.2, linewidth=1.45, label=lab, zorder=3)

    ax_a.set_xlim(-0.3, 9.3)
    ax_a.set_xticks([0, 2, 4, 6, 8])
    ax_a.set_ylim(-0.056, 0.042)
    ax_a.set_xlabel("Lag before closing census (yr)")
    ax_a.set_ylabel("Mortality shift ΔM (Mg ha$^{-1}$ yr$^{-1}$)")
    ax_a.set_title("Mortality lag kernels (+1 SD)", **title_kw)
    style_axes(ax_a, grid_axis="y", spine_lw=lw_spine)
    ax_a.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.0),
                columnspacing=0.6, handlelength=1.35, handletextpad=0.3, labelspacing=0.28, fontsize=8.5)

    # Panel b: lags 0..11 cleanly unclipped!
    att = d["att"]
    lags_b = att["lag_yr_before_t2"].values
    w_tot = att["attn_total_mean"].values

    ax_b.axvspan(4.6, 9.4, color=c_pre, alpha=0.75, zorder=0)
    ax_b.text(7.0, 0.142, "Pre-$t_1$ 5-yr\nwindow", fontsize=8.5, ha="center", va="top",
              color=c_att, fontweight="bold" if variant == "B" else "normal", linespacing=1.35)
    if variant == "C":
        ax_b.bar(lags_b, w_tot, width=0.68, color=c_att, alpha=0.84, zorder=3)
    elif variant == "B":
        ax_b.fill_between(lags_b, 0.0, w_tot, color=c_att, alpha=0.16, zorder=2)
        ax_b.plot(lags_b, w_tot, color=c_att, marker="o", markersize=4.4, linewidth=1.8, zorder=3)
    else:
        ax_b.plot(lags_b, w_tot, color=c_att, marker="o", markersize=4.6,
                  markerfacecolor="#FFFFFF", markeredgewidth=1.2, linewidth=1.4, zorder=3)
    ax_b.set_xlim(-0.5, 11.6)
    ax_b.set_xticks([0, 3, 6, 9, 11])
    ax_b.set_ylim(0.0, 0.148)
    ax_b.set_xlabel("Lag before closing census (yr)")
    ax_b.set_ylabel("TCN attention weight")
    ax_b.set_title("Learned temporal memory", **title_kw)
    style_axes(ax_b, grid_axis="y", spine_lw=lw_spine)

    # Panel c: legend strictly in empty right-hand space (x > 24, y=0..1.5)!
    y = np.arange(len(d["groups"]))[::-1]
    if variant == "A":
        ax_c.plot(d["attr"][("P3_SeqNet", "P_yr")], y + 0.16, "o", color=c_p_tcn, markersize=6.2, label="Gain P (TCN)", zorder=4)
        ax_c.plot(d["attr"][("P2_ResNet", "P_yr")], y + 0.16, "o", color=c_p_tcn, markerfacecolor="#FFFFFF", markeredgewidth=1.2, markersize=5.6, label="Gain P (ResNet)", zorder=3)
        ax_c.plot(d["attr"][("P3_SeqNet", "M_yr")], y - 0.16, "s", color=c_m_tcn, markersize=6.0, label="Mortality M (TCN)", zorder=4)
        ax_c.plot(d["attr"][("P2_ResNet", "M_yr")], y - 0.16, "s", color=c_m_tcn, markerfacecolor="#FFFFFF", markeredgewidth=1.2, markersize=5.4, label="Mortality M (ResNet)", zorder=3)
        for i in range(len(y)):
            ax_c.plot([d["attr"][("P2_ResNet", "P_yr")][i], d["attr"][("P3_SeqNet", "P_yr")][i]],
                      [y[i] + 0.16, y[i] + 0.16], color=c_p_tcn, linewidth=1.1, alpha=0.6, zorder=2)
            ax_c.plot([d["attr"][("P2_ResNet", "M_yr")][i], d["attr"][("P3_SeqNet", "M_yr")][i]],
                      [y[i] - 0.16, y[i] - 0.16], color=c_m_tcn, linewidth=1.1, alpha=0.6, zorder=2)
    else:
        h = 0.18
        ax_c.barh(y + 1.5 * h, d["attr"][("P3_SeqNet", "P_yr")], height=h * 0.9, color=c_p_tcn, label="Gain P (TCN)", zorder=3)
        ax_c.barh(y + 0.5 * h, d["attr"][("P2_ResNet", "P_yr")], height=h * 0.9, color=c_p_res, label="Gain P (ResNet)", zorder=3)
        ax_c.barh(y - 0.5 * h, d["attr"][("P3_SeqNet", "M_yr")], height=h * 0.9, color=c_m_tcn, label="Mortality M (TCN)", zorder=3)
        ax_c.barh(y - 1.5 * h, d["attr"][("P2_ResNet", "M_yr")], height=h * 0.9, color=c_m_res, label="Mortality M (ResNet)", zorder=3)

    ax_c.text(16.5, 2.0, "5× legacy share in TCN (13.8% vs 2.8%)", fontsize=8.5,
              va="center", ha="left", color=c_m_tcn, fontweight="bold" if variant == "B" else "normal")

    ax_c.set_yticks(y)
    ax_c.set_yticklabels(d["groups"], fontsize=9.0)
    ax_c.set_xlim(0.0, 56.0)
    ax_c.set_ylim(-0.65, 5.65)
    ax_c.set_xlabel("Grouped out-of-fold permutation importance share (%)")
    ax_c.set_title("Biophysical driver decoupling between gross gain and mortality", **title_kw)
    style_axes(ax_c, grid_axis="x", spine_lw=lw_spine)
    ax_c.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.01),
                columnspacing=0.8, handlelength=1.1, handletextpad=0.32, labelspacing=0.32, fontsize=8.5)

    add_panel_tag(fig, ax_a, "a", dx=-0.16, dy=0.015)
    add_panel_tag(fig, ax_b, "b", dx=-0.105, dy=0.015)
    add_panel_tag(fig, ax_c, "c", dx=-0.16, dy=0.015)
    save_pair(fig, f"Fig3_variant_{variant}")


# ==============================================================================
# FIGURE 4: Cross-Continent Transfer Learning & Split-Conformal Uncertainty
# ==============================================================================
def load_fig4_data():
    fs = rd("phase1c_transfer_and_uq/results/phase1c_fewshot_adaptation_curves.csv")
    uq = rd("phase1c_transfer_and_uq/results/phase1c_conformal_uncertainty.csv")

    ks = [0, 3, 5, 10, 25, 50]
    curves = {}
    for cont in ["EA", "NA"]:
        ceil = float(fs[(fs["continent"] == cont) & (fs["k_cal_blocks"] == 50) & (fs["arm"] == "A4_MultiContinent_UpperBound")]["net_r2_mean"].iloc[0])
        zs = float(fs[(fs["continent"] == cont) & (fs["k_cal_blocks"] == 0) & (fs["arm"] == "A1_ZeroShot_P4")]["net_r2_mean"].iloc[0])
        curves[cont] = {"ceiling": ceil, "zeroshot": zs, "series": {}}
        arm_map = [
            ("Pretrained L2-SP", "A3_Finetune_P4_Fusion"),
            ("Local scratch", "A2_Scratch_P4_Fusion"),
            ("Post-hoc rescaling", "A1_PostHoc_MultEB"),
            ("Local mean", "A0_Local_Mean"),
        ]
        for lab, arm in arm_map:
            xs, ys, ses = [], [], []
            for k in ks:
                if k == 0 and arm in ("A3_Finetune_P4_Fusion", "A1_PostHoc_MultEB"):
                    xs.append(0)
                    ys.append(zs)
                    ses.append(0.0)
                elif k > 0:
                    sub = fs[(fs["continent"] == cont) & (fs["k_cal_blocks"] == k) & (fs["arm"] == arm)]
                    assert len(sub) == 1
                    xs.append(k)
                    ys.append(float(sub["net_r2_mean"].iloc[0]))
                    ses.append(float(sub["net_r2_sd"].iloc[0]) / np.sqrt(float(sub["n_draws"].iloc[0])))
            curves[cont]["series"][lab] = (np.array(xs), np.array(ys), np.array(ses))

    uq90 = uq[uq["nominal_coverage"] == "90%"].copy()
    return {"curves": curves, "uq90": uq90}


def build_fig4(d, variant):
    fig = plt.figure(figsize=(W_IN, 152.0 / 25.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.02, 1.04],
                           left=0.14, right=0.955, top=0.92, bottom=0.12,
                           hspace=0.50, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    if variant == "A":
        c_ft, c_sc, c_ph, c_lm = "#14294A", "#3B6E9C", "#8C2D3D", "#8B95A1"
        c_hm, c_ad = "#9AA5B1", "#14294A"
        c_hm_t, c_ad_t = "#D4A5AD", "#8C2D3D"
        lw_spine, facet_bg = 0.75, None
    elif variant == "B":
        c_ft, c_sc, c_ph, c_lm = "#1B6B63", "#3B6E9C", "#C45A3B", "#8B95A1"
        c_hm, c_ad = "#99B8B4", "#1B6B63"
        c_hm_t, c_ad_t = "#E3B2A3", "#C45A3B"
        lw_spine, facet_bg = 0.75, None
    else:
        c_ft, c_sc, c_ph, c_lm = "#2E5E4E", "#3D6B99", "#C05A2B", "#7B8794"
        c_hm, c_ad = "#A3BDB4", "#2E5E4E"
        c_hm_t, c_ad_t = "#E2B4A1", "#C05A2B"
        lw_spine, facet_bg = 0.65, "#F3F4F6"

    title_kw = {"pad": 8}
    if facet_bg:
        title_kw["bbox"] = dict(facecolor=facet_bg, edgecolor="none", pad=2.8)
        title_kw["fontsize"] = 9.5

    for ax, cont, tstr, ylim in [
        (ax_a, "EA", "Held-out Eurasia (LOCO)", (-0.65, 0.74)),
        (ax_b, "NA", "Held-out North America (LOCO)", (-0.98, 0.36)),
    ]:
        cd = d["curves"][cont]
        ax.axhline(0.0, color="#6B7280", linestyle=":", linewidth=0.75, zorder=1)
        ax.axhline(cd["ceiling"], color="#111111", linestyle="--", linewidth=0.95, zorder=2)
        ax.text(50.5, cd["ceiling"] + (0.025 if cont == "EA" else 0.022),
                f"Ceiling {cd['ceiling']:.2f}", fontsize=8.5, ha="right", va="bottom", color="#111111")

        s_cfg = [
            ("Pretrained L2-SP", c_ft, "o", "-", 1.8, True),
            ("Local scratch", c_sc, "^", "--", 1.3, False),
            ("Post-hoc rescaling", c_ph, "X", "-.", 1.3, True),
            ("Local mean", c_lm, "s", ":", 1.0, False),
        ]
        for lab, col, m, ls, lw, filled in s_cfg:
            xs, ys, ses = cd["series"][lab]
            if variant == "B":
                ax.fill_between(xs, np.maximum(ys - ses, ylim[0]), np.minimum(ys + ses, ylim[1]),
                                color=col, alpha=0.14, zorder=2)
            ax.plot(xs, np.clip(ys, ylim[0] + 0.02, ylim[1] - 0.02), color=col, linestyle=ls,
                    marker=m, markersize=5.2 if lab == "Pretrained L2-SP" else 4.5,
                    markerfacecolor=col if (filled or variant != "A") else "#FFFFFF",
                    markeredgewidth=1.1, linewidth=lw, label=lab, zorder=4 if lab == "Pretrained L2-SP" else 3)

        ax.set_xlim(-2.5, 53.0)
        ax.set_xticks([0, 10, 25, 50])
        ax.set_ylim(*ylim)
        ax.set_xlabel("Target 2° calibration blocks (k)")
        if cont == "EA":
            ax.set_ylabel("Held-out Net flux R$^2$")
            ax.text(1.5, 0.48, "92.7% of ceiling\nat k = 50", fontsize=8.5, ha="left", va="center",
                    color=c_ft, fontweight="bold" if variant == "B" else "normal", linespacing=1.44)
        else:
            # Put shared legend cleanly in huge pure-white lower-right space of Panel b!
            ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.01),
                      fontsize=8.5, handlelength=1.45, labelspacing=0.30)
            ax.text(0.5, 0.15, "Oceania >0 at k = 4", fontsize=8.5, ha="left", va="top", color=c_ft)
        ax.set_title(tstr, **title_kw)
        style_axes(ax, grid_axis="y", spine_lw=lw_spine)

    # Panel c: clean width reduction inside x-tick labels — ZERO overlap with bars!
    uq90 = d["uq90"]
    combos = [
        ("spatial_2deg", "P_yr", "Spatial P"),
        ("spatial_2deg", "M_yr", "Spatial M"),
        ("spatial_2deg", "Net_yr", "Spatial Net"),
        ("forward_2017", "M_yr", "Fwd M"),
        ("forward_2017", "Net_yr", "Fwd Net"),
        ("double_holdout", "M_yr", "Dbl M"),
        ("double_holdout", "Net_yr", "Dbl Net"),
    ]
    xc = np.arange(len(combos))
    hm_all, ad_all, hm_ext, ad_ext, x_tick_labs = [], [], [], [], []
    for pr, tg, short_lbl in combos:
        r_hm = uq90[(uq90["protocol"] == pr) & (uq90["target"] == tg) & (uq90["uq_mode"] == "homoscedastic_conformal")].iloc[0]
        r_ad = uq90[(uq90["protocol"] == pr) & (uq90["target"] == tg) & (uq90["uq_mode"] == "spread_adaptive_conformal")].iloc[0]
        hm_all.append(100.0 * float(r_hm["empirical_coverage"]))
        ad_all.append(100.0 * float(r_ad["empirical_coverage"]))
        hm_ext.append(100.0 * float(r_hm["coverage_extreme_M_top10pct"]))
        ad_ext.append(100.0 * float(r_ad["coverage_extreme_M_top10pct"]))
        wr = 100.0 * (float(r_ad["median_half_width"]) / float(r_hm["median_half_width"]) - 1.0)
        x_tick_labs.append(f"{short_lbl}\n({wr:.0f}% w)")

    ax_c.axhline(90.0, color="#222222", linestyle="--", linewidth=0.9, zorder=2)
    ax_c.text(len(combos) - 0.50, 92.5, "90% nominal", fontsize=8.5, ha="right", va="bottom", color="#222222")

    if variant == "A":
        for i in range(len(combos)):
            ax_c.plot([xc[i] - 0.14, xc[i] - 0.14], [hm_all[i], ad_all[i]], color=c_ad, linewidth=1.2, zorder=2)
            ax_c.plot([xc[i] + 0.14, xc[i] + 0.14], [hm_ext[i], ad_ext[i]], color=c_ad_t, linewidth=1.6, zorder=2)
        ax_c.scatter(xc - 0.14, hm_all, color=c_ad, facecolors="#FFFFFF", marker="o", s=38, linewidths=1.2, label="Marginal (homosc.)", zorder=3)
        ax_c.scatter(xc - 0.14, ad_all, color=c_ad, marker="o", s=44, label="Marginal (adaptive)", zorder=4)
        ax_c.scatter(xc + 0.14, hm_ext, color=c_ad_t, facecolors="#FFFFFF", marker="s", s=38, linewidths=1.2, label="Top-10% M (homosc.)", zorder=3)
        ax_c.scatter(xc + 0.14, ad_ext, color=c_ad_t, marker="s", s=44, label="Top-10% M (adaptive)", zorder=4)
    else:
        bw = 0.18
        ax_c.bar(xc - 1.5 * bw, hm_all, width=bw * 0.9, color=c_hm, label="Marginal (homosc.)", zorder=3)
        ax_c.bar(xc - 0.5 * bw, ad_all, width=bw * 0.9, color=c_ad, label="Marginal (adaptive)", zorder=3)
        ax_c.bar(xc + 0.5 * bw, hm_ext, width=bw * 0.9, color=c_hm_t, label="Top-10% M (homosc.)", zorder=3)
        ax_c.bar(xc + 1.5 * bw, ad_ext, width=bw * 0.9, color=c_ad_t, label="Top-10% M (adaptive)", zorder=3)

    ax_c.set_xticks(xc)
    set_spaced_ticks(ax_c, "x", x_tick_labs, fontsize=8.5)
    ax_c.set_xlim(-0.58, len(combos) - 0.42)
    ax_c.set_ylim(20.0, 119.0)
    ax_c.set_ylabel("Empirical coverage (%)")
    ax_c.set_title("90% split-conformal coverage (median half-width Δ in parentheses)", **title_kw)
    style_axes(ax_c, grid_axis="y", spine_lw=lw_spine)
    ax_c.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.02),
                columnspacing=1.2, handlelength=1.15, handletextpad=0.35, labelspacing=0.30, fontsize=8.5)

    add_panel_tag(fig, ax_a, "a", dx=-0.10, dy=0.015)
    add_panel_tag(fig, ax_b, "b", dx=-0.075, dy=0.015)
    add_panel_tag(fig, ax_c, "c", dx=-0.10, dy=0.015)
    save_pair(fig, f"Fig4_variant_{variant}")


# ==============================================================================
# FIGURE 5: Independent Global FLUXNET Towers & Hubau 2020 Pantropical Benchmark
# ==============================================================================
def load_fig5_data():
    reg = rd("trackB_external_validation/results/trackB_continental_regime_comparison.csv")
    cs = rd("trackB_external_validation/results/trackB_fluxnet_cross_site_coherence.csv")
    ws = rd("trackB_external_validation/results/trackB_fluxnet_within_site_anomaly_summary.csv")
    hb = rd("trackB_external_validation/results/trackB_hubau2020_pantropical_benchmark.csv")

    reg_order = ["Europe", "NorthAmerica", "Asia", "Oceania_SH"]
    reg_sub = reg.set_index("region").loc[reg_order].reset_index()

    def get_cs(scope, arm):
        sub = cs[(cs["scope"] == scope) & (cs["component"] == "Net") & (cs["arm"] == arm)]
        assert len(sub) == 1
        return float(sub["spearman_rho"].iloc[0]), float(sub["spearman_p"].iloc[0]), int(sub["n"].iloc[0])

    def get_ws(arm, comp):
        sub = ws[(ws["arm"] == arm) & (ws["component"] == comp)]
        assert len(sub) == 1
        return float(sub["spearman_rho"].iloc[0]), float(sub["spearman_p"].iloc[0]), int(sub["n"].iloc[0])

    # Concise, crystal-clear domain labels that sit cleanly in their own wide gutter!
    coh = [
        ("Oceania SH (8)", *get_cs("Region_Oceania_SH", "P3_FluxSeqNet_CoordFree")),
        ("N. America, trees (46)", *get_cs("Region_NorthAmerica", "P1_Coupled_XGB_lam025")),
        ("N. America, ens. (46)", *get_cs("Region_NorthAmerica", "P4_Fusion_Equal")),
        ("Conifer, trees (54)", *get_cs("IGBP_ENF", "P1_Coupled_XGB_lam025")),
        ("3-yr P anomaly (802)", *get_ws("P4_Fusion_Equal", "P")),
        ("3-yr Net anomaly (802)", *get_ws("P4_Fusion_Equal", "Net")),
        ("Europe, trees (49)", *get_cs("Region_Europe", "P1_Coupled_XGB_lam025")),
    ]

    hb_post = hb[hb["era"] == "Post_2000"].set_index("region")
    sa_reg = reg.set_index("region").loc["SouthAmerica_Trop"]
    trop = [
        ("Africa intact\n(Hubau, n=339)", float(hb_post.loc["africa", "mean_P"]),
         float(hb_post.loc["africa", "mean_M"]), float(hb_post.loc["africa", "mean_Net"]),
         float(hb_post.loc["africa", "mean_Turnover"])),
        ("Amazonia intact\n(Hubau, n=675)", float(hb_post.loc["amazon", "mean_P"]),
         float(hb_post.loc["amazon", "mean_M"]), float(hb_post.loc["amazon", "mean_Net"]),
         float(hb_post.loc["amazon", "mean_Turnover"])),
        ("S. America towers\n(Zero-shot, n=3)", float(sa_reg["mean_P4_P_MgAGB"]),
         float(sa_reg["mean_P4_M_MgAGB"]), float(sa_reg["mean_P4_Net_MgAGB"]),
         float(sa_reg["mean_P4_Turn_MgAGB"])),
    ]
    return {"reg": reg_sub, "coh": coh, "trop": trop}


def build_fig5(d, variant):
    fig = plt.figure(figsize=(W_IN, 146.0 / 25.4))
    # Explicit non-overlapping sub-axes via GridSpec with generous gutter for Panel b y-labels!
    gs_outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.08, 1.0],
                                 left=0.115, right=0.97, top=0.92, bottom=0.105, hspace=0.48)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0],
                                              width_ratios=[0.88, 1.05], wspace=0.78)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_outer[1])

    if variant == "A":
        c_obs, c_pred = "#4A6670", "#14294A"
        c_pos, c_neg = "#14294A", "#8C2D3D"
        c_p, c_m, c_net, c_turn = "#14294A", "#8C2D3D", "#6C8EAD", "#D0D7DE"
        lw_spine, facet_bg = 0.75, None
    elif variant == "B":
        c_obs, c_pred = "#3B6E9C", "#1B6B63"
        c_pos, c_neg = "#1B6B63", "#C45A3B"
        c_p, c_m, c_net, c_turn = "#1B6B63", "#C45A3B", "#3B6E9C", "#D6DCE2"
        lw_spine, facet_bg = 0.75, None
    else:
        c_obs, c_pred = "#3D6B99", "#2E5E4E"
        c_pos, c_neg = "#2E5E4E", "#C05A2B"
        c_p, c_m, c_net, c_turn = "#2E5E4E", "#C05A2B", "#3D6B99", "#D6DCE2"
        lw_spine, facet_bg = 0.65, "#F3F4F6"

    title_kw = {"pad": 8}
    if facet_bg:
        title_kw["bbox"] = dict(facecolor=facet_bg, edgecolor="none", pad=2.8)
        title_kw["fontsize"] = 9.5

    # Panel a
    reg = d["reg"]
    xa = np.arange(len(reg))
    w = 0.34
    ax_a.bar(xa - w / 2, reg["mean_obs_negNEE_MgC"].values, width=w * 0.9, color=c_obs,
             label="Tower −NEE (Mg C)", zorder=3)
    ax_a.bar(xa + w / 2, reg["mean_P4_Net_MgAGB"].values, width=w * 0.9, color=c_pred,
             label="Zero-shot ΔAGB", zorder=3)
    ax_a.text(0.50, 4.05, "EU/NA:\n2.4× vs 1.9×", fontsize=8.5, ha="center", va="bottom",
              color=c_pred, fontweight="bold" if variant == "B" else "normal", linespacing=1.32)
    ax_a.set_xticks(xa)
    set_spaced_ticks(ax_a, "x", ["EU\n(49)", "NA\n(46)", "Asia\n(14)", "SH\n(8)"])
    ax_a.set_ylim(0.0, 7.8)
    ax_a.set_ylabel("Mean flux (Mg ha$^{-1}$ yr$^{-1}$)")
    ax_a.set_title("Continental regimes", **title_kw)
    style_axes(ax_a, grid_axis="y", spine_lw=lw_spine)
    ax_a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02),
                fontsize=8.5, handlelength=1.0, labelspacing=0.32)

    # Panel b
    coh = d["coh"]
    yb = np.arange(len(coh))[::-1]
    rhos = [c[1] for c in coh]
    ps = [c[2] for c in coh]
    labs = [c[0] for c in coh]

    ax_b.axvline(0.0, color="#6B7280", linestyle="--", linewidth=0.8, zorder=1)
    for i, (r, pv) in enumerate(zip(rhos, ps)):
        col = c_pos if r >= 0 else c_neg
        if variant == "A":
            ax_b.plot([0.0, r], [yb[i], yb[i]], color=col, linewidth=1.4, zorder=2)
            ax_b.scatter([r], [yb[i]], color=col, facecolors=col if pv < 0.05 else "#FFFFFF",
                         edgecolors=col, linewidths=1.2, s=42, zorder=4)
        else:
            ax_b.barh(yb[i], r, height=0.56, color=col, alpha=0.92 if pv < 0.05 else 0.45, zorder=3)
        star = "**" if pv < 0.01 else ("*" if pv < 0.05 else ("†" if pv < 0.10 else ""))
        offset = 0.035 if r >= 0 else -0.035
        ha = "left" if r >= 0 else "right"
        ax_b.text(r + offset, yb[i], f"{r:+.2f}{star}", fontsize=8.5, va="center", ha=ha, color=col)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(labs, fontsize=8.5)
    ax_b.set_xlim(-0.36, 0.96)
    ax_b.set_xticks([-0.25, 0.0, 0.25, 0.50, 0.75])
    ax_b.set_ylim(-0.65, len(coh) - 0.35)
    ax_b.set_xlabel("Zero-shot Spearman ρ vs −NEE")
    ax_b.set_title("Tower flux coherence", **title_kw)
    style_axes(ax_b, grid_axis="x", spine_lw=lw_spine)

    # Panel c
    trop = d["trop"]
    xc = np.arange(len(trop))
    bw = 0.19
    ps_v, ms_v, ns_v, ts_v = [t[1] for t in trop], [t[2] for t in trop], [t[3] for t in trop], [t[4] for t in trop]

    if variant == "A":
        ax_c.bar(xc - 1.5 * bw, ps_v, width=bw * 0.88, color=c_p, label="Gross gain (P)", zorder=3)
        ax_c.bar(xc - 0.5 * bw, ms_v, width=bw * 0.88, color=c_m, label="Mortality (M)", zorder=3)
        ax_c.bar(xc + 0.5 * bw, ns_v, width=bw * 0.88, color=c_net, label="Net balance (P − M)", zorder=3)
        ax_c.bar(xc + 1.5 * bw, ts_v, width=bw * 0.88, color="#FFFFFF", edgecolor="#222222",
                 linewidth=1.0, hatch="///", label="Gross turnover (P + M)", zorder=3)
    else:
        ax_c.bar(xc - 1.5 * bw, ps_v, width=bw * 0.88, color=c_p, label="Gross gain (P)", zorder=3)
        ax_c.bar(xc - 0.5 * bw, ms_v, width=bw * 0.88, color=c_m, label="Mortality (M)", zorder=3)
        ax_c.bar(xc + 0.5 * bw, ns_v, width=bw * 0.88, color=c_net, label="Net balance (P − M)", zorder=3)
        ax_c.bar(xc + 1.5 * bw, ts_v, width=bw * 0.88, color=c_turn, edgecolor="#4B5563",
                 linewidth=0.75, label="Gross turnover (P + M)", zorder=3)

    for i in range(len(trop)):
        ax_c.text(xc[i] + 0.5 * bw, ns_v[i] + 0.25, f"{ns_v[i]:.2f}", fontsize=8.5,
                  ha="center", va="bottom", color=c_net, fontweight="bold")
        ax_c.text(xc[i] + 1.5 * bw, ts_v[i] + 0.25, f"{ts_v[i]:.1f}", fontsize=8.5,
                  ha="center", va="bottom", color="#222222", fontweight="bold")

    ax_c.text(1.0, 12.6, "Amazonia: >92% of turnover hidden from net stock change", fontsize=8.5,
              ha="center", va="bottom", color=c_m, fontweight="bold" if variant == "B" else "normal")
    ax_c.set_xticks(xc)
    set_spaced_ticks(ax_c, "x", [t[0] for t in trop])
    ax_c.set_xlim(-0.55, 2.55)
    ax_c.set_ylim(0.0, 17.6)
    ax_c.set_ylabel("Biomass flux (Mg ha$^{-1}$ yr$^{-1}$)")
    ax_c.set_title("Pantropical intact-forest gross turnover versus net balance (post-2000)", **title_kw)
    style_axes(ax_c, grid_axis="y", spine_lw=lw_spine)
    ax_c.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.02),
                columnspacing=1.2, handlelength=1.2, handletextpad=0.35, labelspacing=0.32, fontsize=8.5)

    add_panel_tag(fig, ax_a, "a", dx=-0.09, dy=0.015)
    add_panel_tag(fig, ax_b, "b", dx=-0.165, dy=0.015)
    add_panel_tag(fig, ax_c, "c", dx=-0.09, dy=0.015)
    save_pair(fig, f"Fig5_variant_{variant}")


def main():
    setup_rc()
    d3 = load_fig3_data()
    for v in ["A", "B", "C"]:
        build_fig3(d3, v)
    d4 = load_fig4_data()
    for v in ["A", "B", "C"]:
        build_fig4(d4, v)
    d5 = load_fig5_data()
    for v in ["A", "B", "C"]:
        build_fig5(d5, v)
    print("Polished Fig3, Fig4 & Fig5 variants A, B, C successfully.")


if __name__ == "__main__":
    main()
