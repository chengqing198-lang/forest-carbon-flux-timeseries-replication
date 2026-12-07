from pathlib import Path
"""Generate pure-vector 1:1 A4 Spatialized Multi-Scale Flux Aggregation Showcase
tournament (Variants A, B, C) — NEW Extended Data Fig. 2 (inspired by Paper I FigS2 & Fig10).

Panels (159.2 x 192 mm, 0 embedded rasters, 100% pure-vector PolyCollection grid tiles + CC0 coastlines):
  a: Spatial resolution cascade (0.1° -> 0.5° -> 2.0°) across Eastern North America (224,005 intervals)
     and Central & Northern Europe (137,466 intervals), displaying exact regional R² & MAE convergence
     as fine-scale stochastic scatter averages out.
  b: Side-by-side spatial geography of 2° systematic regional bias (Pred − Obs, Mg ha^-1 yr^-1) for
     Two-Date Stock Differencing (RMS floor = 2.47) versus Coupled Temporal Ensemble (RMS = 1.23, −50%),
     overlaid with 2° blocks where top-10% extreme mortality escapes 90% split-conformal bounds.
"""
import json
import os
import numpy as np
import pandas as pd
import pyproj
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
from PIL import Image

ROOT = os.environ.get("FLUX_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
RES_DIR = os.path.join(ROOT, "phase2_multiscale_spatial", "results")
GEO_PATH = os.path.join(ROOT, "phase2_multiscale_spatial", "geo", "ne_110m_land.geojson")
OUT_DIR = os.path.join(ROOT, "manuscript_ncc", "figure_candidates")
os.makedirs(OUT_DIR, exist_ok=True)

W_MM = 159.2
W_IN = W_MM / 25.4
MOLL = pyproj.Transformer.from_crs(4326, "+proj=moll +datum=WGS84", always_xy=True)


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
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.60,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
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


def load_land_paths():
    gj = json.load(open(GEO_PATH, encoding="utf-8"))
    lonlat_rings = []
    moll_rings = []
    for feat in gj["features"]:
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            ext = np.asarray(poly[0], dtype=float)
            if np.max(ext[:, 1]) < -58.0:
                continue
            lonlat_rings.append(MplPath(ext[:, :2], closed=True))
            lons = np.clip(ext[:, 0], -179.9, 179.9)
            lats = np.clip(ext[:, 1], -58.0, 82.0)
            xs, ys = MOLL.transform(lons, lats)
            if np.max(np.abs(np.diff(xs))) <= 1.2e7:
                moll_rings.append(MplPath(np.column_stack([xs, ys]), closed=True))
    return MplPath.make_compound_path(*lonlat_rings), MplPath.make_compound_path(*moll_rings)


def grid_polys_lonlat(lons, lats, deg):
    h = 0.5 * deg
    n = len(lons)
    verts = np.empty((n, 4, 2), dtype=float)
    verts[:, 0, 0], verts[:, 0, 1] = lons - h, lats - h
    verts[:, 1, 0], verts[:, 1, 1] = lons + h, lats - h
    verts[:, 2, 0], verts[:, 2, 1] = lons + h, lats + h
    verts[:, 3, 0], verts[:, 3, 1] = lons - h, lats + h
    return verts


def grid_polys_moll(lons, lats, deg=2.0):
    h = 0.5 * deg
    n = len(lons)
    lo, hi = np.clip(lons - h, -179.8, 179.8), np.clip(lons + h, -179.8, 179.8)
    bo, to = np.clip(lats - h, -57.8, 75.8), np.clip(lats + h, -57.8, 75.8)
    x0, y0 = MOLL.transform(lo, bo)
    x1, y1 = MOLL.transform(hi, bo)
    x2, y2 = MOLL.transform(hi, to)
    x3, y3 = MOLL.transform(lo, to)
    verts = np.empty((n, 4, 2), dtype=float)
    verts[:, 0, 0], verts[:, 0, 1] = x0, y0
    verts[:, 1, 0], verts[:, 1, 1] = x1, y1
    verts[:, 2, 0], verts[:, 2, 1] = x2, y2
    verts[:, 3, 0], verts[:, 3, 1] = x3, y3
    return verts


def draw_vector_colorbar(cax, cmap, norm, ticks, label, horizontal=False, n_strips=160):
    vmin, vmax = float(norm.vmin), float(norm.vmax)
    edges = np.linspace(vmin, vmax, n_strips + 1)
    dv = (vmax - vmin) / n_strips
    for i in range(n_strips):
        mid = 0.5 * (edges[i] + edges[i + 1])
        col = cmap(norm(mid))
        s = dv * 1.03 if i < n_strips - 1 else dv
        if horizontal:
            cax.add_patch(Rectangle((edges[i], 0.0), s, 1.0, facecolor=col, edgecolor="none", linewidth=0))
        else:
            cax.add_patch(Rectangle((0.0, edges[i]), 1.0, s, facecolor=col, edgecolor="none", linewidth=0))
    if horizontal:
        cax.set_xlim(vmin, vmax)
        cax.set_ylim(0.0, 1.0)
        cax.set_yticks([])
        cax.set_xticks(ticks)
        cax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=8.5)
        cax.set_xlabel(label, fontsize=8.5, labelpad=3)
        cax.tick_params(axis="x", length=2.4, width=0.6, pad=2)
    else:
        cax.set_xlim(0.0, 1.0)
        cax.set_ylim(vmin, vmax)
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        cax.set_yticks(ticks)
        cax.set_yticklabels([f"{t:g}" for t in ticks], fontsize=8.5)
        cax.set_ylabel(label, fontsize=8.5, labelpad=4)
        cax.tick_params(axis="y", length=2.4, width=0.6, pad=2.5)
    for sp in cax.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color("#222222")


def build_ed_fig2(variant):
    grids = pd.read_parquet(os.path.join(RES_DIR, "multiscale_regional_grids_ENA_EUR.parquet"))
    blks = pd.read_parquet(os.path.join(RES_DIR, "global_2deg_block_bias_and_tails.parquet"))
    summ = json.load(open(os.path.join(RES_DIR, "MULTISCALE_REGIONAL_GRIDS_SUMMARY.json"), encoding="utf-8"))
    ll_land, moll_land = load_land_paths()

    fig = plt.figure(figsize=(W_IN, 202.0 / 25.4))
    gs_outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.08],
                                 left=0.055, right=0.855, top=0.925, bottom=0.052, hspace=0.33)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_outer[0], hspace=0.18, wspace=0.08)
    gs_bot = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[1], hspace=0.22)

    if variant == "A":
        ocean_c, land_c, edge_c = "#E6EFF7", "#F2F1EC", "#5C6B7A"
        cmap_net = LinearSegmentedColormap.from_list(
            "nA", [(0.0, "#8C2D3D"), (0.28, "#D18691"), (0.50, "#F5F3EC"),
                   (0.62, "#8BB2D2"), (0.80, "#356D9B"), (1.0, "#10284A")])
        cmap_bias = LinearSegmentedColormap.from_list("bA", ["#8C2D3D", "#DC9CA6", "#F7F6F1", "#6D9BC4", "#10284A"])
        c_accent, c_miss = "#14294A", "#8C2D3D"
    elif variant == "B":
        ocean_c, land_c, edge_c = "#DCEAF5", "#F0EDE6", "#58697A"
        cmap_net = LinearSegmentedColormap.from_list(
            "nB", [(0.0, "#B33D1F"), (0.28, "#DF8E74"), (0.50, "#F5F2E9"),
                   (0.62, "#84C2B9"), (0.80, "#2D8A80"), (1.0, "#0A4A43")])
        cmap_bias = LinearSegmentedColormap.from_list("bB", ["#B33D1F", "#E29B84", "#F7F5EE", "#5EA89F", "#0E4F48"])
        c_accent, c_miss = "#145952", "#111111"
    else:
        ocean_c, land_c, edge_c = "#DFECF5", "#EFECE5", "#5A6B78"
        cmap_net = LinearSegmentedColormap.from_list(
            "nC", [(0.0, "#B54E24"), (0.28, "#DF9C7E"), (0.50, "#F5F3EB"),
                   (0.62, "#8CBAA8"), (0.80, "#3E7D67"), (1.0, "#193F32")])
        cmap_bias = LinearSegmentedColormap.from_list("bC", ["#B54E24", "#E2A689", "#F6F5EE", "#6BA08C", "#1C4436"])
        c_accent, c_miss = "#234C3E", "#111111"

    # ==========================================================================
    # PANEL A: 2x3 Spatial Resolution Cascade WITH Dedicated Per-Row Colorbars
    # (Eliminates pale ENA washout & EUR saturation, plus zero sub-pixel 0.1° fade!)
    # ==========================================================================
    reg_cfg = [
        ("ENA", "Eastern N. America", (-96.5, -65.0), (25.5, 50.0),
         TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=3.8), [-0.8, 0, 2, 3.8], "Net (Mg ha$^{-1}$ yr$^{-1}$)"),
        ("EUR", "Central & N. Europe", (-5.5, 26.0), (42.5, 65.0),
         TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=12.5), [-2.5, 0, 6, 12.5], "Net (Mg ha$^{-1}$ yr$^{-1}$)"),
    ]
    degs = [(0.1, "0.1° (~100 km²)"), (0.5, "0.5° (~2,500 km²)"), (2.0, "2.0° (~40,000 km²)")]

    top_axes = []
    for r_i, (rcode, rtitle, xlim, ylim, row_norm, row_ticks, row_cblab) in enumerate(reg_cfg):
        row_ax = []
        for c_i, (deg, clab) in enumerate(degs):
            ax = fig.add_subplot(gs_top[r_i, c_i])
            row_ax.append(ax)
            ax.set_facecolor(ocean_c)
            lp = PathPatch(ll_land, facecolor=land_c, edgecolor=edge_c, linewidth=0.65, zorder=1)
            ax.add_patch(lp)
            sub = grids[(grids["region"] == rcode) & (np.isclose(grids["deg"], deg))]
            verts = grid_polys_lonlat(sub["lon"].to_numpy(float), sub["lat"].to_numpy(float), deg=deg)
            vals = np.clip(sub["pred_Coupled_Net"].to_numpy(float), row_norm.vmin, row_norm.vmax)
            fcs = cmap_net(row_norm(vals))
            # Match edgecolor to facecolor with crisp stroke on 0.1°/0.5° so sub-pixel tiles never fade pale!
            lw_cell = 0.40 if deg <= 0.15 else (0.16 if deg <= 0.55 else 0.08)
            pc = PolyCollection(verts, facecolors=fcs, edgecolors=fcs, linewidths=lw_cell, zorder=2)
            ax.add_collection(pc)
            # Crisp coastline overlay on top so sea/land borders stay unmistakable across all grid tiers!
            coast_ov = PathPatch(ll_land, facecolor="none", edgecolor=edge_c, linewidth=0.55, alpha=0.88, zorder=3)
            ax.add_patch(coast_ov)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#64748B")
                sp.set_linewidth(0.65)
            if r_i == 0:
                ax.set_title(clab, fontsize=9.0, fontweight="bold", pad=4, color="#1F2937")
            if c_i == 0:
                ax.set_ylabel(rtitle, fontsize=8.8, fontweight="bold", labelpad=5, color="#111111")
            st = summ["regional_stats"][rcode][f"{deg}deg"]
            if rcode == "ENA":
                ax.text(0.97, 0.04, f"R² = {st['coupled_r2']:.2f}\nMAE = {st['coupled_mae']:.2f}",
                        transform=ax.transAxes, fontsize=8.5, ha="right", va="bottom", color=c_accent,
                        fontweight="bold", linespacing=1.40,
                        bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.88, pad=1.6))
            else:
                ax.text(0.03, 0.96, f"R² = {st['coupled_r2']:.2f}\nMAE = {st['coupled_mae']:.2f}",
                        transform=ax.transAxes, fontsize=8.5, ha="left", va="top", color=c_accent,
                        fontweight="bold", linespacing=1.40,
                        bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.88, pad=1.6))
        top_axes.append(row_ax)
        # Dedicated per-row pure-vector colorbar (exact regional dynamic range!)
        p_row = row_ax[-1].get_position()
        cax_r = fig.add_axes([0.870, p_row.y0, 0.018, p_row.height])
        draw_vector_colorbar(cax_r, cmap_net, row_norm, row_ticks, row_cblab)

    # ==========================================================================
    # PANEL B: Global 2° Systematic Block Bias Floors (Stock Diff vs Coupled + Tail Escapes)
    # ==========================================================================
    norm_bias = TwoSlopeNorm(vmin=-3.5, vcenter=0.0, vmax=3.5)
    b_verts = grid_polys_moll(blks["lon2_c"].to_numpy(float), blks["lat2_c"].to_numpy(float), deg=2.0)

    def draw_oval(ax):
        lats_l = np.linspace(-58.0, 76.0, 90)
        xl, yl = MOLL.transform(np.full_like(lats_l, -179.9), lats_l)
        xr, yr = MOLL.transform(np.full_like(lats_l, 179.9), lats_l[::-1])
        oval = PathPatch(MplPath(np.column_stack([np.concatenate([xl, xr, [xl[0]]]),
                                                  np.concatenate([yl, yr, [yl[0]]])]), closed=True),
                         facecolor=ocean_c, edgecolor="#74899E", linewidth=0.80, zorder=0)
        ax.add_patch(oval)
        lp = PathPatch(moll_land, facecolor=land_c, edgecolor=edge_c, linewidth=0.65, zorder=1)
        lp.set_clip_path(oval)
        ax.add_patch(lp)
        coast_ov = PathPatch(moll_land, facecolor="none", edgecolor=edge_c, linewidth=0.45, alpha=0.82, zorder=4)
        coast_ov.set_clip_path(oval)
        ax.add_patch(coast_ov)
        _, y_lo = MOLL.transform(0.0, -58.0)
        _, y_hi = MOLL.transform(0.0, 76.0)
        ax.set_xlim(-1.82e7, 1.82e7)
        ax.set_ylim(y_lo - 2.0e5, y_hi + 2.0e5)
        ax.set_aspect("equal")
        ax.axis("off")
        return oval

    bot_axes = []
    specs_b = [
        ("bias_B1_Net", "Two-date stock diff. (2° bias RMS = 2.47, 37% MSE)", False),
        ("bias_P4_Net", "Coupled ensemble (2° bias RMS = 1.23, −50%) & tail misses", True),
    ]
    for idx, (col_b, tstr, show_misses) in enumerate(specs_b):
        ax = fig.add_subplot(gs_bot[idx, 0])
        bot_axes.append(ax)
        ov = draw_oval(ax)
        fcs = cmap_bias(norm_bias(np.clip(blks[col_b].to_numpy(float), -3.5, 3.5)))
        pc = PolyCollection(b_verts, facecolors=fcs, edgecolors="#FFFFFF", linewidths=0.16, zorder=3)
        pc.set_clip_path(ov)
        ax.add_collection(pc)
        ax.set_title(tstr, fontsize=8.8, loc="center", pad=4, color="#1F2937")
        if show_misses:
            miss = blks[blks["extreme_M_missed"]]
            mx, my = MOLL.transform(miss["lon2_c"].to_numpy(float), miss["lat2_c"].to_numpy(float))
            ax.scatter(mx, my, marker="o", s=15.0, facecolors="none", edgecolors=c_miss,
                       linewidths=0.85, zorder=5)
            leg_m = [Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
                            markeredgecolor=c_miss, markeredgewidth=0.9, markersize=4.8,
                            label=f"Top-10% M tail escape ({len(miss)}/{int(blks['is_extreme_M'].sum())} blocks)")]
            ax.legend(handles=leg_m, frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.02),
                      fontsize=8.5, handletextpad=0.35)

    p_b0 = bot_axes[0].get_position()
    p_b1 = bot_axes[1].get_position()
    cax_b = fig.add_axes([0.870, p_b1.y0, 0.018, p_b0.y1 - p_b1.y0])
    draw_vector_colorbar(cax_b, cmap_bias, norm_bias, [-3.5, -1.5, 0, 1.5, 3.5], "2° Block bias (Mg ha$^{-1}$ yr$^{-1}$)")

    fig.text(0.020, 0.960, "a", fontsize=12.0, fontweight="bold", ha="left", va="bottom", color="#111111")
    fig.text(0.052, 0.960, "Spatial resolution cascade across 361,471 Eastern North American & European intervals",
             fontsize=9.6, fontweight="bold", ha="left", va="bottom", color="#111111")
    fig.text(0.020, p_b0.y1 + 0.044, "b", fontsize=12.0, fontweight="bold", ha="left", va="bottom", color="#111111")
    fig.text(0.052, p_b0.y1 + 0.044, "Global 2° systematic bias-floor geography (391 blocks) & mortality tail escapes",
             fontsize=9.6, fontweight="bold", ha="left", va="bottom", color="#111111")

    save_pair(fig, f"ED_Fig2_MultiscaleMaps_variant_{variant}")


def main():
    setup_rc()
    for v in ["A", "B", "C"]:
        build_ed_fig2(v)
    print("Generated ED_Fig2_MultiscaleMaps variants A, B, C successfully.")


if __name__ == "__main__":
    main()
