from pathlib import Path
"""Generate pure-vector 1:1 A4 Carbon Flux Accounting Technology Cost-Certainty Pareto Frontier
tournament (Variants A, B, C) — Fig. 7 faithfully adopting Paper I Fig. 6's publication visual grammar.

Panels (159.2 x 205 mm, 0 embedded rasters, exact pdf.fonttype=42, 600-DPI RGB PNG):
  a: Annualized monitoring cost (0.015 -> 480 USD ha^-1 yr^-1, 5-yr cycle at 10,000 ha) vs
     Landscape flux certainty (%) across 4 pastel operational regime strips (Screening,
     Project MRV, LiDAR & Field, Reference), with smooth multi-family local-plot calibration
     trajectories (Coupled + plots, 25% repeat ALS + plots, Repeat 1-m ALS + plots,
     Direct/Uncoupled + plots, Field plots only), crossed empirical/envelope uncertainty bars,
     Observed MRV IQR range bar, and automatic collision-free hairline callouts.
  b: Creditable 5-yr removals retained (%) after covariance-aware uncertainty deductions under
     ART TREES 2.0 (filled circle) vs Verra VM0047 (open diamond), spineless clean dumbbell
     layout with highlight sweet-spot band and right-aligned uniform 2-decimal USD/ha/yr column.
"""
import json
import math
import os
from unittest.mock import patch

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import NullLocator
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from PIL import Image
from scipy.interpolate import PchipInterpolator

ROOT = os.environ.get("FLUX_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
RES_DIR = os.path.join(ROOT, "phase2_multiscale_spatial", "results")
OUT_DIR = os.path.join(ROOT, "manuscript_ncc", "figure_candidates")
os.makedirs(OUT_DIR, exist_ok=True)

WIDTH, DPI = 159.2, 600

# Exact Paper I Fig. 6 palettes (Variant B = locked Paper I Fig. 6 signature STYLE_B!)
STYLES = {
    "A": dict(
        height=193.0, ink="#222F43", study="#2B5475", strip="#934C58",
        field="#796E68", black="#847592", als="#496874", frontier="#313A49",
        paper="#DCE4EC", paper_alpha=0.52, trees="#213F60", vm="#994C5A", obs="#3E5861",
        band="#E6ECF3",
        regimes=[
            ("#D8E4F0", "#E3ECF5"),
            ("#DAEBE3", "#E4F1EB"),
            ("#F0E4D2", "#F5ECE0"),
            ("#E6E1EE", "#EFEBF4"),
        ],
    ),
    "B": dict(
        height=193.0, ink="#253940", study="#0072B2", strip="#1B6B63",
        field="#A95D21", black="#826582", als="#536476", frontier="#253940",
        paper="#D8ECE3", paper_alpha=0.56, trees="#1B6B63", vm="#D55E00", obs="#3E5861",
        band="#E5F2EC",
        regimes=[
            ("#D8E6F1", "#E5EFF7"),
            ("#D6ECE0", "#E4F3EA"),
            ("#F1E2CC", "#F6ECDD"),
            ("#E5DFEE", "#EFEBF5"),
        ],
    ),
    "C": dict(
        height=193.0, ink="#293742", study="#0072B2", strip="#008269",
        field="#BD651A", black="#96688F", als="#5C6570", frontier="#202F3B",
        paper="#CBE3DC", paper_alpha=0.62, trees="#0072B2", vm="#C67417", obs="#3E5861",
        band="#DCEEE9",
        regimes=[
            ("#D7E5F0", "#E4EEF6"),
            ("#D7ECE4", "#E4F3ED"),
            ("#F2E4CE", "#F7EDE0"),
            ("#E4E0EC", "#EEEBF4"),
        ],
    ),
}


def setup_rc():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "font.size": 9.0,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "path.simplify": False,
        "pdf.compression": 8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    })


def mm_axes(fig, left, top, right, bottom):
    h = fig.get_figheight() * 25.4
    return fig.add_axes([left / WIDTH, 1.0 - bottom / h, (right - left) / WIDTH, (bottom - top) / h])


def label(fig, x, y, string, **kw):
    return fig.text(x / WIDTH, 1.0 - y / (fig.get_figheight() * 25.4), string, va="center", **kw)


def heading(fig, letter, y, title, s):
    label(fig, 2.1, y, letter, fontsize=12.0, weight="bold", color=s["ink"])
    label(fig, 10.0, y, title, fontsize=10.2, weight="bold", color=s["ink"])


def glyph(color, shape="o", filled=True):
    return Line2D([], [], ls="none", marker=shape, ms=4.0, mec=color,
                  mfc=color if filled else "white", mew=0.9)


def key(fig, handles, names, y, x=0.5, cols=None):
    h = fig.get_figheight() * 25.4
    return fig.legend(
        handles, names, ncol=cols or len(names), loc="center",
        bbox_to_anchor=(x, 1.0 - y / h), frameon=False,
        borderpad=0.05, handlelength=1.45, handletextpad=0.4,
        columnspacing=1.0, labelspacing=0.45,
    )


def line(ax, x, y, color, lw=1.0, ls="-", **kw):
    return ax.plot(x, y, color=color, lw=lw, ls=ls, solid_capstyle="round", **kw)[0]


def dot(ax, x, y, color, marker, filled=True, size=4.0):
    return ax.plot(
        x, y, ls="none", marker=marker, ms=size,
        mfc=color if filled else "white", mec=color, mew=0.85, zorder=5
    )[0]


def dark_axes(ax, s):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#78858A")
    ax.tick_params(colors=s["ink"], pad=2.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#B2C3C7", lw=0.42, ls="-", alpha=0.82, zorder=1)


def draw_gradient_strip(fig, l_mm, r_mm, top_mm, h_mm, c_left, c_right, n_steps=36):
    """Pure-vector horizontal pastel gradient band (0 embedded rasters, exact sister-paper style)."""
    c0 = np.array(mpl.colors.to_rgb(c_left))
    c1 = np.array(mpl.colors.to_rgb(c_right))
    fig_h = fig.get_figheight() * 25.4
    y0 = 1.0 - top_mm / fig_h
    dh = h_mm / fig_h
    edges = np.linspace(l_mm, r_mm, n_steps + 1)
    dx = (r_mm - l_mm) / n_steps
    for i in range(n_steps):
        t = (i + 0.5) / n_steps
        col = tuple((1.0 - t) * c0 + t * c1)
        w = dx * 1.06 if i < n_steps - 1 else dx
        fig.add_artist(mpl.patches.Rectangle(
            (edges[i] / WIDTH, y0), w / WIDTH, dh,
            transform=fig.transFigure, fc=col, ec="none", lw=0, zorder=0,
        ))


def trajectory(ax, xs, ys, shown_mask, color, ls, lw=1.05):
    line(ax, xs, ys, color, lw, ls, zorder=3)
    ax.plot(xs[shown_mask], ys[shown_mask], ls="none", marker="o", ms=2.1,
            mfc="white", mew=0.58, mec=color, zorder=4)


# ------------------------------------------------------------------------------
# Exact Paper I Fig. 6 collision-free geometry callout engine
# ------------------------------------------------------------------------------
def bounds_gap(a, b):
    dx = max(a.x0 - b.x1, b.x0 - a.x1, 0.0)
    dy = max(a.y0 - b.y1, b.y0 - a.y1, 0.0)
    return math.hypot(dx, dy)


def padded(b, p):
    return Bbox.from_extents(b.x0 - p, b.y0 - p, b.x1 + p, b.y1 + p)


def segments_hit(box, starts, ends, radii):
    if len(starts) == 0:
        return False
    t0 = np.zeros(len(starts))
    t1 = np.ones(len(starts))
    alive = np.ones(len(starts), bool)
    for axis, (lo, hi) in enumerate(((box.x0, box.x1), (box.y0, box.y1))):
        a = starts[:, axis]
        delta = ends[:, axis] - a
        stationary = np.abs(delta) < 1e-10
        lower, upper = lo - radii, hi + radii
        alive &= ~(stationary & ((a < lower) | (a > upper)))
        inv = np.divide(1.0, delta, out=np.zeros_like(delta), where=~stationary)
        p, q = (lower - a) * inv, (upper - a) * inv
        t0 = np.maximum(t0, np.where(stationary, 0.0, np.minimum(p, q)))
        t1 = np.minimum(t1, np.where(stationary, 1.0, np.maximum(p, q)))
    return bool(np.any(alive & (t0 <= t1)))


def geometry(ax):
    starts, ends, widths, centers, radii = [], [], [], [], []
    dpi = ax.figure.dpi / 72.0
    for obj in ax.lines:
        if not obj.get_visible():
            continue
        points = obj.get_transform().transform_path(obj.get_path()).vertices
        if len(points) > 1 and obj.get_linestyle() not in ("None", "none", ""):
            starts.extend(points[:-1])
            ends.extend(points[1:])
            widths.extend([dpi * obj.get_linewidth() / 2.0] * (len(points) - 1))
        if obj.get_marker() not in ("None", "none", "", None):
            centers.extend(points)
            radii.extend([dpi * (obj.get_markersize() + obj.get_markeredgewidth()) * 0.72] * len(points))
    return (
        np.array(starts).reshape(-1, 2) if starts else np.zeros((0, 2)),
        np.array(ends).reshape(-1, 2) if ends else np.zeros((0, 2)),
        np.asarray(widths, float),
        np.array(centers).reshape(-1, 2) if centers else np.zeros((0, 2)),
        np.asarray(radii, float),
    )


def hits(box, geo, gap=4):
    start, end, width, point, radius = geo
    if len(point):
        dx = np.maximum(np.maximum(box.x0 - point[:, 0], point[:, 0] - box.x1), 0.0)
        dy = np.maximum(np.maximum(box.y0 - point[:, 1], point[:, 1] - box.y1), 0.0)
        if np.any(np.hypot(dx, dy) <= radius + gap):
            return True
    return segments_hit(padded(box, gap), start, end, width)


def add_notes(ax, requests, pre_existing=None):
    ren = ax.figure.canvas.get_renderer()
    existing = list(pre_existing or [])
    for name, (cx, cy), preferred, color in requests:
        anchor = ax.transData.transform([cx, cy])
        preferred_px = ax.transAxes.transform(preferred)
        note = ax.text(0, 0, name, transform=ax.transAxes, fontsize=8.5,
                       color=color, ha="center", va="center", zorder=8)
        sample = Text.get_window_extent(note, ren)
        w, h = sample.width, sample.height
        region = ax.bbox
        xs = np.linspace(region.x0 + w / 2 + 10, region.x1 - w / 2 - 10, 45)
        ys = np.linspace(region.y0 + h / 2 + 10, region.y1 - h / 2 - 10, 33)
        candidates = np.array(np.meshgrid(xs, ys)).reshape(2, -1).T
        score = (np.linalg.norm(candidates - preferred_px, axis=1)
                 + 0.30 * np.linalg.norm(candidates - anchor, axis=1))
        geo = geometry(ax)
        for xy in candidates[np.argsort(score)]:
            box = Bbox.from_bounds(xy[0] - w / 2, xy[1] - h / 2, w, h)
            if hits(box, geo, 8) or any(bounds_gap(box, b) < 12 for b in existing):
                continue
            edge = np.clip(anchor, (box.x0, box.y0), (box.x1, box.y1))
            length = np.linalg.norm(anchor - edge)
            if length < 10:
                continue
            vector = (anchor - edge) / length
            a = edge + vector * 8
            b = anchor - vector * min(14, length * 0.24)
            if any(segments_hit(padded(other, 5), a[None, :], b[None, :], np.array([1.2])) for other in existing):
                continue
            coords = ax.transAxes.inverted().transform([a, b])
            line(ax, coords[:, 0], coords[:, 1], color, 0.43, transform=ax.transAxes, alpha=0.78, zorder=2)
            note.set_position(ax.transAxes.inverted().transform(xy))
            existing.append(Text.get_window_extent(note, ren))
            break
        else:
            raise ValueError(f"No clear callout position for {name}")


def audit_pareto_geometry(fig):
    drawn = []
    original = Text.draw

    def capture(txt, renderer):
        if txt.get_visible() and txt.get_text().strip():
            drawn.append(txt)
        return original(txt, renderer)

    with patch.object(Text, "draw", capture):
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    visible = list(dict.fromkeys(drawn))
    boxes = [Text.get_window_extent(t, renderer) for t in visible]
    legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend()]
    geos = [geometry(ax) for ax in fig.axes]
    faults = {k: [] for k in ["text_spacing", "canvas_clip", "font_floor", "text_data",
                              "legend_text", "legend_data", "legend_legend"]}
    minimum = float("inf")
    for i, (obj, b) in enumerate(zip(visible, boxes)):
        name = obj.get_text()
        if obj.get_fontsize() < 8.5:
            faults["font_floor"].append(name)
        if not (fig.bbox.contains(b.x0, b.y0) and fig.bbox.contains(b.x1, b.y1)):
            faults["canvas_clip"].append(name)
        for j in range(i):
            gap = bounds_gap(b, boxes[j])
            minimum = min(gap, minimum)
            if gap < 6:
                faults["text_spacing"].append([name, visible[j].get_text(), round(gap, 2)])
        for geo in geos:
            if hits(b, geo, 4):
                faults["text_data"].append(name)
    for i, legend in enumerate(legends):
        own = set(legend.get_texts()) | {legend.get_title()}
        box = legend.get_window_extent(renderer)
        for obj, b in zip(visible, boxes):
            if obj not in own and bounds_gap(box, b) < 6:
                faults["legend_text"].append(obj.get_text())
        for geo in geos:
            if hits(box, geo, 4):
                faults["legend_data"].append(i)
        for prev in legends[:i]:
            if bounds_gap(box, prev.get_window_extent(renderer)) < 6:
                faults["legend_legend"].append(i)
    return dict(
        min_label_gap_px=round(minimum, 3),
        min_font_pt=min(t.get_fontsize() for t in visible),
        failures=faults,
        pass_geometry=not any(faults.values()),
    )


def save_pair(fig, stem):
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_path, format="pdf", metadata={
        "Title": "Forest carbon flux monitoring cost and landscape certainty",
        "Creator": "Forest carbon flux accounting study",
        "CreationDate": None, "ModDate": None,
    })
    fig.savefig(png_path, format="png", dpi=DPI)
    with Image.open(png_path) as im:
        if im.mode != "RGB":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
            bg.save(png_path, dpi=(DPI, DPI))


def build_fig7(variant):
    df = pd.read_csv(os.path.join(RES_DIR, "flux_mrv_pareto_technologies.csv"))
    summ = json.load(open(os.path.join(RES_DIR, "FLUX_MRV_PARETO_SUMMARY.json"), encoding="utf-8"))
    by_id = df.set_index("tech_id")
    s = STYLES[variant]

    mu_turn = float(summ["mean_turnover_5_10yr"])       # 8.503 Mg AGB ha^-1 yr^-1
    als_ratio = float(summ["neon_als_error_ratio"])     # 0.8645 (-13.6% NEON matched-pair RMSE)
    fl_p4 = float(by_id.loc["T5_CoupledEns", "jurisdictional_rmse"])
    fl_b3 = float(by_id.loc["T4_Uncoupled", "jurisdictional_rmse"])
    fl_f10 = float(by_id.loc["T10_FieldOnly", "jurisdictional_rmse"])

    def cert_fn(rmse_arr):
        return 100.0 * np.maximum(0.0, 1.0 - rmse_arr / mu_turn)

    # Exact Empirical-Bayes James-Stein calibration curve passing identically through k=0 (1.00) & k=20 (0.84)
    # Solve sqrt((1 - f) + f / (1 + 20 / k0)) = 0.84 with f = 0.36 -> 0.36 / (1 + 20/k0) = 0.7056 - 0.64 = 0.0656
    f_red = 0.36
    k0 = 20.0 / (f_red / (0.84 ** 2 - (1.0 - f_red)) - 1.0)

    def eb_shrink(k_arr):
        return np.sqrt((1.0 - f_red) + f_red / (1.0 + k_arr / k0))

    fig = plt.figure(figsize=(WIDTH / 25.4, s["height"] / 25.4), dpi=DPI, facecolor="white")
    heading(fig, "a", 4.8, "Flux monitoring cost and landscape certainty at 10,000 ha", s)

    top_a, bot_a = 18.2, 86.5
    ax = mm_axes(fig, 20.0, top_a, 155.0, bot_a)
    dark_axes(ax, s)
    ax.set_xscale("log")
    xlo, xhi = 0.015, 460.0
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(53.0, 101.0)
    ax.set_xticks([0.02, 0.05, 0.1, 0.3, 1, 3, 10, 30, 100, 300],
                  ["0.02", "0.05", "0.1", "0.3", "1", "3", "10", "30", "100", "300"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([55, 65, 75, 85, 95, 100])
    ax.set_xlabel("Monitoring cost (USD ha⁻¹ yr⁻¹, 5-yr cycle)", labelpad=2.5)
    ax.set_ylabel("Landscape flux certainty (%)", labelpad=2.3)

    # Smooth Pareto frontier across audited frontier technologies (exact PCHIP in log-cost)
    fr = df[df["on_pareto_frontier"]].sort_values("cost_usd_ha_yr")
    lx = np.log10(fr["cost_usd_ha_yr"].to_numpy(float))
    ly = fr["certainty_pct"].to_numpy(float)
    pchip = PchipInterpolator(lx, ly)
    lx_fine = np.unique(np.r_[np.linspace(lx[0], lx[-1], 320), lx])
    x_fine = 10.0 ** lx_fine
    y_fine = pchip(lx_fine)

    # Translucent light-tinted shaded zone beneath the Pareto frontier (clearly distinct from pure-white infeasible zone)
    fill = ax.fill_between(np.r_[x_fine, xhi], 53.0, np.r_[y_fine, y_fine[-1]],
                           facecolor=s["paper"], edgecolor="none", alpha=s["paper_alpha"], zorder=0)
    fill.set_gid("dominated-fill")
    line(ax, x_fine, y_fine, s["frontier"], 2.5, zorder=2, alpha=0.88)

    # Multi-family calibration trajectories (k = 0..20 local plots @ 0.06 USD/ha/yr per plot at 10,000 ha)
    ks_fine = np.unique(np.r_[np.linspace(0, 20, 81), [0, 2, 4, 8, 12, 16, 20]])
    shown_k = np.isin(ks_fine, [0, 2, 4, 8, 12, 16, 20])
    sh = eb_shrink(ks_fine)

    # 1. Coupled temporal ensemble + local calibration plots (0.10 -> 1.30 USD/ha/yr)
    c_coup = 0.10 + 0.06 * ks_fine
    y_coup = cert_fn(fl_p4 * sh)
    trajectory(ax, c_coup, y_coup, shown_k, s["study"], "-", lw=1.15)

    # 2. Uncoupled / Direct optical-clim + local calibration plots (0.08 -> 1.28 USD/ha/yr)
    c_unc = 0.08 + 0.06 * ks_fine
    y_unc = cert_fn(fl_b3 * sh)
    trajectory(ax, c_unc, y_unc, shown_k, s["black"], "--", lw=1.0)

    # 3. 25% repeat strip ALS + local calibration plots (1.45 -> 2.65 USD/ha/yr)
    c_str = 1.45 + 0.06 * ks_fine
    y_str = cert_fn(fl_p4 * (0.5 + 0.5 * als_ratio) * sh)
    trajectory(ax, c_str, y_str, shown_k, s["strip"], "--", lw=1.05)

    # 4. Repeat 1-m ALS + local calibration plots (4.85 -> 6.05 USD/ha/yr; starts at uncalibrated ALS!)
    c_als = 4.85 + 0.06 * ks_fine
    y_als = cert_fn(fl_p4 * als_ratio * sh)
    trajectory(ax, c_als, y_als, shown_k, s["als"], "-", lw=1.15)

    # 5. Pure field plots sampling trajectory (k = 20 -> 300 plots = 1.20 -> 18.00 USD/ha/yr)
    # Classical 1/sqrt(k) standard error law anchored cleanly at T10_FieldOnly (18.00, fl_f10=0.62)
    kf_fine = np.unique(np.r_[np.geomspace(22.0, 300.0, 60), [25, 40, 65, 100, 160, 230, 300]])
    shown_f = np.isin(kf_fine, [25, 40, 65, 100, 160, 230, 300])
    c_fld = 0.06 * kf_fine
    y_fld = cert_fn(fl_f10 * np.sqrt(300.0 / kf_fine))
    trajectory(ax, c_fld, y_fld, shown_f, s["field"], "-.", lw=1.05)

    # Standalone benchmark anchors with Paper I Fig. 6 crossed empirical/literature error bars
    standalone = [
        ("T0_Tier1", "o", True, s["ink"]),
        ("T1_StockDiff", "s", True, s["ink"]),
        ("T2_LOCO_ZeroShot", "v", True, s["ink"]),
        ("T3_DirectNet", "^", True, s["ink"]),
        ("T6_L2SP_25", "D", True, s["als"]),
        ("T10_FieldOnly", "h", False, s["ink"]),
        ("T11_IntensiveNFI", "^", False, s["ink"]),
        ("T12_FluxTower", "D", False, s["ink"]),
    ]
    for tid, shape, filled, col in standalone:
        r = by_id.loc[tid]
        co, sc = float(r["cost_usd_ha_yr"]), float(r["certainty_pct"])
        clo, chi = max(xlo, float(r["cost_lo"])), min(xhi, float(r["cost_hi"]))
        ylo, yhi = float(r["cert_lo"]), float(r["cert_hi"])
        line(ax, [clo, chi], [sc, sc], col, 0.70, alpha=0.73, zorder=3)
        line(ax, [co, co], [ylo, yhi], col, 0.70, alpha=0.73, zorder=3)
        for bound in (ylo, yhi):
            line(ax, [co / 1.05, co * 1.05], [bound, bound], col, 0.64, alpha=0.75, zorder=3)
        dot(ax, co, sc, col, shape, filled, size=4.0)

    # Uncalibrated repeat 1-m ALS marker (k=0 start of ALS ramp, analogous to Uncalibrated ALS in Paper I!)
    dot(ax, 4.85, float(y_als[0]), s["als"], "D", False, size=3.8)

    # Top four soft pastel gradient regime strips (exact Paper I Fig. 6 millimeter alignment & silky gradient!)
    regime_defs = [
        (xlo, 0.30, "Screening", s["regimes"][0]),
        (0.30, 2.2, "Project MRV", s["regimes"][1]),
        (2.2, 24.0, "LiDAR & Field", s["regimes"][2]),
        (40.0, xhi, "Reference", s["regimes"][3]),
    ]
    for left_v, right_v, rtitle, (c_l, c_r) in regime_defs:
        l_mm, r_mm = (20.0 + 135.0 * np.log(v / xlo) / np.log(xhi / xlo) for v in (left_v, right_v))
        draw_gradient_strip(fig, l_mm, r_mm, 15.5, 5.1, c_l, c_r, n_steps=36)
        label(fig, 0.5 * (l_mm + r_mm), 12.95, rtitle, fontsize=8.5, color=s["ink"], ha="center")

    # Whisper-clean Observed MRV IQR bar at bottom (exact Paper I Fig. 6 style!)
    y_bar = 57.5
    line(ax, [0.50, 12.0], [y_bar, y_bar], s["obs"], 1.15, "-", zorder=4)
    for xv in (0.50, 12.0):
        line(ax, [xv, xv], [y_bar - 1.1, y_bar + 1.1], s["obs"], 0.95, "-", zorder=4)
    dot(ax, 2.4, y_bar, s["obs"], "D", True, 3.6)

    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    t_obs = ax.text(16.0, y_bar, "Observed MRV IQR", fontsize=8.5,
                    color=s["obs"], ha="left", va="center", zorder=8)
    pre_existing = [Text.get_window_extent(t_obs, ren)]

    # Collision-free hairline callouts (regular weight, delicate family color coding!)
    def xy_of(tid):
        return (float(by_id.loc[tid, "cost_usd_ha_yr"]), float(by_id.loc[tid, "certainty_pct"]))

    requests = [
        ("Tier-1 lookup", xy_of("T0_Tier1"), (0.14, 0.14), s["ink"]),
        ("Two-date stock diff.", xy_of("T1_StockDiff"), (0.33, 0.25), s["ink"]),
        ("Zero-shot (unseen)", xy_of("T2_LOCO_ZeroShot"), (0.31, 0.44), s["ink"]),
        ("Direct net", xy_of("T3_DirectNet"), (0.10, 0.65), s["ink"]),
        ("Coupled · 0 plots", xy_of("T5_CoupledEns"), (0.20, 0.87), s["study"]),
        ("Coupled + 20 plots", xy_of("T7_Coupled_Plots"), (0.43, 0.92), s["study"]),
        ("L2-SP (25 blks)", xy_of("T6_L2SP_25"), (0.38, 0.56), s["als"]),
        ("25% ALS + 20", xy_of("T8_StripALS"), (0.52, 0.64), s["strip"]),
        ("Repeat 1-m ALS + 20", xy_of("T9_FullALS"), (0.64, 0.93), s["als"]),
        ("Field only · 40 plots", (2.40, float(cert_fn(fl_f10 * np.sqrt(300.0 / 40.0)))), (0.60, 0.36), s["field"]),
        ("Field plots (5-yr)", xy_of("T10_FieldOnly"), (0.76, 0.63), s["ink"]),
        ("Dense NFI + UAV", xy_of("T11_IntensiveNFI"), (0.81, 0.95), s["ink"]),
        ("Eddy-cov. tower", xy_of("T12_FluxTower"), (0.91, 0.77), s["ink"]),
    ]
    add_notes(ax, requests, pre_existing=pre_existing)

    # Exact Paper I Fig. 6 two-row centered legend below Panel a
    handles = [
        Line2D([], [], color=s["frontier"], lw=2.1),
        glyph(s["ink"]),
        glyph(s["ink"], "D", False),
        Line2D([], [], color=s["study"], lw=1.4),
        Line2D([], [], color=s["strip"], lw=1.4, ls="--"),
        Line2D([], [], color=s["black"], lw=1.4, ls="--"),
        Line2D([], [], color=s["field"], lw=1.4, ls="-."),
        Line2D([], [], color=s["als"], lw=1.4),
    ]
    key(fig, handles[:3], ["Combined frontier", "Empirical cohort", "Literature envelope"], bot_a + 15.5)
    key(fig, handles[3:], ["Coupled + plots", "25% ALS + plots", "Uncoupled", "Field only", "Repeat 1-m ALS"],
        bot_a + 20.8)

    # ==========================================================================
    # PANEL B: Exact Paper I Fig. 6 Spineless Clean Dumbbell Chart
    # ==========================================================================
    head_b = 115.5
    heading(fig, "b", head_b, "Creditable 5-yr removals retained after uncertainty deductions", s)

    order_ids = [
        "T0_Tier1", "T1_StockDiff", "T2_LOCO_ZeroShot", "T6_L2SP_25", "T4_Uncoupled",
        "T3_DirectNet", "T5_CoupledEns", "T7_Coupled_Plots", "T8_StripALS",
        "T9_FullALS", "T10_FieldOnly", "T11_IntensiveNFI", "T12_FluxTower",
    ]
    nice_labels = {
        "T0_Tier1": "Tier-1 lookup",
        "T1_StockDiff": "Two-date stock diff.",
        "T2_LOCO_ZeroShot": "Zero-shot (unseen)",
        "T6_L2SP_25": "L2-SP · 25 blocks",
        "T4_Uncoupled": "Uncoupled gain–loss",
        "T3_DirectNet": "Direct net optical–clim.",
        "T5_CoupledEns": "Coupled · 0 plots",
        "T7_Coupled_Plots": "Coupled · 20 plots",
        "T8_StripALS": "25% repeat ALS · 20",
        "T9_FullALS": "Repeat 1-m ALS · 20",
        "T10_FieldOnly": "Field plots · 5-yr",
        "T11_IntensiveNFI": "Dense NFI + UAV",
        "T12_FluxTower": "Eddy-cov. tower",
    }
    rows = [(nice_labels[tid], by_id.loc[tid]) for tid in order_ids]
    rows.sort(key=lambda item: (float(item[1]["art_trees_retained_pct"]), float(item[1]["verra_vm0047_retained_pct"])))

    top_b = head_b + 10.5
    bot_b = s["height"] - 14.5
    axb = mm_axes(fig, 52.0, top_b, 134.0, bot_b)
    axb.set_xlim(-3.0, 104.0)
    axb.set_ylim(len(rows) - 0.5, -0.5)
    axb.set_yticks(np.arange(len(rows)), [nm for nm, _ in rows], fontsize=8.8)
    axb.tick_params(axis="y", length=0, pad=5, colors=s["ink"])
    axb.tick_params(axis="x", pad=2.7, colors=s["ink"])
    axb.set_xticks([0, 25, 50, 75, 100])
    axb.set_xlabel("Creditable 5-yr removals retained (%)", labelpad=2.3, color=s["ink"])
    axb.set_axisbelow(True)
    axb.grid(axis="x", lw=0.45, color="#D1D7D8", ls="-")
    for side in ("left", "top", "right"):
        axb.spines[side].set_visible(False)
    axb.spines["bottom"].set_color("#94A0A5")

    label(fig, 155.0, head_b + 5.9, "USD/ha/yr", ha="right", fontsize=8.5, weight="bold", color=s["ink"])
    key(fig, [glyph(s["trees"], "o"), glyph(s["vm"], "D", False)],
        ["ART TREES 2.0", "Verra VM0047"], head_b + 5.9, x=0.56)

    for i, (nm, r) in enumerate(rows):
        y_mm = top_b + (i + 0.5) * (bot_b - top_b) / len(rows)
        a_val = float(r["art_trees_retained_pct"])
        b_val = float(r["verra_vm0047_retained_pct"])
        if r.name in ("T5_CoupledEns", "T7_Coupled_Plots"):
            axb.axhspan(i - 0.44, i + 0.44, color=s["band"], zorder=-2)
        line(axb, [a_val, b_val], [i, i], "#98A5A7", 1.05, zorder=2)
        dot(axb, a_val, i, s["trees"], "o", True, 4.1)
        dot(axb, b_val, i, s["vm"], "D", False, 4.1)
        label(fig, 155.0, y_mm, f"{float(r['cost_usd_ha_yr']):,.2f}", ha="right", fontsize=8.5, color=s["ink"])

    audit = audit_pareto_geometry(fig)
    save_pair(fig, f"Fig7_FluxPareto_variant_{variant}")
    plt.close(fig)
    return audit


def main():
    setup_rc()
    audits = {}
    for v in ["A", "B", "C"]:
        aud = build_fig7(v)
        audits[v] = aud
        print(f"Variant {v}: pass_geometry={aud['pass_geometry']}, min_gap_px={aud['min_label_gap_px']}, failures={aud['failures']}")
    with open(os.path.join(OUT_DIR, "GEOMETRY_AUDIT_FIG7_PARETO.json"), "w", encoding="utf-8") as f:
        json.dump(audits, f, indent=2)
    print("Generated Paper-I-style Fig7_FluxPareto variants A, B, C successfully.")


if __name__ == "__main__":
    main()
