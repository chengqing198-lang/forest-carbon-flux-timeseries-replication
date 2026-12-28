"""Render Paper 11 v1.6 Figure 2 from the full 3-seed P4 (P1+P2+P3) cloud benchmark."""
from __future__ import annotations
import json
import argparse
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import patches as pat, pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
from shapely.geometry import box, shape
import pymupdf

AUTHOR = "Chenchen Wang"
NAME = "Fig2_Realm_Stratification_Map_and_Stats"

R = [
    "NA_East_Temperate",
    "EUR_Temperate",
    "NA_Boreal_Cold",
    "NA_West_Montane_Arid",
    "NA_Mesoamerica_Subtrop",
    "EUR_Boreal_Nordic",
    "EA_EastAsia_Monsoon",
]
S = [
    "S0_Global_Pooled",
    "S1_Covered_Pooled",
    "S2_Realm_Conditioned",
    "S3_Realm_Stratified",
    "S4_Hierarchical_Prior_Resid",
]
PRO = ["spatial_2deg_exact395", "spatial_5deg_size_control", "spatial_5deg_buffer500km"]

ink, teal, red, blue, gold = "#142f3b", "#009285", "#af451e", "#22569e", "#be831d"
gray, white, grid, sea, land = "#42606b", "#ffffff", "#cbd6d9", "#f3f8fa", "#d6dedf"
rc = [teal, "#83458a", blue, gold, red, "#4689b9", "#607b21"]
colors = [ink, gold, blue, teal, red]
markers = ["o", "s", "^", "D", "v"]
W = 159.2 * 72 / 25.4

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "pdf.fonttype": 42,
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "text.color": ink,
    "path.simplify": False,
    "axes.unicode_minus": True,
    "pdf.compression": 6,
})

proj = Transformer.from_crs("EPSG:4326", "+proj=moll +datum=WGS84 +units=m", always_xy=True)


def anomaly(z: float, vmax: float = 0.80):
    q = min(1.0, math.sqrt(abs(z) / vmax))
    return (1 - q) * np.array(to_rgb("#fcfcf9")) + q * np.array(to_rgb("#006c63" if z < 0 else "#bc411c"))


def render(summary_dir: Path, output_dir: Path, land_file: Path) -> Path:
    geo = [shape(feature["geometry"]) for feature in
           json.loads(land_file.read_bytes())["features"]]
    output_dir.mkdir(parents=True, exist_ok=True)
    H = 584
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()

    def txt(x, y, s, sz=8.5, b=False, c=ink, ha="left"):
        ax.text(x, y, s, fontsize=sz, fontweight="bold" if b else "normal", color=c, va="center", ha=ha, clip_on=False, zorder=10)

    def center(x, y, s, *args):
        txt(x, y, s, *args, ha="center")

    def tag(x, y, l, title):
        txt(x, y, l, 11.5, True)
        txt(x + 13, y + 0.45, title, 10, True)

    def rect(x, y, w, h, fc, ec="none", lw=0.5, z=1):
        ax.add_patch(pat.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, clip_on=False, zorder=z))

    def poly(a, fc, ec="none", lw=0.4, z=2):
        ax.add_patch(pat.Polygon(a, closed=True, facecolor=fc, edgecolor=ec, lw=lw, zorder=z, clip_on=False))

    def line(x1, y1, x2, y2, c=gray, lw=0.6, z=3):
        ax.plot([x1, x2], [y1, y2], color=c, lw=lw, solid_capstyle="butt", clip_on=False, zorder=z)

    def dot(x, y, m, sz, fc, ec="none", lw=0.5, z=6):
        if m == "o":
            ax.add_patch(pat.Circle((x, y), sz / 2, fc=fc, ec=ec, lw=lw, zorder=z, clip_on=False))
        elif m == "s":
            rect(x - sz / 2, y - sz / 2, sz, sz, fc, ec, lw, z)
        else:
            n = {"^": 3, "v": 3, "D": 4}[m]
            th = np.arange(n) * 2 * np.pi / n + (-np.pi / 2 if m != "v" else np.pi / 2)
            poly(np.array([x, y]) + np.array([np.cos(th), np.sin(th)]).T * (sz * 0.59), fc, ec, lw, z)

    def world(cx, cy, w):
        def xy(x, y):
            xx, yy = proj.transform(x, y)
            return np.asarray(xx) * w / 36080191.39 + cx, cy - np.asarray(yy) * w / 36080191.39

        ax.add_patch(pat.Ellipse((cx, cy), w, w / 2, facecolor=sea, edgecolor="#829ca6", lw=0.55, zorder=0))
        for g in geo:
            a = np.array(g.exterior.coords)
            poly(np.array(xy(*a.T)).T, land, "#9bafb4", 0.18, 1)
        return xy

    regions = [(-156, -51, 11, 72), (-8, 55, 34, 72), (78, 134, 19, 43)]

    def region(x, y, w, h, idx, cells):
        l, r, b, t = regions[idx]

        def xy(lo, la):
            return x + (lo - l) * w / (r - l), y + (t - la) * h / (t - b)

        rect(x, y, w, h, sea)
        for j in range(math.ceil(l / 20) * 20, r, 20):
            line(*xy(j, b), *xy(j, t), "#c6dadd", 0.4, 1)
        for j in range(math.ceil(b / 10) * 10, t, 10):
            line(*xy(l, j), *xy(r, j), "#c6dadd", 0.4, 1)
        clip = box(l, b, r, t)
        for g in geo:
            z = g.intersection(clip)
            for u in getattr(z, "geoms", [z]):
                if u.is_empty or u.geom_type != "Polygon":
                    continue
                poly(np.array(xy(*np.array(u.exterior.coords).T)).T, "#dce1e1", "#a8b8bb", 0.28)
        rect(x, y, w, h, "none", "#78969e", 0.65, 3)
        assert cells.lon.between(l, r).all() and cells.lat.between(b, t).all()
        for a in cells.itertuples():
            X, Y = xy(a.lon, a.lat)
            dx = w * 0.5 / (r - l)
            dy = h * 0.5 / (t - b)
            rect(X - dx / 2, Y - dy / 2, dx + 0.012, dy + 0.012, anomaly(a.delta), z=4)
        return xy

    cells = (
        pd.read_parquet(summary_dir / "per_cell_realm_nuance_p4.parquet")
        .query("arm=='P4' and protocol==@PRO[0] and realm in @R")
        .copy()
    )
    cells["delta"] = cells["S2_delta_mae"]
    cells = cells.dropna(subset=["delta"])
    assert len(cells) == 2793

    m = (
        pd.read_csv(summary_dir / "scheme_realm_metrics_p4.csv")
        .query("arm=='P4' and protocol==@PRO[0] and variant=='native'")
        .set_index(["realm", "scheme"])
    )
    ac_all = pd.read_csv(summary_dir / "autocorrelation_decomposition_p4.csv").query("arm=='P4' and realm=='covered'")
    d = pd.concat([
        ac_all[(ac_all.scheme != S[3]) & (ac_all.variant == "native")],
        ac_all[(ac_all.scheme == S[3]) & (ac_all.variant == "S1_fallback")],
    ]).set_index("scheme")
    s3_nat = ac_all[(ac_all.scheme == S[3]) & (ac_all.variant == "native")].iloc[0]

    tag(6, 11, "a", "Change in net flux MAE by cell")
    txt(445, 11.5, "P4 (3-seed P1+P2+P3)   •   Regional 2°   •   2,793 cells", 9, True, gray, "right")
    txt(6, 27, "S2 zone conditioned − S0 global pooled", 9, True)
    txt(445, 27, f"S2 reduced MAE in {(cells.delta < 0).sum():,} cells ({(cells.delta < 0).mean():.1%})", 9, True, teal, "right")

    center(112, 44, "North America and Mesoamerica", 9.5, True)
    center(286, 44, "Europe", 9.5, True)
    center(400, 44, "East Asia", 9.5, True)

    for i, (x, w, h, ids) in enumerate([(6, 212, 151, [0, 2, 3, 4]), (225, 124, 151, [1, 5]), (356, 89, 63, [6])]):
        xy = region(x, 54, w, h, i, cells[cells.realm.isin([R[j] for j in ids])])
        if i == 0:
            txt(47, 66, "Boreal", 8.5, True); line(44, 66, *xy(-144, 63), gray, 0.5, 5)
            txt(14, 137, "Western", 8.5, True); txt(14, 147, "montane", 8.5, True)
            line(48, 140, *xy(-125, 40), gray, 0.5, 5)
            txt(211, 155, "Eastern", 8.5, True, ink, "right"); txt(211, 165, "temperate", 8.5, True, ink, "right")
            line(172, 159, *xy(-79, 34), gray, 0.5, 5)
            txt(15, 192, "Mesoamerica", 8.5, True); line(65, 192, *xy(-105, 19), gray, 0.5, 5)
        elif i == 1:
            txt(341, 67, "Nordic", 8.5, True, ink, "right"); line(313, 67, *xy(17, 65), gray, 0.5, 5)
            txt(341, 189, "Temperate", 8.5, True, ink, "right"); line(299, 186, *xy(16, 47), gray, 0.5, 5)
        else:
            txt(361, 85, "Monsoon", 8.5, True); line(398, 87, *xy(113, 25.5), gray, 0.5, 5)

    center(400.5, 132, "Regional extents", 8.5, True, gray)
    xy = world(400.5, 166, 88)
    for l, r, b, t in regions:
        v = np.linspace(0, 1, 25)
        poly(np.array(xy(np.r_[l + v * (r - l), r + v * 0, r - v * (r - l), l + v * 0], np.r_[b + 0 * v, b + v * (t - b), t + 0 * v, t - v * (t - b)])).T, "none", ink, 0.8, 4)
    center(400.5, 201, "10° latitude grid", 8, False, gray)

    txt(6, 220, "Lower error with S2", 9, True, "#006c63")
    txt(445, 220, "Lower error with S0", 9, True, red, "right")
    for j in range(161):
        q = (j - 80) / 80
        rect(99 + 253 * j / 161, 216, 253 / 161 + 0.03, 8, anomaly(0.80 * q * abs(q)))
    for val in [-0.80, -0.25, 0, 0.25, 0.80]:
        x = 225.5 + 126.5 * np.sign(val) * np.sqrt(abs(val) / 0.80)
        line(x, 224, x, 227, gray, 0.6)
        center(x, 233, {-0.80: "≤ −0.8", -0.25: "−0.25", 0: "0", 0.25: "+0.25", 0.80: "≥ +0.8"}[val], 8.5)
    center(W / 2, 248, "ΔMAE (Mg AGB ha⁻¹ yr⁻¹)   •   Square-root colour scale   •   Grey land has no sampled cells", 8.5, False, gray)
    line(6, 260, 445, 260, grid, 0.65)

    for i, (x, label) in enumerate([
        (10, "S0  Global pooled"),
        (93, "S1  Covered pooled"),
        (181, "S2  Conditioned"),
        (264, "S3  Stratified"),
        (342, "S4  Residual correction"),
    ]):
        dot(x, 274, markers[i], 5, colors[i])
        txt(x + 7, 274, label, 8.5)

    tag(6, 294, "b", "Regional MAE and 95% CI")
    tag(206, 294, "c", "Net flux bias")
    tag(323, 294, "d", "Spatial transfer")
    txt(6, 309, "1,000 paired 2° block resamples", 8.5, False, gray)
    txt(206, 309, "Predicted − observed", 8.5, False, gray)
    txt(323, 309, "MAE by test protocol", 8.5, False, gray)

    def axis(left, right, lo, hi, ticks, top=323, base=524):
        scale = lambda v: left + (right - left) * (v - lo) / (hi - lo)
        for v in ticks:
            x = scale(v)
            line(x, top, x, base, gray if v == 0 else grid, 0.75 if v == 0 else 0.45, 1.5)
            line(x, base, x, base + 3, gray, 0.75)
            center(x, base + 10, f"{v:g}".replace("-", "−"), 8.5)
        line(left, base, right, base, gray, 0.75)
        return scale

    fx = axis(78, 193, 0.88, 2.78, [1, 1.5, 2, 2.5])
    gx = axis(207, 306, -0.76, 0.28, [-0.75, -0.5, -0.25, 0, 0.25])
    labels = ["Eastern NA", "Temperate Europe", "Boreal NA", "Western NA", "Mesoamerica", "Nordic Europe", "Monsoon Asia"]
    for i, label in enumerate(labels):
        y = 337 + i * 28.8
        txt(6, y, label, 8.5, True)
        if i < 6:
            line(6, y + 14.4, 306, y + 14.4, "#e2e9eb", 0.45, 1)
        for j, s in enumerate(S):
            q = m.loc[R[i], s]
            yy = y + (j - 2) * 4.5
            line(fx(q.mae_lo), yy, fx(q.mae_hi), yy, colors[j], 1.12)
            dot(fx(q.mae), yy, markers[j], 3.65, colors[j], white, 0.25)
            if j == 1:
                continue
            yy = y + ([0, 2, 3, 4].index(j) - 1.5) * 5.1
            line(gx(0), yy, gx(q.bias), yy, colors[j], 1.15)
            dot(gx(q.bias), yy, markers[j], 3.8, colors[j], white, 0.25)

    hx = axis(343, 442, 1.45, 2.55, [1.5, 1.8, 2.1, 2.4], 369, 524)
    for y, mark, c, label in [(325, "o", blue, "2° regional"), (338, "s", gold, "5° size control"), (351, "D", red, "5° buffer ≥500 km")]:
        dot(327, y, mark, 4.7, c)
        txt(335, y, label, 8.5)
    for j, s in enumerate(S):
        q = d.loc[s]
        y = 380 + j * 31
        txt(322, y, "S" + str(j) + ("†" if j == 3 else ""), 9, True, colors[j])
        vals = [q.mae_2deg_common, q.mae_size_control, q.mae_buffer500km]
        line(hx(vals[0]), y, hx(vals[1]), y, "#89a2ae", 1.1)
        line(hx(vals[1]), y, hx(vals[2]), y, red, 1.5)
        for v, sym, c in zip(vals, ["o", "s", "D"], [blue, gold, red]):
            dot(hx(v), y, sym, 4.9, c)
        center((hx(vals[1]) + hx(vals[2])) / 2, y + 10, f"{q.delta_mae_autocorr:+.3f}", 8, True, red)

    center(192, 549, "Net flux error and bias (Mg AGB ha⁻¹ yr⁻¹)", 9, True)
    center(386, 549, "Buffer − control in red", 8.5, True, red)
    center(
        W / 2,
        563,
        f"† P4 (3-seed P1+P2+P3) on 17,167 covered rows; S3 uses S1 fallback on 280 control and 1,898 buffered rows (15,269 supported: Δ = {s3_nat.delta_mae_autocorr:+.3f}).",
        7.7,
        False,
        gray,
    )
    center(
        W / 2,
        574,
        "The underlying 5° size-control and ≥500 km buffer masks matched training counts on all 17,264 rows before covered-domain filtering.",
        7.7,
        False,
        gray,
    )

    pdf = output_dir / f"{NAME}.pdf"
    png = output_dir / f"{NAME}.png"
    fig.savefig(pdf, metadata={"Author": AUTHOR, "Creator": AUTHOR, "Producer": AUTHOR, "Title": NAME, "CreationDate": None})
    fig.savefig(png, dpi=600, metadata={"Software": None})
    plt.close(fig)
    print("Rendered", pdf.name, flush=True)
    return pdf



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-dir", type=Path, default=ROOT / "results/v1_6_0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--land-geojson", type=Path, required=True,
                        help="Natural Earth 1:110m land polygons in GeoJSON format.")
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to(ROOT / "figures"):
        parser.error("Choose an output directory outside the archived figures.")
    pdf = render(args.summary_dir, args.output_dir, args.land_geojson)
    with pymupdf.open(pdf) as doc:
        assert not doc[0].get_images() and abs(doc[0].rect.width - W) < 0.01
    with Image.open(pdf.with_suffix(".png")) as image:
        assert abs(image.info["dpi"][0] - 600) < 0.01


if __name__ == "__main__":
    main()
