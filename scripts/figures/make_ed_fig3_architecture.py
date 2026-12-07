"""CCF-A x AlphaEarth 6-dimension optimized 3D+2D architecture plates in Times New Roman.

Engineered explicitly across 6 architectural-diagram dimensions:
  1. Per-zone information density: compact internal operator sub-chains eliminate empty box halves.
  2. Innovation-weighted area budget: core physics/mass-conservation readout & ensemble internals
     dominate focal area over routine wrappers.
  3. Balanced shape aspect ratios: sculptural 3D cubes/prisms (1:1.0 to 1:1.9, zero brittle slivers)
     on a crisp CCF-A landscape canvas (159.20 x 138.29 mm, aspect 1.15:1).
  4. Strict relative scale hierarchy: Hero RS thumbnails + 3D physics core > sub-operators > connectors.
  5. Controlled whitespace budget: pastel dashed module zones tile the canvas with uniform 5 pt gutters.
  6. Semantic Times New Roman typography ladder (L0 13.6 pt > L1 9.5-10.6 pt core equations/metrics
     > L2 8.4-9.1 pt modules > L3 7.5-8.2 pt supporting annotations), 100% embedded TrueType.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

OUT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(OUT)
os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(OUT)

import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "pdf.compression": 8,
    "image.composite_image": False,
    "savefig.facecolor": "white",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "path.simplify": False,
})

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon
from matplotlib.textpath import TextToPath

from map_tiles import FLUX, load_flux, load_stock

W = 159.20 * 72.0 / 25.4  # 451.2756 pt exact ISO A4 printable width
H = 394.0                 # 138.99 mm CCF-A landscape proportion (W:H = 1.15:1)
INK, GRAY, LINE = "#162322", "#455555", "#7B8A88"
ACCENTS = ["#6488AC", "#8B77AC", "#649875", "#BE7777"]
CUBE_COLS = ["#D95F59", "#EAC44D", "#398894"]

ZONES = {
    "A": ("#EFF4FA", "#AFC5DA"),
    "B": ("#EEF7F2", "#ACD0BC"),
    "C": ("#FDF7EA", "#DCC99E"),
    "D": ("#F4EFFA", "#C4B5D8"),
    "E": ("#EDF5F6", "#AAC9CA"),
}


def _resolve_tnr_fonts() -> dict[tuple[bool, bool], FontProperties]:
    win_fonts = Path(r"/usr/share/fonts/truetype/liberation")
    mapping = {
        (False, False): ["times.ttf", "Times.ttf", "LiberationSerif-Regular.ttf"],
        (True, False): ["timesbd.ttf", "Timesbd.ttf", "LiberationSerif-Bold.ttf"],
        (False, True): ["timesi.ttf", "Timesi.ttf", "LiberationSerif-Italic.ttf"],
        (True, True): ["timesbi.ttf", "Timesbi.ttf", "LiberationSerif-BoldItalic.ttf"],
    }
    out = {}
    for key, names in mapping.items():
        found = next((win_fonts / nm for nm in names if (win_fonts / nm).exists()), None)
        if found is not None:
            out[key] = FontProperties(fname=str(found))
        else:
            bold, italic = key
            out[key] = FontProperties(
                family="serif",
                weight="bold" if bold else "normal",
                style="italic" if italic else "normal",
            )
    return out


TNR = _resolve_tnr_fonts()


def mix(color, other="white", ratio=0.5):
    return tuple(np.array(to_rgb(color)) * (1.0 - ratio) + np.array(to_rgb(other)) * ratio)


class CCFALandscapePlate:
    def __init__(self, paper: int, tiles: list[np.ndarray]):
        self.p = paper
        self.tiles = tiles
        self.c = ACCENTS
        self.fig = plt.figure(figsize=(W / 72.0, H / 72.0), facecolor="white")
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0.0, W), ylim=(H, 0.0), aspect="auto")
        self.ax.axis("off")
        self.labels: list[str] = []
        self.zone_rects: dict[str, tuple[float, float, float, float]] = {}

    def t(self, x, y, s, size=8.4, bold=False, italic=False, ha="center", color=INK, rot=0):
        sz = max(float(size), 7.5)
        self.ax.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            fontsize=sz,
            fontproperties=TNR[(bold, italic)],
            color=color,
            rotation=rot,
            zorder=9,
            clip_on=False,
        )
        self.labels.append(s)

    def line(self, pts, col=INK, lw=0.78, ls="-", z=3):
        xs, ys = zip(*pts)
        self.ax.plot(
            xs,
            ys,
            color=col,
            lw=lw,
            ls=ls,
            solid_capstyle="round",
            dash_capstyle="round",
            solid_joinstyle="round",
            zorder=z,
        )

    def poly(self, pts, fill, edge=INK, lw=0.65, z=4):
        self.ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, lw=lw, zorder=z))

    def box(self, x, y, w, h, fill="white", edge="none", r=0.0, lw=0.72, ls="-", z=2):
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor=fill,
                edgecolor=edge,
                lw=lw,
                linestyle=ls,
                zorder=z,
            )
        )

    def zone(self, key, x, y, w, h, title):
        fill, edge = ZONES[key]
        self.zone_rects[key] = (x, y, w, h)
        self.box(x, y, w, h, fill=fill, edge=edge, r=6.5, lw=0.85, ls=(0, (3.0, 2.0)), z=1.2)
        self.t(x + 6.5, y + 9.5, key, 11.2, bold=True, ha="left", color=INK)
        self.t(x + 18.5, y + 9.8, title, 9.5, bold=True, ha="left", color=INK)

    def chip(self, cx, cy, w, h, text, col, size=7.6, bold=False, italic=False):
        self.box(cx - w / 2.0, cy - h / 2.0, w, h, mix(col, "white", 0.84), mix(col, INK, 0.25), r=2.5, lw=0.65, z=4.5)
        self.t(cx, cy, text, size, bold=bold, italic=italic, color=INK)

    def dot(self, x, y, r, fill, edge="none", lw=0.75, z=5):
        self.ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=edge, lw=lw, zorder=z))

    def arrow(self, pts, col=INK, lw=0.80, dashed=False, head=3.1):
        self.line(pts, col, lw, (0, (2.2, 1.8)) if dashed else "-")
        a, b = np.array(pts[-2], dtype=float), np.array(pts[-1], dtype=float)
        d = b - a
        d = d / np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        self.poly(
            [tuple(b), tuple(b - d * head + n * head * 0.52), tuple(b - d * head - n * head * 0.52)],
            col,
            col,
            0.2,
            3.6,
        )

    def prism(self, x, y, w, h, d, c, cube=False, slices=0):
        top = mix(c, "white", 0.36)
        side = mix(c, INK, 0.25)
        face = c
        if cube:
            face, top, side = CUBE_COLS
        dy = -d * 0.62
        self.poly([(x, y), (x + d, y + dy), (x + w + d, y + dy), (x + w, y)], top)
        self.poly([(x + w, y), (x + w + d, y + dy), (x + w + d, y + h + dy), (x + w, y + h)], side)
        self.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], face)
        if slices > 1:
            seam_col = mix(c, INK, 0.45)
            for k in range(1, slices):
                f = k / slices
                sx = x + w * f
                self.line([(sx, y), (sx, y + h)], seam_col, 0.42, z=4.5)
                self.line([(sx, y), (sx + d, y + dy)], seam_col, 0.42, z=4.5)

    def funnel(self, x, y, encoder=True, s="E", w=14.5, a=12.5, b=6.5):
        if not encoder:
            a, b = b, a
        self.poly([(x, y - a), (x + w, y - b), (x + w, y + b), (x, y + a)], "#22302F")
        self.t(x + w / 2.0, y, s, 8.8, bold=True, color="white")

    def tile(self, i, cx, cy, size):
        self.ax.imshow(
            self.tiles[i],
            extent=[cx - size / 2.0, cx + size / 2.0, cy + size / 2.0, cy - size / 2.0],
            interpolation="none",
            aspect="auto",
            zorder=4,
            resample=False,
        )
        self.box(cx - size / 2.0, cy - size / 2.0, size, size, "none", INK, 0.0, 0.80, z=5)

    def sphere(self, cx, cy, r):
        c = self.c[1]
        self.dot(cx, cy, r, mix(c, "white", 0.78), c, 0.78, z=5)
        for wr in (0.62, 1.32):
            self.ax.add_patch(Ellipse((cx, cy), wr * r, 2.0 * r, facecolor="none", edgecolor=c, lw=0.55, zorder=6))
        for dy in (-0.45, 0.0, 0.45):
            self.ax.add_patch(
                Ellipse(
                    (cx, cy + dy * r),
                    2.0 * r * np.sqrt(1.0 - dy * dy),
                    0.24 * r,
                    facecolor="none",
                    edgecolor=c,
                    lw=0.50,
                    zorder=6,
                )
            )

    def glyph(self, k, x, y, s=1.0, col=None):
        c = col or self.c[0]

        def ln(points, colour=INK, lw=0.95):
            self.line([(x + i * s, y + j * s) for i, j in points], colour, lw, z=5)

        if k == "skip":
            ln([(-9.2, 1.2), (9.2, 1.2)])
            for i in (-6.0, 1.2):
                self.box(x + i * s, y - 2.0 * s, 4.4 * s, 6.2 * s, mix(c, "white", 0.50), c, 0.7, 0.72, z=6)
            q = np.linspace(0.0, 1.0, 31)
            ln(list(zip(-8.2 + 16.4 * q, -1.0 - 6.2 * np.sin(np.pi * q))), c, 1.02)
        elif k == "attn":
            pts = [(-7.2, 3.0), (0.0, -5.0), (7.2, 3.0)]
            ln([pts[0], pts[1], pts[2], pts[0]], c, 1.02)
            for i, j in pts:
                self.dot(x + i * s, y + j * s, 2.1 * s, "white", c, 0.85, z=6)
        elif k == "bell":
            a = np.linspace(-9.2, 9.2, 36)
            ln([(-9.2, 4.0), (9.2, 4.0)], LINE, 0.60)
            ln(list(zip(a, 4.0 - 10.4 * np.exp(-a * a / 21.0))), c, 1.28)
        elif k == "tree":
            ln([(-8.2, 0.0), (-2.8, 0.0), (2.2, -5.0), (8.2, -5.0)], c, 1.02)
            ln([(-2.8, 0.0), (2.2, 5.0), (8.2, 5.0)], c, 1.02)
            for i, j in [(-8.2, 0.0), (8.2, -5.0), (8.2, 5.0)]:
                self.box(x + (i - 1.6) * s, y + (j - 1.6) * s, 3.2 * s, 3.2 * s, c, c, 0.35, 0.55, z=6)
        elif k == "grid":
            for i in range(3):
                for j in range(3):
                    self.box(
                        x + (i * 4.2 - 6.1) * s,
                        y + (j * 4.2 - 6.1) * s,
                        3.2 * s,
                        3.2 * s,
                        c if i == j else mix(c, "white", 0.70),
                        c,
                        0.12,
                        0.45,
                        z=6,
                    )
        elif k == "wave":
            a = np.linspace(-9.2, 9.2, 44)
            ln(list(zip(a, 4.2 * np.sin(0.52 * a))), c, 1.18)

    def draw_rich_line(self, x, y, parts, ha="left", gap=1.0):
        widths = []
        for s, sz, bold, italic, dy, col in parts:
            fp = TNR[(bold, italic)].copy()
            fp.set_size(sz)
            w = TextToPath().get_text_width_height_descent(s, fp, False)[0]
            widths.append(w)
        total = sum(widths) + gap * max(len(parts) - 1, 0)
        cur = x if ha == "left" else (x - total / 2.0 if ha == "center" else x - total)
        for (s, sz, bold, italic, dy, col), w in zip(parts, widths):
            self.t(cur, y + dy, s, sz, bold=bold, italic=italic, ha="left", color=col)
            cur += w + gap

    def top(self):
        p = self.p
        # L0 Title Strip with >= 4.5 pt top margin
        self.t(
            5.0,
            13.5,
            "Physics-factorized carbon stock" if p == 1 else "Mass-conserving carbon flux",
            13.6,
            bold=True,
            ha="left",
        )
        self.t(W - 5.0, 14.0, "Figure S3" if p == 1 else "Extended Data Fig. 3", 9.0, ha="right", color=GRAY)
        self.line([(5.0, 22.8), (W - 5.0, 22.8)], INK, 0.90)

        top_y = 26.8
        bot_y = 240.5  # 213.7 pt upper band
        self.model(58.0 if p == 2 else 52.5, 240.5, top_y, bot_y)
        self.readout(246.0, W - 5.0, top_y, 181.5)
        self.objective(246.0, W - 5.0, 186.0, bot_y)
        return bot_y

    def model(self, x, right, top, bot):
        p = self.p
        self.zone("A", x, top, right - x, bot - top, "Static distillation" if p == 1 else "Coordinate-free encoding")

        # 4 tightly stacked real RS input thumbnails (53 pt pitch -> zero collisions, full band height!)
        size = 38.5 if p == 1 else 36.5
        ix = 24.5 if p == 1 else 34.8
        ys = [48.5, 101.5, 154.5, 207.5]

        if p == 2:
            tx_line = 9.8
            t_mid = 101.5
            self.line([(tx_line, ys[0] - 17.5), (tx_line, t_mid - 13.5)], GRAY, 0.78)
            self.arrow([(tx_line, t_mid + 13.5), (tx_line, ys[-1] + 17.5)], GRAY, 0.78, head=3.2)
            self.t(tx_line, t_mid, "time", 8.2, italic=True, rot=90, color=GRAY)

        labels = (
            ["AlphaEarth", "Sentinel-1", "Sentinel-2", "3D LiDAR"]
            if p == 1
            else ["2006 EVI/GPP", "2013 Loss/fire", "2017 VPD", "2021 VCF"]
        )

        ty = [top + 69.5, top + 148.5]
        tx = x + (14.5 if p == 2 else 15.5)
        ex = tx + 32.5
        cx = x + (98.5 if p == 2 else 101.0)
        cy = top + 109.0

        for i, y in enumerate(ys):
            self.tile(i, ix, y, size)
            self.t(ix, y + size / 2.0 + 6.5, labels[i], 7.7, bold=(p == 1))
            if p == 1 and i == 3:
                self.arrow(
                    [(ix + size / 2.0 + 1.0, y), (x + 4.5, y), (x + 4.5, bot - 17.5), (cx, bot - 17.5), (cx, cy + 44.0)],
                    self.c[3],
                    0.85,
                    True,
                )
            elif p == 2:
                spine = x + 4.2
                self.line([(ix + size / 2.0 + 1.0, y), (spine, y)], LINE, 0.68)
                if i == 3:
                    self.line([(spine, ys[0]), (spine, y)], LINE, 0.68)
                    for target in ty:
                        self.arrow([(spine, target), (tx - 1.5, target)], LINE, 0.76)
            else:
                yy = ty[0] if i < 2 else ty[1]
                off = x + 3.5 + i * 2.0
                self.arrow([(ix + size / 2.0 + 1.0, y), (off, y), (off, yy), (tx - 1.5, yy)], LINE, 0.76)

        # Balanced sculptural multi-slice 3D input tensors (19 x 35, d = 8.5 -> ratio 1:1.84)
        for j, y in enumerate(ty):
            self.prism(tx, y - 17.5, 19.0, 35.0, 8.5, self.c[j], slices=3)
            self.arrow([(tx + 28.0, y), (ex - 1.2, y)])
            self.funnel(ex, y, encoder=True, s="E", w=14.5, a=12.5, b=6.5)
            self.arrow([(ex + 15.0, y), (ex + 17.5, y), (cx - 27.0, cy + (-13.0 if j == 0 else 13.0))])
            top_lbl = [["Structure", "Trait"], ["16 yr", "Biophysical"]][p - 1][j]
            bot_lbl = [["AE · SAR · DEM", "S2 · BioClim"], ["Annual series", "Site features"]][p - 1][j]
            self.t(tx + 14.5, y - 28.5, top_lbl, 8.7, bold=True)
            self.t(tx + 15.0, y + 26.0, bot_lbl, 7.6, color=GRAY)

        # Subtle methodological discipline badge filling upper-right Zone A cleanly (non-redundant)
        badge_x = cx + 22.0
        badge_txt = "Coordinate-free" if p == 1 else "16-yr causal window"
        bw_badge = 72.0 if p == 1 else 82.0
        self.box(badge_x - bw_badge / 2.0, top + 27.0, bw_badge, 14.0, "white", "#AFC5DA", r=7.0, lw=0.65, z=3)
        self.t(badge_x, top + 34.0, badge_txt, 7.8, bold=True, color=GRAY)

        # Rich Central Model Bulk (53 x 86) with 3 chunky balanced 3D slabs
        self.box(cx - 26.5, cy - 43.0, 53.0, 86.0, "white", "#7C92A8", 6.5, 0.85, (0, (2.5, 1.8)), z=3.8)
        for j in range(3):
            self.prism(cx - 18.0 + 11.2 * j, cy - 31.0 + 2.0 * j, 8.2, 28.5, 4.8, self.c[[0, 2, 1][j]])
        bulk = ["5-Seed", "Distiller"] if p == 1 else ["Coupled", "Temporal", "Bulk"]
        y_bulk_start = cy + (13.0 if p == 1 else 9.0)
        for i, s in enumerate(bulk):
            self.t(cx, y_bulk_start + i * 10.6, s, 8.9, bold=True)

        # Balanced sculptural Output Feature Block + True 1:1 Bottleneck Cube (19 x 19, d = 9)
        out = right - 54.0
        self.arrow([(cx + 26.5, cy), (out - 1.2, cy)])
        self.prism(out, cy - 16.0, 10.8, 32.0, 5.8, self.c[3], slices=2)
        cube_x = right - 31.5
        self.arrow([(out + 17.2, cy), (cube_x - 1.4, cy)])
        self.prism(cube_x, cy - 9.5, 19.0, 19.0, 9.0, self.c[2], cube=True)
        self.t(cube_x + 11.5, cy + 21.0, "S, ρ, σ" if p == 1 else "P, M", 9.6, bold=True, italic=True)

        if p == 2:
            mx = cx + 8.0
            for j in range(10):
                self.box(mx - 28.5 + j * 5.8, bot - 24.5, 4.4, 5.8, self.c[0] if j < 8 else "white", GRAY, 0.0, 0.50)
            self.t(mx, bot - 10.0, "Causal mask ≤ t₂", 8.1, color=GRAY)
        else:
            self.t(cx + 12.0, bot - 9.5, "LiDAR supervision (239k cells)", 8.1, color=GRAY)

        self.latent = (cube_x + 28.0, cy - 3.0)

    def readout(self, x, right, top, bot):
        p = self.p
        self.zone("B", x, top, right - x, bot - top, "Factorized readout" if p == 1 else "Conserved readout")

        # 3 crisply spaced 34.5 pt real RS output thumbnails (47.5 pt pitch -> 0 image collisions, inside Zone B!)
        size = 34.5
        yrows = [58.5, 106.0, 153.5]
        mid = yrows[1]
        box_x = x + 5.5
        box_w, box_h = 104.0, 120.0
        opx = box_x + box_w / 2.0
        opy = mid + 5.5

        self.box(box_x, opy - box_h / 2.0, box_w, box_h, "white", "#7A9D8A", 6.5, 0.85, (0, (2.2, 1.8)), z=2.0)
        lx, ly = self.latent
        self.line([(lx, ly - 10.0), (box_x, opy - box_h / 2.0 + 4.0)], LINE, 0.72, (0, (2.2, 1.8)))
        self.line([(lx, ly + 10.5), (box_x, opy + box_h / 2.0 - 4.0)], LINE, 0.72, (0, (2.2, 1.8)))

        if p == 1:
            self.draw_rich_line(
                opx,
                opy - 45.0,
                [("S × ρₖ", 10.5, True, True, 0.0, INK), ("= AGB", 10.3, True, False, 0.0, INK)],
                ha="center",
                gap=2.2,
            )
            self.prism(opx - 35.5, opy - 25.0, 20.0, 22.0, 7.8, self.c[0], slices=2)
            self.prism(opx + 11.0, opy - 25.0, 20.0, 22.0, 7.8, self.c[2], slices=2)
            self.t(opx - 25.5, opy - 14.0, "S", 10.6, bold=True, italic=True, color=INK)
            self.t(opx + 21.0, opy - 14.0, "ρₖ", 10.2, bold=True, italic=True, color=INK)
            self.t(opx - 0.5, opy - 14.0, "×", 12.2, bold=True)
            # Crisp wireframe sphere (r=13 pt) with wide breathing space before sigma + log-space UQ
            self.sphere(opx - 24.5, opy + 29.0, 12.8)
            self.t(opx + 18.0, opy + 22.5, "σ", 12.4, bold=True, italic=True)
            self.t(opx + 18.0, opy + 37.5, "log-space UQ", 7.8, color=GRAY)
        else:
            self.t(opx, opy - 47.5, "Non-negative Softplus", 9.6, bold=True)
            for j, cc in enumerate([self.c[2], self.c[1]]):
                xx = opx - 22.0 + 44.0 * j
                self.poly(
                    [(xx - 10.0, opy - 13.0), (xx, opy - 37.0), (xx + 10.0, opy - 13.0)],
                    mix(cc, "white", 0.28),
                    cc,
                    0.75,
                    4.5,
                )
                self.ax.add_patch(Ellipse((xx, opy - 13.0), 20.0, 5.8, facecolor=cc, edgecolor=INK, lw=0.60, zorder=5))
            self.t(opx, opy + 0.5, "P ≥ 0,  M ≥ 0", 9.6, bold=True, italic=True)
            self.prism(opx - 45.5, opy + 15.5, 86.0, 34.5, 5.5, mix(self.c[2], "white", 0.82))
            self.draw_rich_line(
                opx - 2.5,
                opy + 25.0,
                [("Net =", 9.6, True, False, 0.0, INK), ("P − M", 9.8, True, True, 0.0, INK)],
                ha="center",
                gap=2.2,
            )
            self.draw_rich_line(
                opx - 2.5,
                opy + 40.0,
                [("Turnover =", 9.3, True, False, 0.0, INK), ("P + M", 9.6, True, True, 0.0, INK)],
                ha="center",
                gap=2.0,
            )

        decx = box_x + box_w + 8.5
        mapx = right - 22.5
        for j, yy in enumerate(yrows):
            self.arrow(
                [
                    (box_x + box_w, opy + (-18.0 + j * 18.0)),
                    (box_x + box_w + 4.2, opy + (-18.0 + j * 18.0)),
                    (box_x + box_w + 4.2, yy),
                    (decx - 1.0, yy),
                ],
                GRAY,
                0.76,
            )
            self.funnel(decx, yy, encoder=False, s=["D₁", "D₂", "D₃"][j], w=14.0, a=11.5, b=6.0)
            self.arrow([(decx + 14.5, yy), (mapx - size / 2.0 - 1.2, yy)], INK, 0.80)
            self.tile(4 + j, mapx, yy, size)
            ly_txt = yy + size / 2.0 + 6.4
            if p == 1:
                if j == 0:
                    self.draw_rich_line(mapx, ly_txt, [("Height", 7.8, False, False, 0.0, INK), ("Ĥ", 8.0, False, True, 0.0, INK)], ha="center", gap=1.6)
                elif j == 1:
                    self.t(mapx, ly_txt, "AGB proxy", 7.8)
                else:
                    self.draw_rich_line(mapx, ly_txt, [("Uncert.", 7.8, False, False, 0.0, INK), ("σ", 8.1, False, True, 0.0, INK)], ha="center", gap=1.6)
            else:
                if j == 0:
                    self.draw_rich_line(mapx, ly_txt, [("Gain", 7.8, False, False, 0.0, INK), ("P", 8.0, False, True, 0.0, INK)], ha="center", gap=1.6)
                elif j == 1:
                    self.draw_rich_line(mapx, ly_txt, [("Mort.", 7.8, False, False, 0.0, INK), ("M", 8.0, False, True, 0.0, INK)], ha="center", gap=1.6)
                else:
                    self.t(mapx, ly_txt, "Turnover", 7.8)

    def intervals(self, x, y, w):
        for n, yy in [(1.0, y), (0.70, y + 6.0)]:
            l = x - w * n / 2.0
            r = x + w * n / 2.0
            self.line([(l, yy), (r, yy)], self.c[0] if n == 1.0 else self.c[2], 1.55)
            for xx in (l, r):
                self.line([(xx, yy - 2.4), (xx, yy + 2.4)], GRAY, 0.75)
        self.dot(x, y + 3.0, 2.3, INK)

    def knee(self, x, y, w, h):
        self.line([(x, y - h), (x, y), (x + w, y)], LINE, 0.80)
        data = np.genfromtxt(
            FLUX / "phase1_coupled_flux_prototype/results/phase1_lambda_pareto_frontier.csv",
            delimiter=",",
            names=True,
        )
        local = data[data["lambda_net"] <= 1.0]
        xp = x + 4.5 + (w - 9.0) * local["lambda_net"]
        yp = y - 4.5 - (h - 9.0) * (local["Net_r2"] - 0.42) / 0.06
        self.line(list(zip(xp, yp)), self.c[2], 1.45)
        for xx, yy, k in zip(xp, yp, local["lambda_net"]):
            self.dot(xx, yy, 3.3 if k == 0.25 else 1.85, self.c[1] if k == 0.25 else self.c[2], INK, 0.50)

    def objective(self, x, right, top, bot):
        p = self.p
        w = right - x
        self.zone("C", x, top, w, bot - top, "Calibrated objective" if p == 1 else "Coupled objective")
        if p == 1:
            gx = x + 31.0
            base = bot - 12.0
            self.line([(gx - 23.0, base), (gx + 23.0, base)], LINE, 0.65)
            a = np.linspace(-20.0, 20.0, 60)
            self.line(list(zip(gx + a, base - 22.0 * np.exp(-0.5 * (a / 4.8) ** 2))), self.c[0], 1.35, z=5)
            self.line(list(zip(gx + a, base - 13.0 * np.exp(-0.5 * (a / 9.2) ** 2))), self.c[3], 1.35, z=5)
            self.t(gx, base + 6.0, "β-NLL", 7.6, bold=True, color=GRAY)

            rx = x + 61.0
            self.draw_rich_line(
                rx,
                top + 24.5,
                [
                    ("sᵢ", 9.6, True, True, 0.0, INK),
                    ("= |ln", 9.3, True, False, 0.0, INK),
                    ("y", 9.6, True, True, 0.0, INK),
                    ("− ln", 9.3, True, False, 0.0, INK),
                    ("ŷ", 9.6, True, True, 0.0, INK),
                    ("| /", 9.3, True, False, 0.0, INK),
                    ("σᵢ", 9.6, True, True, 0.0, INK),
                ],
                ha="left",
                gap=1.4,
            )
            self.intervals(rx + 22.0, top + 38.5, 40.0)
            self.t(rx + 48.0, top + 41.5, "90% / 95% conformal", 8.3, ha="left", color=INK)
        else:
            self.knee(x + 10.0, bot - 12.0, 76.0, 25.5)
            self.t(x + 48.0, bot - 5.5, "λ", 7.6, italic=True, color=GRAY)
            rx = x + 94.0
            self.draw_rich_line(
                rx,
                top + 23.5,
                [
                    ("L", 10.6, True, True, 0.0, INK),
                    ("P", 7.5, True, False, 2.5, INK),
                    ("+", 9.8, True, False, 0.0, INK),
                    ("L", 10.6, True, True, 0.0, INK),
                    ("M", 7.5, True, False, 2.5, INK),
                    ("+ λ", 9.8, True, True, 0.0, INK),
                    ("L", 10.6, True, True, 0.0, INK),
                    ("Net", 7.5, True, False, 2.5, INK),
                ],
                ha="left",
                gap=1.6,
            )
            self.box(rx, top + 33.5, 45.0, 14.5, mix(self.c[1], "white", 0.80), self.c[1], r=3.0, lw=0.70, z=3)
            self.t(rx + 22.5, top + 40.8, "λ = 0.25", 9.5, bold=True, italic=True)
            self.t(rx + 50.0, top + 40.8, "Pareto knee", 8.2, ha="left", color=GRAY)

    def pathways(self, x, right, top, bot):
        p = self.p
        w = right - x
        self.zone("D", x, top, w, bot - top, "Parallel pathways (internal operators)")

        # Wide spacious pathway rows with 100% Times New Roman internal operator chips (zero missing glyphs!)
        bw = 204.0 if p == 1 else 222.0
        if p == 1:
            rows = [
                ("ResMLP", "skip", [("LN", 19.0), ("MLP", 26.0), ("Skip +", 32.0)]),
                ("Gated Attn", "attn", [("Query", 28.0), ("Gate ×", 33.0), ("Fusion", 30.0)]),
                ("Wood Trait", "tree", [("S2 SWIR", 36.0), ("BioClim", 33.0), ("ρₖ Head", 31.0)]),
                ("β-NLL UQ", "bell", [("Log-Var", 34.0), ("β = 0.5", 31.0), ("σ Head", 30.0)]),
            ]
            first = top + 27.5
            step = 20.5
            hh = 17.5
        else:
            rows = [
                ("Causal TCN", "grid", [("d = 1,2,4", 37.0), ("Dual-Q", 34.0), ("h(t₂)", 24.0)]),
                ("Fourier ResNet", "wave", [("Periodic γ", 40.0), ("SwiGLU", 33.0), ("Skip +", 29.0)]),
                ("Vector GBDT", "tree", [("Coupled", 35.0), ("Diag Hess", 40.0), ("exp(·)", 26.0)]),
            ]
            first = top + 32.5
            step = 27.0
            hh = 23.0

        ys = [first + i * step for i in range(len(rows))]
        for i, ((name, icon, chips), yy) in enumerate(zip(rows, ys)):
            col = self.c[i]
            self.box(x + 6.0, yy - hh / 2.0, bw, hh, "white", mix(col, INK, 0.20), 2.0, 0.80)
            self.box(x + 6.0, yy - hh / 2.0, 3.0, hh, col, z=3)
            self.glyph(icon, x + 20.5, yy, 0.88 if p == 1 else 1.02, col)
            self.t(x + 33.5, yy, name, 8.6 if p == 1 else 8.8, bold=True, ha="left")

            total_cw = sum(cw for _, cw in chips) + 7.2 * (len(chips) - 1)
            cur_x = (x + 6.0 + bw - 5.0) - total_cw
            ch_h = hh - 4.8
            for c_idx, (ctxt, cw) in enumerate(chips):
                self.chip(
                    cur_x + cw / 2.0,
                    yy,
                    cw,
                    ch_h,
                    ctxt,
                    col,
                    size=7.5,
                    italic=(ctxt in {"d = 1,2,4", "h(t₂)", "exp(·)", "β = 0.5"}),
                )
                if c_idx < len(chips) - 1:
                    self.arrow([(cur_x + cw + 0.6, yy), (cur_x + cw + 6.7, yy)], GRAY, 0.65, head=2.2)
                cur_x += cw + 7.2

        start = x + 6.0 + bw
        node = right - (38.0 if p == 1 else 21.5)
        mid = ys[1]
        joint = (start + node) / 2.0 - (1.5 if p == 2 else 0.0)
        if p == 1:
            junc = ys[0] + step * 0.5
            for yy in ys[:2]:
                self.line([(start, yy), (joint - 6.0, yy), (joint - 6.0, junc)], LINE, 0.78)
            self.arrow([(joint - 6.0, junc), (node - 12.0, junc), (node - 7.0, mid - 7.5)], GRAY, 0.78)
            self.t(joint + 2.0, junc - 6.2, "S", 9.4, bold=True, italic=True)
            self.arrow([(start, ys[2]), (node - 12.0, ys[2]), (node - 7.0, mid + 7.5)], GRAY, 0.78)
            self.t(joint - 4.5, ys[2] - 7.0, "ρₖ", 9.4, bold=True, italic=True)
        else:
            for yy in ys[:3]:
                self.line([(start, yy), (joint, yy), (joint, mid)], LINE, 0.78)
            self.arrow([(joint, mid), (node - 11.2, mid)], INK, 0.82)

        self.dot(node, mid, 10.6 if p == 2 else 9.6, "white", INK, 0.92)
        self.t(node, mid, "×" if p == 1 else "⅓Σ", 11.2 if p == 1 else 9.4, bold=True)
        if p == 1:
            self.arrow([(node + 9.6, mid), (node + 15.5, mid)], GRAY, 0.78)
            self.t(node + 17.5, mid, "AGB", 9.0, bold=True, ha="left")
            self.arrow([(start, ys[3]), (node - 8.0, ys[3])], self.c[3], 0.80, True)
            self.t(node, ys[3], "σ", 10.4, bold=True, italic=True)
        else:
            # Place (P, M) cleanly centered under ⅓Σ with zero wire touch
            self.t(node + 1.5, mid + 19.5, "(P, M)", 9.2, bold=True, italic=True)

        legy = bot - 8.5
        leg_items = (
            [("Residual", "skip"), ("Attention", "attn"), ("Density", "tree")]
            if p == 1
            else [("Dilation", "grid"), ("Attention", "attn"), ("Residual", "skip")]
        )
        for i, (s, k) in enumerate(leg_items):
            xx = x + 16.0 + i * ((w - 20.0) / 3.0)
            self.glyph(k, xx, legy, 0.68, self.c[i])
            self.t(xx + 12.0, legy, s, 7.9, ha="left", color=GRAY)

    def radial(self, x, right, top, bot):
        p = self.p
        w = right - x
        mid = x + w / 2.0
        self.zone("E", x, top, w, bot - top, "Transfer & MRV" if p == 1 else "Diagnostics & MRV")
        top_y = top + 31.0
        cy = top + 69.5
        base = top + 97.5
        left = x + w * 0.265
        right_c = x + w * 0.735
        names = (
            [("3D LiDAR", "Teacher"), ("Satellite", "Student"), ("Sparse field (k = 4)",)]
            if p == 1
            else [("L2-SP", "Transfer"), ("Shock", "Probes"), ("Covariance MRV",)]
        )

        for j, xx in enumerate([left, right_c, mid]):
            yy = top_y if j < 2 else base
            if j < 2:
                xx1 = xx + (mid - xx) * 0.14
                yy1 = yy + 22.5
                a = (xx1, yy1)
                b = (mid + (-10.5 if j == 0 else 10.5), cy - 7.5)
                self.arrow([a, b] if j == 0 else [b, a], self.c[j], 0.96, head=3.3)
                for n in range(3):
                    t = (n + 1) / 4.0
                    xx2 = xx1 + (b[0] - xx1) * t
                    yy2 = yy1 + (b[1] - yy1) * t
                    self.box(xx2 - 2.2, yy2 - 2.2, 4.4, 4.4, mix(self.c[j], "white", 0.16 * n), "white", 0.0, 0.40, z=5)
            else:
                self.arrow([(mid, cy + 10.5), (mid, base - 8.8)], self.c[2], 0.92, head=3.3)
                for n in range(3):
                    self.box(mid - 10.2 + 7.2 * n, cy + 13.0, 4.4, 4.4, mix(self.c[2], "white", 0.16 * n), "white", 0.0, 0.40, z=5)

            ww = min(w * 0.44, 72.0) if j < 2 else min(w - 14.0, 126.0)
            hh = 22.0 if j < 2 else 16.5
            self.box(xx - ww / 2.0, yy - hh / 2.0, ww, hh, "white", mix(self.c[j], INK, 0.18), hh / 2.0, 0.80, z=2.5)
            for n, word in enumerate(names[j]):
                self.t(xx, yy + (n - 0.5) * 10.2 if j < 2 else yy, word, 8.3, bold=True)

            dy_det = yy + hh / 2.0 + 6.5
            if p == 1:
                if j == 0:
                    self.t(xx, dy_det, "239k cells", 7.8, color=GRAY)
                elif j == 1:
                    self.t(xx, dy_det, "Wall-to-wall", 7.8, color=GRAY)
                else:
                    self.t(xx, dy_det, "ART TREES v2.0 · Verra VM0047", 7.8, bold=True, color=INK)
            else:
                if j == 0:
                    self.t(xx, dy_det, "92.7% @ 50 blk", 7.6, bold=True, color=INK)
                elif j == 1:
                    self.t(xx, dy_det, "1–5 / 3–8 yr · 0.913", 7.5, color=GRAY)
                else:
                    self.draw_rich_line(
                        xx,
                        dy_det,
                        [
                            ("M", 7.9, True, True, 0.0, INK),
                            ("646 vs", 7.8, True, False, 0.0, INK),
                            ("P", 7.9, True, True, 0.0, INK),
                            ("295 km · ART / Verra", 7.8, False, False, 0.0, GRAY),
                        ],
                        ha="center",
                        gap=1.6,
                    )

        self.prism(mid - 10.5, cy - 7.5, 16.5, 16.5, 7.8, self.c[0], cube=True)

    def draw(self, out_path: Path):
        bot_top = self.top()
        low_top = bot_top + 5.0
        low_bot = H - 30.5
        self.pathways(5.0, 275.0, low_top, low_bot)
        self.radial(280.5, W - 5.0, low_top, low_bot)

        foot = H - 26.0
        self.line([(5.0, foot), (W - 5.0, foot)], INK, 0.78)
        if self.p == 1:
            lines = [
                "Bavarian Forest and Sepilok  ·  10 m cells  ·  2 × 2 km windows",
                "Inputs show canopy composites and surface relief. The biomass proxy is predicted height raised to 1.15.",
            ]
        else:
            lines = [
                "Eastern North America  ·  32–38.5° N, 80–88° W  ·  0.5° grid",
                "Inputs show annual forcing. Outputs show multi-year flux. Pale cells fall outside sampled coverage.",
            ]
        self.t(5.0, foot + 8.0, lines[0], 8.3, bold=True, ha="left")
        self.t(5.0, foot + 18.0, lines[1], 7.8, ha="left", color=GRAY)

        title = [
            "Physics-factorized carbon stock distillation",
            "Coordinate-free mass-conserving temporal carbon flux",
        ][self.p - 1]
        self.fig.savefig(
            out_path,
            metadata={"Title": title, "Author": None, "Creator": None, "Producer": None, "CreationDate": None},
        )
        plt.close(self.fig)
        return out_path, self.zone_rects


def compute_6dim_metrics(pdf_path: Path, zone_rects: dict[str, tuple[float, float, float, float]]) -> dict:
    import pymupdf as fitz

    with fitz.open(pdf_path) as doc:
        pg = doc[0]
        pix = pg.get_pixmap(dpi=150, alpha=False, colorspace=fitz.csRGB)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        sx, sy = pix.width / pg.rect.width, pix.height / pg.rect.height

        pure_white = (arr[:, :, 0] > 250) & (arr[:, :, 1] > 250) & (arr[:, :, 2] > 250)
        outer_white_pct = round(100.0 * float(pure_white.mean()), 1)

        zone_density = {}
        zone_area_share = {}
        total_zone_area = sum(w * h for _, _, w, h in zone_rects.values())
        for k, (x, y, w, h) in zone_rects.items():
            x0, y0 = int(round(x * sx)), int(round(y * sy))
            x1, y1 = int(round((x + w) * sx)), int(round((y + h) * sy))
            crop = arr[y0:y1, x0:x1]
            bg = np.median(crop.reshape(-1, 3), axis=0)
            dist = np.abs(crop.astype(float) - bg).max(axis=-1)
            zone_density[k] = round(100.0 * float((dist > 14.0).mean()), 1)
            zone_area_share[k] = round(100.0 * (w * h) / total_zone_area, 1)

        spans = [
            s
            for b in pg.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]
            for ln in b.get("lines", [])
            for s in ln["spans"]
            if s["text"].strip()
        ]
        sizes = [round(float(s["size"]), 1) for s in spans]
        return {
            "aspect_W_over_H": round(pg.rect.width / pg.rect.height, 2),
            "outer_pure_white_pct": outer_white_pct,
            "zone_area_share_pct": zone_area_share,
            "zone_internal_ink_density_pct": zone_density,
            "font_pt_tiers": {
                "L0_title_ge13": sum(z >= 13.0 for z in sizes),
                "L1_focal_9_5_to_12_9": sum(9.5 <= z < 13.0 for z in sizes),
                "L2_module_8_4_to_9_4": sum(8.4 <= z < 9.5 for z in sizes),
                "L3_detail_7_5_to_8_3": sum(z < 8.4 for z in sizes),
            },
        }


if __name__ == "__main__":
    import subprocess
    import sys

    targets = []
    metrics_all = {}
    for p, loader in [(1, load_stock), (2, load_flux)]:
        tiles, _ = loader()
        out_pdf = OUT / f"Paper{p}_AlphaEarth_Arch_A_CCFA.pdf"
        _, zrects = CCFALandscapePlate(p, tiles).draw(out_pdf)
        targets.append(str(out_pdf))
        metrics_all[out_pdf.name] = compute_6dim_metrics(out_pdf, zrects)

    auditor = Path(r"audit_vector_figures.py")
    cmd = [
        sys.executable,
        "-B",
        str(auditor),
        *targets,
        "--expected-images",
        "7",
        "--min-font",
        "7.5",
        "--width-mm",
        "159.20",
        "--render-png",
    ]
    res = subprocess.run(cmd, check=False)
    print("\n=== 6-DIMENSION VISUAL ARCHITECTURE METRICS ===")
    print(json.dumps(metrics_all, indent=2))
    raise SystemExit(res.returncode)
