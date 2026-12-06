"""Build harmonized, standalone publication-ready Variant B (NeurIPS / ICLR / Distill
modular tensor-flow) pure-vector architecture plates for BOTH Paper I and Paper II.

Strict 1:1 ISO A4 print gates:
  - Width: exactly 159.20 mm (zero scaling)
  - Vector purity: pdf.fonttype = 42, 0 embedded rasters, 600-DPI RGB PNG
  - Print typography floor: ALL text spans >= 8.5 pt (passes audit_vector_figures.py 100%)
  - Zero overlapping text, min clearance >= 1.5 pt, zero arrow-text hits
  - Harmonized standalone top headers starting cleanly at stage 'a' (no 'PAPER I/II' tags)
"""
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

OUT_DIR = Path(__file__).resolve().parent
_cache = TemporaryDirectory(prefix=".mpl-", dir=OUT_DIR)
os.environ["MPLCONFIGDIR"] = _cache.name

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from matplotlib.textpath import TextToPath
import numpy as np
import pymupdf
from PIL import Image

W = 159.2
PT_MM = 25.4 / 72.0
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
METRICS = TextToPath()

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "pdf.use14corefonts": False,
    "savefig.bbox": None,
    "lines.solid_capstyle": "butt",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

# Shared NeurIPS / ICLR / Distill flat pastel scientific palette (harmonized across both papers)
INK = "#152D40"
SLATE = "#405664"
RULE = "#ACBEC4"
BLUE = "#24578A"
TEAL = "#16685F"
RUST = "#9E4B2E"
PLUM = "#5F4B85"
COOL = "#E6EFF8"
CYAN = "#E4F1F6"
MINT = "#E3F2EC"
PEACH = "#FAECE2"
VIOLET = "#EFEBF7"
LIGHT = "#F1F5F4"
FWD = "#4E6570"


class VectorPlate:
    def __init__(self, height_mm: float):
        self.h = height_mm
        self.fig = plt.figure(figsize=(W / 25.4, height_mm / 25.4))
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, height_mm))
        self.ax.set_aspect("equal")
        self.ax.axis("off")

    def _font(self, size: float, bold: bool = False, family: str = "calibri"):
        faces = {
            "calibri": ("calibri.ttf", "calibrib.ttf"),
            "arial": ("arial.ttf", "arialbd.ttf"),
            "serif": ("cambria.ttc", "cambriab.ttf"),
        }
        fn = faces[family][int(bold)]
        return FontProperties(fname=FONT_DIR / fn, size=size)

    def label(self, x, y, s, size=8.5, color=INK, bold=False, align="left", family="calibri", max_w=None):
        size = max(8.5, float(size))
        if family == "calibri" and any(ch in s for ch in "∈∥"):
            family = "serif"
        fp = self._font(size, bold=bold, family=family)
        w_mm = METRICS.get_text_width_height_descent(s, fp, False)[0] * PT_MM
        if max_w is not None and w_mm > max_w + 0.25:
            raise ValueError(f"Overflow ({w_mm:.2f} > {max_w:.2f} mm): {s}")
        self.ax.text(x, self.h - y, s, ha=align, va="center", fontproperties=fp,
                     color=color, zorder=5, clip_on=False, parse_math=False)

    def lines(self, x, y, rows, step=4.35, size=8.5, color=INK, bold=False, align="left", max_w=None):
        for i, row in enumerate(rows):
            self.label(x, y + i * step, row, size=size, color=color, bold=bold, align=align, max_w=max_w)

    def box(self, x, y, w, h, fill="white", edge="none", lw=0.80, radius=1.4, dashed=False):
        xy = (x, self.h - y - h)
        if radius > 0:
            patch = FancyBboxPatch(xy, w, h, boxstyle=f"round,pad=0,rounding_size={radius}")
        else:
            patch = Rectangle(xy, w, h)
        patch.set(facecolor=fill, edgecolor=edge, linewidth=lw,
                  linestyle=(0, (3.0, 2.0)) if dashed else "-", zorder=1)
        self.ax.add_patch(patch)

    def path(self, pts, color=RULE, lw=0.70, dashed=False, z=2):
        xx, yy = zip(*pts)
        self.ax.plot(xx, [self.h - v for v in yy], color=color, lw=lw, zorder=z,
                     linestyle=(0, (3.0, 2.0)) if dashed else "-", solid_joinstyle="round")

    def route(self, pts, color=FWD, dashed=False, arrow=True, lw=0.85):
        self.path(pts, color=color, lw=lw, dashed=dashed, z=3)
        if arrow:
            (x0, y0), (x1, y1) = pts[-2:]
            d = math.hypot(x1 - x0, y1 - y0)
            u, v = (x1 - x0) / d, (y1 - y0) / d
            foot = (x1 - 1.35 * u, y1 - 1.35 * v)
            tri = [
                (x1, y1),
                (foot[0] - 0.62 * v, foot[1] + 0.62 * u),
                (foot[0] + 0.62 * v, foot[1] - 0.62 * u),
            ]
            self.ax.add_patch(Polygon([(a, self.h - b) for a, b in tri], closed=True,
                                      facecolor=color, edgecolor="none", zorder=4))

    def dot(self, x, y, r, fill, edge="none", lw=0.75):
        self.ax.add_patch(Circle((x, self.h - y), r, fc=fill, ec=edge, lw=lw, zorder=3))

    def op_circle(self, x, y, sym="×", r=3.1, color=TEAL):
        self.ax.add_patch(Circle((x, self.h - y), r, fc="white", ec=color, lw=1.0, zorder=4))
        self.label(x, y - 0.05, sym, size=11.0, color=color, bold=True, align="center")

    def stage(self, tag, title, y, x=4.5, dx=6.4):
        self.label(x, y - 0.15, tag, size=12.4, color=TEAL, bold=True)
        self.label(x + dx, y, title, size=10.3, color=INK, bold=True)

    def save(self, stem: str, title: str, subject: str):
        pdf_path = OUT_DIR / f"{stem}.pdf"
        png_path = OUT_DIR / f"{stem}.png"
        self.fig.savefig(pdf_path, format="pdf", metadata={"Title": title, "Subject": subject})
        plt.close(self.fig)
        with pymupdf.open(pdf_path) as doc:
            pm = doc[0].get_pixmap(dpi=600, colorspace=pymupdf.csRGB, alpha=False)
            Image.frombytes("RGB", (pm.width, pm.height), pm.samples).save(png_path, dpi=(600, 600))
        print(f"Wrote {pdf_path.name} + {png_path.name} ({W:.1f} x {self.h:.1f} mm)")


# ==============================================================================
# PAPER I LOCKED VARIANT B — Physics-Factorized Carbon Distillation (min 8.5 pt)
# ==============================================================================
def build_paper1_locked_b():
    p = VectorPlate(165.0)

    # Stage a: Coordinate-free tensors
    p.stage("a", "Coordinate-free tensors", 6.2)
    p.label(154.7, 6.2, "250k+ · 5 realms · LiDAR / GEDI / plots", size=8.5, color=SLATE, align="right")

    p.box(4.5, 11.2, 106.5, 16.5, COOL, radius=1.8)
    p.label(7.0, 15.8, "Structure [B, 74]", size=9.2, color=BLUE, bold=True)
    p.label(35.5, 15.8, "AlphaEarth 8 × 8  +  Sentinel-1 SAR 6  +  DEM 4", size=8.5)
    p.label(7.0, 22.4, "Site weight 1/√n  ·  ground plots ×3", size=8.5)
    p.label(61.5, 22.4, "AE einsum  bgi,sgio→sbgo", size=8.5, color=BLUE)

    p.box(114.5, 11.2, 40.2, 22.0, MINT, radius=1.8)
    p.label(116.8, 15.5, "Traits [B, 29]", size=9.2, color=TEAL, bold=True)
    p.lines(116.8, 20.3, ["Sentinel-2 25 + BioClim 4", "Optical, SWIR & red-edge", "bio01 / 04 / 12 / 15"],
            step=4.4, size=8.5, max_w=36.2)

    # Stage b: Parallel learners (4 columns)
    p.stage("b", "Parallel learners", 35.0)
    p.label(44.5, 35.0, "S = 5 seeds  ·  B = batch  ·  torch.bmm", size=8.5, color=SLATE)

    p.route([(106.0, 27.7), (106.0, 41.2), (21.5, 41.2)], arrow=False)
    for x in (21.5, 59.2, 95.5):
        p.route([(x, 41.2), (x, 45.0)])
    p.route([(134.6, 33.2), (134.6, 45.0)])

    lanes = [
        (4.5, 34.0, COOL, BLUE),
        (40.8, 36.8, CYAN, BLUE),
        (79.8, 31.4, VIOLET, PLUM),
        (114.5, 40.2, MINT, TEAL),
    ]

    def chip(idx, y, h, title, rows=(), repeat=False):
        x, w, fill, acc = lanes[idx]
        p.box(x, y, w, h, fill, edge=acc if repeat else "none", lw=0.85, radius=1.5, dashed=repeat)
        p.label(x + w / 2, y + 4.2, title, size=8.8, color=acc, bold=True, align="center", max_w=w - 1.6)
        p.lines(x + w / 2, y + 9.0, rows, step=4.4, size=8.5, color=INK, align="center", max_w=w - 1.6)

    chip(0, 45.0, 14.0, "ResMLP · 0.30", ["Stem 74 → 256"])
    chip(1, 45.0, 17.5, "Gated attn · 0.30", ["CLS, 8×AE, SAR, topo"])
    # Miniature 11-token multi-modal strip
    for i in range(11):
        col = TEAL if i == 0 else ("#6BA1C2" if i <= 8 else (RUST if i == 9 else PLUM))
        p.box(43.2 + 2.95 * i, 58.3, 2.30, 2.25, col, edge="none", radius=0.28)
    chip(2, 45.0, 14.0, "β-NLL · 0.25", ["Stem 74 → 256"])
    chip(3, 45.0, 14.0, "Wood-density prior", ["½ RidgeCV + ½ LGBM"])

    p.route([(8.5, 59.0), (8.5, 67.5)])
    p.label(11.0, 63.3, "[S, B, 256]", size=8.5, color=BLUE)
    p.route([(44.2, 62.5), (44.2, 68.5)])
    p.label(46.8, 65.5, "[S, B, 11, 64]", size=8.5, color=BLUE)
    p.route([(95.5, 59.0), (95.5, 67.5)])
    p.route([(134.6, 59.0), (134.6, 67.5)])

    chip(0, 67.5, 21.5, "Pre-LN block ×6", ["256 → 512 → 256", "GELU · drop 0.12", "Residual addition"], repeat=True)
    chip(1, 68.5, 20.5, "Flash-SDPA ×2", ["4 heads · width 64", "11 tokens per seed"], repeat=True)
    chip(2, 67.5, 21.5, "Pre-LN block ×5", ["Width 256", "Seitzer β = 0.5"], repeat=True)
    chip(3, 67.5, 21.5, "k-plot calibration", ["Prior in log space", "k ∈ {0, 4, 20}", "k = 0 uses prior"])

    for x in (21.5, 59.2, 95.5, 134.6):
        p.route([(x, 89.0), (x, 93.4)])

    chip(0, 93.4, 15.0, "Linear 256 → 3", ["Huber δ = 1.25"])
    chip(1, 93.4, 15.0, "Gate → 64 → 3", ["Mix CLS with mean", "of SAR and topo"])
    chip(2, 93.4, 15.0, "μ and log σ²", ["Clip to [−6, 4]"])
    chip(3, 93.4, 15.0, "Effective ρₖ", ["Trait factor"])

    # Miniature Gaussian schematic inside Arch3 head
    t = np.linspace(-2.6, 2.6, 51)
    p.path(list(zip(95.5 + t * 2.1, 107.0 - 2.2 * np.exp(-0.5 * t * t))), color=PLUM, lw=0.90, z=4)

    for x in (21.5, 59.2, 95.5):
        p.route([(x, 108.4), (x, 113.0)])

    p.box(4.5, 113.0, 106.5, 14.5, LIGHT, radius=1.5)
    p.label(7.0, 117.6, "Structural blend", size=9.0, bold=True)
    p.label(35.5, 117.6, "+ 0.15 LightGBM from 74-D structural input", size=8.5)
    p.label(7.0, 123.5, "Targets [ln H, ln Cover, ln Sf]  ·  loss weights [0.35, 0.25, 0.40]", size=8.5)

    p.route([(106.0, 127.5), (106.0, 131.8)])
    p.route([(134.6, 108.4), (134.6, 131.8)])

    # Stage c: Physics readout
    p.box(4.5, 131.8, 150.2, 11.4, "#EDF6F1", radius=1.8)
    p.stage("c", "Physics readout", 137.5, x=7.0)
    p.label(48.5, 137.5, "exp(predicted ln Sf)", size=9.8, bold=True)
    p.op_circle(88.2, 137.5, "×", r=3.1, color=TEAL)
    p.label(94.5, 137.5, "ρₖ   =   predicted AGB", size=10.0, bold=True)

    # Stage d: Split-conformal head
    p.stage("d", "Split-conformal head", 148.6)
    p.label(53.5, 148.6, "σ² = Var(arch) + mean[Var(seed)] + σ²ₐ (β-NLL)", size=8.5)
    p.label(4.5, 154.6, "sᵢ = |ln yᵢ − ln ŷᵢ| / max(σᵢ, 0.08)", size=8.7)
    p.route([(54.5, 154.6), (62.5, 154.6)])
    p.label(64.5, 154.6, "90% / 95% intervals", size=8.8, bold=True)
    p.label(4.5, 160.2, "Lower interval bounds inform ART TREES v2.0 and Verra VM0047 deductions.", size=8.5, color=RUST)

    p.save(
        "Paper1_Physics_Distillation_Arch_B",
        "Paper I | Physics-factorized carbon distillation architecture (Variant B)",
        "Physics-factorized carbon distillation and the appropriate-technology Pareto frontier for forest carbon monitoring",
    )


# ==============================================================================
# PAPER II LOCKED VARIANT B — Coordinate-Free Mass-Conserving Fluxes (min 8.5 pt)
# ==============================================================================
def build_paper2_locked_b():
    p = VectorPlate(162.0)

    # Stage a: Coordinate-free tensors (matches Paper I Variant B top layout cleanly!)
    p.stage("a", "Coordinate-free tensors", 6.2)
    p.label(154.7, 6.2, "476,326 intervals → 17,264 landscape-years · 0.5°", size=8.5, color=SLATE, align="right")

    p.box(4.5, 11.0, 72.5, 14.5, MINT, radius=1.5)
    p.box(79.5, 11.0, 75.2, 14.5, PEACH, radius=1.5)
    p.label(6.6, 14.3, "Tabular  [B, F]", size=8.9, color=TEAL, bold=True)
    p.lines(6.6, 18.8, [
        "GPP/NPP, VCF, EVI/NDVI, ERA5, pre-t₁",
        "loss/fire, terrain, aridity, CUE/LUE, drought.",
    ], step=4.1, size=8.5, max_w=68.5)

    p.label(81.6, 14.3, "Sequence [B, 16, 24]  +  context [B, 8]", size=8.9, color=RUST, bold=True)
    p.lines(81.6, 18.8, [
        "16 yr to t₂ (≤ min(t₂, 2016)): 17 obs + 3 anom",
        "+ 4 mask/time channels. Context joins x.",
    ], step=4.1, size=8.5, max_w=71.2)

    # Stage b: Coupled model families
    p.stage("b", "Coupled model families", 31.2)
    p.label(154.7, 31.2, "Three seeds each · B = batch size", size=8.5, color=SLATE, align="right")

    def chip(x, y, w, h, rows, fill, acc, repeat=False):
        p.box(x, y, w, h, fill, edge=acc if repeat else "none", lw=0.85, radius=1.3, dashed=repeat)
        step = 4.3
        y0 = y + h / 2.0 - (len(rows) - 1) * step / 2.0
        for i, txt in enumerate(rows):
            p.label(x + w / 2.0, y0 + i * step, txt, size=8.6 if i == 0 else 8.5,
                    color=acc, bold=(i == 0), align="center", max_w=w - 1.4)

    # Row P1: Coupled GPU XGBoost
    p.label(4.5, 38.2, "P1", size=10.6, color=BLUE, bold=True)
    p.label(4.5, 42.6, "XGBoost", size=8.5, color=BLUE, bold=True)
    chip(21.5, 35.5, 38.0, 10.6, ["Coupled objective", "Fit on tabular x"], COOL, BLUE)
    p.route([(59.5, 40.8), (64.5, 40.8)])
    chip(64.5, 35.5, 55.5, 10.6, ["Vector-leaf GPU trees", "Analytical grad · Gauss–Newton"], COOL, BLUE)
    p.route([(120.0, 40.8), (124.5, 40.8)])
    chip(124.5, 35.5, 30.2, 10.6, ["Exp. link", "exp(ηP), exp(ηM)"], COOL, BLUE)

    # Row P2: FluxResNet-Coupled
    p.label(4.5, 53.5, "P2", size=10.6, color=TEAL, bold=True)
    p.label(4.5, 57.9, "FluxResNet", size=8.5, color=TEAL, bold=True)
    chip(21.5, 50.6, 30.0, 13.6, ["Fourier || x", "8 frequencies"], MINT, TEAL)
    # Miniature Fourier sin/cos wave glyph
    for phase, col in [(0.0, TEAL), (math.pi / 2.0, "#7AA99F")]:
        pts = [(25.5 + 22.0 * i / 72.0, 68.4 - 1.75 * math.sin(i * math.tau / 72.0 + phase)) for i in range(73)]
        p.path(pts, color=col, lw=0.90)
    p.route([(51.5, 57.4), (56.0, 57.4)])
    chip(56.0, 50.6, 29.0, 13.6, ["Linear → LN", "SiLU · D = 256"], MINT, TEAL)
    p.route([(85.0, 57.4), (94.0, 57.4)])
    p.label(89.5, 48.2, "[B, 256]", size=8.5, color=TEAL, align="center")
    chip(94.0, 50.6, 28.0, 13.6, ["SwiGLU ×4", "u × SiLU(v)"], MINT, TEAL, repeat=True)
    p.route([(122.0, 57.4), (126.5, 57.4)])
    chip(126.5, 50.6, 28.2, 13.6, ["Layer norm", "Softplus heads"], MINT, TEAL)
    p.label(56.0, 68.4, "Fourier features: sin(2πxW), cos(2πxW) concatenated with x.", size=8.5, color=SLATE)

    # Row P3: FluxSeqNet-Coupled (Causal Dilated 1D-TCN + Masked Dual-Query Attention)
    p.label(4.5, 77.6, "P3", size=10.6, color=RUST, bold=True)
    p.label(4.5, 82.0, "FluxSeqNet", size=8.5, color=RUST, bold=True)
    p.label(4.5, 87.2, "[B, 16, 24]", size=8.5, color=RUST)
    p.route([(19.5, 87.0), (21.5, 87.0), (21.5, 80.2), (23.2, 80.2)])
    chip(23.2, 74.6, 26.8, 11.2, ["1 × 1 conv", "GN8 → SiLU"], PEACH, RUST)
    p.route([(50.0, 80.2), (68.5, 80.2)])
    p.label(59.2, 76.7, "[B, 16, 128]", size=8.5, color=RUST, align="center")
    chip(68.5, 74.6, 39.5, 11.2, ["Left-padded TCN", "k = 3 · d = 1, 2, 4"], PEACH, RUST, repeat=True)
    p.route([(108.0, 80.2), (112.5, 80.2)])
    chip(112.5, 74.6, 42.2, 11.2, ["Masked dual attn", "128 → 64 → tanh → 2"], PEACH, RUST)

    p.route([(149.0, 85.8), (149.0, 91.5)])

    # Miniature dilated causal receptive-field tree (d = 4, 2, 1)
    rx, ry, sc = 5.0, 92.2, 0.96
    parent = 14
    for level, d_val in enumerate((4, 2, 1)):
        sy = ry + 2.65 * level
        for off in (0, d_val, 2 * d_val):
            ch = parent - off
            p.path([(rx + parent * sc, sy), (rx + ch * sc, sy + 2.65)], color=RUST, lw=0.68)
            p.dot(rx + ch * sc, sy + 2.65, 0.42, RUST)
        p.dot(rx + parent * sc, sy, 0.45, RUST)
        parent -= 2 * d_val
    p.label(4.5, 104.2, "Causal taps", size=8.5, color=RUST, bold=True)

    chip(94.5, 91.5, 60.2, 13.0, ["Softmax over valid years", "Growth q₁ || shock q₂ || h(t₂) || ctx"], PEACH, RUST)
    p.route([(94.5, 98.0), (90.0, 98.0)])
    chip(55.5, 91.5, 34.5, 13.0, ["512 → 256", "2 gated ResBlocks"], PEACH, RUST)
    p.route([(55.5, 98.0), (51.0, 98.0)])
    chip(23.2, 91.5, 27.8, 13.0, ["Layer norm", "Softplus heads"], PEACH, RUST)

    # Stage c: Coupled loss and convex readout
    p.stage("c", "Coupled loss and convex readout", 110.8)
    p.label(154.7, 110.8, "Reported Pareto point  λnet = 0.25", size=8.5, color=TEAL, bold=True, align="right")
    p.box(4.5, 114.6, 150.2, 16.5, LIGHT, radius=1.4)
    p.lines(6.6, 118.2, [
        "L = Tweedie(p, P | 1.25) + Poisson(m, M)",
        "   + λnet H(p − m, Net) + λturn H(p + m, P + M)",
    ], step=4.4, size=8.5)
    p.label(6.6, 127.6, "H: Huber (neural), pseudo-Huber (trees).", size=8.5, color=SLATE)
    p.path([(91.5, 116.8), (91.5, 129.0)], color=RULE, lw=0.70)
    p.label(94.2, 118.6, "P4 = (P1 + P2 + P3) / 3", size=8.9, color=TEAL, bold=True)
    p.label(94.2, 123.1, "Production p ≥ 0, mortality m ≥ 0", size=8.5)
    p.label(94.2, 127.4, "Net = p − m  ·  Turnover = p + m", size=8.5)

    # Stage d: Transfer and ecological diagnostics
    p.stage("d", "Transfer and ecological diagnostics", 136.5)
    cols = [
        (4.5, BLUE, "Cross-continent transfer", [
            "L2-SP anchors encoder (3× head LR),",
            "residual XGB warm start. 50 blocks",
            "recover 92.7% of transfer ceiling.",
        ]),
        (55.0, RUST, "Disturbance probes", [
            "Canopy loss: 1–5 yr waves; fire /",
            "drought: 3–8 yr peaks. Near-zero net",
            "turnover AUROC = 0.913 (|Net| ≤ 1).",
        ]),
        (105.5, TEAL, "Spatial uncertainty", [
            "Spread-adaptive conformal; ranges",
            "M 646 vs P 295 km (270× at 10⁵ ha).",
            "ART 81.0%, Verra VM0047 50.5%.",
        ]),
    ]
    for cx, col, hdr, rows in cols:
        p.path([(cx, 140.8), (cx + 49.2, 140.8)], color=col, lw=1.05)
        p.label(cx, 144.4, hdr, size=8.9, color=col, bold=True, max_w=49.2)
        p.lines(cx, 149.2, rows, step=4.3, size=8.5, max_w=49.2)

    p.save(
        "Paper2_Temporal_Flux_Arch_B",
        "Paper II | Coordinate-free mass-conserving temporal flux architecture (Variant B)",
        "Mass-conserving temporal modeling exposes hidden forest carbon turnover and delayed mortality",
    )


if __name__ == "__main__":
    build_paper1_locked_b()
    build_paper2_locked_b()
