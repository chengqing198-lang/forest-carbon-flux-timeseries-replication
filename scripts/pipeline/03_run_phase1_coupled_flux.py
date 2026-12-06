"""Phase 1 Coupled Mass-Conserving Multi-Task Forest Carbon Flux Prototype.

Addresses Stage 0's three engineering conditions on GPU (Colab A100/L4/T4) with
strict zero-leakage parity to Stage 0 (`17,264` landscape cell-years, `366,710`
represented intervals, `391` 2-degree spatial blocks, 4 protocols):
  1. Coupled mass-conserving multi-task training:
     L = w_P * Tweedie(P; p=1.25) + w_M * Poisson(M)
         + lambda_net * PseudoHuber(P - M, Net)
         + lambda_turn * PseudoHuber(P + M, P + M)
     across three distinct coupled architectures + convex fusion:
       - P1_Coupled_XGB_MTL     (GPU XGBoost coupled 2-output trees)
       - P2_FluxResNet_Coupled  (PyTorch Periodic-Fourier Gated ResNet)
       - P3_FluxSeqNet_Coupled  (PyTorch Causal 24-yr 1D-TCN + Interval Attention)
       - P4_FluxFusion_Equal / ValOpt (Exact mass-conserving convex ensemble)
  2. Strict coordinate-free biophysical feature set (removes lat05/lon05; adds
     causal 1-5 yr drought/disturbance lag memory, within-interval timing,
     De Martonne aridity, phenology amplitude, thermal continentality, CUE/LUE)
     plus head-to-head WithCoords vs CoordFree ablation and expanded n>=3 SH/tropical LOCO.
  3. Operational scope diagnostics: dY window stratification (<3, 3-5, 5-10, >10 yr),
     spatial aggregation ladder (plot -> 0.1deg -> 0.5deg -> 1.0deg), and exact
     Stage 0 paired 2-degree block-bootstrap Go/No-Go gate re-evaluation.

Usage:
  Local CPU smoke test (0 CU, <= 60s):
    python -B run_phase1_coupled_flux.py --data-dir ../data --out-dir ./smoke_out --smoke
  Colab GPU full run (checkpoint-resumable):
    python -B run_phase1_coupled_flux.py --data-dir /content/drive/MyDrive/paper11_carbon_flux_phase1_gpu/data \
                                         --out-dir  /content/drive/MyDrive/paper11_carbon_flux_phase1_gpu/results
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    xgb = None
    HAS_XGB = False

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 4816
Y_NAMES = ["P_yr", "M_yr", "Net_yr", "Turnover_yr"]
ERA = ["tmean_C", "tmax_C", "precip_mm", "sw_mean", "sw_min",
       "vpd_mean_kpa", "vpd_max_kpa", "rad_mj"]
SAT = ["gpp", "npp", "vcf", "evi_mean", "evi_min", "ndvi_mean"]
STATIC_WITH_COORDS = ["lat05", "lon05", "elev_m", "slope_deg", "treecover2000"]
STATIC_COORDFREE = ["elev_m", "slope_deg", "treecover2000"]
SEQ_LEN = 16
START_TIME = time.perf_counter()


# ---------------------------------------------------------------------------
# Utilities: NaN-safe JSON, atomic checkpoints, device & precision
# ---------------------------------------------------------------------------
def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(sanitize_json(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - START_TIME:6.1f}s] {msg}", flush=True)


def detect_runtime(force_cpu: bool = False) -> dict:
    if force_cpu or not torch.cuda.is_available():
        return dict(
            device="cpu",
            gpu_name="CPU",
            cc_major=0,
            amp_enabled=False,
            amp_dtype_name="float32",
            xgb_device="cpu",
        )
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    # Adaptive precision per colab-gpu-ops: A100/L4 (sm>=8) -> bf16; T4 -> fp32 (no fp16 underflow in Tweedie/Poisson)
    use_bf16 = cc_major >= 8
    return dict(
        device="cuda",
        gpu_name=gpu_name,
        cc_major=int(cc_major),
        cc_minor=int(cc_minor),
        amp_enabled=bool(use_bf16),
        amp_dtype_name="bfloat16" if use_bf16 else "float32",
        xgb_device="cuda",
    )


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Metrics, Stage 0 exact grid & bootstrap
# ---------------------------------------------------------------------------
def grid_id(lat, lon, resolution: float) -> np.ndarray:
    iy = np.floor(np.round((np.asarray(lat) + 90.0) / resolution, 9)).astype(int)
    ix = np.floor(np.round((np.asarray(lon) + 180.0) / resolution, 9)).astype(int)
    return iy * round(360.0 / resolution) + ix


def make_targets(p: np.ndarray, m: np.ndarray) -> np.ndarray:
    p = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    m = np.maximum(np.asarray(m, dtype=np.float64), 0.0)
    return np.column_stack([p, m, p - m, p + m])


def net_only_targets(net: np.ndarray) -> np.ndarray:
    net = np.asarray(net, dtype=np.float64)
    return np.column_stack([np.maximum(net, 0.0), np.maximum(-net, 0.0), net, np.abs(net)])


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    assert len(y) > 0 and np.isfinite(y).all() and np.isfinite(p).all()
    e = p - y
    varying = len(y) > 1 and np.ptp(y) > 0
    corr = varying and np.ptp(p) > 0
    r, pv = pearsonr(y, p) if (corr and len(y) > 2) else (np.nan, np.nan)
    sp = spearmanr(y, p).statistic if corr else np.nan
    return dict(
        n=int(len(y)),
        mae=float(np.abs(e).mean()),
        rmse=float(np.sqrt(np.mean(e ** 2))),
        bias=float(e.mean()),
        r2=float(r2_score(y, p)) if varying else np.nan,
        r=float(r),
        pearson_p=float(pv),
        spearman=float(sp),
    )


def mean_groups(values: np.ndarray, group: np.ndarray, n: int) -> np.ndarray:
    cnt = np.bincount(group, minlength=n).clip(1)
    return np.column_stack([np.bincount(group, weights=v, minlength=n) / cnt for v in values.T])


def spatial_splits(block: np.ndarray, n_splits: int = 5):
    return list(GroupKFold(n_splits).split(block, groups=block))


def paired_block_bootstrap(
    pred_dict: Dict[str, np.ndarray],
    truth: np.ndarray,
    blocks: np.ndarray,
    protocol: str,
    fold: str,
    candidates: List[str],
    references: List[str],
    draws: int = 1000,
) -> List[dict]:
    group, inv = np.unique(blocks, return_inverse=True)
    n = len(group)
    counts = np.bincount(inv)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1.0 / n), size=draws)
    den = weights @ counts
    rows = []
    for k, target in enumerate(Y_NAMES):
        for metric in ("mae", "rmse"):
            losses = {}
            for arm, arr in pred_dict.items():
                err = np.abs(arr[:, k] - truth[:, k])
                sums = np.bincount(inv, weights=err if metric == "mae" else err ** 2)
                boot_vals = (weights @ sums) / den
                if metric == "mae":
                    losses[arm] = (float(sums.sum() / counts.sum()), boot_vals)
                else:
                    losses[arm] = (float(np.sqrt(sums.sum() / counts.sum())), np.sqrt(boot_vals))
            for cand in candidates:
                if cand not in losses:
                    continue
                for ref in references:
                    if ref not in losses or ref == cand:
                        continue
                    diff_draws = losses[cand][1] - losses[ref][1]
                    ci = np.quantile(diff_draws, [0.025, 0.975]) if n >= 2 else [np.nan, np.nan]
                    rows.append(dict(
                        protocol=protocol,
                        fold=fold,
                        arm=cand,
                        reference=ref,
                        target=target,
                        metric=metric,
                        difference=float(losses[cand][0] - losses[ref][0]),
                        lower95=float(ci[0]),
                        upper95=float(ci[1]),
                        n=int(len(truth)),
                        n_blocks=int(n),
                        draws=int(draws),
                    ))
    return rows


def zero_net_eval(
    pred_dict: Dict[str, np.ndarray],
    truth: np.ndarray,
    blocks: np.ndarray,
    protocol: str,
    fold: str,
) -> List[dict]:
    sel = np.abs(truth[:, 2]) <= 1.0
    turn = truth[sel, 3]
    if len(turn) < 6:
        return []
    lo, hi = np.quantile(turn, [1.0 / 3.0, 2.0 / 3.0])
    extremes = (turn <= lo) | (turn >= hi)
    labels = turn[extremes] >= hi
    rows = []
    for arm, arr in pred_dict.items():
        if arm.startswith("B2") or arm == "B1":
            continue
        for k in (0, 1, 3):
            p = arr[sel, k]
            auc = (
                float(roc_auc_score(labels, p[extremes]))
                if (lo < hi and len(np.unique(labels)) == 2)
                else np.nan
            )
            rows.append(dict(
                protocol=protocol,
                fold=fold,
                arm=arm,
                target=Y_NAMES[k],
                lower_tertile=float(lo),
                upper_tertile=float(hi),
                n_extreme=int(extremes.sum()),
                n_blocks=int(len(np.unique(blocks[sel]))),
                auroc_turnover_extremes=auc,
                **scores(truth[sel, k], p),
            ))
    return rows


# ---------------------------------------------------------------------------
# Feature & Causal Sequence Builder (100% Zero Leakage)
# ---------------------------------------------------------------------------
def build_features_and_sequences(data_dir: Path, min_plots: int = 10):
    cube = pd.read_parquet(data_dir / "gfb3_05deg_annual_cube_2001_2024.parquet")
    all_raw = pd.read_parquet(data_dir / "gfb3_clean_intervals_2001_2024.parquet")
    raw = all_raw.loc[all_raw.in_cube].reset_index(drop=True)
    assert len(all_raw) == 476326 and len(raw) == 474221 and cube.shape == (122304, 90)

    cube = cube.sort_values(["cell_id", "year"]).reset_index(drop=True).copy()
    ids = pd.Index(cube.cell_id.unique())
    years = np.arange(2001, 2025)
    assert np.array_equal(cube.year.to_numpy().reshape(-1, 24), np.tile(years, (len(ids), 1)))
    assert not cube.duplicated(["cell_id", "year"]).any()

    qa = cube.fire.notna()
    land = cube.treecover2000.notna() & cube.loss.notna()
    cube["fire_qa"] = qa.astype(np.float32)
    cube["fire"] = cube.fire.mask(~qa & land, 0.0)

    # Reshape 24-yr annual cube matrices (n_cells, 24)
    ann_cols = SAT + ERA + ["loss", "fire", "fire_qa"]
    mats = {col: cube[col].to_numpy(np.float64).reshape(-1, 24) for col in ann_cols}
    static_mats = {col: cube[col].to_numpy(np.float64).reshape(-1, 24)[:, 0] for col in STATIC_WITH_COORDS}
    cum_loss = np.cumsum(np.nan_to_num(mats["loss"], nan=0.0), axis=1)
    cum_fire = np.cumsum(np.nan_to_num(mats["fire"], nan=0.0), axis=1)

    # Unique (cell_id, t1_yr, t2_yr, dY) interval signatures
    uniq = raw[["cell_id", "t1_yr", "t2_yr", "dY"]].drop_duplicates().reset_index(drop=True)
    link = pd.MultiIndex.from_frame(uniq)
    inv = link.get_indexer(pd.MultiIndex.from_frame(raw[uniq.columns]))
    assert (inv >= 0).all() and np.allclose(uniq.t2_yr - uniq.t1_yr, uniq.dY)

    cell = ids.get_indexer(uniq.cell_id)
    i = np.floor(uniq.t1_yr.to_numpy()).astype(int) - 2001
    j = uniq.t2_yr.to_numpy().astype(int) - 2001
    dt = uniq.dY.to_numpy(np.float64)
    assert (cell >= 0).all() and (i >= 0).all() and (j > i).all() and (j < 24).all()

    annual_index = np.arange(24)[None, :]
    within = (annual_index > i[:, None]) & (annual_index <= j[:, None])
    mid = (i + j) / 2.0
    early_half = within & (annual_index <= mid[:, None])
    late_half = within & (annual_index > mid[:, None])
    pre3 = (annual_index <= i[:, None]) & (annual_index > i[:, None] - 3)
    pre5 = (annual_index <= i[:, None]) & (annual_index > i[:, None] - 5)

    def summarize(v: np.ndarray, mask: np.ndarray, how: str) -> np.ndarray:
        valid = np.isfinite(v) & mask
        cnt = valid.sum(axis=1)
        if how == "mean":
            return np.where(valid, v, 0.0).sum(axis=1) / np.where(cnt > 0, cnt, np.nan)
        if how == "sum":
            req = mask.sum(axis=1)
            return np.where((req > 0) & (cnt == req), np.where(valid, v, 0.0).sum(axis=1), np.nan)
        if how == "max":
            return np.where(cnt > 0, np.where(valid, v, -np.inf).max(axis=1), np.nan)
        if how == "min":
            return np.where(cnt > 0, np.where(valid, v, np.inf).min(axis=1), np.nan)
        if how == "std":
            mu = np.where(valid, v, 0.0).sum(axis=1) / np.where(cnt > 0, cnt, np.nan)
            sq = np.where(valid, (v - mu[:, None]) ** 2, 0.0).sum(axis=1)
            return np.where(cnt > 1, np.sqrt(sq / np.maximum(cnt, 1)), 0.0)
        raise ValueError(how)

    # 1) Exact Stage 0 feature dictionary (WithCoords)
    f_s0 = {col: static_mats[col][cell] for col in STATIC_WITH_COORDS}
    row_idx = np.arange(len(cell))
    for col in SAT + ERA:
        f_s0[col + "_t1"] = mats[col][cell, i]
    f_s0["dY"] = dt
    f_s0["pre_t1_cum_loss"] = cum_loss[cell, i]
    f_s0["pre_t1_cum_fire"] = cum_fire[cell, i]

    anoms = {
        "tmean_C": "tmean_anom",
        "tmax_C": "tmax_anom",
        "precip_mm": "precip_anom",
        "vpd_max_kpa": "vpd_max_anom",
        "sw_min": "sw_min_anom",
        "gpp": "gpp_anom",
        "evi_min": "evi_min_anom",
    }
    base_j = annual_index <= np.minimum(j, 15)[:, None]  # strictly <= min(t2, 2016)
    base_i = annual_index <= np.minimum(i, 15)[:, None]  # strictly <= min(t1, 2016)

    # 2) Additional causal biophysical physics features (ZERO coordinates!)
    f_extra = {}
    for col in ann_cols:
        v = mats[col][cell]
        avg = summarize(v, within, "mean")
        f_s0[col + "_interval_mean"] = avg
        if col in ("gpp", "evi_mean", "vcf"):
            f_s0[col + "_trend"] = (v[row_idx, j] - v[row_idx, i]) / dt
        if col in ("tmax_C", "vpd_max_kpa", "loss", "fire"):
            f_s0["interval_" + col + "_max"] = summarize(v, within, "max")
        if col in ("sw_min", "evi_min"):
            f_s0["interval_" + col + "_min"] = summarize(v, within, "min")
        if col in ("loss", "fire"):
            f_s0["interval_" + col + "_rate"] = summarize(v, within, "sum") / dt
            # Early vs late half disturbance timing inside interval
            e_sum = np.nan_to_num(summarize(v, early_half, "sum"), nan=0.0)
            l_sum = np.nan_to_num(summarize(v, late_half, "sum"), nan=0.0)
            f_extra[f"interval_{col}_early_rate"] = e_sum / np.maximum(dt * 0.5, 0.5)
            f_extra[f"interval_{col}_late_rate"] = l_sum / np.maximum(dt * 0.5, 0.5)
            f_extra[f"interval_{col}_late_minus_early"] = (l_sum - e_sum) / dt
        if col == "loss":
            f_s0["pre_t1_recent_loss_5yr"] = summarize(v, pre5, "sum")
            f_extra["pre_t1_recent_loss_3yr"] = summarize(v, pre3, "sum")
        if col == "fire":
            f_extra["pre_t1_recent_fire_5yr"] = summarize(v, pre5, "sum")
        if col in anoms:
            f_s0[anoms[col]] = avg - summarize(v, base_j, "mean")
        if col in ("tmean_C", "precip_mm"):
            f_s0["clim_" + col] = summarize(v, base_i, "mean")
        if col in ("gpp", "evi_mean", "vpd_max_kpa", "precip_mm", "sw_min"):
            f_extra[f"interval_{col}_std"] = summarize(v, within, "std")
        if col == "gpp":
            f_extra["interval_gpp_min"] = summarize(v, within, "min")
            f_extra["pre_t1_gpp_3yr_mean"] = summarize(v, pre3, "mean")
        if col == "vpd_max_kpa":
            f_extra["pre_t1_vpd_max_3yr"] = summarize(v, pre3, "max")
            f_extra["clim_vpd_max"] = summarize(v, base_i, "mean")
        if col == "sw_min":
            f_extra["pre_t1_sw_min_3yr"] = summarize(v, pre3, "min")
            f_extra["clim_sw_min"] = summarize(v, base_i, "mean")
        if col == "precip_mm":
            f_extra["pre_t1_precip_3yr_anom"] = summarize(v, pre3, "mean") - summarize(v, base_i, "mean")
        if col == "vcf":
            f_extra["vcf_t2"] = v[row_idx, j]
            f_extra["vcf_change"] = v[row_idx, j] - v[row_idx, i]

    # Dimensionless biophysical ratios & stress indices (coordinate-free!)
    f_extra["log1p_dY"] = np.log1p(dt)
    f_extra["evi_drop_from_t1"] = f_s0["evi_mean_t1"] - f_s0["interval_evi_min_min"]
    f_extra["gpp_drop_from_t1"] = f_s0["gpp_t1"] - f_extra["interval_gpp_min"]
    f_extra["hot_drought_index"] = f_s0["interval_vpd_max_kpa_max"] / (np.maximum(f_s0["interval_sw_min_min"], 0.0) + 0.05)
    f_extra["aridity_index"] = f_s0["clim_precip_mm"] / (np.maximum(f_s0["clim_tmean_C"] + 10.0, 1.0) * 30.0)
    f_extra["cue_proxy"] = f_s0["npp_interval_mean"] / (np.maximum(f_s0["gpp_interval_mean"], 0.0) + 1e-3)
    f_extra["canopy_lue"] = f_s0["gpp_interval_mean"] / (np.maximum(f_s0["vcf_interval_mean"], 0.0) + 5.0)
    f_extra["phenology_amp"] = (f_s0["evi_mean_interval_mean"] - f_s0["evi_min_interval_mean"]) / (
        np.abs(f_s0["evi_mean_interval_mean"]) + 0.05
    )
    f_extra["thermal_continentality"] = f_s0["tmax_C_interval_mean"] - f_s0["tmean_C_interval_mean"]
    f_extra["water_energy_ratio"] = f_s0["precip_mm_interval_mean"] / (np.maximum(f_s0["rad_mj_interval_mean"], 0.0) + 1.0)
    f_extra["loss_to_cover_ratio"] = f_s0["interval_loss_rate"] / (np.maximum(f_s0["treecover2000"], 0.0) + 5.0)
    f_extra["post_disturb_gpp_ratio"] = f_s0["gpp_interval_mean"] / (np.maximum(f_extra["pre_t1_gpp_3yr_mean"], 0.0) + 0.05)

    df_s0_uniq = pd.DataFrame(f_s0, dtype=np.float32)
    f_bio = {k: v for k, v in f_s0.items() if k not in ("lat05", "lon05")}
    f_bio.update(f_extra)
    df_bio_uniq = pd.DataFrame(f_bio, dtype=np.float32)

    # Strict zero-leakage assertions
    forbidden_base = {"AGB1", "AGB2", "gez_name", "dAGB_simple"} | {f"Inv1_D{k}" for k in range(1, 14)} | {f"A{k:02d}" for k in range(64)}
    assert not (set(df_s0_uniq.columns) & forbidden_base)
    assert not (set(df_bio_uniq.columns) & (forbidden_base | {"lat05", "lon05", "gain"}))

    # Interval targets
    p_iv = raw.AGB_U.to_numpy(np.float64) / raw.dY.to_numpy(np.float64) + raw.AGB_R.to_numpy(np.float64) / raw.dY.to_numpy(np.float64)
    m_iv = raw.AGB_M.to_numpy(np.float64) / raw.dY.to_numpy(np.float64)
    y_iv = make_targets(p_iv, m_iv)
    closure = np.max(np.abs((raw.AGB2.astype(float) - raw.AGB1.astype(float)) / raw.dY.astype(float) - y_iv[:, 2]))
    assert closure < 1e-3

    # Build landscape panel (cell_id, t2_yr) with >= min_plots intervals
    groups = raw.groupby(["cell_id", "t2_yr"], sort=True, observed=True)
    panel = groups.agg(
        n_plots=("PlotID_public", "nunique"),
        CONTINENT=("CONTINENT", "first"),
        lat=("lat05", "first"),
        lon=("lon05", "first"),
        mean_dY=("dY", "mean"),
    )
    panel = panel[panel.n_plots >= min_plots].copy()
    gid = panel.index.get_indexer(pd.MultiIndex.from_frame(raw[["cell_id", "t2_yr"]]))
    keep = gid >= 0
    panel = panel.reset_index()
    panel["block"] = grid_id(panel.lat, panel.lon, 2.0)

    x_s0 = df_s0_uniq.iloc[inv[keep]].groupby(gid[keep], sort=True).mean().reset_index(drop=True)
    x_bio = df_bio_uniq.iloc[inv[keep]].groupby(gid[keep], sort=True).mean().reset_index(drop=True)
    truth = mean_groups(y_iv[keep], gid[keep], len(panel))

    # Build causal 24-year annual sequence tensor (N_panel, SEQ_LEN=16, C=24)
    # Strictly year <= t2_yr; pre-2017 baseline for anomalies!
    n_panel = len(panel)
    panel_cell_idx = ids.get_indexer(panel.cell_id)
    panel_t2_idx = panel.t2_yr.to_numpy(int) - 2001

    # Compute exact plot-level in_interval_frac and pre_t1_5yr_frac for each landscape cell-year
    kept_gid = gid[keep]
    kept_i = np.floor(raw.t1_yr.to_numpy()[keep]).astype(int) - 2001
    kept_j = raw.t2_yr.to_numpy()[keep].astype(int) - 2001
    # Map each kept interval to its 16-year causal window ending at kept_j
    seq_tensor = np.zeros((n_panel, SEQ_LEN, len(ann_cols) + 7), dtype=np.float32)
    in_iv_accum = np.zeros((n_panel, SEQ_LEN), dtype=np.float64)
    pre5_accum = np.zeros((n_panel, SEQ_LEN), dtype=np.float64)
    panel_counts = np.bincount(kept_gid, minlength=n_panel).clip(1).astype(np.float64)

    offsets = np.arange(SEQ_LEN)[None, :] - (SEQ_LEN - 1)  # [-15, ..., 0]
    iv_yrs = kept_j[:, None] + offsets  # year index relative to 2001
    iv_in = (iv_yrs > kept_i[:, None]) & (iv_yrs <= kept_j[:, None]) & (iv_yrs >= 0)
    iv_pre = (iv_yrs <= kept_i[:, None]) & (iv_yrs > kept_i[:, None] - 5) & (iv_yrs >= 0)
    for t_pos in range(SEQ_LEN):
        in_iv_accum[:, t_pos] = np.bincount(kept_gid, weights=iv_in[:, t_pos].astype(float), minlength=n_panel) / panel_counts
        pre5_accum[:, t_pos] = np.bincount(kept_gid, weights=iv_pre[:, t_pos].astype(float), minlength=n_panel) / panel_counts

    # Precompute causal cell baselines up to min(t2, 2016)
    p_yr_grid = panel_t2_idx[:, None] + offsets  # (N_panel, 16)
    valid_mask = (p_yr_grid >= 0) & (p_yr_grid <= panel_t2_idx[:, None])
    assert int(p_yr_grid.max()) <= 23
    # Verify NO timestep ever exceeds t2_yr!
    assert np.all(p_yr_grid <= panel_t2_idx[:, None])
    clamped_yr = np.clip(p_yr_grid, 0, 23)

    # Channel 0..16: raw annual cube channels (zero-padded where invalid)
    for c_idx, col in enumerate(ann_cols):
        vals = mats[col][panel_cell_idx[:, None], clamped_yr]
        vals = np.where(valid_mask & np.isfinite(vals), vals, np.nan)
        seq_tensor[:, :, c_idx] = vals.astype(np.float32)

    # Channel 17..19: causal anomaly channels relative to 2001..min(t2, 2016)
    base_cap = np.minimum(panel_t2_idx, 15)  # index 15 == year 2016
    base_mask = np.arange(24)[None, :] <= base_cap[:, None]
    for a_offset, col in enumerate(["tmean_C", "vpd_max_kpa", "gpp"]):
        cell_series = mats[col][panel_cell_idx]  # (N_panel, 24)
        cell_base = summarize(cell_series, base_mask, "mean")[:, None]
        vals = mats[col][panel_cell_idx[:, None], clamped_yr] - cell_base
        vals = np.where(valid_mask & np.isfinite(vals), vals, np.nan)
        seq_tensor[:, :, len(ann_cols) + a_offset] = vals.astype(np.float32)

    # Channel 20..23: masks and normalized relative time
    seq_tensor[:, :, len(ann_cols) + 3] = valid_mask.astype(np.float32)
    seq_tensor[:, :, len(ann_cols) + 4] = in_iv_accum.astype(np.float32)
    seq_tensor[:, :, len(ann_cols) + 5] = pre5_accum.astype(np.float32)
    seq_tensor[:, :, len(ann_cols) + 6] = (offsets / 15.0).astype(np.float32)

    # Static coordinate-free context for sequence model (5 dims)
    seq_static = np.column_stack([
        x_bio["elev_m"].to_numpy(np.float32),
        x_bio["slope_deg"].to_numpy(np.float32),
        x_bio["treecover2000"].to_numpy(np.float32),
        x_bio["dY"].to_numpy(np.float32),
        x_bio["aridity_index"].to_numpy(np.float32),
        x_bio["phenology_amp"].to_numpy(np.float32),
        x_bio["thermal_continentality"].to_numpy(np.float32),
        x_bio["pre_t1_cum_loss"].to_numpy(np.float32),
    ])

    return dict(
        raw=raw,
        panel=panel,
        x_s0=x_s0,
        x_bio=x_bio,
        truth=truth,
        seq_tensor=seq_tensor,
        seq_static=seq_static,
        df_bio_uniq=df_bio_uniq,
        inv=inv,
        y_iv=y_iv,
        gid=gid,
    )


# ---------------------------------------------------------------------------
# Stage 0 Reference Models (B0, B2, B3-Poisson)
# ---------------------------------------------------------------------------
def fit_hgb(x, y, loss="squared_error"):
    return HistGradientBoostingRegressor(
        loss=loss,
        learning_rate=0.065,
        max_iter=125,
        max_leaf_nodes=19,
        min_samples_leaf=22,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=SEED,
    ).fit(x, y)


def b0_lookup(train_df: pd.DataFrame, test_df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    keys = ["clim_tmean_C", "clim_precip_mm", "treecover2000"]
    breaks = [[0, 8, 16, 24], [500, 1000, 2000], [25, 60]]

    def bins(frame):
        return pd.DataFrame({
            k: np.where(frame[k].isna(), -1, np.digitize(frame[k], edges))
            for k, edges in zip(keys, breaks)
        })

    tr, te = bins(train_df), bins(test_df)
    tr[["p", "m"]] = y[:, :2]
    out = np.tile(y[:, :2].mean(axis=0), (len(te), 1))
    for level in range(1, 4):
        group = keys[:level]
        table = tr.groupby(group)[["p", "m"]].mean()
        counts = tr.groupby(group).size()
        est = te[group].merge(table[counts >= 5], on=group, how="left")[["p", "m"]].to_numpy()
        valid = np.isfinite(est).all(axis=1)
        out[valid] = est[valid]
    return make_targets(out[:, 0], out[:, 1])


def stage0_distilled_labels(x: np.ndarray, y: np.ndarray, closing_year: np.ndarray) -> np.ndarray:
    soft = y[:, :2].copy()
    era = np.searchsorted([2006, 2011, 2017, 2021, 2022], closing_year, side="right")
    for stage in np.unique(era):
        prev, now = era < stage, era == stage
        if prev.sum() < 100:
            continue
        assert closing_year[prev].max() < closing_year[now].min()
        teacher = ExtraTreesRegressor(
            n_estimators=20, max_depth=10, min_samples_leaf=10,
            max_features=0.65, n_jobs=-1, random_state=SEED,
        )
        teacher.fit(np.nan_to_num(x[prev], nan=-99999.0), y[prev, :2])
        hist = teacher.predict(np.nan_to_num(x[now], nan=-99999.0))
        soft[now] = 0.75 * y[now, :2] + 0.25 * hist
    return soft


def run_stage0_refs(train_df, test_df, y_tr, year_tr) -> Dict[str, np.ndarray]:
    x, xt = train_df.to_numpy(np.float32), test_df.to_numpy(np.float32)
    labels = stage0_distilled_labels(x, y_tr, year_tr)
    p_hat = np.maximum(0.0, fit_hgb(x, labels[:, 0], "squared_error").predict(xt))
    m_hat = np.maximum(0.0, fit_hgb(x, labels[:, 1], "poisson").predict(xt))
    net_b2 = fit_hgb(x, y_tr[:, 2], "squared_error").predict(xt)
    return {
        "B0": b0_lookup(train_df, test_df, y_tr),
        "B2": net_only_targets(net_b2),
        "B3_Poisson": make_targets(p_hat, m_hat),
    }


# ---------------------------------------------------------------------------
# Internal Spatial-Block Train/Val Split (Strictly inside outer train fold!)
# ---------------------------------------------------------------------------
def inner_block_split(blocks_tr: np.ndarray, val_frac: float = 0.15, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    uniq_b = np.unique(blocks_tr)
    if len(uniq_b) < 5:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(blocks_tr))
        n_val = max(1, int(len(blocks_tr) * val_frac))
        return perm[n_val:], perm[:n_val]
    rng = np.random.default_rng(seed)
    n_val_b = max(1, int(round(len(uniq_b) * val_frac)))
    val_b = rng.choice(uniq_b, size=n_val_b, replace=False)
    is_val = np.isin(blocks_tr, val_b)
    tr_idx = np.flatnonzero(~is_val)
    va_idx = np.flatnonzero(is_val)
    assert len(tr_idx) > 0 and len(va_idx) > 0
    assert not np.intersect1d(blocks_tr[tr_idx], blocks_tr[va_idx]).size
    return tr_idx, va_idx


# ---------------------------------------------------------------------------
# Arm P1: Coupled Mass-Conserving GPU XGBoost Multi-Task Trees
# ---------------------------------------------------------------------------
def make_coupled_xgb_objective(
    init_eta: np.ndarray,
    w_p: float = 1.0,
    w_m: float = 1.0,
    tweedie_p: float = 1.25,
    lambda_net: float = 0.8,
    lambda_turn: float = 0.15,
    delta_net: float = 1.5,
    delta_turn: float = 2.0,
):
    """Exact analytical gradient & positive-definite Gauss-Newton Hessian for
    coupled mass-conserving (log P, log M) multi-output gradient boosting."""
    def objective(predt: np.ndarray, dtrain):
        y_raw = dtrain.get_label().reshape(-1, 2)
        y_p = np.maximum(y_raw[:, 0], 0.0)
        y_m = np.maximum(y_raw[:, 1], 0.0)
        y_net = y_p - y_m
        y_turn = y_p + y_m

        eta = np.clip(predt.reshape(-1, 2) + init_eta[None, :], -6.0, 4.5)
        p_hat = np.exp(eta[:, 0])
        m_hat = np.exp(eta[:, 1])

        # 1) Tweedie(p=1.25) on P (handles exact zeros cleanly; strictly positive Hessian)
        p_2mp = np.power(p_hat, 2.0 - tweedie_p)
        p_1mp = np.power(p_hat, 1.0 - tweedie_p)
        g_p = w_p * (p_2mp - y_p * p_1mp)
        h_p = w_p * ((2.0 - tweedie_p) * p_2mp + (tweedie_p - 1.0) * y_p * p_1mp)

        # 2) Poisson on M (heavy-tail mortality)
        g_m = w_m * (m_hat - y_m)
        h_m = w_m * m_hat

        # 3) Coupled Pseudo-Huber on Net = P - M
        if lambda_net > 0.0:
            r_net = (p_hat - m_hat) - y_net
            denom_n = np.sqrt(1.0 + (r_net / delta_net) ** 2)
            psi1_n = r_net / denom_n
            psi2_n = 1.0 / (denom_n ** 3)
            g_p = g_p + lambda_net * psi1_n * p_hat
            g_m = g_m - lambda_net * psi1_n * m_hat
            h_p = h_p + lambda_net * psi2_n * (p_hat ** 2)
            h_m = h_m + lambda_net * psi2_n * (m_hat ** 2)

        # 4) Coupled Pseudo-Huber on Turnover = P + M
        if lambda_turn > 0.0:
            r_turn = (p_hat + m_hat) - y_turn
            denom_t = np.sqrt(1.0 + (r_turn / delta_turn) ** 2)
            psi1_t = r_turn / denom_t
            psi2_t = 1.0 / (denom_t ** 3)
            g_p = g_p + lambda_turn * psi1_t * p_hat
            g_m = g_m + lambda_turn * psi1_t * m_hat
            h_p = h_p + lambda_turn * psi2_t * (p_hat ** 2)
            h_m = h_m + lambda_turn * psi2_t * (m_hat ** 2)

        grad = np.column_stack([g_p, g_m]).reshape(predt.shape).astype(np.float32)
        hess = np.clip(np.column_stack([h_p, h_m]), 1e-4, 1e4).reshape(predt.shape).astype(np.float32)
        return grad, hess

    return objective


def probe_xgb_strategy(xgb_device: str) -> str:
    if not HAS_XGB:
        return "unavailable"
    rng = np.random.default_rng(0)
    x = rng.normal(size=(96, 6)).astype(np.float32)
    y = np.abs(rng.normal(size=(96, 2))).astype(np.float32) + 0.5
    init_eta = np.log(y[:64].mean(axis=0))
    obj = make_coupled_xgb_objective(init_eta, lambda_net=0.8)

    def _eval(predt, dmat):
        yr = dmat.get_label().reshape(-1, 2)
        eta = np.clip(predt.reshape(-1, 2) + init_eta[None, :], -6.0, 4.5)
        p_h, m_h = np.exp(eta[:, 0]), np.exp(eta[:, 1])
        return "cmae", float(np.mean(np.abs((p_h - m_h) - (yr[:, 0] - yr[:, 1]))))

    for strat in ("multi_output_tree", "one_output_per_tree"):
        try:
            dtr = xgb.DMatrix(x[:64], label=y[:64])
            dva = xgb.DMatrix(x[64:], label=y[64:])
            params = dict(
                tree_method="hist",
                device=xgb_device,
                multi_strategy=strat,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                seed=SEED,
                disable_default_eval_metric=1,
            )
            bst = xgb.train(
                params, dtr, num_boost_round=6, obj=obj,
                custom_metric=_eval, evals=[(dva, "val")],
                early_stopping_rounds=3, verbose_eval=False,
            )
            best_it = max(1, (bst.best_iteration + 1) if hasattr(bst, "best_iteration") else 6)
            out = bst.predict(dva, iteration_range=(0, best_it)).reshape(-1, 2)
            if out.shape == (32, 2) and np.isfinite(out).all():
                return strat
        except Exception as exc:
            log(f"  XGB probe strat={strat} failed: {exc}")
            continue
    return "unavailable"


def fit_predict_coupled_xgb(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    xgb_device: str,
    strategy: str,
    lambda_net: float = 0.8,
    lambda_turn: float = 0.15,
    n_seeds: int = 3,
    max_rounds: int = 420,
    patience: int = 35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (val_targets, test_targets) each shape (N, 4)."""
    if not HAS_XGB or strategy == "unavailable":
        # Safe CPU fallback only for local smoke environments without xgboost
        p_m = fit_hgb(x_tr, y_tr[:, 0], "squared_error")
        m_m = fit_hgb(x_tr, y_tr[:, 1], "poisson")
        va = make_targets(p_m.predict(x_va), m_m.predict(x_va))
        te = make_targets(p_m.predict(x_te), m_m.predict(x_te))
        return va, te

    init_eta = np.log(np.maximum(y_tr[:, :2].mean(axis=0), 0.25)).astype(np.float64)
    obj = make_coupled_xgb_objective(
        init_eta=init_eta,
        w_p=1.0,
        w_m=1.0,
        tweedie_p=1.25,
        lambda_net=lambda_net,
        lambda_turn=lambda_turn,
    )

    def eval_coupled_score(predt: np.ndarray, dmat):
        y_raw = dmat.get_label().reshape(-1, 2)
        eta = np.clip(predt.reshape(-1, 2) + init_eta[None, :], -6.0, 4.5)
        p_hat, m_hat = np.exp(eta[:, 0]), np.exp(eta[:, 1])
        net_mae = np.mean(np.abs((p_hat - m_hat) - (y_raw[:, 0] - y_raw[:, 1])))
        p_mae = np.mean(np.abs(p_hat - y_raw[:, 0]))
        m_mae = np.mean(np.abs(m_hat - y_raw[:, 1]))
        return "coupled_mae", float(net_mae + 0.5 * p_mae + 0.5 * m_mae)

    dtr = xgb.DMatrix(x_tr, label=y_tr[:, :2].astype(np.float32))
    dva = xgb.DMatrix(x_va, label=y_va[:, :2].astype(np.float32))
    dte = xgb.DMatrix(x_te)

    va_preds, te_preds = [], []
    for s in range(n_seeds):
        params = dict(
            tree_method="hist",
            device=xgb_device,
            multi_strategy=strategy,
            max_depth=6,
            min_child_weight=12.0,
            learning_rate=0.045,
            subsample=0.80,
            colsample_bytree=0.75,
            reg_lambda=4.0,
            reg_alpha=0.5,
            seed=SEED + 101 * s,
            disable_default_eval_metric=1,
        )
        bst = xgb.train(
            params,
            dtr,
            num_boost_round=max_rounds,
            obj=obj,
            custom_metric=eval_coupled_score,
            evals=[(dva, "val")],
            early_stopping_rounds=patience,
            verbose_eval=False,
        )
        best_it = max(1, (bst.best_iteration + 1) if hasattr(bst, "best_iteration") else max_rounds)
        eta_va = np.clip(bst.predict(dva, iteration_range=(0, best_it)).reshape(-1, 2) + init_eta[None, :], -6.0, 4.5)
        eta_te = np.clip(bst.predict(dte, iteration_range=(0, best_it)).reshape(-1, 2) + init_eta[None, :], -6.0, 4.5)
        va_preds.append(make_targets(np.exp(eta_va[:, 0]), np.exp(eta_va[:, 1])))
        te_preds.append(make_targets(np.exp(eta_te[:, 0]), np.exp(eta_te[:, 1])))

    # Convex mean preserves exact nonnegativity and Net = P - M!
    va_mean = np.mean(va_preds, axis=0)
    te_mean = np.mean(te_preds, axis=0)
    return make_targets(va_mean[:, 0], va_mean[:, 1]), make_targets(te_mean[:, 0], te_mean[:, 1])


# ---------------------------------------------------------------------------
# Fold-Local Preprocessing for Neural Models (Zero Leakage!)
# ---------------------------------------------------------------------------
class FoldRobustScaler:
    def fit(self, x: np.ndarray) -> "FoldRobustScaler":
        x = np.asarray(x, dtype=np.float64)
        self.med = np.nanmedian(x, axis=0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        q25 = np.nanpercentile(x, 25, axis=0)
        q75 = np.nanpercentile(x, 75, axis=0)
        iqr = q75 - q25
        std = np.nanstd(x, axis=0)
        scale = np.where(np.isfinite(iqr) & (iqr > 1e-6), iqr, np.where(np.isfinite(std) & (std > 1e-6), std, 1.0))
        self.scale = scale
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        filled = np.where(np.isfinite(x), x, self.med[None, :])
        z = (filled - self.med[None, :]) / self.scale[None, :]
        return np.clip(z, -8.0, 8.0).astype(np.float32)


class FoldSequenceScaler:
    """Standardizes first `n_cont` continuous channels strictly on valid training timesteps."""
    def __init__(self, n_cont: int = 20):
        self.n_cont = n_cont

    def fit(self, seq: np.ndarray) -> "FoldSequenceScaler":
        # seq: (N, T, C); valid_mask is at index n_cont
        valid = seq[:, :, self.n_cont] > 0.5
        self.mean = np.zeros(self.n_cont, dtype=np.float32)
        self.std = np.ones(self.n_cont, dtype=np.float32)
        for c in range(self.n_cont):
            vals = seq[:, :, c][valid]
            vals = vals[np.isfinite(vals)]
            if len(vals) > 0:
                m = float(np.mean(vals))
                s = float(np.std(vals))
                self.mean[c] = m
                self.std[c] = s if s > 1e-5 else 1.0
        return self

    def transform(self, seq: np.ndarray) -> np.ndarray:
        out = seq.copy().astype(np.float32)
        valid = out[:, :, self.n_cont : self.n_cont + 1] > 0.5
        cont = out[:, :, : self.n_cont]
        cont = np.where(np.isfinite(cont), cont, self.mean[None, None, :])
        cont = (cont - self.mean[None, None, :]) / self.std[None, None, :]
        cont = np.clip(cont, -8.0, 8.0)
        cont = np.where(valid, cont, 0.0)
        out[:, :, : self.n_cont] = cont
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Shared PyTorch Coupled Mass-Conserving Loss
# ---------------------------------------------------------------------------
class CoupledFluxLoss(nn.Module):
    def __init__(
        self,
        w_p: float = 1.0,
        w_m: float = 1.0,
        tweedie_p: float = 1.25,
        lambda_net: float = 1.0,
        lambda_turn: float = 0.20,
        delta_net: float = 1.5,
        delta_turn: float = 2.0,
    ):
        super().__init__()
        self.w_p = w_p
        self.w_m = w_m
        self.tweedie_p = tweedie_p
        self.lambda_net = lambda_net
        self.lambda_turn = lambda_turn
        self.delta_net = delta_net
        self.delta_turn = delta_turn

    def forward(self, p_hat: torch.Tensor, m_hat: torch.Tensor, y_pm: torch.Tensor) -> torch.Tensor:
        # Compute loss in float32 for numerical stability even under bf16 AMP
        p_hat = p_hat.float().clamp(min=1e-4, max=120.0)
        m_hat = m_hat.float().clamp(min=1e-4, max=120.0)
        y_p = y_pm[:, 0].float().clamp(min=0.0)
        y_m = y_pm[:, 1].float().clamp(min=0.0)
        y_net = y_p - y_m
        y_turn = y_p + y_m

        # 1) Tweedie(p=1.25) deviance on P
        tp = self.tweedie_p
        l_p = (p_hat.pow(2.0 - tp) / (2.0 - tp) - y_p * p_hat.pow(1.0 - tp) / (1.0 - tp)).mean()

        # 2) Poisson deviance on M
        l_m = (m_hat - y_m * torch.log(m_hat)).mean()

        # 3) Coupled Huber on Net = P - M (exact mass conservation!)
        l_net = F.huber_loss(p_hat - m_hat, y_net, delta=self.delta_net)

        # 4) Coupled Huber on Turnover = P + M
        l_turn = F.huber_loss(p_hat + m_hat, y_turn, delta=self.delta_turn)

        return self.w_p * l_p + self.w_m * l_m + self.lambda_net * l_net + self.lambda_turn * l_turn


# ---------------------------------------------------------------------------
# Arm P2: FluxResNet-Coupled (Periodic Fourier Embeddings + Gated ResNet)
# ---------------------------------------------------------------------------
class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_features: int, n_freqs: int = 8, sigma: float = 0.25):
        super().__init__()
        self.coeffs = nn.Parameter(torch.randn(n_features, n_freqs) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) -> (B, F, 2*K) -> flatten
        ang = 2.0 * math.pi * x.unsqueeze(-1) * self.coeffs.unsqueeze(0)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return emb.reshape(x.shape[0], -1)


class GatedResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = u * F.silu(v)
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class FluxResNetCoupled(nn.Module):
    def __init__(self, n_features: int, init_p: float, init_m: float, dim: int = 256, n_blocks: int = 4, dropout: float = 0.15):
        super().__init__()
        self.plr = PeriodicEmbeddings(n_features, n_freqs=8, sigma=0.20)
        in_dim = n_features + n_features * 16
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([GatedResBlock(dim, dropout=dropout) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(dim)
        self.head_p = nn.Linear(dim, 1)
        self.head_m = nn.Linear(dim, 1)
        # Initialize bias to inverse softplus of training mean
        with torch.no_grad():
            self.head_p.bias.fill_(math.log(math.expm1(max(init_p, 0.2))))
            self.head_m.bias.fill_(math.log(math.expm1(max(init_m, 0.2))))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.cat([x, self.plr(x)], dim=-1)
        h = self.in_proj(h)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        p_hat = F.softplus(self.head_p(h).squeeze(-1)) + 1e-4
        m_hat = F.softplus(self.head_m(h).squeeze(-1)) + 1e-4
        return p_hat, m_hat


# ---------------------------------------------------------------------------
# Arm P3: FluxSeqNet-Coupled (Causal Dilated 1D-TCN + Interval Temporal Attention)
# ---------------------------------------------------------------------------
class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) — strictly left-padded (causal!)
        h = F.pad(x, (self.pad, 0))
        h = F.silu(self.norm1(self.conv1(h)))
        h = self.drop(h)
        h = F.pad(h, (self.pad, 0))
        h = self.norm2(self.conv2(h))
        return F.silu(x + self.drop(h))


class FluxSeqNetCoupled(nn.Module):
    def __init__(self, seq_channels: int, static_dim: int, tab_dim: int, init_p: float, init_m: float, dim: int = 128, dropout: float = 0.15):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv1d(seq_channels, dim, kernel_size=1),
            nn.GroupNorm(8, dim),
            nn.SiLU(),
        )
        self.tcn = nn.Sequential(
            CausalConvBlock(dim, kernel_size=3, dilation=1, dropout=dropout),
            CausalConvBlock(dim, kernel_size=3, dilation=2, dropout=dropout),
            CausalConvBlock(dim, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.attn_score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 2),  # 2 specialized attention queries: growth-window & mortality-shock
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(static_dim + tab_dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        fused_dim = dim * 4  # attn_q1 + attn_q2 + final_step + ctx
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            GatedResBlock(dim * 2, dropout=dropout),
            GatedResBlock(dim * 2, dropout=dropout),
            nn.LayerNorm(dim * 2),
        )
        self.head_p = nn.Linear(dim * 2, 1)
        self.head_m = nn.Linear(dim * 2, 1)
        with torch.no_grad():
            self.head_p.bias.fill_(math.log(math.expm1(max(init_p, 0.2))))
            self.head_m.bias.fill_(math.log(math.expm1(max(init_m, 0.2))))

    def forward(self, seq: torch.Tensor, static: torch.Tensor, tab: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # seq: (B, T, C); valid_mask at C-4 (index 20)
        valid_mask = seq[:, :, 20] > 0.5  # (B, T)
        h = self.in_conv(seq.transpose(1, 2))  # (B, D, T)
        h = self.tcn(h).transpose(1, 2)  # (B, T, D)

        logits = self.attn_score(h)  # (B, T, 2)
        mask_expanded = (~valid_mask).unsqueeze(-1)
        logits = logits.masked_fill(mask_expanded, -1e4)
        attn_w = torch.softmax(logits, dim=1)  # (B, T, 2)
        pooled_1 = torch.sum(h * attn_w[:, :, 0:1], dim=1)
        pooled_2 = torch.sum(h * attn_w[:, :, 1:2], dim=1)
        last_step = h[:, -1, :]  # exact closing year t2 representation
        ctx = self.ctx_proj(torch.cat([static, tab], dim=-1))

        z = self.fusion(torch.cat([pooled_1, pooled_2, last_step, ctx], dim=-1))
        p_hat = F.softplus(self.head_p(z).squeeze(-1)) + 1e-4
        m_hat = F.softplus(self.head_m(z).squeeze(-1)) + 1e-4
        return p_hat, m_hat


def train_torch_model(
    model_kind: str,
    inputs_tr: Tuple[np.ndarray, ...],
    y_tr: np.ndarray,
    inputs_va: Tuple[np.ndarray, ...],
    y_va: np.ndarray,
    inputs_te: Tuple[np.ndarray, ...],
    rt: dict,
    lambda_net: float = 1.0,
    lambda_turn: float = 0.20,
    n_seeds: int = 3,
    epochs: int = 65,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    patience: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    device = torch.device(rt["device"])
    amp_enabled = rt["amp_enabled"]
    amp_dtype = torch.bfloat16 if rt["amp_dtype_name"] == "bfloat16" else torch.float32

    tr_tensors = [torch.from_numpy(a) for a in inputs_tr] + [torch.from_numpy(y_tr[:, :2].astype(np.float32))]
    va_tensors = [torch.from_numpy(a) for a in inputs_va]
    te_tensors = [torch.from_numpy(a) for a in inputs_te]

    tr_loader = DataLoader(TensorDataset(*tr_tensors), batch_size=batch_size, shuffle=True, drop_last=False)
    init_p = float(np.maximum(y_tr[:, 0].mean(), 0.25))
    init_m = float(np.maximum(y_tr[:, 1].mean(), 0.25))
    criterion = CoupledFluxLoss(lambda_net=lambda_net, lambda_turn=lambda_turn)

    def predict_batch(net, tensors):
        net.eval()
        ps, ms = [], []
        with torch.no_grad():
            n = len(tensors[0])
            for start in range(0, n, 2048):
                batch = [t[start : start + 2048].to(device, non_blocking=True) for t in tensors]
                with torch.amp.autocast(device_type=rt["device"], dtype=amp_dtype, enabled=amp_enabled):
                    p_h, m_h = net(*batch)
                ps.append(p_h.float().cpu().numpy())
                ms.append(m_h.float().cpu().numpy())
        return make_targets(np.concatenate(ps), np.concatenate(ms))

    va_ens, te_ens = [], []
    for s in range(n_seeds):
        set_seed(SEED + 313 * s)
        if model_kind == "resnet":
            net = FluxResNetCoupled(inputs_tr[0].shape[1], init_p, init_m).to(device)
        elif model_kind == "seqnet":
            net = FluxSeqNetCoupled(
                seq_channels=inputs_tr[0].shape[2],
                static_dim=inputs_tr[1].shape[1],
                tab_dim=inputs_tr[2].shape[1],
                init_p=init_p,
                init_m=init_m,
            ).to(device)
        else:
            raise ValueError(model_kind)

        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)

        best_score = float("inf")
        best_state = None
        wait = 0
        for ep in range(epochs):
            net.train()
            for batch in tr_loader:
                *xb, yb = [t.to(device, non_blocking=True) for t in batch]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=rt["device"], dtype=amp_dtype, enabled=amp_enabled):
                    p_h, m_h = net(*xb)
                    loss = criterion(p_h, m_h, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

            # Evaluate on strictly spatial-block-disjoint inner validation set
            va_pred = predict_batch(net, va_tensors)
            val_score = (
                float(np.mean(np.abs(va_pred[:, 2] - y_va[:, 2])))
                + 0.5 * float(np.mean(np.abs(va_pred[:, 0] - y_va[:, 0])))
                + 0.5 * float(np.mean(np.abs(va_pred[:, 1] - y_va[:, 1])))
            )
            if val_score < best_score - 1e-5:
                best_score = val_score
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        va_ens.append(predict_batch(net, va_tensors))
        te_ens.append(predict_batch(net, te_tensors))

    va_m = np.mean(va_ens, axis=0)
    te_m = np.mean(te_ens, axis=0)
    return make_targets(va_m[:, 0], va_m[:, 1]), make_targets(te_m[:, 0], te_m[:, 1])


def fit_simplex_fusion(val_preds: List[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    """Convex weights (w>=0, sum=1) fitted STRICTLY on inner spatial-block val set
    with mild ridge shrinkage toward uniform 1/K to prevent single-model corner collapse."""
    k = len(val_preds)
    u = np.full(k, 1.0 / k)

    def loss_fn(w):
        w = np.maximum(w, 0.0)
        w = w / np.maximum(w.sum(), 1e-12)
        p_hat = sum(wi * arr[:, 0] for wi, arr in zip(w, val_preds))
        m_hat = sum(wi * arr[:, 1] for wi, arr in zip(w, val_preds))
        net_mae = np.mean(np.abs((p_hat - m_hat) - y_val[:, 2]))
        p_mae = np.mean(np.abs(p_hat - y_val[:, 0]))
        m_mae = np.mean(np.abs(m_hat - y_val[:, 1]))
        return float(net_mae + 0.5 * p_mae + 0.5 * m_mae + 0.02 * np.sum((w - u) ** 2))

    res = minimize(
        loss_fn,
        x0=np.full(k, 1.0 / k),
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = np.maximum(res.x, 0.0) if res.success else np.full(k, 1.0 / k)
    return w / np.maximum(w.sum(), 1e-12)


# ---------------------------------------------------------------------------
# Protocol Runner with Checkpoint Resume
# ---------------------------------------------------------------------------
def build_protocols(panel: pd.DataFrame, smoke: bool = False):
    block = panel.block.to_numpy()
    year = panel.t2_yr.to_numpy()
    spatial = spatial_splits(block, n_splits=2 if smoke else 5)
    protocols = {
        "spatial_2deg": [(str(k + 1), tr, te) for k, (tr, te) in enumerate(spatial)],
        "forward_2017": [("2017+", np.flatnonzero(year <= 2016), np.flatnonzero(year >= 2017))],
        "double_holdout": [
            (str(k + 1), tr[year[tr] <= 2016], te[year[te] >= 2017])
            for k, (tr, te) in enumerate(spatial)
        ],
        "LOCO": [
            (c, np.flatnonzero(panel.CONTINENT != c), np.flatnonzero(panel.CONTINENT == c))
            for c in (["NA", "EA"] if smoke else ["NA", "EA", "OC", "AF", "SA"])
        ],
    }
    return protocols


def evaluate_stage0_gates(metrics_df: pd.DataFrame, boot_df: pd.DataFrame, arms: List[str]) -> List[dict]:
    """Exact Stage 0 primary gate re-evaluation:
    - P_yr & M_yr vs B0: upper95 < 0
    - Net_yr vs best native Stage 0 ref (B0, B2_Stage0): difference <= 0
    Checked across spatial_2deg, double_holdout, LOCO (plus forward_2017 supplementary)."""
    out = []
    for protocol in ("spatial_2deg", "forward_2017", "double_holdout", "LOCO"):
        sub_m = metrics_df[(metrics_df.protocol == protocol) & (metrics_df.fold == "pooled")]
        sub_b = boot_df[(boot_df.protocol == protocol) & (boot_df.fold == "pooled") & (boot_df.metric == "mae")]
        if len(sub_m) == 0 or len(sub_b) == 0:
            continue
        net_refs = sub_m[(sub_m.target == "Net_yr") & (sub_m.arm.isin(["B0", "B2_Stage0"]))]
        best_net_ref = str(net_refs.loc[net_refs.mae.idxmin(), "arm"])
        for arm in arms:
            item = dict(protocol=protocol, arm=arm)
            passes = []
            for target, ref in [("P_yr", "B0"), ("M_yr", "B0"), ("Net_yr", best_net_ref)]:
                row = sub_b[(sub_b.arm == arm) & (sub_b.reference == ref) & (sub_b.target == target)]
                if len(row) != 1:
                    continue
                r = row.iloc[0]
                ok = bool(r.difference <= 0.0) if target == "Net_yr" else bool(r.upper95 < 0.0)
                passes.append(ok)
                item[target] = dict(
                    reference=ref,
                    delta_mae=float(r.difference),
                    lower95=float(r.lower95),
                    upper95=float(r.upper95),
                    pass_rule=ok,
                )
            item["pass_all"] = len(passes) == 3 and all(passes)
            out.append(item)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Fast local CPU smoke test (0 CU, <=60s)")
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hb_path = out_dir / "HEARTBEAT.json"

    rt = detect_runtime(force_cpu=args.force_cpu or args.smoke)
    xgb_strat = probe_xgb_strategy(rt["xgb_device"])
    log(f"Runtime: device={rt['device']} gpu={rt['gpu_name']} amp={rt['amp_dtype_name']} xgb={xgb_strat} smoke={args.smoke}")

    def heartbeat(stage: str, pct: float, extra: Optional[dict] = None):
        payload = dict(
            status="RUNNING",
            stage=stage,
            progress_pct=round(pct, 1),
            elapsed_sec=round(time.perf_counter() - START_TIME, 1),
            runtime=rt,
            xgb_strategy=xgb_strat,
            smoke=bool(args.smoke),
        )
        if extra:
            payload.update(extra)
        write_json_atomic(hb_path, payload)

    heartbeat("loading_data", 2.0)
    bundle = build_features_and_sequences(args.data_dir, min_plots=10)
    panel = bundle["panel"]
    x_s0 = bundle["x_s0"]
    x_bio = bundle["x_bio"]
    truth = bundle["truth"]
    seq_tensor = bundle["seq_tensor"]
    seq_static = bundle["seq_static"]
    block = panel.block.to_numpy()
    year = panel.t2_yr.to_numpy()

    assert len(panel) == 17264 and int(panel.n_plots.sum()) == 366710 and panel.block.nunique() == 391
    log(f"Loaded Cohort A: {len(panel):,} cell-years, {x_s0.shape[1]} Stage0 cols, {x_bio.shape[1]} CoordFree-Bio cols, seq={seq_tensor.shape}")

    n_seeds = 1 if args.smoke else 3
    nn_epochs = 4 if args.smoke else 65
    xgb_rounds = 25 if args.smoke else 420
    boot_draws = 100 if args.smoke else 1000

    # ------------------------------------------------------------------
    # STAGE 1: Lambda_net Coupling Pareto Sweep on 2-deg Spatial CV
    # ------------------------------------------------------------------
    pareto_ckpt = ckpt_dir / "stage1_lambda_pareto.json"
    if pareto_ckpt.exists():
        pareto_rows = json.loads(pareto_ckpt.read_text(encoding="utf-8"))
        log(f"Resumed Stage 1 Pareto sweep ({len(pareto_rows)} rows)")
    else:
        heartbeat("stage1_lambda_pareto", 8.0)
        log("Stage 1: Running lambda_net Pareto sweep (CoordFree Coupled XGB)...")
        lambdas = [0.0, 0.8] if args.smoke else [0.0, 0.25, 0.6, 1.0, 1.8, 3.0]
        sp_folds = spatial_splits(block, n_splits=2 if args.smoke else 5)
        x_bio_np = x_bio.to_numpy(np.float32)
        pareto_rows = []
        for lam in lambdas:
            oof = np.full_like(truth, np.nan)
            for _, (tr, te) in enumerate(sp_folds):
                assert not np.intersect1d(block[tr], block[te]).size
                tr_in, va_in = inner_block_split(block[tr], val_frac=0.15, seed=SEED)
                _, te_p = fit_predict_coupled_xgb(
                    x_bio_np[tr[tr_in]], truth[tr[tr_in]],
                    x_bio_np[tr[va_in]], truth[tr[va_in]],
                    x_bio_np[te],
                    xgb_device=rt["xgb_device"],
                    strategy=xgb_strat,
                    lambda_net=lam,
                    lambda_turn=0.15 if lam > 0 else 0.0,
                    n_seeds=1,
                    max_rounds=xgb_rounds,
                    patience=25,
                )
                oof[te] = te_p
            zn = zero_net_eval({"P1": oof}, truth, block, "spatial_2deg", "pooled")
            zn_turn = next((r for r in zn if r["target"] == "Turnover_yr"), {})
            pareto_rows.append(dict(
                lambda_net=float(lam),
                P_mae=scores(truth[:, 0], oof[:, 0])["mae"],
                P_r2=scores(truth[:, 0], oof[:, 0])["r2"],
                M_mae=scores(truth[:, 1], oof[:, 1])["mae"],
                M_r2=scores(truth[:, 1], oof[:, 1])["r2"],
                Net_mae=scores(truth[:, 2], oof[:, 2])["mae"],
                Net_r2=scores(truth[:, 2], oof[:, 2])["r2"],
                Turnover_mae=scores(truth[:, 3], oof[:, 3])["mae"],
                zero_net_auroc=zn_turn.get("auroc_turnover_extremes", np.nan),
                zero_net_r2=zn_turn.get("r2", np.nan),
            ))
            log(f"  lambda_net={lam:4.2f} -> Net MAE={pareto_rows[-1]['Net_mae']:.4f} (R2={pareto_rows[-1]['Net_r2']:.3f}), "
                f"P MAE={pareto_rows[-1]['P_mae']:.4f}, M MAE={pareto_rows[-1]['M_mae']:.4f}, ZN-AUROC={pareto_rows[-1]['zero_net_auroc']:.3f}")
        write_json_atomic(pareto_ckpt, pareto_rows)

    # Choose default lambda_net = 1.0 (well-balanced physical coupling; NOT tuned on test!)
    selected_lambda_net = 1.0

    # ------------------------------------------------------------------
    # STAGE 2: Full 4-Protocol Multi-Architecture Benchmark (Checkpointed per Protocol!)
    # ------------------------------------------------------------------
    protocols = build_protocols(panel, smoke=args.smoke)
    all_arms = [
        "B0",
        "B2_Stage0",
        "B3_Poisson_Stage0",
        "B2_CoordFree",
        "B3_Poisson_CoordFree",
        "P1_Coupled_XGB_WithCoords",
        "P1_Coupled_XGB_CoordFree",
        "P2_FluxResNet_CoordFree",
        "P3_FluxSeqNet_CoordFree",
        "P4_FluxFusion_Equal",
        "P4_FluxFusion_ValOpt",
    ]
    coupled_arms = [
        "B3_Poisson_CoordFree",
        "P1_Coupled_XGB_WithCoords",
        "P1_Coupled_XGB_CoordFree",
        "P2_FluxResNet_CoordFree",
        "P3_FluxSeqNet_CoordFree",
        "P4_FluxFusion_Equal",
        "P4_FluxFusion_ValOpt",
    ]

    metrics_rows, loco_rows, boot_rows, zero_rows, fusion_weight_rows = [], [], [], [], []
    spatial_oof_preds: Dict[str, np.ndarray] = {}

    x_s0_np = x_s0.to_numpy(np.float32)
    x_bio_np = x_bio.to_numpy(np.float32)

    proto_list = list(protocols.items())
    for p_idx, (protocol, folds) in enumerate(proto_list):
        p_ckpt = ckpt_dir / f"stage2_{protocol}.npz"
        p_meta = ckpt_dir / f"stage2_{protocol}_meta.json"
        if p_ckpt.exists() and p_meta.exists():
            log(f"Resumed Stage 2 protocol={protocol} from checkpoint")
            z = np.load(p_ckpt)
            pooled_preds = {arm: z[arm] for arm in all_arms}
            take = z["take"].astype(bool)
            meta = json.loads(p_meta.read_text(encoding="utf-8"))
            metrics_rows.extend(meta["fold_metrics"])
            loco_rows.extend(meta["loco_rows"])
            fusion_weight_rows.extend(meta["fusion_weights"])
            if protocol == "spatial_2deg":
                spatial_oof_preds = {k: v.copy() for k, v in pooled_preds.items()}
        else:
            pct_base = 20.0 + 60.0 * (p_idx / len(proto_list))
            heartbeat(f"stage2_{protocol}", pct_base)
            log(f"Stage 2 [{p_idx+1}/{len(proto_list)}]: Protocol = {protocol} ({len(folds)} folds)")

            full_preds = {arm: np.full_like(truth, np.nan) for arm in all_arms}
            covered = np.zeros(len(panel), dtype=int)
            fold_metrics_local, loco_local, fw_local = [], [], []

            for f_idx, (fname, tr, te) in enumerate(folds):
                if protocol in ("spatial_2deg", "double_holdout", "LOCO"):
                    tr = tr[~np.isin(block[tr], block[te])]
                    assert not np.intersect1d(block[tr], block[te]).size
                if protocol in ("forward_2017", "double_holdout"):
                    assert year[tr].max() <= 2016 and year[te].min() >= 2017
                assert len(tr) > 0 and len(te) > 0

                t_fold = time.perf_counter()
                tr_in_rel, va_in_rel = inner_block_split(block[tr], val_frac=0.15, seed=SEED + f_idx)
                tr_in = tr[tr_in_rel]
                va_in = tr[va_in_rel]

                # 1) Stage 0 References (WithCoords) & CoordFree GBDT References
                ref_s0 = run_stage0_refs(x_s0.iloc[tr], x_s0.iloc[te], truth[tr], year[tr])
                ref_cf = run_stage0_refs(x_bio.iloc[tr], x_bio.iloc[te], truth[tr], year[tr])

                # 2) P1: Coupled XGBoost (WithCoords ablation + CoordFree main)
                _, p1_wc_te = fit_predict_coupled_xgb(
                    x_s0_np[tr_in], truth[tr_in], x_s0_np[va_in], truth[va_in], x_s0_np[te],
                    xgb_device=rt["xgb_device"], strategy=xgb_strat,
                    lambda_net=selected_lambda_net, n_seeds=n_seeds, max_rounds=xgb_rounds,
                )
                p1_cf_va, p1_cf_te = fit_predict_coupled_xgb(
                    x_bio_np[tr_in], truth[tr_in], x_bio_np[va_in], truth[va_in], x_bio_np[te],
                    xgb_device=rt["xgb_device"], strategy=xgb_strat,
                    lambda_net=selected_lambda_net, n_seeds=n_seeds, max_rounds=xgb_rounds,
                )

                # 3) Fold-local scaling (fit STRICTLY on tr_in!)
                tab_sc = FoldRobustScaler().fit(x_bio_np[tr_in])
                xb_tr_in = tab_sc.transform(x_bio_np[tr_in])
                xb_va_in = tab_sc.transform(x_bio_np[va_in])
                xb_te = tab_sc.transform(x_bio_np[te])

                st_sc = FoldRobustScaler().fit(seq_static[tr_in])
                xs_tr_in = st_sc.transform(seq_static[tr_in])
                xs_va_in = st_sc.transform(seq_static[va_in])
                xs_te = st_sc.transform(seq_static[te])

                sq_sc = FoldSequenceScaler(n_cont=20).fit(seq_tensor[tr_in])
                sq_tr_in = sq_sc.transform(seq_tensor[tr_in])
                sq_va_in = sq_sc.transform(seq_tensor[va_in])
                sq_te = sq_sc.transform(seq_tensor[te])

                # 4) P2: FluxResNet-Coupled (CoordFree)
                p2_va, p2_te = train_torch_model(
                    "resnet",
                    (xb_tr_in,), truth[tr_in],
                    (xb_va_in,), truth[va_in],
                    (xb_te,), rt=rt,
                    lambda_net=selected_lambda_net, lambda_turn=0.20,
                    n_seeds=n_seeds, epochs=nn_epochs,
                )

                # 5) P3: FluxSeqNet-Coupled (Causal 24-yr 1D-TCN + Temporal Attention, CoordFree)
                p3_va, p3_te = train_torch_model(
                    "seqnet",
                    (sq_tr_in, xs_tr_in, xb_tr_in), truth[tr_in],
                    (sq_va_in, xs_va_in, xb_va_in), truth[va_in],
                    (sq_te, xs_te, xb_te), rt=rt,
                    lambda_net=selected_lambda_net, lambda_turn=0.20,
                    n_seeds=n_seeds, epochs=nn_epochs,
                )

                # 6) P4: Exact Mass-Conserving Convex Fusion (Equal + Inner-Val Simplex)
                p4_eq_p = (p1_cf_te[:, 0] + p2_te[:, 0] + p3_te[:, 0]) / 3.0
                p4_eq_m = (p1_cf_te[:, 1] + p2_te[:, 1] + p3_te[:, 1]) / 3.0
                p4_eq_te = make_targets(p4_eq_p, p4_eq_m)

                w_opt = fit_simplex_fusion([p1_cf_va, p2_va, p3_va], truth[va_in])
                p4_opt_p = w_opt[0] * p1_cf_te[:, 0] + w_opt[1] * p2_te[:, 0] + w_opt[2] * p3_te[:, 0]
                p4_opt_m = w_opt[0] * p1_cf_te[:, 1] + w_opt[1] * p2_te[:, 1] + w_opt[2] * p3_te[:, 1]
                p4_opt_te = make_targets(p4_opt_p, p4_opt_m)
                fw_local.append(dict(
                    protocol=protocol, fold=fname,
                    w_p1_xgb=float(w_opt[0]), w_p2_resnet=float(w_opt[1]), w_p3_seqnet=float(w_opt[2]),
                ))

                fold_dict = {
                    "B0": ref_s0["B0"],
                    "B2_Stage0": ref_s0["B2"],
                    "B3_Poisson_Stage0": ref_s0["B3_Poisson"],
                    "B2_CoordFree": ref_cf["B2"],
                    "B3_Poisson_CoordFree": ref_cf["B3_Poisson"],
                    "P1_Coupled_XGB_WithCoords": p1_wc_te,
                    "P1_Coupled_XGB_CoordFree": p1_cf_te,
                    "P2_FluxResNet_CoordFree": p2_te,
                    "P3_FluxSeqNet_CoordFree": p3_te,
                    "P4_FluxFusion_Equal": p4_eq_te,
                    "P4_FluxFusion_ValOpt": p4_opt_te,
                }
                for arm, arr in fold_dict.items():
                    full_preds[arm][te] = arr
                covered[te] += 1

                dest = loco_local if protocol == "LOCO" else fold_metrics_local
                for arm, arr in fold_dict.items():
                    for k, target in enumerate(Y_NAMES):
                        dest.append(dict(
                            protocol=protocol, fold=fname, arm=arm, target=target,
                            n_blocks=int(len(np.unique(block[te]))),
                            **scores(truth[te, k], arr[:, k]),
                        ))
                log(
                    f"  {protocol} fold={fname} ({time.perf_counter()-t_fold:.1f}s) | "
                    f"Net MAE: B2={scores(truth[te,2], fold_dict['B2_Stage0'][:,2])['mae']:.3f}, "
                    f"P1_CF={scores(truth[te,2], p1_cf_te[:,2])['mae']:.3f}, "
                    f"P2={scores(truth[te,2], p2_te[:,2])['mae']:.3f}, "
                    f"P3={scores(truth[te,2], p3_te[:,2])['mae']:.3f}, "
                    f"P4_Opt={scores(truth[te,2], p4_opt_te[:,2])['mae']:.3f} (w={np.round(w_opt,2)})"
                )
                heartbeat(
                    f"stage2_{protocol}_fold_{fname}",
                    pct_base + (60.0 / len(proto_list)) * ((f_idx + 1) / len(folds)),
                )

            take = covered.astype(bool)
            if not args.smoke:
                expected = year >= 2017 if protocol in ("forward_2017", "double_holdout") else np.ones(len(year), bool)
                assert np.array_equal(covered, expected.astype(int))
            pooled_preds = {arm: arr[take] for arm, arr in full_preds.items()}

            np.savez_compressed(p_ckpt, take=take, **pooled_preds)
            write_json_atomic(p_meta, dict(fold_metrics=fold_metrics_local, loco_rows=loco_local, fusion_weights=fw_local))
            metrics_rows.extend(fold_metrics_local)
            loco_rows.extend(loco_local)
            fusion_weight_rows.extend(fw_local)
            if protocol == "spatial_2deg":
                spatial_oof_preds = {k: v.copy() for k, v in pooled_preds.items()}

        # Pooled metrics, paired 2-deg block bootstrap & zero-net turnover
        for arm, arr in pooled_preds.items():
            for k, target in enumerate(Y_NAMES):
                metrics_rows.append(dict(
                    protocol=protocol, fold="pooled", arm=arm, target=target,
                    n_blocks=int(len(np.unique(block[take]))),
                    **scores(truth[take, k], arr[:, k]),
                ))
        boot_rows.extend(
            paired_block_bootstrap(
                pooled_preds, truth[take], block[take], protocol, "pooled",
                candidates=coupled_arms,
                references=["B0", "B2_Stage0", "B3_Poisson_Stage0", "B2_CoordFree"],
                draws=boot_draws,
            )
        )
        zero_rows.extend(zero_net_eval(pooled_preds, truth[take], block[take], protocol, "pooled"))

    # ------------------------------------------------------------------
    # STAGE 3: Operational Scope Diagnostics (dY Window Stratification & Expanded SH n>=3 LOCO)
    # ------------------------------------------------------------------
    heartbeat("stage3_operational_scope", 85.0)
    log("Stage 3: Computing dY window-length stratification and expanded SH/tropical (n>=3) LOCO...")

    # 3a) dY Window Stratification on spatial_2deg OOF
    dy_rows = []
    dy_vals = panel.mean_dY.to_numpy()
    dy_bins = [("<3yr", dy_vals < 3.0), ("3-5yr", (dy_vals >= 3.0) & (dy_vals <= 5.0)),
               ("5-10yr", (dy_vals > 5.0) & (dy_vals <= 10.0)), (">10yr", dy_vals > 10.0)]
    for bin_name, mask in dy_bins:
        if mask.sum() < 20:
            continue
        for arm in ("B2_Stage0", "B3_Poisson_Stage0", "P1_Coupled_XGB_CoordFree",
                    "P2_FluxResNet_CoordFree", "P3_FluxSeqNet_CoordFree", "P4_FluxFusion_ValOpt"):
            arr = spatial_oof_preds[arm]
            for k, target in enumerate(Y_NAMES):
                dy_rows.append(dict(
                    dY_bin=bin_name, arm=arm, target=target,
                    n_blocks=int(len(np.unique(block[mask]))),
                    **scores(truth[mask, k], arr[mask, k]),
                ))

    # 3b) Spatial aggregation of spatial_2deg OOF to cell-level 0.5deg & 1.0deg means
    agg_rows = []
    for res_name, res_deg in [("0.5deg_cell_mean", 0.5), ("1.0deg_cell_mean", 1.0)]:
        keys = grid_id(panel.lat, panel.lon, res_deg)
        _, g_inv, g_cnt = np.unique(keys, return_inverse=True, return_counts=True)
        t_agg = mean_groups(truth, g_inv, len(g_cnt))
        for arm in all_arms:
            p_agg = mean_groups(spatial_oof_preds[arm], g_inv, len(g_cnt))
            for k, target in enumerate(Y_NAMES):
                agg_rows.append(dict(
                    scale=res_name, arm=arm, target=target,
                    n_cells=int(len(g_cnt)),
                    **scores(t_agg[:, k], p_agg[:, k]),
                ))

    # 3c) Expanded SH / Tropical Support (min_plots=3) strict LOCO test on AF/OC/SA
    sh_ckpt = ckpt_dir / "stage3_expanded_sh_loco.json"
    if sh_ckpt.exists():
        sh_rows = json.loads(sh_ckpt.read_text(encoding="utf-8"))
    else:
        b3 = build_features_and_sequences(args.data_dir, min_plots=3)
        p3, xb3, t3, sq3, st3 = b3["panel"], b3["x_bio"].to_numpy(np.float32), b3["truth"], b3["seq_tensor"], b3["seq_static"]
        bk3 = p3.block.to_numpy()
        sh_rows = []
        test_conts = ["AF"] if args.smoke else ["AF", "OC", "SA"]
        for cont in test_conts:
            te = np.flatnonzero(p3.CONTINENT == cont)
            tr = np.flatnonzero(p3.CONTINENT != cont)
            tr = tr[~np.isin(bk3[tr], bk3[te])]
            assert len(te) > 0 and not np.intersect1d(bk3[tr], bk3[te]).size
            tr_in_rel, va_in_rel = inner_block_split(bk3[tr], val_frac=0.15, seed=SEED)
            tr_in, va_in = tr[tr_in_rel], tr[va_in_rel]

            ref_cf = run_stage0_refs(b3["x_bio"].iloc[tr], b3["x_bio"].iloc[te], t3[tr], p3.t2_yr.to_numpy()[tr])
            p1_va, p1_te = fit_predict_coupled_xgb(
                xb3[tr_in], t3[tr_in], xb3[va_in], t3[va_in], xb3[te],
                xgb_device=rt["xgb_device"], strategy=xgb_strat,
                lambda_net=selected_lambda_net, n_seeds=n_seeds, max_rounds=xgb_rounds,
            )
            tab_sc = FoldRobustScaler().fit(xb3[tr_in])
            st_sc = FoldRobustScaler().fit(st3[tr_in])
            sq_sc = FoldSequenceScaler(n_cont=20).fit(sq3[tr_in])
            p2_va, p2_te = train_torch_model(
                "resnet", (tab_sc.transform(xb3[tr_in]),), t3[tr_in],
                (tab_sc.transform(xb3[va_in]),), t3[va_in], (tab_sc.transform(xb3[te]),),
                rt=rt, lambda_net=selected_lambda_net, n_seeds=n_seeds, epochs=nn_epochs,
            )
            p3_va, p3_te = train_torch_model(
                "seqnet",
                (sq_sc.transform(sq3[tr_in]), st_sc.transform(st3[tr_in]), tab_sc.transform(xb3[tr_in])), t3[tr_in],
                (sq_sc.transform(sq3[va_in]), st_sc.transform(st3[va_in]), tab_sc.transform(xb3[va_in])), t3[va_in],
                (sq_sc.transform(sq3[te]), st_sc.transform(st3[te]), tab_sc.transform(xb3[te])),
                rt=rt, lambda_net=selected_lambda_net, n_seeds=n_seeds, epochs=nn_epochs,
            )
            w_opt = fit_simplex_fusion([p1_va, p2_va, p3_va], t3[va_in])
            p4_te = make_targets(
                w_opt[0] * p1_te[:, 0] + w_opt[1] * p2_te[:, 0] + w_opt[2] * p3_te[:, 0],
                w_opt[0] * p1_te[:, 1] + w_opt[1] * p2_te[:, 1] + w_opt[2] * p3_te[:, 1],
            )
            for arm, arr in [
                ("B0", ref_cf["B0"]), ("B2_CoordFree", ref_cf["B2"]), ("B3_Poisson_CoordFree", ref_cf["B3_Poisson"]),
                ("P1_Coupled_XGB_CoordFree", p1_te), ("P2_FluxResNet_CoordFree", p2_te),
                ("P3_FluxSeqNet_CoordFree", p3_te), ("P4_FluxFusion_ValOpt", p4_te),
            ]:
                for k, target in enumerate(Y_NAMES):
                    sh_rows.append(dict(
                        continent=cont, min_plots=3, arm=arm, target=target,
                        n_blocks=int(len(np.unique(bk3[te]))),
                        **scores(t3[te, k], arr[:, k]),
                    ))
        write_json_atomic(sh_ckpt, sh_rows)

    # ------------------------------------------------------------------
    # STAGE 4: Save All Result Tables & Phase 1 Gate Verdict
    # ------------------------------------------------------------------
    heartbeat("stage4_saving_tables", 96.0)
    df_metrics = pd.DataFrame(metrics_rows)
    df_loco = pd.DataFrame(loco_rows)
    df_boot = pd.DataFrame(boot_rows)
    df_zero = pd.DataFrame(zero_rows)
    df_pareto = pd.DataFrame(pareto_rows)
    df_dy = pd.DataFrame(dy_rows)
    df_agg = pd.DataFrame(agg_rows)
    df_sh = pd.DataFrame(sh_rows)
    df_fw = pd.DataFrame(fusion_weight_rows)

    df_metrics.to_csv(out_dir / "phase1_spatiotemporal_metrics.csv", index=False)
    df_loco.to_csv(out_dir / "phase1_loco_by_continent.csv", index=False)
    df_boot.to_csv(out_dir / "phase1_block_bootstrap_diffs.csv", index=False)
    df_zero.to_csv(out_dir / "phase1_zero_net_turnover.csv", index=False)
    df_pareto.to_csv(out_dir / "phase1_lambda_pareto_frontier.csv", index=False)
    df_dy.to_csv(out_dir / "phase1_dy_window_stratification.csv", index=False)
    df_agg.to_csv(out_dir / "phase1_spatial_aggregation.csv", index=False)
    df_sh.to_csv(out_dir / "phase1_expanded_sh_n3_loco.csv", index=False)
    df_fw.to_csv(out_dir / "phase1_fusion_weights.csv", index=False)

    gate_eval = evaluate_stage0_gates(df_metrics, df_boot, coupled_arms)
    # Check which arms pass ALL 3 primary protocols (spatial_2deg, double_holdout, LOCO)
    arm_pass_summary = {}
    for arm in coupled_arms:
        prim = [g for g in gate_eval if g["arm"] == arm and g["protocol"] in ("spatial_2deg", "double_holdout", "LOCO")]
        arm_pass_summary[arm] = dict(
            passed_primary_protocols=int(sum(1 for g in prim if g["pass_all"])),
            total_primary_protocols=int(len(prim)),
            all_3_primary_pass=bool(len(prim) == 3 and all(g["pass_all"] for g in prim)),
        )

    summary = dict(
        status="COMPLETE",
        stage="Phase 1 Coupled Mass-Conserving Multi-Task Flux Prototype",
        smoke=bool(args.smoke),
        runtime=rt,
        xgb_strategy=xgb_strat,
        selected_lambda_net=selected_lambda_net,
        n_seeds=n_seeds,
        nn_epochs=nn_epochs,
        xgb_rounds=xgb_rounds,
        boot_draws=boot_draws,
        elapsed_sec=round(time.perf_counter() - START_TIME, 1),
        features=dict(
            stage0_n_cols=int(x_s0.shape[1]),
            coordfree_bio_n_cols=int(x_bio.shape[1]),
            coordfree_bio_cols=list(x_bio.columns),
            seq_shape=list(seq_tensor.shape),
        ),
        arm_pass_summary=arm_pass_summary,
        gate_evaluations=gate_eval,
        lambda_pareto=pareto_rows,
        pooled_net_summary=[
            r for r in metrics_rows
            if r["fold"] == "pooled" and r["target"] == "Net_yr"
        ],
        pooled_zero_net_turnover=[
            r for r in zero_rows
            if r["fold"] == "pooled" and r["target"] == "Turnover_yr"
        ],
    )
    write_json_atomic(out_dir / "PHASE1_COUPLED_FLUX_SUMMARY.json", summary)
    write_json_atomic(hb_path, dict(
        status="COMPLETE",
        stage="done",
        progress_pct=100.0,
        elapsed_sec=round(time.perf_counter() - START_TIME, 1),
        runtime=rt,
        xgb_strategy=xgb_strat,
        arm_pass_summary=arm_pass_summary,
    ))
    log(f"PHASE 1 COMPLETE in {time.perf_counter()-START_TIME:.1f}s! Arm pass summary: {arm_pass_summary}")


if __name__ == "__main__":
    main()
