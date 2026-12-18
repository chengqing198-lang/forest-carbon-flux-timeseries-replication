"""Paper 11 v1.4.0. Python 3.10+, numpy, pandas, pyarrow, sklearn, torch>=2.3, xgboost>=2.1.
python run_paper11_v1_4_0_unified_retrain.py --smoke --data-dir ../../data --out-dir smoke_test_out
python run_paper11_v1_4_0_unified_retrain.py --data-dir /content/data --out-dir /content/out --require-bf16
Rerun the same command to resume. Use persistent storage for VM replacement.
Only B1 uses geographic inputs (original two-date state). B1 and B2 are net-only.
Smoke covers every outer test row but limits training. Never use smoke scores as results.
"""
from __future__ import annotations
import time
START = time.perf_counter()
import argparse
import hashlib
import io
import json
import math
import os
import pickle
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Tuple

if not __debug__:
    raise RuntimeError("Do not disable validation with python -O")
if "--smoke" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
THREADS = min(4, os.cpu_count() or 1)
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = str(THREADS)

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import BallTree
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import xgboost as xgb
except ModuleNotFoundError:
    xgb = None

CUBE = "gfb3_05deg_annual_cube_2001_2024.parquet"
INTERVALS = "gfb3_clean_intervals_2001_2024.parquet"
SP, FW, DH, BUF, CTRL, LOCO = PROTOCOLS = (
    "spatial_2deg_exact395", "forward_2017_exact395", "double_holdout_exact395",
    "spatial_5deg_buffer500km", "spatial_5deg_size_control", "LOCO_exact")
CONTINENTS = ["NA", "EA", "AF", "OC", "SA"]
B0, B1, B2, B3, P1, P2, P3, P4 = ARMS = (
    "B0_Climatology", "B1_StockDiff", "B2_DirectNet_CoordFree", "B3_Uncoupled_CoordFree",
    "P1_Coupled_XGB_CoordFree", "P2_FluxResNet_CoordFree", "P3_FluxSeqNet_CoordFree", "P4_FluxFusion_Equal")
TRUE = "P1_Coupled_XGB_True"
LOSS = dict(w_p=1., w_m=1., tweedie_p=1.25, lambda_net=.25, lambda_turn=.10,
            delta_net=1.5, delta_turn=2.)
KEYS = ["cell_id", "t2_yr", "lat", "lon", "CONTINENT", "block_2deg", "block_5deg"]
RADIUS = 6371.0088


def log(msg):
    print(f"[{time.perf_counter()-START:7.2f}s] {msg}", flush=True)


def integer_blocks(frame):
    lat, lon = (frame[k].to_numpy(np.float64) for k in ("lat", "lon"))
    iy_half = np.rint((lat + 90.0) * 2.0).astype(np.int64)
    ix_half = np.rint((lon + 180.0) * 2.0).astype(np.int64)
    assert np.array_equal(iy_half * 720 + ix_half, frame.cell_id)
    assert np.array_equal(iy_half / 2 - 90, lat) and np.array_equal(ix_half / 2 - 180, lon)
    frame["block_2deg"] = (iy_half // 4) * 180 + (ix_half // 4)
    frame["block_5deg"] = (iy_half // 10) * 72 + (ix_half // 10)


# original feature builder, fold-local transformations and neural architectures.
SEED = 4816
Y_NAMES = ["P_yr", "M_yr", "Net_yr", "Turnover_yr"]
ERA = ["tmean_C", "tmax_C", "precip_mm", "sw_mean", "sw_min",
       "vpd_mean_kpa", "vpd_max_kpa", "rad_mj"]
SAT = ["gpp", "npp", "vcf", "evi_mean", "evi_min", "ndvi_mean"]
STATIC_WITH_COORDS = ["lat05", "lon05", "elev_m", "slope_deg", "treecover2000"]
STATIC_COORDFREE = ["elev_m", "slope_deg", "treecover2000"]
SEQ_LEN = 16

def make_targets(p: np.ndarray, m: np.ndarray) -> np.ndarray:
    p = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    m = np.maximum(np.asarray(m, dtype=np.float64), 0.0)
    return np.column_stack([p, m, p - m, p + m])



def mean_groups(values: np.ndarray, group: np.ndarray, n: int) -> np.ndarray:
    cnt = np.bincount(group, minlength=n).clip(1)
    return np.column_stack([np.bincount(group, weights=v, minlength=n) / cnt for v in values.T])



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

    # Stage 0 stock_fold uses both coordinates, unfilled cumulative series, and year.
    state = cube[STATIC_WITH_COORDS + SAT + ERA + ["loss", "fire", "fire_qa"]].copy()
    for col in ("loss","fire"):
        state["cum_"+col] = np.cumsum(cube[col].to_numpy(float).reshape(-1,24),axis=1).ravel()
    state["year"] = cube.year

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
        mean_dY=("dY", "mean"), min_t1_yr=("t1_yr", "min"),
    )
    panel = panel[panel.n_plots >= min_plots].copy()
    gid = panel.index.get_indexer(pd.MultiIndex.from_frame(raw[["cell_id", "t2_yr"]]))
    keep = gid >= 0
    panel = panel.reset_index()
    integer_blocks(panel)
    panel["strict_post2016_start"] = panel.min_t1_yr >= 2017


    x_bio = df_bio_uniq.iloc[inv[keep]].groupby(gid[keep], sort=True).mean().reset_index(drop=True)
    truth = make_targets(*mean_groups(y_iv[keep, :2], gid[keep], len(panel)).T)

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

    # Static coordinate-free context for sequence model (8 dims)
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
        state=state.to_numpy(np.float32), a=(cell*24+i)[inv], b=(cell*24+j)[inv],
        x_bio=x_bio,
        truth=truth,
        seq_tensor=seq_tensor,
        seq_static=seq_static,
        df_bio_uniq=df_bio_uniq,
        inv=inv,
        y_iv=y_iv,
        gid=gid,
    )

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
        lambda_net: float = 0.25,
        lambda_turn: float = 0.10,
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



def group_ids(block):
    ids = np.full(len(block), -1, np.int8)
    for f, (_, te) in enumerate(GroupKFold(5).split(block, groups=block)):
        ids[te] = f
    assert ids.min() == 0 and pd.Series(ids).groupby(block).nunique().max() == 1
    return ids


def block_sample(block, pool, target, rng):
    """First exact subset in random order. Backtrack a bitset of attainable sizes."""
    keys, counts = np.unique(block[pool], return_counts=True)
    reachable = 1
    history = []
    for i in rng.permutation(len(keys)):
        history.append((reachable, i))
        reachable |= reachable << int(counts[i])
        if (reachable >> target) & 1:
            break
    assert (reachable >> target) & 1
    chosen = []
    for prev, i in reversed(history):
        if not (prev >> target) & 1:
            chosen.append(keys[i])
            target -= int(counts[i])
    assert target == 0
    return pool[np.isin(block[pool], chosen)]


def roles(block, train, test, f, smoke, ladder=False, split=None):
    if split is None:
        ti, vi = inner_block_split(block[train], seed=SEED+f)
        fit, val = train[ti], train[vi]
    else:
        fit, val = split
    assert len(test) and len(fit) and len(val)
    assert not np.intersect1d(block[fit], block[val]).size
    assert not np.intersect1d(train, test).size
    r = np.zeros(len(block), np.int8)
    r[fit], r[val], r[test] = 1, 2, 3
    if smoke:
        rng = np.random.default_rng(SEED+f)
        for subset, limit in [(fit, 2048 if ladder else 256), (val, 512 if ladder else 64)]:
            r[rng.permutation(subset)[limit:]] += 3
    return r


def plan(panel, smoke):
    assert len(panel) == 17264 and panel.block_2deg.nunique() == 395
    assert set(panel.CONTINENT) == set(CONTINENTS)
    b = panel.block_2deg.to_numpy()
    y = panel.t2_yr.to_numpy()
    s = group_ids(b)
    macro = group_ids(panel.block_5deg.to_numpy())
    assert (y >= 2017).sum() == 6056
    xy = np.deg2rad(panel[["lat", "lon"]].to_numpy(float))
    assignments = panel[KEYS+["min_t1_yr", "strict_post2016_start"]].copy()
    assignments["spatial_fold"] = s
    report = {p: [] for p in PROTOCOLS}
    cols = {}
    for p in PROTOCOLS:
        ids = {SP:s, FW:np.where(y>=2017, 0, -1), DH:np.where(y>=2017, s, -1),
               BUF:macro, CTRL:macro, LOCO:pd.Index(CONTINENTS).get_indexer(panel.CONTINENT)}[p]
        cols["fold_id_"+p] = ids.astype(np.int8)
        for f in range(1 if p == FW else 5):
            te = np.flatnonzero(ids == f)
            pool = np.flatnonzero(ids != f)
            split = None
            stats = dict(fold=f, n_test=len(te))
            tr = pool
            if p == DH:
                tr = np.flatnonzero((s != f) & (y <= 2016))
            if p == LOCO:
                stats["continent"] = CONTINENTS[f]
                tr = pool[~np.isin(b[pool], b[te])]
            if p in (SP, DH, LOCO):
                assert not np.intersect1d(b[tr], b[te]).size
            if p in (FW, DH):
                assert y[tr].max() <= 2016 and y[te].min() >= 2017
            if p == BUF:
                tree = BallTree(np.unique(xy[te], axis=0), metric="haversine")
                cells, back = np.unique(xy[pool], axis=0, return_inverse=True)
                dist = tree.query(cells, k=1)[0].ravel()[back.ravel()] * RADIUS
                tr = pool[dist >= 500.]
                minimum = float(dist[dist >= 500.].min())
                assert minimum >= 500.
                stats.update(min_train_test_dist_km=minimum, retained_fraction=len(tr)/len(pool),
                             n_unbuffered=len(pool))
                log(f"buffer {f}: {len(tr)}/{len(pool)} = {len(tr)/len(pool):.9f}, min {minimum:.6f} km")
            if p == CTRL:
                # Exclude straddling blocks so even boundary blocks are sampled intact.
                rng = np.random.default_rng(SEED+f)
                eligible = pool[~np.isin(b[pool], b[te])]
                goal = report[BUF][f]
                fit = block_sample(b, eligible, goal["n_fit"], rng)
                rest = eligible[~np.isin(b[eligible], b[fit])]
                val = block_sample(b, rest, goal["n_val"], rng)
                split = fit, val
                tr = np.sort(np.r_[fit,val])
                err = len(tr)/goal["n_train"]-1
                assert abs(err) <= .02 and np.array_equal(tr, np.flatnonzero(np.isin(b,b[tr])))
                stats.update(relative_size_error=err, buffer_target=goal["n_train"], seed=SEED+f)
                log(f"control {f}: {len(tr)} rows, size difference {err:.2%}")
            r = roles(b,tr,te,f,smoke,split=split)
            cols[f"role_{p}_{f}"] = r
            stats.update(n_train=len(tr), n_fit=int(np.isin(r,[1,4]).sum()), n_val=int(np.isin(r,[2,5]).sum()),
                         actual_fit=int((r==1).sum()), actual_val=int((r==2).sum()))
            report[p].append(stats)
    return pd.concat([assignments,pd.DataFrame(cols)], axis=1), report


def ladder_plan(bundle, assignments, smoke):
    raw = bundle["raw"]
    df = raw[["cell_id","t1_yr","t2_yr","dY","lat05","lon05","CONTINENT","PlotID_public","LAT","LON"]].rename(
        columns={"lat05":"lat","lon05":"lon"}).copy()
    df["interval_id"] = np.arange(len(df))
    df["inv_s0"] = bundle["inv"]
    integer_blocks(df)
    # All 395 landscape blocks retain their exact test folds. Sparse blocks have no panel rows.
    lookup = assignments.groupby("block_2deg").spatial_fold.first()
    b = df.block_2deg.to_numpy()
    folds = df.block_2deg.map(lookup).fillna(-1).to_numpy(np.int8)
    sizes = np.bincount(folds[folds>=0], minlength=5)
    extra, counts = np.unique(b[folds<0], return_counts=True)
    for i in np.argsort(-counts, kind="stable"):
        f = sizes.argmin()
        folds[b==extra[i]] = f
        sizes[f] += counts[i]
    assert folds.min() == 0 and pd.Series(folds).groupby(b).nunique().max() == 1
    df["fold_id"] = folds
    df["in_panel_block"] = np.isin(b, lookup.index)
    for f in range(5):
        df[f"role_ladder_{f}"] = roles(b,np.flatnonzero(folds!=f),np.flatnonzero(folds==f),f,smoke,True)
    log(f"Ladder: {len(df)} intervals, {len(lookup)} panel blocks + {len(extra)} sparse blocks")
    return df

def make_coupled_xgb_objective(init_eta, labels, inverse=None, **cfg):
    """Exact Huber scores, with diagonal Gauss-Newton curvature as in original.
    Never evaluate a nonlinear Huber score on the mean label of a signature.
    """
    n = len(labels) if inverse is None else int(inverse.max())+1
    def reduce(x):
        return x if inverse is None else np.bincount(inverse, weights=x, minlength=n)
    count = 1. if inverse is None else np.bincount(inverse, minlength=n)
    yp, ym = labels[:,:2].T
    sp, sm = reduce(yp), reduce(ym)
    q = cfg["tweedie_p"]
    terms = [(sign, yp + sign*ym, cfg["lambda_"+k], cfg["delta_"+k])
             for sign,k in [(-1,"net"), (1,"turn")]]
    def objective(predt, dtrain):
        p, m = np.exp(np.clip(predt.reshape(-1,2) + init_eta, -6., 4.5)).T
        u, v = count*p**(2-q), sp*p**(1-q)
        gp, gm = cfg["w_p"]*(u-v), cfg["w_m"]*(count*m-sm)
        hp, hm = cfg["w_p"]*((2-q)*u+(q-1)*v), cfg["w_m"]*count*m
        for sign, target, weight, delta in terms:
            pred = p + sign*m
            residual = (pred if inverse is None else pred[inverse]) - target
            psi = weight*reduce(np.clip(residual, -delta, delta))
            curvature = weight*reduce(np.abs(residual)<delta)
            gp += p*psi
            gm += sign*m*psi
            hp += p*p*curvature
            hm += m*m*curvature
        return (np.column_stack((gp,gm)).astype(np.float32),
                np.column_stack((hp,hm)).astype(np.float32))
    return objective


def test_objective():
    # Heterogeneous labels within each group, including both tails of Huber.
    pm = np.array([[.7,1.], [2.,.2], [1.,1.2], [5.,9.], [8.,.1]])
    inv = np.array([0,1,0,0,1])
    eta = np.log([[1.1,.9],[2.,.7]])
    g,h = make_coupled_xgb_objective(0,pm,inv,**LOSS)(eta,None)
    gr,hr = make_coupled_xgb_objective(0,pm,**LOSS)(eta[inv],None)
    for res, reference in ((g,gr),(h,hr)):
        np.testing.assert_allclose(res, np.array([reference[inv==i].sum(0) for i in range(2)]),atol=2e-6)
    z = torch.tensor(eta, requires_grad=True)
    p,m = z.exp()[torch.tensor(inv)].T
    (len(pm)*CoupledFluxLoss(**LOSS)(p,m,torch.tensor(pm))).backward()
    np.testing.assert_allclose(g,z.grad.numpy(),atol=2e-6)


def score(pm,y):
    diff = pm-y[:,:2]
    return float(np.abs(diff[:,0]-diff[:,1]).mean()+np.abs(diff).mean())


def as_bytes(obj):
    buf = io.BytesIO()
    torch.save(obj,buf)
    return buf.getvalue()


class TreeCheckpoint(xgb.callback.TrainingCallback if xgb else object):
    """Carry early stopping across restarts, including the validation optimum."""
    def __init__(self,path):
        self.path = path
        self.last = time.monotonic()

    def after_iteration(self,model,epoch,evals_log):
        metric = next(iter(evals_log["val"].values()))[-1]
        assert math.isfinite(metric)
        it = model.num_boosted_rounds()-1
        if model.attr("best_score") is None or metric < model.best_score:
            model.set_attr(best_score=str(metric),best_iteration=str(it))
        if it-model.best_iteration >= 35:
            return True
        if time.monotonic()-self.last >= 90:
            with atomic(self.path) as fp:
                fp.write(model.save_raw(raw_format="ubj"))
            self.last = time.monotonic()
        return False


def train_tree(path,params,train,val,rounds,**kwargs):
    prior = None
    if path.exists():
        prior = xgb.Booster()
        prior.load_model(bytearray(path.read_bytes()))
        rounds -= prior.num_boosted_rounds()
        params = {k:v for k,v in params.items() if k!="base_score"}
        if rounds==0 or prior.num_boosted_rounds()-1-prior.best_iteration>=35:
            return prior
    return xgb.train(params,train,num_boost_round=rounds,evals=[(val,"val")],verbose_eval=False,
                     callbacks=[TreeCheckpoint(path)],xgb_model=prior,**kwargs)


def xgb_fit(cfg, x, y, va, te, arm, seed, work, inv=None, va_inv=None):
    # x and va contain unique feature rows for the ladder. y is never collapsed for Huber.
    xva,yva = va
    w = None if inv is None else np.bincount(inv)
    mean = y if inv is None else mean_groups(y,inv,len(x))
    def matrix(data,label=None,weight=None):
        return xgb.DMatrix(data,label=label,weight=weight,nthread=THREADS)
    test = matrix(te)
    params = dict(tree_method="hist", device=cfg["xgb_device"], nthread=THREADS, max_bin=cfg["max_bin"],
                  max_depth=6,min_child_weight=12.,learning_rate=.045,subsample=.80,
                  colsample_bytree=.75,reg_lambda=4.,reg_alpha=.5,seed=seed)
    rounds = cfg["max_rounds"]
    if arm in (B2,B3):
        models, preds = {}, []
        for j in ([2] if arm==B2 else [0,1]):
            obj = ["reg:tweedie","count:poisson","reg:squarederror"][j]
            settings = dict(params,objective=obj,eval_metric="mae")
            if j==0:
                settings["tweedie_variance_power"] = LOSS["tweedie_p"]
            train = matrix(x,mean[:,j],w)
            val = matrix(xva if va_inv is None else xva[va_inv], yva[:,j])
            partial = work.with_suffix(f".{j}.ubj")
            model = train_tree(partial,settings,train,val,rounds)
            if arm==B3 and j==0 and not cfg["smoke"]:
                # Keep the first independent tree while training its companion.
                with atomic(partial) as fp:
                    fp.write(model.save_raw(raw_format="ubj"))
            model = model[:model.best_iteration+1]
            preds.append(model.predict(test).astype(float))
            models[f"{Y_NAMES[j]}.ubj"] = bytes(model.save_raw(raw_format="ubj"))
        return (preds[0] if arm==B2 else np.column_stack(preds)), models, {}
    init = np.log(np.maximum(y[:,:2].mean(0),.25))
    objective = make_coupled_xgb_objective(init,y,inv,**LOSS)
    def decode(a):
        return np.exp(np.clip(a.reshape(-1,2)+init,-6.,4.5))
    def metric(a,d):
        pm = decode(a)
        return "coupled_mae", score(pm if va_inv is None else pm[va_inv],yva)
    params.update(multi_strategy="multi_output_tree",num_target=2,base_score=0.,
                  disable_default_eval_metric=1)
    # The custom objective already sums gradients. DMatrix weights inform histogram binning.
    train, val = matrix(x,mean[:,:2],w),matrix(xva)
    model = train_tree(work.with_suffix(".ubj"),params,train,val,rounds,obj=objective,custom_metric=metric)
    best = int(model.best_iteration)+1
    out = decode(model.predict(test,iteration_range=(0,best)))
    return out, {"tree.ubj":bytes(model.save_raw(raw_format="ubj"))}, dict(
        init_eta=init.tolist(),best_rounds=best,rounds=model.num_boosted_rounds(),link="exp(clip(margin+init_eta,-6,4.5))")


def stock_fold(d, tr, te, smoke, panel):
    raw, a, b, state = (d[k] for k in ("raw","a","b","state"))
    if panel:
        gid = d["gid"]
        itr, ite = (np.flatnonzero(np.isin(gid, rows)) for rows in (tr,te))
    else:
        itr, ite = tr,te
    keys = np.r_[a[itr],b[itr]]
    cnt = np.bincount(keys,minlength=len(state))
    sums = np.bincount(keys,weights=np.r_[raw.AGB1.to_numpy()[itr],raw.AGB2.to_numpy()[itr]],minlength=len(state))
    keep = cnt>0
    model = HistGradientBoostingRegressor(loss="squared_error",learning_rate=.065,
        max_iter=25 if smoke else 125,max_leaf_nodes=19,min_samples_leaf=22,
        l2_regularization=2,early_stopping=False,random_state=SEED)
    model.fit(state[keep],sums[keep]/cnt[keep],sample_weight=cnt[keep])
    held, index = np.unique(np.r_[a[ite],b[ite]],return_inverse=True)
    start,end = np.split(model.predict(state[held])[index.ravel()],2)
    net = (end-start)/raw.dY.to_numpy()[ite]
    if panel:
        g = pd.Index(te).get_indexer(gid[ite])
        assert (g>=0).all() and np.bincount(g).min()>0
        net = mean_groups(net[:,None],g,len(te))[:,0]
    return net, {"stock.pkl":pickle.dumps(model,protocol=5)}, dict(n_raw_train=len(itr))


def neural_data(d, tr, va, te, device):
    tab, st, sq = d["x_bio"].to_numpy(np.float32),d["seq_static"],d["seq_tensor"]
    scalers = (FoldSequenceScaler().fit(sq[tr]), FoldRobustScaler().fit(st[tr]), FoldRobustScaler().fit(tab[tr]))
    def convert(rows):
        return tuple(torch.from_numpy(sc.transform(x[rows])).to(device)
                     for sc,x in zip(scalers,(sq,st,tab)))
    meta = [{k:np.asarray(v).tolist() for k,v in vars(sc).items()} for sc in scalers]
    return [convert(rows) for rows in (tr,va,te)], meta


def neural_fit(cfg, data, ytr, yva, arm, seed, work):
    inputs, scalers = data
    dev = cfg["device"]
    torch.manual_seed(seed)
    init = np.maximum(ytr[:,:2].mean(0),.25).tolist()
    if arm==P2:
        train, val, test = [(z[-1],) for z in inputs]
        args = [train[0].shape[1],*init]
        net = FluxResNetCoupled(*args)
    else:
        train,val,test = inputs
        args = [train[0].shape[2],train[1].shape[1],train[2].shape[1],*init]
        net = FluxSeqNetCoupled(*args)
    net = net.to(dev)
    target = torch.from_numpy(ytr[:,:2].astype(np.float32)).to(dev)
    loss_fn = CoupledFluxLoss(**LOSS)
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.002,**({"fused":True} if dev=="cuda" else {}))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg["epochs"],eta_min=.0015*.03)
    def amp():
        return torch.autocast(device_type=dev,enabled=cfg["bf16"],dtype=torch.bfloat16)
    @torch.no_grad()
    def predict(tensors):
        net.eval()
        with amp():
            outputs = [torch.stack(net(*(x[j:j+1024] for x in tensors)),dim=1)
                       for j in range(0,len(tensors[0]),1024)]
        return torch.cat(outputs).float().cpu().numpy().astype(float)
    best, state, wait = math.inf,None,0
    steps = 0
    t = time.perf_counter()
    first = 0
    if work.exists():
        saved = torch.load(work,map_location="cpu",weights_only=True)
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        best,wait,state = saved["best"],saved["wait"],saved["state"]
        first,steps = saved["epoch"],saved["steps"]
        torch.set_rng_state(saved["rng"])
        if dev=="cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
    last = time.monotonic()
    for ep in range(first,cfg["epochs"]):
        net.train()
        for idx in torch.randperm(len(target),device=dev).split(512):
            opt.zero_grad(set_to_none=True)
            with amp():
                p,m = net(*(x[idx] for x in train))
            loss = loss_fn(p,m,target[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            steps += 1
        sched.step()
        value = score(predict(val),yva)
        assert math.isfinite(value)
        if value < best - 1e-5:
            best, wait = value,0
            state = {k:v.detach().clone() for k,v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 12:
                break
        if time.monotonic()-last >= 90 and ep+1 < cfg["epochs"]:
            with atomic(work) as fp:
                torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                                state=state,best=best,wait=wait,epoch=ep+1,steps=steps,
                                rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if dev=="cuda" else None),fp)
            last = time.monotonic()
    train_sec = time.perf_counter()-t
    net.load_state_dict(state)
    return predict(test), {"weights.pt":as_bytes({k:v.cpu() for k,v in state.items()})}, dict(
        constructor=args,scalers_seq_static_tab=scalers,epochs=ep+1,steps=steps,train_val_sec=train_sec,bf16=cfg["bf16"])

@contextmanager
def atomic(path):
    temp = path.with_name(path.name+".part")
    with temp.open("wb") as fp:
        yield fp
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(temp,path)


def encoded(data):
    return json.dumps(data,sort_keys=True,allow_nan=False,indent=2).encode()


def write_json(path,data):
    with atomic(path) as fp:
        fp.write(encoded(data))


def sha(path):
    with path.open("rb") as fp:
        h = hashlib.sha256()
        for buf in iter(lambda:fp.read(1048576),b""):
            h.update(buf)
        return h.hexdigest()


def check_numbers(frame):
    assert not frame.isna().any().any()
    for _,v in frame.select_dtypes(include="number").items():
        assert np.isfinite(v).all()


class Run:
    """Atomic per-model archives include deployable weights, metadata and held-out predictions.
    Resume reads numeric predictions only, never unpickles a model.
    """
    def __init__(self,out,cfg):
        out.mkdir(parents=True,exist_ok=True)
        self.cfg,self.out = cfg,out
        self.file = out/"progress.json"
        self.key = hashlib.sha256(encoded(cfg)).hexdigest()
        self.reused = 0
        if self.file.exists():
            self.state = json.loads(self.file.read_text(encoding="utf8"))
            if self.state["key"] != self.key:
                raise RuntimeError("Code, data, environment or mode changed. Choose a new --out-dir.")
        else:
            self.state = dict(config=cfg,key=self.key,complete={},models={},status="running")
            self.save()

    def save(self):
        write_json(self.file,self.state)

    def done(self,path):
        digest = self.state["complete"].get(path.name)
        return digest and path.is_file() and sha(path)==digest

    def commit(self,path):
        self.state["complete"][path.name] = sha(path)
        self.save()

    def archive(self, name, f, arm, seed, fit, n):
        rel = f"checkpoints/{name}/fold{f}/{arm}_{seed}.zip"
        path = self.out/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        info = self.state["models"].get(rel)
        if not (info and path.exists() and sha(path)==info["sha256"]):
            t = time.perf_counter()
            work = path.with_suffix(".resume")
            pred, files, meta = fit(work)
            seconds = time.perf_counter()-t
            assert np.isfinite(pred).all()
            meta.update(key=self.key,protocol=name,fold=f,arm=arm,seed=seed,seconds=seconds)
            with atomic(path) as fp, zipfile.ZipFile(fp,"w") as z:
                z.writestr("metadata.json",encoded(meta))
                with z.open("oof.npy","w") as dest:
                    np.save(dest,pred,allow_pickle=False)
                for k,v in files.items():
                    z.writestr(k,v)
            self.state["models"][rel] = dict(sha256=sha(path),arm=arm,seconds=seconds,
                **{k:meta[k] for k in ("steps","train_val_sec","epochs","rounds") if k in meta})
            self.save()
            for suffix in (".resume",".ubj",".0.ubj",".1.ubj",".2.ubj"):
                work.with_suffix(suffix).unlink(missing_ok=True)
        else:
            self.reused += 1
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None and json.loads(z.read("metadata.json"))["key"]==self.key
            p = np.load(io.BytesIO(z.read("oof.npy")),allow_pickle=False)
            assert p.shape == ((n,) if arm in (B1,B2) else (n,2)) and np.isfinite(p).all()
            return p


def fit_fold(run,d,name,f,r):
    cfg = run.cfg
    ladder = name=="ladder"
    tr,va,te = (np.flatnonzero(r==k) for k in [1,2,3])
    outer = np.flatnonzero((r!=0)&(r!=3))
    y = d["y_iv"] if ladder else d["truth"]
    pred = {}
    if not ladder:
        # Climatology has no validation/tuning. Use the entire outer training mean.
        pred[B0] = make_targets(*np.tile(y[outer,:2].mean(0),(len(te),1)).T)
    pred[B1] = run.archive(name,f,B1,SEED,lambda work:stock_fold(d,outer,te,cfg["smoke"],not ladder),len(te))
    if ladder:
        x = d["df_bio_uniq"].to_numpy(np.float32)
        def compact(rows):
            u, inverse = np.unique(d["inv"][rows],return_inverse=True)
            return x[u], inverse.ravel()
        xt,inv = compact(tr)
        xv,vi = compact(va)
        xe,ei = compact(te)
    else:
        x = d["x_bio"].to_numpy(np.float32)
        xt,xv,xe = x[tr],x[va],x[te]
        inv = vi = ei = None
    for arm in (B2,B3,TRUE if ladder else P1):
        def fit_tree(work):
            p,models,meta = xgb_fit(cfg,xt,y[tr],(xv,y[va]),xe,arm,seed,work,inv,vi)
            return (p if ei is None else p[ei]),models,meta
        seeds = [SEED+101*i for i in range(cfg["n_seeds"] if arm in (P1,TRUE) else 1)]
        parts = []
        for seed in seeds:
            parts.append(run.archive(name,f,arm,seed,fit_tree,len(te)))
        out = np.mean(parts,axis=0)
        pred[arm] = out if arm==B2 else make_targets(*out.T)
    if not ladder:
        data = neural_data(d,tr,va,te,cfg["device"])
        for arm in (P2,P3):
            parts = []
            for i in range(cfg["n_seeds"]):
                seed = SEED+313*i
                def fit_net(work):
                    return neural_fit(cfg,data,y[tr],y[va],arm,seed,work)
                parts.append(run.archive(name,f,arm,seed,fit_net,len(te)))
            pred[arm] = make_targets(*np.mean(parts,axis=0).T)
        pred[P4] = make_targets(*((pred[P1][:,:2]+pred[P2][:,:2]+pred[P3][:,:2])/3.).T)
    log(f"{name} fold {f} done, n_test={len(te)}")
    return te,pred


def collect(run,d,name,frame,arms):
    years = frame.t2_yr.to_numpy()
    covered = np.zeros(len(frame),np.int8)
    vals = {a:np.empty(len(frame) if a in (B1,B2) else (len(frame),4),float) for a in arms}
    for f in range(1 if name==FW else 5):
        te,parts = fit_fold(run,d,name,f,frame[f"role_{name}_{f}"].to_numpy())
        assert set(parts)==set(arms)
        covered[te] += 1
        for a,p in parts.items():
            vals[a][te] = p
    valid = years>=2017 if name in (FW,DH) else np.ones(len(frame),bool)
    assert np.array_equal(covered,valid)
    return {a:p[valid] for a,p in vals.items()}


def arrays(df):
    return {k:v.to_numpy(str if k=="CONTINENT" else None) for k,v in df.items()}


def check_flux(vals,n):
    worst = 0.
    for a,p in vals.items():
        assert np.isfinite(p).all(),a
        if a in (B1,B2):
            assert p.shape==(n,)
            continue
        assert p.shape==(n,4) and p[:,:2].min()>=0
        worst = max(worst,float(np.max(np.abs(p[:,0]-p[:,1]-p[:,2]))),
                    float(np.max(np.abs(p[:,0]+p[:,1]-p[:,3]))))
    assert worst < 1e-12
    if P4 in vals:
        np.testing.assert_allclose(vals[P4],(vals[P1]+vals[P2]+vals[P3])/3.,rtol=0,atol=1e-12)
    return worst


def predict_seed(archive, tab, seq=None, static=None, device="cpu"):
    """Reload one P1/P2/P3 seed from its ZIP. Inputs are unscaled original features.
    For the ladder use the interval signature table in place of panel tabular rows.
    """
    tab = np.asarray(tab,np.float32)
    with zipfile.ZipFile(archive) as z:
        meta = json.loads(z.read("metadata.json"))
        arm = meta["arm"]
        if arm in (P1,TRUE):
            bst = xgb.Booster()
            bst.load_model(bytearray(z.read("tree.ubj")))
            bst.set_param({"device":device,"nthread":THREADS})
            margin = bst.predict(xgb.DMatrix(tab,nthread=THREADS),iteration_range=(0,meta["best_rounds"]))
            return make_targets(*np.exp(np.clip(margin+meta["init_eta"],-6.,4.5)).T)
        cls = {P2:FluxResNetCoupled,P3:FluxSeqNetCoupled}[arm]
        net = cls(*meta["constructor"])
        net.load_state_dict(torch.load(io.BytesIO(z.read("weights.pt")),map_location="cpu",weights_only=True))
    net.to(device).eval()
    sc = [FoldSequenceScaler(), FoldRobustScaler(), FoldRobustScaler()]
    for scaler,params in zip(sc,meta["scalers_seq_static_tab"]):
        for k,v in params.items():
            setattr(scaler,k,int(v) if k=="n_cont" else np.asarray(v,np.float32 if k in ("mean","std") else float))
    inputs = [sc[2].transform(tab)]
    if arm==P3:
        inputs = [sc[0].transform(seq),sc[1].transform(static),*inputs]
    with torch.no_grad(), torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda" and meta["bf16"]):
        parts = [torch.stack(net(*(torch.from_numpy(v[i:i+1024]).to(device) for v in inputs)),dim=1)
                 for i in range(0,len(tab),1024)]
    return make_targets(*torch.cat(parts).float().cpu().numpy().T)


def panel_run(run,d,frame,p):
    path = run.out/f"v1_4_0_oof_{p}.npz"
    ids = frame["fold_id_"+p].to_numpy()
    test = np.flatnonzero(ids>=0)
    # Unprefixed keys align with OOF rows. panel_* always includes all 17,264 rows.
    meta = {"panel_"+k:v for k,v in arrays(frame).items()}
    meta.update(arrays(frame.iloc[test][KEYS+["min_t1_yr","strict_post2016_start"]]))
    meta.update(panel_index=test,fold_id=ids[test],truth=d["truth"][test],
                target_names=np.asarray(Y_NAMES),protocol=np.asarray(p),smoke=np.asarray(run.cfg["smoke"]))
    if not run.done(path):
        pred = collect(run,d,p,frame,ARMS)
        check_flux(pred,len(test))
        with atomic(path) as fp:
            np.savez(fp,**meta,**pred)
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)==set(meta)|set(ARMS)
        for k,v in meta.items():
            assert np.array_equal(z[k],v),k
        vals = {a:z[a] for a in ARMS}
        if p==SP and run.cfg["smoke"]:
            rows = np.flatnonzero(ids==0)
            for arm in (P1,P2,P3):
                file = run.out/f"checkpoints/{p}/fold0/{arm}_{SEED}.zip"
                restored = predict_seed(file,d["x_bio"].iloc[rows],d["seq_tensor"][rows],d["seq_static"][rows])
                np.testing.assert_allclose(restored,vals[arm][rows],rtol=1e-6,atol=1e-6)
        for f in np.unique(ids[test]):
            r = frame[f"role_{p}_{f}"].to_numpy()
            mean = d["truth"][(r!=0)&(r!=3),:2].mean(0)
            assert np.all(vals[B0][ids[test]==f,:2]==mean)
        err = check_flux(dict(vals,truth=z["truth"]),len(test))
    run.commit(path)
    return err

LADDER_ARMS = [B1,B2,B3,TRUE]
TIERS = [(0.,1,.1),(.1,10,10000.),(.25,15,62500.),(.5,20,250000.),(1.,40,1000000.),(2.,80,4000000.)]


def ladder_metrics(df,values,smoke):
    rows = []
    lat,lon = df.LAT.to_numpy(),df.LON.to_numpy()
    for deg,minimum,area in TIERS:
        if deg:
            key = np.floor(lat/deg).astype(np.int64)*10000+np.floor(lon/deg).astype(np.int64)
            _,codes,counts = np.unique(key,return_inverse=True,return_counts=True)
            use = counts>=minimum
            n = int(counts[use].sum())
        else:
            n = len(df)
        def aggregate(x):
            if not deg:
                return x
            return np.bincount(codes,weights=x)[use]/counts[use]
        truth = [aggregate(v) for v in values["truth"].T]
        for arm in LADDER_ARMS:
            # No artificial gain/loss decomposition of a net-only prediction.
            net_only = arm in (B1,B2)
            for j in ([2] if net_only else range(4)):
                y = truth[j]
                p = aggregate(values[arm] if net_only else values[arm][:,j])
                e = p-y
                rows.append(dict(smoke=smoke,ladder="GFB3_474k_intervals",scale=f"{deg:g}deg" if deg else "plot",
                    grid_deg=deg,area_ha=area,min_plots=minimum,n_intervals=n,n=len(y),arm=arm,target=Y_NAMES[j],
                    mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),bias=e.mean(),r2=1.-np.mean(e**2)/np.var(y)))
    return pd.DataFrame(rows)


def ladder_run(run,d,frame):
    path = run.out/"v1_4_0_474k_ladder_oof.parquet"
    csv = run.out/"v1_4_0_6tier_ladder.csv"
    names = {a:[a] if a in (B1,B2) else [a+"__"+k for k in Y_NAMES] for a in [*LADDER_ARMS,"truth"]}
    if not run.done(path):
        vals = collect(run,d,"ladder",frame,LADDER_ARMS)
        vals["truth"] = d["y_iv"]
        check_flux(vals,474221)
        df = frame.copy()
        for a,cols in names.items():
            df[cols] = vals[a].reshape(len(frame),-1)
        df["smoke"] = run.cfg["smoke"]
        with atomic(path) as fp:
            df.to_parquet(fp,index=False)
        del df,vals
    df = pd.read_parquet(path)
    check_numbers(df)
    pd.testing.assert_frame_equal(df[frame.columns],frame,check_exact=True)
    assert (df.smoke==run.cfg["smoke"]).all()
    vals = {a:df[cols[0]].to_numpy() if len(cols)==1 else df[cols].to_numpy() for a,cols in names.items()}
    assert np.array_equal(vals["truth"],d["y_iv"])
    err = check_flux(vals,474221)
    run.commit(path)
    table = ladder_metrics(df,vals,run.cfg["smoke"])
    if not run.done(csv):
        with atomic(csv) as fp:
            fp.write(table.to_csv(index=False).encode())
    table2 = pd.read_csv(csv)
    pd.testing.assert_frame_equal(table2,table,rtol=1e-12,atol=1e-12)
    check_numbers(table2)
    assert len(table2)==60 and table2.scale.nunique()==6 and set(table2.arm)==set(LADDER_ARMS)
    run.commit(csv)
    return err


def hardware(args):
    gpu = not args.smoke and torch.cuda.is_available()
    cc = torch.cuda.get_device_capability()[0] if gpu else 0
    bf = gpu and cc>=8 and torch.cuda.is_bf16_supported()
    if args.require_bf16 and not bf:
        raise SystemExit("--require-bf16 needs a CUDA GPU with cc_major >= 8 and native bf16")
    device = "cuda" if gpu else "cpu"
    xdev = device
    if gpu:
        try:
            rng = np.random.default_rng(SEED)
            probe = xgb.DMatrix(rng.normal(size=(96,5)),label=rng.random((96,2)))
            bst = xgb.train(dict(tree_method="hist",multi_strategy="multi_output_tree",device="cuda",
                                 base_score=0.,num_target=2),probe,num_boost_round=2,
                            obj=make_coupled_xgb_objective(np.zeros(2),probe.get_label().reshape(-1,2),**LOSS))
            if "cuda" not in json.loads(bst.save_config())["learner"]["generic_param"]["device"]:
                raise RuntimeError("XGBoost fell back to CPU")
        except (xgb.core.XGBoostError,RuntimeError) as e:
            log(f"CUDA vector trees unavailable: {str(e)[:180]}. Keeping multi_output_tree on CPU.")
            xdev = "cpu"
    return dict(device=device,bf16=bf,cc_major=cc,gpu=torch.cuda.get_device_name() if gpu else "none",
                xgb_device=xdev,smoke=args.smoke,n_seeds=1 if args.smoke else 3,
                max_rounds=25 if args.smoke else 460,epochs=2 if args.smoke else 65,
                max_bin=32 if args.smoke else 256,loss=LOSS,threads=THREADS)


def estimate(models,report):
    # prior L4 folds (390.4-3.5)s,
    # eleven XGB-only folds (483.8-390.4)s, and five 2-seed ladder folds (584.6-555.1)s.
    # A100 has no local calibration. Only scale the NN portion in that scenario.
    samples = list(models.values())
    steps = {}
    for arm in (P2,P3):
        m = [s for s in samples if s["arm"]==arm]
        steps[arm] = round(1000*sum(s["train_val_sec"] for s in m)/sum(s["steps"] for s in m),3)
    batches = [math.ceil(f["n_fit"]/512) for p in PROTOCOLS for f in report[p]]
    equiv = sum(batches)/np.mean(batches[:5])
    xgb_fold = (483.8-390.4)/11
    neural = ((390.4-3.5)/5-xgb_fold)*equiv
    measured = sum(s["seconds"] for s in samples if s["arm"] in (B1,B2,B3,TRUE))
    def scenario(speed):
        # Vary stopping time, data pipeline cost, extra baselines and full interval reduction.
        return [round(float(neural*nn/speed+xgb_fold*26+max(measured*mult,baseline))/60,1)
                for nn,mult,baseline in [(0.55,4,120),(1.15,14,420)]]
    result = dict(train_plus_validation_ms_per_step=steps,measured_baselines_and_ladder_tree_seconds=round(measured,3),
                  full_batches_per_epoch_per_seed_per_architecture=sum(batches),
                  L4_minutes=scenario(1.),A100_minutes=scenario(1.65),
                  basis="Historical prior L4, 55-115% neural time adjusted by batches. A100 assumes 1.65x neural throughput. Extra baseline and ladder allowance 2-7 min or 4-14x smoke if larger. Planning scenarios only.")
    log(f"Measured training + validation ms/step: {steps}. Estimated full L4 {result['L4_minutes']} min, "
        f"A100 {result['A100_minutes']} min (historical L4 + smoke, A100 assumed, not benchmarks)")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--require-bf16",action="store_true")
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--out-dir",type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    data = args.data_dir or next((p for p in [here,here/"data",here.parent.parent/"data"] if (p/CUBE).exists()),here)
    out = args.out_dir or here/("smoke_test_out" if args.smoke else "out")
    cfg = hardware(args)
    torch.set_num_threads(THREADS)
    log(f"Device {cfg['device']}, bf16={cfg['bf16']}, XGB hist multi_output_tree={cfg['xgb_device']}")
    test_objective()
    cfg.update(version="1.4.0",code_sha256=sha(Path(__file__)),data_sha256={k:sha(data/k) for k in (CUBE,INTERVALS)},
               packages={m.__name__:str(m.__version__) for m in [sklearn,torch,pd,xgb,np]},
               roles={"0":"excluded","1":"fit","2":"validation","3":"test",
                      "4":"fit omitted in smoke","5":"validation omitted in smoke"},
               baselines="B0 outer mean. B1 outer endpoints. B2/B3 use fit and validation. B1/B2 are net only.",
               continents=CONTINENTS,targets=Y_NAMES,earth_radius_km=RADIUS)
    d = build_features_and_sequences(data)
    panel = d["panel"]
    frame,report = plan(panel,args.smoke)
    assert d["seq_tensor"].shape==(17264,16,24) and d["x_bio"].shape==(17264,92)
    cfg["feature_names"] = list(d["x_bio"].columns)
    cfg["split_digest"] = hashlib.sha256(pd.util.hash_pandas_object(frame).values.tobytes()).hexdigest()
    run = Run(out,cfg)
    path = out/"fold_assignments.parquet"
    if not run.done(path):
        with atomic(path) as fp:
            frame.to_parquet(fp,index=False)
    saved = pd.read_parquet(path)
    pd.testing.assert_frame_equal(saved,frame,check_exact=True)
    check_numbers(saved)
    run.commit(path)
    errors = [panel_run(run,d,saved,p) for p in PROTOCOLS]
    ladder = ladder_plan(d,saved,args.smoke)
    errors.append(ladder_run(run,d,ladder))
    models = run.state["models"]
    assert len(models)==26*(3+3*cfg["n_seeds"])+5*(3+cfg["n_seeds"])
    assert len(run.state["complete"])==9
    assert all(run.done(out/k) for k in run.state["complete"])
    for rel,entry in models.items():
        assert sha(out/rel)==entry["sha256"]
    receipt = dict(status="PASS",config=cfg,n_panel=len(panel),n_blocks_2deg=panel.block_2deg.nunique(),
                   n_straddling=int((saved.groupby("block_2deg").spatial_fold.nunique()>1).sum()),
                   n_strict_post2016_start=int(panel.strict_post2016_start.sum()),
                   n_ladder=len(ladder),n_ladder_blocks=ladder.block_2deg.nunique(),
                   n_extra_blocks=ladder.block_2deg.nunique()-395,folds=report,
                   n_nan_inf=0,max_mass_residual=max(errors),output_sha256=run.state["complete"],
                   model_archives=len(models),reused_archives=run.reused,
                   n_test={p:int((saved["fold_id_"+p]>=0).sum()) for p in PROTOCOLS})
    if args.smoke:
        receipt["gpu_estimate"] = estimate(models,report)
    run.state.update(status="complete",folds=report)
    run.save()
    assert json.loads(run.file.read_bytes())==run.state
    receipt["elapsed_sec"] = round(time.perf_counter()-START,3)
    path = out/("SMOKE_RECEIPT.json" if args.smoke else "FULL_RECEIPT.json")
    # A verification-only rerun must not replace the original training duration.
    prior = json.loads(path.read_bytes()) if path.exists() else {}
    if prior.get("output_sha256")!=run.state["complete"] or prior.get("config")!=cfg:
        write_json(path,receipt)
    verified = json.loads(path.read_bytes())
    assert verified["status"]=="PASS" and verified["output_sha256"]==run.state["complete"]
    log(f"PASS: 17264 rows, 395 blocks, zero straddling, zero nonfinite, mass residual {max(errors):g}. {path}")


if __name__=="__main__":
    with threadpool_limits(limits=THREADS):
        main()

