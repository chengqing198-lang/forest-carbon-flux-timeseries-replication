"""Track B Zero-Shot External Forest Flux Tower & Hubau 2020 Tropical Evaluation.

Loads the frozen 5-fold GFB3-trained deployable models exported by Phase 1b
(P1_Coupled_XGB_lam025, P2_FluxResNet_CoordFree, P3_FluxSeqNet_CoordFree,
P4_FluxFusion) and runs strictly ZERO-SHOT out-of-distribution inference on:
  1. 151 deduplicated global forest eddy-covariance towers (1,143 site-years,
     2001-2024, Zenodo 10.5281/zenodo.21635729, CC-BY-4.0) — testing BOTH
     multi-year (>=3 yr) cross-site coherence AND within-site interannual
     -NEE anomaly coherence (strictly separating -NEE ecosystem exchange from
     live aboveground biomass dAGB!).
  2. Hubau et al. (2020, Nature; DOI 10.5521/Forestplots.net/2019_1) 514-plot
     African (AfriTRON) & Amazonian (RAINFOR) tropical repeat forest benchmark.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import torch

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    xgb = None
    HAS_XGB = False


def load_p1(script_path: Path):
    spec = importlib.util.spec_from_file_location("p1_flux_b", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_tower_features_and_sequences(
    p1, cube: pd.DataFrame, windows: pd.DataFrame, expected_cols: List[str],
):
    """Builds EXACTLY the same 92 coordinate-free biophysical features +
    (N, 16, 24) causal sequence tensor + (N, 8) static context as Phase 1."""
    cube = cube.sort_values(["uid", "year"]).reset_index(drop=True).copy()
    uids = pd.Index(cube.uid.unique())
    years = np.arange(2001, 2025)
    assert np.array_equal(cube.year.to_numpy().reshape(-1, 24), np.tile(years, (len(uids), 1)))

    qa = cube.fire.notna()
    land = cube.treecover2000.notna() & cube.loss.notna()
    cube["fire_qa"] = qa.astype(np.float32)
    cube["fire"] = cube.fire.mask(~qa & land, 0.0)

    ann_cols = p1.SAT + p1.ERA + ["loss", "fire", "fire_qa"]
    mats = {col: cube[col].to_numpy(np.float64).reshape(-1, 24) for col in ann_cols}
    static_mats = {col: cube[col].to_numpy(np.float64).reshape(-1, 24)[:, 0] for col in p1.STATIC_COORDFREE}
    cum_loss = np.cumsum(np.nan_to_num(mats["loss"], nan=0.0), axis=1)
    cum_fire = np.cumsum(np.nan_to_num(mats["fire"], nan=0.0), axis=1)

    cell = uids.get_indexer(windows.uid)
    i = windows.t1_yr.to_numpy(int) - 2001
    j = windows.t2_yr.to_numpy(int) - 2001
    dt = (j - i).astype(np.float64)
    assert (cell >= 0).all() and (i >= 0).all() and (j > i).all() and (j < 24).all()

    annual_index = np.arange(24)[None, :]
    within = (annual_index > i[:, None]) & (annual_index <= j[:, None])
    mid = (i + j) / 2.0
    early_half = within & (annual_index <= mid[:, None])
    late_half = within & (annual_index > mid[:, None])
    pre3 = (annual_index <= i[:, None]) & (annual_index > i[:, None] - 3)
    pre5 = (annual_index <= i[:, None]) & (annual_index > i[:, None] - 5)

    def summarize(v, mask, how):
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

    f = {col: static_mats[col][cell] for col in p1.STATIC_COORDFREE}
    row_idx = np.arange(len(cell))
    for col in p1.SAT + p1.ERA:
        f[col + "_t1"] = mats[col][cell, i]
    f["dY"] = dt
    f["pre_t1_cum_loss"] = cum_loss[cell, i]
    f["pre_t1_cum_fire"] = cum_fire[cell, i]

    anoms = {
        "tmean_C": "tmean_anom", "tmax_C": "tmax_anom", "precip_mm": "precip_anom",
        "vpd_max_kpa": "vpd_max_anom", "sw_min": "sw_min_anom", "gpp": "gpp_anom", "evi_min": "evi_min_anom",
    }
    base_j = annual_index <= np.minimum(j, 15)[:, None]
    base_i = annual_index <= np.minimum(i, 15)[:, None]

    for col in ann_cols:
        v = mats[col][cell]
        avg = summarize(v, within, "mean")
        f[col + "_interval_mean"] = avg
        if col in ("gpp", "evi_mean", "vcf"):
            f[col + "_trend"] = (v[row_idx, j] - v[row_idx, i]) / dt
        if col in ("tmax_C", "vpd_max_kpa", "loss", "fire"):
            f["interval_" + col + "_max"] = summarize(v, within, "max")
        if col in ("sw_min", "evi_min"):
            f["interval_" + col + "_min"] = summarize(v, within, "min")
        if col in ("loss", "fire"):
            f["interval_" + col + "_rate"] = summarize(v, within, "sum") / dt
            e_sum = np.nan_to_num(summarize(v, early_half, "sum"), nan=0.0)
            l_sum = np.nan_to_num(summarize(v, late_half, "sum"), nan=0.0)
            f[f"interval_{col}_early_rate"] = e_sum / np.maximum(dt * 0.5, 0.5)
            f[f"interval_{col}_late_rate"] = l_sum / np.maximum(dt * 0.5, 0.5)
            f[f"interval_{col}_late_minus_early"] = (l_sum - e_sum) / dt
        if col == "loss":
            f["pre_t1_recent_loss_5yr"] = summarize(v, pre5, "sum")
            f["pre_t1_recent_loss_3yr"] = summarize(v, pre3, "sum")
        if col == "fire":
            f["pre_t1_recent_fire_5yr"] = summarize(v, pre5, "sum")
        if col in anoms:
            f[anoms[col]] = avg - summarize(v, base_j, "mean")
        if col in ("tmean_C", "precip_mm"):
            f["clim_" + col] = summarize(v, base_i, "mean")
        if col in ("gpp", "evi_mean", "vpd_max_kpa", "precip_mm", "sw_min"):
            f[f"interval_{col}_std"] = summarize(v, within, "std")
        if col == "gpp":
            f["interval_gpp_min"] = summarize(v, within, "min")
            f["pre_t1_gpp_3yr_mean"] = summarize(v, pre3, "mean")
        if col == "vpd_max_kpa":
            f["pre_t1_vpd_max_3yr"] = summarize(v, pre3, "max")
            f["clim_vpd_max"] = summarize(v, base_i, "mean")
        if col == "sw_min":
            f["pre_t1_sw_min_3yr"] = summarize(v, pre3, "min")
            f["clim_sw_min"] = summarize(v, base_i, "mean")
        if col == "precip_mm":
            f["pre_t1_precip_3yr_anom"] = summarize(v, pre3, "mean") - summarize(v, base_i, "mean")
        if col == "vcf":
            f["vcf_t2"] = v[row_idx, j]
            f["vcf_change"] = v[row_idx, j] - v[row_idx, i]

    f["log1p_dY"] = np.log1p(dt)
    f["evi_drop_from_t1"] = f["evi_mean_t1"] - f["interval_evi_min_min"]
    f["gpp_drop_from_t1"] = f["gpp_t1"] - f["interval_gpp_min"]
    f["hot_drought_index"] = f["interval_vpd_max_kpa_max"] / (np.maximum(f["interval_sw_min_min"], 0.0) + 0.05)
    f["aridity_index"] = f["clim_precip_mm"] / (np.maximum(f["clim_tmean_C"] + 10.0, 1.0) * 30.0)
    f["cue_proxy"] = f["npp_interval_mean"] / (np.maximum(f["gpp_interval_mean"], 0.0) + 1e-3)
    f["canopy_lue"] = f["gpp_interval_mean"] / (np.maximum(f["vcf_interval_mean"], 0.0) + 5.0)
    f["phenology_amp"] = (f["evi_mean_interval_mean"] - f["evi_min_interval_mean"]) / (np.abs(f["evi_mean_interval_mean"]) + 0.05)
    f["thermal_continentality"] = f["tmax_C_interval_mean"] - f["tmean_C_interval_mean"]
    f["water_energy_ratio"] = f["precip_mm_interval_mean"] / (np.maximum(f["rad_mj_interval_mean"], 0.0) + 1.0)
    f["loss_to_cover_ratio"] = f["interval_loss_rate"] / (np.maximum(f["treecover2000"], 0.0) + 5.0)
    f["post_disturb_gpp_ratio"] = f["gpp_interval_mean"] / (np.maximum(f["pre_t1_gpp_3yr_mean"], 0.0) + 0.05)

    x_df = pd.DataFrame(f, dtype=np.float32)
    assert set(expected_cols) == set(x_df.columns), f"Col mismatch: {set(expected_cols) ^ set(x_df.columns)}"
    x_df = x_df[expected_cols]

    # Causal 16-yr sequence tensor (N, 16, 24)
    n = len(windows)
    seq = np.zeros((n, p1.SEQ_LEN, len(ann_cols) + 7), dtype=np.float32)
    offsets = np.arange(p1.SEQ_LEN)[None, :] - (p1.SEQ_LEN - 1)
    yr_grid = j[:, None] + offsets
    valid_mask = (yr_grid >= 0) & (yr_grid <= j[:, None])
    in_iv = (yr_grid > i[:, None]) & (yr_grid <= j[:, None]) & (yr_grid >= 0)
    pre5_m = (yr_grid <= i[:, None]) & (yr_grid > i[:, None] - 5) & (yr_grid >= 0)
    clamped = np.clip(yr_grid, 0, 23)

    for c_idx, col in enumerate(ann_cols):
        vals = mats[col][cell[:, None], clamped]
        seq[:, :, c_idx] = np.where(valid_mask & np.isfinite(vals), vals, np.nan).astype(np.float32)

    base_cap = np.minimum(j, 15)
    base_mask = np.arange(24)[None, :] <= base_cap[:, None]
    for a_off, col in enumerate(["tmean_C", "vpd_max_kpa", "gpp"]):
        c_ser = mats[col][cell]
        c_base = summarize(c_ser, base_mask, "mean")[:, None]
        vals = mats[col][cell[:, None], clamped] - c_base
        seq[:, :, len(ann_cols) + a_off] = np.where(valid_mask & np.isfinite(vals), vals, np.nan).astype(np.float32)

    seq[:, :, len(ann_cols) + 3] = valid_mask.astype(np.float32)
    seq[:, :, len(ann_cols) + 4] = in_iv.astype(np.float32)
    seq[:, :, len(ann_cols) + 5] = pre5_m.astype(np.float32)
    seq[:, :, len(ann_cols) + 6] = (offsets / 15.0).astype(np.float32)

    static = np.column_stack([
        x_df["elev_m"].to_numpy(np.float32),
        x_df["slope_deg"].to_numpy(np.float32),
        x_df["treecover2000"].to_numpy(np.float32),
        x_df["dY"].to_numpy(np.float32),
        x_df["aridity_index"].to_numpy(np.float32),
        x_df["phenology_amp"].to_numpy(np.float32),
        x_df["thermal_continentality"].to_numpy(np.float32),
        x_df["pre_t1_cum_loss"].to_numpy(np.float32),
    ])
    return x_df.to_numpy(np.float32), seq, static


def scale_tab(x, med, scale):
    filled = np.where(np.isfinite(x), x, med[None, :])
    return np.clip((filled - med[None, :]) / scale[None, :], -8.0, 8.0).astype(np.float32)


def scale_seq(seq, mean, std, n_cont=20):
    out = seq.copy().astype(np.float32)
    valid = out[:, :, n_cont : n_cont + 1] > 0.5
    cont = out[:, :, :n_cont]
    cont = np.where(np.isfinite(cont), cont, mean[None, None, :])
    cont = np.clip((cont - mean[None, None, :]) / std[None, None, :], -8.0, 8.0)
    out[:, :, :n_cont] = np.where(valid, cont, 0.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def predict_zero_shot(p1, deploy_dir: Path, x_np: np.ndarray, seq_np: np.ndarray, st_np: np.ndarray, device_str: str):
    manifest = json.loads((deploy_dir / "DEPLOY_MANIFEST.json").read_text(encoding="utf-8"))
    device = torch.device(device_str)
    n = len(x_np)
    acc = {k: np.zeros((n, 4), dtype=np.float64) for k in
           ["P1_Coupled_XGB_lam025", "P2_FluxResNet_CoordFree", "P3_FluxSeqNet_CoordFree", "P4_Fusion_Equal", "P4_Fusion_ValOpt"]}
    has_xgb_any = False

    for fmeta in manifest["folds"]:
        ckpt = torch.load(deploy_dir / fmeta["file"], map_location="cpu", weights_only=False)
        xb = scale_tab(x_np, ckpt["tab_med"], ckpt["tab_scale"])
        xs = scale_tab(st_np, ckpt["st_med"], ckpt["st_scale"])
        sq = scale_seq(seq_np, ckpt["sq_mean"], ckpt["sq_std"])

        # P1 XGBoost
        xgb_list = ckpt.get("xgb_models", [])
        if HAS_XGB and len(xgb_list) > 0:
            has_xgb_any = True
            dmat = xgb.DMatrix(x_np)
            p1_seeds = []
            for m_info in xgb_list:
                bst = xgb.Booster()
                bst.load_model(bytearray(m_info["raw_bytes"]))
                init_eta = np.asarray(m_info["init_eta"], dtype=np.float64)
                eta = np.clip(bst.predict(dmat, iteration_range=(0, m_info["best_it"])).reshape(-1, 2) + init_eta[None, :], -6.0, 4.5)
                p1_seeds.append(p1.make_targets(np.exp(eta[:, 0]), np.exp(eta[:, 1])))
            p1_fold = np.mean(p1_seeds, axis=0)
        else:
            p1_fold = None

        # P2 ResNet
        p2_seeds = []
        txb = torch.from_numpy(xb).to(device)
        for sd in ckpt["resnet"]["state_dicts"]:
            net = p1.FluxResNetCoupled(xb.shape[1], ckpt["resnet"]["init_p"], ckpt["resnet"]["init_m"]).to(device)
            net.load_state_dict(sd)
            net.eval()
            with torch.no_grad():
                ph, mh = net(txb)
            p2_seeds.append(p1.make_targets(ph.cpu().numpy(), mh.cpu().numpy()))
        p2_fold = np.mean(p2_seeds, axis=0)

        # P3 SeqNet
        p3_seeds = []
        tsq = torch.from_numpy(sq).to(device)
        txs = torch.from_numpy(xs).to(device)
        for sd in ckpt["seqnet"]["state_dicts"]:
            net = p1.FluxSeqNetCoupled(sq.shape[2], xs.shape[1], xb.shape[1],
                                       ckpt["seqnet"]["init_p"], ckpt["seqnet"]["init_m"]).to(device)
            net.load_state_dict(sd)
            net.eval()
            with torch.no_grad():
                ph, mh = net(tsq, txs, txb)
            p3_seeds.append(p1.make_targets(ph.cpu().numpy(), mh.cpu().numpy()))
        p3_fold = np.mean(p3_seeds, axis=0)

        if p1_fold is None:
            p1_fold = 0.5 * (p2_fold + p3_fold)
        w = np.asarray(ckpt["w_opt"], dtype=np.float64)
        p4_eq = p1.make_targets((p1_fold[:, 0] + p2_fold[:, 0] + p3_fold[:, 0]) / 3.0,
                                (p1_fold[:, 1] + p2_fold[:, 1] + p3_fold[:, 1]) / 3.0)
        p4_opt = p1.make_targets(w[0] * p1_fold[:, 0] + w[1] * p2_fold[:, 0] + w[2] * p3_fold[:, 0],
                                 w[0] * p1_fold[:, 1] + w[1] * p2_fold[:, 1] + w[2] * p3_fold[:, 1])

        nf = len(manifest["folds"])
        acc["P1_Coupled_XGB_lam025"] += p1_fold / nf
        acc["P2_FluxResNet_CoordFree"] += p2_fold / nf
        acc["P3_FluxSeqNet_CoordFree"] += p3_fold / nf
        acc["P4_Fusion_Equal"] += p4_eq / nf
        acc["P4_Fusion_ValOpt"] += p4_opt / nf

    return {k: p1.make_targets(v[:, 0], v[:, 1]) for k, v in acc.items()}, has_xgb_any


def corr_stats(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(n=int(len(x)), pearson_r=np.nan, pearson_p=np.nan, spearman_rho=np.nan, spearman_p=np.nan)
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    return dict(n=int(len(x)), pearson_r=float(pr), pearson_p=float(pp), spearman_rho=float(sr), spearman_p=float(sp))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p1-script", type=Path, required=True)
    parser.add_argument("--deploy-dir", type=Path, required=True)
    parser.add_argument("--trackb-data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    p1 = load_p1(args.p1_script)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    manifest = json.loads((args.deploy_dir / "DEPLOY_MANIFEST.json").read_text(encoding="utf-8"))
    expected_cols = manifest["feature_cols"]

    cube = pd.read_parquet(args.trackb_data_dir / "fluxnet_forest_gee_cube_2001_2024.parquet")
    obs = pd.read_parquet(args.trackb_data_dir / "fluxnet_forest_annual_obs_2001_2024.parquet")
    sites = pd.read_csv(args.trackb_data_dir / "fluxnet_forest_sites_clean.csv")
    hub = pd.read_parquet(args.trackb_data_dir / "hubau2020_tropical_census_clean.parquet")

    obs = obs.merge(sites[["canonical_site", "uid"]], on="canonical_site", how="left")

    # 1) Multi-year site windows (>=3 yr observed span, t1 >= 2001, t2 <= 2024) — operational scope!
    site_win_rows = []
    for (uid, site, igbp, reg), g in obs.groupby(["uid", "canonical_site", "IGBP", "region"]):
        g = g.sort_values("Year")
        yrs = g.Year.to_numpy(int)
        if len(yrs) < 3:
            continue
        t1 = max(2001, int(yrs.min()) - 1)
        t2 = int(yrs.max())
        if t2 <= t1:
            continue
        # Cap window at 10 yrs (or split if >10 yrs into non-overlapping blocks? Use most recent up to 10 yr span matching operational 3-10 yr scope!)
        if t2 - t1 > 10:
            sub = g[g.Year > t2 - 10]
            if len(sub) >= 3:
                t1 = int(sub.Year.min()) - 1
                g = sub
        site_win_rows.append(dict(
            uid=int(uid), canonical_site=site, IGBP=igbp, region=reg,
            t1_yr=int(t1), t2_yr=int(t2), n_obs_years=int(len(g)),
            obs_negNEE_MgC_ha_yr=float(g.neg_NEE_MgC_ha_yr.mean()),
        ))
    site_wins = pd.DataFrame(site_win_rows)
    x_sw, sq_sw, st_sw = build_tower_features_and_sequences(p1, cube, site_wins, expected_cols)
    preds_sw, has_xgb = predict_zero_shot(p1, args.deploy_dir, x_sw, sq_sw, st_sw, device_str)

    for arm, arr in preds_sw.items():
        site_wins[f"{arm}_P"] = arr[:, 0]
        site_wins[f"{arm}_M"] = arr[:, 1]
        site_wins[f"{arm}_Net"] = arr[:, 2]
        site_wins[f"{arm}_Turn"] = arr[:, 3]
    site_wins.to_csv(args.out_dir / "trackB_fluxnet_multiyear_site_predictions.csv", index=False)

    # Cross-site spatial coherence table (explicitly noting -NEE != dAGB!)
    cross_rows = []
    for scope_name, sub in [("All_Global_Forests", site_wins)] + [(f"Region_{r}", g) for r, g in site_wins.groupby("region")] + [(f"IGBP_{b}", g) for b, g in site_wins.groupby("IGBP")]:
        if len(sub) < 5:
            continue
        for arm in preds_sw:
            for comp in ("Net", "P", "M", "Turn"):
                st = corr_stats(sub[f"{arm}_{comp}"], sub["obs_negNEE_MgC_ha_yr"])
                cross_rows.append(dict(scope=scope_name, arm=arm, component=comp, **st))
    df_cross = pd.DataFrame(cross_rows)
    df_cross.to_csv(args.out_dir / "trackB_fluxnet_cross_site_coherence.csv", index=False)

    # 2) Rolling 3-yr windows within long-record towers (>=6 clean years) for WITHIN-SITE ANOMALY test!
    roll_rows = []
    for (uid, site, igbp, reg), g in obs.groupby(["uid", "canonical_site", "IGBP", "region"]):
        g = g.sort_values("Year")
        if len(g) < 6:
            continue
        yr_map = dict(zip(g.Year.to_numpy(int), g.neg_NEE_MgC_ha_yr.to_numpy(float)))
        for t2 in sorted(yr_map):
            t1 = t2 - 3
            if t1 < 2001:
                continue
            vals = [yr_map[y] for y in range(t1 + 1, t2 + 1) if y in yr_map]
            if len(vals) >= 2:
                roll_rows.append(dict(
                    uid=int(uid), canonical_site=site, IGBP=igbp, region=reg,
                    t1_yr=int(t1), t2_yr=int(t2), obs_negNEE_3yr=float(np.mean(vals)),
                ))
    roll_df = pd.DataFrame(roll_rows)
    anom_summary = []
    if len(roll_df) >= 20:
        x_rl, sq_rl, st_rl = build_tower_features_and_sequences(p1, cube, roll_df, expected_cols)
        preds_rl, _ = predict_zero_shot(p1, args.deploy_dir, x_rl, sq_rl, st_rl, device_str)
        for arm, arr in preds_rl.items():
            roll_df[f"{arm}_Net"] = arr[:, 2]
            roll_df[f"{arm}_P"] = arr[:, 0]
            roll_df[f"{arm}_M"] = arr[:, 1]
        # Subtract site mean strictly within each tower!
        roll_df["obs_anom"] = roll_df["obs_negNEE_3yr"] - roll_df.groupby("canonical_site")["obs_negNEE_3yr"].transform("mean")
        for arm in preds_rl:
            for comp in ("Net", "P", "M"):
                col = f"{arm}_{comp}"
                anom_col = roll_df[col] - roll_df.groupby("canonical_site")[col].transform("mean")
                st = corr_stats(anom_col, roll_df["obs_anom"])
                # Also compute per-site median Spearman across towers with >=5 rolling windows
                site_rhos = []
                for _, sg in roll_df.assign(_a=anom_col).groupby("canonical_site"):
                    if len(sg) >= 5 and np.ptp(sg["obs_anom"]) > 0 and np.ptp(sg["_a"]) > 0:
                        site_rhos.append(float(spearmanr(sg["_a"], sg["obs_anom"]).statistic))
                anom_summary.append(dict(
                    arm=arm, component=comp, n_sites=int(roll_df["canonical_site"].nunique()),
                    n_sites_ge5win=int(len(site_rhos)),
                    median_site_spearman=float(np.median(site_rhos)) if site_rhos else np.nan,
                    frac_sites_positive=float(np.mean(np.array(site_rhos) > 0)) if site_rhos else np.nan,
                    **st,
                ))
        roll_df.to_csv(args.out_dir / "trackB_fluxnet_within_site_3yr_windows.csv", index=False)
    df_anom = pd.DataFrame(anom_summary)
    df_anom.to_csv(args.out_dir / "trackB_fluxnet_within_site_anomaly_summary.csv", index=False)

    # 3) Continental Regime Contrast Table (FLUXNET -NEE vs Zero-Shot P4 AGB predictions)
    reg_summary = site_wins.groupby("region", as_index=False).agg(
        n_towers=("canonical_site", "nunique"),
        mean_obs_negNEE_MgC=("obs_negNEE_MgC_ha_yr", "mean"),
        median_obs_negNEE_MgC=("obs_negNEE_MgC_ha_yr", "median"),
        mean_P4_Net_MgAGB=("P4_Fusion_Equal_Net", "mean"),
        mean_P4_P_MgAGB=("P4_Fusion_Equal_P", "mean"),
        mean_P4_M_MgAGB=("P4_Fusion_Equal_M", "mean"),
        mean_P4_Turn_MgAGB=("P4_Fusion_Equal_Turn", "mean"),
    )
    reg_summary.to_csv(args.out_dir / "trackB_continental_regime_comparison.csv", index=False)

    # 4) Hubau et al. (2020, Nature) Pantropical Intact Forest Benchmark Summary
    hub_rows = []
    for era_name, hsub in [("All_Years", hub), ("Post_2000", hub[hub.t1_yr >= 2000])]:
        for reg_name, g in hsub.groupby("hubau_region"):
            zn = g[g.Net_yr.abs() <= 1.0]
            hub_rows.append(dict(
                era=era_name, region=reg_name, n_intervals=int(len(g)), n_plots=int(g.PlotCode.nunique()),
                median_dY=float(g.dY.median()),
                mean_P=float(g.P_yr.mean()), mean_M=float(g.M_yr.mean()),
                mean_Net=float(g.Net_yr.mean()), mean_Turnover=float(g.Turnover_yr.mean()),
                frac_near_zero_net=float(len(zn) / len(g)),
                near_zero_mean_turnover=float(zn.Turnover_yr.mean()) if len(zn) else np.nan,
                net_to_turnover_ratio=float(abs(g.Net_yr.mean()) / g.Turnover_yr.mean()),
            ))
    df_hub = pd.DataFrame(hub_rows)
    df_hub.to_csv(args.out_dir / "trackB_hubau2020_pantropical_benchmark.csv", index=False)

    summary = dict(
        status="COMPLETE",
        device=device_str,
        has_xgb_in_inference=bool(has_xgb),
        fluxnet_multiyear_towers=int(len(site_wins)),
        fluxnet_rolling_3yr_windows=int(len(roll_df)),
        scientific_guardrail="Tower -NEE measures total ecosystem carbon exchange (soil + root + heterotrophic respiration + wood), NOT live aboveground dry biomass change (dAGB). Used strictly for independent spatial coherence, interannual anomaly cross-check, and continental regime verification.",
        continental_regime=reg_summary.to_dict(orient="records"),
        hubau2020_pantropical=df_hub.to_dict(orient="records"),
        global_cross_site_P4=df_cross[(df_cross.scope == "All_Global_Forests") & (df_cross.arm == "P4_Fusion_Equal")].to_dict(orient="records"),
        within_site_anomaly_P4=df_anom[df_anom.arm == "P4_Fusion_Equal"].to_dict(orient="records") if len(df_anom) else [],
    )
    p1.write_json_atomic(args.out_dir / "TRACKB_EXTERNAL_EVAL_SUMMARY.json", summary)
    print("TRACK B EVAL COMPLETE!", json.dumps(summary["global_cross_site_P4"], indent=2))


if __name__ == "__main__":
    main()
