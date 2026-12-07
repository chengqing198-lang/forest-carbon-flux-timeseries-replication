"""Rebuild the dated spatial ablation and annual plot sensitivities from frozen inputs.

Run with the ecosystem-services-scenarios interpreter, bytecode disabled and CPU only.
Only the CSV and receipt next to this script are written.
"""
import hashlib
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
if not (sys.flags.dont_write_bytecode and sys.flags.no_user_site):
    raise RuntimeError("Run with -B and PYTHONNOUSERSITE=1.")

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
SOURCE = ROOT / "02_run_flux_5arm_benchmark.py"
spec = importlib.util.spec_from_file_location("flux_benchmark", SOURCE)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
GLOBAL_REF = ROOT / "results/cohortA_alphaearth_ablation.csv"
PLOT_REF = ROOT / "results/cohortB_neon418_trajectory_metrics.csv"
CSV = OUT / "v1_2_alphaearth_and_neon_sensitivity.csv"
METRICS = ["mae", "rmse", "r2"]


def scores(truth, pred):
    assert np.isfinite(pred).all() and np.isfinite(truth).all()
    residual = pred - truth
    return dict(mae=np.abs(residual).mean(), rmse=np.sqrt((residual ** 2).mean()),
                r2=1 - (residual ** 2).sum() / ((truth - truth.mean()) ** 2).sum())


def check_reference(values, reference):
    np.testing.assert_array_equal([values[k] for k in METRICS], reference[METRICS].to_numpy(float))


def spatial(rows):
    cube = pd.read_parquet(bench.CUBE)
    raw = pd.read_parquet(bench.INTERVALS).loc[lambda df: df.in_cube].reset_index(drop=True)
    windows, inverse, _, _, _, outcomes, _ = bench.global_features(cube, raw)
    panel = raw.groupby(["cell_id", "t2_yr"], sort=True, observed=True).agg(
        plots=("PlotID_public", "nunique"), lat=("lat05", "first"), lon=("lon05", "first")
    ).query("plots >= 10")
    ids = panel.index.get_indexer(pd.MultiIndex.from_frame(raw[["cell_id", "t2_yr"]]))
    keep = ids >= 0
    x = windows.iloc[inverse[keep]].groupby(ids[keep], sort=True).mean().to_numpy()
    y = bench.mean_groups(outcomes[keep], ids[keep], len(panel))
    assert x.shape == (17264, 60) and keep.sum() == 366710
    panel = panel.reset_index()
    panel["block"] = bench.grid_id(panel.lat, panel.lon, 2)
    coverage = cube[bench.AE].notna().all(axis=1).groupby(cube.year).sum()
    for year, count in coverage.items():
        rows.append(dict(analysis="global_coverage", year=year, n=count))
    maps = [cube.loc[cube.year.eq(yr)].set_index("cell_id")[bench.AE].sort_index() for yr in (2017, 2021)]
    norms = np.linalg.norm(maps[1].to_numpy(float) - maps[0].to_numpy(float), axis=1)
    norms = norms[np.isfinite(norms)]
    rows.append(dict(analysis="global_displacement", design="2017_to_2021", n=len(norms), mean_l2=norms.mean()))
    left, right = [m.reindex(panel.cell_id).to_numpy(float) for m in maps]
    paired = np.column_stack([left, right])
    delta = right - left
    eligible = np.isfinite(paired).all(axis=1) & panel.t2_yr.ge(2021)
    counts = panel.loc[eligible, "t2_yr"].value_counts().sort_index()
    for year, count in counts.items():
        rows.append(dict(analysis="global_closing_year", year=year, n=count))
    reference = pd.read_csv(GLOBAL_REF, float_precision="round_trip").query("target == 'Net_yr'").set_index("arm")
    for design, mask in [("all", eligible), ("omit_closing_2022", eligible & panel.t2_yr.ne(2022))]:
        q = panel.loc[mask]
        base, truth, pair, shift = x[mask], y[mask], paired[mask], delta[mask]
        blocks, cells, years = q.block.to_numpy(), q.cell_id.to_numpy(), q.t2_yr.to_numpy()
        print(f"Fitting {design}: {len(q)} landscape-years", flush=True)
        predictions = {}
        for train, test in bench.spatial_splits(blocks):
            assert not np.intersect1d(blocks[train], blocks[test]).size
            unique = train[np.unique(cells[train], return_index=True)[1]]
            pcs = PCA(n_components=16, svd_solver="full").fit(pair[unique]).transform(pair)
            projected = np.column_stack([base, pcs])
            variants = {"Base": base, "Base+PCA16+4yr_norm": np.c_[projected, np.linalg.norm(shift, axis=1)]}
            if design == "all":
                variants["Base+PCA16"] = projected
                variants["Base+PCA16+centered_norm"] = np.c_[projected, np.linalg.norm(shift - shift[unique].mean(axis=0), axis=1)]
            for features, matrix in variants.items():
                fitted = bench.fit_components(matrix[train], matrix[test], truth[train], years[train])
                for arm, prediction in fitted.items():
                    key = (features, arm.removeprefix("B3_"))
                    if key not in predictions:
                        predictions[key] = np.full(len(q), np.nan)
                    predictions[key][test] = prediction[:, 2]
        for (features, loss), pred in predictions.items():
            values = scores(truth[:, 2], pred)
            rows.append(dict(analysis="global_net", design=design, model=features, mortality_loss=loss,
                             n=len(q), blocks=q.block.nunique(), cells=q.cell_id.nunique(), **values))
            if design == "all" and features in ("Base", "Base+PCA16+4yr_norm"):
                prefix = "MODIS_Hansen_ERA5" if features == "Base" else "plus_AE_PCA16_and_shift"
                check_reference(values, reference.loc[f"{prefix}__B3_{loss}"])
    assert len(norms) == 4209 and counts.to_dict() == {2021: 970, 2022: 104, 2023: 2}


def annual_plots(rows):
    series = pd.read_parquet(bench.TRAJ).sort_values(["plotID", "year"])
    plots = pd.read_csv(bench.NEON).sort_values("plotID").reset_index(drop=True)
    annual = series[series.year.ge(2017)]
    assert np.array_equal(annual.plotID.to_numpy(), np.repeat(plots.plotID.to_numpy(), 8))
    assert np.array_equal(annual.year.to_numpy(), np.tile(np.arange(2017, 2025), len(plots)))
    z = annual[bench.AE].to_numpy(float).reshape(-1, 8, 64)
    assert np.isfinite(z).all()
    sites = plots.siteID.to_numpy()
    jumps = np.linalg.norm(np.diff(z, axis=1), axis=2)
    site_means = pd.DataFrame(jumps).groupby(sites).mean().to_numpy()
    for j, year in enumerate(range(2017, 2024)):
        rows.append(dict(analysis="neon_annual_drift", year=year, end_year=year+1, n=len(z),
                         sites=len(site_means), pooled=jumps[:, j].copy().mean(),
                         equal_site=pd.Series(jumps[:, j]).groupby(sites).mean().mean()))
    diff = site_means[:, 4] - np.delete(site_means, 4, axis=1).mean(axis=1)
    rng = np.random.default_rng(614)
    draws = diff[rng.integers(0, len(diff), size=(5000, len(diff)))].mean(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    rows.append(dict(analysis="neon_paired_bootstrap", year=2021, end_year=2022, n=len(z), sites=len(diff),
                     draws=len(draws), seed=614, excess=diff.mean(), ci_low=low, ci_high=high))
    base, endpoints, als, full, _ = bench.neon_inputs(series, plots)
    altered = base.copy()
    changed = 0
    for i, plot in plots.iterrows():
        first, last = max(2017, plot.t1_survey_year), plot.t2_survey_year
        if first > 2021 or last < 2022:
            continue
        seq = z[i, first-2017:last-2017+1].copy()
        ix = 2022 - first
        seq[ix:] -= (seq[ix] - seq[ix-1]).copy()
        steps = np.linalg.norm(np.diff(seq, axis=0), axis=1)
        vals = [steps.max(), steps.sum(), np.linalg.norm(seq[-1] - seq[0]),
                1 - seq[-1] @ seq[0] / (np.linalg.norm(seq[-1]) * np.linalg.norm(seq[0]))]
        for field, value in zip(["max_annual_AE_L2_jump", "total_AE_path_len", "endpoint_AE_L2", "AE_cosine_drift"], vals):
            altered.loc[i, "observed_suffix_" + field] = value
            if full[i]:
                altered.loc[i, field] = value
        changed += 1
    assert changed == 165
    dt, delta = plots.dt_years.to_numpy(), plots.dAGB_true_Mgha.to_numpy()
    stock = [plots.t1_AGB_true_Mgha.to_numpy(), plots.t2_AGB_true_Mgha.to_numpy()]
    reference = pd.read_csv(PLOT_REF, float_precision="round_trip").query("level == 'plot' and target == 'Net_yr'").set_index(["support", "arm"])
    for design, frame in [("original", base), ("remove_2021_22_increment", altered)]:
        print(f"Fitting NEON {design}", flush=True)
        matrix = frame.to_numpy(float)
        trajectory, hurdle, probability, lidar = np.full((4, len(dt)), np.nan)
        for train, test in LeaveOneGroupOut().split(matrix, groups=sites):
            trajectory[test] = bench.fit_tree(matrix[train], delta[train]/dt[train], small=True).predict(matrix[test])*dt[test]
            hurdle[test], probability[test] = bench.neon_hurdle(matrix, delta, dt, train, test)
            if design == "original":
                lidar[test] = bench.neon_stocks(endpoints, als, stock, train, test)["ALS_1m_causal_observed_pairs"]
        all_plots = np.ones(len(dt), bool)
        sets = [("B2_trajectory", trajectory, -trajectory, all_plots), ("B3_hurdle", hurdle, probability, all_plots)]
        if design == "original":
            matched = np.isfinite(lidar)
            assert matched.sum() == 134
            sets.extend([("B3_hurdle", hurdle, probability, matched), ("ALS_1m_causal_observed_pairs", lidar, -lidar, matched)])
        for model, pred, risk, mask in sets:
            support = "all_available" if mask.all() else "common_timely_ALS_pairs"
            values = scores(delta[mask]/dt[mask], pred[mask]/dt[mask])
            auc = roc_auc_score(delta[mask] < -15, risk[mask])
            rows.append(dict(analysis="neon_net", design=design, model=model, support=support, n=mask.sum(),
                             sites=len(np.unique(sites[mask])), changed=0 if design == "original" else changed,
                             disturbance_auroc=auc, **values))
            if design == "original":
                frozen = reference.loc[(support, model)]
                check_reference(values, frozen)
                np.testing.assert_equal(auc, frozen.disturbance_auroc)


def digest(path):
    with path.open("rb") as handle:
        h = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def main():
    rows = []
    with threadpool_limits(limits=1):
        spatial(rows)
        annual_plots(rows)
    table = pd.DataFrame(rows)
    for col in ["n", "blocks", "cells", "year", "end_year", "sites", "draws", "seed", "changed"]:
        table[col] = table[col].astype("Int64")
    table.to_csv(CSV, index=False)
    inputs = [SOURCE, bench.CUBE, bench.INTERVALS, bench.TRAJ, bench.NEON, GLOBAL_REF, PLOT_REF]
    receipt = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                   sklearn=sklearn.__version__, cpu_threads=1, bootstrap_seed=614, bootstrap_draws=5000,
                   source_sha256={os.path.relpath(p, ROOT): digest(p) for p in inputs},
                   script_sha256=digest(Path(__file__)), csv_sha256=digest(CSV),
                   verified_frozen_rows=8, row_counts=table.analysis.value_counts().to_dict(),
                   results=rows)
    (OUT / "v1_2_sensitivity_receipt.json").write_text(
        json.dumps(receipt, default=lambda v: v.item(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows with full-precision frozen-score parity.")


if __name__ == "__main__":
    main()
