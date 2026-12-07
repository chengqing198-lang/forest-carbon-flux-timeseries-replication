"""Source rasters, common footprints and colour transfers for the architecture plates."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
STOCK = ROOT / "companion_stock_study/phase6_gca2026_benchmark_and_v6/results"
FLUX = ROOT / "forest-carbon-flux-timeseries-replication"
EMPTY = np.array([238, 242, 245], dtype=np.uint8)


def stretch(a):
    lo, hi = np.nanpercentile(a, [2, 98])
    return np.clip((a - lo) / (hi - lo), 0, 1)


def ramp(a, colors):
    colors = np.array([to_rgb(c) for c in colors])
    t = np.linspace(0, 1, len(colors))
    rgb = np.stack([np.interp(np.nan_to_num(a), t, c) for c in colors.T], axis=-1)
    out = np.round(255 * rgb).astype('uint8')
    out[~np.isfinite(a)] = EMPTY
    return out


def load_stock():
    with np.load(STOCK / 'showcase_BavarianForest_10m.npz') as src:
        h, t, s, u = [src[k].astype(float) for k in ('als', 'tolan', 'physics_distilled', 'unc_std_lnH')]
        extent = src['extent'].tolist()
    with np.load(STOCK / 'showcase_Sepilok_10m.npz') as src:
        tropical = .65 * stretch(src['als'].astype(float)) + .35 * stretch(src['tolan'].astype(float))
    dy, dx = np.gradient(h, 10)
    light = (.42 * dx - .52 * dy + .74) / np.sqrt(1 + dx * dx + dy * dy)
    optical = .55 * stretch(t) + .35 * stretch(h) + .1 * stretch(light)
    maps = [
        ramp(optical, ['#8e825c','#7a7952','#536340','#374d35','#233d30','#162c20']),
        ramp(stretch(light), ['#253031','#788082','#a5aaa9','#d6d9d5','#eef0eb']),
        ramp(tropical, ['#484731','#73633d','#93814c','#74764c','#455e3f','#2a473c']),
        ramp(stretch(h), ['#35294c','#315268','#267a72','#73a15b','#decf66']),
        ramp(stretch(s), ['#243e5a','#337683','#66a58a','#b7c780','#edde94']),
        ramp(stretch(s**1.15), ['#e4d2a1','#aaae71','#6a8c55','#347053','#174a3e']),
        ramp(stretch(u), ['#455b76','#8398ae','#c9cfd1','#e5b5a1','#c16b53'])]
    assert all(v.shape == (200, 200, 3) for v in maps)
    return maps, dict(sources=['showcase_BavarianForest_10m.npz','showcase_Sepilok_10m.npz'],
        grid=[200,200], cell_m=10, output_extent=extent, outputs_same_window=True,
        display='2nd to 98th percentile linear stretch per tile; no added noise',
        inputs=['Bavarian Tolan + ALS with canopy illumination','Bavarian ALS surface illumination',
                'Sepilok ALS + Tolan','Bavarian ALS'],
        outputs=['physics_distilled','physics_distilled ** 1.15 (illustrative proxy, uncalibrated)',
                 'unc_std_lnH'])


def load_flux():
    cols = ['lat05','lon05','year','evi_mean','loss','fire','vpd_max_kpa','vcf']
    annual = pd.read_parquet(FLUX / 'data/gfb3_05deg_annual_cube_2001_2024.parquet', columns=cols)
    decoded = pd.read_parquet(FLUX / 'phase2_multiscale_spatial/results/global_05deg_flux_map_data.parquet')
    lat, lon = np.arange(38.5, 31.99, -.5), np.arange(-88, -79.99, .5)

    def grid(df, key):
        return df.pivot(index='lat05', columns='lon05', values=key).reindex(index=lat, columns=lon).to_numpy(dtype=float)

    gain, mort, net, turn = [grid(decoded, 'pred_P4_' + k) for k in ('P','M','Net','Turn')]
    limit = max(np.nanmax(abs(gain - mort - net)), np.nanmax(abs(gain + mort - turn)))
    assert limit < 1e-4
    mask = np.isfinite(gain) & np.isfinite(mort) & np.isfinite(turn)
    def field(year, k):
        return grid(annual[annual.year == year], k)
    loss, fire = field(2013,'loss'), field(2013,'fire')
    # Overlay recorded fire detections on the loss contrast. Missing fire is no overlay.
    disturbance = .75 * stretch(np.where(mask, loss, np.nan)) + .25 * (fire > 0)
    data = [field(2006,'evi_mean'), disturbance, field(2017,'vpd_max_kpa'), field(2021,'vcf'),gain,mort,turn]
    colors = [
        ['#cfbd85','#a7ad6d','#728e58','#416e4c','#244e42'],
        ['#eadfbc','#c9b47e','#bc884f','#a4513b','#663b3e'],
        ['#719994','#a3afa0','#dad0a1','#c89b5e','#a46244'],
        ['#e0dbac','#a6bd7e','#68965d','#397654','#1b5143'],
        ['#dae6cb','#a8c8a8','#72b39c','#338f83','#195e63'],
        ['#f1e3bc','#d9bb84','#c08d5d','#a96043','#843e38'],
        ['#f1dca2','#d2aa69','#b27d73','#8d667d','#574563']]
    tiles, ranges, cells = [], [], []
    for arr, pal in zip(data, colors):
        valid = mask & np.isfinite(arr)
        vals = np.where(valid, arr, np.nan)
        ranges.append(np.nanpercentile(vals,[2,98]).tolist())
        cells.append(int(valid.sum()))
        norm = np.where(valid, stretch(vals), 0)
        den = gaussian_filter(valid.astype(float), .38)
        smooth = gaussian_filter(norm, .38) / np.maximum(den, 1e-8)
        tiles.append(ramp(np.where(valid, smooth, np.nan), pal))
    return tiles, dict(sources=['gfb3_05deg_annual_cube_2001_2024.parquet','global_05deg_flux_map_data.parquet'],
        cell_centres_deg={'latitude':[32,38.5],'longitude':[-88,-80]}, north_up=True,
        grid=[len(lat),len(lon)], cell_deg=.5, valid_cells=cells, total_cells=int(mask.size),
        inputs=['2006 evi_mean','2013 loss contrast + recorded fire overlay','2017 vpd_max_kpa','2021 vcf'],
        outputs=['pred_P4_P','pred_P4_M','pred_P4_Turn'], output_time_support='source multi-year landscape predictions',
        coupling_inset='phase1_lambda_pareto_frontier.csv: Net_r2 against lambda_net at 0, 0.25, 0.6 and 1.0',
        mask='shared decoded footprint intersected with observed values in each field; pale cells are missing coverage',
        smoothing='normalized Gaussian on valid cells only, sigma 0.38 native cells; missing cells restored',
        display_percentiles_2_98=ranges, maximum_balance_residual=float(limit))
