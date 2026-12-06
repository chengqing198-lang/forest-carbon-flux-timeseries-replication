"""Stage 0 annual feature archive. Run with -B. Default is local preparation.

--extract submits sequential, metered EE requests only on the named noncommercial
project. It needs no export bucket, notebook runtime, or local raster storage.
Rerun with the same flag to resume. Float columns are in physical units.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import warnings
from datetime import datetime, timezone

import ee
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UP = ROOT.parent / "companion_stock_study"
INPUT = {
    "gfb": UP / "phase5_goldmine_1345_and_preprint/raw_downloads/GFB3_plot_public_06282026.csv",
    "neon": UP / "phase4_a100_l4_dynamic_and_300k/phase4_module4a_dynamic_additionality_oof.csv",
    "laselva": UP / "phase5_goldmine_1345_and_preprint/results/exp5b_laselva_plot_year_panel.csv",
}
PROJECT = "massive-pen-497711-a0"
FILES = {
    "intervals": "gfb3_clean_intervals_2001_2024.parquet",
    "A": "gfb3_05deg_annual_cube_2001_2024.parquet",
    "B": "neon418_annual_trajectory_2014_2024.parquet",
    "C": "laselva_climate_gpp_1999_2018.csv",
}
RECEIPT = DATA / "EXTRACTION_RECEIPT.json"
CACHE = DATA / ".flux_batches"
ASSETS = {
    "hansen": "UMD/hansen/global_forest_change_2025_v1_13",
    "dem": "COPERNICUS/DEM/GLO30_2024_1",
    "prod": "MODIS/061/MOD17A3HGF",
    "vcf": "MODIS/061/MOD44B",
    "fire": "MODIS/061/MCD64A1",
    "vi": "MODIS/061/MOD13A3",
    "era": "ECMWF/ERA5_LAND/MONTHLY_AGGR",
    "ae": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
}
AE = [f"A{i:02d}" for i in range(64)]
TARGETS = ["AGB1", "AGB2", "AGB_U", "AGB_R", "AGB_M", "dAGB_simple"]
NEON_COLS = ["plotID", "siteID", "plot_lat", "plot_lon", "t1_survey_year", "t2_survey_year"]
NA = dict(keep_default_na=False, na_values=["", "NA_NULL", "NaN", "nan", "null"])
YEARS = {"A": list(range(2001, 2025)), "B": list(range(2014, 2025)),
         "C": list(range(1999, 2019))}
VERSION = 1
START = time.monotonic()
PRIOR_SECONDS = 0.0
R = {}


def counts(series):
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}


def save_receipt():
    elapsed = time.monotonic() - START
    R.update(updated_utc=datetime.now(timezone.utc).isoformat(),
             last_invocation_seconds=round(elapsed, 2),
             cumulative_active_seconds=round(PRIOR_SECONDS + elapsed, 2))
    R["pending_files"] = [v for k, v in FILES.items() if k not in R["files"]]
    sizes = [p.stat().st_size for p in DATA.rglob("*")
             if p.is_file() and p != RECEIPT and p != RECEIPT.with_suffix(".tmp")]
    R["csv_parquet_bytes"] = sum(p.stat().st_size for p in DATA.rglob("*")
                                 if p.suffix.lower() in {".csv", ".parquet"} and p.is_file())
    R["csv_parquet_under_20_MB"] = R["csv_parquet_bytes"] < 20_000_000
    R["data_directory_bytes"] = 0
    while True:
        raw = (json.dumps(R, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        total = sum(sizes) + len(raw)
        if total == R["data_directory_bytes"]:
            break
        R["data_directory_bytes"] = total
    temp = RECEIPT.with_suffix(".tmp")
    temp.write_bytes(raw)
    temp.replace(RECEIPT)


def write_table(key, df):
    path = DATA / FILES[key]
    temp = path.with_suffix(".part")
    try:
        if path.suffix == ".csv":
            df.to_csv(temp, index=False, float_format="%.9g")
            check = pd.read_csv(temp, **NA)
        else:
            tab = pa.Table.from_pandas(df, preserve_index=False)
            split = [field.name for field in tab.schema
                     if (pa.types.is_floating(field.type) or pa.types.is_integer(field.type))
                     and df[field.name].nunique() > 3000]
            pq.write_table(tab, temp, compression="zstd", compression_level=12,
                           use_dictionary=[n for n in df.columns if n not in split],
                           use_byte_stream_split=split, row_group_size=131072)
            check = pd.read_parquet(temp)
        if check.shape != df.shape or list(check.columns) != list(df.columns):
            raise RuntimeError(f"{path.name}: round-trip shape or schema mismatch")
        if not check.isna().sum().equals(df.isna().sum()):
            raise RuntimeError(f"{path.name}: null counts changed during serialization")
        if path.suffix == ".parquet":
            pd.testing.assert_frame_equal(df.reset_index(drop=True), check, check_exact=True)
        other = sum(f.stat().st_size for f in DATA.rglob("*") if f.is_file()
                    and f.suffix.lower() in {".parquet", ".csv"} and f != path)
        if other + temp.stat().st_size >= 20_000_000:
            raise RuntimeError(f"{path.name}: combined tables would exceed the 20 MB limit")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    R["files"][key] = dict(name=path.name, encoding="csv" if path.suffix == ".csv" else "zstd-bss-numeric",
                           rows=len(df), columns=len(df.columns),
                           bytes=path.stat().st_size, MB=path.stat().st_size / 1e6,
                           missing_count={k: int(v) for k, v in df.isna().sum().items()},
                           missing_fraction=df.isna().mean().to_dict(),
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save_receipt()
    print(f"{key}: {len(df):,} rows, {path.stat().st_size / 1e6:.3f} MB", flush=True)


def prepare():
    if "intervals" in R["files"]:
        x = pd.read_parquet(DATA / FILES["intervals"])
    else:
        nums = ["YR", "dY", "LAT", "LON", *TARGETS]
        chunks, raw_counts = [], {}
        for chunk in pd.read_csv(INPUT["gfb"], usecols=nums + ["PlotID_public", "CONTINENT"],
                                 dtype=str, chunksize=100_000, **NA):
            for k, v in counts(chunk.CONTINENT).items():
                raw_counts[k] = raw_counts.get(k, 0) + v
            chunk[nums] = chunk[nums].apply(pd.to_numeric, errors="coerce")
            t1 = chunk.YR - chunk.dY
            keep = (np.isfinite(chunk[nums]).all(axis=1) & chunk.dY.gt(0)
                    & chunk.YR.between(1985, 2024) & t1.ge(2001))
            chunk = chunk.loc[keep].copy()
            chunk["t1_yr"] = t1.loc[keep]
            chunks.append(chunk)
        x = pd.concat(chunks, ignore_index=True)
        cc = counts(x.CONTINENT)
        if not {"NA", "EA", "OC", "AF", "SA"} <= cc.keys():
            raise ValueError(f"Missing required continent: {cc}")
        if not (x.LAT.between(-90, 90, inclusive="left").all()
                and x.LON.between(-180, 180, inclusive="left").all()
                and x.YR.mod(1).eq(0).all()):
            raise ValueError("Invalid coordinate or nonintegral survey end year")
        x["t2_yr"] = x.pop("YR").astype("int16")
        ids = pd.to_numeric(x.PlotID_public, errors="raise")
        if ids.duplicated().any() or not ids.between(0, 2**31-1).all() or not ids.mod(1).eq(0).all():
            raise ValueError("Invalid public interval keys")
        x["PlotID_public"] = ids.astype("int32")
        x["lat05"], x["lon05"] = np.floor(x.LAT * 2) / 2, np.floor(x.LON * 2) / 2
        x["cell_id"] = ((x.lat05 * 2 + 180) * 720 + x.lon05 * 2 + 360).astype("int32")
        x["in_cube"] = x.groupby("cell_id").cell_id.transform("size").ge(5)
        x = x.astype({**dict.fromkeys(TARGETS + ["lat05", "lon05"], "float32"),
                      "CONTINENT": "category"})
        x = x.sort_values(["cell_id", "t2_yr", "PlotID_public"]).reset_index(drop=True)
        R["gfb3"] = dict(source_rows=sum(raw_counts.values()), raw_continents=raw_counts,
                         valid_continents=cc, valid_intervals=len(x),
                         eligible_intervals=int(x.in_cube.sum()),
                         interval_coverage=float(x.in_cube.mean()),
                         fractional_durations=int(x.dY.mod(1).ne(0).sum()))
        write_table("intervals", x)
    cells = (x.loc[x.in_cube].groupby("cell_id", as_index=False)
             .agg(lat=("lat05", "first"), lon=("lon05", "first"), last_year=("t2_yr", "max"))
             .rename(columns={"cell_id": "uid"}).sort_values(["lat", "lon"]).reset_index(drop=True))
    R["gfb3"].update(eligible_cells=len(cells), embedding_eligible_cells=int(cells.last_year.ge(2018).sum()))
    neon = pd.read_csv(INPUT["neon"], usecols=NEON_COLS, **NA).sort_values("plotID").reset_index(drop=True)
    if (len(neon) != 418 or neon.plotID.nunique() != 418 or neon.siteID.nunique() != 27
            or neon.isna().any().any() or not neon.plot_lat.between(-90, 90).all()
            or not neon.plot_lon.between(-180, 180).all()
            or not neon.t1_survey_year.lt(neon.t2_survey_year).all()):
        raise ValueError("NEON plot, site, coordinate, or survey year validation failed")
    neon = neon.assign(uid=np.arange(len(neon))).rename(columns={"plot_lat": "lat", "plot_lon": "lon"})
    l = pd.read_csv(INPUT["laselva"], usecols=["plot", "year"], **NA)
    if l.duplicated().any() or l["plot"].nunique() != 18 or not set(YEARS["C"]) <= set(l.year):
        raise ValueError("La Selva plot-year key or coverage failure")
    R["neon"] = dict(plots=len(neon), sites=neon.siteID.nunique(),
                     survey_intervals_starting_before_2017=int(neon.t1_survey_year.lt(2017).sum()))
    R["laselva"] = dict(panel_rows=len(l), plots=l["plot"].nunique(), source_years=sorted(map(int,l.year.unique())),
                        panel_rows_in_requested_window=int(l.year.between(1999, 2018).sum()))
    save_receipt()
    return {"A": cells, "B": neon, "C": pd.DataFrame([dict(uid=0, lat=10.431, lon=-84.007)])}


FIELDS = {
    "hansen": ["treecover2000", "gain"], "center": ["lossyear_code"],
    "dem": ["elev_m", "slope_deg"], "loss": ["loss"], "loss100": ["loss_100m"],
    "prod": ["gpp", "npp"], "vcf": ["vcf"], "fire": ["fire"],
    "vi": ["evi_mean", "evi_min", "ndvi_mean"],
    "era": ["tmean_C", "tmax_C", "precip_mm", "sw_mean", "sw_min",
            "vpd_mean_kpa", "vpd_max_kpa", "rad_mj"], "ae": AE,
}
STATIC = {"hansen", "center", "dem"}
SCALE = {"hansen": 500, "loss": 500, "loss100": 30, "center": 30,
         "dem": 1000, "prod": 1000, "vcf": 1000, "vi": 1000,
         "fire": 1000, "era": 11132, "ae": 5000}
B_SCALE = {**SCALE, "hansen": 30, "loss": 30, "ae": 20, "prod": 500, "fire": 500}
B_RADIUS = {"hansen": 20, "center": 0, "loss": 20, "loss100": 100, "ae": 20,
            "prod": 500, "fire": 500, "vi": 1000, "era": 11132}
PRECISION = {"loss": 5, "fire": 5, "treecover2000": 2, "gain": 5,
             "elev_m": 1, "slope_deg": 2, "gpp": 4, "npp": 4, "vcf": 2,
             "evi_mean": 4, "evi_min": 4, "ndvi_mean": 4, "tmean_C": 2,
             "tmax_C": 2, "precip_mm": 1, "sw_mean": 4, "sw_min": 4,
             "vpd_mean_kpa": 3, "vpd_max_kpa": 3, "rad_mj": 1}
METHOD = {
    "layout": "Long table with one spatial key and calendar year per row. Join GFB3 labels only through cell_id and a chosen time window.",
    "time": "Annual values use completed observation windows, ignoring publication latency. For forecasts at a survey with unknown month/day use only years strictly before its year. Endpoint trajectory features describe change retrospectively.",
    "hansen": "Mapped land only. gain is 2000-2012 gain fraction, exposed from end-2012. loss is the annual affected fraction. NEON lossyear is the center-pixel calendar year observed through the row year, or 0 if no loss yet.",
    "dem": "Static retrospective Copernicus surface topography. Slope is computed on a 30 m DEM before sampling at 1000 m. Terrain vintage is not historical as-of data.",
    "vcf": "The VCF product starts on day 65 and spans two calendar years. vcf is archived by the year its observation window ENDS. vcf_source_year is its NASA label. Source labels outside 2001-2024 are excluded. Missing years stay null.",
    "era": "Tmean and tmax are the mean and maximum of 12 monthly mean temperatures. VPD per month is max(0, es(T) - es(Tdew)), es(C)=0.6108 exp(17.27 C/(C+237.3)). Annual flux sums require 12 months.",
    "vi": "Monthly EVI and NDVI use SummaryQA 0 or 1 and band range -2000..10000. Annual means/min are over valid months.",
    "fire": "Annual per-pixel any burn on valid land (QA bits 0 and 1). Negative classification requires 12 valid months; a positive burn is conclusive with fewer.",
    "spatial": "A uses full nongeodesic half-degree rectangles and weighted pixel means on specified evaluation grids. Coarse grids are approximations. B uses metric circles; C samples the containing pixel. No gaps are imputed.",
    "embedding": "A uses 2017 and 2021 only for cells with at least one t2 >= 2018, with shift stored only in 2021. B uses every 2017-2024 vector. No field targets or upstream modeled predictions are sent to EE.",
    "trajectory": "At t2 only: inclusive annual endpoints, consecutive fully observed vectors required. Cosine drift is one minus endpoint cosine. Linear slope is the L2 norm of the 64 OLS slopes per year. No extrapolation to a pre-2017 baseline.",
    "precision": "Interval biomass columns and annual embeddings use float32. Coordinates and fractional interval endpoints retain source precision. Global non-embedding features use the listed decimal places in physical units.",
    "A_decimal_places": PRECISION, "A_scale_m": SCALE, "B_scale_m": B_SCALE, "B_buffer_radius_m": B_RADIUS,
}


def retry(action):
    for attempt in range(6):
        try:
            return action()
        except Exception as exc:
            msg = str(exc).lower()
            if attempt == 5 or not any(term in msg for term in [
                    "429", "too many requests", "rate limit", "502", "503", "504",
                    "temporarily unavailable", "internal error", "connection reset",
                    "remote end closed", "too many concurrent aggregations"]):
                raise
            delay = min(60, 2 ** (attempt + 1) + random.random())
            print(f"Transient Earth Engine error; retry in {delay:.1f}s", flush=True)
            time.sleep(delay)


def register():
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        retry(lambda: ee.Initialize(project=PROJECT))
        config = retry(ee.data.getProjectConfig)
    R["compute"].update(registration=config.get("registrationState"),
                        restricted_mode_warning=any("restricted mode" in str(w.message) for w in notices))
    save_receipt()
    if config.get("registrationState") != "REGISTERED_NOT_COMMERCIALLY":
        raise RuntimeError("Could not verify zero-charge noncommercial Earth Engine registration")


def inventory():
    # Asset listings are metadata reads. Check the precise months, including duplicates.
    result = {}
    for kind in ["prod", "vcf", "vi", "fire", "era"]:
        # Some assets' end times extend beyond their nominal year. Pad the
        # listing at both boundaries and filter by start timestamp locally.
        params = dict(parent=ASSETS[kind], startTime="1998-01-01T00:00:00Z",
                      endTime="2026-01-02T00:00:00Z", pageSize=500)
        dates = []
        while True:
            page = retry(lambda: ee.data.listImages(params))
            dates.extend(row["startTime"][:10] for row in page.get("images", []))
            if not page.get("nextPageToken"):
                break
            params["pageToken"] = page["nextPageToken"]
        series = pd.to_datetime(pd.Series(dates, dtype="string"))
        series = series[series.dt.year.between(1999, 2024)]
        if series.dt.to_period("M").duplicated().any():
            raise ValueError(f"Unexpected duplicate month in {kind}")
        result[kind] = {str(y): sorted(map(int, v.dt.month))
                        for y, v in series.groupby(series.dt.year)}
        if not result[kind]:
            raise ValueError(f"No catalog entries found for {kind}")
    return result


def within(img, lo, hi):
    return img.updateMask(img.gte(lo).And(img.lte(hi)))


def era_month(im):
    t = im.select("temperature_2m").subtract(273.15)
    td = im.select("dewpoint_temperature_2m").subtract(273.15)

    def es(c):
        return c.multiply(17.27).divide(c.add(237.3)).exp().multiply(0.6108)

    vpd = es(t).subtract(es(td)).max(0).rename("vpd")
    return ee.Image.cat([t.rename("t"), im.select("volumetric_soil_water_layer_1").rename("sw"),
                         im.select("total_precipitation_sum").rename("p"),
                         im.select("surface_solar_radiation_downwards_sum").rename("r"), vpd])


def vi_month(im):
    qa = im.select("SummaryQA")
    return within(im.select(["EVI", "NDVI"]), -2000, 10000).updateMask(qa.eq(0).Or(qa.eq(1)))


def burn_month(im):
    return im.select("BurnDate").gt(0).updateMask(im.select("QA").bitwiseAnd(3).eq(3))


def annual_image(kind, year, area):
    fields = FIELDS[kind]
    if kind in {"hansen", "center", "loss", "loss100"}:
        raw = ee.Image(ASSETS["hansen"])
        h = raw.updateMask(raw.select("datamask").eq(1))
        if kind == "hansen":
            return h.select(["treecover2000", "gain"])
        ly = h.select("lossyear")
        return (ly if kind == "center" else ly.eq(year - 2000)).rename(fields)
    if kind == "dem":
        dem = (ee.ImageCollection(ASSETS[kind]).filterBounds(area).select("DEM")
               .mosaic().setDefaultProjection("EPSG:4326", None, 30))
        return ee.Image.cat([dem, ee.Terrain.slope(dem)]).rename(fields)
    label = year - 1 if kind == "vcf" else year
    if kind != "ae":
        available = R["asset_months"][kind].get(str(label), [])
        needed = 12 if kind in {"era", "vi", "fire"} else 1
        if len(available) != needed or (kind == "vcf" and label < 2001):
            if kind != "vcf" and label >= (1999 if kind == "era" else 2001):
                raise RuntimeError(f"{kind} {label}: expected {needed} source images, found {len(available)}")
            return ee.Image.constant([0] * len(fields)).rename(fields).selfMask()
    col = ee.ImageCollection(ASSETS[kind]).filterDate(f"{label}-01-01", f"{label+1}-01-01")
    if kind == "ae":
        blank = ee.Image.constant([0] * 64).rename(AE).selfMask().toFloat()
        tiles = col.filterBounds(area).select(AE).map(lambda im: im.toFloat())
        return ee.ImageCollection([blank]).merge(tiles).mosaic()
    if kind == "prod":
        im = ee.Image(col.first())
        return ee.Image.cat([within(im.select("Gpp"), 0, 65500),
                             within(im.select("Npp"), -30000, 32700)]).multiply(.0001).rename(fields)
    if kind == "vcf":
        return within(ee.Image(col.first()).select("Percent_Tree_Cover"), 0, 100).rename(fields)
    if kind == "vi":
        vi = col.map(vi_month)
        return ee.Image.cat([vi.select("EVI").mean(), vi.select("EVI").min(),
                             vi.select("NDVI").mean()]).multiply(.0001).rename(fields)
    if kind == "fire":
        burns = col.map(burn_month)
        positive = burns.max()
        return positive.updateMask(positive.Or(burns.count().eq(12))).rename(fields)
    cl = col.map(era_month)
    im = ee.Image.cat([cl.select("t").mean(), cl.select("t").max(),
                       cl.select("p").sum().multiply(1000), cl.select("sw").mean(),
                       cl.select("sw").min(), cl.select("vpd").mean(), cl.select("vpd").max(),
                       cl.select("r").sum().divide(1e6)]).rename(fields)
    return im.updateMask(cl.count().reduce(ee.Reducer.min()).eq(12))


def supports(frame, cohort, kind):
    feats = []
    for row in frame.itertuples(index=False):
        lon, lat = float(row.lon), float(row.lat)
        if cohort == "A":
            geom = ee.Geometry.Rectangle([lon, lat, lon + .5, lat + .5], geodesic=False)
        else:
            geom = ee.Geometry.Point([lon, lat])
            radius = B_RADIUS[kind] if cohort == "B" else 0
            if radius:
                geom = geom.buffer(radius, maxError=max(.25, radius / 100))
        feats.append(ee.Feature(geom, {"uid": int(row.uid)}))
    return ee.FeatureCollection(feats)


def band_names(kind, years):
    return [f"v{year}_{field}" for year in years for field in FIELDS[kind]]


def expression(frame, cohort, kind, years):
    fc = supports(frame, cohort, kind)
    area = fc.geometry(100)
    names = band_names(kind, years)
    stack = ee.Image.cat([annual_image(kind, year, area).rename(band_names(kind, [year]))
                          for year in years])
    # Explicit CRS avoids one-degree defaults on mosaics/temporal reductions.
    if kind in {"prod", "vcf", "vi", "fire", "era"}:
        crs = ee.Image(ee.ImageCollection(ASSETS[kind]).first()).select(0).projection()
    elif kind in {"hansen", "center", "loss", "loss100"}:
        crs = ee.Image(ASSETS["hansen"]).select("lossyear").projection()
    else:
        crs = "EPSG:4326"
    scale = B_SCALE[kind] if cohort == "B" else SCALE[kind]
    reducer = ee.Reducer.mean()
    if len(names) == 1:
        reducer = reducer.setOutputs(names)
    return stack.reduceRegions(collection=fc, reducer=reducer, crs=crs,
                               scale=scale, tileScale=2).select(["uid", *names], retainGeometry=False)


def fetch(frame, cohort, kind, years):
    expr = expression(frame, cohort, kind, years)
    def download():
        params = dict(expression=expr, pageSize=len(frame))
        features = []
        while True:
            R["compute"]["pixel_reduction_request_attempts"] += 1
            page = ee.data.computeFeatures(params)
            features.extend(f["properties"] for f in page.get("features", []))
            if not page.get("nextPageToken"):
                break
            params["pageToken"] = page["nextPageToken"]
        return pd.DataFrame(features)
    table = retry(download).set_index("uid", verify_integrity=True)
    if set(table.index) != set(frame.uid):
        raise ValueError(f"{cohort}/{kind}: missing or unexpected spatial keys")
    names = band_names(kind, years)
    # A masked EE band may be absent from every feature's property dictionary.
    values = table.reindex(index=frame.uid, columns=names).to_numpy(dtype="float32")
    if np.isinf(values).any():
        raise ValueError("Nonfinite Earth Engine response")
    return values


def checkpoint(frame, cohort, kind, years, pilot=False):
    ids = frame.uid.to_numpy("int32")
    token = hashlib.sha256(ids.tobytes()).hexdigest()[:16]
    path = CACHE / f"{cohort}_{kind}_{years[0]}_{years[-1]}_{token}.npz"
    shape = (len(ids), len(years) * len(FIELDS[kind]))
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            values = data["values"]
            if values.shape != shape or not np.array_equal(data["uid"], ids):
                raise ValueError(f"Invalid checkpoint: {path.name}")
            return values
    try:
        values = fetch(frame, cohort, kind, years)
    except Exception as exc:
        # Smaller requests retain the original grid, masks, scale and temporal support.
        msg = str(exc).lower()
        if pilot or not any(t in msg for t in ("timed out", "timeout", "memory limit", "computed value is too large",
                                                "too many pixels", "too many concurrent aggregations")):
            raise
        if len(years) > 1:
            i = len(years) // 2
            parts = [checkpoint(frame, cohort, kind, part) for part in [years[:i], years[i:]]]
            values = np.concatenate(parts, axis=1)
        elif len(frame) > 1:
            i = len(frame) // 2
            parts = [checkpoint(part, cohort, kind, years) for part in [frame.iloc[:i], frame.iloc[i:]]]
            values = np.concatenate(parts, axis=0)
        else:
            raise
    CACHE.mkdir(exist_ok=True)
    temp = path.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez_compressed(f, uid=ids, values=values)
    temp.replace(path)
    R["last_batch"] = dict(cohort=cohort, product=kind, years=years, spatial_keys=len(ids),
                           first_key=int(ids[0]), last_key=int(ids[-1]))
    save_receipt()
    return values


def embedding_pilot(cells):
    if "global_embedding_pilot" in R:
        return R["global_embedding_pilot"]["include"]
    frame = cells.loc[cells.last_year.ge(2018)].iloc[:250]
    if frame.empty:
        raise ValueError("No eligible cell for embedding pilot")
    started = time.monotonic()
    reason = "pilot completed"
    try:
        x = checkpoint(frame, "A", "ae", [2017, 2021], pilot=True)
        full = np.isfinite(x).all(axis=1).sum()
        if not full:
            raise ValueError("No complete embedding pair in the first landscape batch")
        elapsed = time.monotonic() - started
        include = elapsed <= 90
        if not include:
            reason = "first paired-year batch exceeded the 90-second pilot budget"
    except Exception as exc:
        if not any(word in str(exc).lower() for word in (
                "memory limit", "timed out", "timeout", "permission", "access", "quota", "rate limit",
                "not found", "no complete embedding", "too many", "resource exhausted")):
            raise
        include, full, reason = False, 0, str(exc)
    R["global_embedding_pilot"] = dict(include=include, reason=reason, cells=len(frame),
                                       complete_pairs=int(full), seconds=round(time.monotonic()-started, 2))
    save_receipt()
    return include


def acquire_panel(cohort, locations):
    years = YEARS[cohort]
    index = pd.MultiIndex.from_product([locations.uid, years], names=["uid", "year"])
    products = {"A": ["hansen", "loss", "dem", "prod", "vcf", "fire", "vi", "era"],
                "B": ["ae", "center", "hansen", "loss", "loss100", "prod", "fire", "vi", "era"],
                "C": ["era", "prod", "vi"]}[cohort]
    if cohort == "A" and embedding_pilot(locations):
        products = [*products, "ae"]
    columns = {}
    for kind in products:
        selected = locations
        active = years
        if kind == "ae":
            if cohort == "A":
                selected = locations.loc[locations.last_year.ge(2018)]
                active = [2017, 2021]
            else:
                active = list(range(2017, 2025))
        if cohort == "C" and kind != "era":
            active = [y for y in years if y >= 2001]
        fields = FIELDS[kind]
        values = np.full((len(locations), len(years), len(fields)), np.nan, dtype="float32")
        # Spatially sorted 250-key batches; modest temporal strips avoid oversized responses.
        width = 2 if kind == "ae" else (4 if kind in {"era", "vi", "fire"} and cohort == "A" else 12)
        for i in range(0, len(selected), 250):
            frame = selected.iloc[i:i+250]
            idx = locations.index.get_indexer(frame.index)
            if kind in STATIC:
                block = checkpoint(frame, cohort, kind, [0])
                values[idx, :, :] = block[:, None, :]
                continue
            for j in range(0, len(active), width):
                strip = active[j:j+width]
                block = checkpoint(frame, cohort, kind, strip)
                yi = [years.index(y) for y in strip]
                values[np.ix_(idx, yi)] = block.reshape(len(idx), len(yi), len(fields))
        for n, field in enumerate(fields):
            columns[field] = values[:, :, n].reshape(-1)
        print(f"{cohort}/{kind} assembled", flush=True)
    panel = pd.DataFrame(columns, index=index).reset_index()
    panel["year"] = panel.year.astype("int16")
    panel = panel.merge(locations.drop(columns=["last_year"], errors="ignore"), on="uid",
                        how="left", validate="many_to_one", sort=False)
    if len(panel) != len(locations)*len(years) or panel.duplicated(["uid", "year"]).any():
        raise ValueError(f"{cohort}: incomplete or duplicate space-time grid")
    return panel


def trajectory(v):
    v = np.asarray(v, dtype="float64")
    jumps = np.linalg.norm(np.diff(v, axis=0), axis=1)
    t = np.arange(len(v)) - (len(v)-1)/2
    denominator = np.linalg.norm(v[0]) * np.linalg.norm(v[-1])
    drift = 1 - np.clip(v[0] @ v[-1] / denominator, -1, 1) if denominator else np.nan
    return [jumps.max(), jumps.sum(), np.linalg.norm(v[-1]-v[0]), drift,
            np.linalg.norm(t @ v / (t @ t))]


def finish_neon(p):
    # Keep calendar year consistent across all records, censor the center pixel's
    # encoded future loss and never attach a complete interval summary to a baseline.
    code = p.pop("lossyear_code")
    if not code.dropna().mod(1).eq(0).all():
        raise ValueError("A center point must identify one categorical loss year")
    observed = (code > 0) & (2000 + code <= p.year)
    p["lossyear"] = (code+2000).where(observed, 0).where(code.notna()).astype("Int16")
    p["loss_exact"] = (p.lossyear == p.year).astype("Int8")
    p = p.drop(columns="gain")
    metric = ["max_annual_L2_jump", "total_path_length", "endpoint_L2_dist",
              "cosine_drift", "linear_slope"]
    for col in metric + ["loss_100m_interval"]:
        p[col] = np.float32(np.nan)
    p["loss_exact_interval"] = pd.Series(pd.NA, index=p.index, dtype="Int8")
    eligible = complete = 0
    for _, rows in p.groupby("uid", sort=False):
        t1, t2 = rows[["t1_survey_year", "t2_survey_year"]].iloc[0].astype(int)
        window = rows.loc[rows.year.between(t1, t2)].sort_values("year")
        if len(window) != t2-t1+1:
            continue
        end = window.index[-1]
        if window.loss_exact.notna().all():
            p.at[end, "loss_exact_interval"] = int(window.loss_exact.max())
        if window.loss_100m.notna().all():
            p.at[end, "loss_100m_interval"] = window.loss_100m.sum()
        if t1 < 2017 or t2 > 2024:
            continue
        eligible += 1
        vectors = window[AE].to_numpy()
        if np.isfinite(vectors).all():
            p.loc[end, metric] = np.asarray(trajectory(vectors), dtype="float32")
            complete += 1
    R["neon"].update(full_embedding_window_eligible=eligible, complete_embedding_window=complete)
    return p.rename(columns={"lat": "plot_lat", "lon": "plot_lon"}).drop(columns="uid")


def finish_global(p):
    p.loc[p.year < 2012, "gain"] = np.nan
    p["vcf_source_year"] = (p.year - 1).where(p.vcf.notna()).astype("Int16")
    if AE[0] in p:
        a = p[p.year.eq(2017)].set_index("uid")
        b = p[p.year.eq(2021)].set_index("uid")
        paired = b[AE] - a[AE].reindex(b.index)
        norm = pd.Series(np.linalg.norm(paired.to_numpy(), axis=1), index=b.index)
        p["ae_shift_2017_2021"] = p.uid.map(norm).where(p.year.eq(2021)).astype("float32")
    for col, places in PRECISION.items():
        p[col] = p[col].round(places)
    return p.rename(columns={"uid": "cell_id", "lat": "lat05", "lon": "lon05"})


def validate_values(p, cohort):
    bound = {**dict.fromkeys(["gain", "loss", "fire", "loss_100m", "loss_100m_interval"], (0, 1)),
             "vcf": (0, 100), "treecover2000": (0, 100), "slope_deg": (0, 90),
             "gpp": (0, 6.55), "npp": (-3, 3.27),
             **dict.fromkeys(["evi_mean", "evi_min", "ndvi_mean"], (-.2, 1)),
             **dict.fromkeys(AE, (-1, 1))}
    for name, (lo, hi) in bound.items():
        if name in p and not p[name].dropna().between(lo-1e-5, hi+1e-5).all():
            raise ValueError(f"{cohort}/{name} outside physical range")
    # An individual pixel may legitimately be masked. A whole missing product
    # for a whole study cohort is not a successful extraction.
    required = ["tmean_C", "tmax_C", "sw_mean", "sw_min", "precip_mm", "vpd_mean_kpa",
                "vpd_max_kpa", "rad_mj", "gpp", "npp", "evi_mean", "evi_min", "ndvi_mean"]
    if cohort != "C":
        required.extend(["loss", "treecover2000", "fire"])
    if cohort == "B":
        required.extend(["lossyear", "loss_100m", *AE])
    if cohort == "A":
        required.extend(["elev_m", "slope_deg", "gain"])
    for col in required:
        if not p[col].notna().any():
            raise ValueError(f"{cohort}/{col}: no observations returned")
    for low, high in [("sw_min", "sw_mean"), ("evi_min", "evi_mean"),
                      ("tmean_C", "tmax_C"), ("vpd_mean_kpa", "vpd_max_kpa")]:
        if (p[low] > p[high] + 1e-5).any():
            raise ValueError(f"{cohort}: {low} exceeds {high}")
    if cohort == "B" and p.loc[p.year.lt(2017), AE].notna().any().any():
        raise ValueError("Pre-2017 embeddings detected")


def extract(cohorts):
    R["status"] = "extracting"
    R.setdefault("extraction_seconds", 0)
    save_receipt()
    ee.data.setMaxRetries(1)
    errors = {}
    # Independent cohorts are finalized separately; a problem in one retains the others.
    for key in ["C", "B", "A"]:
        if key in R["files"]:
            continue
        started = time.monotonic()
        try:
            p = acquire_panel(key, cohorts[key])
            if key == "B":
                p = finish_neon(p)
            elif key == "A":
                p = finish_global(p)
            else:
                p = p.drop(columns="uid")
            validate_values(p, key)
            write_table(key, p)
            # Delete only private checkpoints superseded by a verified, atomic final table.
            for path in CACHE.glob(f"{key}_*.npz"):
                path.unlink()
        except Exception as exc:
            errors[key] = f"{type(exc).__name__}: {exc}"
            print(f"{key}: {errors[key]}", flush=True)
        finally:
            R["extraction_seconds"] += round(time.monotonic()-started, 2)
            R["cohort_errors"] = errors.copy()
            save_receipt()
    if errors:
        raise RuntimeError(str(errors))
    if R["data_directory_bytes"] > 60_000_000:
        raise RuntimeError("Total data directory exceeds 60 MB")


def main():
    global PRIOR_SECONDS, R
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extract", action="store_true", help="Allow free, metered noncommercial Earth Engine requests")
    mode.add_argument("--catalog-only", action="store_true", help="Verify registration and list source metadata without pixel computations")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    # This extractor runs on Windows. The OS releases the lock even after a hard stop.
    import msvcrt
    lock = (DATA / ".flux_run.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    try:
        source = {k: {"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                  for k, p in INPUT.items()}
        if RECEIPT.exists():
            R = json.loads(RECEIPT.read_text(encoding="utf-8"))
            if R["inputs"] != source or R["version"] != VERSION:
                raise RuntimeError("Input signature or extractor version changed. Use a fresh output directory.")
            for key, info in R["files"].items():
                if hashlib.sha256((DATA / FILES[key]).read_bytes()).hexdigest() != info["sha256"]:
                    raise RuntimeError(f"Completed output integrity failure: {FILES[key]}")
            PRIOR_SECONDS = R["cumulative_active_seconds"]
        else:
            R = dict(version=VERSION, inputs=source, project=PROJECT, files={}, assets=ASSETS,
                     started_utc=datetime.now(timezone.utc).isoformat(),
                     compute={"paid_notebook_CU": 0, "EE_EECU_hours": None,
                              "EE_EECU_note": "Interactive work is metered. No project-level usage estimate is inferred."})
        try:
            R.pop("error", None)
            R["compute"].setdefault("pixel_reduction_request_attempts", 0)
            R.setdefault("extraction_seconds", 0)
            cohorts = prepare()
            R["methods"] = METHOD
            if (args.catalog_only or args.extract) and not all(k in R["files"] for k in FILES):
                register()
                if args.catalog_only or "asset_months" not in R:
                    R["asset_months"] = inventory()
                    save_receipt()
                if args.extract:
                    extract(cohorts)
            R["status"] = ("complete" if all(k in R["files"] for k in FILES)
                           else "local_preparation_complete_remote_extraction_pending")
        except BaseException as exc:
            R.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            save_receipt()
    finally:
        lock.close()


if __name__ == "__main__":
    main()
