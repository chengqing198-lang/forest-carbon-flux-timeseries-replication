"""Track B External Open-Access Forest Flux Validation Cube Extractor (0.00 CU).

1. Cleans & deduplicates the CC-BY-4.0 global eddy-covariance forest tower dataset
   (Zenodo 10.5281/zenodo.21635729: Data1_387_sites + Data2_140_sites) across
   ENF, EBF, DBF, DNF, MF forest sites (2001-2024, >=36/46 8-day steps/year),
   deduplicating co-located site aliases (e.g. AU-Cow / CowBay, AU-Wrr / Warra).
2. Cleans Hubau et al. (2020, Nature; DOI 10.5521/Forestplots.net/2019_1)
   African (AfriTRON) & Amazonian (RAINFOR) tropical repeat forest intervals.
3. Extracts the EXACT same 24-year (2001-2024) annual satellite + climate cube
   (identical assets, QA masks, and physical units to Stage 0) on free
   noncommercial GEE (massive-pen-497711-a0) over 2.5 km tower footprints.
"""
from __future__ import annotations

import json
import random
import time
import warnings
from pathlib import Path

import ee
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
DATA = ROOT / "data"
CACHE = DATA / ".gee_cache"
DATA.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

PROJECT = "massive-pen-497711-a0"
ASSETS = {
    "hansen": "UMD/hansen/global_forest_change_2025_v1_13",
    "dem": "COPERNICUS/DEM/GLO30_2024_1",
    "prod": "MODIS/061/MOD17A3HGF",
    "vcf": "MODIS/061/MOD44B",
    "fire": "MODIS/061/MCD64A1",
    "vi": "MODIS/061/MOD13A3",
    "era": "ECMWF/ERA5_LAND/MONTHLY_AGGR",
}
FIELDS = {
    "hansen": ["treecover2000", "gain"],
    "dem": ["elev_m", "slope_deg"],
    "loss": ["loss"],
    "prod": ["gpp", "npp"],
    "vcf": ["vcf"],
    "fire": ["fire"],
    "vi": ["evi_mean", "evi_min", "ndvi_mean"],
    "era": ["tmean_C", "tmax_C", "precip_mm", "sw_mean", "sw_min",
            "vpd_mean_kpa", "vpd_max_kpa", "rad_mj"],
}
SCALE = {"hansen": 500, "loss": 500, "dem": 1000, "prod": 1000,
         "vcf": 1000, "vi": 1000, "fire": 1000, "era": 11132}
YEARS = list(range(2001, 2025))
T0 = time.monotonic()


def log(msg: str):
    print(f"[{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


def retry(action):
    for attempt in range(6):
        try:
            return action()
        except Exception as exc:
            msg = str(exc).lower()
            if attempt == 5 or not any(k in msg for k in [
                "429", "too many", "rate limit", "502", "503", "504",
                "temporarily", "internal", "connection", "remote end", "ok",
            ]):
                raise
            delay = min(45, 2 ** (attempt + 1) + random.random())
            log(f"Transient GEE error ({exc}); retrying in {delay:.1f}s")
            time.sleep(delay)


def assign_region(lat: float, lon: float) -> str:
    if lat < -10 and lon > 100:
        return "Oceania_SH"
    if lat < 15 and lon < -30:
        return "SouthAmerica_Trop"
    if lat < 20 and -20 < lon < 55:
        return "Africa_Trop"
    if lon < -30:
        return "NorthAmerica"
    if lon < 60:
        return "Europe"
    return "Asia"


def prepare_external_tables():
    # 1) Global forest eddy-covariance towers (Zenodo 21635729, CC-BY-4.0)
    d1 = pd.read_csv(RAW / "zenodo21635729_Data1_387_sites.csv", encoding="latin1")
    d2 = pd.read_csv(RAW / "zenodo21635729_Data2_140_sites.csv", encoding="latin1")
    df = pd.concat([d1, d2], ignore_index=True)
    lat_col = [c for c in df.columns if "Lat" in c][0]
    lon_col = [c for c in df.columns if "Lon" in c][0]
    nee_col = [c for c in df.columns if "NEE" in c][0]
    df = df.rename(columns={"Site Name": "site", lat_col: "lat", lon_col: "lon", nee_col: "nee_gCm2d"})
    forest = df[df["IGBP"].isin(["ENF", "EBF", "DBF", "DNF", "MF"])].copy()
    forest["loc_key"] = forest["lat"].round(2).astype(str) + "_" + forest["lon"].round(2).astype(str)

    # Pick canonical FLUXNET-style site name (XX-Yyy preferred, else most rows) per co-located tower
    site_counts = forest.groupby(["loc_key", "site"]).size().reset_index(name="n_rows")
    site_counts["is_std"] = site_counts["site"].str.match(r"^[A-Z]{2}-[A-Za-z0-9]{2,4}$").astype(int)
    canon = (
        site_counts.sort_values(["loc_key", "is_std", "n_rows"], ascending=[True, False, False])
        .drop_duplicates("loc_key")[["loc_key", "site"]]
        .rename(columns={"site": "canonical_site"})
    )
    forest = forest.merge(canon, on="loc_key", how="left")
    forest = forest.drop_duplicates(["canonical_site", "Year", "Day of Year"])

    ann = forest.groupby(["canonical_site", "Year"], as_index=False).agg(
        IGBP=("IGBP", lambda s: s.mode().iloc[0]),
        lat=("lat", "median"),
        lon=("lon", "median"),
        n_steps=("Day of Year", "nunique"),
        nee_mean_gCm2d=("nee_gCm2d", "mean"),
    )
    ann = ann[(ann.n_steps >= 36) & (ann.Year.between(2001, 2024))].copy()
    ann["neg_NEE_MgC_ha_yr"] = -ann["nee_mean_gCm2d"] * 3.6525
    ann["region"] = [assign_region(r.lat, r.lon) for r in ann.itertuples(index=False)]
    ann = ann.sort_values(["canonical_site", "Year"]).reset_index(drop=True)
    ann.to_parquet(DATA / "fluxnet_forest_annual_obs_2001_2024.parquet", index=False)

    sites = (
        ann.groupby("canonical_site", as_index=False)
        .agg(IGBP=("IGBP", "first"), region=("region", "first"), lat=("lat", "first"),
             lon=("lon", "first"), n_years=("Year", "size"), min_yr=("Year", "min"), max_yr=("Year", "max"))
        .sort_values("canonical_site")
        .reset_index(drop=True)
    )
    sites["uid"] = np.arange(len(sites), dtype=np.int32)
    sites.to_csv(DATA / "fluxnet_forest_sites_clean.csv", index=False)
    log(f"Prepared FLUXNET forest cohort: {len(sites)} deduplicated towers, {len(ann)} clean site-years (2001-2024)")

    # 2) Hubau et al. (2020, Nature) tropical repeat inventory (AfriTRON + RAINFOR)
    hub_parts = []
    for reg_name in ["africa", "amazon"]:
        h = pd.read_csv(RAW / "hubau2020" / f"data_by_censusinterval_{reg_name}.csv", encoding="latin1")
        h = h.rename(columns={
            "AGBGain_tot.ha.yr": "P_yr",
            "AGBMor_tot.ha.yr": "M_yr",
            "AGBnetchange.ha.yr": "Net_yr",
            "int_ini": "t1_yr",
            "int_fin": "t2_yr",
            "int_c_length": "dY",
        })
        h["Turnover_yr"] = h["P_yr"] + h["M_yr"]
        h["hubau_region"] = reg_name
        hub_parts.append(h[[
            "hubau_region", "Country", "PlotCode", "PlotArea", "t1_yr", "t2_yr", "dY",
            "P_yr", "M_yr", "Net_yr", "Turnover_yr", "tmp_mean", "mcwd", "WD_mean_int",
        ]])
    hub = pd.concat(hub_parts, ignore_index=True)
    hub.to_parquet(DATA / "hubau2020_tropical_census_clean.parquet", index=False)
    log(f"Prepared Hubau 2020 tropical inventory: {len(hub)} total intervals ({int((hub.t1_yr>=2000).sum())} post-2000) across {hub.PlotCode.nunique()} plots")
    return sites, ann, hub


def within(img, lo, hi):
    return img.updateMask(img.gte(lo).And(img.lte(hi)))


def era_month(im):
    t = im.select("temperature_2m").subtract(273.15)
    td = im.select("dewpoint_temperature_2m").subtract(273.15)

    def es(c):
        return c.multiply(17.27).divide(c.add(237.3)).exp().multiply(0.6108)

    vpd = es(t).subtract(es(td)).max(0).rename("vpd")
    return ee.Image.cat([
        t.rename("t"),
        im.select("volumetric_soil_water_layer_1").rename("sw"),
        im.select("total_precipitation_sum").rename("p"),
        im.select("surface_solar_radiation_downwards_sum").rename("r"),
        vpd,
    ])


def vi_month(im):
    qa = im.select("SummaryQA")
    return within(im.select(["EVI", "NDVI"]), -2000, 10000).updateMask(qa.eq(0).Or(qa.eq(1)))


def burn_month(im):
    return im.select("BurnDate").gt(0).updateMask(im.select("QA").bitwiseAnd(3).eq(3))


def annual_image(kind: str, year: int, area):
    fields = FIELDS[kind]
    if kind in {"hansen", "loss"}:
        raw = ee.Image(ASSETS["hansen"])
        h = raw.updateMask(raw.select("datamask").eq(1))
        if kind == "hansen":
            return h.select(["treecover2000", "gain"])
        return h.select("lossyear").eq(year - 2000).rename(fields)
    if kind == "dem":
        dem = (
            ee.ImageCollection(ASSETS["dem"]).filterBounds(area).select("DEM")
            .mosaic().setDefaultProjection("EPSG:4326", None, 30)
        )
        return ee.Image.cat([dem, ee.Terrain.slope(dem)]).rename(fields)

    label = year - 1 if kind == "vcf" else year
    if kind == "vcf" and label < 2001:
        return ee.Image.constant([0] * len(fields)).rename(fields).selfMask()

    col = ee.ImageCollection(ASSETS[kind]).filterDate(f"{label}-01-01", f"{label+1}-01-01")
    if kind == "prod":
        im = ee.Image(col.first())
        return ee.Image.cat([
            within(im.select("Gpp"), 0, 65500),
            within(im.select("Npp"), -30000, 32700),
        ]).multiply(0.0001).rename(fields)
    if kind == "vcf":
        return within(ee.Image(col.first()).select("Percent_Tree_Cover"), 0, 100).rename(fields)
    if kind == "vi":
        vi = col.map(vi_month)
        return ee.Image.cat([vi.select("EVI").mean(), vi.select("EVI").min(), vi.select("NDVI").mean()]).multiply(0.0001).rename(fields)
    if kind == "fire":
        burns = col.map(burn_month)
        positive = burns.max()
        return positive.updateMask(positive.Or(burns.count().eq(12))).rename(fields)
    if kind == "era":
        cl = col.map(era_month)
        im = ee.Image.cat([
            cl.select("t").mean(), cl.select("t").max(),
            cl.select("p").sum().multiply(1000.0), cl.select("sw").mean(),
            cl.select("sw").min(), cl.select("vpd").mean(), cl.select("vpd").max(),
            cl.select("r").sum().divide(1e6),
        ]).rename(fields)
        return im.updateMask(cl.count().reduce(ee.Reducer.min()).eq(12))
    raise ValueError(kind)


def extract_gee_cube(sites: pd.DataFrame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        retry(lambda: ee.Initialize(project=PROJECT))
        cfg = retry(ee.data.getProjectConfig)
        assert cfg.get("registrationState") == "REGISTERED_NOT_COMMERCIALLY", cfg
    log("GEE noncommercial project verified (0.00 CU)")

    # Build 2.5 km tower-stand buffer FeatureCollection
    feats = [
        ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]).buffer(2500.0, maxError=25.0), {"uid": int(r.uid)})
        for r in sites.itertuples(index=False)
    ]
    fc = ee.FeatureCollection(feats)
    area = fc.geometry(100)

    def fetch_batch(kind: str, years: list[int], tag: str) -> pd.DataFrame:
        cache_p = CACHE / f"{tag}.parquet"
        if cache_p.exists():
            return pd.read_parquet(cache_p)
        names = [f"v{yr}_{f}" for yr in years for f in FIELDS[kind]]
        stack = ee.Image.cat([
            annual_image(kind, yr, area).rename([f"v{yr}_{f}" for f in FIELDS[kind]])
            for yr in years
        ])
        if kind in {"prod", "vcf", "vi", "fire", "era"}:
            crs = ee.Image(ee.ImageCollection(ASSETS[kind]).first()).select(0).projection()
        elif kind in {"hansen", "loss"}:
            crs = ee.Image(ASSETS["hansen"]).select("lossyear").projection()
        else:
            crs = "EPSG:4326"
        red = ee.Reducer.mean()
        if len(names) == 1:
            red = red.setOutputs(names)
        expr = stack.reduceRegions(
            collection=fc, reducer=red, crs=crs, scale=SCALE[kind], tileScale=2,
        ).select(["uid", *names], retainGeometry=False)

        def _dl():
            params = dict(expression=expr, pageSize=len(sites))
            rows = []
            while True:
                page = ee.data.computeFeatures(params)
                rows.extend(f["properties"] for f in page.get("features", []))
                if not page.get("nextPageToken"):
                    break
                params["pageToken"] = page["nextPageToken"]
            return rows

        rows = retry(_dl)
        df = pd.DataFrame(rows)
        df["uid"] = df["uid"].astype(np.int32)
        df.to_parquet(cache_p, index=False)
        log(f"  Fetched {tag}: {df.shape}")
        return df

    # Fetch static layers
    hansen_df = fetch_batch("hansen", [2000], "static_hansen").rename(
        columns={"v2000_treecover2000": "treecover2000", "v2000_gain": "gain"}
    )
    dem_df = fetch_batch("dem", [2000], "static_dem").rename(
        columns={"v2000_elev_m": "elev_m", "v2000_slope_deg": "slope_deg"}
    )

    # Fetch annual layers in clean 6-year chunks (fast & rate-limit-safe)
    year_chunks = [YEARS[i : i + 6] for i in range(0, len(YEARS), 6)]
    long_base = pd.MultiIndex.from_product([sites["uid"].to_numpy(), YEARS], names=["uid", "year"]).to_frame(index=False)
    long_base = long_base.merge(sites[["uid", "canonical_site", "IGBP", "region", "lat", "lon"]], on="uid", how="left")
    long_base = long_base.merge(hansen_df, on="uid", how="left").merge(dem_df, on="uid", how="left")

    for kind in ["loss", "prod", "vcf", "vi", "fire", "era"]:
        parts = []
        for idx_c, yrs in enumerate(year_chunks):
            wide = fetch_batch(kind, yrs, f"{kind}_chunk{idx_c}")
            for yr in yrs:
                sub = wide[["uid"] + [f"v{yr}_{f}" for f in FIELDS[kind]]].copy()
                sub = sub.rename(columns={f"v{yr}_{f}": f for f in FIELDS[kind]})
                sub["year"] = np.int16(yr)
                parts.append(sub)
        k_long = pd.concat(parts, ignore_index=True)
        long_base = long_base.merge(k_long, on=["uid", "year"], how="left")

    long_base = long_base.sort_values(["uid", "year"]).reset_index(drop=True)
    out_p = DATA / "fluxnet_forest_gee_cube_2001_2024.parquet"
    long_base.to_parquet(out_p, index=False)
    receipt = dict(
        status="COMPLETE",
        paid_CU=0.0,
        n_sites=int(sites["uid"].nunique()),
        n_site_years=int(len(long_base)),
        cube_bytes=int(out_p.stat().st_size),
        missing_fraction={k: round(float(v), 4) for k, v in long_base.isna().mean().items() if v > 0},
        sources=dict(
            fluxnet_towers="10.5281/zenodo.21635729 (CC-BY-4.0)",
            hubau_tropical="10.5521/Forestplots.net/2019_1 (Hubau et al. 2020 Nature)",
        ),
    )
    (DATA / "EXTRACTION_RECEIPT_TRACKB.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    log(f"DONE Track B GEE Cube: {len(long_base):,} rows, {out_p.stat().st_size/1e6:.3f} MB")


if __name__ == "__main__":
    sites, ann, hub = prepare_external_tables()
    extract_gee_cube(sites)
