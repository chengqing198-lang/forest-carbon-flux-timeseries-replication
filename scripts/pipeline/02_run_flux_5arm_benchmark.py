"""Local, year-end Stage 0 benchmark. Run with the ecosystem-services-scenarios Python -B.

Inputs are opened read-only. All models, joins, resamples and predictions stay in
memory. The only writes are the eight named CSVs and the final JSON in results/.
"""
from pathlib import Path
import json
import os
import time

for variable, value in {"OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}.items():
    os.environ[variable] = value

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "results"
UP = ROOT.parent / "companion_stock_study"
P5 = UP / "phase5_goldmine_1345_and_preprint"
RAW = P5 / "raw_downloads/GFB3_plot_public_06282026.csv"
NEON = UP / "phase4_a100_l4_dynamic_and_300k/phase4_module4a_dynamic_additionality_oof.csv"
LAS = P5 / "results/exp5b_laselva_plot_year_panel.csv"
CUBE = DATA / "gfb3_05deg_annual_cube_2001_2024.parquet"
INTERVALS = DATA / "gfb3_clean_intervals_2001_2024.parquet"
TRAJ = DATA / "neon418_annual_trajectory_2014_2024.parquet"
CLIMATE = DATA / "laselva_climate_gpp_1999_2018.csv"
SEED = 4816
AE = [f"A{i:02d}" for i in range(64)]
D = [f"Inv1_D{i}" for i in range(1, 14)]
Y = ["P_yr", "M_yr", "Net_yr", "Turnover_yr"]
ERA = ["tmean_C", "tmax_C", "precip_mm", "sw_mean", "sw_min",
       "vpd_mean_kpa", "vpd_max_kpa", "rad_mj"]
SAT = ["gpp", "npp", "vcf", "evi_mean", "evi_min", "ndvi_mean"]
STATIC = ["lat05", "lon05", "elev_m", "slope_deg", "treecover2000"]
BEGIN = time.perf_counter()


def log(message):
    print(f"[{time.perf_counter()-BEGIN:.0f}s] {message}", flush=True)


def fit_tree(x, y, *, loss="squared_error", small=False, weight=None):
    model = HistGradientBoostingRegressor(loss=loss, learning_rate=.065,
            max_iter=85 if small else 125, max_leaf_nodes=7 if small else 19,
            min_samples_leaf=9 if small else 22, l2_regularization=2,
            early_stopping=False, random_state=SEED)
    return model.fit(x, y, sample_weight=weight)


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    assert len(y) and np.isfinite(y).all() and np.isfinite(p).all()
    e = p - y
    varying = len(y) > 1 and np.ptp(y) > 0
    corr = varying and np.ptp(p) > 0
    r, pv = pearsonr(y, p) if corr and len(y) > 2 else (np.nan, np.nan)
    return dict(n=len(y), mae=np.abs(e).mean(), rmse=np.sqrt(np.mean(e**2)),
                bias=e.mean(), r2=r2_score(y, p) if varying else np.nan,
                r=r, pearson_p=pv, spearman=spearmanr(y, p).statistic if corr else np.nan)


def targets(p, m):
    return np.column_stack([p, m, p-m, p+m])


def net_only(n):
    # Net alone identifies only the lower bound on gross turnover. This explicit
    # auxiliary score never enters the decision about improvement on gross terms.
    return targets(np.maximum(n, 0), np.maximum(-n, 0))


def component_type(arm, target):
    if arm in ("B1", "B1_RidgeCV", "B2") and target != "Net_yr":
        return "minimum_turnover_proxy_from_net"
    return "native"


def grid_id(lat, lon, resolution):
    # The public coordinates are rounded. Decimal grid boundaries must be stable.
    iy = np.floor(np.round((np.asarray(lat)+90)/resolution, 9)).astype(int)
    ix = np.floor(np.round((np.asarray(lon)+180)/resolution, 9)).astype(int)
    return iy * round(360/resolution) + ix


def add_oracle(raw):
    chunks = []
    ids = pd.Index(raw.PlotID_public)
    for z in pd.read_csv(RAW, usecols=["PlotID_public", "gez_name", *D], chunksize=100000):
        chunks.append(z.loc[z.PlotID_public.isin(ids)])
    z = pd.concat(chunks).set_index("PlotID_public")
    assert z.index.is_unique and len(z) == len(ids) and ids.is_unique and ids.isin(z.index).all()
    z = z.loc[ids].reset_index(drop=True)
    # GEZ is a raw-inventory attribute. Only B4 sees its class, as cover
    # fractions in a landscape. The fixed input vocabulary is a categorical ID.
    biome = pd.get_dummies(z.gez_name.fillna("unknown"), prefix="ground_gez", dtype="float32")
    return pd.concat([raw[["AGB1"]], z[D].astype("float32"), biome], axis=1)


def global_features(cube, raw):
    cube = cube.sort_values(["cell_id", "year"]).reset_index(drop=True).copy()
    ids = pd.Index(cube.cell_id.unique())
    years = np.arange(2001, 2025)
    assert np.array_equal(cube.year.to_numpy().reshape(-1,24), np.tile(years, (len(ids),1)))
    assert not cube.duplicated(["cell_id", "year"]).any()
    qa = cube.fire.notna()
    land = cube.treecover2000.notna() & cube.loss.notna()
    cube["fire_qa"] = qa.astype(float)
    cube["fire"] = cube.fire.mask(~qa & land, 0.)
    state = cube[STATIC + SAT + ERA + ["loss", "fire", "fire_qa"]].copy()
    # The endpoint model receives exactly the same feature definitions at both dates.
    for col in ["loss", "fire"]:
        mat = cube[col].to_numpy(float).reshape(-1,24)
        state["cum_"+col] = np.cumsum(mat, axis=1).ravel()
    state["year"] = cube.year
    uniq = raw[["cell_id","t1_yr","t2_yr","dY"]].drop_duplicates().reset_index(drop=True)
    link = pd.MultiIndex.from_frame(uniq)
    inv = link.get_indexer(pd.MultiIndex.from_frame(raw[uniq.columns]))
    assert (inv >= 0).all() and np.allclose(uniq.t2_yr-uniq.t1_yr, uniq.dY)
    cell = ids.get_indexer(uniq.cell_id)
    i = np.floor(uniq.t1_yr.to_numpy()).astype(int)-2001
    j = uniq.t2_yr.to_numpy()-2001
    dt = uniq.dY.to_numpy()
    assert (cell >= 0).all() and (i >= 0).all() and (j > i).all() and (j < 24).all()
    a, b = cell*24+i, cell*24+j
    f = {col: state[col].to_numpy()[a] for col in STATIC}
    f.update({col+"_t1": state[col].to_numpy()[a] for col in SAT + ERA})
    f.update(dY=dt, pre_t1_cum_loss=state.cum_loss.to_numpy()[a],
             pre_t1_cum_fire=state.cum_fire.to_numpy()[a])
    annual_index = np.arange(24)[None, :]
    within = (annual_index > i[:,None]) & (annual_index <= j[:,None])

    def summarize(v, window, how):
        valid = np.isfinite(v) & window
        count = valid.sum(axis=1)
        if how == "mean":
            return np.where(valid,v,0).sum(axis=1)/np.where(count,count,np.nan)
        if how == "sum":
            return np.where(count == window.sum(axis=1), np.where(valid,v,0).sum(axis=1), np.nan)
        if how == "max":
            return np.where(count,np.where(valid,v,-np.inf).max(axis=1),np.nan)
        return np.where(count,np.where(valid,v,np.inf).min(axis=1),np.nan)

    anoms = {"tmean_C":"tmean_anom", "tmax_C":"tmax_anom", "precip_mm":"precip_anom",
             "vpd_max_kpa":"vpd_max_anom", "sw_min":"sw_min_anom",
             "gpp":"gpp_anom", "evi_min":"evi_min_anom"}
    for col in SAT + ERA + ["loss","fire","fire_qa"]:
        v = cube[col].to_numpy(float).reshape(-1,24)[cell]
        avg = summarize(v, within, "mean")
        f[col+"_interval_mean"] = avg
        if col in ["gpp","evi_mean","vcf"]:
            f[col+"_trend"] = (v[np.arange(len(v)),j]-v[np.arange(len(v)),i])/dt
        if col in ["tmax_C","vpd_max_kpa","loss","fire"]:
            f["interval_"+col+"_max"] = summarize(v, within, "max")
        if col in ["sw_min","evi_min"]:
            f["interval_"+col+"_min"] = summarize(v, within, "min")
        if col in ["loss","fire"]:
            f["interval_"+col+"_rate"] = summarize(v, within, "sum")/dt
        if col == "loss":
            recent = (annual_index <= i[:,None]) & (annual_index > i[:,None]-5)
            f["pre_t1_recent_loss_5yr"] = summarize(v,recent,"sum")
        if col in anoms:
            baseline = annual_index <= np.minimum(j,15)[:,None]
            f[anoms[col]] = avg-summarize(v,baseline,"mean")
        if col in ["tmean_C","precip_mm"]:
            f["clim_"+col] = summarize(v,annual_index <= np.minimum(i,15)[:,None],"mean")
    temporal = pd.DataFrame(f, dtype="float32")
    p = raw.AGB_U.to_numpy(float)/raw.dY + raw.AGB_R.to_numpy(float)/raw.dY
    m = raw.AGB_M.to_numpy(float)/raw.dY
    y = targets(p,m)
    stock_resid = ((raw.AGB2.astype(float)-raw.AGB1)/raw.dY-y[:,2]).abs().max()
    assert min(y[:,:2].min(axis=0)) >= 0 and stock_resid < .001
    assert np.max(np.abs(y[:,2]-raw.dAGB_simple)) < .001
    summary = dict(valid_land_fire_nulls_zero_coded=int((land&~qa).sum()),
                   outside_land_fire_nulls_preserved=int((~land&~qa).sum()),
                   archived_nonmissing_fire_range=[float(cube.loc[qa,"fire"].min()),float(cube.loc[qa,"fire"].max())],
                   maximum_stock_closure_error=float(stock_resid),
                   fractional_intervals=int((raw.dY%1 != 0).sum()), satellite_columns=list(temporal),
                   stock_columns=list(state))
    return temporal, inv, state.to_numpy("float32"), a[inv], b[inv], y, summary


def lookup(train, test, y):
    keys = ["clim_tmean_C", "clim_precip_mm", "treecover2000"]
    breaks = [[0,8,16,24],[500,1000,2000],[25,60]]
    def bins(frame):
        return pd.DataFrame({k: np.where(frame[k].isna(),-1,np.digitize(frame[k],edges))
                             for k,edges in zip(keys,breaks)})
    tr, te = bins(train), bins(test)
    tr[["p","m"]] = y[:,:2]
    out = np.tile(y[:,:2].mean(axis=0),(len(te),1))
    for level in range(1,4):
        group = keys[:level]
        table = tr.groupby(group)[["p","m"]].mean()
        counts = tr.groupby(group).size()
        estimated = te[group].merge(table[counts>=5], on=group, how="left")[["p","m"]].to_numpy()
        valid = np.isfinite(estimated).all(axis=1)
        out[valid] = estimated[valid]
    return targets(*out.T)


def distilled_labels(x, y, closing_year):
    # Historical component teachers never see a future label, the student's own
    # label, an outer-test observation, or a privileged inventory predictor.
    # Use observed targets alone until the first sufficiently populated past era.
    soft = y[:,:2].copy()
    era = np.searchsorted([2006,2011,2017,2021,2022],closing_year,side="right")
    for stage in np.unique(era):
        prev,now = era<stage,era==stage
        if prev.sum()<100:
            continue
        assert closing_year[prev].max()<closing_year[now].min()
        teacher = ExtraTreesRegressor(n_estimators=20,max_depth=10,min_samples_leaf=10,
                      max_features=.65,n_jobs=2,random_state=SEED)
        # Finite sentinel coding is deterministic and year-local for the trees.
        teacher.fit(np.nan_to_num(x[prev],nan=-99999.),y[prev,:2])
        historical = teacher.predict(np.nan_to_num(x[now],nan=-99999.))
        soft[now] = .75*y[now,:2]+.25*historical
    return soft


def fit_components(train, test, y, closing_year, oracle_train=None, oracle_test=None):
    x, xt = np.asarray(train), np.asarray(test)
    labels = distilled_labels(x,y,np.asarray(closing_year))
    gain = np.maximum(0,fit_tree(x,labels[:,0]).predict(xt))
    predictions = {}
    for arm,loss in [("B3_L2","squared_error"),("B3_Poisson","poisson")]:
        m = np.maximum(0,fit_tree(x,labels[:,1],loss=loss).predict(xt))
        predictions[arm] = targets(gain,m)
    if oracle_train is not None:
        predictions["B0"] = lookup(train,test,y)
        predictions["B2"] = net_only(fit_tree(x,y[:,2]).predict(xt))
        ox, ot = np.column_stack([x,oracle_train]), np.column_stack([xt,oracle_test])
        p,m = [np.maximum(0,fit_tree(ox,y[:,k]).predict(ot)) for k in [0,1]]
        predictions["B4_ground_oracle"] = targets(p,m)
    return predictions


def stock_fold(state, a, b, raw, train, test):
    opening, closing = raw.AGB1.to_numpy(), raw.AGB2.to_numpy()
    keys = np.r_[a[train],b[train]]
    cnt = np.bincount(keys,minlength=len(state))
    sums = np.bincount(keys,weights=np.r_[opening[train],closing[train]],minlength=len(state))
    keep = cnt>0
    # Duplicate cell-year endpoints have identical satellite vectors. Weighted
    # cell-year means retain the stacked endpoint squared-error objective.
    x,y,w = state[keep], sums[keep]/cnt[keep], cnt[keep]
    held, index = np.unique(np.r_[a[test],b[test]], return_inverse=True)
    hgb = fit_tree(x,y,weight=w)
    impute = SimpleImputer(strategy="median",add_indicator=True)
    scale = StandardScaler()
    xs = scale.fit_transform(impute.fit_transform(x),sample_weight=w)
    ridge = RidgeCV(alphas=[.1,1.,10.,100.,1000.]).fit(xs,y,sample_weight=w)
    pred = {"B1":hgb.predict(state[held]),
            "B1_RidgeCV":ridge.predict(scale.transform(impute.transform(state[held])))}
    return {k:np.column_stack(np.split(v[index],2)) for k,v in pred.items()}


def mean_groups(values, group, n):
    return np.column_stack([np.bincount(group,weights=v,minlength=n)/
                            np.bincount(group,minlength=n).clip(1) for v in values.T])


def spatial_splits(block):
    return list(GroupKFold(5).split(block,groups=block))


def metric_rows(out, pred, truth, *, protocol, fold="pooled", **info):
    for arm,v in pred.items():
        for k,target in enumerate(Y):
            out.append(dict(protocol=protocol,fold=fold,arm=arm,target=target,
                            estimand=component_type(arm,target), **info, **scores(truth[:,k],v[:,k])))


def bootstrap_rows(out, pred, truth, blocks, protocol, fold):
    group, inv = np.unique(blocks,return_inverse=True)
    n = len(group)
    counts = np.bincount(inv)
    weights = np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=1000)
    den = weights@counts
    for k, target in enumerate(Y):
        for metric in ["mae","rmse"]:
            def loss(values):
                err = np.abs(values[:,k]-truth[:,k])
                sums = np.bincount(inv,weights=err if metric=="mae" else err**2)
                val = (weights@sums)/den
                return (sums.sum()/counts.sum(),val) if metric=="mae" else (
                    np.sqrt(sums.sum()/counts.sum()), np.sqrt(val))
            losses = {arm:loss(p) for arm,p in pred.items()}
            for b3 in ["B3_L2","B3_Poisson"]:
                for ref in ["B0","B1","B1_RidgeCV","B2"]:
                    d = losses[b3][1]-losses[ref][1]
                    ci = np.quantile(d,[.025,.975]) if n>=2 else [np.nan,np.nan]
                    out.append(dict(protocol=protocol,fold=fold,arm=b3,reference=ref,
                            target=target,reference_estimand=component_type(ref,target),metric=metric,
                            difference=losses[b3][0]-losses[ref][0],lower95=ci[0],upper95=ci[1],
                            n=len(truth),n_blocks=n,draws=1000))


def zero_net_rows(out, pred, truth, blocks, protocol, fold):
    sel = np.abs(truth[:,2])<=1
    turn = truth[sel,3]
    lo,hi = np.quantile(turn,[1/3,2/3]) if len(turn) else (np.nan,np.nan)
    extremes = (turn<=lo)|(turn>=hi)
    labels = turn[extremes]>=hi
    for arm in ["B3_L2","B3_Poisson"]:
        for k in [0,1,3]:
            p = pred[arm][sel,k]
            auc = roc_auc_score(labels,p[extremes]) if lo<hi and len(np.unique(labels))==2 else np.nan
            out.append(dict(protocol=protocol,fold=fold,arm=arm,target=Y[k],lower_tertile=lo,
                       upper_tertile=hi,n_extreme=int(extremes.sum()),n_blocks=len(np.unique(blocks[sel])),
                       auroc_turnover_extremes=auc,**(scores(truth[sel,k],p) if len(p) else {"n":0})))


def landscape_protocols(raw, panel, x, ground, truth, panel_id, state, a, b, audit):
    metrics, loco, boot, zero = [],[],[],[]
    eligible = panel_id >= 0
    block, year = panel.block.to_numpy(), panel.t2_yr.to_numpy()
    spatial = spatial_splits(block)
    protocols = {
        "spatial_2deg": [(str(k+1),tr,te) for k,(tr,te) in enumerate(spatial)],
        "forward_2017": [("2017+",np.flatnonzero(year<=2016),np.flatnonzero(year>=2017))],
        "double_holdout": [(str(k+1),tr[year[tr]<=2016],te[year[te]>=2017])
                           for k,(tr,te) in enumerate(spatial)],
        "LOCO": [(c,np.flatnonzero(panel.CONTINENT!=c),np.flatnonzero(panel.CONTINENT==c))
                 for c in ["NA","EA","OC","AF","SA"]]}
    audit["folds"] = []
    for protocol, folds in protocols.items():
        log("Cohort A "+protocol)
        predictions = {}
        endpoint_results = {}
        covered = np.zeros(len(panel),int)
        for name,tr,te in folds:
            if protocol in ("spatial_2deg","double_holdout","LOCO"):
                # Continental boundaries could share a 2-degree block. Purge it.
                tr = tr[~np.isin(block[tr],block[te])]
                assert not np.intersect1d(block[tr],block[te]).size
            if protocol in ("forward_2017","double_holdout"):
                assert year[tr].max()<=2016 and year[te].min()>=2017
            itr = np.flatnonzero(eligible & np.isin(panel_id,tr))
            ite = np.flatnonzero(eligible & np.isin(panel_id,te))
            assert len(tr) and len(te) and not np.intersect1d(itr,ite).size
            pred = fit_components(x.iloc[tr],x.iloc[te],truth[tr],year[tr],ground[tr],ground[te])
            stocks = stock_fold(state,a,b,raw,itr,ite)
            g = pd.Index(te).get_indexer(panel_id[ite])
            assert (g>=0).all()
            for arm,st in stocks.items():
                rates = (st[:,1]-st[:,0])/raw.dY.to_numpy()[ite]
                net = mean_groups(rates[:,None],g,len(te))[:,0]
                pred[arm] = net_only(net)
                true_st = raw.iloc[ite][["AGB1","AGB2"]].to_numpy()
                ep = endpoint_results.setdefault(arm,[])
                ep.append((true_st,st,mean_groups(true_st,g,len(te)),mean_groups(st,g,len(te))))
            for arm,v in pred.items():
                dest = predictions.setdefault(arm,np.full((len(panel),4),np.nan))
                dest[te] = v
            covered[te] += 1
            details = dict(n_blocks=len(np.unique(block[te])),n_intervals=len(ite))
            destination = loco if protocol=="LOCO" else metrics
            metric_rows(destination,pred,truth[te],protocol=protocol,fold=name,**details)
            for arm,ep in endpoint_results.items():
                obs,est,obs_land,est_land = ep[-1]
                for level,o,e in [("stock_plot_endpoint",obs,est),("stock_landscape_endpoint",obs_land,est_land)]:
                    destination.append(dict(protocol=protocol,fold=name,arm=arm,target=level,
                               estimand="native",**details,**scores(o.ravel(),e.ravel())))
            if protocol=="LOCO":
                bootstrap_rows(boot,pred,truth[te],block[te],protocol,name)
                zero_net_rows(zero,pred,truth[te],block[te],protocol,name)
            audit["folds"].append(dict(protocol=protocol,fold=name,train_landscapes=len(tr),
                  test_landscapes=len(te),train_intervals=len(itr),test_intervals=len(ite),
                  train_t2_max=int(year[tr].max()),test_t2_min=int(year[te].min()),
                  shared_blocks=int(np.intersect1d(block[tr],block[te]).size),shared_interval_keys=0))
        take = covered.astype(bool)
        expected = year>=2017 if protocol in ("double_holdout","forward_2017") else np.ones(len(year),bool)
        assert np.array_equal(covered,expected.astype(int))
        pooled = {k:v[take] for k,v in predictions.items()}
        details = dict(n_blocks=len(np.unique(block[take])),n_intervals=int(panel.n_plots[take].sum()))
        metric_rows(metrics,pooled,truth[take],protocol=protocol,**details)
        for arm,ep in endpoint_results.items():
            o,e,ol,el = (np.concatenate(z).ravel() for z in zip(*ep))
            for level,obs,est in [("stock_plot_endpoint",o,e),("stock_landscape_endpoint",ol,el)]:
                metrics.append(dict(protocol=protocol,fold="pooled",arm=arm,target=level,estimand="native",
                                    **details,**scores(obs,est)))
        bootstrap_rows(boot,pooled,truth[take],block[take],protocol,"pooled")
        zero_net_rows(zero,pooled,truth[take],block[take],protocol,"pooled")
    return metrics,loco,boot,zero


def alpha_ablation(cube, panel, x, y, audit):
    e17,e21 = [cube.loc[cube.year==yr].set_index("cell_id")[AE].reindex(panel.cell_id).to_numpy(float)
               for yr in [2017,2021]]
    pair = np.isfinite(np.c_[e17,e21]).all(axis=1)
    live = pair & (panel.t2_yr.to_numpy()>=2021)
    audit["alphaearth"] = dict(post2017_with_pair=int((pair & (panel.t2_yr>=2017)).sum()),
                early_endpoints_excluded=int((pair & panel.t2_yr.between(2017,2020)).sum()),
                causally_eligible=int(live.sum()), first_allowed_t2=2021)
    e17,e21,block = e17[live],e21[live],panel.block[live].to_numpy()
    base,truth = x.to_numpy()[live],y[live]
    cells = panel.cell_id[live].to_numpy()
    pred = {}
    for tr,te in spatial_splits(block):
        assert not np.intersect1d(block[tr],block[te]).size
        # Exactly sixteen joint temporal axes, plus the 64-D displacement norm.
        unique = tr[np.unique(cells[tr],return_index=True)[1]]
        pair_vectors = np.column_stack([e17,e21])
        pca = PCA(n_components=16,svd_solver="full").fit(pair_vectors[unique])
        extended = np.c_[base,pca.transform(pair_vectors),np.linalg.norm(e21-e17,axis=1)]
        for key,features in [("MODIS_Hansen_ERA5",base),("plus_AE_PCA16_and_shift",extended)]:
            for arm,v in fit_components(features[tr],features[te],truth[tr],panel.t2_yr.to_numpy()[live][tr]).items():
                pred.setdefault(key+"__"+arm,np.full_like(truth,np.nan))[te] = v
    rows = []
    metric_rows(rows,pred,truth,protocol="spatial_2deg_paired_AE",n_blocks=len(np.unique(block)))
    return rows


def scale_ladder(raw, window, inv, ground, truth, state, a, b):
    # Freeze a single set of interval predictions before aggregating. Training
    # support, held-out geography and fitted functions stay fixed across scales.
    block = grid_id(raw.LAT,raw.LON,2)
    chosen = np.sort(np.random.default_rng(SEED).choice(len(raw),50000,replace=False))
    sample = np.zeros(len(raw),bool)
    sample[chosen] = True
    pred = {}
    for k,(tr,te) in enumerate(spatial_splits(block)):
        log(f"Cohort A scale ladder fold {k+1}/5")
        tr = tr[sample[tr]]
        assert not np.intersect1d(block[tr],block[te]).size
        fitted = fit_components(window.iloc[inv[tr]],window.iloc[inv[te]],truth[tr],
                                raw.t2_yr.to_numpy()[tr],ground[tr],ground[te])
        for arm,st in stock_fold(state,a,b,raw,tr,te).items():
            fitted[arm] = net_only((st[:,1]-st[:,0])/raw.dY.to_numpy()[te])
        for arm,v in fitted.items():
            pred.setdefault(arm,np.full_like(truth,np.nan))[te] = v
    rows = []
    metric_rows(rows,{k:v[sample] for k,v in pred.items()},truth[sample],protocol="spatial_2deg",
                scale="plot",min_plots=1,n_intervals=50000,n_blocks=len(np.unique(block[sample])))
    for res,minimum in [(.1,10),(.5,20),(1.,40)]:
        keys = grid_id(raw.LAT,raw.LON,res)
        _,groups,counts = np.unique(keys,return_inverse=True,return_counts=True)
        use = counts>=minimum
        def aggregate(values):
            return mean_groups(values,groups,len(counts))[use]
        metric_rows(rows,{k:aggregate(v) for k,v in pred.items()},aggregate(truth),
                    protocol="spatial_2deg",scale=f"{res:.1f}deg",min_plots=minimum,
                    n_intervals=int(counts[use].sum()),n_blocks=len(np.unique(block[use[groups]])))
    return rows


def decision(metrics,boot):
    table = pd.DataFrame(metrics)
    ci = pd.DataFrame(boot)
    decision_rows = []
    for (protocol,fold),g in table.groupby(["protocol","fold"]):
        if fold!="pooled" and protocol!="LOCO":
            continue
        b = ci[(ci.protocol==protocol)&(ci.fold==fold)&(ci.metric=="mae")]
        for arm in ["B3_L2","B3_Poisson"]:
            passed = []
            item = dict(protocol=protocol,fold=fold,arm=arm)
            for t in ["P_yr","M_yr","Net_yr"]:
                candidates = g[(g.target==t)&(g.estimand=="native")&
                               g.arm.isin(["B0","B1","B1_RidgeCV","B2"])]
                ref = candidates.loc[candidates.mae.idxmin(),"arm"]
                d = b[(b.target==t)&(b.arm==arm)&(b.reference==ref)].iloc[0]
                passed.append(bool(d.difference<=0 if t=="Net_yr" else d.upper95<0))
                item[t] = dict(reference=ref,mae_difference=float(d.difference),upper95=float(d.upper95),
                               pass_rule=passed[-1])
            item["pass_all"] = all(passed)
            decision_rows.append(item)
    return decision_rows


def cohort_a():
    cube = pd.read_parquet(CUBE)
    all_raw = pd.read_parquet(INTERVALS)
    raw = all_raw.loc[all_raw.in_cube].reset_index(drop=True)
    assert len(all_raw)==476326 and len(raw)==474221 and cube.shape==(122304,90)
    log("Matching GFB3 public interval IDs to opening inventory")
    ground = add_oracle(raw)
    window, inv, state, a, b, y, audit = global_features(cube,raw)
    forbidden = {"AGB1","AGB2","gez_name","dAGB_simple",*D,*AE}
    assert not set(window)&forbidden and not set(audit["stock_columns"])&forbidden
    groups = raw.groupby(["cell_id","t2_yr"],sort=True,observed=True)
    panel = groups.agg(n_plots=("PlotID_public","nunique"),CONTINENT=("CONTINENT","first"),
                       lat=("lat05","first"),lon=("lon05","first"))
    assert groups.CONTINENT.nunique().max()==1
    panel = panel[panel.n_plots>=10].copy()
    gid = panel.index.get_indexer(pd.MultiIndex.from_frame(raw[["cell_id","t2_yr"]]))
    keep = gid>=0
    panel = panel.reset_index()
    panel["block"] = grid_id(panel.lat,panel.lon,2)
    x = window.iloc[inv[keep]].groupby(gid[keep],sort=True).mean()
    ground_panel = ground.loc[keep].groupby(gid[keep],sort=True).mean().to_numpy()
    truth = mean_groups(y[keep],gid[keep],len(panel))
    audit.update(valid_intervals=len(all_raw),cube_intervals=len(raw),cube_cells=cube.cell_id.nunique(),
                 cell_years=len(panel),represented_intervals=int(keep.sum()),blocks=panel.block.nunique(),
                 matched_oracle_rows=len(ground),oracle_extra_columns=list(ground),
                 oracle_missing_counts={c:int(v) for c,v in ground.isna().sum().items() if v},
                 continent_landscapes={str(c):int(n) for c,n in panel.CONTINENT.value_counts().items()})
    met,lc,bt,zero = landscape_protocols(raw,panel,x,ground_panel,truth,gid,state,a,b,audit)
    log("Cohort A paired AlphaEarth ablation")
    ae = alpha_ablation(cube,panel,x,truth,audit)
    ladder = scale_ladder(raw,window,inv,ground.to_numpy(),y,state,a,b)
    audit["decision_tests"] = decision(met+lc,bt)
    gates = [g for g in audit["decision_tests"] if g["arm"]=="B3_L2" and g["fold"]=="pooled"
             and g["protocol"] in ("spatial_2deg","double_holdout","LOCO")]
    audit["stage0_primary_decision"] = "GO" if all(g["pass_all"] for g in gates) else "NO-GO"
    audit["pooled_spatial_metrics"] = [r for r in met if r["protocol"]=="spatial_2deg" and r["fold"]=="pooled"
                                       and r["estimand"]=="native"]
    audit["spatial_zero_net_turnover"] = [r for r in zero if r["protocol"]=="spatial_2deg" and r["target"]=="Turnover_yr"]
    audit["alphaearth"]["paired_metrics"] = ae
    return {"cohortA_spatiotemporal_5arm_metrics":met,"cohortA_loco_continent_metrics":lc,
            "cohortA_block_bootstrap_diffs":bt,"cohortA_zero_net_turnover_test":zero,
            "cohortA_alphaearth_ablation":ae,"cohortA_cross_scale_convergence":ladder},audit


def neon_inputs(series, oof):
    features = []
    endpoints = [[],[]]
    teachers = [[],[]]
    complete = []
    sentinel = [c for c in oof if c.startswith(("t1_S1_","t1_S2_"))]
    annual = ["treecover2000","loss","gpp","npp","evi_mean","evi_min","ndvi_mean",*ERA]
    groups = {p:g.set_index("year").sort_index() for p,g in series.groupby("plotID")}
    for _,r in oof.iterrows():
        s = groups[r.plotID]
        t1,t2 = int(r.t1_survey_year),int(r.t2_survey_year)
        assert len(s)==11 and s.index.min()==2014 and s.index.max()==2024
        assert (s.siteID==r.siteID).all() and np.allclose(s.plot_lat,r.plot_lat) and np.allclose(s.plot_lon,r.plot_lon)
        assert (s.t1_survey_year==t1).all() and (s.t2_survey_year==t2).all() and t2-t1==r.dt_years
        interval = s.loc[t1+1:t2]
        climate_ref = s.loc[2014:min(t1,2016)]
        f = dict(latitude=r.plot_lat,longitude=r.plot_lon,dY=t2-t1)
        for col in annual:
            f[col+"_t1"] = s.at[t1,col]
            f[col+"_mean"] = interval[col].mean()
            f[col+"_trend"] = (s.at[t2,col]-s.at[t1,col])/(t2-t1)
        f["exact_30m_Hansen_loss_in_interval"] = (interval.loss_exact.max()
                       if interval.loss_exact.notna().all() else np.nan)
        f["100m_Hansen_loss_rate"] = interval.loss_100m.sum(min_count=len(interval))/(t2-t1)
        f["ERA5_vpd_max_anom"] = interval.vpd_max_kpa.max()-climate_ref.vpd_max_kpa.mean()
        f["ERA5_sw_min_anom"] = interval.sw_min.min()-climate_ref.sw_min.mean()
        f["GPP_anom"] = interval.gpp.mean()-climate_ref.gpp.mean()
        f["EVI_drop"] = s.at[t1,"evi_mean"]-interval.evi_mean.min()
        z = s.loc[max(2017,t1):t2,AE].to_numpy(float)
        valid = len(z)>=2 and np.isfinite(z).all()
        complete.append(bool(valid and t1>=2017))
        vals = [np.nan]*4
        if valid:
            jumps = np.linalg.norm(np.diff(z,axis=0),axis=1)
            vals = [jumps.max(),jumps.sum(),np.linalg.norm(z[-1]-z[0]),
                    1-(z[-1]@z[0])/(np.linalg.norm(z[0])*np.linalg.norm(z[-1]))]
        f["observed_AE_years"] = len(z) if valid else 0
        f["full_AE_window"] = complete[-1]
        for col,value in zip(["max_annual_AE_L2_jump","total_AE_path_len","endpoint_AE_L2","AE_cosine_drift"],vals):
            f[col] = value if complete[-1] else np.nan
            f["observed_suffix_"+col] = value
        features.append(f)
        for idx,yr in enumerate([t1,t2]):
            # The opening Sentinel composite ends in t1_ae_year. The closing
            # composite ends a year AFTER t2_ae_year and is never read.
            sen = r[sentinel].to_numpy(float) if r.t1_ae_year<=yr else np.full(len(sentinel),np.nan)
            endpoints[idx].append(np.r_[s.loc[yr,annual+AE].to_numpy(float),sen,
                                         r.plot_lat,r.plot_lon])
            # Use only the ALS acquisition paired to this endpoint, as-of its
            # census. A missing measurement stays missing for the teacher.
            tag = "t1_" if idx==0 else "t2_"
            pair = r[[tag+"H_ALS_mean",tag+"canopy_cover_2m"]].to_numpy(float)
            teachers[idx].append(pair if r[tag+"chm_year"]<=yr else [np.nan,np.nan])
    return (pd.DataFrame(features),[np.array(v) for v in endpoints],
            [np.array(v) for v in teachers],np.array(complete),annual+AE+sentinel+["latitude","longitude"])


def neon_stocks(x, als, stock, tr, te):
    # Distill ALS structure into satellite-only endpoint estimates, then add a
    # train-site satellite residual model to the log-stock allometry.
    train = np.vstack([v[tr] for v in x])
    test = np.vstack([v[te] for v in x])
    heights = np.vstack([v[tr] for v in als])
    observed = np.isfinite(heights).all(axis=1)
    test_heights = np.vstack([v[te] for v in als])
    y = np.concatenate([v[tr] for v in stock])
    assert (y>0).all() and observed.sum()>4
    def struct(v):
        return np.log(np.maximum(v,[.1,.05]))
    structure = struct(heights[observed])
    log_y = np.log(y)
    allometry = Ridge(alpha=1.).fit(structure,log_y[observed])
    residual = log_y[observed]-allometry.predict(structure)
    density = fit_tree(train[observed],residual,small=True)
    offset = density.predict(test)
    estimated = np.column_stack([fit_tree(train[observed],col,small=True).predict(test)
                                 for col in structure.T])
    smear = np.exp(residual-density.predict(train[observed])).mean()
    student = np.exp(allometry.predict(estimated)+offset)*smear
    bb = fit_tree(train,y,small=True).predict(test)
    # Pure ALS oracle only on actually observed, timely endpoint pairs.
    oracle = np.full(len(test),np.nan)
    live = np.isfinite(test_heights).all(axis=1)
    oracle[live] = np.exp(allometry.predict(struct(test_heights[live])))*np.exp(residual).mean()
    # A separately labeled all-plot hybrid substitutes student structure where
    # a survey has no timely ALS. No held-out inventory enters either prediction.
    hybrid = estimated.copy()
    hybrid[live] = struct(test_heights[live])
    hybrid = np.exp(allometry.predict(hybrid)+offset)*smear
    return {arm:np.diff(np.column_stack(np.split(v,2)),axis=1).ravel()
            for arm,v in [("B1_distilled_causal_refit",student),("B1_AE64_S1_S2_causal_refit",bb),
                          ("ALS_1m_causal_observed_pairs",oracle),("ALS_with_distilled_fill",hybrid)]}


def neon_hurdle(x, delta, dt, tr, te):
    event = delta[tr]<-15
    assert event.any() and (~event).any()
    clf = HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=5,min_samples_leaf=12,
                 learning_rate=.05,l2_regularization=4,early_stopping=False,random_state=SEED)
    prob = clf.fit(x[tr],event).predict_proba(x[te])[:,1]
    severity = fit_tree(x[tr][event],-delta[tr][event]/dt[tr][event],small=True).predict(x[te])
    growth = fit_tree(x[tr][~event],delta[tr][~event]/dt[tr][~event],small=True).predict(x[te])
    # Non-event changes include mild losses. Only net remeasurements exist in NEON.
    return ((1-prob)*growth - prob*np.maximum(0,severity))*dt[te],prob


def cohort_b():
    log("Cohort B NEON LOSO-27")
    series = pd.read_parquet(TRAJ)
    oof = pd.read_csv(NEON).sort_values("plotID").reset_index(drop=True)
    assert len(oof)==418 and oof.plotID.is_unique and oof.siteID.nunique()==27 and len(series)==4598
    frame,x,als,full,stock_names = neon_inputs(series,oof)
    mat = frame.to_numpy(float)
    dt,delta = oof.dt_years.to_numpy(),oof.dAGB_true_Mgha.to_numpy()
    stock = [oof.t1_AGB_true_Mgha.to_numpy(),oof.t2_AGB_true_Mgha.to_numpy()]
    assert np.max(np.abs(stock[1]-stock[0]-delta))<.003
    sites = oof.siteID.to_numpy()
    pred = {}
    probs = np.full(len(oof),np.nan)
    for tr,te in LeaveOneGroupOut().split(mat,groups=sites):
        assert not np.intersect1d(sites[tr],sites[te]).size
        fitted = neon_stocks(x,als,stock,tr,te)
        fitted["B2_trajectory"] = fit_tree(mat[tr],delta[tr]/dt[tr],small=True).predict(mat[te])*dt[te]
        fitted["B3_hurdle"],probs[te] = neon_hurdle(mat,delta,dt,tr,te)
        for arm,v in fitted.items():
            pred.setdefault(arm,np.full(len(oof),np.nan))[te] = v
    complete_als = np.isfinite(pred["ALS_1m_causal_observed_pairs"])
    rows = []
    for label,mask in [("all_available",np.ones(len(oof),bool)),("common_timely_ALS_pairs",complete_als)]:
        for arm,estimate in pred.items():
            if label=="all_available" and arm=="ALS_1m_causal_observed_pairs":
                continue
            assert np.isfinite(estimate[mask]).all()
            table = pd.DataFrame(dict(site=sites,truth_total=delta,pred_total=estimate,
                        truth_rate=delta/dt,pred_rate=estimate/dt,
                        risk=probs if arm=="B3_hurdle" else -estimate)).loc[mask]
            for level,g in [("plot",table),("site",table.groupby("site").mean(numeric_only=True))]:
                disturbed = g.truth_total < -15
                auc = roc_auc_score(disturbed,g.risk) if disturbed.nunique()==2 else np.nan
                for unit in ["total","rate"]:
                    rows.append(dict(arm=arm,protocol="LOSO_27",support=label,level=level,
                            target="interval_dAGB" if unit=="total" else "Net_yr",
                            n_plots=len(table),n_sites=table.site.nunique(),n_disturbed=int(disturbed.sum()),
                            disturbance_auroc=auc,**scores(g["truth_"+unit],g["pred_"+unit])))
    # List archived comparators explicitly, without scoring future-dated inputs.
    for arm in ["dAGB_Phase4_Distilled_StationaryRho","dAGB_M3_AE64_S2S1_BlackBox","dAGB_Oracle_ALS"]:
        rows.append(dict(arm=arm,protocol="archived_LOSO",support="archived_date_audit",n=0,
                         n_plots=len(oof),n_sites=27,status="ineligible: closing Sentinel window extends through t2+1"))
    audit = dict(plots=len(oof),sites=oof.siteID.nunique(),annual_rows=len(series),
                all_plot_net_results=[r for r in rows if r.get("support")=="all_available" and r.get("target")=="Net_yr"],
                full_embedding_intervals=int(full.sum()),timely_ALS_pairs=int(complete_als.sum()),
                timely_ALS_sites=int(oof.loc[complete_als,"siteID"].nunique()),
                t1_AE_after_survey=int((oof.t1_ae_year>oof.t1_survey_year).sum()),
                t2_sentinel_window_after_survey=int((np.minimum(2024,oof.t2_ae_year+1)>oof.t2_survey_year).sum()),
                trajectory_features=list(frame),stock_features=stock_names,
                anomaly_reference="2014-2016 exact-plot archive, capped at opening survey",
                disturbance="total interval dAGB < -15 Mg/ha; site outcome thresholds the mean total change",
                ground_truth="Net only. Event severity and non-event growth are conditional net rates.",
                archive="Phase 4 builder uses closing S1/S2 through t2_ae_year+1 and forward AE fallback. StationaryRho and ALS use both endpoint densities for the opening stock. Published OOF predictions are ineligible.",
                refits="Local LOSO analogues. Single-year archived AE from the new cube, annual satellite/climate and latest eligible opening Sentinel composite. No later composite is used. Distilled model uses ALS only at training sites. Full-support ALS hybrid fills unavailable ALS endpoints with satellite structure.")
    return rows,audit


def annual_loyo(features, years, response):
    # Linear ridge with fixed alpha, appropriate for 19 annual changes. Build
    # the linear prediction operator once; every permutation uses exactly the
    # same fold-local preprocessing and refits the supervised coefficients.
    n = len(years)
    operator = np.zeros((n,n))
    for i,yr in enumerate(years):
        # A neighboring delta uses the same observed stock endpoint. Purge both.
        train = np.flatnonzero(np.abs(years-yr)>1)
        pipe = make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=10.))
        pipe.fit(features[train],np.eye(len(train)))
        operator[i,train] = pipe.predict(features[[i]])[0]
    pred = operator@response
    r = pearsonr(response,pred).statistic
    # Exact enumeration of circular phase shifts; a stationarity-based
    # sensitivity test. The nominal Pearson p treats paired years as independent.
    ref = []
    for offset in range(n):
        shifted = np.roll(response,offset)
        ref.append(pearsonr(shifted,operator@shifted).statistic)
    return pred,float(np.mean(np.abs(ref)>=abs(r)-1e-12))


def cohort_c():
    log("Cohort C La Selva exact census intervals and annual LOYO")
    climate = pd.read_csv(CLIMATE).set_index("year").sort_index()
    biomass = pd.read_csv(LAS,usecols=["plot","year","agb_Mg_ha"]).query("1999 <= year <= 2018")
    stocks = biomass.pivot(index="year",columns="plot",values="agb_Mg_ha").sort_index()
    assert stocks.shape==(20,18) and stocks.notna().all().all() and stocks.index.equals(climate.index)
    rows = []
    counts = {}
    models = {}
    climate_features = ["tmean_C","tmax_C","vpd_max_kpa","sw_min","precip_mm","rad_mj","ElNino2016"]
    for horizon in [1,3,5,8]:
        intervals = (stocks-stocks.shift(horizon)).dropna()/horizon
        station = intervals.mean(axis=1)
        counts[horizon] = dict(station_intervals=len(station),plot_intervals=intervals.size)
        features = []
        for yr,values in intervals.iterrows():
            t1 = int(yr-horizon)
            window = climate.loc[t1+1:yr]
            assert len(window)==horizon and t1 in stocks.index
            cov = window[["tmean_C","precip_mm","rad_mj","gpp","evi_mean"]].mean().to_dict()
            cov.update(tmax_C=window.tmax_C.max(),vpd_max_kpa=window.vpd_max_kpa.max(),
                       sw_min=window.sw_min.min(),ElNino2016=int(t1<2016<=yr))
            features.append(cov)
            info = dict(horizon=horizon,t1=t1,t2=yr)
            rows.append(dict(record_type="observed_interval",level="station",observed_rate=values.mean(),
                             n_plots=18,**info,**cov))
            rows.extend(dict(record_type="observed_interval",level="plot",plot=plot,
                             observed_rate=rate,**info) for plot,rate in values.items())
        if horizon!=1:
            continue
        x = pd.DataFrame(features)
        obs = station.to_numpy()
        for label,cols in [("ERA5_event",climate_features),
                           ("ERA5_event_MODIS",climate_features+["gpp","evi_mean"])]:
            p,p_shift = annual_loyo(x[cols].to_numpy(),station.index.to_numpy(),obs)
            info = dict(model=label,horizon=1,protocol="purged_leave_one_end_year_out")
            result = scores(obs,p)
            rows.append(dict(record_type="metrics",level="station",circular_shift_p=p_shift,
                             **info,**result))
            rows.append(dict(record_type="metrics",level="plot",**info,
                             **scores(intervals.to_numpy().ravel(),np.repeat(p,18))))
            for yr,actual,estimate in zip(station.index,obs,p):
                rows.append(dict(record_type="held_out_prediction",level="station",t2=yr,t1=yr-1,
                                 observed_rate=actual,predicted_rate=estimate,**info))
            models[label] = {**result,"circular_shift_p":p_shift,"columns":cols}
    return rows,dict(years=[1999,2018],plots=18,intervals=counts,annual_station_metrics=models,
           model="Fixed ridge alpha=10; training-fold median imputation and standardization. Disjoint census endpoints. Plot predictions broadcast station prediction; independent unit is year.",
           inference="Pearson two-sided p is nominal for correlated cross-validated years; circular-shift p enumerates all 19 rotations with model refitting assuming stationarity. Annual 2016 indicator is a single event and cannot establish attribution.")


def plain(value):
    if isinstance(value,dict):
        return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [plain(v) for v in value]
    if isinstance(value,np.generic):
        return plain(value.item())
    if isinstance(value,float) and not np.isfinite(value):
        return None
    return value


def main():
    paths = [CUBE,INTERVALS,TRAJ,CLIMATE,RAW,NEON,LAS]
    def signatures():
        return {p.name:(p.stat().st_size,p.stat().st_mtime_ns) for p in paths}
    before = signatures()
    # Fail early on a read ACL, before any expensive cross-validation.
    for p in paths:
        with p.open("rb") as stream:
            assert stream.read(1)
    tables,a = cohort_a()
    tables["cohortB_neon418_trajectory_metrics"],b = cohort_b()
    tables["cohortC_laselva_20yr_climate_metrics"],c = cohort_c()
    assert before==signatures() and len(tables)==8 and all(tables.values())
    OUT.mkdir(exist_ok=True)
    audit = dict(stage="Stage 0 5-arm annual live aboveground dry-biomass flux benchmark",
           units="Mg dry AGB ha^-1 yr^-1 (stocks and interval totals: Mg dry AGB ha^-1). No carbon fraction applied.",
           cost=dict(paid_CU=0.00,earth_engine_requests=0,cloud_jobs=0,compute="local CPU"),
           seed=SEED,software=dict(sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__,
                                  scipy=scipy.__version__),
           inputs_size_mtime_ns=before,cohortA=a,cohortB=b,cohortC=c,
           methods=dict(support="Unweighted cell x census end-year means over >=10 unique public interval IDs. Constituent rates use exact dY, not the ratio of mean stocks. Plot-unit counts are public interval keys. Permanent-plot IDs are unavailable.",
             time="Opening state through floor(t1). Interval windows floor(t1)<year<=t2. Year-end retrospective support; exact within-year survey dates unavailable. Elapsed fractional survey years are kept in rates.",
             anomalies="Interval mean minus local 2001..min(t2,2016) mean; full 2001-2016 reference for all forward test cases. Opening climatology stops at min(floor(t1),2016). Missing spectral/climate observations use available-year means, never interpolated from future dates.",
             fire="Extractor requires positive burn or 12 valid QA months for a negative. Archived nonmissing global values are all one. Requested zero-on-land convention is implemented as a detection proxy with observed-coverage features. Its magnitude cannot be interpreted as independently validated area burned.",
             B0="Training-only mean P and M in fixed opening-temperature, precipitation and tree-cover strata; hierarchical sparse-bin fallback (minimum five training examples).",
             B1="Stack opening/closing field stocks in training only. Repeated satellite cell-years are frequency weighted. Primary HGB; independent RidgeCV stock check with fold-local imputation/scaling. Difference held-out endpoint predictions by each exact duration before averaging. Stock skill reported at both supports.",
             B2="Direct HGB trained on net only. B1/B2 have no identified gross quantities. Auxiliary minimum-turnover projections P=max(net,0), M=max(-net,0) are distinguished in CSVs and excluded from gross decision gates.",
             B3="Historical extra-trees teachers learn joint gain/loss using outer-training satellite features only. Earlier eras supply soft targets (25%) blended with direct component observations (75%); use direct labels alone with <100 prior examples. Era starts 2006/2011/2017/2021/2022. Students are separate HGB gain/loss regressors, nonnegative at prediction. Primary L2, sensitivity Poisson deviance for M. Net=P-M; turnover=P+M.",
             B4="Ground-inventory upper-bound comparator with opening AGB, 13 opening diameter classes and GEZ added to the B3 L2 predictors; no closing inventory features. Its score is empirical, not a mathematical ceiling.",
             evaluation="Spatial and LOCO folds are retrospective by design. Forward test shares geography; double holdout excludes its test blocks and all training intervals ending after 2016. LOCO also purges any shared border blocks.",
             bootstrap="Uniform sampling of whole held-out 2-degree blocks with replacement, 1000 paired draws. Each landscape has unit weight. Delta=B3 error minus reference error. Conditional intervals keep fitted models fixed. Pooled LOCO weights landscapes; continent results also supplied.",
             decision="Primary B3_L2. P and M each require upper 95% bound of paired MAE delta <0 against strongest native-component satellite baseline (B0). Net MAE <= best of B0/B1/HGB or RidgeCV/B2. Require all gates in pooled spatial, double and LOCO tests; per-continent and forward gates also reported. Applies only to Stage 0 comparators.",
             scale="Same fixed 50000-interval training sample partitioned by 2-degree blocks, with all 474221 in-cube intervals predicted out of block. Score 50000 at plot support and all eligible cells above the scale thresholds. Coarse means pool observed years. 0.1-degree and plot covariates retain 0.5-degree satellite support. Net-derived gross proxies aggregated from constituent intervals in ladder.",
             alpha="Both maps must already exist at t2 (>=2021). PCA16 fitted on concatenated date pairs from unique training cells only; sixteen scores and original 64-D L2 displacement enter the augmented temporal model.",
             limitations="Public GFB3 coordinates are coarsened. Interval keys cannot certify physical-plot identity across survey periods. Rates are interval averages, not observed annual allocations. Intrinsic mortality labels and net closure do not independently identify harvest histories."),
           output_rows={k:len(v) for k,v in tables.items()})
    for name,rows in tables.items():
        path = OUT/(name+".csv")
        pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8")
        # Check serialized schemas and row counts, including entirely ineligible arms.
        check = pd.read_csv(path,keep_default_na=False)
        assert len(check)==len(rows) and set(check)==set(pd.DataFrame(rows))
    audit["elapsed_seconds"] = round(time.perf_counter()-BEGIN,2)
    path = OUT/"STAGE0_FLUX_BENCHMARK_SUMMARY.json"
    path.write_text(json.dumps(plain(audit),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["output_rows"]==audit["output_rows"]
    log(f"Verified eight CSVs and JSON. Primary Stage 0 decision: {a['stage0_primary_decision']}")


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"), threadpool_limits(limits=3,user_api="openmp"):
        main()
