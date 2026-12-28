"""Train the Paper 11 five-scheme extension. Run with Python -B.

Supply the two derived input parquets in --data-dir. The checked-in
trainer and archived fold assignments are the defaults. For concurrent workers, give each a distinct protocol
and the same --out-dir. Use a persistent output directory to resume.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
FROZEN = "run_paper11_v1_4_0_unified_retrain"
CUBE = "gfb3_05deg_annual_cube_2001_2024.parquet"
INTERVALS = "gfb3_clean_intervals_2001_2024.parquet"
FOLDS = "fold_assignments.parquet"
PROTOCOLS = (
    "spatial_2deg_exact395", "spatial_5deg_size_control", "spatial_5deg_buffer500km",
)
SCHEMES = (
    "S0_Global_Pooled", "S1_Covered_Pooled", "S2_Realm_Conditioned",
    "S3_Realm_Stratified", "S4_Hierarchical_Prior_Resid",
)
REALMS = (
    "NA_East_Temperate", "EUR_Temperate", "NA_Boreal_Cold", "NA_West_Montane_Arid",
    "NA_Mesoamerica_Subtrop", "EUR_Boreal_Nordic", "EA_EastAsia_Monsoon",
    "IndoMalaya_Sparse", "AF_Sparse", "OC_Sparse", "SA_Sparse",
)
COUNTS = (9388, 3566, 1325, 1149, 975, 450, 314, 47, 28, 16, 6)
SEEDS = {
    "B3": (4816,), "P1": (4816, 4917, 5018),
    "P2": (4816, 5129, 5442), "P3": (4816, 5129, 5442),
}
ARMS = (*SEEDS, "P4")
PREDICTIONS = (
    "S0", "S1", "S2", "S3", "S4", "S3_fallback",
)


def protocols(value):
    parts = tuple(p.strip() for p in value.split(","))
    if not set(parts) <= set(PROTOCOLS) or len(parts) != len(set(parts)):
        raise argparse.ArgumentTypeError("Choose distinct protocols from " + ", ".join(PROTOCOLS))
    return parts


def output_directory(path, *read_only):
    path = path.resolve()
    for protected_path in read_only:
        if protected_path is not None and path.is_relative_to(protected_path.resolve()):
            raise SystemExit(f"Output path is inside a read-only input: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                     suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if hasattr(value, "item"):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def json_text(value):
    return json.dumps(clean_json(value), allow_nan=False, indent=2)


def write_json(path, value):
    with atomic(path) as temp:
        temp.write_text(json_text(value) + "\n", encoding="utf-8")


def write_table(path, frame):
    with atomic(path) as temp:
        writer = frame.to_parquet if path.suffix == ".parquet" else frame.to_csv
        writer(temp, index=False)


def sha(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_core(src, threads):
    sys.path.insert(0, str(src))
    if (src / ".deps").is_dir():
        sys.path.append(str(src / ".deps"))
    core = importlib.import_module(FROZEN)
    if Path(core.__file__).resolve() != (src / f"{FROZEN}.py").resolve():
        raise RuntimeError(f"Unexpected frozen trainer location: {core.__file__}")
    core.THREADS = threads
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(threads)
    return core


def assign_realms(frame, cube_path):
    """Exact masks and panel checks from the frozen realms.py."""
    f = frame.copy()
    cube = pd.read_parquet(cube_path, columns=["cell_id", "tmean_C"])
    f["tmean_C"] = f.cell_id.map(cube.groupby("cell_id").tmean_C.mean())
    a, x, y, t = f.CONTINENT, f.lon, f.lat, f.tmean_C
    n = (a == "NA") & (y >= 23.5)
    e = (a == "EA") & (x < 60)
    cold, nord = (y >= 47) | (t < 4), (y >= 56) | (t < 5)
    asian = (a == "EA") & (x >= 60)
    masks = np.array([
        n & ~cold & (x >= -100), e & ~nord, n & cold, n & ~cold & (x < -100),
        (a == "NA") & (y < 23.5), e & nord, asian & (y >= 23.5),
        asian & (y < 23.5), a == "AF", a == "OC", a == "SA",
    ])
    assert (masks.sum(0) == 1).all()
    f["r"] = masks.argmax(0)
    f["realm"] = np.array(REALMS)[f.r]
    assert f.groupby("cell_id").r.nunique().max() == 1
    assert tuple(np.bincount(f.r)) == COUNTS
    covered, ood = f[f.r < 7], f[f.r >= 7]
    assert [(len(g), g.cell_id.nunique(), g.block_2deg.nunique())
            for g in (f, covered, ood)] == [(17264, 2848, 395), (17167, 2793, 367), (97, 55, 32)]
    assert len(set(covered.block_2deg) - set(ood.block_2deg)) == 363
    return f


def fold_support(frame):
    from sklearn.neighbors import BallTree

    rows = []
    coords = np.radians(frame[["lat", "lon"]].to_numpy())
    realm = frame.r.to_numpy()
    assert frame["fold_id_" + PROTOCOLS[1]].equals(frame["fold_id_" + PROTOCOLS[2]])
    for protocol in PROTOCOLS:
        roles = frame[[f"role_{protocol}_{k}" for k in range(5)]].to_numpy()
        assert np.isin(roles, (0, 1, 2, 3)).all()
        assert ((roles == 3).sum(1) == 1).all()
        assert np.array_equal((roles == 3).argmax(1), frame["fold_id_" + protocol])
        for k, role in enumerate(roles.T):
            km = None
            if protocol == PROTOCOLS[2]:
                distance = BallTree(coords[role == 3], metric="haversine")
                km = distance.query(coords[(role == 1) | (role == 2)], k=1)[0].min() * v.RADIUS
                assert km >= 500
            for i, name in enumerate(REALMS[:7]):
                a, b, c = (int(((role == j) & (realm == i)).sum()) for j in (1, 2, 3))
                status = "ok"
                if a < 30:
                    status = "fold_infeasible_500km" if km is not None else "fold_infeasible_train"
                elif b == 0:
                    status = "fixed_no_validation"
                rows.append(dict(protocol=protocol, fold=k, realm=name, n_train_realm=a,
                                 n_val_realm=b, n_test_realm=c, status=status,
                                 unsupported_rows=c if a < 30 else 0,
                                 min_train_or_val_to_test_km=km))
    return pd.DataFrame(rows)


def fuse(pred):
    return (pred["P1"] + pred["P2"] + pred["P3"]) / 3.0


def fit_xgb(cfg, x, ytr, yva, arm, seed):
    xt, xv, *queries = x
    xgb = v.xgb
    rounds = cfg["max_rounds"] if len(yva) else (10 if cfg["smoke"] else 80)
    params = dict(tree_method="hist", device=cfg["xgb_device"], nthread=cfg["threads"],
                  max_bin=256, max_depth=6, min_child_weight=12.0, learning_rate=.045,
                  subsample=.80, colsample_bytree=.75, reg_lambda=4.0, reg_alpha=.5, seed=seed)

    def matrix(data, labels=None):
        return xgb.DMatrix(data, label=labels, nthread=cfg["threads"])

    query_mats = [matrix(q) for q in queries]
    limits = []

    def train(settings, train_set, val_set=None, **kwargs):
        model = xgb.train(
            {**params, **settings}, train_set, num_boost_round=rounds,
            evals=[(val_set, "val")] if len(yva) else [],
            early_stopping_rounds=35 if len(yva) else None, verbose_eval=False, **kwargs,
        )
        best = int(model.best_iteration) + 1 if len(yva) else rounds
        limits.append(best)
        return np.concatenate([model.predict(q, iteration_range=(0, best)) for q in query_mats])

    if arm == "B3":
        outputs = []
        for j, objective in enumerate(("reg:tweedie", "count:poisson")):
            settings = dict(objective=objective, eval_metric="mae")
            if j == 0:
                settings["tweedie_variance_power"] = v.LOSS["tweedie_p"]
            val = matrix(xv, yva[:, j]) if len(yva) else None
            outputs.append(train(settings, matrix(xt, ytr[:, j]), val))
        return np.column_stack(outputs).astype(float), dict(best_rounds=",".join(map(str, limits)))

    init = np.log(np.maximum(ytr[:, :2].mean(0), .25))

    def decode(margins):
        return np.exp(np.clip(margins.reshape(-1, 2) + init, -6., 4.5))

    def metric(margins, _):
        return "coupled_mae", v.score(decode(margins), yva)

    settings = dict(multi_strategy="multi_output_tree", num_target=2, base_score=0.,
                    disable_default_eval_metric=1)
    margins = train(
        settings, matrix(xt, ytr[:, :2]), matrix(xv) if len(yva) else None,
        obj=v.make_coupled_xgb_objective(init, ytr, **v.LOSS),
        custom_metric=metric if len(yva) else None,
    )
    return decode(margins), dict(best_rounds=limits[0])


def neural_inputs(data, rows, conditioned, device):
    tab, seq, static, indicators = data
    tr = rows[0]
    tab_scaler = v.FoldRobustScaler().fit(tab[tr])
    seq_scaler = v.FoldSequenceScaler().fit(seq[tr])
    static_scaler = v.FoldRobustScaler().fit(static[tr])
    parts = []
    for idx in rows:
        ctx = tab_scaler.transform(tab[idx])
        if conditioned:
            ctx = np.column_stack((ctx, indicators[idx]))
        arrays = (seq_scaler.transform(seq[idx]), static_scaler.transform(static[idx]), ctx)
        parts.append(tuple(torch.from_numpy(a).to(device) for a in arrays))
    return parts


def fit_neural(cfg, inputs, ytr, yva, arm, seed, stratified):
    device = cfg["device"]
    torch.manual_seed(seed)
    init = np.maximum(ytr[:, :2].mean(0), .25).tolist()
    train, val, *queries = inputs
    if arm == "P2":
        model = v.FluxResNetCoupled(train[-1].shape[1], *init)
        train, val, *queries = [(group[-1],) for group in inputs]
    else:
        model = v.FluxSeqNetCoupled(train[0].shape[2], train[1].shape[1], train[2].shape[1], *init)
    model.to(device)
    loss = v.CoupledFluxLoss(**v.LOSS)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.002, fused=device == "cuda")
    epochs = cfg["epochs"] if len(yva) else (2 if cfg["smoke"] else 25)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=.0015*.03)
    target = torch.from_numpy(ytr[:, :2].astype(np.float32)).to(device)
    batch = 512 if not stratified or len(ytr) >= 2048 else max(32, min(512, len(ytr) // 4))

    def amp():
        return torch.autocast(device_type=device, enabled=cfg["bf16"], dtype=torch.bfloat16)

    @torch.no_grad()
    def predict(tensors):
        model.eval()
        with amp():
            outputs = [
                torch.stack(model(*(x[j:j+1024] for x in tensors)), dim=1)
                for j in range(0, len(tensors[0]), 1024)
            ]
        return torch.cat(outputs).float().cpu().numpy().astype(float)

    best, state, wait, best_epoch = math.inf, None, 0, epochs
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(target), device=device).split(batch):
            opt.zero_grad(set_to_none=True)
            with amp():
                p, m = model(*(x[idx] for x in train))
            loss(p, m, target[idx]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        scheduler.step()
        if len(yva):
            score = v.score(predict(val), yva)
            assert math.isfinite(score)
            if score < best - 1e-5:
                best, wait, best_epoch = score, 0, epoch
                state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
            else:
                wait += 1
                if wait >= 12:
                    break
    if state is not None:
        model.load_state_dict(state)
    return np.concatenate([predict(q) for q in queries]), dict(
        epochs=epoch, best_epoch=best_epoch, batch_size=batch, bf16=cfg["bf16"],
    )


def hierarchy(prior, y, tr, va, te):
    shift = (np.log1p(y[tr, :2]) - np.log1p(prior[tr])).sum(0) / (len(tr) + 20.0)

    def adjusted(rows, alpha):
        if alpha == 0:
            return prior[rows]
        return np.expm1(np.log1p(prior[rows]) + alpha * shift).clip(min=0)

    def error(alpha):
        pred = adjusted(va, alpha)
        return np.abs((pred[:, 0] - pred[:, 1]) - y[va, 2]).mean()

    alpha = min((0., .25, .5, .75, 1.), key=error) if len(tr) and len(va) else 0.
    return adjusted(te, alpha), dict(alpha=alpha, shift_p=shift[0], shift_m=shift[1])


class Experiment:
    def __init__(self, frame, bundle, cfg):
        self.frame, self.cfg = frame, cfg
        self.y = bundle["truth"]
        self.realm = frame.r.to_numpy()
        self.covered = self.realm < 7
        tab = bundle["x_bio"].to_numpy(np.float32)
        assert tab.shape == (17264, 92)
        assert not {"lat05", "lon05"}.intersection(bundle["x_bio"].columns)
        indicators = (self.realm[:, None] == np.arange(7)).astype(np.float32)
        self.data = (tab, bundle["seq_tensor"], bundle["seq_static"], indicators)
        self.trees = (tab, np.column_stack((tab, indicators)))

    def rows(self, role, domain):
        tr, va, te = (np.flatnonzero((role == j) & domain) for j in (1, 2, 3))
        if self.cfg["smoke"]:
            # Even coverage of the frozen row ordering. Outer test is never capped.
            tr = tr[np.linspace(0, len(tr) - 1, 128, dtype=int)] if len(tr) > 128 else tr
            va = va[np.linspace(0, len(va) - 1, 32, dtype=int)] if len(va) > 32 else va
        return tr, va, te

    def fit_group(self, scheme, y, tr, va, queries, name):
        t = time.perf_counter()
        rows = (tr, va, *queries)
        conditioned = scheme == 2
        trees = [self.trees[conditioned][idx] for idx in rows]
        tensors = neural_inputs(self.data, rows, conditioned, self.cfg["device"])
        out, logs = {}, []
        for arm, seeds in SEEDS.items():
            preds = []
            for seed in seeds[:self.cfg["n_seeds"]]:
                if arm in ("B3", "P1"):
                    pred, fit = fit_xgb(self.cfg, trees, y[tr], y[va], arm, seed)
                else:
                    pred, fit = fit_neural(self.cfg, tensors, y[tr], y[va], arm, seed, scheme == 3)
                assert np.isfinite(pred).all() and (pred >= 0).all()
                preds.append(pred)
                logs.append(dict(realm=name, arm=arm, seed=seed, n_train=len(tr),
                                 n_val=len(va), n_predict=len(pred), **fit))
            out[arm] = np.mean(preds, axis=0)
        out["P4"] = fuse(out)
        for entry in logs:
            entry["group_seconds"] = time.perf_counter() - t
        return out, logs

    def predict(self, scheme, role, y, prior=None):
        out = {arm: np.full((len(role), 2), np.nan) for arm in ARMS}
        fixed = np.zeros(len(role), bool)
        logs = []
        if scheme < 3:
            domain = np.ones(len(role), bool) if scheme == 0 else self.covered
            tr, va, te = self.rows(role, domain)
            # Preserve frozen test batching, then predict both complete prior pools.
            queries = [te]
            if scheme == 1:
                queries.extend(np.flatnonzero(domain & (role == j)) for j in (1, 2))
            queries = [idx for idx in queries if len(idx)]
            preds, logs = self.fit_group(scheme, y, tr, va, queries, "all")
            for arm in ARMS:
                out[arm][np.concatenate(queries)] = preds[arm]
            return out, fixed, logs

        for i, name in enumerate(REALMS[:7]):
            tr, va, te = self.rows(role, self.realm == i)
            if not len(te):
                continue
            if scheme == 3:
                if len(tr) < 30:
                    continue
                fixed[te] = not len(va)
                preds, local = self.fit_group(scheme, y, tr, va, [te], name)
                for arm in ARMS:
                    out[arm][te] = preds[arm]
                logs.extend(local)
            else:
                for arm in ARMS:
                    key = "P4_joint" if arm == "P4" else arm
                    if key == "P4_joint" and key not in out:
                        out[key] = np.full((len(role), 2), np.nan)
                    out[key][te], fit = hierarchy(prior[arm], y, tr, va, te)
                    logs.append(dict(realm=name, arm=key, n_train=len(tr), n_val=len(va), **fit))
                out["P4"][te] = fuse({arm: out[arm][te] for arm in ("P1", "P2", "P3")})
        if scheme == 3:
            for arm in SEEDS:
                out[arm + "_fallback"] = np.where(np.isnan(out[arm]), prior[arm], out[arm])
            out["P4_fallback"] = fuse({arm: out[arm + "_fallback"] for arm in SEEDS})
            for arm in ARMS:
                out[arm + "_fallback"][role != 3] = np.nan
        return out, fixed, logs


def checkpoint(path, signature, compute):
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["signature"].item() != signature:
                raise RuntimeError(f"Incompatible checkpoint {path}. Use a fresh --out-dir.")
            pred = {key[5:]: saved[key] for key in saved.files if key.startswith("pred_")}
            return pred, saved["fixed"], json.loads(saved["records"].item())
    pred, fixed, records = compute()
    with atomic(path) as temp, temp.open("wb") as fp:
        np.savez_compressed(fp, signature=signature, fixed=fixed, records=json_text(records),
                            **{"pred_" + key: val for key, val in pred.items()})
    return pred, fixed, records


def audit_scheme(protocol, scheme, normal, flipped, test, fixed, flipped_fixed):
    assert np.array_equal(fixed, flipped_fixed)
    records = []
    for key, arr in normal.items():
        expected, actual = arr[test], flipped[key][test]
        assert np.array_equal(np.isnan(expected), np.isnan(actual)), (protocol, scheme, key)
        valid = np.isfinite(expected)
        drift = float(np.max(np.abs(expected[valid] - actual[valid]), initial=0.0))
        assert drift <= 1e-5, (protocol, scheme, key, drift)
        records.append(dict(arm=key.split("_")[0], prediction=key, fold=0, scheme=scheme,
                            flipped=len(test), evaluated=int(valid[:, 0].sum()),
                            max_abs_pred_drift=drift))
    return records


def run_protocol(exp, protocol, out, signature, provenance, skip_flip):
    start = time.perf_counter()
    logs, audits = [], []
    fixed = np.zeros(len(exp.y), bool)
    oof = {arm: {} for arm in ARMS}
    folder = out / "ckpt" / protocol
    for k in range(5):
        role = exp.frame[f"role_{protocol}_{k}"].to_numpy()
        test = np.flatnonzero(role == 3)
        audit = protocol == PROTOCOLS[0] and k == 0 and not skip_flip
        flip = exp.y.copy() if audit else None
        if audit:
            flip[test] = -flip[test] - 1000
        prior, flip_prior = None, None
        for s, name in enumerate(SCHEMES):
            path = folder / f"fold{k}_{name}.npz"
            resumed = path.exists()
            pred, flags, records = checkpoint(
                path, signature, lambda: exp.predict(s, role, exp.y, prior),
            )
            for key, val in pred.items():
                arm, _, variant = key.partition("_")
                col = f"S{s}" + ("_" + variant if variant else "")
                if col not in oof[arm]:
                    oof[arm][col] = np.full((len(exp.y), 2), np.nan)
                oof[arm][col][test] = val[test]
            fixed[test] |= flags[test]
            logs.extend(dict(protocol=protocol, fold=k, scheme=name, **entry) for entry in records)
            if audit:
                flip_pred, flip_flags, _ = checkpoint(
                    folder / "flip_audit" / path.name, signature,
                    lambda: exp.predict(s, role, flip, flip_prior),
                )
                audits.extend(audit_scheme(protocol, name, pred, flip_pred, test, flags, flip_flags))
                if s == 1:
                    flip_prior = flip_pred
            if s == 1:
                prior = pred
            print(f"{protocol} fold {k} {name} {'resumed' if resumed else 'done'}", flush=True)
        if exp.cfg["device"] == "cuda":
            torch.cuda.empty_cache()

    support = pd.read_csv(out / "fold_support.csv")
    unsupported = support[(support.protocol == protocol) & (support.unsupported_rows > 0)]
    native_gap = np.zeros(len(exp.y), bool)
    for row in unsupported.itertuples():
        native_gap |= (exp.frame["fold_id_" + protocol] == row.fold).to_numpy() & (
            exp.frame.realm == row.realm).to_numpy()
    for col in PREDICTIONS:
        assert np.array_equal(oof["P4"][col], fuse({arm: oof[arm][col] for arm in SEEDS}), equal_nan=True)

    mass = 0.0
    for arm in ARMS:
        frame = exp.frame[v.KEYS + ["tmean_C", "r", "realm"]].copy()
        frame["fold"] = exp.frame["fold_id_" + protocol]
        frame["S3_fixed_no_val"] = fixed
        for j, label in enumerate(("p", "m", "net", "turnover")):
            frame["obs_" + label] = exp.y[:, j]
        for col, values in oof[arm].items():
            valid = np.ones(len(frame), bool) if col == "S0" else exp.covered.copy()
            if col == "S3":
                valid &= ~native_gap
            assert np.isfinite(values[valid]).all() and (values[valid] >= 0).all()
            assert np.isnan(values[~valid]).all()
            p, m = values.T
            net, turnover = p - m, p + m
            residual = np.maximum(np.abs((turnover + net) / 2 - p),
                                  np.abs((turnover - net) / 2 - m))
            mass = max(mass, float(residual[valid].max(initial=0)))
            assert mass < 1e-12
            for label, arr in zip(("p", "m", "net", "turnover"), (p, m, net, turnover)):
                frame[f"{col}_{label}"] = arr
        write_table(out / f"oof_{arm}_{protocol}.parquet", frame)
    write_table(out / f"fit_log_{protocol}.csv", pd.DataFrame(logs))
    if protocol == PROTOCOLS[0] and not skip_flip:
        primary = [row for row in audits if row["prediction"] == row["arm"]]
        assert len(primary) == 25
        extras = [row for row in audits if row["prediction"] != row["arm"]]
        write_json(out / "label_flip_audit.json", dict(
            signature=signature, protocol=protocol, fold=0,
            transformation="All four test targets mapped to -y - 1000 before independent refits",
            max_abs_pred_drift=max((row["max_abs_pred_drift"] for row in audits), default=0.0), records=primary, additional_predictions=extras,
        ))
    write_json(out / f"protocol_receipt_{protocol}.json", dict(
        protocol=protocol, signature=signature, provenance=provenance, config=exp.cfg,
        rows=len(exp.y), covered_rows=int(exp.covered.sum()), native_s3_gap_rows=int(native_gap.sum()),
        max_mass_residual=mass, exact_p4=True,
        label_flip_status="passed" if audits else ("skipped" if protocol == PROTOCOLS[0] else "not_applicable"),
        seconds=time.perf_counter() - start,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    local_src = ROOT / "scripts/pipeline"
    parser.add_argument("--src-dir", type=Path, default=local_src)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--fold-assignments", type=Path, default=ROOT / "results/v1_4_0/fold_assignments.parquet",
                        help="Read-only fold assignments. Defaults to the archived panel.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--protocols", type=protocols, default=PROTOCOLS)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--require-bf16", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-flip-audit", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not __debug__:
        parser.error("Do not run with python -O")
    if args.smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)

    global v, np, pd, torch
    import torch
    gpu = not args.smoke and torch.cuda.is_available()
    if args.require_bf16 and not (
        gpu and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    ):
        parser.error("--require-bf16 needs CUDA with compute capability >= 8 and bf16 support")
    v = load_core(args.src_dir.resolve(), args.threads)
    np, pd = v.np, v.pd
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    cfg = v.hardware(args)
    cfg.update(max_rounds=15 if args.smoke else 460, max_bin=256,
               seeds={arm: seeds[:cfg["n_seeds"]] for arm, seeds in SEEDS.items()})
    fold_path = args.fold_assignments or args.data_dir / FOLDS
    out = output_directory(args.out_dir, args.data_dir)
    # The script and frozen trainer may sit beside an output directory in Colab.
    if out == args.src_dir.resolve():
        parser.error("--out-dir must differ from --src-dir")
    paths = dict(trainer=Path(__file__), core=Path(v.__file__), cube=args.data_dir / CUBE,
                 intervals=args.data_dir / INTERVALS, folds=fold_path)
    provenance = dict(sha256={key: sha(path) for key, path in paths.items()},
                      torch=str(torch.__version__), xgboost=v.xgb.__version__,
                      numpy=np.__version__, pandas=pd.__version__)
    signature = hashlib.sha256(json_text(dict(provenance=provenance, config=cfg)).encode()).hexdigest()
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=args.threads):
        frame = assign_realms(pd.read_parquet(fold_path), args.data_dir / CUBE)
        support = fold_support(frame)
        bundle = v.build_features_and_sequences(args.data_dir)
        pd.testing.assert_frame_equal(frame[v.KEYS], bundle["panel"][v.KEYS],
                                      check_dtype=False, check_exact=True)
        experiment = Experiment(frame, bundle, cfg)
        del bundle
        support_path = out / "fold_support.csv"
        if support_path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(support_path), support, check_dtype=False)
        else:
            write_table(support_path, support)
        for protocol in args.protocols:
            run_protocol(experiment, protocol, out, signature, provenance, args.skip_flip_audit)


if __name__ == "__main__":
    main()


