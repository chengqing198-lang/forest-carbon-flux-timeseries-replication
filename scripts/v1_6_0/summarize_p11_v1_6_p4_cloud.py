"""Summarize Paper 11 OOF predictions using matched 2-degree block bootstrap."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
import pandas as pd

from run_p11_v1_6_p4_cloud import (
    ARMS, PREDICTIONS, PROTOCOLS, REALMS, SCHEMES, output_directory, protocols,
    write_json, write_table,
)

ROOT = Path(__file__).resolve().parents[2]
SEED, DRAWS = 20261227, 1000
VARIANTS = ("native", "S1_fallback", "validation_only")
METRICS = ("mae", "rmse", "r2", "bias", "delta_mae", "s0_mae")
KEYS = ["cell_id", "t2_yr", "block_2deg", "r", "obs_p", "obs_m", "obs_net", "obs_turnover"]
FROZEN_P4 = "P4_FluxFusion_Equal"


@lru_cache(maxsize=256)
def weights(blocks):
    n = len(blocks)
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS).astype(float)


def evaluate(blocks, obs, pred, reference):
    ids, group = np.unique(blocks, return_inverse=True)
    e = pred - obs
    terms = [np.ones_like(obs), obs, obs*obs, abs(e), e*e, e, abs(reference - obs)]
    totals = np.stack([np.bincount(group, weights=term) for term in terms], axis=1)
    n, s, q, u, v, t, h = np.vstack((totals.sum(0), weights(tuple(ids)) @ totals)).T
    with np.errstate(invalid="ignore", divide="ignore"):
        var = q - s*s/n
        return dict(mae=u/n, rmse=np.sqrt(v/n), r2=1-v/np.where(var > 1e-12, var, np.nan),
                    bias=t/n, delta_mae=(u-h)/n, s0_mae=h/n)


def flatten(raw):
    result = {}
    for key, values in raw.items():
        valid = values[1:][np.isfinite(values[1:])]
        lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
        result.update({key: values[0], key + "_lo": lo, key + "_hi": hi})
    return result


def masked_evaluate(frame, column, mask):
    return evaluate(frame.block_2deg.to_numpy()[mask], frame.obs_net.to_numpy()[mask],
                    frame[column].to_numpy()[mask], frame.S0_net.to_numpy()[mask])


def domains(frame):
    r = frame.r.to_numpy()
    return [("covered", r < 7, True), ("OOD", r >= 7, False)] + [
        (name, r == i, i < 7) for i, name in enumerate(REALMS)
    ]


def metric_rows(arm, frames):
    overall, by_realm, decomposed = [], [], []
    first = next(iter(frames.values()))
    empty = {key + suffix: np.nan for key in METRICS for suffix in ("", "_lo", "_hi")}
    for domain, mask, covered in domains(first):
        for s, scheme in enumerate(SCHEMES):
            for variant in VARIANTS:
                applicable = (s == 0 or covered) and (variant == "native" or s == 3)
                column = "S3_fallback_net" if variant == "S1_fallback" else f"S{s}_net"
                valid = {}
                for protocol, frame in frames.items():
                    take = mask & np.isfinite(frame[column].to_numpy()) if applicable else np.zeros_like(mask)
                    if variant == "validation_only":
                        take &= ~frame.S3_fixed_no_val.to_numpy()
                    valid[protocol] = take
                    selected = frame.loc[take]
                    fallback_rows = int(selected.S3_net.isna().sum()) if variant == "S1_fallback" else 0
                    row = dict(arm=arm, scheme=scheme, variant=variant, realm=domain, protocol=protocol,
                               applicable=applicable, n=int(take.sum()), n_domain=int(mask.sum()),
                               cells=selected.cell_id.nunique(), blocks=selected.block_2deg.nunique(),
                               folds=selected.fold.nunique(), fallback_rows=fallback_rows,
                               **(flatten(masked_evaluate(frame, column, take)) if take.any() else empty))
                    if domain in ("covered", "OOD"):
                        overall.append(row)
                    elif applicable:
                        by_realm.append(row)
                two, control, buffer = PROTOCOLS
                if not applicable or control not in frames or buffer not in frames:
                    continue
                common = valid[control] & valid[buffer]
                intersect = common & valid.get(two, np.zeros_like(common))
                row = dict(arm=arm, scheme=scheme, variant=variant, realm=domain,
                           n=int(common.sum()), n_domain=int(mask.sum()),
                           blocks=first.block_2deg[common].nunique(), n_2deg_common=int(intersect.sum()),
                           blocks_2deg_common=first.block_2deg[intersect].nunique())
                if common.any():
                    ctrl = masked_evaluate(frames[control], column, common)
                    buf = masked_evaluate(frames[buffer], column, common)
                    row.update(flatten(dict(
                        mae_size_control=ctrl["mae"], mae_buffer500km=buf["mae"],
                        r2_size_control=ctrl["r2"], r2_buffer500km=buf["r2"],
                        delta_mae_autocorr=buf["mae"] - ctrl["mae"],
                        delta_r2_autocorr=ctrl["r2"] - buf["r2"],
                    )))
                if intersect.any():
                    baseline = masked_evaluate(frames[two], column, intersect)
                    row.update(flatten(dict(mae_2deg_common=baseline["mae"], r2_2deg_common=baseline["r2"])))
                decomposed.append(row)
    return overall, by_realm, decomposed


def cell_metrics(arm, protocol, frame):
    keys = ["cell_id", "r", "realm", "lat", "lon", "block_2deg", "tmean_C", "fold"]
    sub = frame[keys + ["obs_net"]].copy()
    sub["n"] = 1
    ref = (frame.S0_net - frame.obs_net).abs()
    for col in PREDICTIONS + (("S4_joint",) if arm == "P4" else ()):
        error = frame[f"{col}_net"] - frame.obs_net
        sub[f"{col}_mae"] = error.abs()
        sub[f"{col}_bias"] = error
        sub[f"{col}_delta_mae"] = error.abs() - ref
        sub[f"{col}_n"] = error.notna().astype(int)
    agg = {col: "sum" if col == "n" or col.endswith("_n") else "mean" for col in sub if col not in keys}
    return sub.groupby(keys, dropna=False, as_index=False).agg(agg).assign(arm=arm, protocol=protocol)


def parity(directory, frames, receipts):
    rows = []
    for protocol, frame in frames.items():
        path = directory / f"v1_4_0_oof_{protocol}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as frozen:
            order = frozen["panel_index"]
            assert np.array_equal(np.sort(order), np.arange(len(frame)))
            fresh = frame.iloc[order]
            for column in ("cell_id", "t2_yr", "block_2deg"):
                np.testing.assert_array_equal(fresh[column], frozen[column])
            np.testing.assert_array_equal(fresh["fold"], frozen["fold_id"])
            labels = ("p", "m", "net", "turnover")
            obs = fresh[[f"obs_{label}" for label in labels]].to_numpy()
            np.testing.assert_array_equal(obs, frozen["truth"])
            current = fresh[[f"S0_{label}" for label in labels]].to_numpy()
            previous = frozen[FROZEN_P4]
            assert current.shape == previous.shape and np.isfinite(previous).all()
            for name, mask in (("all", np.ones(len(fresh), bool)),
                               ("covered", fresh.r.to_numpy() < 7),
                               ("OOD", fresh.r.to_numpy() >= 7)):
                a, b, y = current[mask], previous[mask], obs[mask, 2]
                fresh_mae, frozen_mae = abs(a[:, 2] - y).mean(), abs(b[:, 2] - y).mean()
                rows.append(dict(
                    protocol=protocol, domain=name, n=int(mask.sum()),
                    fresh_smoke=receipts[protocol]["config"]["smoke"], frozen_smoke=bool(frozen["smoke"]),
                    exact_prediction_match=np.array_equal(a, b),
                    max_abs_pred_drift=dict(zip(labels, abs(a-b).max(axis=0))),
                    fresh_net_mae=fresh_mae, frozen_net_mae=frozen_mae,
                    delta_net_mae=fresh_mae - frozen_mae,
                ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", "--input-dir", dest="out_dir", type=Path, default=ROOT / "results/v1_6_0",
                        help="Training output directory, defaulting to the archived predictions.")
    parser.add_argument("--summary-dir", type=Path, required=True,
                        help="Separate directory for recomputed summaries.")
    parser.add_argument("--all-arms", action="store_true",
                        help="Include base arms when their prediction files are supplied.")
    parser.add_argument("--v140-dir", type=Path, default=ROOT / "results/v1_4_0", help="Directory containing frozen v1_4_0_oof_*.npz files.")
    parser.add_argument("--protocols", type=protocols, default=PROTOCOLS)
    args = parser.parse_args()
    source = args.out_dir.resolve()
    out = output_directory(args.summary_dir, source, args.v140_dir)
    arms = ARMS if args.all_arms else ("P4",)
    receipts = {
        p: json.loads((source / f"protocol_receipt_{p}.json").read_text(encoding="utf-8"))
        for p in args.protocols
    }
    # Device fingerprints may differ across workers. The analytical inputs must match.
    hashes = [receipt["provenance"]["sha256"] for receipt in receipts.values()]
    assert all(item == hashes[0] for item in hashes)
    assert len({r["config"]["smoke"] for r in receipts.values()}) == 1

    overall, by_realm, decomposition, cells = [], [], [], []
    base, p4 = None, None
    for arm in arms:
        frames = {p: pd.read_parquet(source / f"oof_{arm}_{p}.parquet") for p in args.protocols}
        first = next(iter(frames.values()))
        if base is None:
            base = first[KEYS]
        for protocol, frame in frames.items():
            pd.testing.assert_frame_equal(frame[KEYS], base)
            cells.append(cell_metrics(arm, protocol, frame))
        if all(p in frames for p in PROTOCOLS[1:]):
            assert frames[PROTOCOLS[1]].fold.equals(frames[PROTOCOLS[2]].fold)
        a, b, c = metric_rows(arm, frames)
        overall.extend(a)
        by_realm.extend(b)
        decomposition.extend(c)
        if arm == "P4":
            p4 = frames

    support = pd.read_csv(source / "fold_support.csv")
    support = support[support.protocol.isin(args.protocols)]
    audit = None
    two = PROTOCOLS[0]
    if two in receipts and receipts[two]["label_flip_status"] == "passed":
        audit = json.loads((source / "label_flip_audit.json").read_text(encoding="utf-8"))
        assert audit["signature"] == receipts[two]["signature"]
        assert audit["max_abs_pred_drift"] <= 1e-5 and len(audit["records"]) == 25
    summary = dict(
        protocols=args.protocols, arms=arms, rows=len(base), cells=base.cell_id.nunique(),
        blocks=base.block_2deg.nunique(), covered_rows=int((base.r < 7).sum()),
        ood_rows=int((base.r >= 7).sum()),
        realms=first.groupby(["r", "realm"]).agg(rows=("cell_id", "size"), cells=("cell_id", "nunique"),
                                                 blocks=("block_2deg", "nunique")).reset_index().to_dict("records"),
        bootstrap=dict(seed=SEED, draws=DRAWS, unit="2-degree block",
                       ci="Paired percentile 2.5 and 97.5 on identical sampled blocks"),
        metrics="Row-weighted net flux. Bias is prediction minus observation. "
                "S3 native uses supported rows, S1_fallback fills unsupported covered rows, and "
                "validation_only excludes fixed-budget fits. Undefined CSV metrics are blank. "
                "Control and buffer comparisons share support. The 2-degree estimate uses the "
                "intersection of its support with that pair.",
        protocol_receipts=receipts, label_flip_audit=audit,
        s3_unsupported=support[support.unsupported_rows > 0].to_dict("records"),
        s3_fixed_no_validation=support[(support.status == "fixed_no_validation") &
                                       (support.n_test_realm > 0)].to_dict("records"),
        overall=overall, decomposition=[row for row in decomposition if row["realm"] == "covered"],
        v140_p4_s0_parity=parity(args.v140_dir, p4, receipts) if args.v140_dir else None,
    )
    write_table(out / "scheme_protocol_overall_p4.csv", pd.DataFrame(overall))
    write_table(out / "scheme_realm_metrics_p4.csv", pd.DataFrame(by_realm))
    decomposition_columns = ["arm", "scheme", "variant", "realm", "n", "n_domain",
                             "blocks", "n_2deg_common", "blocks_2deg_common"]
    write_table(out / "autocorrelation_decomposition_p4.csv",
                pd.DataFrame(decomposition) if decomposition else pd.DataFrame(columns=decomposition_columns))
    write_table(out / "per_cell_realm_nuance_p4.parquet", pd.concat(cells, ignore_index=True))
    write_json(out / "p4_cloud_summary.json", summary)
    print(f"Summarized {len(arms)} arms across {len(args.protocols)} protocols into {out}", flush=True)


if __name__ == "__main__":
    main()

