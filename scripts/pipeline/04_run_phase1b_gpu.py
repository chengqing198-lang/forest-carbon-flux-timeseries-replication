"""Phase 1b (Track A): Optimal lambda=0.25 Coupled Flux, Few-Shot Cross-Continent
Calibration Law, 24-Year TCN Physical Shock Lag Kernels, Full 474k Scale Ladder,
and Deployable 5-Fold Model Export for Track B External Validation.

Reuses Phase 1's exact zero-leakage feature/sequence builder and cached Stage 2
P2/P3 checkpoints where applicable, runs in ~10-12 min on Colab L4 (~0.45 CU),
and exports compact deployable P1+P2+P3 models for Track B zero-shot evaluation
on external FLUXNET / AmeriFlux / TERN / tropical forest cohorts.

Usage:
  Local CPU smoke test (0 CU, <=45s):
    python -B run_phase1b_gpu.py --data-dir ../data --p1-ckpt-dir ../phase1_coupled_flux_prototype/smoke_ckpts \
                                 --out-dir ./smoke_out_1b --smoke
  Colab L4 GPU full run:
    python -B run_phase1b_gpu.py --data-dir /content/local_data \
                                 --p1-ckpt-dir /content/drive/MyDrive/paper11_carbon_flux_phase1_gpu/results/checkpoints \
                                 --out-dir /content/drive/MyDrive/paper11_carbon_flux_phase1_gpu/results_phase1b
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import r2_score, roc_auc_score
import torch

warnings.filterwarnings("ignore", category=UserWarning)

START_TIME = time.perf_counter()
SEED = 4816
Y_NAMES = ["P_yr", "M_yr", "Net_yr", "Turnover_yr"]


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - START_TIME:6.1f}s] {msg}", flush=True)


def load_p1_module(script_path: Path):
    spec = importlib.util.spec_from_file_location("p1_flux", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Part A1 helper: Train & return deployable fold models (P1_XGB + P2 + P3)
# ---------------------------------------------------------------------------
def train_single_xgb_models(
    p1, x_tr, y_tr, x_va, y_va, x_te, xgb_device, strategy,
    lambda_net=0.25, lambda_turn=0.10, n_seeds=3, max_rounds=460, patience=35,
):
    """Returns (val_targets, test_targets, list_of_saved_artifacts)."""
    if not p1.HAS_XGB or strategy == "unavailable":
        va, te = p1.fit_predict_coupled_xgb(
            x_tr, y_tr, x_va, y_va, x_te, xgb_device, strategy,
            lambda_net=lambda_net, lambda_turn=lambda_turn, n_seeds=n_seeds,
            max_rounds=max_rounds, patience=patience,
        )
        return va, te, []

    xgb = p1.xgb
    init_eta = np.log(np.maximum(y_tr[:, :2].mean(axis=0), 0.25)).astype(np.float64)
    obj = p1.make_coupled_xgb_objective(
        init_eta=init_eta, w_p=1.0, w_m=1.0, tweedie_p=1.25,
        lambda_net=lambda_net, lambda_turn=lambda_turn,
    )

    def eval_coupled_score(predt, dmat):
        y_raw = dmat.get_label().reshape(-1, 2)
        eta = np.clip(predt.reshape(-1, 2) + init_eta[None, :], -6.0, 4.5)
        p_h, m_h = np.exp(eta[:, 0]), np.exp(eta[:, 1])
        return "coupled_mae", float(
            np.mean(np.abs((p_h - m_h) - (y_raw[:, 0] - y_raw[:, 1])))
            + 0.5 * np.mean(np.abs(p_h - y_raw[:, 0]))
            + 0.5 * np.mean(np.abs(m_h - y_raw[:, 1]))
        )

    dtr = xgb.DMatrix(x_tr, label=y_tr[:, :2].astype(np.float32))
    dva = xgb.DMatrix(x_va, label=y_va[:, :2].astype(np.float32))
    dte = xgb.DMatrix(x_te)

    va_preds, te_preds, saved = [], [], []
    for s in range(n_seeds):
        params = dict(
            tree_method="hist", device=xgb_device, multi_strategy=strategy,
            max_depth=6, min_child_weight=12.0, learning_rate=0.045,
            subsample=0.80, colsample_bytree=0.75, reg_lambda=4.0, reg_alpha=0.5,
            seed=SEED + 101 * s, disable_default_eval_metric=1,
        )
        bst = xgb.train(
            params, dtr, num_boost_round=max_rounds, obj=obj,
            custom_metric=eval_coupled_score, evals=[(dva, "val")],
            early_stopping_rounds=patience, verbose_eval=False,
        )
        best_it = max(1, (bst.best_iteration + 1) if hasattr(bst, "best_iteration") else max_rounds)
        eta_va = np.clip(bst.predict(dva, iteration_range=(0, best_it)).reshape(-1, 2) + init_eta[None, :], -6.0, 4.5)
        eta_te = np.clip(bst.predict(dte, iteration_range=(0, best_it)).reshape(-1, 2) + init_eta[None, :], -6.0, 4.5)
        va_preds.append(p1.make_targets(np.exp(eta_va[:, 0]), np.exp(eta_va[:, 1])))
        te_preds.append(p1.make_targets(np.exp(eta_te[:, 0]), np.exp(eta_te[:, 1])))
        saved.append(dict(raw_bytes=bytes(bst.save_raw(raw_format="ubj")), best_it=int(best_it), init_eta=init_eta.tolist()))

    va_m = np.mean(va_preds, axis=0)
    te_m = np.mean(te_preds, axis=0)
    return p1.make_targets(va_m[:, 0], va_m[:, 1]), p1.make_targets(te_m[:, 0], te_m[:, 1]), saved


def train_and_return_torch_models(
    p1, model_kind, inputs_tr, y_tr, inputs_va, y_va, inputs_te, rt,
    lambda_net=1.0, lambda_turn=0.20, n_seeds=3, epochs=65, batch_size=512, lr=1.5e-3, patience=12,
):
    device = torch.device(rt["device"])
    amp_enabled = rt["amp_enabled"]
    amp_dtype = torch.bfloat16 if rt["amp_dtype_name"] == "bfloat16" else torch.float32

    tr_tensors = [torch.from_numpy(a) for a in inputs_tr] + [torch.from_numpy(y_tr[:, :2].astype(np.float32))]
    va_tensors = [torch.from_numpy(a) for a in inputs_va]
    te_tensors = [torch.from_numpy(a) for a in inputs_te]
    tr_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*tr_tensors), batch_size=batch_size, shuffle=True)

    init_p = float(np.maximum(y_tr[:, 0].mean(), 0.25))
    init_m = float(np.maximum(y_tr[:, 1].mean(), 0.25))
    criterion = p1.CoupledFluxLoss(lambda_net=lambda_net, lambda_turn=lambda_turn)

    def predict_batch(net, tensors):
        net.eval()
        ps, ms = [], []
        with torch.no_grad():
            for start in range(0, len(tensors[0]), 2048):
                batch = [t[start : start + 2048].to(device, non_blocking=True) for t in tensors]
                with torch.amp.autocast(device_type=rt["device"], dtype=amp_dtype, enabled=amp_enabled):
                    p_h, m_h = net(*batch)
                ps.append(p_h.float().cpu().numpy())
                ms.append(m_h.float().cpu().numpy())
        return p1.make_targets(np.concatenate(ps), np.concatenate(ms))

    va_ens, te_ens, state_dicts = [], [], []
    for s in range(n_seeds):
        p1.set_seed(SEED + 313 * s)
        if model_kind == "resnet":
            net = p1.FluxResNetCoupled(inputs_tr[0].shape[1], init_p, init_m).to(device)
        else:
            net = p1.FluxSeqNetCoupled(
                seq_channels=inputs_tr[0].shape[2],
                static_dim=inputs_tr[1].shape[1],
                tab_dim=inputs_tr[2].shape[1],
                init_p=init_p, init_m=init_m,
            ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)
        best_score, best_state, wait = float("inf"), None, 0
        for _ in range(epochs):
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
            va_p = predict_batch(net, va_tensors)
            vs = (
                float(np.mean(np.abs(va_p[:, 2] - y_va[:, 2])))
                + 0.5 * float(np.mean(np.abs(va_p[:, 0] - y_va[:, 0])))
                + 0.5 * float(np.mean(np.abs(va_p[:, 1] - y_va[:, 1])))
            )
            if vs < best_score - 1e-5:
                best_score = vs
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
        state_dicts.append(best_state if best_state is not None else {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})

    va_m = np.mean(va_ens, axis=0)
    te_m = np.mean(te_ens, axis=0)
    return (
        p1.make_targets(va_m[:, 0], va_m[:, 1]),
        p1.make_targets(te_m[:, 0], te_m[:, 1]),
        dict(init_p=init_p, init_m=init_m, state_dicts=state_dicts),
    )


# ---------------------------------------------------------------------------
# Part A2: Few-Shot Cross-Continent Regional Calibration Law (Block-Disjoint!)
# ---------------------------------------------------------------------------
def apply_calibrator(method: str, pred_cal: np.ndarray, truth_cal: np.ndarray, pred_eval: np.ndarray) -> np.ndarray:
    """Fits regional calibration on k calibration landscapes and applies to unseen blocks.
    Strictly preserves P>=0, M>=0, Net = P - M."""
    p_c, m_c = np.maximum(pred_cal[:, 0], 1e-3), np.maximum(pred_cal[:, 1], 1e-3)
    tp_c, tm_c = np.maximum(truth_cal[:, 0], 0.0), np.maximum(truth_cal[:, 1], 0.0)
    p_e, m_e = np.maximum(pred_eval[:, 0], 1e-3), np.maximum(pred_eval[:, 1], 1e-3)
    k = len(pred_cal)

    if method == "uncalibrated" or k == 0:
        return np.column_stack([p_e, m_e, p_e - m_e, p_e + m_e])

    if method == "local_mean_null":
        mp, mm = float(np.mean(tp_c)), float(np.mean(tm_c))
        p_out = np.full_like(p_e, mp)
        m_out = np.full_like(m_e, mm)
        return np.column_stack([p_out, m_out, p_out - m_out, p_out + m_out])

    if method == "multiplicative_eb":
        # Empirical Bayes shrinkage ratio toward 1.0 (prior strength tau=2 samples)
        tau = 2.0
        ap = float((tp_c.sum() + tau * p_c.mean()) / (p_c.sum() + tau * p_c.mean()))
        am = float((tm_c.sum() + tau * m_c.mean()) / (m_c.sum() + tau * m_c.mean()))
        ap, am = np.clip(ap, 0.25, 4.0), np.clip(am, 0.25, 4.0)
        p_out, m_out = p_e * ap, m_e * am
        return np.column_stack([p_out, m_out, p_out - m_out, p_out + m_out])

    if method == "additive_eb":
        shrink = k / (k + 3.0)
        dp = shrink * float(np.mean(tp_c - p_c))
        dm = shrink * float(np.mean(tm_c - m_c))
        p_out = np.maximum(0.0, p_e + dp)
        m_out = np.maximum(0.0, m_e + dm)
        return np.column_stack([p_out, m_out, p_out - m_out, p_out + m_out])

    if method == "log_affine_ridge":
        # log(y + 0.2) = a + b * log(y_hat + 0.2), ridge-shrunk toward (a=0, b=1)
        out_cols = []
        for y_c, yh_c, yh_e in [(tp_c, p_c, p_e), (tm_c, m_c, m_e)]:
            x = np.log(yh_c + 0.2)
            y = np.log(y_c + 0.2)
            # Ridge penalty lambda_a=2.0 toward 0, lambda_b=6.0 toward 1
            def obj(ab):
                a, b = ab
                resid = (a + b * x) - y
                return float(np.sum(resid ** 2) + 2.0 * (a ** 2) + 6.0 * ((b - 1.0) ** 2))
            res = minimize(obj, x0=[0.0, 1.0], method="BFGS")
            a, b = res.x if res.success else (0.0, 1.0)
            b = float(np.clip(b, 0.25, 2.0))
            a = float(np.clip(a, -1.5, 1.5))
            pred = np.maximum(0.0, np.exp(np.clip(a + b * np.log(yh_e + 0.2), -5.0, 4.5)) - 0.2)
            out_cols.append(pred)
        p_out, m_out = out_cols
        return np.column_stack([p_out, m_out, p_out - m_out, p_out + m_out])

    raise ValueError(method)


def run_few_shot_loco_calibration(
    p1, panel: pd.DataFrame, truth: np.ndarray, loco_preds: Dict[str, np.ndarray],
    n_draws: int = 50, smoke: bool = False,
) -> List[dict]:
    blocks = panel.block.to_numpy()
    conts = panel.CONTINENT.to_numpy()
    rows = []
    rng = np.random.default_rng(SEED + 777)

    # Evaluate on continents with >= 5 distinct 2-degree blocks (NA, EA, plus AF/OC where feasible)
    cal_arms = [a for a in ["B3_Poisson_Stage0", "P1_Coupled_XGB_lam025", "P2_FluxResNet_CoordFree",
                            "P3_FluxSeqNet_CoordFree", "P4_Fusion_Lam025_Equal"] if a in loco_preds]
    methods = ["uncalibrated", "local_mean_null", "multiplicative_eb", "additive_eb", "log_affine_ridge"]

    for cont in (["NA", "EA"] if smoke else ["NA", "EA", "AF", "OC"]):
        idx = np.flatnonzero(conts == cont)
        if len(idx) < 12:
            continue
        c_blocks = np.unique(blocks[idx])
        if len(c_blocks) < 4:
            continue

        # Define calibration block budgets (sample whole 2-degree blocks to guarantee 0 spatial leakage!)
        if len(c_blocks) >= 80:
            k_list = [0, 3, 5, 10, 25, 50] if not smoke else [0, 5, 25]
        elif len(c_blocks) >= 25:
            k_list = [0, 3, 5, 10, 20] if not smoke else [0, 5]
        else:
            k_list = [0, 2, 4]

        for k_blk in k_list:
            draws_here = 1 if k_blk == 0 else (10 if smoke else n_draws)
            # Collect per-draw metrics across strictly disjoint held-out blocks
            acc: Dict[Tuple[str, str], List[dict]] = {}
            for _ in range(draws_here):
                if k_blk == 0:
                    cal_idx = np.array([], dtype=int)
                    eval_idx = idx
                else:
                    chosen_b = rng.choice(c_blocks, size=k_blk, replace=False)
                    is_cal = np.isin(blocks[idx], chosen_b)
                    cal_idx = idx[is_cal]
                    eval_idx = idx[~is_cal]
                    if len(eval_idx) < 5 or len(cal_idx) == 0:
                        continue
                    assert not np.intersect1d(blocks[cal_idx], blocks[eval_idx]).size

                t_cal = truth[cal_idx] if len(cal_idx) > 0 else np.empty((0, 4))
                t_eval = truth[eval_idx]
                zn_sel = np.abs(t_eval[:, 2]) <= 1.0
                turn_zn = t_eval[zn_sel, 3]
                has_zn = len(turn_zn) >= 12
                if has_zn:
                    lo, hi = np.quantile(turn_zn, [1.0 / 3.0, 2.0 / 3.0])
                    ext = (turn_zn <= lo) | (turn_zn >= hi)
                    lbl = turn_zn[ext] >= hi
                    has_zn = (lo < hi) and (len(np.unique(lbl)) == 2)

                for arm in cal_arms:
                    pr_cal = loco_preds[arm][cal_idx] if len(cal_idx) > 0 else np.empty((0, 4))
                    pr_eval = loco_preds[arm][eval_idx]
                    for m in methods:
                        if m == "local_mean_null" and (k_blk == 0 or arm != cal_arms[0]):
                            continue
                        if m != "uncalibrated" and k_blk == 0:
                            continue
                        cal_pred = apply_calibrator(m, pr_cal, t_cal, pr_eval)
                        auc = float(roc_auc_score(lbl, cal_pred[zn_sel, 3][ext])) if has_zn else np.nan
                        key = ("B0_Local_Mean" if m == "local_mean_null" else arm, m)
                        acc.setdefault(key, []).append(dict(
                            n_cal_landscapes=len(cal_idx),
                            n_eval_landscapes=len(eval_idx),
                            net_mae=float(np.mean(np.abs(cal_pred[:, 2] - t_eval[:, 2]))),
                            net_r2=float(r2_score(t_eval[:, 2], cal_pred[:, 2])),
                            p_mae=float(np.mean(np.abs(cal_pred[:, 0] - t_eval[:, 0]))),
                            p_r2=float(r2_score(t_eval[:, 0], cal_pred[:, 0])),
                            m_mae=float(np.mean(np.abs(cal_pred[:, 1] - t_eval[:, 1]))),
                            m_r2=float(r2_score(t_eval[:, 1], cal_pred[:, 1])),
                            zn_auroc=auc,
                        ))

            for (arm_name, m), draw_list in acc.items():
                df_d = pd.DataFrame(draw_list)
                rows.append(dict(
                    continent=cont,
                    k_cal_blocks=int(k_blk),
                    mean_cal_landscapes=float(df_d["n_cal_landscapes"].mean()),
                    mean_eval_landscapes=float(df_d["n_eval_landscapes"].mean()),
                    arm=arm_name,
                    calibrator=m,
                    n_draws=int(len(df_d)),
                    net_mae_mean=float(df_d["net_mae"].mean()),
                    net_mae_sd=float(df_d["net_mae"].std(ddof=0)),
                    net_r2_mean=float(df_d["net_r2"].mean()),
                    net_r2_q10=float(df_d["net_r2"].quantile(0.10)),
                    net_r2_q90=float(df_d["net_r2"].quantile(0.90)),
                    p_mae_mean=float(df_d["p_mae"].mean()),
                    p_r2_mean=float(df_d["p_r2"].mean()),
                    m_mae_mean=float(df_d["m_mae"].mean()),
                    m_r2_mean=float(df_d["m_r2"].mean()),
                    zn_auroc_mean=float(df_d["zn_auroc"].mean()) if df_d["zn_auroc"].notna().any() else np.nan,
                ))
    return rows


# ---------------------------------------------------------------------------
# Part A3: 24-Year Causal TCN Physical Attention & 1-SD Shock Lag Kernels
# ---------------------------------------------------------------------------
def run_tcn_lag_kernel_analysis(
    p1, fold_seq_artifacts: List[dict], seq_tensor: np.ndarray, seq_static: np.ndarray,
    x_bio_np: np.ndarray, panel: pd.DataFrame, rt: dict, smoke: bool = False,
) -> Tuple[List[dict], List[dict]]:
    """Extracts out-of-fold temporal attention weights and controlled +1 SD
    single-year shock impulse responses across lags 0..9 yr before t2."""
    device = torch.device(rt["device"])
    amp_enabled = rt["amp_enabled"]
    amp_dtype = torch.bfloat16 if rt["amp_dtype_name"] == "bfloat16" else torch.float32

    # Cube sequence channel indices:
    # 0:gpp, 1:npp, 2:vcf, 3:evi_mean, 4:evi_min, 5:ndvi_mean,
    # 6:tmean_C, 7:tmax_C, 8:precip_mm, 9:sw_mean, 10:sw_min, 11:vpd_mean_kpa,
    # 12:vpd_max_kpa, 13:rad_mj, 14:loss, 15:fire, 16:fire_qa,
    # 17:tmean_anom, 18:vpd_max_anom, 19:gpp_anom, 20:valid_mask
    shock_specs = {
        "hot_drought_pulse": [(12, +1.0), (18, +1.0), (10, -1.0)],   # +1 SD VPD_max & anom, -1 SD SW_min
        "canopy_loss_pulse": [(14, +1.0)],                            # +1 SD Hansen annual loss
        "wildfire_pulse": [(15, +1.0)],                               # +1 SD MODIS burned area
        "gpp_productivity_pulse": [(0, +1.0), (19, +1.0)],           # +1 SD MODIS GPP & anom
    }

    # Climate zone stratification (purely from observed pre-t1 climate)
    clim_t = panel["clim_tmean_C"].to_numpy()
    zone = np.where(clim_t < 5.0, "Boreal_Cold", np.where(clim_t < 15.0, "Temperate", "Subtropical_Tropical"))

    attn_accum_q1 = np.zeros((len(panel), p1.SEQ_LEN), dtype=np.float64)
    attn_accum_q2 = np.zeros((len(panel), p1.SEQ_LEN), dtype=np.float64)
    covered = np.zeros(len(panel), dtype=bool)

    lags = [0, 1] if smoke else list(range(0, 10))  # lag=0 is closing year t2 (pos=15), lag=9 is t2-9 (pos=6)
    shock_resp = {
        (sh, lag): np.full((len(panel), 3), np.nan, dtype=np.float64)  # dP, dM, dNet
        for sh in shock_specs for lag in lags
    }

    for art in fold_seq_artifacts:
        te = art["te_idx"][:256] if smoke else art["te_idx"]
        sq_te = art["sq_scaler"].transform(seq_tensor[te])
        st_te = art["st_scaler"].transform(seq_static[te])
        tb_te = art["tab_scaler"].transform(x_bio_np[te])

        # Load seed models on GPU
        models = []
        for sd in art["seq_model"]["state_dicts"]:
            net = p1.FluxSeqNetCoupled(
                seq_channels=sq_te.shape[2], static_dim=st_te.shape[1], tab_dim=tb_te.shape[1],
                init_p=art["seq_model"]["init_p"], init_m=art["seq_model"]["init_m"],
            ).to(device)
            net.load_state_dict(sd)
            net.eval()
            models.append(net)

        def eval_seq(sq_arr, want_attn=False):
            n = len(sq_arr)
            p_all, m_all = np.zeros(n, np.float64), np.zeros(n, np.float64)
            aq1 = np.zeros((n, p1.SEQ_LEN), np.float64) if want_attn else None
            aq2 = np.zeros((n, p1.SEQ_LEN), np.float64) if want_attn else None
            with torch.no_grad():
                for start in range(0, n, 2048):
                    end = min(n, start + 2048)
                    tsq = torch.from_numpy(sq_arr[start:end]).to(device)
                    tst = torch.from_numpy(st_te[start:end]).to(device)
                    ttb = torch.from_numpy(tb_te[start:end]).to(device)
                    for net in models:
                        with torch.amp.autocast(device_type=rt["device"], dtype=amp_dtype, enabled=amp_enabled):
                            if want_attn:
                                valid_mask = tsq[:, :, 20] > 0.5
                                h = net.tcn(net.in_conv(tsq.transpose(1, 2))).transpose(1, 2)
                                logits = net.attn_score(h).masked_fill((~valid_mask).unsqueeze(-1), -1e4)
                                aw = torch.softmax(logits, dim=1)
                                aq1[start:end] += aw[:, :, 0].float().cpu().numpy() / len(models)
                                aq2[start:end] += aw[:, :, 1].float().cpu().numpy() / len(models)
                            ph, mh = net(tsq, tst, ttb)
                        p_all[start:end] += ph.float().cpu().numpy() / len(models)
                        m_all[start:end] += mh.float().cpu().numpy() / len(models)
            return p_all, m_all, aq1, aq2

        base_p, base_m, aq1, aq2 = eval_seq(sq_te, want_attn=True)
        attn_accum_q1[te] = aq1
        attn_accum_q2[te] = aq2
        covered[te] = True

        # Controlled +1 SD single-year physical shock impulse responses
        valid_steps = sq_te[:, :, 20] > 0.5
        for sh_name, ch_deltas in shock_specs.items():
            for lag in lags:
                pos = p1.SEQ_LEN - 1 - lag
                sq_pert = sq_te.copy()
                v_here = valid_steps[:, pos]
                for ch, delta in ch_deltas:
                    sq_pert[v_here, pos, ch] = np.clip(sq_pert[v_here, pos, ch] + delta, -8.0, 8.0)
                pp, pm, _, _ = eval_seq(sq_pert, want_attn=False)
                dp = np.where(v_here, pp - base_p, np.nan)
                dm = np.where(v_here, pm - base_m, np.nan)
                dnet = np.where(v_here, (pp - pm) - (base_p - base_m), np.nan)
                shock_resp[(sh_name, lag)][te, 0] = dp
                shock_resp[(sh_name, lag)][te, 1] = dm
                shock_resp[(sh_name, lag)][te, 2] = dnet

    if not smoke:
        assert covered.all()

    # Summarize attention weights by lag & zone
    attn_rows = []
    valid_global = seq_tensor[:, :, 20] > 0.5
    in_iv_global = seq_tensor[:, :, 21]
    pre5_global = seq_tensor[:, :, 22]
    for zname in ["All", "Boreal_Cold", "Temperate", "Subtropical_Tropical"]:
        zmask = np.ones(len(panel), bool) if zname == "All" else (zone == zname)
        if zmask.sum() < 20:
            continue
        for lag in range(p1.SEQ_LEN):
            pos = p1.SEQ_LEN - 1 - lag
            m = zmask & valid_global[:, pos]
            if m.sum() < 10:
                continue
            attn_rows.append(dict(
                climate_zone=zname,
                lag_yr_before_t2=int(lag),
                n_valid=int(m.sum()),
                in_interval_frac_mean=float(in_iv_global[m, pos].mean()),
                pre_t1_5yr_frac_mean=float(pre5_global[m, pos].mean()),
                attn_q1_mean=float(attn_accum_q1[m, pos].mean()),
                attn_q2_mean=float(attn_accum_q2[m, pos].mean()),
                attn_total_mean=float(0.5 * (attn_accum_q1[m, pos].mean() + attn_accum_q2[m, pos].mean())),
            ))

    # Summarize shock lag kernels by shock, lag & zone
    shock_rows = []
    for sh_name in shock_specs:
        for zname in ["All", "Boreal_Cold", "Temperate", "Subtropical_Tropical"]:
            zmask = np.ones(len(panel), bool) if zname == "All" else (zone == zname)
            if zmask.sum() < 20:
                continue
            for lag in lags:
                arr = shock_resp[(sh_name, lag)][zmask]
                ok = np.isfinite(arr[:, 0])
                if ok.sum() < 10:
                    continue
                arr = arr[ok]
                shock_rows.append(dict(
                    shock=sh_name,
                    climate_zone=zname,
                    lag_yr_before_t2=int(lag),
                    n_valid=int(len(arr)),
                    delta_P_mean=float(arr[:, 0].mean()),
                    delta_P_se=float(arr[:, 0].std(ddof=1) / math.sqrt(len(arr))),
                    delta_M_mean=float(arr[:, 1].mean()),
                    delta_M_se=float(arr[:, 1].std(ddof=1) / math.sqrt(len(arr))),
                    delta_Net_mean=float(arr[:, 2].mean()),
                    delta_Net_se=float(arr[:, 2].std(ddof=1) / math.sqrt(len(arr))),
                    frac_M_positive=float((arr[:, 1] > 0).mean()),
                    frac_P_negative=float((arr[:, 0] < 0).mean()),
                ))
    return attn_rows, shock_rows


# ---------------------------------------------------------------------------
# Part A4: Full 474,221-Interval Scale Ladder (plot -> 0.1deg -> 0.5deg -> 1.0deg)
# ---------------------------------------------------------------------------
def run_full_scale_ladder(p1, bundle: dict, rt: dict, xgb_strat: str, smoke: bool = False) -> List[dict]:
    raw = bundle["raw"]
    df_bio_uniq = bundle["df_bio_uniq"]
    inv = bundle["inv"]
    y_iv = bundle["y_iv"]
    x_all = df_bio_uniq.to_numpy(np.float32)

    block = p1.grid_id(raw.LAT, raw.LON, 2.0)
    n_train_pool = 10000 if smoke else 50000
    chosen = np.sort(np.random.default_rng(SEED).choice(len(raw), n_train_pool, replace=False))
    sample = np.zeros(len(raw), bool)
    sample[chosen] = True

    n_splits = 2 if smoke else 5
    oof_p1 = np.full_like(y_iv, np.nan)
    for k, (tr, te) in enumerate(p1.spatial_splits(block, n_splits=n_splits)):
        tr_sub = tr[sample[tr]]
        assert not np.intersect1d(block[tr_sub], block[te]).size
        tr_in_rel, va_in_rel = p1.inner_block_split(block[tr_sub], val_frac=0.15, seed=SEED + k)
        tr_in, va_in = tr_sub[tr_in_rel], tr_sub[va_in_rel]
        _, te_pred, _ = train_single_xgb_models(
            p1,
            x_all[inv[tr_in]], y_iv[tr_in],
            x_all[inv[va_in]], y_iv[va_in],
            x_all[inv[te]],
            xgb_device=rt["xgb_device"], strategy=xgb_strat,
            lambda_net=0.25, lambda_turn=0.10,
            n_seeds=1 if smoke else 2,
            max_rounds=25 if smoke else 360,
            patience=25,
        )
        oof_p1[te] = te_pred
        log(f"  Scale ladder fold {k+1}/{n_splits} complete")

    assert np.isfinite(oof_p1).all()
    rows = []
    for k_idx, target in enumerate(Y_NAMES):
        rows.append(dict(
            arm="P1_Coupled_XGB_CoordFree_lam025", scale="plot", min_plots=1,
            target=target, n_intervals=int(sample.sum()), n_blocks=int(len(np.unique(block[sample]))),
            **p1.scores(y_iv[sample, k_idx], oof_p1[sample, k_idx]),
        ))
    for res, minimum in [(0.1, 10), (0.5, 20), (1.0, 40)]:
        keys = p1.grid_id(raw.LAT, raw.LON, res)
        _, groups, counts = np.unique(keys, return_inverse=True, return_counts=True)
        use = counts >= minimum
        t_agg = p1.mean_groups(y_iv, groups, len(counts))[use]
        p_agg = p1.mean_groups(oof_p1, groups, len(counts))[use]
        for k_idx, target in enumerate(Y_NAMES):
            rows.append(dict(
                arm="P1_Coupled_XGB_CoordFree_lam025", scale=f"{res:.1f}deg", min_plots=minimum,
                target=target, n_intervals=int(counts[use].sum()),
                n_blocks=int(len(np.unique(block[use[groups]]))),
                **p1.scores(t_agg[:, k_idx], p_agg[:, k_idx]),
            ))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--p1-script", type=Path, required=True)
    parser.add_argument("--p1-ckpt-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    p1 = load_p1_module(args.p1_script)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    deploy_dir = out_dir / "deployable_models"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    hb_path = out_dir / "HEARTBEAT_PHASE1B.json"

    rt = p1.detect_runtime(force_cpu=args.smoke)
    xgb_strat = p1.probe_xgb_strategy(rt["xgb_device"])
    log(f"Phase 1b Runtime: device={rt['device']} gpu={rt['gpu_name']} amp={rt['amp_dtype_name']} xgb={xgb_strat} smoke={args.smoke}")

    def heartbeat(stage: str, pct: float, extra=None):
        payload = dict(status="RUNNING", stage=stage, progress_pct=round(pct, 1),
                       elapsed_sec=round(time.perf_counter() - START_TIME, 1),
                       runtime=rt, xgb_strategy=xgb_strat, smoke=bool(args.smoke))
        if extra:
            payload.update(extra)
        p1.write_json_atomic(hb_path, payload)

    heartbeat("loading_data", 3.0)
    bundle = p1.build_features_and_sequences(args.data_dir, min_plots=10)
    panel = bundle["panel"]
    x_bio = bundle["x_bio"]
    x_s0 = bundle["x_s0"]
    truth = bundle["truth"]
    seq_tensor = bundle["seq_tensor"]
    seq_static = bundle["seq_static"]
    panel["clim_tmean_C"] = x_bio["clim_tmean_C"].to_numpy()
    block = panel.block.to_numpy()
    year = panel.t2_yr.to_numpy()
    x_bio_np = x_bio.to_numpy(np.float32)

    n_seeds = 1 if args.smoke else 3
    nn_epochs = 4 if args.smoke else 65
    xgb_rounds = 25 if args.smoke else 460
    boot_draws = 100 if args.smoke else 1000

    # ------------------------------------------------------------------
    # PART A1: Optimal lambda_net=0.25 across 4 protocols + Deployable 5-Fold Export
    # ------------------------------------------------------------------
    heartbeat("partA1_lam025_and_deployable_models", 10.0)
    log("Part A1: Training optimal lambda=0.25 P1 across 4 protocols & deployable spatial_2deg ensemble...")
    protocols = p1.build_protocols(panel, smoke=args.smoke)

    metrics_rows, boot_rows, zero_rows = [], [], []
    loco_preds_all: Dict[str, np.ndarray] = {}
    fold_seq_artifacts: List[dict] = []
    deploy_manifest = dict(
        feature_cols=list(x_bio.columns),
        seq_shape_tail=[p1.SEQ_LEN, int(seq_tensor.shape[2])],
        static_dim=int(seq_static.shape[1]),
        xgb_strategy=xgb_strat,
        lambda_net_xgb=0.25,
        folds=[],
    )

    for p_idx, (protocol, folds) in enumerate(protocols.items()):
        # Reuse Phase 1 cached predictions for B0/B2/B3/P2/P3 if available (except spatial_2deg where we ALSO export deployable P2+P3 models!)
        cached_npz = (args.p1_ckpt_dir / f"stage2_{protocol}.npz") if args.p1_ckpt_dir else None
        has_cache = cached_npz is not None and cached_npz.exists() and (protocol != "spatial_2deg")
        cached = np.load(cached_npz) if has_cache else None

        full_p1_025 = np.full_like(truth, np.nan)
        full_b0 = np.full_like(truth, np.nan)
        full_b2 = np.full_like(truth, np.nan)
        full_b3 = np.full_like(truth, np.nan)
        full_p2 = np.full_like(truth, np.nan)
        full_p3 = np.full_like(truth, np.nan)
        full_p4_opt = np.full_like(truth, np.nan)
        covered = np.zeros(len(panel), dtype=int)

        for f_idx, (fname, tr, te) in enumerate(folds):
            if protocol in ("spatial_2deg", "double_holdout", "LOCO"):
                tr = tr[~np.isin(block[tr], block[te])]
                assert not np.intersect1d(block[tr], block[te]).size
            if protocol in ("forward_2017", "double_holdout"):
                assert year[tr].max() <= 2016 and year[te].min() >= 2017

            tr_in_rel, va_in_rel = p1.inner_block_split(block[tr], val_frac=0.15, seed=SEED + f_idx)
            tr_in, va_in = tr[tr_in_rel], tr[va_in_rel]

            p1_va, p1_te, xgb_saved = train_single_xgb_models(
                p1, x_bio_np[tr_in], truth[tr_in], x_bio_np[va_in], truth[va_in], x_bio_np[te],
                xgb_device=rt["xgb_device"], strategy=xgb_strat,
                lambda_net=0.25, lambda_turn=0.10, n_seeds=n_seeds, max_rounds=xgb_rounds,
            )
            full_p1_025[te] = p1_te
            covered[te] += 1

            if protocol == "spatial_2deg" or not has_cache:
                ref_s0 = p1.run_stage0_refs(x_s0.iloc[tr], x_s0.iloc[te], truth[tr], year[tr])
                full_b0[te], full_b2[te], full_b3[te] = ref_s0["B0"], ref_s0["B2"], ref_s0["B3_Poisson"]

                tab_sc = p1.FoldRobustScaler().fit(x_bio_np[tr_in])
                st_sc = p1.FoldRobustScaler().fit(seq_static[tr_in])
                sq_sc = p1.FoldSequenceScaler(n_cont=20).fit(seq_tensor[tr_in])

                p2_va, p2_te, res_art = train_and_return_torch_models(
                    p1, "resnet",
                    (tab_sc.transform(x_bio_np[tr_in]),), truth[tr_in],
                    (tab_sc.transform(x_bio_np[va_in]),), truth[va_in],
                    (tab_sc.transform(x_bio_np[te]),), rt=rt,
                    lambda_net=1.0, lambda_turn=0.20, n_seeds=n_seeds, epochs=nn_epochs,
                )
                p3_va, p3_te, seq_art = train_and_return_torch_models(
                    p1, "seqnet",
                    (sq_sc.transform(seq_tensor[tr_in]), st_sc.transform(seq_static[tr_in]), tab_sc.transform(x_bio_np[tr_in])), truth[tr_in],
                    (sq_sc.transform(seq_tensor[va_in]), st_sc.transform(seq_static[va_in]), tab_sc.transform(x_bio_np[va_in])), truth[va_in],
                    (sq_sc.transform(seq_tensor[te]), st_sc.transform(seq_static[te]), tab_sc.transform(x_bio_np[te])), rt=rt,
                    lambda_net=1.0, lambda_turn=0.20, n_seeds=n_seeds, epochs=nn_epochs,
                )
                full_p2[te] = p2_te
                full_p3[te] = p3_te
                w_opt = p1.fit_simplex_fusion([p1_va, p2_va, p3_va], truth[va_in])
                full_p4_opt[te] = p1.make_targets(
                    w_opt[0] * p1_te[:, 0] + w_opt[1] * p2_te[:, 0] + w_opt[2] * p3_te[:, 0],
                    w_opt[0] * p1_te[:, 1] + w_opt[1] * p2_te[:, 1] + w_opt[2] * p3_te[:, 1],
                )
                if protocol == "spatial_2deg":
                    fold_seq_artifacts.append(dict(
                        fold=fname, te_idx=te, tab_scaler=tab_sc, st_scaler=st_sc,
                        sq_scaler=sq_sc, seq_model=seq_art,
                    ))
                    # Save compact deployable fold bundle for Track B zero-shot inference!
                    fold_file = deploy_dir / f"deploy_fold_{fname}.pt"
                    torch.save(dict(
                        fold=fname,
                        w_opt=w_opt.tolist(),
                        tab_med=tab_sc.med, tab_scale=tab_sc.scale,
                        st_med=st_sc.med, st_scale=st_sc.scale,
                        sq_mean=sq_sc.mean, sq_std=sq_sc.std,
                        xgb_models=xgb_saved,
                        resnet=res_art,
                        seqnet=seq_art,
                    ), fold_file)
                    deploy_manifest["folds"].append(dict(fold=fname, file=fold_file.name, w_opt=w_opt.tolist()))
            log(f"  Part A1 {protocol} fold={fname} done (cached_nn={has_cache})")

        take = covered.astype(bool)
        if has_cache:
            assert np.array_equal(take, cached["take"].astype(bool))
            b0_p, b2_p, b3_p = cached["B0"], cached["B2_Stage0"], cached["B3_Poisson_Stage0"]
            p2_p, p3_p = cached["P2_FluxResNet_CoordFree"], cached["P3_FluxSeqNet_CoordFree"]
            p1_p = full_p1_025[take]
            p4_eq = p1.make_targets((p1_p[:, 0] + p2_p[:, 0] + p3_p[:, 0]) / 3.0,
                                    (p1_p[:, 1] + p2_p[:, 1] + p3_p[:, 1]) / 3.0)
            pooled = dict(
                B0=b0_p, B2_Stage0=b2_p, B3_Poisson_Stage0=b3_p,
                P1_Coupled_XGB_lam025=p1_p,
                P2_FluxResNet_CoordFree=p2_p, P3_FluxSeqNet_CoordFree=p3_p,
                P4_Fusion_Lam025_Equal=p4_eq,
            )
        else:
            p1_p, p2_p, p3_p = full_p1_025[take], full_p2[take], full_p3[take]
            p4_eq = p1.make_targets((p1_p[:, 0] + p2_p[:, 0] + p3_p[:, 0]) / 3.0,
                                    (p1_p[:, 1] + p2_p[:, 1] + p3_p[:, 1]) / 3.0)
            pooled = dict(
                B0=full_b0[take], B2_Stage0=full_b2[take], B3_Poisson_Stage0=full_b3[take],
                P1_Coupled_XGB_lam025=p1_p,
                P2_FluxResNet_CoordFree=p2_p, P3_FluxSeqNet_CoordFree=p3_p,
                P4_Fusion_Lam025_Equal=p4_eq,
                P4_Fusion_Lam025_ValOpt=full_p4_opt[take],
            )

        if protocol == "LOCO":
            # Full-length aligned array for Part A2 calibration
            for arm, arr in pooled.items():
                full_arr = np.full_like(truth, np.nan)
                full_arr[take] = arr
                loco_preds_all[arm] = full_arr

        for arm, arr in pooled.items():
            for k, target in enumerate(Y_NAMES):
                metrics_rows.append(dict(
                    protocol=protocol, fold="pooled", arm=arm, target=target,
                    n_blocks=int(len(np.unique(block[take]))),
                    **p1.scores(truth[take, k], arr[:, k]),
                ))
        cands = [a for a in ["P1_Coupled_XGB_lam025", "P4_Fusion_Lam025_Equal", "P4_Fusion_Lam025_ValOpt"] if a in pooled]
        boot_rows.extend(p1.paired_block_bootstrap(
            pooled, truth[take], block[take], protocol, "pooled",
            candidates=cands, references=["B0", "B2_Stage0", "B3_Poisson_Stage0"], draws=boot_draws,
        ))
        zero_rows.extend(p1.zero_net_eval(pooled, truth[take], block[take], protocol, "pooled"))
        heartbeat(f"partA1_{protocol}_done", 15.0 + 40.0 * ((p_idx + 1) / len(protocols)))

    p1.write_json_atomic(deploy_dir / "DEPLOY_MANIFEST.json", deploy_manifest)

    # ------------------------------------------------------------------
    # PART A2: Few-Shot Cross-Continent Regional Calibration Law
    # ------------------------------------------------------------------
    heartbeat("partA2_few_shot_loco_calibration", 60.0)
    log("Part A2: Running block-disjoint few-shot cross-continent regional calibration law...")
    calib_rows = run_few_shot_loco_calibration(p1, panel, truth, loco_preds_all, n_draws=50, smoke=args.smoke)
    log(f"  Part A2 complete: {len(calib_rows)} calibration summary rows")

    # ------------------------------------------------------------------
    # PART A3: 24-Year Causal TCN Physical Lag Kernel & Attention Analysis
    # ------------------------------------------------------------------
    heartbeat("partA3_tcn_lag_kernels", 72.0)
    log("Part A3: Extracting 24-yr TCN attention profiles & +1 SD physical shock lag kernels...")
    attn_rows, shock_rows = run_tcn_lag_kernel_analysis(
        p1, fold_seq_artifacts, seq_tensor, seq_static, x_bio_np, panel, rt, smoke=args.smoke,
    )
    log(f"  Part A3 complete: {len(attn_rows)} attention rows, {len(shock_rows)} physical shock rows")

    # ------------------------------------------------------------------
    # PART A4: Full 474,221-Interval Scale Ladder (plot -> 0.1 -> 0.5 -> 1.0 deg)
    # ------------------------------------------------------------------
    heartbeat("partA4_full_scale_ladder", 84.0)
    log("Part A4: Running full 474,221-interval cross-scale convergence ladder (P1 lam=0.25)...")
    ladder_rows = run_full_scale_ladder(p1, bundle, rt, xgb_strat, smoke=args.smoke)
    log(f"  Part A4 complete: {len(ladder_rows)} scale ladder rows")

    # ------------------------------------------------------------------
    # Save all outputs + Summary + COMPLETE Heartbeat
    # ------------------------------------------------------------------
    heartbeat("saving_phase1b_outputs", 96.0)
    df_m = pd.DataFrame(metrics_rows)
    df_b = pd.DataFrame(boot_rows)
    df_z = pd.DataFrame(zero_rows)
    df_c = pd.DataFrame(calib_rows)
    df_a = pd.DataFrame(attn_rows)
    df_s = pd.DataFrame(shock_rows)
    df_l = pd.DataFrame(ladder_rows)

    df_m.to_csv(out_dir / "phase1b_lam025_metrics.csv", index=False)
    df_b.to_csv(out_dir / "phase1b_lam025_bootstrap.csv", index=False)
    df_z.to_csv(out_dir / "phase1b_lam025_zero_net.csv", index=False)
    df_c.to_csv(out_dir / "phase1b_few_shot_loco_calibration.csv", index=False)
    df_a.to_csv(out_dir / "phase1b_tcn_attention_profiles.csv", index=False)
    df_s.to_csv(out_dir / "phase1b_tcn_physical_shock_lags.csv", index=False)
    df_l.to_csv(out_dir / "phase1b_474k_scale_ladder.csv", index=False)

    gates = p1.evaluate_stage0_gates(df_m, df_b, ["P1_Coupled_XGB_lam025", "P4_Fusion_Lam025_Equal"])
    summary = dict(
        status="COMPLETE",
        stage="Phase 1b: Optimal lam=0.25 + Few-Shot LOCO Calibration + 24-yr TCN Physical Lag Kernels + 474k Scale Ladder + Deployable Export",
        smoke=bool(args.smoke),
        runtime=rt,
        xgb_strategy=xgb_strat,
        elapsed_sec=round(time.perf_counter() - START_TIME, 1),
        gates=gates,
        deploy_folds=len(deploy_manifest["folds"]),
        counts=dict(
            metrics=len(df_m), bootstrap=len(df_b), zero_net=len(df_z),
            calibration=len(df_c), attention=len(df_a), shock_lags=len(df_s), scale_ladder=len(df_l),
        ),
    )
    p1.write_json_atomic(out_dir / "PHASE1B_SUMMARY.json", summary)
    p1.write_json_atomic(hb_path, dict(
        status="COMPLETE", stage="done", progress_pct=100.0,
        elapsed_sec=round(time.perf_counter() - START_TIME, 1),
        runtime=rt, xgb_strategy=xgb_strat, counts=summary["counts"],
    ))
    log(f"PHASE 1B COMPLETE in {time.perf_counter()-START_TIME:.1f}s!")


if __name__ == "__main__":
    main()
