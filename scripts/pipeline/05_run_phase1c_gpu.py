"""Phase 1c: Cross-Continent Few-Shot Representation Adaptation (L2-SP Neural +
Warm-Start Coupled XGB vs Post-Hoc Scalar Calibration vs Scratch-Local),
Ensemble-Spread Split-Conformal Uncertainty Calibration, and Grouped Physical
Driver Attribution (P vs M vs Net).

Strictly zero-leakage (whole 2-degree spatial blocks held disjoint across all
calibration/fine-tuning/evaluation splits). Runs in ~11-13 min on Colab L4
(~0.48 CU), auto-unassigning upon verified COMPLETE.

Usage:
  Local CPU smoke test (0 CU, <=40s):
    python -B run_phase1c_gpu.py --data-dir ../data \
      --p1-script ../phase1_coupled_flux_prototype/run_phase1_coupled_flux.py \
      --p1b-script ../phase1b_calibration_and_lagkernel/run_phase1b_gpu.py \
      --p1-ckpt-dir <smoke_p1_ckpts> --deploy-dir <smoke_deploy_dir> \
      --out-dir ./smoke_out_1c --smoke
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=UserWarning)

START_TIME = time.perf_counter()
SEED = 4816
Y_NAMES = ["P_yr", "M_yr", "Net_yr", "Turnover_yr"]


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - START_TIME:6.1f}s] {msg}", flush=True)


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Experiment 1 Helpers: Pretrain, L2-SP Neural Fine-Tuning, Warm-Start XGB
# ---------------------------------------------------------------------------
def predict_torch_batch(p1, net, tensors, rt):
    device = torch.device(rt["device"])
    amp_enabled = rt["amp_enabled"]
    amp_dtype = torch.bfloat16 if rt["amp_dtype_name"] == "bfloat16" else torch.float32
    net.eval()
    ps, ms = [], []
    with torch.no_grad():
        n = len(tensors[0])
        for start in range(0, n, 2048):
            batch = [t[start : start + 2048].to(device, non_blocking=True) for t in tensors]
            with torch.amp.autocast(device_type=rt["device"], dtype=amp_dtype, enabled=amp_enabled):
                ph, mh = net(*batch)
            ps.append(ph.float().cpu().numpy())
            ms.append(mh.float().cpu().numpy())
    return p1.make_targets(np.concatenate(ps), np.concatenate(ms))


def fit_or_finetune_torch(
    p1,
    model_kind: str,
    inputs_tr: Tuple[np.ndarray, ...],
    y_tr: np.ndarray,
    inputs_ev: Tuple[np.ndarray, ...],
    rt: dict,
    pretrain_state: Optional[dict] = None,
    init_p_override: Optional[float] = None,
    init_m_override: Optional[float] = None,
    l2sp_gamma: float = 0.02,
    epochs: int = 35,
    lr: float = 8e-4,
    batch_size: int = 256,
    seed: int = SEED,
) -> Tuple[np.ndarray, dict]:
    """Trains from scratch (pretrain_state=None) or fine-tunes with L2-SP weight
    anchoring toward pretrained weights (pretrain_state!=None). Strictly uses ONLY
    inputs_tr / y_tr (never peeks at inputs_ev!)."""
    device = torch.device(rt["device"])
    amp_enabled = rt["amp_enabled"]
    amp_dtype = torch.bfloat16 if rt["amp_dtype_name"] == "bfloat16" else torch.float32
    p1.set_seed(seed)

    init_p = float(init_p_override if init_p_override is not None else max(float(y_tr[:, 0].mean()), 0.25))
    init_m = float(init_m_override if init_m_override is not None else max(float(y_tr[:, 1].mean()), 0.25))

    if model_kind == "resnet":
        net = p1.FluxResNetCoupled(inputs_tr[0].shape[1], init_p, init_m).to(device)
    else:
        net = p1.FluxSeqNetCoupled(
            seq_channels=inputs_tr[0].shape[2],
            static_dim=inputs_tr[1].shape[1],
            tab_dim=inputs_tr[2].shape[1],
            init_p=init_p, init_m=init_m,
        ).to(device)

    anchor_params = None
    if pretrain_state is not None:
        net.load_state_dict(pretrain_state)
        anchor_params = {
            name: param.detach().clone().to(device)
            for name, param in net.named_parameters()
            if param.requires_grad and not name.startswith("head_")
        }

    bs = min(batch_size, max(16, len(y_tr)))
    tr_tensors = [torch.from_numpy(a) for a in inputs_tr] + [torch.from_numpy(y_tr[:, :2].astype(np.float32))]
    ev_tensors = [torch.from_numpy(a) for a in inputs_ev]
    tr_loader = DataLoader(TensorDataset(*tr_tensors), batch_size=bs, shuffle=True, drop_last=False)

    criterion = p1.CoupledFluxLoss(lambda_net=1.0, lambda_turn=0.20)
    # Give heads 3x LR during fine-tuning so regional regime baseline adapts smoothly while encoder stays anchored!
    if pretrain_state is not None:
        head_p = [param for n, param in net.named_parameters() if n.startswith("head_")]
        body_p = [param for n, param in net.named_parameters() if not n.startswith("head_")]
        opt = torch.optim.AdamW(
            [{"params": body_p, "lr": lr, "weight_decay": 1e-3},
             {"params": head_p, "lr": lr * 3.0, "weight_decay": 1e-3}]
        )
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    for _ in range(epochs):
        net.train()
        for batch in tr_loader:
            *xb, yb = [t.to(device, non_blocking=True) for t in batch]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=rt["device"], dtype=amp_dtype, enabled=amp_enabled):
                ph, mh = net(*xb)
                loss = criterion(ph, mh, yb)
                if anchor_params is not None and l2sp_gamma > 0.0:
                    reg = torch.tensor(0.0, device=device)
                    n_el = 0
                    for name, param in net.named_parameters():
                        if name in anchor_params:
                            reg = reg + torch.sum((param.float() - anchor_params[name].float()) ** 2)
                            n_el += param.numel()
                    loss = loss + l2sp_gamma * (reg / max(1, n_el)) * 100.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    preds = predict_torch_batch(p1, net, ev_tensors, rt)
    state_out = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return preds, state_out


def fit_or_adapt_xgb(
    p1,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    xgb_device: str,
    strategy: str,
    pretrain_xgb: Optional[dict] = None,
    lambda_net: float = 0.25,
    rounds: int = 180,
    lr: float = 0.045,
    seed: int = SEED,
) -> Tuple[np.ndarray, Optional[dict]]:
    """Trains coupled XGB from scratch or warm-starts residual adaptation trees
    from a pretrained cross-continent booster (`xgb_model=bst_pre`)."""
    if not p1.HAS_XGB or strategy == "unavailable":
        p_m = p1.fit_hgb(x_tr, y_tr[:, 0], "squared_error")
        m_m = p1.fit_hgb(x_tr, y_tr[:, 1], "poisson")
        return p1.make_targets(p_m.predict(x_ev), m_m.predict(x_ev)), None

    xgb = p1.xgb
    if pretrain_xgb is not None:
        init_eta = np.asarray(pretrain_xgb["init_eta"], dtype=np.float64)
        bst_pre = xgb.Booster()
        bst_pre.load_model(bytearray(pretrain_xgb["raw_bytes"]))
        min_cw = max(3.0, min(12.0, len(y_tr) * 0.04))
        max_d = 4
    else:
        init_eta = np.log(np.maximum(y_tr[:, :2].mean(axis=0), 0.25)).astype(np.float64)
        bst_pre = None
        min_cw = max(3.0, min(12.0, len(y_tr) * 0.04))
        max_d = 5 if len(y_tr) < 1500 else 6

    obj = p1.make_coupled_xgb_objective(
        init_eta=init_eta, w_p=1.0, w_m=1.0, tweedie_p=1.25,
        lambda_net=lambda_net, lambda_turn=0.10,
    )
    dtr = xgb.DMatrix(x_tr, label=y_tr[:, :2].astype(np.float32))
    dev = xgb.DMatrix(x_ev)
    params = dict(
        tree_method="hist", device=xgb_device, multi_strategy=strategy,
        max_depth=max_d, min_child_weight=min_cw, learning_rate=lr,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=6.0, reg_alpha=0.5,
        seed=seed, disable_default_eval_metric=1,
    )
    try:
        bst = xgb.train(params, dtr, num_boost_round=rounds, obj=obj, xgb_model=bst_pre, verbose_eval=False)
    except Exception as exc:
        log(f"  XGB warm-start fallback ({exc}); training target trees from init_eta")
        bst = xgb.train(params, dtr, num_boost_round=rounds, obj=obj, verbose_eval=False)
    eta_ev = np.clip(bst.predict(dev).reshape(-1, 2) + init_eta[None, :], -6.0, 4.5)
    pred = p1.make_targets(np.exp(eta_ev[:, 0]), np.exp(eta_ev[:, 1]))
    artifact = dict(raw_bytes=bytes(bst.save_raw(raw_format="ubj")), init_eta=init_eta.tolist())
    return pred, artifact


def eval_transfer_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    zn_sel = np.abs(truth[:, 2]) <= 1.0
    turn = truth[zn_sel, 3]
    auc = np.nan
    if len(turn) >= 12:
        lo, hi = np.quantile(turn, [1.0 / 3.0, 2.0 / 3.0])
        ext = (turn <= lo) | (turn >= hi)
        lbl = turn[ext] >= hi
        if lo < hi and len(np.unique(lbl)) == 2:
            auc = float(roc_auc_score(lbl, pred[zn_sel, 3][ext]))
    return dict(
        net_mae=float(np.mean(np.abs(pred[:, 2] - truth[:, 2]))),
        net_r2=float(r2_score(truth[:, 2], pred[:, 2])),
        p_mae=float(np.mean(np.abs(pred[:, 0] - truth[:, 0]))),
        p_r2=float(r2_score(truth[:, 0], pred[:, 0])),
        m_mae=float(np.mean(np.abs(pred[:, 1] - truth[:, 1]))),
        m_r2=float(r2_score(truth[:, 1], pred[:, 1])),
        zn_auroc=auc,
    )


def run_experiment1_fewshot_adaptation(
    p1, p1b, panel, x_bio_np, seq_tensor, seq_static, truth,
    spatial_p4_oof: Optional[np.ndarray], rt, xgb_strat, smoke: bool, heartbeat_fn,
) -> List[dict]:
    blocks = panel.block.to_numpy()
    conts = panel.CONTINENT.to_numpy()
    rng = np.random.default_rng(SEED + 2026)

    target_conts = ["NA", "EA"] if smoke else ["NA", "EA", "AF", "OC"]
    rows = []

    for c_idx, cont in enumerate(target_conts):
        te_all = np.flatnonzero(conts == cont)
        tr_src = np.flatnonzero(conts != cont)
        tr_src = tr_src[~np.isin(blocks[tr_src], blocks[te_all])]
        assert len(te_all) > 0 and len(tr_src) > 0 and not np.intersect1d(blocks[tr_src], blocks[te_all]).size
        log(f"Exp 1 [{c_idx+1}/{len(target_conts)}]: Pretraining cross-continent source models for target={cont} (src={len(tr_src)}, tgt={len(te_all)})")

        # Fit scalers strictly on SOURCE continents (tr_src)
        tab_sc = p1.FoldRobustScaler().fit(x_bio_np[tr_src])
        st_sc = p1.FoldRobustScaler().fit(seq_static[tr_src])
        sq_sc = p1.FoldSequenceScaler(n_cont=20).fit(seq_tensor[tr_src])

        xb_src, xb_tgt = tab_sc.transform(x_bio_np[tr_src]), tab_sc.transform(x_bio_np[te_all])
        xs_src, xs_tgt = st_sc.transform(seq_static[tr_src]), st_sc.transform(seq_static[te_all])
        sq_src, sq_tgt = sq_sc.transform(seq_tensor[tr_src]), sq_sc.transform(seq_tensor[te_all])

        # Pretrain source P1_XGB, P2_ResNet, P3_SeqNet strictly on OTHER 4 continents
        pre_epochs = 4 if smoke else 50
        pre_xgb_rounds = 25 if smoke else 320
        p1_zs, p1_pre_art = fit_or_adapt_xgb(
            p1, x_bio_np[tr_src], truth[tr_src], x_bio_np[te_all],
            rt["xgb_device"], xgb_strat, pretrain_xgb=None, lambda_net=0.25, rounds=pre_xgb_rounds,
        )
        p2_zs, p2_pre_state = fit_or_finetune_torch(
            p1, "resnet", (xb_src,), truth[tr_src], (xb_tgt,), rt,
            pretrain_state=None, epochs=pre_epochs, lr=1.5e-3,
        )
        p3_zs, p3_pre_state = fit_or_finetune_torch(
            p1, "seqnet", (sq_src, xs_src, xb_src), truth[tr_src], (sq_tgt, xs_tgt, xb_tgt), rt,
            pretrain_state=None, epochs=pre_epochs, lr=1.5e-3,
        )
        p4_zs = p1.make_targets(
            (p1_zs[:, 0] + p2_zs[:, 0] + p3_zs[:, 0]) / 3.0,
            (p1_zs[:, 1] + p2_zs[:, 1] + p3_zs[:, 1]) / 3.0,
        )
        src_init_p = float(max(truth[tr_src, 0].mean(), 0.25))
        src_init_m = float(max(truth[tr_src, 1].mean(), 0.25))

        # Record k=0 zero-shot + spatial_2deg multi-continent upper bound
        c_blocks = np.unique(blocks[te_all])
        for arm_name, pr in [
            ("A1_ZeroShot_P4", p4_zs), ("A1_ZeroShot_P1_XGB", p1_zs),
            ("A1_ZeroShot_P2_ResNet", p2_zs), ("A1_ZeroShot_P3_SeqNet", p3_zs),
        ]:
            m0 = eval_transfer_metrics(pr, truth[te_all])
            rows.append(dict(
                continent=cont, k_cal_blocks=0, mean_cal_landscapes=0.0,
                mean_eval_landscapes=float(len(te_all)), arm=arm_name, n_draws=1,
                **{f"{k}_mean": v for k, v in m0.items()},
                **{f"{k}_sd": 0.0 for k in m0},
            ))
        if spatial_p4_oof is not None and np.isfinite(spatial_p4_oof[te_all]).all():
            m_ub = eval_transfer_metrics(spatial_p4_oof[te_all], truth[te_all])
            rows.append(dict(
                continent=cont, k_cal_blocks=0, mean_cal_landscapes=0.0,
                mean_eval_landscapes=float(len(te_all)), arm="A4_MultiContinent_UpperBound", n_draws=1,
                **{f"{k}_mean": v for k, v in m_ub.items()},
                **{f"{k}_sd": 0.0 for k in m_ub},
            ))

        # Few-shot block budgets
        if len(c_blocks) >= 80:
            k_list = [5, 25] if smoke else [3, 5, 10, 25, 50]
        elif len(c_blocks) >= 25:
            k_list = [5] if smoke else [3, 5, 10, 20]
        else:
            k_list = [2] if smoke else [2, 4]
        n_draws = 2 if smoke else 8

        ft_epochs = 4 if smoke else 36
        sc_epochs = 4 if smoke else 45
        ft_xgb_rounds = 15 if smoke else 110
        sc_xgb_rounds = 20 if smoke else 180

        for k_blk in k_list:
            acc: Dict[str, List[dict]] = {}
            cal_sizes, eval_sizes = [], []
            for d_i in range(n_draws):
                chosen_b = rng.choice(c_blocks, size=k_blk, replace=False)
                is_cal = np.isin(blocks[te_all], chosen_b)
                cal_loc = np.flatnonzero(is_cal)
                ev_loc = np.flatnonzero(~is_cal)
                if len(cal_loc) < 3 or len(ev_loc) < 5:
                    continue
                cal_idx = te_all[cal_loc]
                ev_idx = te_all[ev_loc]
                assert not np.intersect1d(blocks[cal_idx], blocks[ev_idx]).size
                cal_sizes.append(len(cal_idx))
                eval_sizes.append(len(ev_idx))

                t_cal, t_ev = truth[cal_idx], truth[ev_idx]

                # A0: Local Mean Null
                a0_pred = p1b.apply_calibrator("local_mean_null", p4_zs[cal_loc], t_cal, p4_zs[ev_loc])

                # A1: Post-hoc 2-param scalar multiplicative calibration (refuted baseline)
                a1_pred = p1b.apply_calibrator("multiplicative_eb", p4_zs[cal_loc], t_cal, p4_zs[ev_loc])

                # A2: Scratch Local-Only (trained ONLY on k target blocks, fold-local scaling!)
                loc_tab_sc = p1.FoldRobustScaler().fit(x_bio_np[cal_idx])
                loc_st_sc = p1.FoldRobustScaler().fit(seq_static[cal_idx])
                loc_sq_sc = p1.FoldSequenceScaler(n_cont=20).fit(seq_tensor[cal_idx])

                a2_p1, _ = fit_or_adapt_xgb(
                    p1, x_bio_np[cal_idx], t_cal, x_bio_np[ev_idx],
                    rt["xgb_device"], xgb_strat, pretrain_xgb=None,
                    lambda_net=0.25, rounds=sc_xgb_rounds, lr=0.05, seed=SEED + d_i,
                )
                a2_p2, _ = fit_or_finetune_torch(
                    p1, "resnet",
                    (loc_tab_sc.transform(x_bio_np[cal_idx]),), t_cal,
                    (loc_tab_sc.transform(x_bio_np[ev_idx]),), rt,
                    pretrain_state=None, epochs=sc_epochs, lr=1.5e-3, seed=SEED + d_i,
                )
                a2_p3, _ = fit_or_finetune_torch(
                    p1, "seqnet",
                    (loc_sq_sc.transform(seq_tensor[cal_idx]), loc_st_sc.transform(seq_static[cal_idx]), loc_tab_sc.transform(x_bio_np[cal_idx])),
                    t_cal,
                    (loc_sq_sc.transform(seq_tensor[ev_idx]), loc_st_sc.transform(seq_static[ev_idx]), loc_tab_sc.transform(x_bio_np[ev_idx])),
                    rt, pretrain_state=None, epochs=sc_epochs, lr=1.5e-3, seed=SEED + d_i,
                )
                a2_p4 = p1.make_targets(
                    (a2_p1[:, 0] + a2_p2[:, 0] + a2_p3[:, 0]) / 3.0,
                    (a2_p1[:, 1] + a2_p2[:, 1] + a2_p3[:, 1]) / 3.0,
                )

                # A3: Few-Shot Representation Fine-Tuning from Pretrained Source (L2-SP + Warm-Start XGB!)
                a3_p1, _ = fit_or_adapt_xgb(
                    p1, x_bio_np[cal_idx], t_cal, x_bio_np[ev_idx],
                    rt["xgb_device"], xgb_strat, pretrain_xgb=p1_pre_art,
                    lambda_net=0.25, rounds=ft_xgb_rounds, lr=0.035, seed=SEED + d_i,
                )
                # Bayesian prior scaling: anchor strength relaxes as target sample count grows
                gamma_k = float(0.03 / math.sqrt(max(1.0, len(t_cal) / 100.0)))
                a3_p2, _ = fit_or_finetune_torch(
                    p1, "resnet",
                    (xb_tgt[cal_loc],), t_cal, (xb_tgt[ev_loc],), rt,
                    pretrain_state=p2_pre_state, init_p_override=src_init_p, init_m_override=src_init_m,
                    l2sp_gamma=gamma_k, epochs=ft_epochs, lr=8e-4, seed=SEED + d_i,
                )
                a3_p3, _ = fit_or_finetune_torch(
                    p1, "seqnet",
                    (sq_tgt[cal_loc], xs_tgt[cal_loc], xb_tgt[cal_loc]), t_cal,
                    (sq_tgt[ev_loc], xs_tgt[ev_loc], xb_tgt[ev_loc]), rt,
                    pretrain_state=p3_pre_state, init_p_override=src_init_p, init_m_override=src_init_m,
                    l2sp_gamma=gamma_k, epochs=ft_epochs, lr=8e-4, seed=SEED + d_i,
                )
                a3_p4 = p1.make_targets(
                    (a3_p1[:, 0] + a3_p2[:, 0] + a3_p3[:, 0]) / 3.0,
                    (a3_p1[:, 1] + a3_p2[:, 1] + a3_p3[:, 1]) / 3.0,
                )

                # Also record A4 upper bound on exact same ev_idx for apples-to-apples draw comparison!
                eval_dict = {
                    "A0_Local_Mean": a0_pred,
                    "A1_PostHoc_MultEB": a1_pred,
                    "A2_Scratch_P1_XGB": a2_p1,
                    "A2_Scratch_P3_SeqNet": a2_p3,
                    "A2_Scratch_P4_Fusion": a2_p4,
                    "A3_Finetune_P1_XGB": a3_p1,
                    "A3_Finetune_P2_ResNet": a3_p2,
                    "A3_Finetune_P3_SeqNet": a3_p3,
                    "A3_Finetune_P4_Fusion": a3_p4,
                }
                if spatial_p4_oof is not None and np.isfinite(spatial_p4_oof[ev_idx]).all():
                    eval_dict["A4_MultiContinent_UpperBound"] = spatial_p4_oof[ev_idx]

                for arm_name, pr in eval_dict.items():
                    acc.setdefault(arm_name, []).append(eval_transfer_metrics(pr, t_ev))

            for arm_name, mlist in acc.items():
                df_d = pd.DataFrame(mlist)
                rec = dict(
                    continent=cont, k_cal_blocks=int(k_blk),
                    mean_cal_landscapes=float(np.mean(cal_sizes)),
                    mean_eval_landscapes=float(np.mean(eval_sizes)),
                    arm=arm_name, n_draws=int(len(df_d)),
                )
                for col in ["net_mae", "net_r2", "p_mae", "p_r2", "m_mae", "m_r2", "zn_auroc"]:
                    rec[f"{col}_mean"] = float(df_d[col].mean()) if df_d[col].notna().any() else np.nan
                    rec[f"{col}_sd"] = float(df_d[col].std(ddof=0)) if df_d[col].notna().any() else np.nan
                rows.append(rec)

            # Log key comparison for this k
            by_arm = {r["arm"]: r for r in rows if r["continent"] == cont and r["k_cal_blocks"] == k_blk}
            if "A3_Finetune_P4_Fusion" in by_arm:
                log(
                    f"  {cont} k={k_blk:2d} ({np.mean(cal_sizes):.0f} land) | Net R2: "
                    f"Null={by_arm['A0_Local_Mean']['net_r2_mean']:+.3f}, "
                    f"PostHoc={by_arm['A1_PostHoc_MultEB']['net_r2_mean']:+.3f}, "
                    f"Scratch={by_arm['A2_Scratch_P4_Fusion']['net_r2_mean']:+.3f}, "
                    f"Finetune={by_arm['A3_Finetune_P4_Fusion']['net_r2_mean']:+.3f} "
                    f"(MAE {by_arm['A3_Finetune_P4_Fusion']['net_mae_mean']:.3f}, ZN-AUC {by_arm['A3_Finetune_P4_Fusion']['zn_auroc_mean']:.3f})"
                )
        heartbeat_fn(f"exp1_cont_{cont}_done", 10.0 + 65.0 * ((c_idx + 1) / len(target_conts)))

    return rows


# ---------------------------------------------------------------------------
# Experiment 2: Ensemble-Spread Split-Conformal Uncertainty Calibration
# ---------------------------------------------------------------------------
def run_experiment2_conformal_uq(
    p1, panel: pd.DataFrame, truth: np.ndarray, p1_ckpt_dir: Path, smoke: bool,
) -> List[dict]:
    """Evaluates out-of-sample split-conformal prediction intervals (80%, 90%)
    scaled by multi-family ensemble spread sigma = std([P1, P2, P3]) + eps across
    spatial_2deg (nested block split) and forward/double_holdout (temporal split),
    plus extreme-mortality top-10% decile diagnostics."""
    blocks = panel.block.to_numpy()
    rows = []

    for protocol in ("spatial_2deg", "forward_2017", "double_holdout"):
        npz_p = p1_ckpt_dir / f"stage2_{protocol}.npz"
        if not npz_p.exists():
            continue
        z = np.load(npz_p)
        take = z["take"].astype(bool)
        if not all(k in z for k in ["P1_Coupled_XGB_CoordFree", "P2_FluxResNet_CoordFree", "P3_FluxSeqNet_CoordFree"]):
            continue
        p1_arr = z["P1_Coupled_XGB_CoordFree"]
        p2_arr = z["P2_FluxResNet_CoordFree"]
        p3_arr = z["P3_FluxSeqNet_CoordFree"]
        t_sub = truth[take]
        b_sub = blocks[take]

        ens_mean = p1.make_targets(
            (p1_arr[:, 0] + p2_arr[:, 0] + p3_arr[:, 0]) / 3.0,
            (p1_arr[:, 1] + p2_arr[:, 1] + p3_arr[:, 1]) / 3.0,
        )
        stack = np.stack([p1_arr, p2_arr, p3_arr], axis=0)  # (3, N, 4)
        ens_sd = np.std(stack, axis=0)  # (N, 4)

        # Evaluate via 5-fold 2-degree spatial-block conformal calibration (0 block overlap!)
        n_splits = 2 if smoke else 5
        splits = p1.spatial_splits(b_sub, n_splits=n_splits)
        m_q90 = np.quantile(t_sub[:, 1], 0.90)
        is_extreme_m = t_sub[:, 1] >= m_q90

        for k_idx, target in enumerate(["P_yr", "M_yr", "Net_yr"]):
            abs_err = np.abs(ens_mean[:, k_idx] - t_sub[:, k_idx])
            spread = ens_sd[:, k_idx]
            spread_corr = float(spearmanr(spread, abs_err).statistic) if np.ptp(spread) > 0 else np.nan
            eps_floor = float(np.median(spread) * 0.5 + 0.1)
            scale_s = spread + eps_floor

            for alpha_nom, cov_label in [(0.10, "90%"), (0.20, "80%")]:
                for uq_mode in ("homoscedastic_conformal", "spread_adaptive_conformal"):
                    covered_all = np.zeros(len(t_sub), dtype=bool)
                    half_widths = np.zeros(len(t_sub), dtype=np.float64)
                    for cal_i, ev_i in splits:
                        assert not np.intersect1d(b_sub[cal_i], b_sub[ev_i]).size
                        n_cal = len(cal_i)
                        q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha_nom)) / n_cal)
                        if uq_mode == "homoscedastic_conformal":
                            q_val = float(np.quantile(abs_err[cal_i], q_level))
                            hw = np.full(len(ev_i), q_val)
                        else:
                            nonconf = abs_err[cal_i] / scale_s[cal_i]
                            q_val = float(np.quantile(nonconf, q_level))
                            hw = q_val * scale_s[ev_i]
                        covered_all[ev_i] = abs_err[ev_i] <= hw
                        half_widths[ev_i] = hw

                    rows.append(dict(
                        protocol=protocol, target=target, nominal_coverage=cov_label,
                        uq_mode=uq_mode, n=int(len(t_sub)),
                        empirical_coverage=float(covered_all.mean()),
                        coverage_normal_90pct=float(covered_all[~is_extreme_m].mean()),
                        coverage_extreme_M_top10pct=float(covered_all[is_extreme_m].mean()),
                        mean_half_width=float(half_widths.mean()),
                        median_half_width=float(np.median(half_widths)),
                        width_extreme_vs_normal_ratio=float(half_widths[is_extreme_m].mean() / max(half_widths[~is_extreme_m].mean(), 1e-6)),
                        spearman_spread_vs_abs_err=spread_corr,
                    ))
    return rows


# ---------------------------------------------------------------------------
# Experiment 3: Out-of-Fold Grouped Physical Driver Permutation Importance
# ---------------------------------------------------------------------------
def run_experiment3_driver_attribution(
    p1, panel: pd.DataFrame, x_bio: pd.DataFrame, seq_tensor: np.ndarray,
    seq_static: np.ndarray, truth: np.ndarray, deploy_dir: Path, rt: dict, smoke: bool,
) -> List[dict]:
    """Computes strictly out-of-fold block-level grouped permutation importance
    (delta MAE on P, M, Net) for 6 biophysical driver families using the frozen
    5-fold deployable spatial_2deg models."""
    manifest_p = deploy_dir / "DEPLOY_MANIFEST.json"
    if not manifest_p.exists():
        return []
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    cols = list(x_bio.columns)
    assert cols == manifest["feature_cols"]

    # Map every tabular feature & sequence channel to 1 of 6 disjoint physical driver families
    def assign_group(col: str) -> str:
        if "pre_t1" in col:
            return "6_Pre_t1_Legacy_Memory"
        if any(k in col for k in ["loss", "fire"]):
            return "1_Disturbance_Loss_Fire"
        if any(k in col for k in ["vpd", "sw_", "precip", "aridity", "hot_drought", "water_energy"]):
            return "2_Moisture_Drought_VPD"
        if any(k in col for k in ["gpp", "npp", "evi", "ndvi", "vcf", "cue", "lue", "phenology"]):
            return "3_Canopy_Productivity_Phenology"
        if any(k in col for k in ["tmean", "tmax", "rad_mj", "thermal"]):
            return "4_Thermal_Energy_Regime"
        return "5_Topography_Cover_Window"

    tab_groups: Dict[str, List[int]] = {}
    for idx, c in enumerate(cols):
        tab_groups.setdefault(assign_group(c), []).append(idx)

    # Sequence channels 0..19:
    # 0:gpp,1:npp,2:vcf,3:evi_mean,4:evi_min,5:ndvi_mean,6:tmean,7:tmax,8:precip,
    # 9:sw_mean,10:sw_min,11:vpd_mean,12:vpd_max,13:rad,14:loss,15:fire,16:fire_qa,
    # 17:tmean_anom,18:vpd_anom,19:gpp_anom
    seq_groups = {
        "1_Disturbance_Loss_Fire": [14, 15, 16],
        "2_Moisture_Drought_VPD": [8, 9, 10, 11, 12, 18],
        "3_Canopy_Productivity_Phenology": [0, 1, 2, 3, 4, 5, 19],
        "4_Thermal_Energy_Regime": [6, 7, 13, 17],
        "5_Topography_Cover_Window": [],
        "6_Pre_t1_Legacy_Memory": [],  # Tested on sequence by permuting pre_t1 timesteps (valid & in_iv==0)!
    }

    device = torch.device(rt["device"])
    amp_enabled = rt["amp_enabled"]
    amp_dtype = torch.bfloat16 if rt["amp_dtype_name"] == "bfloat16" else torch.float32
    x_np = x_bio.to_numpy(np.float32)

    splits = p1.spatial_splits(panel.block.to_numpy(), n_splits=len(manifest["folds"]))
    rng = np.random.default_rng(SEED + 999)
    n_repeats = 1 if smoke else 3

    # Accumulate base & permuted OOF predictions across all folds
    base_oof = {m: np.full_like(truth, np.nan) for m in ["P2_ResNet", "P3_SeqNet"]}
    perm_oof = {(m, g): np.zeros_like(truth) for m in ["P2_ResNet", "P3_SeqNet"] for g in tab_groups}
    covered = np.zeros(len(panel), dtype=bool)

    for (_, te), fmeta in zip(splits, manifest["folds"]):
        if smoke:
            te = te[:512]
        ck = torch.load(deploy_dir / fmeta["file"], map_location="cpu", weights_only=False)
        ts = p1.FoldRobustScaler(); ts.med, ts.scale = ck["tab_med"], ck["tab_scale"]
        ss = p1.FoldRobustScaler(); ss.med, ss.scale = ck["st_med"], ck["st_scale"]
        qs = p1.FoldSequenceScaler(20); qs.mean, qs.std = ck["sq_mean"], ck["sq_std"]

        xb = ts.transform(x_np[te])
        xs = ss.transform(seq_static[te])
        sq = qs.transform(seq_tensor[te])

        res_models = []
        for sd in ck["resnet"]["state_dicts"]:
            net = p1.FluxResNetCoupled(xb.shape[1], ck["resnet"]["init_p"], ck["resnet"]["init_m"]).to(device)
            net.load_state_dict(sd); net.eval()
            res_models.append(net)

        seq_models = []
        for sd in ck["seqnet"]["state_dicts"]:
            net = p1.FluxSeqNetCoupled(sq.shape[2], xs.shape[1], xb.shape[1],
                                       ck["seqnet"]["init_p"], ck["seqnet"]["init_m"]).to(device)
            net.load_state_dict(sd); net.eval()
            seq_models.append(net)

        def eval_ens(models, tensors):
            out = np.zeros((len(te), 4), dtype=np.float64)
            for net in models:
                out += predict_torch_batch(p1, net, tensors, rt) / len(models)
            return out

        base_oof["P2_ResNet"][te] = eval_ens(res_models, [torch.from_numpy(xb)])
        base_oof["P3_SeqNet"][te] = eval_ens(seq_models, [torch.from_numpy(sq), torch.from_numpy(xs), torch.from_numpy(xb)])
        covered[te] = True

        for gname, t_idxs in tab_groups.items():
            s_idxs = seq_groups[gname]
            acc_r = np.zeros((len(te), 4), dtype=np.float64)
            acc_s = np.zeros((len(te), 4), dtype=np.float64)
            for _ in range(n_repeats):
                perm = rng.permutation(len(te))
                xb_p = xb.copy()
                xb_p[:, t_idxs] = xb_p[perm][:, t_idxs]
                sq_p = sq.copy()
                if gname == "6_Pre_t1_Legacy_Memory":
                    pre_m = (sq[:, :, 22] > 0.25)[:, :, None]
                    sq_p[:, :, :20] = np.where(pre_m, sq[perm, :, :20], sq[:, :, :20])
                elif len(s_idxs) > 0:
                    sq_p[:, :, s_idxs] = sq[perm][:, :, s_idxs]
                acc_r += eval_ens(res_models, [torch.from_numpy(xb_p)]) / n_repeats
                acc_s += eval_ens(seq_models, [torch.from_numpy(sq_p), torch.from_numpy(xs), torch.from_numpy(xb_p)]) / n_repeats
            perm_oof[("P2_ResNet", gname)][te] = acc_r
            perm_oof[("P3_SeqNet", gname)][te] = acc_s

    rows = []
    t_cov = truth[covered]
    for m_name in ["P2_ResNet", "P3_SeqNet"]:
        b_arr = base_oof[m_name][covered]
        for k_idx, target in enumerate(["P_yr", "M_yr", "Net_yr"]):
            base_mae = float(np.mean(np.abs(b_arr[:, k_idx] - t_cov[:, k_idx])))
            deltas = {}
            for gname in sorted(tab_groups):
                p_arr = perm_oof[(m_name, gname)][covered]
                p_mae = float(np.mean(np.abs(p_arr[:, k_idx] - t_cov[:, k_idx])))
                deltas[gname] = max(0.0, p_mae - base_mae)
            tot = sum(deltas.values()) + 1e-12
            for gname, dmae in deltas.items():
                rows.append(dict(
                    model=m_name, target=target, driver_group=gname,
                    n_tab_features=int(len(tab_groups[gname])),
                    base_mae=base_mae, delta_mae=float(dmae),
                    relative_share=float(dmae / tot),
                ))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--p1-script", type=Path, required=True)
    parser.add_argument("--p1b-script", type=Path, required=True)
    parser.add_argument("--p1-ckpt-dir", type=Path, required=True)
    parser.add_argument("--deploy-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    p1 = load_mod("p1_1c", args.p1_script)
    p1b = load_mod("p1b_1c", args.p1b_script)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    hb_path = out_dir / "HEARTBEAT_PHASE1C.json"

    rt = p1.detect_runtime(force_cpu=args.smoke)
    xgb_strat = p1.probe_xgb_strategy(rt["xgb_device"])
    log(f"Phase 1c Runtime: device={rt['device']} gpu={rt['gpu_name']} amp={rt['amp_dtype_name']} xgb={xgb_strat} smoke={args.smoke}")

    def heartbeat(stage: str, pct: float, extra=None):
        payload = dict(status="RUNNING", stage=stage, progress_pct=round(pct, 1),
                       elapsed_sec=round(time.perf_counter() - START_TIME, 1),
                       runtime=rt, xgb_strategy=xgb_strat, smoke=bool(args.smoke))
        if extra:
            payload.update(extra)
        p1.write_json_atomic(hb_path, payload)

    heartbeat("loading_data", 2.0)
    bundle = p1.build_features_and_sequences(args.data_dir, min_plots=10)
    panel = bundle["panel"]
    x_bio = bundle["x_bio"]
    truth = bundle["truth"]
    seq_tensor = bundle["seq_tensor"]
    seq_static = bundle["seq_static"]
    x_bio_np = x_bio.to_numpy(np.float32)

    # Load cached spatial_2deg P4_Equal upper bound if available
    spatial_p4_oof = None
    sp_npz = args.p1_ckpt_dir / "stage2_spatial_2deg.npz"
    if sp_npz.exists():
        z = np.load(sp_npz)
        if "P4_FluxFusion_Equal" in z:
            full_arr = np.full_like(truth, np.nan)
            full_arr[z["take"].astype(bool)] = z["P4_FluxFusion_Equal"]
            spatial_p4_oof = full_arr

    # Exp 1: Cross-continent few-shot representation fine-tuning vs post-hoc vs scratch
    heartbeat("exp1_fewshot_representation_adaptation", 8.0)
    exp1_rows = run_experiment1_fewshot_adaptation(
        p1, p1b, panel, x_bio_np, seq_tensor, seq_static, truth,
        spatial_p4_oof, rt, xgb_strat, args.smoke, heartbeat,
    )
    df_exp1 = pd.DataFrame(exp1_rows)
    df_exp1.to_csv(out_dir / "phase1c_fewshot_adaptation_curves.csv", index=False)

    # Exp 2: Split-conformal uncertainty calibration
    heartbeat("exp2_conformal_uq", 80.0)
    log("Exp 2: Computing split-conformal uncertainty calibration (80%/90% + extreme mortality decile)...")
    exp2_rows = run_experiment2_conformal_uq(p1, panel, truth, args.p1_ckpt_dir, args.smoke)
    df_exp2 = pd.DataFrame(exp2_rows)
    df_exp2.to_csv(out_dir / "phase1c_conformal_uncertainty.csv", index=False)

    # Exp 3: Out-of-fold grouped physical driver attribution (P vs M vs Net)
    heartbeat("exp3_driver_attribution", 88.0)
    log("Exp 3: Computing out-of-fold grouped biophysical driver importance (P vs M vs Net)...")
    exp3_rows = run_experiment3_driver_attribution(
        p1, panel, x_bio, seq_tensor, seq_static, truth, args.deploy_dir, rt, args.smoke,
    )
    df_exp3 = pd.DataFrame(exp3_rows)
    df_exp3.to_csv(out_dir / "phase1c_driver_attribution.csv", index=False)

    summary = dict(
        status="COMPLETE",
        stage="Phase 1c: Cross-Continent Few-Shot Representation Adaptation + Conformal UQ + Driver Attribution",
        smoke=bool(args.smoke),
        runtime=rt,
        xgb_strategy=xgb_strat,
        elapsed_sec=round(time.perf_counter() - START_TIME, 1),
        counts=dict(exp1_adaptation=len(df_exp1), exp2_conformal_uq=len(df_exp2), exp3_drivers=len(df_exp3)),
        exp2_90pct_summary=[r for r in exp2_rows if r["nominal_coverage"] == "90%" and r["uq_mode"] == "spread_adaptive_conformal"],
        exp3_seqnet_summary=[r for r in exp3_rows if r["model"] == "P3_SeqNet"],
    )
    p1.write_json_atomic(out_dir / "PHASE1C_SUMMARY.json", summary)
    p1.write_json_atomic(hb_path, dict(
        status="COMPLETE", stage="done", progress_pct=100.0,
        elapsed_sec=round(time.perf_counter() - START_TIME, 1),
        runtime=rt, xgb_strategy=xgb_strat, counts=summary["counts"],
    ))
    log(f"PHASE 1C COMPLETE in {time.perf_counter()-START_TIME:.1f}s! Counts: {summary['counts']}")


if __name__ == "__main__":
    main()
