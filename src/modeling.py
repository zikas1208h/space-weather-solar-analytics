"""Sections 4 & 5: Algorithm Development, Temporal Validation, Ablation, and Regime Evaluation."""

from __future__ import annotations

import json
import pickle
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    METRICS_DIR,
    RANDOM_SEED,
    STEPS_PER_ORBIT_5M,
    TRAIN_END,
    VAL_END,
    ensure_dirs,
)
from features import TARGET_COL


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, sunlit_mean: float) -> dict[str, float]:
    """Compute regression and operational monitoring metrics."""
    err = np.abs(y_true - y_pred)
    rmse = float(root_mean_squared_error(y_true, y_pred))
    return {
        "rmse_W": rmse,
        "mae_W": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "nrmse_sunlit_pct": float(100.0 * rmse / sunlit_mean),
        "p95_abs_err_W": float(np.percentile(err, 95)),
        "max_abs_err_W": float(err.max()),
    }


def tune_models_on_val(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Tune reference and advanced model families strictly on the validation set."""
    candidates: dict[str, list[tuple[str, Any]]] = {
        "Ridge": [
            (f"alpha={a}", make_pipeline(StandardScaler(), Ridge(alpha=a)))
            for a in (0.01, 0.1, 1.0, 10.0, 100.0)
        ],
        "RandomForest": [
            (
                f"depth={d},leaf={l}",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=d,
                    min_samples_leaf=l,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            )
            for d in (8, 12, 16)
            for l in (2, 5, 10)
        ],
        "HistGBR": [
            (
                f"lr={lr},depth={d},l2={l2}",
                HistGradientBoostingRegressor(
                    max_iter=250,
                    learning_rate=lr,
                    max_depth=d,
                    l2_regularization=l2,
                    random_state=RANDOM_SEED,
                ),
            )
            for lr in (0.03, 0.05, 0.1)
            for d in (4, 6, 8)
            for l2 in (0.0, 0.1, 1.0)
        ],
        "MLP": [
            (
                f"hidden={h},alpha={a}",
                make_pipeline(
                    StandardScaler(),
                    MLPRegressor(
                        hidden_layer_sizes=h,
                        alpha=a,
                        max_iter=250,
                        early_stopping=True,
                        random_state=RANDOM_SEED,
                    ),
                ),
            )
            for h in ((64, 32), (128, 64))
            for a in (1e-4, 1e-2)
        ],
    }

    best_estimators: dict[str, Any] = {}
    tuning_logs: list[dict[str, Any]] = []
    for family, grid in candidates.items():
        best_rmse = np.inf
        best_est = None
        best_cfg = ""
        for cfg_name, est in grid:
            est.fit(X_tr, y_tr)
            pred = np.clip(est.predict(X_va), 0.0, None)
            rmse = float(root_mean_squared_error(y_va, pred))
            tuning_logs.append({"model_family": family, "config": cfg_name, "val_rmse_W": rmse})
            if rmse < best_rmse:
                best_rmse = rmse
                best_est = est
                best_cfg = cfg_name
        best_estimators[family] = (best_cfg, best_est)
    return best_estimators, tuning_logs


def run_expanding_cv_purged(
    df: pd.DataFrame,
    feats: list[str],
    estimators: dict[str, Any],
    n_splits: int = 5,
    purge_gap: int = STEPS_PER_ORBIT_5M,
) -> pd.DataFrame:
    """5-fold expanding-window CV with a 90-min (18-step) purge gap so OOF covers May 10-12 G5 storm."""
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=purge_gap)
    oof_records = []
    X_all = df[feats]
    y_all = df[TARGET_COL].to_numpy()

    for fold_idx, (tr_idx, te_idx) in enumerate(tscv.split(X_all), start=1):
        fold_df = df.iloc[te_idx][["ts", TARGET_COL, "SYM_H", "AE", "SW_speed", "sunlit_frac"]].copy()
        fold_df["fold"] = fold_idx
        for name, est in estimators.items():
            mdl = clone(est)
            mdl.fit(X_all.iloc[tr_idx], y_all[tr_idx])
            fold_df[f"pred_{name}"] = np.clip(mdl.predict(X_all.iloc[te_idx]), 0.0, None)
        oof_records.append(fold_df)
    return pd.concat(oof_records, ignore_index=True)


def run_modeling_pipeline(feat_df: pd.DataFrame, feature_meta: dict[str, Any]) -> dict[str, Any]:
    """Train baselines and advanced models, perform ablation & regime diagnostics."""
    ensure_dirs()
    df = feat_df.sort_values("ts").reset_index(drop=True).copy()

    train_mask = df["ts"] < pd.Timestamp(TRAIN_END)
    val_mask = (df["ts"] >= pd.Timestamp(TRAIN_END)) & (df["ts"] < pd.Timestamp(VAL_END))
    test_mask = df["ts"] >= pd.Timestamp(VAL_END)

    train_df = df[train_mask].reset_index(drop=True)
    val_df = df[val_mask].reset_index(drop=True)
    test_df = df[test_mask].reset_index(drop=True)
    trainval_df = df[train_mask | val_mask].reset_index(drop=True)

    y_tr = train_df[TARGET_COL].to_numpy()
    y_va = val_df[TARGET_COL].to_numpy()
    y_trva = trainval_df[TARGET_COL].to_numpy()
    y_te = test_df[TARGET_COL].to_numpy()

    sunlit_train_mean = float(train_df.loc[train_df["sunlit_frac"] == 1.0, TARGET_COL].mean())
    sunlit_train_std = float(train_df.loc[train_df["sunlit_frac"] == 1.0, TARGET_COL].std())
    p_sunlit_test = float(test_df["sunlit_frac"].mean())
    bayes_floor_rmse = float(np.sqrt(p_sunlit_test * (sunlit_train_std ** 2)))

    fs_dict = feature_meta["feature_sets"]
    fs1_all = fs_dict["FS1_All_Engineered"]
    fs3_nosw = fs_dict["FS3_NoSW_Tel_Orb"]
    fs4_lean = fs_dict["FS4_Perm_Lean"]

    # Hyperparameter tuning strictly on Train -> Val using FS1_All_Engineered
    tuned_all, tuning_logs = tune_models_on_val(train_df[fs1_all], y_tr, val_df[fs1_all], y_va)
    pd.DataFrame(tuning_logs).to_csv(METRICS_DIR / "hyperparameter_tuning.csv", index=False)

    # Evaluate Reference & Advanced models refit on Train+Val across FS1, FS3 (No-SW ablation), FS4 (Lean)
    comparison_rows: list[dict[str, Any]] = []
    test_preds = test_df[["ts", TARGET_COL, "sunlit_frac", "SYM_H", "SW_speed", "orb_phase_min", "pwr_lag_1", "pwr_lag_18"]].copy()

    # Non-parametric persistence baselines
    for b_name, pred_col in [("Naive_Persist_Lag1", "pwr_lag_1"), ("Orbital_Persist_Lag18", "pwr_lag_18")]:
        p_te = np.clip(test_df[pred_col].to_numpy(), 0.0, None)
        test_preds[f"pred_{b_name}"] = p_te
        m = compute_metrics(y_te, p_te, sunlit_train_mean)
        comparison_rows.append(
            {
                "model_id": b_name,
                "model_family": b_name,
                "feature_set": "Lag_18" if "Lag18" in b_name else "Lag_1",
                "n_features": 1,
                "best_config": "Non-parametric",
                **m,
                "train_time_s": 0.0,
                "infer_ms_per_1k": 0.01,
                "model_size_kb": 0.1,
            }
        )

    cv_estimators: dict[str, Any] = {}
    for fs_label, feats in [
        ("All_FS1", fs1_all),
        ("NoSW_FS3", fs3_nosw),
        ("Lean_FS4", fs4_lean),
    ]:
        for family, (cfg_str, base_est) in tuned_all.items():
            # Only fit Lean_FS4 for primary models; fit All_FS1 and NoSW_FS3 for all 4 families
            if fs_label == "Lean_FS4" and family not in ("Ridge", "HistGBR"):
                continue
            mdl = clone(base_est)
            t0 = time.perf_counter()
            mdl.fit(trainval_df[feats], y_trva)
            t_train = time.perf_counter() - t0

            t1 = time.perf_counter()
            p_te = np.clip(mdl.predict(test_df[feats]), 0.0, None)
            t_infer_ms_1k = ((time.perf_counter() - t1) / len(test_df)) * 1000.0 * 1000.0

            size_kb = len(pickle.dumps(mdl)) / 1024.0
            model_id = f"{family}_{fs_label}"
            test_preds[f"pred_{model_id}"] = p_te
            m = compute_metrics(y_te, p_te, sunlit_train_mean)
            comparison_rows.append(
                {
                    "model_id": model_id,
                    "model_family": family,
                    "feature_set": fs_label,
                    "n_features": len(feats),
                    "best_config": cfg_str,
                    **m,
                    "train_time_s": round(t_train, 4),
                    "infer_ms_per_1k": round(t_infer_ms_1k, 3),
                    "model_size_kb": round(size_kb, 1),
                }
            )
            if fs_label == "All_FS1":
                cv_estimators[family] = clone(base_est)

    comp_df = pd.DataFrame(comparison_rows).sort_values("rmse_W").reset_index(drop=True)

    # Stratified Test Evaluation by Operating Regime (Sunlit, Eclipse, Transition)
    regime_conds = {
        "Pure_Sunlit (frac=1)": test_preds["sunlit_frac"] == 1.0,
        "Pure_Eclipse (frac=0)": test_preds["sunlit_frac"] == 0.0,
        "Orbital_Transition (0<frac<1)": (test_preds["sunlit_frac"] > 0.0) & (test_preds["sunlit_frac"] < 1.0),
    }
    pred_cols = [c for c in test_preds.columns if c.startswith("pred_")]
    regime_rows = []
    for reg_name, mask in regime_conds.items():
        y_sub = test_preds.loc[mask, TARGET_COL].to_numpy()
        for p_col in pred_cols:
            m_id = p_col.replace("pred_", "")
            p_sub = test_preds.loc[mask, p_col].to_numpy()
            err = np.abs(y_sub - p_sub)
            regime_rows.append(
                {
                    "regime": reg_name,
                    "n_samples": int(mask.sum()),
                    "model_id": m_id,
                    "rmse_W": float(root_mean_squared_error(y_sub, p_sub)),
                    "mae_W": float(mean_absolute_error(y_sub, p_sub)),
                    "bias_W": float(np.mean(p_sub - y_sub)),
                    "p95_abs_err_W": float(np.percentile(err, 95)),
                }
            )
    regime_df = pd.DataFrame(regime_rows)

    # Secondary Expanding-Window CV across full dataset (covers May 10-12 G5 superstorm out-of-sample)
    oof_df = run_expanding_cv_purged(df, fs1_all, cv_estimators)
    storm_bins = {
        "Quiet (SYM_H > -30)": oof_df["SYM_H"] > -30.0,
        "Moderate (-100 < SYM_H <= -30)": (oof_df["SYM_H"] <= -30.0) & (oof_df["SYM_H"] > -100.0),
        "Intense (-250 < SYM_H <= -100)": (oof_df["SYM_H"] <= -100.0) & (oof_df["SYM_H"] > -250.0),
        "G5_Superstorm (SYM_H <= -250)": oof_df["SYM_H"] <= -250.0,
    }
    cv_storm_rows = []
    for st_name, mask in storm_bins.items():
        if mask.sum() == 0:
            continue
        y_sub = oof_df.loc[mask, TARGET_COL].to_numpy()
        for family in cv_estimators:
            p_sub = oof_df.loc[mask, f"pred_{family}"].to_numpy()
            cv_storm_rows.append(
                {
                    "storm_regime": st_name,
                    "n_oof_samples": int(mask.sum()),
                    "model_family": family,
                    "cv_rmse_W": float(root_mean_squared_error(y_sub, p_sub)),
                    "cv_mae_W": float(mean_absolute_error(y_sub, p_sub)),
                }
            )
    cv_storm_df = pd.DataFrame(cv_storm_rows)

    comp_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)
    regime_df.to_csv(METRICS_DIR / "regime_evaluation.csv", index=False)
    cv_storm_df.to_csv(METRICS_DIR / "cv_storm_evaluation.csv", index=False)
    test_preds.to_csv(METRICS_DIR / "test_predictions.csv", index=False)
    oof_df.to_csv(METRICS_DIR / "cv_oof_predictions.csv", index=False)

    summary = {
        "splits": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_range": f"{train_df['ts'].min()} -> {train_df['ts'].max()}",
            "val_range": f"{val_df['ts'].min()} -> {val_df['ts'].max()}",
            "test_range": f"{test_df['ts'].min()} -> {test_df['ts'].max()}",
        },
        "bayes_noise_floor": {
            "sunlit_train_mean_W": sunlit_train_mean,
            "sunlit_5m_noise_std_W": sunlit_train_std,
            "test_sunlit_proportion": p_sunlit_test,
            "theoretical_bayes_rmse_W": bayes_floor_rmse,
        },
        "tuned_configs": {k: v[0] for k, v in tuned_all.items()},
    }
    with open(METRICS_DIR / "modeling_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "comparison": comp_df,
        "regime": regime_df,
        "cv_storm": cv_storm_df,
        "test_preds": test_preds,
        "oof": oof_df,
        "summary": summary,
    }


if __name__ == "__main__":
    from config import DATA_PROCESSED

    fdf = pd.read_csv(DATA_PROCESSED / "features_5m.csv", parse_dates=["ts"])
    with open(METRICS_DIR / "feature_metadata.json", "r", encoding="utf-8") as f:
        fmeta = json.load(f)
    out = run_modeling_pipeline(fdf, fmeta)
    print(out["comparison"][["model_id", "rmse_W", "mae_W", "r2", "nrmse_sunlit_pct"]].to_string(index=False))
