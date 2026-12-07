"""Section 3: Feature Engineering, Distribution Scaling, Feature Selection, and Complexity Analysis."""

from __future__ import annotations

import json
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    DATA_PROCESSED,
    METRICS_DIR,
    RANDOM_SEED,
    TRAIN_END,
    VAL_END,
    ensure_dirs,
)

TARGET_COL = "Total_Solar_Power_W"


def estimate_orbital_period_train_only(sat_1m: pd.DataFrame) -> dict[str, Any]:
    """Estimate orbital period T0 strictly on the training split (no test leakage)."""
    train_sat = sat_1m[sat_1m["ts"] < pd.Timestamp(TRAIN_END)].copy().reset_index(drop=True)
    sunlit = (train_sat["Total_Solar_Power_W"] > 0).astype(int)
    starts = train_sat.index[sunlit.diff() == 1].to_numpy()
    orbit_idx = np.arange(len(starts))
    slope, intercept, r_val, _, _ = stats.linregress(orbit_idx, starts)

    # FFT spectral check on 1-min train signal
    sig = train_sat["Total_Solar_Power_W"].to_numpy()
    sig_centered = sig - sig.mean()
    freqs = np.fft.rfftfreq(len(sig_centered), d=1.0)  # cycles per minute
    power_spec = np.abs(np.fft.rfft(sig_centered)) ** 2
    valid = freqs > 0
    peak_freq = freqs[valid][np.argmax(power_spec[valid])]
    fft_period_min = float(1.0 / peak_freq)

    return {
        "n_train_orbits": int(len(starts)),
        "estimated_period_min": float(slope),
        "phase_intercept_min": float(intercept),
        "onset_regression_r2": float(r_val ** 2),
        "fft_peak_period_min": fft_period_min,
    }


def engineer_features(integrated: pd.DataFrame, period_min: float) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Create strictly causal, leak-free engineered features across 3 physical groups."""
    df = integrated.sort_values("ts").reset_index(drop=True).copy()
    t_min = (df["ts"] - df["ts"].iloc[0]).dt.total_seconds() / 60.0

    # Group A: Orbital Cycle Harmonics (known deterministically from ephemeris/time)
    group_a: list[str] = []
    df["orb_phase_min"] = t_min % period_min
    group_a.append("orb_phase_min")
    for k in (1, 2, 3):
        s_col = f"orb_sin_{k}"
        c_col = f"orb_cos_{k}"
        df[s_col] = np.sin(2.0 * np.pi * k * t_min / period_min)
        df[c_col] = np.cos(2.0 * np.pi * k * t_min / period_min)
        group_a.extend([s_col, c_col])

    # Group B: Strictly Causal Lagged & Rolling Telemetry (all <= t - 5 min)
    group_b: list[str] = []
    for lag in (1, 2, 3, 9, 17, 18, 19, 36):
        col = f"pwr_lag_{lag}"
        df[col] = df[TARGET_COL].shift(lag)
        group_b.append(col)

    df["v1_lag_1"] = df["Panel1_Voltage_V"].shift(1)
    df["v2_lag_1"] = df["Panel2_Voltage_V"].shift(1)
    df["i1_lag_1"] = df["Panel1_Current_A"].shift(1)
    df["i2_lag_1"] = df["Panel2_Current_A"].shift(1)
    df["panel_ratio_lag_1"] = (df["Panel1_Power_W"] / (df[TARGET_COL] + 1e-6)).shift(1)
    df["pwr_roll_mean_3"] = df[TARGET_COL].shift(1).rolling(3).mean()
    df["pwr_roll_std_6"] = df[TARGET_COL].shift(1).rolling(6).std()
    df["pwr_roll_mean_18"] = df[TARGET_COL].shift(1).rolling(18).mean()
    df["pwr_diff_1"] = df["pwr_lag_1"] - df["pwr_lag_2"]
    group_b.extend(
        [
            "v1_lag_1",
            "v2_lag_1",
            "i1_lag_1",
            "i2_lag_1",
            "panel_ratio_lag_1",
            "pwr_roll_mean_3",
            "pwr_roll_std_6",
            "pwr_roll_mean_18",
            "pwr_diff_1",
        ]
    )

    # Group C: Cleaned & Physics-Derived Space Weather Features
    df["log_P1"] = np.log1p(df["P1"].clip(lower=0.0))
    df["log_P10"] = np.log1p(df["P10"].clip(lower=0.0))
    df["log_P100"] = np.log1p(df["P100"].clip(lower=0.0))
    df["log_E2_0"] = np.log1p(df["E2_0"].clip(lower=0.0))
    df["log_SW_temp"] = np.log1p(df["SW_temperature_K"].clip(lower=0.0))
    df["B_mag_nT"] = np.sqrt(df["Bx_GSE_nT"] ** 2 + df["By_GSE_nT"] ** 2 + df["Bz_GSE_nT"] ** 2)
    df["Bz_south_nT"] = (-df["Bz_GSE_nT"]).clip(lower=0.0)
    # Solar wind dynamic pressure P_dyn [nPa] = 1.6726e-6 * n_p [cm^-3] * V^2 [km/s]^2
    df["P_dyn_nPa"] = 1.6726e-6 * df["SW_density"] * (df["SW_speed"] ** 2)
    df["SYM_H_lag_12"] = df["SYM_H"].shift(12)
    df["SYM_H_min_36"] = df["SYM_H"].rolling(36).min()

    group_c = [
        "log_P1",
        "log_P10",
        "log_P100",
        "log_E2_0",
        "SYM_H",
        "AE",
        "SW_speed",
        "SW_density",
        "log_SW_temp",
        "ASY_H",
        "B_mag_nT",
        "Bz_south_nT",
        "P_dyn_nPa",
        "SYM_H_lag_12",
        "SYM_H_min_36",
    ]

    # Drop warm-up rows (first 36 epochs = 3 hours) so all lags/rolling features are complete
    df = df.dropna().reset_index(drop=True)
    groups = {"orbital": group_a, "telemetry_lags": group_b, "space_weather": group_c}
    return df, groups


def evaluate_feature_sets_on_val(
    df: pd.DataFrame, groups: dict[str, list[str]]
) -> tuple[dict[str, list[str]], pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], pd.DataFrame]:
    """Compare FS1..FS4 on Train/Validation ONLY (zero Test peeking) and benchmark complexity."""
    train_df = df[df["ts"] < pd.Timestamp(TRAIN_END)].copy()
    val_df = df[(df["ts"] >= pd.Timestamp(TRAIN_END)) & (df["ts"] < pd.Timestamp(VAL_END))].copy()
    y_tr = train_df[TARGET_COL].to_numpy()
    y_va = val_df[TARGET_COL].to_numpy()

    fs1_all = groups["orbital"] + groups["telemetry_lags"] + groups["space_weather"]
    fs3_no_sw = groups["orbital"] + groups["telemetry_lags"]

    # FS2: Collinearity pruning (|r| > 0.90) + Mutual Information top-k on Train
    t_corr0 = time.perf_counter()
    corr_mat = train_df[fs1_all].corr().abs()
    upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
    collinear_dropped = [col for col in upper.columns if (upper[col] > 0.90).any()]
    pruned_pool = [c for c in fs1_all if c not in collinear_dropped]
    t_corr = (time.perf_counter() - t_corr0) * 1000.0

    t_mi0 = time.perf_counter()
    mi_scores = mutual_info_regression(train_df[pruned_pool], y_tr, random_state=RANDOM_SEED)
    t_mi = (time.perf_counter() - t_mi0) * 1000.0
    mi_df = (
        pd.DataFrame({"feature": pruned_pool, "mutual_info": mi_scores})
        .sort_values("mutual_info", ascending=False)
        .reset_index(drop=True)
    )
    fs2_filter = mi_df.head(18)["feature"].tolist()

    # FS4: Permutation importance on Validation using HistGBR fit on Train
    hgbr_fs1 = HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.05, random_state=RANDOM_SEED)
    hgbr_fs1.fit(train_df[fs1_all], y_tr)
    t_perm0 = time.perf_counter()
    perm = permutation_importance(
        hgbr_fs1,
        val_df[fs1_all],
        y_va,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=RANDOM_SEED,
    )
    t_perm = (time.perf_counter() - t_perm0) * 1000.0

    perm_df = (
        pd.DataFrame(
            {
                "feature": fs1_all,
                "perm_rmse_drop_W": perm.importances_mean,
                "perm_std_W": perm.importances_std,
                "group": [
                    "Orbital"
                    if f in groups["orbital"]
                    else ("Telemetry Lag" if f in groups["telemetry_lags"] else "Space Weather")
                    for f in fs1_all
                ],
            }
        )
        .sort_values("perm_rmse_drop_W", ascending=False)
        .reset_index(drop=True)
    )
    fs4_perm = perm_df.loc[perm_df["perm_rmse_drop_W"] > 0.0005, "feature"].tolist()
    if len(fs4_perm) < 6:
        fs4_perm = perm_df.head(10)["feature"].tolist()

    feature_sets = {
        "FS1_All_Engineered": fs1_all,
        "FS2_Filter_Corr_MI": fs2_filter,
        "FS3_NoSW_Tel_Orb": fs3_no_sw,
        "FS4_Perm_Lean": fs4_perm,
    }

    # Evaluate each feature set on Validation with both Ridge and HistGBR
    fs_rows = []
    for fs_name, cols in feature_sets.items():
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        ridge.fit(train_df[cols], y_tr)
        p_r = np.clip(ridge.predict(val_df[cols]), 0.0, None)

        hgbr = HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.05, random_state=RANDOM_SEED)
        hgbr.fit(train_df[cols], y_tr)
        p_h = np.clip(hgbr.predict(val_df[cols]), 0.0, None)

        fs_rows.append(
            {
                "feature_set": fs_name,
                "n_features": len(cols),
                "ridge_val_rmse": float(root_mean_squared_error(y_va, p_r)),
                "ridge_val_mae": float(mean_absolute_error(y_va, p_r)),
                "ridge_val_r2": float(r2_score(y_va, p_r)),
                "histgbr_val_rmse": float(root_mean_squared_error(y_va, p_h)),
                "histgbr_val_mae": float(mean_absolute_error(y_va, p_h)),
                "histgbr_val_r2": float(r2_score(y_va, p_h)),
            }
        )
    fs_comp_df = pd.DataFrame(fs_rows)

    complexity_rows = [
        {
            "stage": "Collinearity Filter (Pearson)",
            "time_complexity": "O(N * F^2)",
            "space_complexity": "O(F^2)",
            "runtime_ms": round(t_corr, 2),
            "notes": f"Dropped {len(collinear_dropped)} redundant features (|r|>0.90)",
        },
        {
            "stage": "Mutual Information Ranking",
            "time_complexity": "O(F * N log N)",
            "space_complexity": "O(N)",
            "runtime_ms": round(t_mi, 2),
            "notes": f"Scored {len(pruned_pool)} post-filter features",
        },
        {
            "stage": "Permutation Importance (R=10)",
            "time_complexity": "O(R * F * T_infer)",
            "space_complexity": "O(N_val * F)",
            "runtime_ms": round(t_perm, 2),
            "notes": f"Selected {len(fs4_perm)} features on Validation",
        },
    ]
    return feature_sets, fs_comp_df, perm_df, pd.DataFrame(complexity_rows), collinear_dropped, mi_df


def run_feature_pipeline(sat_1m: pd.DataFrame, integrated: pd.DataFrame) -> dict[str, Any]:
    """Execute full Section 3 feature engineering, selection, and complexity benchmarking."""
    ensure_dirs()
    tracemalloc.start()
    t0 = time.perf_counter()

    period_info = estimate_orbital_period_train_only(sat_1m)
    # Snap train-only OLS period (89.9998 min) to 0.01 min precision (90.00 min, matching train-only FFT peak)
    # so phase modulo arithmetic does not drift across histogram bin boundaries between Train and Test.
    period_for_features = round(period_info["estimated_period_min"], 2)
    period_info["snapped_period_min"] = period_for_features
    feat_df, groups = engineer_features(integrated, period_for_features)
    t_eng_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    (
        feature_sets,
        fs_comp_df,
        perm_df,
        sel_complexity_df,
        collinear_dropped,
        mi_df,
    ) = evaluate_feature_sets_on_val(feat_df, groups)

    # Skewness audit before/after log1p
    skew_pairs = [
        ("P1", "log_P1"),
        ("P10", "log_P10"),
        ("P100", "log_P100"),
        ("E2_0", "log_E2_0"),
        ("SW_temperature_K", "log_SW_temp"),
    ]
    skew_summary = [
        {
            "raw_col": r,
            "raw_skewness": float(integrated[r].skew()),
            "transformed_col": t,
            "transformed_skewness": float(feat_df[t].skew()),
        }
        for r, t in skew_pairs
    ]

    eng_row = pd.DataFrame(
        [
            {
                "stage": "Feature Engineering (Orbital + Lags + SW)",
                "time_complexity": "O(N * F)",
                "space_complexity": "O(N * F)",
                "runtime_ms": round(t_eng_ms, 2),
                "notes": f"Generated {sum(len(v) for v in groups.values())} predictors across {len(feat_df)} rows",
            }
        ]
    )
    complexity_df = pd.concat([eng_row, sel_complexity_df], ignore_index=True)
    complexity_df["eng_peak_ram_mb"] = round(peak_bytes / (1024 * 1024), 2)

    feat_df.to_csv(DATA_PROCESSED / "features_5m.csv", index=False)
    fs_comp_df.to_csv(METRICS_DIR / "feature_selection.csv", index=False)
    perm_df.to_csv(METRICS_DIR / "permutation_importance.csv", index=False)
    mi_df.to_csv(METRICS_DIR / "mutual_information.csv", index=False)
    complexity_df.to_csv(METRICS_DIR / "complexity_benchmark.csv", index=False)

    meta = {
        "orbital_period_train_only": period_info,
        "feature_groups": groups,
        "feature_sets": feature_sets,
        "collinear_dropped": collinear_dropped,
        "skewness_before_after": skew_summary,
        "n_modeling_rows": int(len(feat_df)),
    }
    with open(METRICS_DIR / "feature_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {"features_df": feat_df, "meta": meta, "fs_comp": fs_comp_df, "perm": perm_df, "complexity": complexity_df}


if __name__ == "__main__":
    sat = pd.read_csv(DATA_PROCESSED / "clean_satellite_1m.csv", parse_dates=["ts"])
    integ = pd.read_csv(DATA_PROCESSED / "integrated_5m.csv", parse_dates=["ts"])
    res = run_feature_pipeline(sat, integ)
    print(res["fs_comp"].to_string(index=False))
