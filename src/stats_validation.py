"""Section 6: Statistical Validation, Autocorrelation-Aware Hypothesis Testing, and Practical Significance."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from config import (
    METRICS_DIR,
    PRACTICAL_DELTA_W,
    RANDOM_SEED,
    STEPS_PER_ORBIT_5M,
    ensure_dirs,
)
from features import TARGET_COL


def newey_west_dm_test(
    e1: np.ndarray,
    e2: np.ndarray,
    loss: str = "squared",
    max_lag: int = STEPS_PER_ORBIT_5M,
) -> dict[str, float]:
    """Diebold-Mariano test with Newey-West Bartlett HAC variance for autocorrelated forecast errors.

    Positive DM statistic means model 1 has larger loss than model 2 (i.e., model 2 is better).
    """
    if loss == "squared":
        d = (e1 ** 2) - (e2 ** 2)
    elif loss == "absolute":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(f"Unsupported loss type: {loss}")

    n = len(d)
    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    gamma0 = float(np.dot(d_centered, d_centered) / n)
    var_hat = gamma0
    for k in range(1, max_lag + 1):
        weight = 1.0 - (k / (max_lag + 1.0))
        gamma_k = float(np.dot(d_centered[k:], d_centered[:-k]) / n)
        var_hat += 2.0 * weight * gamma_k

    var_hat = max(var_hat, 1e-16)
    se_mean = np.sqrt(var_hat / n)
    dm_stat = float(d_mean / se_mean)
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(dm_stat))))
    return {"mean_loss_diff": d_mean, "dm_stat": dm_stat, "p_value": p_val}


def moving_block_bootstrap_metrics(
    test_preds: pd.DataFrame,
    model_cols: list[str],
    block_len: int = STEPS_PER_ORBIT_5M,
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Moving-Block Bootstrap (block=18 steps=1 orbit) for 95% CIs on RMSE, MAE, and R2."""
    rng = np.random.default_rng(seed)
    n = len(test_preds)
    n_blocks = int(np.ceil(n / block_len))
    max_start = n - block_len

    y = test_preds[TARGET_COL].to_numpy()
    preds_mat = {c: test_preds[c].to_numpy() for c in model_cols}
    rmse_boot = {c: np.empty(n_boot) for c in model_cols}
    mae_boot = {c: np.empty(n_boot) for c in model_cols}
    r2_boot = {c: np.empty(n_boot) for c in model_cols}

    # Pre-generate block indices so all models share paired bootstrap draws
    idx_matrix = np.empty((n_boot, n), dtype=int)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        idx_matrix[b] = idx
        y_b = y[idx]
        for c in model_cols:
            p_b = preds_mat[c][idx]
            rmse_boot[c][b] = root_mean_squared_error(y_b, p_b)
            mae_boot[c][b] = mean_absolute_error(y_b, p_b)
            r2_boot[c][b] = r2_score(y_b, p_b)

    rows = []
    for c in model_cols:
        m_id = c.replace("pred_", "")
        p_full = preds_mat[c]
        rows.append(
            {
                "model_id": m_id,
                "rmse_W": float(root_mean_squared_error(y, p_full)),
                "rmse_ci_low": float(np.percentile(rmse_boot[c], 2.5)),
                "rmse_ci_high": float(np.percentile(rmse_boot[c], 97.5)),
                "mae_W": float(mean_absolute_error(y, p_full)),
                "mae_ci_low": float(np.percentile(mae_boot[c], 2.5)),
                "mae_ci_high": float(np.percentile(mae_boot[c], 97.5)),
                "r2": float(r2_score(y, p_full)),
                "r2_ci_low": float(np.percentile(r2_boot[c], 2.5)),
                "r2_ci_high": float(np.percentile(r2_boot[c], 97.5)),
            }
        )
    return pd.DataFrame(rows), rmse_boot


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Adjust p-values using the Holm-Bonferroni step-down procedure."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def run_statistical_validation(test_preds: pd.DataFrame) -> dict[str, Any]:
    """Run Section 6 statistical tests, bootstrap CIs, and practical significance classification."""
    ensure_dirs()
    y = test_preds[TARGET_COL].to_numpy()
    pred_cols = [c for c in test_preds.columns if c.startswith("pred_")]

    ci_df, rmse_boot = moving_block_bootstrap_metrics(test_preds, pred_cols)

    # Key pairwise comparisons: (Model_A [benchmark/baseline], Model_B [challenger])
    # Positive delta_RMSE = RMSE(A) - RMSE(B) > 0 means B outperforms A.
    pairs = [
        ("Naive_Persist_Lag1", "Ridge_All_FS1", "Ref vs Naive"),
        ("Naive_Persist_Lag1", "HistGBR_All_FS1", "Adv vs Naive"),
        ("Orbital_Persist_Lag18", "Ridge_All_FS1", "Ref vs Orbital Persist"),
        ("Orbital_Persist_Lag18", "HistGBR_All_FS1", "Adv vs Orbital Persist"),
        ("Ridge_All_FS1", "RandomForest_All_FS1", "Adv vs Reference"),
        ("Ridge_All_FS1", "MLP_All_FS1", "Adv vs Reference"),
        ("Ridge_All_FS1", "HistGBR_All_FS1", "Adv vs Reference"),
        ("RandomForest_All_FS1", "HistGBR_All_FS1", "Adv vs Adv"),
        ("MLP_All_FS1", "HistGBR_All_FS1", "Adv vs Adv"),
        ("MLP_All_FS1", "RandomForest_All_FS1", "Adv vs Adv"),
        # Space Weather Ablation (NoSW vs All)
        ("Ridge_NoSW_FS3", "Ridge_All_FS1", "SW Ablation (Ridge)"),
        ("RandomForest_NoSW_FS3", "RandomForest_All_FS1", "SW Ablation (RF)"),
        ("MLP_NoSW_FS3", "MLP_All_FS1", "SW Ablation (MLP)"),
        ("HistGBR_NoSW_FS3", "HistGBR_All_FS1", "SW Ablation (HistGBR)"),
        # Lean vs All
        ("HistGBR_All_FS1", "HistGBR_Lean_FS4", "Feature Selection (HistGBR)"),
    ]

    test_rows = []
    for m_a, m_b, category in pairs:
        col_a, col_b = f"pred_{m_a}", f"pred_{m_b}"
        e_a = y - test_preds[col_a].to_numpy()
        e_b = y - test_preds[col_b].to_numpy()

        dm_sq = newey_west_dm_test(e_a, e_b, loss="squared")
        dm_abs = newey_west_dm_test(e_a, e_b, loss="absolute")
        w_stat, w_p = stats.wilcoxon(np.abs(e_a), np.abs(e_b), zero_method="wilcox")

        delta_rmse = float(root_mean_squared_error(y, test_preds[col_a]) - root_mean_squared_error(y, test_preds[col_b]))
        boot_diff = rmse_boot[col_a] - rmse_boot[col_b]
        ci_low, ci_high = float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))

        test_rows.append(
            {
                "category": category,
                "model_A": m_a,
                "model_B": m_b,
                "delta_rmse_A_minus_B_W": delta_rmse,
                "delta_rmse_ci95_low": ci_low,
                "delta_rmse_ci95_high": ci_high,
                "dm_sq_stat": dm_sq["dm_stat"],
                "dm_sq_p": dm_sq["p_value"],
                "dm_abs_stat": dm_abs["dm_stat"],
                "dm_abs_p": dm_abs["p_value"],
                "wilcoxon_stat": float(w_stat),
                "wilcoxon_p": float(w_p),
            }
        )

    tests_df = pd.DataFrame(test_rows)
    tests_df["dm_sq_p_holm"] = holm_bonferroni(tests_df["dm_sq_p"].tolist())
    tests_df["wilcoxon_p_holm"] = holm_bonferroni(tests_df["wilcoxon_p"].tolist())

    verdicts = []
    for _, r in tests_df.iterrows():
        stat_sig = r["dm_sq_p_holm"] < 0.05
        prac_sig = abs(r["delta_rmse_A_minus_B_W"]) >= PRACTICAL_DELTA_W
        if stat_sig and prac_sig:
            v = "Statistically & Practically Significant"
        elif stat_sig and not prac_sig:
            v = "Statistically Significant, Practically Negligible"
        else:
            v = "Not Significant (Statistically or Practically)"
        verdicts.append(v)
    tests_df["verdict"] = verdicts

    # Build full pairwise DM matrix for main models (for Fig 11 heatmap)
    main_models = [
        "Naive_Persist_Lag1",
        "Orbital_Persist_Lag18",
        "Ridge_All_FS1",
        "MLP_All_FS1",
        "RandomForest_All_FS1",
        "HistGBR_All_FS1",
    ]
    dm_matrix = pd.DataFrame(index=main_models, columns=main_models, dtype=float)
    for m_a in main_models:
        e_a = y - test_preds[f"pred_{m_a}"].to_numpy()
        for m_b in main_models:
            if m_a == m_b:
                dm_matrix.loc[m_a, m_b] = 0.0
            else:
                e_b = y - test_preds[f"pred_{m_b}"].to_numpy()
                dm_matrix.loc[m_a, m_b] = newey_west_dm_test(e_a, e_b, loss="squared")["dm_stat"]

    ci_df.to_csv(METRICS_DIR / "bootstrap_cis.csv", index=False)
    tests_df.to_csv(METRICS_DIR / "statistical_tests_table.csv", index=False)
    dm_matrix.to_csv(METRICS_DIR / "dm_pairwise_matrix.csv")

    payload = {
        "hypotheses": {
            "H0_model_parity": "E[L(e_modelA,t) - L(e_modelB,t)] = 0 (equal predictive accuracy under HAC)",
            "H1_model_parity": "E[L(e_modelA,t) - L(e_modelB,t)] != 0",
            "H0_sw_ablation": "E[L(e_NoSW,t) - L(e_All,t)] = 0 (space weather features add no predictive gain)",
            "practical_threshold_W": PRACTICAL_DELTA_W,
            "bootstrap_block_len_steps": STEPS_PER_ORBIT_5M,
            "bootstrap_draws": 2000,
        },
        "bootstrap_cis": ci_df.to_dict(orient="records"),
        "pairwise_tests": tests_df.to_dict(orient="records"),
    }
    with open(METRICS_DIR / "statistical_validation.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return {"ci_df": ci_df, "tests_df": tests_df, "dm_matrix": dm_matrix, "payload": payload}


if __name__ == "__main__":
    tp = pd.read_csv(METRICS_DIR / "test_predictions.csv", parse_dates=["ts"])
    res = run_statistical_validation(tp)
    print(res["tests_df"][["category", "model_A", "model_B", "delta_rmse_A_minus_B_W", "dm_sq_p_holm", "verdict"]].to_string(index=False))
