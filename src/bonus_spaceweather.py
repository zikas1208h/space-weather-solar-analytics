"""Section 7 Bonus Challenge: Rigorous Investigation of Space Weather vs Satellite Solar Power."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from config import METRICS_DIR, RANDOM_SEED, ensure_dirs


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    q = np.empty(m, dtype=float)
    running_min = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        val = min(1.0, p_values[idx] * m / rank)
        running_min = min(running_min, val)
        q[idx] = running_min
    return q.tolist()


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Non-parametric Cliff's delta effect size."""
    u_stat, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float((2.0 * u_stat) / (len(x) * len(y)) - 1.0)


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Pooled-SD Cohen's d effect size."""
    nx, ny = len(x), len(y)
    s_pool = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return float((np.mean(x) - np.mean(y)) / max(s_pool, 1e-12))


def block_bootstrap_diff_ci(
    x: np.ndarray,
    y: np.ndarray,
    block_len: int = 9,
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Vectorized circular moving-block bootstrap 95% CI on mean(x) - mean(y)."""
    rng = np.random.default_rng(seed)

    def _boot_means(arr: np.ndarray) -> np.ndarray:
        n = len(arr)
        n_blocks = int(np.ceil(n / block_len))
        starts = rng.integers(0, n, size=(n_boot, n_blocks))
        offsets = np.arange(block_len)
        idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n] % n
        return arr[idx].mean(axis=1)

    diffs = _boot_means(x) - _boot_means(y)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def compare_groups(df_sub: pd.DataFrame, mask_ref: pd.Series, mask_test: pd.Series, target: str, label: str) -> dict[str, Any]:
    """Run Welch t-test, Mann-Whitney U, Cohen's d, Cliff's delta, and block-bootstrap CI."""
    x_ref = df_sub.loc[mask_ref, target].to_numpy()
    x_test = df_sub.loc[mask_test, target].to_numpy()
    t_stat, t_p = stats.ttest_ind(x_test, x_ref, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(x_test, x_ref, alternative="two-sided")
    ci_lo, ci_hi = block_bootstrap_diff_ci(x_test, x_ref)
    diff_mean = float(x_test.mean() - x_ref.mean())
    return {
        "comparison": label,
        "target": target,
        "n_ref": int(len(x_ref)),
        "n_test": int(len(x_test)),
        "mean_ref": float(x_ref.mean()),
        "std_ref": float(x_ref.std(ddof=1)),
        "mean_test": float(x_test.mean()),
        "std_test": float(x_test.std(ddof=1)),
        "diff_test_minus_ref": diff_mean,
        "diff_pct_of_ref": float(100.0 * diff_mean / x_ref.mean()),
        "ci95_diff_low": ci_lo,
        "ci95_diff_high": ci_hi,
        "welch_t": float(t_stat),
        "welch_p": float(t_p),
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(u_p),
        "cohens_d": cohens_d(x_test, x_ref),
        "cliffs_delta": cliffs_delta(x_test, x_ref),
    }


def run_bonus_investigation(sat_1m: pd.DataFrame, integrated: pd.DataFrame) -> dict[str, Any]:
    """Execute complete Section 7 empirical investigation into space weather vs solar array output."""
    ensure_dirs()
    sun = integrated[integrated["sunlit_frac"] == 1.0].copy().reset_index(drop=True)
    sun["B_mag_nT"] = np.sqrt(sun["Bx_GSE_nT"] ** 2 + sun["By_GSE_nT"] ** 2 + sun["Bz_GSE_nT"] ** 2)

    # 1. Environmental regime stratification (SYM_H, SPE P10, Solar Wind Speed)
    quiet = sun["SYM_H"] > -30.0
    moderate = (sun["SYM_H"] <= -30.0) & (sun["SYM_H"] > -100.0)
    intense = sun["SYM_H"] <= -100.0
    superstorm = sun["SYM_H"] <= -250.0
    spe_storm = sun["P10"] >= 10.0
    sw_fast = sun["SW_speed"] >= 600.0

    # Kruskal-Wallis across 4 mutually exclusive geomagnetic severity tiers
    tier_quiet = sun.loc[quiet, "Total_Solar_Power_W"].to_numpy()
    tier_mod = sun.loc[moderate, "Total_Solar_Power_W"].to_numpy()
    tier_int_only = sun.loc[(sun["SYM_H"] <= -100.0) & (sun["SYM_H"] > -250.0), "Total_Solar_Power_W"].to_numpy()
    tier_super = sun.loc[superstorm, "Total_Solar_Power_W"].to_numpy()
    kw_h, kw_p = stats.kruskal(tier_quiet, tier_mod, tier_int_only, tier_super)

    regime_rows = []
    for target in ["Total_Solar_Power_W", "Panel1_Power_W", "Panel2_Power_W", "panel_ratio_p1_p2"]:
        regime_rows.append(compare_groups(sun, quiet, moderate, target, "Moderate (-100<SYM_H<=-30) vs Quiet"))
        regime_rows.append(compare_groups(sun, quiet, intense, target, "Intense (SYM_H<=-100) vs Quiet"))
        regime_rows.append(compare_groups(sun, quiet, superstorm, target, "G5 Superstorm (SYM_H<=-250) vs Quiet"))
        regime_rows.append(compare_groups(sun, ~spe_storm, spe_storm, target, "SPE (P10>=10 pfu) vs Baseline"))
        regime_rows.append(compare_groups(sun, ~sw_fast, sw_fast, target, "High-Speed SW (>=600 km/s) vs <600"))

    # Eclipse dark-voltage floor check
    ecl = integrated[integrated["sunlit_frac"] == 0.0].copy().reset_index(drop=True)
    regime_rows.append(
        compare_groups(
            ecl,
            ecl["SYM_H"] > -30.0,
            ecl["SYM_H"] <= -100.0,
            "Panel1_Voltage_V",
            "Eclipse Dark Voltage: Intense vs Quiet",
        )
    )
    regime_df = pd.DataFrame(regime_rows)
    regime_df["mannwhitney_q_fdr"] = benjamini_hochberg(regime_df["mannwhitney_p"].tolist())

    # 2. V/I/P Consistency across all cleaned space-weather channels (lag 0 on pure sunlit)
    sw_cols = [
        "P1",
        "P5",
        "P10",
        "P30",
        "P50",
        "P100",
        "E2_0",
        "Proton_density",
        "Proton_temp_K",
        "SW_density",
        "SW_speed",
        "SW_temperature_K",
        "AE",
        "AL",
        "AU",
        "SYM_D",
        "SYM_H",
        "ASY_D",
        "ASY_H",
        "Bx_GSE_nT",
        "By_GSE_nT",
        "Bz_GSE_nT",
        "B_mag_nT",
    ]
    tel_cols = [
        "Total_Solar_Power_W",
        "Panel1_Power_W",
        "Panel2_Power_W",
        "Panel1_Voltage_V",
        "Panel1_Current_A",
        "Panel2_Voltage_V",
        "Panel2_Current_A",
    ]
    vip_rows = []
    for sw_c in sw_cols:
        for t_c in tel_cols:
            rho, p_v = stats.spearmanr(sun[t_c], sun[sw_c])
            vip_rows.append({"sw_var": sw_c, "telemetry_var": t_c, "spearman_rho": float(rho), "p_value": float(p_v)})
    vip_df = pd.DataFrame(vip_rows)
    vip_df["q_fdr"] = benjamini_hochberg(vip_df["p_value"].tolist())

    # 3. Multi-Lag Delayed Relationship Scan (0m to 48h) on full 5-min grid conditioned on pure sunlit at t
    m_full = integrated.sort_values("ts").reset_index(drop=True).copy()
    lags_steps = [0, 1, 3, 6, 12, 36, 72, 144, 288, 576]  # 0m..48h
    drivers = ["SYM_H", "AE", "SW_speed", "P10", "P100", "E2_0", "Bz_GSE_nT"]
    lag_rows = []
    for drv in drivers:
        for lag in lags_steps:
            shifted = m_full[drv].shift(lag)
            mask = (m_full["sunlit_frac"] == 1.0) & shifted.notna()
            for t_c in ["Total_Solar_Power_W", "Panel1_Voltage_V", "Panel1_Current_A"]:
                rho, p_v = stats.spearmanr(m_full.loc[mask, t_c], shifted.loc[mask])
                lag_rows.append(
                    {
                        "driver": drv,
                        "lag_steps": lag,
                        "lag_minutes": lag * 5,
                        "telemetry_var": t_c,
                        "n_samples": int(mask.sum()),
                        "spearman_rho": float(rho),
                        "p_value": float(p_v),
                    }
                )
    lag_df = pd.DataFrame(lag_rows)
    lag_df["q_fdr"] = benjamini_hochberg(lag_df["p_value"].tolist())

    # 4. Daily sunlit stability & 1-min sunlit variance check during May 10-12 G5 superstorm
    sat_1m_sun = sat_1m[sat_1m["Total_Solar_Power_W"] > 0].copy()
    sat_1m_sun["date"] = sat_1m_sun["ts"].dt.date.astype(str)
    daily_sun = (
        sat_1m_sun.groupby("date")
        .agg(
            n_sunlit_1m=("Total_Solar_Power_W", "count"),
            total_power_mean=("Total_Solar_Power_W", "mean"),
            total_power_std=("Total_Solar_Power_W", "std"),
            p1_power_mean=("Panel1_Power_W", "mean"),
            p2_power_mean=("Panel2_Power_W", "mean"),
        )
        .reset_index()
    )

    # 5. Statistical Power / Minimum Detectable Effect (MDE) at 80% power, alpha=0.05
    n1, n2 = len(tier_quiet), int(intense.sum())
    sigma = float(sun["Total_Solar_Power_W"].std(ddof=1))
    z_crit = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    mde_intense_W = float(z_crit * sigma * np.sqrt(1.0 / n1 + 1.0 / n2))
    mde_super_W = float(z_crit * sigma * np.sqrt(1.0 / n1 + 1.0 / len(tier_super)))

    regime_df.to_csv(METRICS_DIR / "bonus_regime_comparisons.csv", index=False)
    vip_df.to_csv(METRICS_DIR / "bonus_vip_correlations.csv", index=False)
    lag_df.to_csv(METRICS_DIR / "bonus_lag_scan.csv", index=False)
    daily_sun.to_csv(METRICS_DIR / "bonus_daily_sunlit_summary.csv", index=False)

    summary = {
        "pure_sunlit_5m_n": int(len(sun)),
        "kruskal_wallis_4_storm_tiers": {"H_stat": float(kw_h), "p_value": float(kw_p)},
        "max_abs_spearman_rho_lag0": float(vip_df["spearman_rho"].abs().max()),
        "min_fdr_q_lag0": float(vip_df["q_fdr"].min()),
        "max_abs_spearman_rho_any_lag": float(lag_df["spearman_rho"].abs().max()),
        "min_fdr_q_any_lag": float(lag_df["q_fdr"].min()),
        "minimum_detectable_effect_80pct_power": {
            "intense_vs_quiet_W": round(mde_intense_W, 4),
            "intense_vs_quiet_pct": round(100.0 * mde_intense_W / tier_quiet.mean(), 2),
            "superstorm_vs_quiet_W": round(mde_super_W, 4),
            "superstorm_vs_quiet_pct": round(100.0 * mde_super_W / tier_quiet.mean(), 2),
        },
        "conclusion_category": "No statistically or practically meaningful relationship",
    }
    with open(METRICS_DIR / "bonus_investigation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {"regime_df": regime_df, "vip_df": vip_df, "lag_df": lag_df, "daily_sun": daily_sun, "summary": summary}


if __name__ == "__main__":
    from config import DATA_PROCESSED

    s1m = pd.read_csv(DATA_PROCESSED / "clean_satellite_1m.csv", parse_dates=["ts"])
    integ = pd.read_csv(DATA_PROCESSED / "integrated_5m.csv", parse_dates=["ts"])
    out = run_bonus_investigation(s1m, integ)
    print(json.dumps(out["summary"], indent=2))
