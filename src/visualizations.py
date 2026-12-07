"""Generate 14 publication-grade (300 DPI) figures for the report, notebook, and presentation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from config import (
    DATA_PROCESSED,
    DPI,
    FIGURES_DIR,
    METRICS_DIR,
    PALETTE,
    PRACTICAL_DELTA_W,
    ensure_dirs,
)
from features import TARGET_COL

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
    }
)


def _save(fig: plt.Figure, filename: str) -> Path:
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def make_fig01_raw_data_audit(data_audit: dict[str, Any], clean_tbl: pd.DataFrame) -> None:
    """Fig 01: Space weather data quality audit & lag-0 alignment verification."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Sentinel & missing values repaired per column
    df_p = clean_tbl[clean_tbl["missing_on_grid"] > 0].copy()
    df_p = df_p.sort_values("missing_on_grid", ascending=True)
    colors = [PALETTE["red"] if "Dropped" in a else PALETTE["sky"] for a in df_p["action"]]
    axes[0].barh(df_p["column"], df_p["missing_on_grid"], color=colors, edgecolor="none")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Corrupted / Missing Epochs on 5-min Grid (log scale)")
    axes[0].set_title("Space Weather Data Quality Issues Repaired")
    for idx, (_, row) in enumerate(df_p.iterrows()):
        axes[0].text(row["missing_on_grid"] * 1.12, idx, f"{int(row['missing_on_grid'])} ({row['action'].split('(')[0].strip()})", va="center", fontsize=8.5)
    axes[0].set_xlim(1, 35000)

    # Right: Lag-correlation verification (Proton_density vs SW_density post-row 5000)
    lag_map = data_audit["spaceweather"]["proton_vs_sw_density_post5000_lag_corr"]
    lags = [int(k) for k in lag_map.keys()]
    corrs = [lag_map[str(k)] for k in lags]
    bar_colors = [PALETTE["teal"] if k == 0 else PALETTE["slate"] for k in lags]
    axes[1].bar([f"{k*5:+d}m" if k != 0 else "0m" for k in lags], corrs, color=bar_colors, width=0.6)
    axes[1].set_ylim(0.55, 0.90)
    axes[1].set_xlabel("Time Shift Between Proton_density & SW_density")
    axes[1].set_ylabel("Pearson Correlation (post-row 5,000)")
    axes[1].set_title("Timestamp Alignment Check: Peak at Lag 0 (No Row Shift)")
    for i, v in enumerate(corrs):
        axes[1].text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold" if lags[i] == 0 else "normal")

    fig.suptitle("Section 2: Data Forensics, Sentinel Cleaning & Timestamp Synchronization", fontsize=13, fontweight="bold", y=1.02)
    _save(fig, "fig01_raw_data_audit.png")


def make_fig02_orbital_cycle_and_panels(sat_1m: pd.DataFrame) -> None:
    """Fig 02: 6-hour zoom of 1-min Panel 1 & Panel 2 power + orbital phase profile."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    zoom = sat_1m.iloc[:360].copy()  # First 6 hours (4 full 90-min orbits)
    axes[0].plot(zoom["ts"], zoom["Total_Solar_Power_W"], label="Total Power (W)", color=PALETTE["navy"], lw=1.6)
    axes[0].plot(zoom["ts"], zoom["Panel1_Power_W"], label="Panel 1 (W)", color=PALETTE["blue"], lw=1.1, alpha=0.85)
    axes[0].plot(zoom["ts"], zoom["Panel2_Power_W"], label="Panel 2 (W)", color=PALETTE["teal"], lw=1.1, alpha=0.85)
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[0].set_xlabel("UTC Time (2024-05-01, first 6 hours)")
    axes[0].set_ylabel("Power Output (W)")
    axes[0].set_title("1-Min Solar Array Telemetry: 90-Min LEO Square-Wave Cycle")
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)

    # Orbital phase profile across all 432 orbits
    s = sat_1m.copy()
    s["phase_min"] = (np.arange(len(s)) - 0.7066) % 90.0
    s["bin"] = pd.cut(s["phase_min"], bins=np.linspace(0, 90, 19))
    prof = s.groupby("bin", observed=False).agg(
        total_mean=("Total_Solar_Power_W", "mean"),
        total_std=("Total_Solar_Power_W", "std"),
        p1_mean=("Panel1_Power_W", "mean"),
        p2_mean=("Panel2_Power_W", "mean"),
    ).reset_index()
    centers = np.linspace(2.5, 87.5, 18)
    axes[1].errorbar(centers, prof["total_mean"], yerr=prof["total_std"], fmt="-o", color=PALETTE["navy"], capsize=3, label="Total Power (mean ± 1σ)")
    axes[1].plot(centers, prof["p1_mean"], "--s", color=PALETTE["blue"], markersize=4, label="Panel 1 mean")
    axes[1].plot(centers, prof["p2_mean"], "--^", color=PALETTE["teal"], markersize=4, label="Panel 2 mean")
    axes[1].axvline(45.0, color=PALETTE["amber"], linestyle=":", lw=1.8, label="Terminator (~45 min)")
    axes[1].set_xlabel("Orbital Phase (minutes mod 90.0)")
    axes[1].set_ylabel("Power Output (W)")
    axes[1].set_title("Phase-Folded Profile Across 432 Orbits (45m Sunlit / 45m Eclipse)")
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.suptitle("Satellite Orbital Illumination & Dual-Panel Operating Characteristics", fontsize=13, fontweight="bold", y=1.02)
    _save(fig, "fig02_orbital_cycle_and_panels.png")


def make_fig03_may2024_storm_timeline(integrated: pd.DataFrame, daily_sun: pd.DataFrame) -> None:
    """Fig 03: Full 27-day May 2024 timeline showing G5 superstorm vs invariant sunlit power."""
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 8.2), sharex=True)

    # Panel A: Daily sunlit mean power +/- 1 SD
    dates = pd.to_datetime(daily_sun["date"])
    axes[0].fill_between(
        dates,
        daily_sun["total_power_mean"] - daily_sun["total_power_std"],
        daily_sun["total_power_mean"] + daily_sun["total_power_std"],
        color=PALETTE["sky"],
        alpha=0.18,
        label="Sunlit ±1 SD Band",
    )
    axes[0].plot(dates, daily_sun["total_power_mean"], "-o", color=PALETTE["navy"], lw=1.8, markersize=4, label="Daily Mean Sunlit Total Power (W)")
    axes[0].plot(dates, daily_sun["p1_power_mean"], "--", color=PALETTE["blue"], lw=1.3, label="Panel 1 Mean (W)")
    axes[0].plot(dates, daily_sun["p2_power_mean"], "--", color=PALETTE["teal"], lw=1.3, label="Panel 2 Mean (W)")
    axes[0].set_ylabel("Sunlit Power (W)")
    axes[0].set_ylim(1.5, 5.1)
    axes[0].set_title("Daily Sunlit Solar Array Output vs. May 2024 Space Weather Extremes")
    axes[0].legend(loc="center right", ncol=2, frameon=True, fontsize=8.5)

    # Panel B: SYM_H geomagnetic storm index
    axes[1].plot(integrated["ts"], integrated["SYM_H"], color=PALETTE["red"], lw=1.0, label="SYM_H (nT)")
    axes[1].axhline(-100, color=PALETTE["amber"], ls="--", lw=1.1, label="Intense Storm (-100 nT)")
    axes[1].axhline(-250, color="#7F1D1D", ls=":", lw=1.3, label="G5 Superstorm (-250 nT)")
    peak_idx = integrated["SYM_H"].idxmin()
    axes[1].annotate(
        f"May 11 G5 Peak\nSYM_H = {integrated.loc[peak_idx, 'SYM_H']:.0f} nT",
        xy=(integrated.loc[peak_idx, "ts"], integrated.loc[peak_idx, "SYM_H"]),
        xytext=(pd.Timestamp("2024-05-14 12:00Z"), -430),
        arrowprops=dict(arrowstyle="->", color="#7F1D1D", lw=1.2),
        fontsize=9,
        fontweight="bold",
        color="#7F1D1D",
    )
    axes[1].set_ylabel("SYM_H (nT)")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)

    # Panel C: Solar Wind Speed & Proton Flux P10
    ax_p = axes[2].twinx()
    l1 = axes[2].plot(integrated["ts"], integrated["SW_speed"], color=PALETTE["purple"], lw=1.0, label="SW Speed (km/s)")
    l2 = ax_p.plot(integrated["ts"], np.log10(integrated["P10"].clip(lower=1e-2)), color=PALETTE["amber"], lw=0.9, alpha=0.85, label="log10(P10 Proton Flux)")
    axes[2].set_ylabel("Solar Wind Speed (km/s)", color=PALETTE["purple"])
    ax_p.set_ylabel("log10(P10 pfu)", color=PALETTE["amber"])
    axes[2].set_xlabel("UTC Date (May 2024)")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    lines = l1 + l2
    axes[2].legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, fontsize=8.5)

    for ax in axes:
        ax.axvspan(pd.Timestamp("2024-05-10 12:00Z"), pd.Timestamp("2024-05-12 12:00Z"), color=PALETTE["red"], alpha=0.07)

    _save(fig, "fig03_may2024_storm_timeline.png")


def make_fig04_autocorrelation_and_fft(integrated: pd.DataFrame) -> None:
    """Fig 04: 5-min Total Power autocorrelation & FFT power spectrum."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    y = integrated[TARGET_COL]
    lags = np.arange(0, 41)
    acf = [1.0 if k == 0 else y.autocorr(int(k)) for k in lags]
    axes[0].stem(lags * 5, acf, linefmt=PALETTE["navy"], markerfmt="o", basefmt=" ")
    axes[0].axhline(0, color=PALETTE["slate"], lw=0.8)
    axes[0].annotate("Anti-phase\n(45m: r=-0.993)", xy=(45, acf[9]), xytext=(52, -0.78), arrowprops=dict(arrowstyle="->", color=PALETTE["red"]), fontsize=8.5, color=PALETTE["red"], fontweight="bold")
    axes[0].annotate("1 Orbit\n(90m: r=+0.992)", xy=(90, acf[18]), xytext=(98, 0.80), arrowprops=dict(arrowstyle="->", color=PALETTE["teal"]), fontsize=8.5, color=PALETTE["teal"], fontweight="bold")
    axes[0].set_xlabel("Lag (minutes)")
    axes[0].set_ylabel("Autocorrelation (r)")
    axes[0].set_title("5-Min Total Power Autocorrelation (Lags 0–200 min)")
    axes[0].set_ylim(-1.12, 1.12)

    # FFT Spectrum
    sig = y.to_numpy() - y.mean()
    freqs = np.fft.rfftfreq(len(sig), d=5.0)  # cycles per min
    psd = (np.abs(np.fft.rfft(sig)) ** 2) / len(sig)
    mask = freqs > 0
    periods = 1.0 / freqs[mask]
    axes[1].plot(periods, psd[mask], color=PALETTE["blue"], lw=1.4)
    axes[1].set_xlim(10, 200)
    axes[1].axvline(90.0, color=PALETTE["red"], ls="--", lw=1.2, label="Fundamental Period = 90.0 min")
    axes[1].axvline(30.0, color=PALETTE["amber"], ls=":", lw=1.1, label="3rd Harmonic = 30.0 min")
    axes[1].set_xlabel("Period (minutes)")
    axes[1].set_ylabel("Spectral Power Density")
    axes[1].set_title("FFT Power Spectrum (Dominant 90-Min Orbital Harmonic)")
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)

    _save(fig, "fig04_autocorrelation_and_fft.png")


def make_fig05_feature_correlation_and_importance(integrated: pd.DataFrame, perm_df: pd.DataFrame) -> None:
    """Fig 05: Skewness log1p transformation & validation permutation importance."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), layout="constrained")

    # Left: Raw P10 vs log1p(P10) distribution comparison
    raw_p10 = integrated["P10"].clip(lower=0)
    log_p10 = np.log1p(raw_p10)
    axes[0].hist(log_p10, bins=45, color=PALETTE["sky"], edgecolor="white", alpha=0.9)
    axes[0].set_xlabel("log1p(P10 Proton Flux) [log(pfu + 1)]")
    axes[0].set_ylabel("5-Min Epoch Count")
    axes[0].set_title(f"Distribution Stabilization: P10 Skew {raw_p10.skew():.1f} → log1p Skew {log_p10.skew():.2f}")
    axes[0].annotate(
        f"Raw P10 range:\n0.08 to {raw_p10.max():.1f} pfu\n(S2 Proton Storm)",
        xy=(np.log1p(raw_p10.max()) * 0.65, 1200),
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Right: Top 15 features by Validation Permutation Importance
    top15 = perm_df.head(15).iloc[::-1]
    grp_colors = {"Orbital": PALETTE["blue"], "Telemetry Lag": PALETTE["teal"], "Space Weather": PALETTE["amber"]}
    colors = [grp_colors[g] for g in top15["group"]]
    axes[1].barh(top15["feature"], top15["perm_rmse_drop_W"], xerr=top15["perm_std_W"], color=colors, capsize=2)
    for idx, (_, row) in enumerate(top15.iterrows()):
        axes[1].text(row["perm_rmse_drop_W"] + row["perm_std_W"] + 0.03, idx, f"{row['perm_rmse_drop_W']:.4f}", va="center", fontsize=7.5)
    axes[1].set_xlim(0, top15["perm_rmse_drop_W"].max() * 1.18)
    axes[1].set_xlabel("Validation RMSE Increase When Permuted (W)")
    axes[1].set_title("Top-15 Features by Permutation Importance (HistGBR)")
    from matplotlib.patches import Patch

    handles = [Patch(color=v, label=k) for k, v in grp_colors.items()]
    axes[1].legend(handles=handles, loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle("Section 3: Distribution Scaling & Empirical Feature Relevance", fontsize=13, fontweight="bold")
    _save(fig, "fig05_feature_correlation_and_importance.png")


def make_fig06_feature_selection_and_complexity(fs_comp: pd.DataFrame, comp_df: pd.DataFrame) -> None:
    """Fig 06: Feature selection comparison on Validation + empirical runtime profiling."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), layout="constrained")

    x = np.arange(len(fs_comp))
    w = 0.36
    axes[0].bar(x - w / 2, fs_comp["ridge_val_rmse"], width=w, label="Ridge (Val RMSE)", color=PALETTE["slate"])
    axes[0].bar(x + w / 2, fs_comp["histgbr_val_rmse"], width=w, label="HistGBR (Val RMSE)", color=PALETTE["blue"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{r['feature_set'].replace('_', ' ')}\n(p={r['n_features']})" for _, r in fs_comp.iterrows()], fontsize=8.5)
    axes[0].set_ylabel("Validation RMSE (W)")
    axes[0].set_title("Feature Selection Decision Comparison (Val Set)")
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)
    for i, r in fs_comp.iterrows():
        axes[0].text(i - w / 2, r["ridge_val_rmse"] + 0.005, f"{r['ridge_val_rmse']:.3f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, r["histgbr_val_rmse"] + 0.005, f"{r['histgbr_val_rmse']:.3f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_ylim(0, max(fs_comp["ridge_val_rmse"].max(), fs_comp["histgbr_val_rmse"].max()) * 1.22)

    # Right: Runtime breakdown per stage
    short_stage = {
        "Feature Engineering (Orbital + Lags + SW)": "Feature Eng (39 cols)",
        "Collinearity Filter (Pearson)": "Collinearity Filter",
        "Mutual Information Ranking": "Mutual Info Ranking",
        "Permutation Importance (R=10)": "Permutation Imp (R=10)",
    }
    c_plot = comp_df.copy()
    c_plot["short_stage"] = c_plot["stage"].map(lambda s: short_stage.get(s, s))
    c_plot = c_plot.sort_values("runtime_ms", ascending=True)
    axes[1].barh(c_plot["short_stage"], c_plot["runtime_ms"], color=PALETTE["teal"])
    axes[1].set_xlabel("Wall-Clock Runtime (ms)")
    axes[1].set_title("Feature Engineering & Selection Computational Cost")
    for idx, (_, row) in enumerate(c_plot.iterrows()):
        axes[1].text(row["runtime_ms"] + 25, idx, f"{row['runtime_ms']:.1f} ms | {row['time_complexity']}", va="center", fontsize=8)
    axes[1].set_xlim(0, c_plot["runtime_ms"].max() * 1.65)

    _save(fig, "fig06_feature_selection_and_complexity.png")


def make_fig07_model_comparison_bar(model_comp: pd.DataFrame, boot_ci: pd.DataFrame, modeling_summary: dict[str, Any]) -> None:
    """Fig 07: Test RMSE across baselines, advanced models, and Space Weather ablation with 95% MBB CI."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Main model progression (Baselines + All_FS1)
    order = [
        "Naive_Persist_Lag1",
        "Orbital_Persist_Lag18",
        "Ridge_All_FS1",
        "MLP_All_FS1",
        "RandomForest_All_FS1",
        "HistGBR_All_FS1",
    ]
    sub = model_comp.set_index("model_id").loc[order].reset_index()
    ci_sub = boot_ci.set_index("model_id").loc[order].reset_index()
    yerr_lo = sub["rmse_W"] - ci_sub["rmse_ci_low"]
    yerr_hi = ci_sub["rmse_ci_high"] - sub["rmse_W"]

    colors = [PALETTE["slate"], PALETTE["slate"], PALETTE["amber"], PALETTE["purple"], PALETTE["sky"], PALETTE["teal"]]
    bars = axes[0].bar(range(len(order)), sub["rmse_W"], yerr=[yerr_lo, yerr_hi], capsize=4, color=colors, alpha=0.92)
    bayes = modeling_summary["bayes_noise_floor"]["theoretical_bayes_rmse_W"]
    axes[0].axhline(bayes, color=PALETTE["red"], ls="--", lw=1.4, label=f"Bayes Telemetry Noise Floor ({bayes:.3f} W)")
    axes[0].set_xticks(range(len(order)))
    axes[0].set_xticklabels([m.replace("_All_FS1", "").replace("_", "\n") for m in order], fontsize=8.5)
    axes[0].set_ylabel("Test RMSE (W) [with 95% MBB CI]")
    axes[0].set_title("Test Predictive Accuracy vs. Baselines & Noise Floor")
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)
    for i, v in enumerate(sub["rmse_W"]):
        axes[0].text(i, v + yerr_hi.iloc[i] + 0.025, f"{v:.3f} W", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, sub["rmse_W"].max() * 1.18)

    # Right: Ablation All_FS1 vs NoSW_FS3 across all 4 learned families
    fams = ["Ridge", "MLP", "RandomForest", "HistGBR"]
    all_vals = [model_comp.set_index("model_id").loc[f"{f}_All_FS1", "rmse_W"] for f in fams]
    nosw_vals = [model_comp.set_index("model_id").loc[f"{f}_NoSW_FS3", "rmse_W"] for f in fams]
    x = np.arange(len(fams))
    w = 0.35
    axes[1].bar(x - w / 2, all_vals, width=w, label="With Space Weather (All_FS1)", color=PALETTE["blue"])
    axes[1].bar(x + w / 2, nosw_vals, width=w, label="Telemetry + Orbital Only (NoSW_FS3)", color=PALETTE["teal"])
    axes[1].axhline(bayes, color=PALETTE["red"], ls="--", lw=1.2, label=f"Bayes Floor ({bayes:.3f} W)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(fams, fontsize=9)
    axes[1].set_ylabel("Test RMSE (W)")
    axes[1].set_title("Feature Ablation: Adding Space Weather Yields ΔRMSE ≈ 0.000 W")
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)
    for i in range(len(fams)):
        axes[1].text(i - w / 2, all_vals[i] + 0.004, f"{all_vals[i]:.4f}", ha="center", fontsize=7.5)
        axes[1].text(i + w / 2, nosw_vals[i] + 0.004, f"{nosw_vals[i]:.4f}", ha="center", fontsize=7.5)
    axes[1].set_ylim(0, max(all_vals + nosw_vals) * 1.20)

    _save(fig, "fig07_model_comparison_bar.png")


def make_fig08_actual_vs_predicted_zoom(test_preds: pd.DataFrame) -> None:
    """Fig 08: 6-hour test-set trajectory tracking actual power vs models."""
    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    z = test_preds.iloc[:72].copy()  # 72 * 5m = 6 hours (4 orbits)
    ax.plot(z["ts"], z[TARGET_COL], color=PALETTE["navy"], lw=2.2, label="Actual Total Power (W)")
    ax.plot(z["ts"], z["pred_Naive_Persist_Lag1"], ":", color=PALETTE["slate"], lw=1.3, label="Naive Persist (Lag 1)")
    ax.plot(z["ts"], z["pred_Ridge_All_FS1"], "--", color=PALETTE["amber"], lw=1.3, label="Ridge (Reference)")
    ax.plot(z["ts"], z["pred_RandomForest_All_FS1"], "-.", color=PALETTE["sky"], lw=1.3, label="Random Forest")
    ax.plot(z["ts"], z["pred_HistGBR_All_FS1"], "-", color=PALETTE["teal"], lw=1.7, label="HistGBR (Best)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.set_xlabel("Test Set UTC Time (First 6 Hours = 4 Orbits)")
    ax.set_ylabel("5-Min Mean Solar Power (W)")
    ax.set_title("Out-of-Sample Test Tracking: Sharp Eclipse/Sunlit Transitions Captured by HistGBR")
    ax.legend(loc="upper right", ncol=3, frameon=True, fontsize=8.5)
    _save(fig, "fig08_actual_vs_predicted_zoom.png")


def make_fig09_error_diagnostics(test_preds: pd.DataFrame) -> None:
    """Fig 09: 4-panel residual diagnostic comparing HistGBR vs Reference Ridge."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), layout="constrained")

    res_h = test_preds[TARGET_COL] - test_preds["pred_HistGBR_All_FS1"]
    res_r = test_preds[TARGET_COL] - test_preds["pred_Ridge_All_FS1"]

    # 1. Residual Histogram
    axes[0, 0].hist(res_r, bins=50, alpha=0.45, color=PALETTE["amber"], label=f"Ridge (SD={res_r.std():.3f} W)")
    axes[0, 0].hist(res_h, bins=50, alpha=0.75, color=PALETTE["teal"], label=f"HistGBR (SD={res_h.std():.3f} W)")
    axes[0, 0].axvline(0, color=PALETTE["navy"], ls="--", lw=1.0)
    axes[0, 0].set_xlabel("Prediction Error (Actual − Predicted, W)")
    axes[0, 0].set_ylabel("Test Sample Count")
    axes[0, 0].set_title("Test Residual Distribution (Zero-Centered & Tight for HistGBR)")
    axes[0, 0].legend(frameon=True, fontsize=8.5)

    # 2. |Error| vs Orbital Phase
    phase_bins = pd.cut(test_preds["orb_phase_min"], bins=np.linspace(0, 90, 19))
    err_by_phase = (
        pd.DataFrame({"phase": phase_bins, "h_abs": res_h.abs(), "r_abs": res_r.abs()})
        .groupby("phase", observed=False)
        .mean()
    )
    centers = np.linspace(2.5, 87.5, 18)
    axes[0, 1].plot(centers, err_by_phase["r_abs"], "--s", color=PALETTE["amber"], label="Ridge |Error|")
    axes[0, 1].plot(centers, err_by_phase["h_abs"], "-o", color=PALETTE["teal"], label="HistGBR |Error|")
    axes[0, 1].axvline(45.0, color=PALETTE["red"], ls=":", lw=1.2, label="Terminator (~45m)")
    axes[0, 1].set_xlabel("Orbital Phase (min mod 90)")
    axes[0, 1].set_ylabel("Mean Absolute Error (W)")
    axes[0, 1].set_title("Error Concentration Along Eclipse/Sunlit Terminator Transitions")
    axes[0, 1].legend(frameon=True, fontsize=8.5)

    # 3. Residual Autocorrelation
    lags = np.arange(1, 25)
    acf_h = [res_h.autocorr(int(k)) for k in lags]
    acf_r = [res_r.autocorr(int(k)) for k in lags]
    axes[1, 0].plot(lags * 5, acf_r, "--s", color=PALETTE["amber"], markersize=4, label="Ridge Residual ACF")
    axes[1, 0].plot(lags * 5, acf_h, "-o", color=PALETTE["teal"], markersize=4, label="HistGBR Residual ACF")
    ci_bound = 1.96 / np.sqrt(len(res_h))
    axes[1, 0].axhspan(-ci_bound, ci_bound, color=PALETTE["slate"], alpha=0.15, label="95% White-Noise Band")
    axes[1, 0].axhline(0, color=PALETTE["slate"], lw=0.8)
    axes[1, 0].set_xlabel("Lag (minutes)")
    axes[1, 0].set_ylabel("Residual Autocorrelation")
    axes[1, 0].set_title("Residual Whiteness Check (HistGBR Eliminates Orbital Structure)")
    axes[1, 0].legend(frameon=True, fontsize=8.5)

    # 4. Predicted vs Actual Scatter
    axes[1, 1].scatter(test_preds[TARGET_COL], test_preds["pred_HistGBR_All_FS1"], s=10, alpha=0.55, color=PALETTE["teal"], label="HistGBR")
    axes[1, 1].plot([0, 5.2], [0, 5.2], "--", color=PALETTE["red"], lw=1.3, label="Ideal 1:1 Line")
    axes[1, 1].set_xlabel("Actual Power (W)")
    axes[1, 1].set_ylabel("Predicted Power (W)")
    axes[1, 1].set_title("Actual vs. Predicted Power (Test N = 1,440)")
    axes[1, 1].legend(frameon=True, fontsize=8.5)

    fig.suptitle("Section 5: Residual Error Diagnostics & Model Limitations", fontsize=13, fontweight="bold")
    _save(fig, "fig09_error_diagnostics.png")


def make_fig10_regime_and_storm_performance(regime_df: pd.DataFrame, cv_storm_df: pd.DataFrame) -> None:
    """Fig 10: Stratified RMSE by Operating Regime and Space Weather Storm Regime."""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), layout="constrained")

    keep_models = ["Naive_Persist_Lag1", "Ridge_All_FS1", "MLP_All_FS1", "RandomForest_All_FS1", "HistGBR_All_FS1"]
    sub_r = regime_df[regime_df["model_id"].isin(keep_models)].copy()
    sub_r["Model"] = sub_r["model_id"].str.replace("_All_FS1", "", regex=False)
    piv_r = sub_r.pivot(index="regime", columns="Model", values="rmse_W")[
        ["Naive_Persist_Lag1", "Ridge", "MLP", "RandomForest", "HistGBR"]
    ]
    piv_r.plot(kind="bar", ax=axes[0], color=[PALETTE["slate"], PALETTE["amber"], PALETTE["purple"], PALETTE["sky"], PALETTE["teal"]])
    axes[0].set_ylabel("Test RMSE (W)")
    axes[0].set_xlabel("")
    axes[0].set_title("Test RMSE by Operating Regime (Sunlit vs. Eclipse vs. Transition)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(title="", fontsize=8)

    # Right: Expanding-Window CV RMSE across Space Weather Regimes (including G5 Superstorm)
    storm_order = [
        "Quiet (SYM_H > -30)",
        "Moderate (-100 < SYM_H <= -30)",
        "Intense (-250 < SYM_H <= -100)",
        "G5_Superstorm (SYM_H <= -250)",
    ]
    piv_s = cv_storm_df.pivot(index="storm_regime", columns="model_family", values="cv_rmse_W").reindex(storm_order)[
        ["Ridge", "MLP", "RandomForest", "HistGBR"]
    ]
    piv_s.plot(kind="bar", ax=axes[1], color=[PALETTE["amber"], PALETTE["purple"], PALETTE["sky"], PALETTE["teal"]])
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.05, 45.0)
    axes[1].set_ylabel("Expanding-CV OOF RMSE (W, log scale)")
    axes[1].set_xlabel("")
    axes[1].set_title("Out-of-Sample CV Generalization Across May 2024 Storm Regimes")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(title="", loc="upper left", fontsize=8)
    for c_idx, container in enumerate(axes[1].containers):
        bar = container[-1]
        h = bar.get_height()
        x_pos = bar.get_x() + bar.get_width() / 2.0
        if c_idx == 0:  # Ridge (0.627) sits right next to tall MLP bar (18.44)
            x_pos = bar.get_x() + bar.get_width() * 0.20
        axes[1].text(x_pos, h * 1.15, f"{h:.2f}" if h >= 1 else f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    _save(fig, "fig10_regime_and_storm_performance.png")


def make_fig11_statistical_validation(dm_matrix: pd.DataFrame, tests_df: pd.DataFrame) -> None:
    """Fig 11: Pairwise Diebold-Mariano HAC heatmap + Moving-Block Bootstrap 95% CI forest plot."""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), layout="constrained")

    short_labels = [
        c.replace("_All_FS1", "").replace("Naive_Persist_Lag1", "Naive(L1)").replace("Orbital_Persist_Lag18", "Orbital(L18)")
        for c in dm_matrix.columns
    ]
    dm_plot = dm_matrix.copy()
    dm_plot.index = short_labels
    dm_plot.columns = short_labels
    sns.heatmap(
        dm_plot.astype(float),
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        ax=axes[0],
        cbar_kws={"label": "DM HAC z-stat (+ means Column beats Row)"},
    )
    axes[0].set_title("Diebold–Mariano (Newey–West HAC, L=18) Test Statistics")

    # Forest plot of key comparisons vs +/- 0.05 W practical threshold
    sel = tests_df[tests_df["category"].isin(["Adv vs Reference", "Adv vs Adv", "SW Ablation (HistGBR)", "SW Ablation (Ridge)"])].copy()
    sel["label"] = sel["model_A"].str.replace("_All_FS1", "").str.replace("_NoSW_FS3", " (NoSW)") + " vs " + sel["model_B"].str.replace("_All_FS1", "")
    sel = sel.iloc[::-1].reset_index(drop=True)

    y_pos = np.arange(len(sel))
    xerr_lo = sel["delta_rmse_A_minus_B_W"] - sel["delta_rmse_ci95_low"]
    xerr_hi = sel["delta_rmse_ci95_high"] - sel["delta_rmse_A_minus_B_W"]
    dot_colors = [PALETTE["teal"] if "Statistically & Practically" in v else PALETTE["slate"] for v in sel["verdict"]]

    axes[1].axvspan(-PRACTICAL_DELTA_W, PRACTICAL_DELTA_W, color=PALETTE["amber"], alpha=0.14, label=f"Practical Indifference Zone (±{PRACTICAL_DELTA_W} W)")
    axes[1].axvline(0.0, color=PALETTE["navy"], ls="-", lw=1.0)
    axes[1].errorbar(
        sel["delta_rmse_A_minus_B_W"],
        y_pos,
        xerr=[xerr_lo, xerr_hi],
        fmt="o",
        color=PALETTE["navy"],
        ecolor=PALETTE["sky"],
        capsize=3,
    )
    axes[1].scatter(sel["delta_rmse_A_minus_B_W"], y_pos, c=dot_colors, zorder=5, s=45)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sel["label"], fontsize=8.5)
    axes[1].set_xlabel("ΔRMSE = RMSE(A) − RMSE(B) [W] (95% MBB CI)")
    axes[1].set_title("Statistical vs. Practical Engineering Significance")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)

    _save(fig, "fig11_statistical_validation.png")


def make_fig12_bonus_storm_regimes(integrated: pd.DataFrame, bonus_regimes: pd.DataFrame) -> None:
    """Fig 12: Bonus Challenge — Pure sunlit power across geomagnetic, SPE, and solar wind regimes."""
    sun = integrated[integrated["sunlit_frac"] == 1.0].copy()
    sun["Storm Tier"] = np.select(
        [sun["SYM_H"] <= -250, sun["SYM_H"] <= -100, sun["SYM_H"] <= -30],
        ["G5 Superstorm\n(≤ -250 nT)", "Intense\n(-250..-100)", "Moderate\n(-100..-30)"],
        default="Quiet\n(> -30 nT)",
    )
    order = ["Quiet\n(> -30 nT)", "Moderate\n(-100..-30)", "Intense\n(-250..-100)", "G5 Superstorm\n(≤ -250 nT)"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), layout="constrained")
    sns.boxplot(data=sun, x="Storm Tier", y="Total_Solar_Power_W", order=order, hue="Storm Tier", legend=False, palette=[PALETTE["teal"], PALETTE["sky"], PALETTE["amber"], PALETTE["red"]], ax=axes[0], width=0.55)
    axes[0].set_xlabel("Geomagnetic Regime (SYM_H)")
    axes[0].set_ylabel("Pure Sunlit 5-Min Total Power (W)")
    axes[0].set_title("Total Sunlit Power Across Storm Tiers (Kruskal p = 0.872)")
    for i, tier in enumerate(order):
        sub_v = sun.loc[sun["Storm Tier"] == tier, "Total_Solar_Power_W"]
        axes[0].text(i, 4.94, f"n={len(sub_v)}\nμ={sub_v.mean():.3f}W", ha="center", va="top", fontsize=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1"))
    axes[0].set_ylim(3.95, 5.02)

    # Right: Panel 1 vs Panel 2 mean +/- 95% CI across storm & SPE conditions
    sub_p = bonus_regimes[bonus_regimes["target"].isin(["Panel1_Power_W", "Panel2_Power_W"])].copy()
    sub_p = sub_p[sub_p["comparison"].isin(["Intense (SYM_H<=-100) vs Quiet", "G5 Superstorm (SYM_H<=-250) vs Quiet", "SPE (P10>=10 pfu) vs Baseline", "High-Speed SW (>=600 km/s) vs <600"])].copy()
    sub_p["label"] = sub_p["comparison"].str.replace(" vs Quiet", "").str.replace(" vs Baseline", "").str.replace(" vs <600", "") + "\n[" + sub_p["target"].str.replace("_Power_W", "") + "]"
    y_pos = np.arange(len(sub_p))
    err_lo = sub_p["diff_test_minus_ref"] - sub_p["ci95_diff_low"]
    err_hi = sub_p["ci95_diff_high"] - sub_p["diff_test_minus_ref"]
    axes[1].axvline(0, color=PALETTE["navy"], lw=1.2)
    axes[1].axvspan(-0.05, 0.05, color=PALETTE["amber"], alpha=0.14, label="±0.05 W Practical Threshold")
    axes[1].errorbar(sub_p["diff_test_minus_ref"], y_pos, xerr=[err_lo, err_hi], fmt="o", color=PALETTE["blue"], capsize=3)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sub_p["label"], fontsize=8)
    axes[1].set_xlabel("Mean Power Shift: Disturbed − Reference (W, 95% Block-Boot CI)")
    axes[1].set_title("Panel 1 & Panel 2 Differential Response (All CIs Bracket Zero)")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)

    _save(fig, "fig12_bonus_storm_regimes.png")


def make_fig13_bonus_lag_heatmap(lag_df: pd.DataFrame) -> None:
    """Fig 13: Bonus Challenge — Lagged Spearman correlation heatmap (0m to 48h)."""
    sub = lag_df[lag_df["telemetry_var"] == "Total_Solar_Power_W"].copy()
    piv = sub.pivot(index="driver", columns="lag_minutes", values="spearman_rho")
    piv.columns = [f"{int(c)}m" if c < 60 else f"{int(c//60)}h" for c in piv.columns]

    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    sns.heatmap(
        piv,
        annot=True,
        fmt="+.3f",
        cmap="coolwarm",
        center=0.0,
        vmin=-0.15,
        vmax=0.15,
        ax=ax,
        cbar_kws={"label": "Spearman Rank Correlation ρ (Pure Sunlit 5-Min)"},
    )
    max_abs_rho = float(piv.abs().max().max())
    min_q = float(sub["q_fdr"].min())
    ax.set_xlabel("Space Weather Lead / Delay Before Solar Power Observation")
    ax.set_ylabel("Space Weather Driver")
    ax.set_title(f"Bonus Challenge: Multi-Lag Correlation Scan (0 min to 48 hours) — Max |ρ| = {max_abs_rho:.3f} (Min FDR q = {min_q:.2f})")
    _save(fig, "fig13_bonus_lag_heatmap.png")


def make_fig14_bonus_voltage_current_consistency(sat_1m: pd.DataFrame, integrated: pd.DataFrame) -> None:
    """Fig 14: Bonus Challenge — V/I/P & Eclipse Dark Voltage consistency across May 10-12 G5 Storm."""
    w_start = pd.Timestamp("2024-05-09 12:00:00+00:00")
    w_end = pd.Timestamp("2024-05-13 00:00:00+00:00")
    s = integrated[(integrated["ts"] >= w_start) & (integrated["ts"] <= w_end)].copy()
    sun = s[s["sunlit_frac"] == 1.0]
    ecl = s[s["sunlit_frac"] == 0.0]

    fig, axes = plt.subplots(3, 1, figsize=(13, 7.6), sharex=True)
    axes[0].plot(s["ts"], s["SYM_H"], color=PALETTE["red"], lw=1.4)
    axes[0].axhline(-250, color="#7F1D1D", ls=":", lw=1.1)
    axes[0].set_ylabel("SYM_H (nT)")
    axes[0].set_title("May 10–12 G5 Superstorm Window: Voltage, Current, Ratio & Dark-Floor Invariance")

    axes[1].plot(sun["ts"], sun["Panel1_Voltage_V"], "o", ms=2.5, color=PALETTE["blue"], label="Panel 1 Sunlit V (mean 8.00 V)")
    axes[1].plot(sun["ts"], sun["Panel2_Voltage_V"], "s", ms=2.5, color=PALETTE["teal"], label="Panel 2 Sunlit V (mean 8.10 V)")
    axes[1].set_ylabel("Sunlit Voltage (V)")
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)

    ax_i = axes[2].twinx()
    l1 = axes[2].plot(sun["ts"], sun["Panel1_Current_A"], "o", ms=2.5, color=PALETTE["sky"], label="Panel 1 Sunlit Current (A)")
    l2 = ax_i.plot(ecl["ts"], ecl["Panel1_Voltage_V"] * 1000.0, "^", ms=2.5, color=PALETTE["amber"], label="Eclipse Dark Voltage (mV)")
    axes[2].set_ylabel("Sunlit Current (A)", color=PALETTE["sky"])
    ax_i.set_ylabel("Eclipse Dark Voltage (mV)", color=PALETTE["amber"])
    axes[2].set_xlabel("UTC Time (May 9 12:00 to May 13 00:00)")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    lines = l1 + l2
    axes[2].legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, fontsize=8.5)

    _save(fig, "fig14_bonus_voltage_current_consistency.png")


def generate_all_figures() -> list[Path]:
    """Load saved pipeline artifacts and render all 14 figures."""
    ensure_dirs()
    sat_1m = pd.read_csv(DATA_PROCESSED / "clean_satellite_1m.csv", parse_dates=["ts"])
    integrated = pd.read_csv(DATA_PROCESSED / "integrated_5m.csv", parse_dates=["ts"])
    clean_tbl = pd.read_csv(METRICS_DIR / "spaceweather_cleaning_table.csv")
    with open(METRICS_DIR / "data_audit.json", "r", encoding="utf-8") as f:
        data_audit = json.load(f)
    perm_df = pd.read_csv(METRICS_DIR / "permutation_importance.csv")
    fs_comp = pd.read_csv(METRICS_DIR / "feature_selection.csv")
    comp_df = pd.read_csv(METRICS_DIR / "complexity_benchmark.csv")
    model_comp = pd.read_csv(METRICS_DIR / "model_comparison.csv")
    boot_ci = pd.read_csv(METRICS_DIR / "bootstrap_cis.csv")
    with open(METRICS_DIR / "modeling_summary.json", "r", encoding="utf-8") as f:
        modeling_summary = json.load(f)
    test_preds = pd.read_csv(METRICS_DIR / "test_predictions.csv", parse_dates=["ts"])
    regime_df = pd.read_csv(METRICS_DIR / "regime_evaluation.csv")
    cv_storm_df = pd.read_csv(METRICS_DIR / "cv_storm_evaluation.csv")
    dm_matrix = pd.read_csv(METRICS_DIR / "dm_pairwise_matrix.csv", index_col=0)
    tests_df = pd.read_csv(METRICS_DIR / "statistical_tests_table.csv")
    daily_sun = pd.read_csv(METRICS_DIR / "bonus_daily_sunlit_summary.csv")
    bonus_regimes = pd.read_csv(METRICS_DIR / "bonus_regime_comparisons.csv")
    lag_df = pd.read_csv(METRICS_DIR / "bonus_lag_scan.csv")

    make_fig01_raw_data_audit(data_audit, clean_tbl)
    make_fig02_orbital_cycle_and_panels(sat_1m)
    make_fig03_may2024_storm_timeline(integrated, daily_sun)
    make_fig04_autocorrelation_and_fft(integrated)
    make_fig05_feature_correlation_and_importance(integrated, perm_df)
    make_fig06_feature_selection_and_complexity(fs_comp, comp_df)
    make_fig07_model_comparison_bar(model_comp, boot_ci, modeling_summary)
    make_fig08_actual_vs_predicted_zoom(test_preds)
    make_fig09_error_diagnostics(test_preds)
    make_fig10_regime_and_storm_performance(regime_df, cv_storm_df)
    make_fig11_statistical_validation(dm_matrix, tests_df)
    make_fig12_bonus_storm_regimes(integrated, bonus_regimes)
    make_fig13_bonus_lag_heatmap(lag_df)
    make_fig14_bonus_voltage_current_consistency(sat_1m, integrated)

    return sorted(FIGURES_DIR.glob("fig*.png"))


if __name__ == "__main__":
    paths = generate_all_figures()
    print(f"Generated {len(paths)} figures in {FIGURES_DIR}")
