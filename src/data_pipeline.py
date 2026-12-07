"""Section 2: Data Understanding, Cleaning, Physical Verification, and Multi-Rate Integration."""

from __future__ import annotations

import json
import time
import tracemalloc
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

from config import (
    DATA_PROCESSED,
    METRICS_DIR,
    SAT_RAW_PATH,
    SW_RAW_PATH,
    SW_SHEET_NAME,
    ensure_dirs,
)

SW_COLUMN_ALIASES = {
    "time (yyyy-MM-dd'T'HH:mm:ss'Z')": "timestamp_raw",
    "P1 (Protons/cm^2 - s^-1 - sr)": "P1",
    "P5 (Protons/cm^2 - s^-1 - sr)": "P5",
    "P10 (Protons/cm^2 - s^-1 - sr)": "P10",
    "P30 (Protons/cm^2 - s^-1 - sr)": "P30",
    "P50 (Protons/cm^2 - s^-1 - sr)": "P50",
    "P100 (Protons/cm^2 - s^-1 - sr)": "P100",
    "E_8 (Electrons/cm^2 - s^-1 - sr)": "E_8",
    "E2_0 (Electrons/cm^2 - s^-1 - sr)": "E2_0",
    "E4_0 (Electrons/cm^2 - s^-1 - sr)": "E4_0",
    "Proton density (particles/cm³)": "Proton_density",
    "Proton Temp (Kelvin)": "Proton_temp_K",
    "SW_density (p/cc)": "SW_density",
    "SW_speed (km/s)": "SW_speed",
    "SW_temperature (K)": "SW_temperature_K",
    "AE": "AE",
    "AL": "AL",
    "AU": "AU",
    "SYM_D": "SYM_D",
    "SYM_H": "SYM_H",
    "ASY_D": "ASY_D",
    "ASY_H": "ASY_H",
    "BGSEc._1 (nT)": "Bx_GSE_nT",
    "BGSEc._2 (nT)": "By_GSE_nT",
    "BGSEc._3 (nT)": "Bz_GSE_nT",
}

SENTINEL_RULES = {
    "P1": -100000.0,
    "P5": -100000.0,
    "P10": -100000.0,
    "P30": -100000.0,
    "P50": -100000.0,
    "P100": -100000.0,
    "E_8": -100000.0,
    "E2_0": -100000.0,
    "E4_0": -100000.0,
    "Proton_density": -999.9,
    "Proton_temp_K": -1000.0,
}


def load_spaceweather_excel() -> pd.DataFrame:
    """Read the goess_part_flux_P5M sheet via openpyxl read-only mode."""
    wb = openpyxl.load_workbook(SW_RAW_PATH, read_only=True, data_only=True)
    ws = wb[SW_SHEET_NAME]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    raw_cols = [str(c).strip() if c is not None else f"col_{i}" for i, c in enumerate(rows[0])]
    df = pd.DataFrame(rows[1:], columns=raw_cols)
    df = df.rename(columns={k: v for k, v in SW_COLUMN_ALIASES.items() if k in df.columns})
    for col in df.columns:
        if col != "timestamp_raw":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def audit_and_clean_satellite(sat_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit satellite 1-min telemetry, verify physical identities, and add regime labels."""
    sat = sat_raw.copy()
    sat["ts"] = pd.to_datetime(sat["timestamp"], utc=True)
    sat = sat.sort_values("ts").reset_index(drop=True)

    diffs = sat["ts"].diff().dropna()
    physical_residuals = {
        "max_abs_v_in_0_div_1000_minus_P1_V": float((sat["v_in_0"] / 1000.0 - sat["Panel1_Voltage_V"]).abs().max()),
        "max_abs_c_in_0_div_1000_minus_P1_A": float((sat["c_in_0"] / 1000.0 - sat["Panel1_Current_A"]).abs().max()),
        "max_abs_v_in_1_div_1000_minus_P2_V": float((sat["v_in_1"] / 1000.0 - sat["Panel2_Voltage_V"]).abs().max()),
        "max_abs_c_in_1_div_1000_minus_P2_A": float((sat["c_in_1"] / 1000.0 - sat["Panel2_Current_A"]).abs().max()),
        "max_abs_P1_VxA_minus_P1_W": float((sat["Panel1_Voltage_V"] * sat["Panel1_Current_A"] - sat["Panel1_Power_W"]).abs().max()),
        "max_abs_P2_VxA_minus_P2_W": float((sat["Panel2_Voltage_V"] * sat["Panel2_Current_A"] - sat["Panel2_Power_W"]).abs().max()),
        "max_abs_P1_plus_P2_minus_Total_W": float((sat["Panel1_Power_W"] + sat["Panel2_Power_W"] - sat["Total_Solar_Power_W"]).abs().max()),
    }

    sat["is_sunlit"] = (sat["Total_Solar_Power_W"] > 0).astype(int)
    eclipse_mask = sat["is_sunlit"] == 0
    sunlit_mask = sat["is_sunlit"] == 1

    asymmetric_p1_only = int(((sat["Panel1_Power_W"] > 0) & (sat["Panel2_Power_W"] == 0)).sum())
    asymmetric_p2_only = int(((sat["Panel2_Power_W"] > 0) & (sat["Panel1_Power_W"] == 0)).sum())

    audit = {
        "raw_rows": int(len(sat_raw)),
        "raw_cols": int(sat_raw.shape[1]),
        "null_count_total": int(sat_raw.isna().sum().sum()),
        "duplicate_rows": int(sat_raw.duplicated().sum()),
        "duplicate_timestamps": int(sat["ts"].duplicated().sum()),
        "monotonic_increasing": bool(sat["ts"].is_monotonic_increasing),
        "start_utc": sat["ts"].min().isoformat(),
        "end_utc": sat["ts"].max().isoformat(),
        "cadence_seconds_unique": [int(x.total_seconds()) for x in diffs.unique()],
        "missing_1min_epochs": 0,
        "physical_residuals": physical_residuals,
        "eclipse_rows": int(eclipse_mask.sum()),
        "sunlit_rows": int(sunlit_mask.sum()),
        "eclipse_pct": float(eclipse_mask.mean() * 100.0),
        "sunlit_pct": float(sunlit_mask.mean() * 100.0),
        "asymmetric_panel_illumination_rows": asymmetric_p1_only + asymmetric_p2_only,
        "sunlit_summary": {
            col: {
                "mean": float(sat.loc[sunlit_mask, col].mean()),
                "std": float(sat.loc[sunlit_mask, col].std()),
                "min": float(sat.loc[sunlit_mask, col].min()),
                "max": float(sat.loc[sunlit_mask, col].max()),
            }
            for col in [
                "Panel1_Voltage_V",
                "Panel1_Current_A",
                "Panel1_Power_W",
                "Panel2_Voltage_V",
                "Panel2_Current_A",
                "Panel2_Power_W",
                "Total_Solar_Power_W",
            ]
        },
        "eclipse_dark_voltage_mean_V": {
            "Panel1_Voltage_V": float(sat.loc[eclipse_mask, "Panel1_Voltage_V"].mean()),
            "Panel2_Voltage_V": float(sat.loc[eclipse_mask, "Panel2_Voltage_V"].mean()),
        },
    }
    return sat, audit


def audit_and_clean_spaceweather(sw_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Audit space weather dataset, remove trailing nulls/sentinels, reindex & interpolate."""
    sw = sw_raw.copy()
    raw_rows = int(len(sw))
    raw_cols = int(sw.shape[1])

    # Parse timestamps on raw rows
    ts_parsed = pd.to_datetime(sw["timestamp_raw"], utc=True, errors="coerce")
    trailing_null_ts = int(ts_parsed.isna().sum())

    # Before-cleaning per-column stats across all raw rows
    num_cols = [c for c in sw.columns if c != "timestamp_raw"]
    before_stats: dict[str, dict[str, Any]] = {}
    for col in num_cols:
        s = sw[col]
        sent_val = SENTINEL_RULES.get(col)
        sent_cnt = int((s == sent_val).sum()) if sent_val is not None else 0
        before_stats[col] = {
            "raw_non_null": int(s.notna().sum()),
            "raw_null": int(s.isna().sum()),
            "sentinel_value": sent_val,
            "sentinel_count": sent_cnt,
            "raw_min": float(s.min()) if s.notna().any() else None,
            "raw_max": float(s.max()) if s.notna().any() else None,
            "raw_mean": float(s.mean()) if s.notna().any() else None,
            "raw_std": float(s.std()) if s.notna().any() else None,
        }

    # Step 1: Drop untimestamped trailing rows (where time and GOES fluxes are NaN)
    sw["ts"] = ts_parsed
    sw_ts = sw[sw["ts"].notna()].copy().sort_values("ts").reset_index(drop=True)

    # Check timestamp gaps on valid rows
    diffs = sw_ts["ts"].diff()
    gap_records = []
    for idx in sw_ts.index[diffs > pd.Timedelta(minutes=5)]:
        gap_records.append(
            {
                "prev_ts": sw_ts.loc[idx - 1, "ts"].isoformat(),
                "curr_ts": sw_ts.loc[idx, "ts"].isoformat(),
                "gap_minutes": float(diffs.loc[idx].total_seconds() / 60.0),
            }
        )

    # Lag-correlation check between Proton_density and SW_density (post-gap row 5000+)
    p_den = sw_ts["Proton_density"].replace(-999.9, np.nan)
    sw_den = sw_ts["SW_density"]
    lag_corr_check = {
        str(lag): float(p_den.iloc[5000:].corr(sw_den.shift(lag).iloc[5000:]))
        for lag in [-3, -2, -1, 0, 1, 2, 3]
    }
    ae_identity_err = float((sw_ts["AE"] - (sw_ts["AU"] - sw_ts["AL"])).abs().max())

    # Step 2: Drop 100%-sentinel columns E_8 and E4_0
    dropped_cols = ["E_8", "E4_0"]
    sw_clean = sw_ts.drop(columns=["timestamp_raw"] + dropped_cols).copy()

    # Step 3: Replace intermittent sentinel values with NaN
    for col, sent_val in SENTINEL_RULES.items():
        if col in sw_clean.columns:
            sw_clean[col] = sw_clean[col].replace(sent_val, np.nan)

    # Step 4: Reindex onto exact regular 5-min UTC grid (2024-05-01 00:00Z .. 2024-05-27 23:55Z)
    full_grid = pd.date_range(sw_clean["ts"].min(), sw_clean["ts"].max(), freq="5min", tz="UTC")
    sw_grid = sw_clean.set_index("ts").reindex(full_grid)
    sw_grid.index.name = "ts"
    missing_before_interp = {col: int(sw_grid[col].isna().sum()) for col in sw_grid.columns}

    # Bounded time interpolation (limit=12 -> up to 1 hour) + edge fill
    # Note: sw_grid contains only numeric columns (string timestamp_raw already dropped).
    sw_interp = sw_grid.interpolate(method="time", limit=12).ffill().bfill()
    missing_after_interp = {col: int(sw_interp[col].isna().sum()) for col in sw_interp.columns}

    # Build before/after comparison table
    clean_rows = []
    for col in num_cols:
        b = before_stats[col]
        if col in dropped_cols:
            clean_rows.append(
                {
                    "column": col,
                    "raw_non_null": b["raw_non_null"],
                    "sentinel_value": b["sentinel_value"],
                    "sentinel_count": b["sentinel_count"],
                    "missing_on_grid": int(len(full_grid)),
                    "pct_imputed_or_dropped": 100.0,
                    "action": "Dropped (100% sentinel)",
                    "raw_min": b["raw_min"],
                    "raw_max": b["raw_max"],
                    "clean_min": np.nan,
                    "clean_max": np.nan,
                    "clean_mean": np.nan,
                    "clean_std": np.nan,
                }
            )
        else:
            s_c = sw_interp[col]
            m_grid = missing_before_interp[col]
            clean_rows.append(
                {
                    "column": col,
                    "raw_non_null": b["raw_non_null"],
                    "sentinel_value": b["sentinel_value"],
                    "sentinel_count": b["sentinel_count"],
                    "missing_on_grid": m_grid,
                    "pct_imputed_or_dropped": round(100.0 * m_grid / len(full_grid), 3),
                    "action": "Time-interp (limit=12)" if m_grid > 0 else "Grid-aligned (no NaNs)",
                    "raw_min": b["raw_min"],
                    "raw_max": b["raw_max"],
                    "clean_min": float(s_c.min()),
                    "clean_max": float(s_c.max()),
                    "clean_mean": float(s_c.mean()),
                    "clean_std": float(s_c.std()),
                }
            )
    cleaning_table = pd.DataFrame(clean_rows)

    audit = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "trailing_untimestamped_rows_dropped": trailing_null_ts,
        "valid_timestamped_rows": int(len(sw_ts)),
        "duplicate_timestamps": int(sw_ts["ts"].duplicated().sum()),
        "monotonic_increasing": bool(sw_ts["ts"].is_monotonic_increasing),
        "start_utc": sw_ts["ts"].min().isoformat(),
        "end_utc": sw_ts["ts"].max().isoformat(),
        "timestamp_gaps": gap_records,
        "missing_5min_epochs_on_grid": int(len(full_grid) - len(sw_ts)),
        "expected_5min_grid_rows": int(len(full_grid)),
        "dropped_columns": dropped_cols,
        "ae_identity_max_abs_error": ae_identity_err,
        "proton_vs_sw_density_full_corr": float(p_den.corr(sw_den)),
        "proton_vs_sw_density_post5000_lag_corr": lag_corr_check,
        "remaining_nulls_after_cleaning": int(sum(missing_after_interp.values())),
        "storm_peak_SYM_H_nT": float(sw_interp["SYM_H"].min()),
        "storm_peak_ts_utc": sw_interp["SYM_H"].idxmin().isoformat(),
        "storm_peak_SW_speed_kms": float(sw_interp["SW_speed"].max()),
        "storm_peak_P10_pfu": float(sw_interp["P10"].max()),
    }
    return sw_interp.reset_index(), cleaning_table, audit


def integrate_datasets(sat: pd.DataFrame, sw_clean: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate 1-min satellite telemetry to 5-min UTC bins and inner-join with space weather."""
    sat_idx = sat.set_index("ts")
    sat_5m = sat_idx.resample("5min", label="left", closed="left").agg(
        {
            "Panel1_Voltage_V": "mean",
            "Panel1_Current_A": "mean",
            "Panel1_Power_W": "mean",
            "Panel2_Voltage_V": "mean",
            "Panel2_Current_A": "mean",
            "Panel2_Power_W": "mean",
            "Total_Solar_Power_W": "mean",
            "is_sunlit": "mean",
        }
    ).rename(columns={"is_sunlit": "sunlit_frac"})
    sat_5m["power_intra_std"] = sat_idx["Total_Solar_Power_W"].resample("5min", label="left", closed="left").std().fillna(0.0)
    sat_5m["panel_ratio_p1_p2"] = sat_5m["Panel1_Power_W"] / (sat_5m["Panel2_Power_W"] + 1e-6)
    sat_5m = sat_5m.reset_index()

    integrated = pd.merge(sat_5m, sw_clean, on="ts", how="inner").sort_values("ts").reset_index(drop=True)
    info = {
        "sat_5m_bins": int(len(sat_5m)),
        "sw_5m_bins": int(len(sw_clean)),
        "integrated_rows": int(len(integrated)),
        "integrated_cols": int(integrated.shape[1]),
        "match_rate_pct": round(100.0 * len(integrated) / max(len(sat_5m), len(sw_clean)), 4),
        "pure_sunlit_5m_bins": int((integrated["sunlit_frac"] == 1.0).sum()),
        "pure_eclipse_5m_bins": int((integrated["sunlit_frac"] == 0.0).sum()),
        "transition_5m_bins": int(((integrated["sunlit_frac"] > 0.0) & (integrated["sunlit_frac"] < 1.0)).sum()),
        "remaining_nulls": int(integrated.isna().sum().sum()),
    }
    return integrated, info


def run_data_pipeline() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run full Section 2 pipeline with timing and memory profiling."""
    ensure_dirs()
    tracemalloc.start()
    t0 = time.perf_counter()

    sat_raw = pd.read_csv(SAT_RAW_PATH)
    sw_raw = load_spaceweather_excel()
    t_ingest = time.perf_counter() - t0

    t1 = time.perf_counter()
    sat_clean, sat_audit = audit_and_clean_satellite(sat_raw)
    sw_clean, cleaning_table, sw_audit = audit_and_clean_spaceweather(sw_raw)
    integrated, merge_info = integrate_datasets(sat_clean, sw_clean)
    t_clean_merge = time.perf_counter() - t1

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sat_clean.to_csv(DATA_PROCESSED / "clean_satellite_1m.csv", index=False)
    sw_clean.to_csv(DATA_PROCESSED / "clean_spaceweather_5m.csv", index=False)
    integrated.to_csv(DATA_PROCESSED / "integrated_5m.csv", index=False)
    cleaning_table.to_csv(METRICS_DIR / "spaceweather_cleaning_table.csv", index=False)

    full_audit = {
        "satellite": sat_audit,
        "spaceweather": sw_audit,
        "integration": merge_info,
        "profiling": {
            "ingestion_sec": round(t_ingest, 4),
            "clean_and_merge_sec": round(t_clean_merge, 4),
            "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        },
    }
    with open(METRICS_DIR / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(full_audit, f, indent=2)

    return sat_clean, sw_clean, integrated, full_audit


if __name__ == "__main__":
    _, _, integ, audit = run_data_pipeline()
    print("Data pipeline complete. Integrated shape:", integ.shape)
    print("Audit saved to:", METRICS_DIR / "data_audit.json")
