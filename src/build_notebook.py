"""Build and execute the reproducible Jupyter Notebook for Sections 1-7."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from config import NOTEBOOKS_DIR, PROJECT_ROOT, ensure_dirs


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(src.strip())


def create_notebook() -> Path:
    ensure_dirs()
    nb = nbf.v4.new_notebook()
    cells = []

    # Title & Section 1
    cells.append(
        md(
            """
# Space Weather & Satellite Solar Array Telemetry Analytics (May 2024)
**Course Challenge — Complete Reproducible Analytical Notebook (100 Core Points + 8 Bonus Points)**

---

## 1. Problem Statement & Engineering Context
Small satellites and CubeSats in Low Earth Orbit (LEO) depend on photovoltaic solar arrays coupled to an Electrical Power Subsystem (EPS) to sustain onboard avionics, payloads, and battery charging across alternating sunlit and eclipse orbital phases.

**Analytical Objectives:**
1. **Audit, clean, and integrate** 1-minute satellite dual-panel telemetry (`RAW_Satellite_Power_Panel1_Panel2_May2024.csv`) with 5-minute space weather observations (`All_spaceweather_5M.xlsx`, `goess_part_flux_P5M`) covering May 2024—a month containing the historic **May 10–12 G5 geomagnetic superstorm**.
2. **Engineer leak-free, physically grounded features** capturing the orbital illumination cycle, lagged array dynamics, and space weather drivers, while benchmarking algorithmic time/space complexity.
3. **Develop and evaluate predictive models** (reference + multiple advanced families) under strict chronological and purged expanding-window validation.
4. **Validate model differences statistically** using autocorrelation-aware tests and contrast statistical significance against practical CubeSat EPS significance ($\\Delta_{\\text{prac}} = 0.05\\text{ W}$).
5. **Investigate the Bonus Challenge**: rigorously test whether May 2024 space weather disturbances caused a measurable short-term change in solar array power, voltage, or current.
"""
        )
    )

    cells.append(
        code(
            """
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display, Image

cwd = Path.cwd().resolve()
if (cwd / "src").exists():
    PROJECT_ROOT = cwd
elif (cwd.parent / "src").exists():
    PROJECT_ROOT = cwd.parent
else:
    PROJECT_ROOT = cwd
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import DATA_PROCESSED, METRICS_DIR, FIGURES_DIR
from data_pipeline import run_data_pipeline
from features import run_feature_pipeline
from modeling import run_modeling_pipeline
from stats_validation import run_statistical_validation
from bonus_spaceweather import run_bonus_investigation
from visualizations import generate_all_figures

print("Environment configured. Project root:", PROJECT_ROOT)
"""
        )
    )

    # Section 2
    cells.append(
        md(
            """
## 2. Data Understanding, Preparation & Integration
We execute the full Section 2 pipeline to inspect raw structure, verify physical laws ($V=v_{\\text{in}}/1000$, $I=c_{\\text{in}}/1000$, $P=VI$, $P_{\\text{tot}}=P_1+P_2$, $AE=AU-AL$), document and repair space weather anomalies, and align both sources onto a regular 5-minute UTC grid.
"""
        )
    )

    cells.append(
        code(
            """
sat_clean, sw_clean, integrated, audit = run_data_pipeline()
clean_tbl = pd.read_csv(METRICS_DIR / "spaceweather_cleaning_table.csv")

print("=== SATELLITE TELEMETRY AUDIT ===")
print(json.dumps({k: v for k, v in audit["satellite"].items() if k != "sunlit_summary"}, indent=2))
print("\\n=== SPACE WEATHER AUDIT ===")
print(json.dumps(audit["spaceweather"], indent=2))
print("\\n=== INTEGRATION SUMMARY ===")
print(json.dumps(audit["integration"], indent=2))
print("\\n=== BEFORE-AND-AFTER SPACE WEATHER CLEANING TABLE ===")
display(clean_tbl.head(15))
"""
        )
    )

    cells.append(
        code(
            """
# Generate visualizations if not present yet, then inspect Section 2 figures
figs = generate_all_figures()
print(f"Verified {len(figs)} figures in {FIGURES_DIR}")
display(Image(filename=str(FIGURES_DIR / "fig01_raw_data_audit.png"), width=900))
display(Image(filename=str(FIGURES_DIR / "fig02_orbital_cycle_and_panels.png"), width=900))
display(Image(filename=str(FIGURES_DIR / "fig03_may2024_storm_timeline.png"), width=900))
"""
        )
    )

    # Section 3
    cells.append(
        md(
            """
## 3. Feature Engineering, Selection & Algorithmic Complexity
**Anti-Leakage Design:** Contemporaneous electrical variables ($V_1, I_1, P_1, V_2, I_2, P_2$, `sunlit_frac`) at time $t$ are strictly excluded from predictors. The orbital period $T_0$ is estimated **only on the training period** (`ts < 2024-05-19`), yielding $T_0 \\approx 90.000\\text{ min}$.

We engineer three physical feature groups:
- **Group A (Orbital Cycle):** `orb_phase_min` + Fourier harmonics `sin/cos` for $k=1,2,3$.
- **Group B (Causal Telemetry Lags):** Power lags (5m, 10m, 15m, 45m, 85m, 90m, 95m, 180m), 1-step lagged panel voltages/currents/ratio, and rolling lag statistics.
- **Group C (Cleaned & Derived Space Weather):** `log1p`-stabilized particle fluxes and solar wind temperature, `B_mag_nT`, southward `Bz_south_nT`, dynamic pressure `P_dyn_nPa`, and causal storm context (`SYM_H_lag_12`, `SYM_H_min_36`).
"""
        )
    )

    cells.append(
        code(
            """
feat_res = run_feature_pipeline(sat_clean, integrated)
feat_df = feat_res["features_df"]
fmeta = feat_res["meta"]

print("Train-only orbital period estimate:", json.dumps(fmeta["orbital_period_train_only"], indent=2))
print("\\n=== SKEWNESS BEFORE vs AFTER log1p ===")
display(pd.DataFrame(fmeta["skewness_before_after"]))
print("\\n=== FEATURE SELECTION COMPARISON (VALIDATION SET ONLY) ===")
display(feat_res["fs_comp"])
print("\\n=== ALGORITHMIC TIME & SPACE COMPLEXITY BENCHMARK ===")
display(feat_res["complexity"])

display(Image(filename=str(FIGURES_DIR / "fig04_autocorrelation_and_fft.png"), width=900))
display(Image(filename=str(FIGURES_DIR / "fig05_feature_correlation_and_importance.png"), width=900))
display(Image(filename=str(FIGURES_DIR / "fig06_feature_selection_and_complexity.png"), width=900))
"""
        )
    )

    # Sections 4 & 5
    cells.append(
        md(
            """
## 4 & 5. Model Development, Temporal Validation & Performance Analysis
We evaluate:
- **Non-parametric baselines:** Naive Persistence (`y_{t-1}`) and Orbital Persistence (`y_{t-18}`).
- **Reference linear model:** Ridge Regression (`StandardScaler + Ridge`).
- **Three advanced non-linear families:** Random Forest, Histogram Gradient Boosting (`HistGBR`), and Multi-Layer Perceptron (`MLP`).

Every learned family is trained under strict chronological splitting (Train: May 1–18; Val: May 19–22; Test: May 23–27), evaluated with **both** `All_FS1` and `NoSW_FS3` (ablation), and cross-validated via a **5-fold expanding-window `TimeSeriesSplit` with an 18-step (90-min) purge gap** so out-of-sample generalization explicitly spans the May 10–12 G5 superstorm.
"""
        )
    )

    cells.append(
        code(
            """
mod_res = run_modeling_pipeline(feat_df, fmeta)
print("Modeling Summary:", json.dumps(mod_res["summary"], indent=2))
print("\\n=== TEST SET MODEL COMPARISON (N = 1,440) ===")
display(mod_res["comparison"])
print("\\n=== TEST RMSE BY OPERATING REGIME ===")
display(mod_res["regime"].pivot(index="regime", columns="model_id", values="rmse_W").round(4))
print("\\n=== EXPANDING-WINDOW CV OOF RMSE BY SPACE WEATHER REGIME ===")
display(mod_res["cv_storm"].pivot(index="storm_regime", columns="model_family", values="cv_rmse_W").round(4))

display(Image(filename=str(FIGURES_DIR / "fig07_model_comparison_bar.png"), width=900))
display(Image(filename=str(FIGURES_DIR / "fig08_actual_vs_predicted_zoom.png"), width=900))
display(Image(filename=str(FIGURES_DIR / "fig09_error_diagnostics.png"), width=900))
display(Image(filename=str(FIGURES_DIR / "fig10_regime_and_storm_performance.png"), width=900))
"""
        )
    )

    # Section 6
    cells.append(
        md(
            """
## 6. Statistical Validation & Significance Analysis
Because forecast errors on 5-minute orbital telemetry exhibit temporal dependence, naive i.i.d. tests overstate confidence. We test pairwise loss differentials using:
1. **Diebold–Mariano (DM) Test with Newey–West HAC Variance** ($L = 18$ = 1 full orbit) on squared & absolute errors, with **Holm–Bonferroni** family-wise error control.
2. **Paired Wilcoxon Signed-Rank Test** with Holm–Bonferroni correction.
3. **Moving-Block Bootstrap** ($B = 2,000$, block length $b = 18$) for 95% CIs on RMSE, MAE, $R^2$, and $\\Delta\\text{RMSE}$.
4. **Practical Engineering Significance:** CubeSat EPS monitoring threshold $\\Delta_{\\text{prac}} = 0.05\\text{ W}$ (~1.1% of nominal 4.43 W sunlit generation).
"""
        )
    )

    cells.append(
        code(
            """
stat_res = run_statistical_validation(mod_res["test_preds"])
print("=== MOVING-BLOCK BOOTSTRAP 95% CIs (TEST SET) ===")
display(stat_res["ci_df"].round(4))
print("\\n=== PAIRWISE STATISTICAL & PRACTICAL SIGNIFICANCE TESTS ===")
display(stat_res["tests_df"][["category", "model_A", "model_B", "delta_rmse_A_minus_B_W", "delta_rmse_ci95_low", "delta_rmse_ci95_high", "dm_sq_stat", "dm_sq_p_holm", "verdict"]].round(5))

display(Image(filename=str(FIGURES_DIR / "fig11_statistical_validation.png"), width=900))
"""
        )
    )

    # Section 7
    cells.append(
        md(
            """
## 7. Bonus Challenge: Space Weather vs. Satellite Solar Power Investigation
To prevent bimodal eclipse zeros (`0 W`) from masking subtle space weather effects, we condition our primary empirical tests on **pure sunlit 5-minute intervals (`sunlit_frac == 1.0`, $n = 3,587$)** and separately check the eclipse dark-voltage floor (~50 mV). We test:
1. Geomagnetic storm tiers (`SYM_H`), Solar Proton Events (`P10 >= 10 pfu`), and High-Speed Solar Wind Streams (`>= 600 km/s`).
2. Differential responses between Panel 1, Panel 2, and Panel 1/Panel 2 power ratio.
3. Voltage, current, and power consistency across all 23 cleaned space weather variables with Benjamini–Hochberg FDR correction.
4. Multi-lag delayed relationships from **0 minutes to 48 hours**.
5. Statistical power / Minimum Detectable Effect (MDE) at 80% power ($\\alpha = 0.05$).
"""
        )
    )

    cells.append(
        code(
            """
bonus_res = run_bonus_investigation(sat_clean, integrated)
print("=== BONUS CHALLENGE EXECUTIVE SUMMARY ===")
print(json.dumps(bonus_res["summary"], indent=2))
print("\\n=== GEOMAGNETIC, SPE & SOLAR WIND REGIME COMPARISONS ===")
display(bonus_res["regime_df"][["comparison", "target", "n_ref", "n_test", "diff_test_minus_ref", "ci95_diff_low", "ci95_diff_high", "mannwhitney_p", "mannwhitney_q_fdr", "cohens_d"]].round(5))

display(Image(filename=str(FIGURES_DIR / "fig12_bonus_storm_regimes.png"), width=900))
display(Image(filename=str(FIGURES_DIR / "fig13_bonus_lag_heatmap.png"), width=900))
display(Image(filename=str(FIGURES_DIR / "fig14_bonus_voltage_current_consistency.png"), width=900))
"""
        )
    )

    cells.append(
        md(
            """
## Conclusions & Engineering Takeaways
1. **Predictive Performance:** `HistGBR` achieves **RMSE = 0.1025–0.1029 W, MAE = 0.060 W, R² = 0.9977**, tightly approaching the theoretical **Bayes telemetry noise floor (~0.101 W)** and outperforming Naive Persistence (`1.308 W`), Orbital Persistence (`0.255 W`), Reference Ridge (`0.193 W`), MLP (`0.185 W`), and Random Forest (`0.168 W`) both statistically (Holm-adjusted DM $p < 10^{-6}$) and practically ($\\Delta > 0.05\\text{ W}$).
2. **Space Weather Ablation & G5 Storm OOD Stability:** Removing all space weather variables (`NoSW_FS3`) leaves predictive accuracy unchanged or slightly cleaner (`0.1025 W` vs `0.1029 W`, DM $p = 0.989$). Moreover, in purged expanding CV Fold 2 (trained pre-storm and tested on the May 10–12 G5 superstorm), unguarded continuous models with space weather inputs suffer severe out-of-distribution extrapolation (`MLP = 18.44 W`, `Ridge = 0.627 W` at `SYM_H <= -250 nT`), whereas bounded tree-based `HistGBR` remains invariant at `0.1026 W`.
3. **Bonus Challenge Finding:** Across 3,587 pure-sunlit 5-min bins—with 80% statistical power to detect shifts as small as **0.0259 W (0.59%)** during intense storms—observed differences across Quiet, Moderate, Intense, and G5 Superstorm (`SYM_H <= -250 nT`) intervals are **< 0.004 W (< 0.1%, Kruskal $p = 0.872$, all FDR $q \\ge 0.950$, max lagged $|\\rho| = 0.039$)**. We therefore report a scientifically justified **negative result**: May 2024 space weather disturbances produced no statistically or practically meaningful short-term degradation in this satellite's solar array telemetry.
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14.0"},
    }

    nb_path = NOTEBOOKS_DIR / "Space_Weather_Solar_Array_Analytics.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return nb_path


def execute_and_export_notebook(nb_path: Path) -> Path:
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbf.read(f, as_version=4)

    client = NotebookClient(nb, timeout=300, kernel_name="python3")
    client.execute()

    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    html_exporter = HTMLExporter()
    body, _ = html_exporter.from_notebook_node(nb)
    html_path = nb_path.with_suffix(".html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(body)
    return html_path


if __name__ == "__main__":
    p = create_notebook()
    print("Created notebook:", p)
    hp = execute_and_export_notebook(p)
    print("Executed notebook and exported HTML:", hp)
