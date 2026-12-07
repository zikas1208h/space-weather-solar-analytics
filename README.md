# Space Weather & Satellite Solar Array Telemetry Analytics

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=flat-square&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Executed%20Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2EA44F?style=flat-square)

End-to-end, reproducible Python analytics pipeline, 12-model chronological predictive benchmark, statistical validation suite, and Bonus Challenge investigation analyzing satellite solar array telemetry across the historic **May 2024 G5 Geomagnetic Superstorm** (peak `SYM_H = -497.0 nT`, solar wind `996.5 km/s`, P10 proton flux `388.91 pfu`).

---

## Key Highlights

- **Near Bayes-Optimal Forecasting:** Best model (`HistGBR_NoSW_FS3`) achieves **RMSE = 0.10245 W** and **R² = 0.99775** on strict chronological test data — within **1.7%** of the theoretical Bayes noise floor (**0.1007 W**).
- **Lean Production Alternative:** An 8-feature model (`HistGBR_Lean_FS4`) matches full-feature accuracy (**RMSE = 0.10256 W**, Diebold-Mariano `p = 0.515`, model size `336 KB`, `~4 ms / 1k rows` inference).
- **G5 Superstorm Robustness:** Under cross-validation during G5 Superstorm conditions (`SYM_H <= -250 nT`, `n = 237`), `HistGBR` holds steady at **0.10255 W RMSE** (vs `0.10550 W` Quiet), while `Ridge` degrades to `0.6274 W` and `MLP` diverges to `18.4421 W`.
- **Statistically Rigorous Negative Finding (Bonus Challenge):** Across `3,587` pure sunlit 5-min bins, Kruskal-Wallis (`H = 0.7044, p = 0.8722`) and Mann-Whitney G5 vs. Quiet comparison (`-0.00171 W` / `-0.039%`, `q_FDR = 0.9778`) demonstrate **no statistically or practically meaningful solar-array power degradation** from space weather, powered to 80% MDE of `0.59%–0.89%`.
- **Full Reproducibility:** Single command (`python src/run_all.py`) regenerates all processed datasets, 23 metric files, 14 300-DPI figures, an executed Jupyter Notebook, and a 17-slide executive PowerPoint deck (`22.51 MB` peak memory).

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw 1-min Satellite Telemetry (38,876 rows)"] --> C["Data Alignment & Cleaning (5-min UTC Grid, 7,776 rows)"]
    B["5-min GOES Space Weather (May 2024 G5 Storm)"] --> C
    C --> D["Feature Engineering & Regime Tagging"]
    D --> E["Chronological Modeling Benchmark (12 Models)"]
    E --> F["Statistical Validation (Diebold-Mariano, Holm, Bootstrap)"]
    D --> G["Bonus Challenge Investigation (Storm Regimes & Lag Scan)"]
    F --> H["Outputs: 14 Figures, 23 Metrics, Notebook & 17-Slide Deck"]
    G --> H
```

---

## Dataset & Chronological Split

| Partition | UTC Window | Rows | Purpose |
| :--- | :--- | :---: | :--- |
| **Train** | `2024-05-01 03:00` → `2024-05-18 23:55` | 5,148 | Model fitting & time-series CV (includes May 10–11 G5 storm) |
| **Validation** | `2024-05-19 00:00` → `2024-05-22 23:55` | 1,152 | Hyperparameter tuning & feature selection |
| **Test** | `2024-05-23 00:00` → `2024-05-27 23:55` | 1,440 | Strict out-of-time final evaluation |

- **Raw Satellite Telemetry:** `38,876 × 12` (60s cadence, 0 nulls, 0 duplicates, 50.01% sunlit / 49.99% eclipse).
- **Integrated 5-min Dataset:** `7,776 × 33` (100% alignment match rate: `3,587` sunlit, `3,584` eclipse, `605` transition bins, 0 nulls).

---

## Model Benchmark Results (Out-of-Time Test Set)

| Model | Features | Test RMSE (W) | Test MAE (W) | Test R² | Sunlit NRMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`HistGBR_NoSW_FS3`** *(Best)* | 24 | **0.10245** | **0.06004** | **0.99775** | **2.315%** |
| **`HistGBR_Lean_FS4`** *(Compact)* | 8 | 0.10256 | 0.06049 | 0.99775 | 2.317% |
| `HistGBR_All_FS1` | 39 | 0.10288 | 0.06029 | 0.99773 | 2.324% |
| `RandomForest_NoSW_FS3` | 24 | 0.16717 | 0.09063 | 0.99401 | 3.776% |
| `MLP_NoSW_FS3` | 24 | 0.17716 | 0.10358 | 0.99327 | 4.002% |
| `Ridge_NoSW_FS3` | 24 | 0.19257 | 0.11062 | 0.99205 | 4.350% |
| `Orbital_Persist_Lag18` | 1 | 0.25528 | 0.12778 | 0.98603 | 5.767% |
| `Naive_Persist_Lag1` | 1 | 1.30759 | 0.55908 | 0.63357 | 29.540% |

*Theoretical Bayes Noise Floor: `0.1007 W` (`sunlit_5m_noise_std = 0.1424 W`). Space-weather feature ablation (`NoSW_FS3` vs `All_FS1`) shows no significant gain across HistGBR (`p = 0.247`), RandomForest (`p = 0.367`), or Ridge (`p = 0.581`).*

---

## Visual Highlights

### May 2024 G5 Geomagnetic Storm Timeline
![May 2024 Storm Timeline](outputs/figures/fig03_may2024_storm_timeline.png)

### 12-Model Predictive Benchmark & Zoomed Forecast Fit
![Model Comparison Benchmark](outputs/figures/fig07_model_comparison_bar.png)
![Actual vs Predicted Zoom](outputs/figures/fig08_actual_vs_predicted_zoom.png)

### Bonus Challenge — Storm Regime Power Distribution
![Bonus Challenge Storm Regimes](outputs/figures/fig12_bonus_storm_regimes.png)

---

## Project Structure

```text
├── data/
│   ├── raw/                  # Original satellite telemetry CSV & GOES space weather Excel
│   └── processed/            # Cleaned & aligned 5-minute analytical dataset
├── docs/
│   └── TECHNICAL_DECISION_LOG.md
├── notebooks/
│   ├── Space_Weather_Solar_Array_Analytics.ipynb
│   └── Space_Weather_Solar_Array_Analytics.html
├── outputs/
│   ├── figures/              # 14 publication-grade 300-DPI PNG figures
│   └── metrics/              # 23 CSV/JSON audit, benchmark & statistical validation files
├── presentation/
│   └── Space_Weather_Solar_Array_Analytics_Presentation.pptx   # 17-slide executive deck
├── src/
│   ├── config.py             # Paths, chronological splits & orbital constants
│   ├── data_pipeline.py      # Ingestion, auditing & 5-min alignment
│   ├── features.py           # Orbital, lag & space-weather feature engineering
│   ├── modeling.py           # 12-model training, tuning & complexity benchmarks
│   ├── stats_validation.py   # Diebold-Mariano, Holm correction & bootstrap CIs
│   ├── bonus_spaceweather.py # Storm-tier tests, lag scans & power/MDE analysis
│   ├── visualizations.py     # Automated generation of all 14 figures
│   ├── build_notebook.py     # Programmatic Jupyter notebook execution
│   ├── build_presentation.py # Automated PPTX executive deck builder
│   └── run_all.py            # Single-command full pipeline orchestrator
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/zikas1208h/space-weather-solar-analytics.git
cd space-weather-solar-analytics
pip install -r requirements.txt
python src/run_all.py
```

---

## License & Author
Released under the [MIT License](LICENSE).  
**Mazen Hossam** — [Zikas1208h@gmail.com](mailto:Zikas1208h@gmail.com)
