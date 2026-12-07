# Space Weather & Satellite Solar Array Telemetry Analytics

Comprehensive, end-to-end analytical pipeline, predictive modeling benchmark, statistical validation suite, Bonus Challenge investigation, executed Jupyter Notebook, and executive presentation for **Space Weather & Satellite Solar Array Telemetry Analytics (May 2024)**.

## Project Structure
- `data/raw/`: Original datasets (`RAW_Satellite_Power_Panel1_Panel2_May2024.csv`, `All_spaceweather_5M.xlsx`).
- `data/processed/`: Cleaned 1-min telemetry, cleaned 5-min space weather, aligned `integrated_5m.csv`, and leak-free `features_5m.csv`.
- `src/`: Modular, reproducible Python pipeline (`config.py`, `data_pipeline.py`, `features.py`, `modeling.py`, `stats_validation.py`, `bonus_spaceweather.py`, `visualizations.py`, `build_notebook.py`, `build_presentation.py`, `run_all.py`).
- `notebooks/`: Executed `Space_Weather_Solar_Array_Analytics.ipynb` (portable relative paths) and HTML export.
- `presentation/`: `Space_Weather_Solar_Array_Analytics_Presentation.pptx` (17 slides).
- `outputs/`: All metric tables/JSONs (`outputs/metrics/`) and 14 300-DPI figures (`outputs/figures/`).
- `docs/TECHNICAL_DECISION_LOG.md`: Structured log of engineering decisions, alternatives, justifications, and limitations.

## Quick Start
```bash
pip install -r requirements.txt
python src/run_all.py
```
