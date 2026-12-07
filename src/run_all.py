"""End-to-end master pipeline runner for Sections 2 through 7 and figure generation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bonus_spaceweather import run_bonus_investigation
from config import METRICS_DIR, ensure_dirs
from data_pipeline import run_data_pipeline
from features import run_feature_pipeline
from modeling import run_modeling_pipeline
from stats_validation import run_statistical_validation
from visualizations import generate_all_figures


def main() -> None:
    """Execute the full analytical pipeline and print verification summary."""
    ensure_dirs()
    t0 = time.perf_counter()

    print("[1/6] Running Section 2: Data Audit, Cleaning & Multi-Rate Integration...")
    sat_clean, _, integrated, audit = run_data_pipeline()

    print("[2/6] Running Section 3: Feature Engineering, Selection & Complexity Analysis...")
    feat_res = run_feature_pipeline(sat_clean, integrated)

    print("[3/6] Running Sections 4 & 5: Modeling, Temporal CV & Regime Evaluation...")
    mod_res = run_modeling_pipeline(feat_res["features_df"], feat_res["meta"])

    print("[4/6] Running Section 6: Statistical Validation & Practical Significance...")
    stat_res = run_statistical_validation(mod_res["test_preds"])

    print("[5/6] Running Section 7: Bonus Challenge — Space Weather Impact Investigation...")
    bonus_res = run_bonus_investigation(sat_clean, integrated)

    print("[6/6] Generating 14 publication-grade figures (300 DPI)...")
    figs = generate_all_figures()

    elapsed = time.perf_counter() - t0
    print(f"\nPipeline completed in {elapsed:.2f} s. Generated {len(figs)} figures.")
    print("\n--- TOP MODEL COMPARISON (TEST SET N=1,440) ---")
    print(
        mod_res["comparison"][["model_id", "n_features", "rmse_W", "mae_W", "r2", "nrmse_sunlit_pct"]]
        .head(8)
        .to_string(index=False)
    )
    print("\n--- BONUS INVESTIGATION SUMMARY ---")
    print(json.dumps(bonus_res["summary"], indent=2))
    print("\n--- KEY STATISTICAL TESTS ---")
    print(
        stat_res["tests_df"][["category", "model_A", "model_B", "delta_rmse_A_minus_B_W", "dm_sq_p_holm", "verdict"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
