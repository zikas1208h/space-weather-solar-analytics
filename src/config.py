"""Central configuration, constants, and styling for the Space Weather & Solar Array Analytics pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
PRESENTATION_DIR = PROJECT_ROOT / "presentation"
DOCS_DIR = PROJECT_ROOT / "docs"

SAT_RAW_PATH = DATA_RAW / "RAW_Satellite_Power_Panel1_Panel2_May2024.csv"
SW_RAW_PATH = DATA_RAW / "All_spaceweather_5M.xlsx"
SW_SHEET_NAME = "goess_part_flux_P5M"

RANDOM_SEED = 42

# Strict chronological splits (UTC)
TRAIN_END = "2024-05-19 00:00:00+00:00"
VAL_END = "2024-05-23 00:00:00+00:00"

# Orbital & domain constants
NOMINAL_ORBIT_MIN = 90.0
STEPS_PER_ORBIT_5M = 18  # 18 * 5 min = 90 min
PRACTICAL_DELTA_W = 0.05  # CubeSat EPS practical engineering threshold (~1.1% of 4.43 W sunlit mean)
DPI = 300

# Clean color palette
PALETTE = {
    "navy": "#0F1E3D",
    "blue": "#1D4ED8",
    "sky": "#0284C7",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#475569",
    "light_gray": "#E2E8F0",
    "bg": "#FFFFFF",
}


def ensure_dirs() -> None:
    """Create all output directories if they do not exist."""
    for d in (DATA_PROCESSED, METRICS_DIR, FIGURES_DIR, NOTEBOOKS_DIR, PRESENTATION_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
