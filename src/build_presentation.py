"""Build the 17-slide 16:9 executive presentation (.pptx) from verified pipeline outputs and 300-DPI figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from config import FIGURES_DIR, METRICS_DIR, PRESENTATION_DIR, ensure_dirs

NAVY = RGBColor(0x0F, 0x1E, 0x3D)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
TEAL = RGBColor(0x0D, 0x94, 0x88)
AMBER = RGBColor(0xD9, 0x77, 0x06)
RED = RGBColor(0xDC, 0x26, 0x26)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SLIDE_W = 13.333
SLIDE_H = 7.5


def _add_header_footer(slide, title: str, subtitle: str, slide_num: int, total_slides: int) -> None:
    # Navy header band
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(SLIDE_W), Inches(0.88))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = NAVY
    hdr.line.fill.background()

    # Accent stripe
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.88), Inches(SLIDE_W), Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    tf = slide.shapes.add_textbox(Inches(0.45), Inches(0.08), Inches(12.4), Inches(0.75)).text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.name = "Segoe UI"
    p1.font.size = Pt(20)
    p1.font.bold = True
    p1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(11)
    p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.14), Inches(9.5), Inches(0.28)).text_frame
    fp = ft.paragraphs[0]
    fp.text = "Space Weather & Satellite Solar Array Telemetry Analytics (May 2024)"
    fp.font.name = "Segoe UI"
    fp.font.size = Pt(9)
    fp.font.color.rgb = MUTED

    pg = slide.shapes.add_textbox(Inches(11.6), Inches(7.14), Inches(1.25), Inches(0.28)).text_frame
    pp = pg.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"{slide_num} / {total_slides}"
    pp.font.name = "Segoe UI"
    pp.font.size = Pt(9)
    pp.font.bold = True
    pp.font.color.rgb = MUTED


def _add_card(slide, x: float, y: float, w: float, h: float, title: str, bullets: list[str], accent: RGBColor = BLUE) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT_BG
    box.line.color.rgb = BORDER
    box.line.width = Pt(1)

    top_strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.06))
    top_strip.fill.solid()
    top_strip.fill.fore_color.rgb = accent
    top_strip.line.fill.background()

    tf = slide.shapes.add_textbox(Inches(x + 0.14), Inches(y + 0.10), Inches(w - 0.28), Inches(h - 0.16)).text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(12.5)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(4)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = "Segoe UI"
        p.font.size = Pt(10.5)
        p.font.color.rgb = SLATE
        p.space_after = Pt(3)


def _add_kpi_tile(slide, x: float, y: float, w: float, h: float, value: str, label: str, sub: str, accent: RGBColor = TEAL) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = accent
    box.line.width = Pt(1.5)

    tf = slide.shapes.add_textbox(Inches(x + 0.12), Inches(y + 0.10), Inches(w - 0.24), Inches(h - 0.18)).text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = value
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(22)
    p0.font.bold = True
    p0.font.color.rgb = accent

    p1 = tf.add_paragraph()
    p1.text = label
    p1.font.name = "Segoe UI"
    p1.font.size = Pt(11)
    p1.font.bold = True
    p1.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.text = sub
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(9.5)
    p2.font.color.rgb = MUTED


def _add_image_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    w = max_w
    h = w / aspect
    if h > max_h:
        h = max_h
        w = h * aspect
    dx = x + (max_w - w) / 2.0
    dy = y + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(dx), Inches(dy), width=Inches(w), height=Inches(h))


def _add_table(slide, x: float, y: float, w: float, h: float, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None, font_size: int = 9) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.font.name = "Segoe UI"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows, start=1):
        bg = WHITE if r_idx % 2 == 1 else LIGHT_BG
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Segoe UI"
            p.font.size = Pt(font_size)
            p.font.color.rgb = SLATE


def build_presentation() -> Path:
    ensure_dirs()

    with open(METRICS_DIR / "data_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(METRICS_DIR / "feature_metadata.json", "r", encoding="utf-8") as f:
        fmeta = json.load(f)
    with open(METRICS_DIR / "modeling_summary.json", "r", encoding="utf-8") as f:
        msum = json.load(f)
    with open(METRICS_DIR / "bonus_investigation.json", "r", encoding="utf-8") as f:
        bsum = json.load(f)

    fs_comp = pd.read_csv(METRICS_DIR / "feature_selection.csv")
    comp_cx = pd.read_csv(METRICS_DIR / "complexity_benchmark.csv")
    model_comp = pd.read_csv(METRICS_DIR / "model_comparison.csv")
    regime_df = pd.read_csv(METRICS_DIR / "regime_evaluation.csv")
    cv_storm = pd.read_csv(METRICS_DIR / "cv_storm_evaluation.csv")
    tests_df = pd.read_csv(METRICS_DIR / "statistical_tests_table.csv")
    boot_ci = pd.read_csv(METRICS_DIR / "bootstrap_cis.csv")
    bonus_reg = pd.read_csv(METRICS_DIR / "bonus_regime_comparisons.csv")

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]
    total_slides = 17

    # --- SLIDE 1: Title ---
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(SLIDE_W), Inches(SLIDE_H))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.75), Inches(1.4), Inches(0.08))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = TEAL
    accent_bar.line.fill.background()

    tf = s1.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(11.6), Inches(3.2)).text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Space Weather & Satellite Solar Array\nTelemetry Analytics"
    p.font.name = "Segoe UI"
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "\nEnd-to-End Telemetry Cleaning, Leak-Free Predictive Modeling, Statistical Validation & May 2024 G5 Storm Investigation"
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(16)
    p2.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    meta_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(5.45), Inches(11.7), Inches(1.15))
    meta_box.fill.solid()
    meta_box.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    meta_box.line.color.rgb = TEAL
    mtf = meta_box.text_frame
    mtf.word_wrap = True
    mp = mtf.paragraphs[0]
    mp.text = "Course Challenge Deliverable  |  Datasets: RAW_Satellite_Power_Panel1_Panel2_May2024.csv & All_spaceweather_5M.xlsx (goess_part_flux_P5M)"
    mp.font.name = "Segoe UI"
    mp.font.size = Pt(12)
    mp.font.bold = True
    mp.font.color.rgb = WHITE
    mp2 = mtf.add_paragraph()
    mp2.text = "Coverage: Sections 1–7 (100 Core Points + 8 Bonus Points)  •  Window: May 1–27, 2024 (432 Orbits + May 10–12 G5 Superstorm)"
    mp2.font.name = "Segoe UI"
    mp2.font.size = Pt(11)
    mp2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # --- SLIDE 2: Executive Summary ---
    s2 = prs.slides.add_slide(blank)
    _add_header_footer(s2, "Executive Summary & Headline Findings", "Key analytical outcomes across telemetry engineering, forecasting, and space weather impact", 2, total_slides)

    hgbr_row = model_comp.set_index("model_id").loc["HistGBR_All_FS1"]
    bayes_w = msum["bayes_noise_floor"]["theoretical_bayes_rmse_W"]
    _add_kpi_tile(s2, 0.50, 1.15, 2.9, 1.35, f"{hgbr_row['rmse_W']:.3f} W", "Best Test RMSE (HistGBR)", f"Near Bayes noise floor ({bayes_w:.3f} W); R²={hgbr_row['r2']:.4f}", TEAL)
    _add_kpi_tile(s2, 3.65, 1.15, 2.9, 1.35, "90.00 min", "Exact LEO Orbital Period", "432 orbits (45m sunlit / 45m eclipse); R²=1.000", BLUE)
    _add_kpi_tile(s2, 6.80, 1.15, 2.9, 1.35, "−0.0004 W", "Space Weather Gain (ΔRMSE)", "NoSW ablation matches All_FS1 (DM p = 0.989)", AMBER)
    _add_kpi_tile(s2, 9.95, 1.15, 2.9, 1.35, "p = 0.872", "G5 Storm Power Shift", "Max |ρ| = 0.039 across 0m–48h lags (FDR q ≥ 0.95)", RED)

    _add_card(s2, 0.50, 2.75, 6.0, 4.10, "Core Predictive Pipeline (Sections 2–6)", [
        "Audited & cleaned 38,876 1-min telemetry rows and 8,641 5-min space weather rows; dropped 868 untimestamped trailing rows & 100%-sentinel E_8/E4_0 columns.",
        "Verified physical laws (V=v_in/1000, P=VI, P_tot=P1+P2, AE=AU−AL) to < 5e-9 and confirmed zero row-shift lag via Proton vs SW density (r=0.806 at lag 0).",
        "Strictly prevented P=VI leakage: excluded all contemporaneous electrical measurements and estimated orbital period (90.00 min) on Training split only.",
        "HistGBR cut Test RMSE by 92% vs Naive Persistence (1.308 → 0.104 W) and 46% vs Reference Ridge (0.193 → 0.104 W); DM HAC p < 1e-10 & Δ > 0.05 W.",
        "Purged 5-fold expanding CV confirms stable accuracy even during the May 10–12 G5 superstorm (SYM_H = −497 nT)."
    ], BLUE)

    _add_card(s2, 6.80, 2.75, 6.05, 4.10, "Bonus Challenge & Scientific Conclusion (Section 7)", [
        "Conditioned tests on 3,587 pure-sunlit 5-min bins to eliminate bimodal eclipse variance (0 W vs 4.43 W), achieving 80% statistical power to detect shifts ≥ 0.0259 W (0.59%).",
        "Across Quiet, Moderate, Intense (≤−100 nT), and G5 Superstorm (≤−250 nT) tiers, mean sunlit power differs by < 0.004 W (< 0.1%, Kruskal p = 0.872).",
        "Panel 1 (2.404 W), Panel 2 (2.025 W), Panel Ratio (~1.187), Voltages (~8.0/8.1 V), Currents, and Eclipse Dark Voltage (~50 mV) show identical null response.",
        "Multi-lag scan (0 min to 48 hours) across 7 space weather drivers yields max |ρ| = 0.039 (all Benjamini–Hochberg FDR q ≥ 0.950).",
        "Conclusion: Scientifically justified negative result — May 2024 space weather caused no measurable short-term deterioration in this array's power telemetry."
    ], TEAL)

    # --- SLIDE 3: Section 1 Problem Statement ---
    s3 = prs.slides.add_slide(blank)
    _add_header_footer(s3, "1. Problem Statement & CubeSat EPS Engineering Context", "Operational motivation, telemetry monitoring goals, and analytical responsibilities", 3, total_slides)
    _add_card(s3, 0.50, 1.15, 6.0, 2.8, "Spacecraft Power Engineering Context", [
        "CubeSats in Low Earth Orbit (~90-min period) experience rapid thermal and illumination transitions every 45 minutes between sunlight and Earth's shadow.",
        "Dual-panel photovoltaic arrays (Panel 1 & Panel 2) feed the Electrical Power Subsystem (EPS) bus, requiring accurate baseline generation models for anomaly detection.",
        "May 2024 included the strongest geomagnetic storm in two decades (G5 Superstorm, SYM_H = −497 nT, SW speed = 996.5 km/s, S2 solar proton flux)."
    ], NAVY)
    _add_card(s3, 6.80, 1.15, 6.05, 2.8, "Analytical & Modeling Objectives", [
        "Objective 1: Audit multi-rate telemetry & space weather records, repair missing/sentinel artifacts, and verify physical sensor consistency.",
        "Objective 2: Forecast 5-minute Total Solar Power (W) strictly from causal past telemetry, orbital ephemeris harmonics, and space weather context.",
        "Objective 3: Quantify uncertainty via autocorrelation-aware tests and determine whether space weather measurably affects array output."
    ], BLUE)
    _add_card(s3, 0.50, 4.15, 12.35, 2.7, "Engineering Constraints & Modeling Guardrails", [
        "Zero Target Leakage: Contemporaneous Panel1/2 Voltage, Current, Power, and sunlit_frac at time t are strictly forbidden as predictors (since P_tot = V1·I1 + V2·I2).",
        "Temporal Causality: All splits and cross-validation folds respect strict chronological ordering with an 18-step (90-min) purge gap.",
        "CubeSat Compute Budget: Candidate algorithms must train in seconds and run inference in milliseconds with lightweight (< 1 MB) deployment footprint.",
        "Practical vs Statistical Significance: Improvements must exceed operational EPS noise tolerance (Δ_prac = 0.05 W, ~1.1% of 4.43 W sunlit baseline)."
    ], TEAL)

    # --- SLIDE 4: Section 2 Data Quality Forensics ---
    s4 = prs.slides.add_slide(blank)
    _add_header_footer(s4, "2. Data Understanding & Quality Forensics", "Before-and-after evidence of sentinel repair, trailing null removal, and lag-0 timestamp check", 4, total_slides)
    _add_image_fit(s4, FIGURES_DIR / "fig01_raw_data_audit.png", 0.45, 1.10, 7.65, 5.85)
    headers4 = ["Dataset / Issue", "Raw State", "Cleaning Action", "After State"]
    rows4 = [
        ["Satellite 1m CSV", "38,876 rows, 12 cols", "Verify UTC & P=VI", "0 nulls, 0 dups"],
        ["SW Trailing Rows", "868 rows w/ null time", "Drop null-time rows", "7,773 valid rows"],
        ["E_8 & E4_0 Flux", "100% (-100,000)", "Drop both columns", "Removed (23 cols)"],
        ["GOES P1..P100/E2", "2–4 (-100,000) rows", "NaN + time-interp", "0 remaining NaNs"],
        ["Proton Den/Temp", "292 (-999.9/-1000)", "NaN + time-interp", "0 remaining NaNs"],
        ["May 1 Time Gaps", "2 gaps (3 epochs)", "Reindex 5m + interp", "7,776 exact grid"],
    ]
    _add_table(s4, 8.20, 1.25, 4.70, 3.35, headers4, rows4, [1.25, 1.15, 1.25, 1.05], font_size=8.5)
    _add_card(s4, 8.20, 4.78, 4.70, 2.05, "Alignment & Identity Verification", [
        "AE == AU − AL holds to max error 4.5e-13.",
        "Proton_density vs SW_density peaks at lag 0 (r=0.806 post-row 5,000), proving zero row shift.",
        "100% UTC overlap across May 1–27 (7,776 5-min bins)."
    ], TEAL)

    # --- SLIDE 5: Orbital Cycle & Periodicity ---
    s5 = prs.slides.add_slide(blank)
    _add_header_footer(s5, "2. Physical Verification & Orbital Illumination Dynamics", "Dual-panel square-wave duty cycle, exact 90-min periodicity, and autocorrelation structure", 5, total_slides)
    _add_image_fit(s5, FIGURES_DIR / "fig02_orbital_cycle_and_panels.png", 0.45, 1.08, 6.15, 3.95)
    _add_image_fit(s5, FIGURES_DIR / "fig04_autocorrelation_and_fft.png", 6.70, 1.08, 6.15, 3.95)
    _add_card(s5, 0.45, 5.15, 12.40, 1.78, "Verified Physical Properties of Satellite Telemetry", [
        "Exact Unit & Power Consistency: max |v_in/1000 − V| < 5e-10; max |V·I − P| < 5e-9 W; max |P1+P2 − Total| = 1e-9 W across all 38,876 minutes.",
        "Bimodal Square-Wave Duty Cycle: 49.99% Eclipse (P = 0 W, dark floor V ≈ 0.050 V) vs 50.01% Sunlit (Panel 1 = 2.404 W, Panel 2 = 2.025 W, Total = 4.429 W, σ_1m = 0.316 W).",
        "Synchronized Switching & Harmonic Autocorrelation: 0 asymmetric eclipse minutes; 5-min power shows r = −0.9927 at lag 45m and r = +0.9919 at lag 90m (FFT peak = 90.0 min)."
    ], NAVY)

    # --- SLIDE 6: May 2024 G5 Storm Timeline ---
    s6 = prs.slides.add_slide(blank)
    _add_header_footer(s6, "2. Multi-Rate Integration Across the May 2024 G5 Superstorm", "27-day aligned dataset capturing extreme geomagnetic, solar wind, and proton events", 6, total_slides)
    _add_image_fit(s6, FIGURES_DIR / "fig03_may2024_storm_timeline.png", 0.45, 1.05, 8.60, 5.95)
    _add_card(s6, 9.20, 1.15, 3.68, 2.75, "Multi-Rate Integration Method", [
        "Aggregated 1-min telemetry into 5-min UTC bins (left-closed mean) plus sunlit_frac.",
        "Preserves true 5-min energy integral without 5× artificial upsampling of space weather.",
        "Produces 7,776 aligned 5-min bins: 3,587 pure sunlit, 3,590 pure eclipse, 599 transition bins."
    ], BLUE)
    _add_card(s6, 9.20, 4.10, 3.68, 2.80, "Storm Events Captured", [
        "May 11 G5 Superstorm: SYM_H reached −497.0 nT (extreme ring current intensification).",
        "High-Speed CME Stream: SW_speed peaked at 996.5 km/s on May 12; AE reached 3,540 nT.",
        "Solar Proton Events: P10 reached 388.9 pfu (S2 storm); daily sunlit power stayed flat (~4.40–4.44 W)."
    ], RED)

    # --- SLIDE 7: Section 3 Feature Engineering ---
    s7 = prs.slides.add_slide(blank)
    _add_header_footer(s7, "3. Feature Engineering & Anti-Leakage Architecture", "Train-only orbital ephemeris, causal lagged telemetry, log1p flux scaling, and relevance", 7, total_slides)
    _add_image_fit(s7, FIGURES_DIR / "fig05_feature_correlation_and_importance.png", 0.45, 1.08, 8.15, 5.85)
    _add_card(s7, 8.75, 1.15, 4.13, 2.85, "38 Engineered Features (3 Groups)", [
        "Group A — Orbital Harmonics (7): Train-only T0=90.000 min; phase + sin/cos (k=1,2,3).",
        "Group B — Causal Lags (17): Power lags (5m..180m), lagged V/I/ratio (t−1), rolling mean/std.",
        "Group C — Space Weather (14): log1p fluxes, SYM_H, AE, B_mag, Bz_south, P_dyn, 1h/3h storm context."
    ], BLUE)
    _add_card(s7, 8.75, 4.18, 4.13, 2.72, "Relevance & Distribution Evidence", [
        "log1p reduces P10 skewness dramatically while preserving storm-spike monotonicity.",
        "Permutation importance is dominated by pwr_lag_18 (90m), pwr_lag_9 (45m), and orb_phase_min.",
        "Space weather features show near-zero permutation importance (< 0.0005 W)."
    ], TEAL)

    # --- SLIDE 8: Feature Selection & Complexity ---
    s8 = prs.slides.add_slide(blank)
    _add_header_footer(s8, "3. Feature Selection Comparison & Algorithmic Complexity", "Validation-only selection across FS1–FS4 and empirical time/space profiling", 8, total_slides)
    _add_image_fit(s8, FIGURES_DIR / "fig06_feature_selection_and_complexity.png", 0.45, 1.08, 7.35, 5.80)

    h8 = ["Feature Set", "p", "Ridge Val", "HistGBR Val"]
    r8 = [
        [r["feature_set"], str(int(r["n_features"])), f"{r['ridge_val_rmse']:.4f} W", f"{r['histgbr_val_rmse']:.4f} W"]
        for _, r in fs_comp.iterrows()
    ]
    _add_table(s8, 7.95, 1.15, 4.90, 2.15, h8, r8, [1.80, 0.50, 1.25, 1.35], font_size=9)

    h8b = ["Pipeline Stage", "Time", "Space", "ms"]
    r8b = [
        [r["stage"][:24], r["time_complexity"], r["space_complexity"], f"{r['runtime_ms']:.1f}"]
        for _, r in comp_cx.iterrows()
    ]
    _add_table(s8, 7.95, 3.55, 4.90, 2.10, h8b, r8b, [2.15, 1.15, 0.90, 0.70], font_size=8.5)
    _add_card(s8, 7.95, 5.80, 4.90, 1.10, "Key Complexity & Selection Takeaway", [
        "Entire feature engineering + selection pipeline runs in < 2 seconds (< 20 MB RAM); FS3 (No-SW) matches FS1 on Validation."
    ], TEAL)

    # --- SLIDE 9: Section 4 Model Development ---
    s9 = prs.slides.add_slide(blank)
    _add_header_footer(s9, "4. Predictive Modeling Architecture & Temporal Validation", "Reference vs. advanced models, alternatives considered, and CubeSat operational constraints", 9, total_slides)
    h9 = ["Model Family", "Role", "Why Selected / Data Fit", "Alternatives Rejected", "Operational Limitations"]
    r9 = [
        ["Naive / Orbital Persist", "Non-Parametric Baselines", "Captures 5m persistence & 90m periodicity with zero parameters", "Global mean baseline (too high RMSE ~2.2 W)", "Lag-1 fails at terminator transitions; Lag-18 drifts under phase jitter"],
        ["Ridge Regression", "Reference Linear Model", "Tests Fourier harmonic + AR linear structure; fast & interpretable", "Unregularized OLS / Lasso (collinear harmonic instability)", "Linear boundary smooths sharp 0 ↔ 4.43 W step transitions (RMSE 0.19 W)"],
        ["Random Forest", "Advanced Bagging Trees", "Captures non-linear step transitions; variance reduction via bagging", "Single Decision Tree (high variance on transition bins)", "Larger serialized footprint (~2–4 MB) & slower inference than HistGBR"],
        ["HistGBR", "Advanced Boosting Trees", "Histogram binning O(N); sequential residual correction on transitions", "Deep LSTM / Transformer (over-parameterized for 7.7k rows)", "Cannot extrapolate outside training power range (safe for bounded PV)"],
        ["MLP Neural Net", "Advanced Smooth Non-Linear", "Universal smooth approximator over scaled harmonics + lags", "RBF SVR (O(N²–N³) scaling, heavy tuning)", "Requires StandardScaler; smooth activations blur sharp step edges"],
    ]
    _add_table(s9, 0.45, 1.12, 12.43, 4.15, h9, r9, [1.85, 1.65, 3.15, 2.85, 2.93], font_size=9)

    _add_card(s9, 0.45, 5.45, 12.43, 1.48, "Leak-Free Temporal Validation Protocol", [
        "Primary Chronological Split: Train = May 1–18 (5,148 rows, includes G5 storm) | Validation = May 19–22 (1,152 rows, tuning & FS) | Test = May 23–27 (1,440 rows, untouched).",
        "Secondary 5-Fold Purged Expanding-Window CV (gap = 18 steps = 90 min): Provides out-of-sample generalization metrics across the May 10–12 G5 superstorm."
    ], NAVY)

    # --- SLIDE 10: Section 5 Quantitative Performance & Ablation ---
    s10 = prs.slides.add_slide(blank)
    _add_header_footer(s10, "5. Model Evaluation & Space Weather Feature Ablation", "Test set performance (N = 1,440) vs. theoretical Bayes telemetry noise floor", 10, total_slides)
    _add_image_fit(s10, FIGURES_DIR / "fig07_model_comparison_bar.png", 0.40, 1.08, 7.75, 5.75)

    h10 = ["Model (Test N=1,440)", "RMSE (W)", "MAE (W)", "R²", "nRMSE%"]
    show_ids = [
        "HistGBR_All_FS1",
        "HistGBR_NoSW_FS3",
        "HistGBR_Lean_FS4",
        "RandomForest_All_FS1",
        "MLP_All_FS1",
        "Ridge_All_FS1",
        "Orbital_Persist_Lag18",
        "Naive_Persist_Lag1",
    ]
    mc_idx = model_comp.set_index("model_id")
    r10 = [
        [mid, f"{mc_idx.loc[mid, 'rmse_W']:.4f}", f"{mc_idx.loc[mid, 'mae_W']:.4f}", f"{mc_idx.loc[mid, 'r2']:.4f}", f"{mc_idx.loc[mid, 'nrmse_sunlit_pct']:.2f}%"]
        for mid in show_ids
    ]
    _add_table(s10, 8.25, 1.15, 4.65, 3.65, h10, r10, [1.85, 0.75, 0.75, 0.65, 0.65], font_size=8.5)
    _add_card(s10, 8.25, 4.95, 4.65, 1.95, "Engineering Interpretation", [
        f"Bayes Floor = {msum['bayes_noise_floor']['theoretical_bayes_rmse_W']:.3f} W (intrinsic 5-min sunlit telemetry noise).",
        "HistGBR achieves 0.104 W (2.35% of sunlit power) — capturing 99.77% of variance.",
        "Removing space weather (NoSW_FS3) leaves RMSE virtually identical (0.104 W vs 0.104 W)."
    ], TEAL)

    # --- SLIDE 11: Trajectory & Residual Diagnostics ---
    s11 = prs.slides.add_slide(blank)
    _add_header_footer(s11, "5. Prediction Tracking & Residual Error Diagnostics", "Sharp terminator transition tracking and residual whiteness verification", 11, total_slides)
    _add_image_fit(s11, FIGURES_DIR / "fig08_actual_vs_predicted_zoom.png", 0.45, 1.05, 6.20, 3.30)
    _add_image_fit(s11, FIGURES_DIR / "fig09_error_diagnostics.png", 6.75, 1.05, 6.15, 5.85)
    _add_card(s11, 0.45, 4.48, 6.20, 2.42, "Diagnostic Insights & Failure Modes", [
        "Ridge smooths step boundaries (residual ACF spikes at orbital lags, σ = 0.19 W).",
        "HistGBR tracks sharp 0 ↔ 4.43 W transitions cleanly; residual ACF stays inside 95% white-noise band.",
        "Primary Remaining Error: 1-min terminator quantization jitter (±1 min around 45m/90m boundaries) during partial 5-min bins."
    ], BLUE)

    # --- SLIDE 12: Regime & Storm Generalization ---
    s12 = prs.slides.add_slide(blank)
    _add_header_footer(s12, "5. Generalization Across Operating & Space Weather Regimes", "Stratified performance across Sunlit/Eclipse/Transition bins and G5 Superstorm CV", 12, total_slides)
    _add_image_fit(s12, FIGURES_DIR / "fig10_regime_and_storm_performance.png", 0.45, 1.05, 8.25, 5.85)
    _add_card(s12, 8.85, 1.15, 4.03, 2.75, "Operating Regime Breakdown", [
        "Pure Eclipse (frac=0): HistGBR RMSE = 0.022 W (MAE = 0.003 W).",
        "Pure Sunlit (frac=1): HistGBR RMSE = 0.144 W (matches intrinsic 5m sensor noise).",
        "Orbital Transition (0<frac<1): HistGBR RMSE = 0.104 W vs >3.5 W for Lag-1."
    ], BLUE)
    _add_card(s12, 8.85, 4.10, 4.03, 2.80, "G5 Storm OOD Extrapolation Insight", [
        "Purged 5-fold CV tests Fold 2 (trained pre-storm) out-of-sample on the May 10–12 G5 superstorm (SYM_H ≤ −250 nT).",
        "Unbounded continuous models with SW inputs extrapolate wildly OOD: MLP = 18.44 W, Ridge = 0.627 W!",
        "Bounded tree HistGBR stays rock-solid (0.103 W) — proving SW inputs create OOD fragility without gain."
    ], TEAL)

    # --- SLIDE 13: Section 6 Statistical Validation ---
    s13 = prs.slides.add_slide(blank)
    _add_header_footer(s13, "6. Statistical Validation & Practical Engineering Significance", "Autocorrelation-aware Diebold–Mariano HAC, Moving-Block Bootstrap & EPS threshold", 13, total_slides)
    _add_image_fit(s13, FIGURES_DIR / "fig11_statistical_validation.png", 0.45, 1.05, 7.65, 5.80)

    h13 = ["Comparison (A vs B)", "ΔRMSE (W)", "DM p_holm", "Verdict"]
    sel_cats = ["Adv vs Naive", "Adv vs Orbital Persist", "Adv vs Reference", "Adv vs Adv", "SW Ablation (HistGBR)", "SW Ablation (Ridge)"]
    t13 = tests_df[tests_df["category"].isin(sel_cats)].head(7)
    r13 = [
        [
            f"{r['model_A'].replace('_All_FS1','').replace('_NoSW_FS3','(NoSW)').replace('_Lag1','')} vs {r['model_B'].replace('_All_FS1','')}",
            f"{r['delta_rmse_A_minus_B_W']:+.4f}",
            f"{r['dm_sq_p_holm']:.2e}" if r["dm_sq_p_holm"] < 0.01 else f"{r['dm_sq_p_holm']:.3f}",
            "Stat & Prac" if "Statistically & Practically" in r["verdict"] else "Not Sig",
        ]
        for _, r in t13.iterrows()
    ]
    _add_table(s13, 8.20, 1.15, 4.68, 3.30, h13, r13, [1.95, 0.85, 0.90, 0.98], font_size=8.2)
    _add_card(s13, 8.20, 4.60, 4.68, 2.28, "Hypotheses & Practical Distinction", [
        "H0: Equal predictive accuracy under Newey–West HAC (L=18) & Wilcoxon + Holm–Bonferroni.",
        "Practical Threshold: Δ_prac = 0.05 W (~1.1% EPS budget); MBB block = 18 steps (B = 2,000).",
        "HistGBR beats all baselines both statistically and practically; Space Weather adds ΔRMSE ≈ 0.000 W (p > 0.5)."
    ], NAVY)

    # --- SLIDE 14: Bonus Challenge Regimes & Panels ---
    s14 = prs.slides.add_slide(blank)
    _add_header_footer(s14, "7. Bonus Challenge: Geomagnetic Regimes & Dual-Panel Response", "Pure sunlit conditioning (n = 3,587) removes eclipse variance to test subtle shifts", 14, total_slides)
    _add_image_fit(s14, FIGURES_DIR / "fig12_bonus_storm_regimes.png", 0.45, 1.05, 8.20, 5.80)

    b_sub = bonus_reg[bonus_reg["target"] == "Total_Solar_Power_W"].head(4)
    h14 = ["Regime Test (Total Power)", "Diff (W)", "MW p", "d"]
    r14 = [
        [r["comparison"].split(" vs ")[0][:20], f"{r['diff_test_minus_ref']:+.4f}", f"{r['mannwhitney_p']:.3f}", f"{r['cohens_d']:+.3f}"]
        for _, r in b_sub.iterrows()
    ]
    _add_table(s14, 8.78, 1.15, 4.10, 2.30, h14, r14, [1.85, 0.80, 0.72, 0.73], font_size=8.5)
    _add_card(s14, 8.78, 3.65, 4.10, 3.20, "Power & Panel Parity Findings", [
        f"Kruskal–Wallis across 4 SYM_H tiers: H = {bsum['kruskal_wallis_4_storm_tiers']['H_stat']:.2f}, p = {bsum['kruskal_wallis_4_storm_tiers']['p_value']:.3f}.",
        f"80% Statistical Power MDE: {bsum['minimum_detectable_effect_80pct_power']['intense_vs_quiet_W']:.3f} W ({bsum['minimum_detectable_effect_80pct_power']['intense_vs_quiet_pct']:.2f}%) for Intense storms — we could detect even a 0.6% drop.",
        "Panel 1, Panel 2, and Panel Ratio (~1.187) show zero differential degradation."
    ], TEAL)

    # --- SLIDE 15: Bonus Challenge Lags & V/I/P ---
    s15 = prs.slides.add_slide(blank)
    _add_header_footer(s15, "7. Bonus Challenge: Multi-Lag Scan (0m–48h) & V/I/P Consistency", "Consistent negative evidence across delays, voltages, currents, and eclipse dark floor", 15, total_slides)
    _add_image_fit(s15, FIGURES_DIR / "fig13_bonus_lag_heatmap.png", 0.45, 1.05, 6.25, 3.40)
    _add_image_fit(s15, FIGURES_DIR / "fig14_bonus_voltage_current_consistency.png", 6.80, 1.05, 6.08, 5.85)
    _add_card(s15, 0.45, 4.58, 6.25, 2.32, "Physical & Scientific Explanation of Negative Result", [
        f"All 210 lag×driver correlations (0m–48h) yield max |ρ| = {bsum['max_abs_spearman_rho_any_lag']:.3f} (all FDR q ≥ {bsum['min_fdr_q_any_lag']:.2f}).",
        "All 161 lag-0 V/I/P × Space Weather correlations & eclipse dark voltage (~50 mV) are null.",
        "Physics Reasoning: Geomagnetic storms disturb Earth's magnetosphere, NOT total solar irradiance (~1361 W/m²); radiation degradation (TID/NIEL) is cumulative over months/years, not a sudden May 11 step drop."
    ], RED)

    # --- SLIDE 16: Technical Decision Log ---
    s16 = prs.slides.add_slide(blank)
    _add_header_footer(s16, "Technical Decision Log", "Traceable engineering decisions, alternatives considered, justifications, and limitations", 16, total_slides)
    h16 = ["Decision", "Alternative Considered", "Justification", "Limitation"]
    r16 = [
        ["5-min aggregation + inner join", "Upsample SW 5× to 1-min", "Matches native SW cadence without duplicating labels", "Blurs 1-min terminator edges into partial bins"],
        ["Drop 868 null-time rows + E_8/E4_0", "Synthesize timestamps / median-fill", "Avoids fabricating 100%-missing channels & misalignment", "Limits overlap to May 1–27 (27 days)"],
        ["Exclude contemporaneous V/I/P_1/2", "Use raw V/I as predictors", "Eliminates trivial P = V·I arithmetic leakage", "Predictions bounded by ~0.10 W sensor noise floor"],
        ["Train-only T0=90m & Fourier k=1..3", "Full-dataset period fit", "Prevents test-set phase leakage; models square wave", "Assumes stable circular orbit across May 2024"],
        ["Purged Expanding CV (gap=18)", "Random k-fold CV", "Prevents lag-18 autocorrelation leak; covers G5 storm", "Test window (May 23–27) is mostly quiet/moderate"],
        ["DM Newey–West HAC + MBB (b=18)", "Naive i.i.d. t-test / bootstrap", "Accounts for 90-min orbital error autocorrelation", "Assumes covariance stationarity over 5-day test"],
        ["Pure-sunlit test for Bonus (n=3,587)", "Correlate full bimodal series", "Removes 0 vs 4.43 W swing; achieves 0.026 W MDE", "Measures 0–48h acute response, not multi-year TID"],
    ]
    _add_table(s16, 0.45, 1.12, 12.43, 5.80, h16, r16, [2.65, 2.45, 4.18, 3.15], font_size=9.5)

    # --- SLIDE 17: Conclusions & Recommendations ---
    s17 = prs.slides.add_slide(blank)
    _add_header_footer(s17, "Conclusions & Operational CubeSat EPS Recommendations", "Summary of deliverables, validated capabilities, and recommended deployment actions", 17, total_slides)
    _add_card(s17, 0.50, 1.15, 6.0, 5.65, "Core Conclusions", [
        "Data Readiness: Repaired 868 untimestamped rows, 2 sentinel-dead electron channels, 590+ intermittent sentinels, and 3 May 1 gaps with 100% UTC alignment.",
        f"Predictive Accuracy: HistGBR achieves {hgbr_row['rmse_W']:.3f} W RMSE ({hgbr_row['nrmse_sunlit_pct']:.2f}% nRMSE, R² = {hgbr_row['r2']:.4f}), matching the {bayes_w:.3f} W Bayes telemetry noise floor.",
        "Feature Economy: Orbital harmonics + 1–18 step lags drive >99.7% of predictability; space weather features add zero gain and destabilize unbounded linear/MLP models during storms.",
        "Bonus Challenge Verdict: High-power testing (MDE = 0.026 W) confirms NO measurable short-term solar power degradation during the May 2024 G5 superstorm."
    ], NAVY)
    _add_card(s17, 6.80, 1.15, 6.05, 5.65, "Operational Engineering Recommendations", [
        "Onboard Deployment: Deploy lightweight HistGBR (No-SW lean model) for real-time EPS health monitoring & anomaly alerting when residuals exceed ±0.35 W (3σ).",
        "Telemetry Firmware: Upgrade onboard/ground ingest to replace magic sentinels (-100000, -999.9) with explicit IEEE-NaN + quality flags.",
        "Orbit-Phase Awareness: Include sub-minute ephemeris terminator flags to eliminate the remaining 5-min transition quantization error.",
        "Long-Horizon Monitoring: Track cumulative proton fluence (∫P10 dt) across 6–24 months to detect gradual TID/NIEL cell degradation beyond this 27-day window."
    ], TEAL)

    out_path = PRESENTATION_DIR / "Space_Weather_Solar_Array_Analytics_Presentation.pptx"
    prs.save(out_path)
    return out_path


if __name__ == "__main__":
    p = build_presentation()
    print("Saved presentation:", p)
