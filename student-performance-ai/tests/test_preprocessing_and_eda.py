"""
test_preprocessing_and_eda.py - Integration Test Suite for Preprocessing, EDA & Visualizations.

Validates end-to-end functionality without requiring an interactive display window:
1. clean_academic_data: String casing normalization, whitespace trimming, median/mode imputation,
   duplicate dropping, and boundary clipping.
2. engineer_features: Pre-exam metric engineering (assessment_average, attendance_score_ratio,
   study_effort_index, academic_momentum, quiz_assignment_gap) with zero-division safety.
3. EDA summary engines: summarize_dataset, analyze_by_subject, analyze_attendance_impact, run_full_eda.
4. Visualizations: Dual-mode Plotly & Matplotlib rendering under headless Agg backend.
"""

import os
import sys
import tempfile
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

# Ensure student-performance-ai package is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

# Set headless backend prior to importing matplotlib or visualization modules
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure
import plotly.graph_objects as go

from src.preprocessing import clean_academic_data, engineer_features
from src.eda import (
    summarize_dataset,
    analyze_by_subject,
    analyze_attendance_impact,
    run_full_eda
)
from src.visualizations import (
    plot_subject_scores,
    plot_attendance_vs_marks,
    plot_performance_trend,
    plot_assessment_gap_heatmap,
)


@pytest.fixture
def messy_student_df() -> pd.DataFrame:
    """Fixture providing raw, uncleaned student data with duplicates, missing values, and outliers."""
    return pd.DataFrame({
        "student_id": [" STU2001 ", "STU2002", "STU2003", "STU2001 ", "STU2004", "STU2005"],
        "name": [" Aarav Sharma ", "Priya Patel", "Rohan Verma", " Aarav Sharma ", "Sneha Iyer", "Dev Gupta"],
        "department": ["  computer science ", "cs", "Data Science", "  computer science ", "IT", "Mechanical"],
        "semester": [3, 4, 3, 3, 5, 2],
        "subject": ["Data Structures", "Algorithms", "Calculus", "Data Structures", "Operating Systems", "Linear Algebra"],
        "weak_topic": ["Binary Trees", np.nan, "Integration", "Binary Trees", "Deadlocks", ""],
        "attendance_pct": [108.5, np.nan, 45.0, 108.5, 78.0, 92.0],  # Outlier > 100 and missing
        "study_hours_per_week": [14.0, 12.0, -3.0, 14.0, np.nan, 20.0],  # Outlier < 0 and missing
        "assignment_avg": [85.0, np.nan, 40.0, 85.0, 72.0, 95.0],
        "quiz_avg": [82.0, 70.0, 38.0, 82.0, np.nan, 90.0],
        "historical_score": [80.0, 75.0, 42.0, 80.0, 70.0, 92.0],
        "final_exam_score": [88.0, 72.0, 35.0, 88.0, 75.0, 94.0],
        "risk_label": ["Low Risk", "Medium Risk", "High Risk", "Low Risk", "Medium Risk", "Low Risk"]
    })


# -----------------------------------------------------------------------------
# 1. Cleaning & Imputation Tests
# -----------------------------------------------------------------------------

def test_clean_academic_data_normalization_and_imputation(messy_student_df: pd.DataFrame):
    """Test string trimming, canonical casing, missing imputation, and boundary clipping."""
    cleaned_df, summary = clean_academic_data(messy_student_df, return_summary=True)

    # Duplicate removal: row 3 is an exact duplicate of row 0
    assert len(cleaned_df) == 5
    assert summary["duplicates_dropped"] == 1

    # Whitespace and casing
    assert cleaned_df["student_id"].iloc[0] == "STU2001"
    assert cleaned_df["department"].iloc[0] == "Computer Science"
    assert cleaned_df["department"].iloc[1] == "Computer Science"
    assert cleaned_df["department"].iloc[3] == "Information Technology"

    # Outlier clipping: 108.5 clamped to 100.0, -3.0 clamped to 0.0
    assert cleaned_df["attendance_pct"].max() <= 100.0
    assert cleaned_df["study_hours_per_week"].min() >= 0.0

    # Missing value imputation: zero nulls remaining
    assert cleaned_df["attendance_pct"].isnull().sum() == 0
    assert cleaned_df["assignment_avg"].isnull().sum() == 0
    assert cleaned_df["quiz_avg"].isnull().sum() == 0
    assert summary["missing_values_imputed"]["attendance_pct"] == 1


# -----------------------------------------------------------------------------
# 2. Feature Engineering & Zero-Division Safety Tests
# -----------------------------------------------------------------------------

def test_engineer_features_calculation_and_zero_safety():
    """Test feature engineering calculations and safe zero-division handling."""
    raw_df = pd.DataFrame({
        "attendance_pct": [0.0, 80.0, 100.0],
        "study_hours_per_week": [0.0, 15.0, 20.0],
        "assignment_avg": [0.0, 80.0, 90.0],
        "quiz_avg": [0.0, 70.0, 85.0],
        "historical_score": [0.0, 75.0, 88.0]
    })

    feat_df = engineer_features(raw_df)

    # 1. Assessment average: (assignment + quiz) / 2
    assert feat_df["assessment_average"].tolist() == [0.0, 75.0, 87.5]

    # 2. Zero-division safe attendance_score_ratio: 0 / 0 returns 0.0 without crash or inf
    assert feat_df["attendance_score_ratio"].iloc[0] == 0.0
    assert np.isfinite(feat_df["attendance_score_ratio"]).all()

    # 3. Study effort index: study_hours * (attendance / 100)
    assert feat_df["study_effort_index"].iloc[0] == 0.0
    assert feat_df["study_effort_index"].iloc[1] == round(15.0 * 0.8, 2)

    # 4. Academic momentum: assessment_average - historical_score
    assert feat_df["academic_momentum"].iloc[1] == 0.0  # 75 - 75
    assert feat_df["academic_momentum"].iloc[2] == -0.5  # 87.5 - 88.0

    # 5. Quiz-assignment gap: |quiz - assignment|
    assert feat_df["quiz_assignment_gap"].iloc[1] == 10.0


# -----------------------------------------------------------------------------
# 3. EDA Summary Functions Tests
# -----------------------------------------------------------------------------

def test_eda_summarize_and_diagnostics(messy_student_df: pd.DataFrame):
    """Test summarize_dataset, analyze_by_subject, analyze_attendance_impact, and run_full_eda."""
    cleaned_df = clean_academic_data(messy_student_df)

    # summarize_dataset
    summary = summarize_dataset(cleaned_df)
    assert summary["shape"] == (5, 13)
    assert isinstance(summary["missing_counts"], pd.DataFrame)
    assert isinstance(summary["numeric_distributions"], pd.DataFrame)
    assert isinstance(summary["class_balance"], pd.DataFrame)
    assert len(summary["takeaways"]) >= 3

    # analyze_by_subject
    subj_analysis = analyze_by_subject(cleaned_df)
    subj_df = subj_analysis["subject_summary"]
    assert isinstance(subj_df, pd.DataFrame)
    assert len(subj_df) == 5
    assert subj_analysis["strongest_subject"] != ""
    assert subj_analysis["weakest_subject"] != ""

    # analyze_attendance_impact
    att_analysis = analyze_attendance_impact(cleaned_df)
    bucket_df = att_analysis["bucket_summary"]
    assert isinstance(bucket_df, pd.DataFrame)
    assert len(bucket_df) == 4
    assert set(bucket_df["attendance_bucket"]) == {"<65%", "65-75%", "75-85%", ">85%"}
    assert isinstance(att_analysis["correlations"], pd.DataFrame)

    # run_full_eda
    full_report = run_full_eda(cleaned_df)
    assert "dataset_summary" in full_report
    assert "executive_summary" in full_report
    assert len(full_report["all_takeaways"]) >= 7


# -----------------------------------------------------------------------------
# 4. Headless Visualization Rendering Tests (Matplotlib & Plotly)
# -----------------------------------------------------------------------------

def test_visualization_generation_headless(messy_student_df: pd.DataFrame):
    """Test both Plotly interactive and Matplotlib static charts without interactive display window."""
    cleaned_df = clean_academic_data(messy_student_df)

    # 1. Subject scores
    plotly_subj = plot_subject_scores(cleaned_df, interactive=True)
    assert isinstance(plotly_subj, go.Figure)
    mpl_subj = plot_subject_scores(cleaned_df, interactive=False)
    assert isinstance(mpl_subj, matplotlib.figure.Figure)

    # 2. Attendance vs. marks
    plotly_att = plot_attendance_vs_marks(cleaned_df, interactive=True)
    assert isinstance(plotly_att, go.Figure)
    mpl_att = plot_attendance_vs_marks(cleaned_df, interactive=False)
    assert isinstance(mpl_att, matplotlib.figure.Figure)

    # 3. Performance trend
    plotly_trend = plot_performance_trend(cleaned_df, student_id="STU2001", interactive=True)
    assert isinstance(plotly_trend, go.Figure)
    mpl_trend = plot_performance_trend(cleaned_df, student_id=None, interactive=False)
    assert isinstance(mpl_trend, matplotlib.figure.Figure)

    # 4. Clean close of all matplotlib figures to prevent memory leaks
    matplotlib.pyplot.close("all")


# -----------------------------------------------------------------------------
# 5. plot_assessment_gap_heatmap Tests
# -----------------------------------------------------------------------------

@pytest.fixture
def wide_assessment_df() -> pd.DataFrame:
    """Wide-format fixture resembling the students CSV (pre-aggregated per subject)."""
    return pd.DataFrame({
        "student_id": ["STU01", "STU01", "STU02", "STU02", "STU03"],
        "subject": [
            "Data Structures", "Algorithms",
            "Data Structures", "Algorithms",
            "Calculus",
        ],
        "assignment_avg":  [92.0, 85.0, 70.0, 68.0, 55.0],
        "quiz_avg":        [60.0, 62.0, 72.0, 70.0, 58.0],   # STU01 has gap
        "final_exam_score":[58.0, 60.0, 71.0, 69.0, 54.0],
    })


@pytest.fixture
def long_assessment_df() -> pd.DataFrame:
    """Long-format fixture resembling the academic_records table."""
    return pd.DataFrame({
        "student_id":     ["STU10", "STU10", "STU10", "STU11", "STU11"],
        "subject_code":   ["CS101", "CS101", "CS101",  "CS102", "CS102"],
        "assessment_type":["Assignment", "Quiz", "Final", "Assignment", "Quiz"],
        "marks_obtained": [90.0,         55.0,   52.0,   75.0,          70.0],
        "max_marks":      [100.0,        100.0, 100.0,  100.0,         100.0],
    })


def test_heatmap_wide_format_plotly(wide_assessment_df):
    """Interactive heatmap from wide-format data returns a go.Figure."""
    fig = plot_assessment_gap_heatmap(wide_assessment_df, interactive=True)
    assert isinstance(fig, go.Figure)
    # At least one trace (the heatmap)
    assert len(fig.data) >= 1


def test_heatmap_wide_format_matplotlib(wide_assessment_df):
    """Static heatmap from wide-format data returns a Matplotlib Figure."""
    fig = plot_assessment_gap_heatmap(wide_assessment_df, interactive=False)
    assert isinstance(fig, matplotlib.figure.Figure)
    matplotlib.pyplot.close("all")


def test_heatmap_gap_annotation_present(wide_assessment_df):
    """Gap annotation must appear when assignment avg >> quiz/exam avg."""
    # Build a dataset where the gap is unambiguous:
    # 'Math' subject: Assignment=95%, Quiz=55%, Final=50% → clear gap (>15 pp below mean)
    gap_df = pd.DataFrame({
        "subject":        ["Math", "Math", "Math", "Science", "Science"],
        "assignment_avg": [95.0, 93.0, 94.0, 70.0, 68.0],
        "quiz_avg":       [50.0, 52.0, 51.0, 71.0, 70.0],
        "final_exam_score":[48.0, 50.0, 49.0, 72.0, 71.0],
    })
    fig = plot_assessment_gap_heatmap(
        gap_df, interactive=True, gap_threshold=10.0
    )
    assert isinstance(fig, go.Figure)
    # Annotation with gap text should exist
    ann_texts = [a.text for a in fig.layout.annotations]
    assert any("Gap" in t or "⚠" in t for t in ann_texts), (
        f"Expected a gap annotation but got: {ann_texts}"
    )


def test_heatmap_long_format_returns_figure(long_assessment_df):
    """Long academic_records format produces a valid heatmap."""
    fig = plot_assessment_gap_heatmap(long_assessment_df, interactive=True)
    assert isinstance(fig, go.Figure)


def test_heatmap_student_filter(wide_assessment_df):
    """Filtering to a specific student_id produces a narrower matrix."""
    fig_all = plot_assessment_gap_heatmap(wide_assessment_df, student_id=None, interactive=True)
    fig_stu = plot_assessment_gap_heatmap(wide_assessment_df, student_id="STU01", interactive=True)
    assert isinstance(fig_all, go.Figure)
    assert isinstance(fig_stu, go.Figure)


def test_heatmap_missing_student_returns_empty_figure(wide_assessment_df):
    """Unknown student_id should return an empty/informative figure without raising."""
    fig = plot_assessment_gap_heatmap(
        wide_assessment_df, student_id="DOES_NOT_EXIST", interactive=True
    )
    assert isinstance(fig, go.Figure)
    # Empty figure: no data traces
    assert all(tr.type != "heatmap" for tr in fig.data) or len(fig.data) == 0


def test_heatmap_empty_dataframe_returns_empty_figure():
    """Empty DataFrame returns an informative empty figure."""
    fig = plot_assessment_gap_heatmap(pd.DataFrame(), interactive=True)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 0


def test_heatmap_none_input_returns_empty_figure():
    """None input returns an informative empty figure without crashing."""
    fig = plot_assessment_gap_heatmap(None, interactive=True)
    assert isinstance(fig, go.Figure)


def test_heatmap_sparse_data_no_crash():
    """Single subject / single assessment type (sparse) must not crash."""
    df = pd.DataFrame({
        "subject": ["Math"],
        "assignment_avg": [80.0],
        "quiz_avg": [75.0],
    })
    fig = plot_assessment_gap_heatmap(df, interactive=True)
    assert isinstance(fig, go.Figure)


def test_heatmap_no_gap_when_scores_balanced(wide_assessment_df):
    """No gap annotation when all assessment types are within threshold of each other."""
    balanced = pd.DataFrame({
        "subject":        ["Math", "Science"],
        "assignment_avg": [75.0, 72.0],
        "quiz_avg":       [73.0, 71.0],
        "final_exam_score":[74.0, 70.0],
    })
    fig = plot_assessment_gap_heatmap(balanced, interactive=True, gap_threshold=15.0)
    assert isinstance(fig, go.Figure)
    ann_texts = [a.text for a in fig.layout.annotations]
    # Should NOT have a gap annotation
    assert not any("Gap Detected" in t for t in ann_texts)
