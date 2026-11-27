"""
test_visualizations.py - Unit & Integration Tests for Edu Track AI Visualizations.

Validates:
1. plot_subject_scores: Interactive Plotly & static Matplotlib rendering, box & bar modes, empty edge cases.
2. plot_attendance_vs_marks: Scatter rendering, risk tier color mappings, statutory threshold lines, edge cases.
3. plot_performance_trend: Single student tracking, cohort semester progression, assessment timelines, edge cases.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.figure

# Ensure student-performance-ai is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.visualizations import (
    plot_subject_scores,
    plot_attendance_vs_marks,
    plot_performance_trend,
    plot_cohort_comparison,
)


@pytest.fixture
def mock_students_df() -> pd.DataFrame:
    """Fixture providing structured student performance data."""
    return pd.DataFrame({
        "student_id": ["STU1001", "STU1002", "STU1003", "STU1004", "STU1005", "STU1006"],
        "name": ["Aarav Sharma", "Priya Patel", "Rohan Verma", "Sneha Iyer", "Dev Gupta", "Tanvi Nair"],
        "department": ["Computer Science"] * 3 + ["Data Science"] * 3,
        "semester": [3, 3, 4, 4, 5, 5],
        "subject": ["Data Structures", "Algorithms", "Calculus", "Data Structures", "Algorithms", "Calculus"],
        "weak_topic": ["Binary Trees", "Sorting", "Integration", "Hash Tables", "Greedy", "Derivatives"],
        "attendance_pct": [55.0, 72.0, 85.0, 48.0, 78.0, 92.0],
        "assignment_avg": [45.0, 68.0, 82.0, 40.0, 75.0, 90.0],
        "quiz_avg": [42.0, 65.0, 80.0, 38.0, 74.0, 88.0],
        "final_exam_score": [38.0, 66.0, 84.0, 35.0, 76.0, 91.0],
        "risk_label": ["High Risk", "Medium Risk", "Low Risk", "High Risk", "Medium Risk", "Low Risk"]
    })


@pytest.fixture
def mock_assessment_history_df() -> pd.DataFrame:
    """Fixture providing longitudinal assessment records for a student."""
    return pd.DataFrame({
        "student_id": ["STU1001"] * 5,
        "subject_code": ["CS301"] * 5,
        "recorded_date": ["2026-09-10", "2026-09-25", "2026-10-15", "2026-11-01", "2026-11-20"],
        "assessment_type": ["Quiz", "Assignment", "Midterm", "Quiz", "Final"],
        "topic": ["Arrays", "Linked Lists", "Stacks & Queues", "Binary Trees", "Graphs"],
        "marks_obtained": [15.0, 18.0, 35.0, 20.0, 65.0],
        "max_marks": [20.0, 20.0, 50.0, 25.0, 100.0]
    })


# -------------------------------------------------------------------------
# Test plot_subject_scores
# -------------------------------------------------------------------------

def test_plot_subject_scores_interactive(mock_students_df: pd.DataFrame):
    """Test interactive Plotly generation for subject scores (box and bar modes)."""
    # Test box mode
    fig_box = plot_subject_scores(mock_students_df, interactive=True, chart_type="box")
    assert isinstance(fig_box, go.Figure)
    assert fig_box.layout.title.text is not None
    assert "Subject" in fig_box.layout.title.text

    # Test bar mode
    fig_bar = plot_subject_scores(mock_students_df, interactive=True, chart_type="bar")
    assert isinstance(fig_bar, go.Figure)
    assert "Average" in fig_bar.layout.title.text


def test_plot_subject_scores_static(mock_students_df: pd.DataFrame):
    """Test static Matplotlib generation for subject scores (box and bar modes)."""
    fig_box = plot_subject_scores(mock_students_df, interactive=False, chart_type="box")
    assert isinstance(fig_box, matplotlib.figure.Figure)

    fig_bar = plot_subject_scores(mock_students_df, interactive=False, chart_type="bar")
    assert isinstance(fig_bar, matplotlib.figure.Figure)


def test_plot_subject_scores_empty_edge_cases():
    """Test plot_subject_scores gracefully handles empty or column-deficient DataFrames."""
    # Empty DataFrame
    fig_empty = plot_subject_scores(pd.DataFrame(), interactive=True)
    assert isinstance(fig_empty, go.Figure)
    assert len(fig_empty.layout.annotations) > 0
    assert "No data available" in fig_empty.layout.annotations[0].text

    # None input
    fig_none = plot_subject_scores(None, interactive=False)
    assert isinstance(fig_none, matplotlib.figure.Figure)

    # Missing score column
    df_no_score = pd.DataFrame({"subject": ["Data Structures", "Algorithms"]})
    fig_no_score = plot_subject_scores(df_no_score, interactive=True)
    assert isinstance(fig_no_score, go.Figure)
    assert "Missing required columns" in fig_no_score.layout.annotations[0].text


# -------------------------------------------------------------------------
# Test plot_attendance_vs_marks
# -------------------------------------------------------------------------

def test_plot_attendance_vs_marks_interactive(mock_students_df: pd.DataFrame):
    """Test interactive Plotly attendance vs. marks scatter plot."""
    fig = plot_attendance_vs_marks(mock_students_df, interactive=True)
    assert isinstance(fig, go.Figure)
    assert "Attendance Rate vs. Academic Performance" in fig.layout.title.text
    # Verify statutory threshold lines added
    assert len(fig.layout.shapes) >= 2


def test_plot_attendance_vs_marks_static(mock_students_df: pd.DataFrame):
    """Test static Matplotlib attendance vs. marks scatter plot."""
    fig = plot_attendance_vs_marks(mock_students_df, interactive=False)
    assert isinstance(fig, matplotlib.figure.Figure)
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Attendance Percentage (%)"
    assert "Final Exam Score" in ax.get_ylabel()


def test_plot_attendance_vs_marks_empty_edge_cases():
    """Test plot_attendance_vs_marks handles empty, None, and partial columns."""
    fig_empty = plot_attendance_vs_marks(pd.DataFrame(), interactive=True)
    assert isinstance(fig_empty, go.Figure)
    assert "No student records available" in fig_empty.layout.annotations[0].text

    fig_none = plot_attendance_vs_marks(None, interactive=False)
    assert isinstance(fig_none, matplotlib.figure.Figure)

    # Missing attendance
    df_partial = pd.DataFrame({"final_exam_score": [80.0, 90.0]})
    fig_partial = plot_attendance_vs_marks(df_partial, interactive=True)
    assert isinstance(fig_partial, go.Figure)
    assert "Missing required metrics" in fig_partial.layout.annotations[0].text


# -------------------------------------------------------------------------
# Test plot_performance_trend
# -------------------------------------------------------------------------

def test_plot_performance_trend_single_student_assessments(mock_assessment_history_df: pd.DataFrame):
    """Test single student chronological assessment trendline."""
    fig_interactive = plot_performance_trend(
        mock_assessment_history_df,
        student_id="STU1001",
        interactive=True
    )
    assert isinstance(fig_interactive, go.Figure)
    assert "STU1001" in fig_interactive.layout.title.text

    fig_static = plot_performance_trend(
        mock_assessment_history_df,
        student_id="STU1001",
        interactive=False
    )
    assert isinstance(fig_static, matplotlib.figure.Figure)


def test_plot_performance_trend_cohort_semesters(mock_students_df: pd.DataFrame):
    """Test cohort-wide semester progression trendline."""
    fig_interactive = plot_performance_trend(
        mock_students_df,
        student_id=None,
        interactive=True
    )
    assert isinstance(fig_interactive, go.Figure)
    assert "Across Semesters" in fig_interactive.layout.title.text

    fig_static = plot_performance_trend(
        mock_students_df,
        student_id=None,
        interactive=False
    )
    assert isinstance(fig_static, matplotlib.figure.Figure)


def test_plot_performance_trend_edge_cases(mock_students_df: pd.DataFrame):
    """Test performance trend with non-existent student or empty DataFrame."""
    # Non-existent student
    fig_missing_student = plot_performance_trend(
        mock_students_df,
        student_id="STU9999",
        interactive=True
    )
    assert isinstance(fig_missing_student, go.Figure)
    assert "No records found for student 'STU9999'" in fig_missing_student.layout.annotations[0].text

    # Empty DataFrame
    fig_empty = plot_performance_trend(pd.DataFrame(), interactive=False)
    assert isinstance(fig_empty, matplotlib.figure.Figure)

    # None DataFrame
    fig_none = plot_performance_trend(None, interactive=True)
    assert isinstance(fig_none, go.Figure)


# -------------------------------------------------------------------------
# Test plot_cohort_comparison
# -------------------------------------------------------------------------

def test_plot_cohort_comparison_interactive_and_static(mock_students_df: pd.DataFrame):
    """Test side-by-side cohort comparison chart in both Plotly and Matplotlib modes."""
    fig_plotly = plot_cohort_comparison(
        mock_students_df,
        group_col="department",
        values=["Computer Science", "Data Science"],
        interactive=True,
    )
    assert isinstance(fig_plotly, go.Figure)
    assert len(fig_plotly.data) == 3  # Average Score, Attendance, At-Risk Share

    fig_mpl = plot_cohort_comparison(
        mock_students_df,
        group_col="semester",
        values=[3, 5],
        interactive=False,
    )
    assert isinstance(fig_mpl, matplotlib.figure.Figure)


def test_plot_cohort_comparison_empty_guards():
    """Test plot_cohort_comparison handles empty, None, and missing columns gracefully."""
    fig_empty = plot_cohort_comparison(pd.DataFrame(), interactive=True)
    assert isinstance(fig_empty, go.Figure)
    assert len(fig_empty.data) == 0

    fig_none = plot_cohort_comparison(None, interactive=False)
    assert isinstance(fig_none, matplotlib.figure.Figure)
