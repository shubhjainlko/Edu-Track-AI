"""
test_eda.py - Unit & Integration Tests for Edu Track AI EDA Engine.

Validates:
1. summarize_dataset: Shape, missingness, numeric profiles, class balance, and edge cases.
2. analyze_by_subject: Cross-subject averages, pass rates, risk distributions, and weak topic clusters.
3. analyze_attendance_impact: Intervention bucket stratification (<65%, 65-75%, 75-85%, >85%),
   correlations, and takeaways.
4. run_full_eda: End-to-end integration with mock and real student dataset.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

# Ensure student-performance-ai is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.eda import (
    summarize_dataset,
    analyze_by_subject,
    analyze_attendance_impact,
    run_full_eda
)
from src.preprocessing import clean_academic_data, engineer_features


@pytest.fixture
def sample_student_df() -> pd.DataFrame:
    """Fixture providing a diverse sample dataset of 12 student records across 3 subjects."""
    return pd.DataFrame({
        "student_id": [f"STU{1000 + i}" for i in range(1, 13)],
        "name": [f"Student {i}" for i in range(1, 13)],
        "department": ["Computer Science"] * 6 + ["Information Technology"] * 6,
        "subject": ["Data Structures", "Algorithms", "Calculus"] * 4,
        "weak_topic": [
            "Binary Trees", "Sorting Algorithms", "Taylor Series",
            "Binary Trees", "Divide & Conquer", "Integration by Parts",
            "Linked Lists", "Sorting Algorithms", "",
            "Binary Trees", "Greedy Algorithms", "Taylor Series"
        ],
        "attendance_pct": [
            45.0, 52.0, 62.0,  # <65%
            68.0, 72.0, 74.0,  # 65-75%
            76.0, 80.0, 84.0,  # 75-85%
            88.0, 92.0, 96.0   # >85%
        ],
        "study_hours_per_week": [4.0, 5.0, 6.0, 10.0, 11.0, 12.0, 15.0, 16.0, 18.0, 20.0, 22.0, 25.0],
        "assignment_avg": [40.0, 45.0, 50.0, 60.0, 65.0, 70.0, 75.0, 80.0, 82.0, 88.0, 92.0, 95.0],
        "quiz_avg": [38.0, 42.0, 48.0, 58.0, 62.0, 68.0, 72.0, 78.0, 80.0, 85.0, 90.0, 94.0],
        "historical_score": [42.0, 46.0, 52.0, 61.0, 64.0, 69.0, 74.0, 79.0, 81.0, 86.0, 91.0, 93.0],
        "final_exam_score": [35.0, 39.0, 48.0, 56.0, 63.0, 69.0, 73.0, 77.0, 82.0, 87.0, 91.0, 96.0],
        "risk_label": [
            "High Risk", "High Risk", "High Risk",
            "Medium Risk", "Medium Risk", "Medium Risk",
            "Low Risk", "Low Risk", "Low Risk",
            "Low Risk", "Low Risk", "Low Risk"
        ]
    })


def test_summarize_dataset_structure(sample_student_df: pd.DataFrame):
    """Test that summarize_dataset returns correct shape, missing count df, distributions, and class balance."""
    summary = summarize_dataset(sample_student_df)

    # Check shape
    assert summary["shape"] == (12, 12)
    assert summary["num_rows"] == 12
    assert summary["num_columns"] == 12

    # Check missing count df
    missing_df = summary["missing_counts"]
    assert isinstance(missing_df, pd.DataFrame)
    assert set(missing_df.columns) == {"column", "missing_count", "missing_pct", "dtype"}
    assert missing_df["missing_count"].sum() == 0

    # Check numeric distributions
    dist_df = summary["numeric_distributions"]
    assert isinstance(dist_df, pd.DataFrame)
    assert "attendance_pct" in dist_df.index
    assert "final_exam_score" in dist_df.index
    assert "mean" in dist_df.columns

    # Check class balance
    cb_df = summary["class_balance"]
    assert isinstance(cb_df, pd.DataFrame)
    assert "risk_label" in cb_df.columns
    assert "percentage" in cb_df.columns
    # 3 High Risk (25%), 3 Medium Risk (25%), 6 Low Risk (50%)
    high_risk_row = cb_df[cb_df["risk_label"] == "High Risk"]
    assert len(high_risk_row) == 1
    assert high_risk_row["percentage"].iloc[0] == 25.0

    # Check takeaways
    assert len(summary["takeaways"]) >= 3
    assert "12 records" in summary["summary_text"]


def test_summarize_dataset_missing_values_and_edge_cases():
    """Test summarize_dataset handles missing values, empty DataFrames, and absence of risk_label."""
    # DataFrame with missing values
    df_missing = pd.DataFrame({
        "attendance_pct": [80.0, np.nan, 90.0],
        "score": [70.0, 85.0, np.nan]
    })
    summary = summarize_dataset(df_missing)
    missing_df = summary["missing_counts"]
    assert missing_df.loc[missing_df["column"] == "attendance_pct", "missing_count"].iloc[0] == 1
    assert summary["class_balance"] is None
    assert any("missing values observed" in t for t in summary["takeaways"])

    # Empty DataFrame
    summary_empty = summarize_dataset(pd.DataFrame())
    assert summary_empty["num_rows"] == 0
    assert summary_empty["shape"] == (0, 0)
    assert summary_empty["class_balance"] is None

    # None input validation
    with pytest.raises(ValueError):
        summarize_dataset(None)


def test_analyze_by_subject(sample_student_df: pd.DataFrame):
    """Test cross-subject performance calculations, rankings, and weak topic identification."""
    result = analyze_by_subject(sample_student_df, passing_score=40.0)

    summary_df = result["subject_summary"]
    assert isinstance(summary_df, pd.DataFrame)
    assert len(summary_df) == 3
    assert set(summary_df["subject"]) == {"Data Structures", "Algorithms", "Calculus"}

    # Verify columns
    expected_cols = {
        "subject", "student_count", "avg_assignment", "avg_quiz",
        "avg_final_exam", "composite_avg_score", "pass_rate_pct",
        "high_risk_pct", "most_common_weak_topic"
    }
    assert expected_cols.issubset(set(summary_df.columns))

    # All 3 subjects have 4 students
    for count in summary_df["student_count"]:
        assert count == 4

    # Check identified strongest and weakest subjects
    assert result["strongest_subject"] != ""
    assert result["weakest_subject"] != ""
    assert result["highest_risk_subject"] != ""
    assert len(result["takeaways"]) >= 3
    assert isinstance(result["summary_text"], str)

    # Check topic clustering
    ds_row = summary_df[summary_df["subject"] == "Data Structures"]
    assert ds_row["most_common_weak_topic"].iloc[0] == "Binary Trees"


def test_analyze_by_subject_empty_and_no_subject():
    """Test analyze_by_subject handles empty dataframe or dataframe without subject column."""
    df_no_subj = pd.DataFrame({"score": [80.0, 90.0]})
    res = analyze_by_subject(df_no_subj)
    assert res["subject_summary"].empty
    assert res["strongest_subject"] == ""
    assert "No subject column found" in res["summary_text"]

    res_empty = analyze_by_subject(pd.DataFrame())
    assert res_empty["subject_summary"].empty


def test_analyze_attendance_impact(sample_student_df: pd.DataFrame):
    """Test attendance stratification across <65%, 65-75%, 75-85%, >85% bands and correlations."""
    result = analyze_attendance_impact(sample_student_df, passing_score=40.0)

    bucket_df = result["bucket_summary"]
    assert isinstance(bucket_df, pd.DataFrame)
    assert len(bucket_df) == 4
    assert list(bucket_df["attendance_bucket"]) == ["<65%", "65-75%", "75-85%", ">85%"]

    # Each bucket should have exactly 3 students (25% each) in sample_student_df
    for _, row in bucket_df.iterrows():
        assert row["student_count"] == 3
        assert row["pct_of_cohort"] == 25.0

    # In sample_student_df:
    # <65% bucket has 3 High Risk students (100% High Risk)
    crit_row = bucket_df[bucket_df["attendance_bucket"] == "<65%"].iloc[0]
    assert crit_row["high_risk_pct"] == 100.0

    # >85% bucket has 0 High Risk students (0% High Risk)
    top_row = bucket_df[bucket_df["attendance_bucket"] == ">85%"].iloc[0]
    assert top_row["high_risk_pct"] == 0.0
    assert top_row["composite_avg_score"] > crit_row["composite_avg_score"]

    # Check correlations
    corr_df = result["correlations"]
    assert isinstance(corr_df, pd.DataFrame)
    assert not corr_df.empty
    assert "metric" in corr_df.columns
    assert "correlation_with_attendance" in corr_df.columns
    
    # Attendance should strongly correlate positively with final_exam_score and study_hours
    exam_corr = corr_df[corr_df["metric"] == "final_exam_score"]
    assert len(exam_corr) == 1
    assert exam_corr["correlation_with_attendance"].iloc[0] > 0.8

    # Check statutory compliance indicators
    assert result["critical_deficit_pct"] == 25.0
    assert result["statutory_warning_pct"] == 50.0  # <75% is buckets 1 and 2 = 6/12 = 50%

    # Takeaways
    assert len(result["takeaways"]) >= 3
    assert "<65%" in result["summary_text"]


def test_analyze_attendance_impact_edge_cases():
    """Test analyze_attendance_impact handles missing attendance column or empty DataFrame."""
    df_no_att = pd.DataFrame({"score": [80.0, 90.0]})
    res = analyze_attendance_impact(df_no_att)
    assert res["bucket_summary"].empty
    assert "No attendance column found" in res["summary_text"]

    res_empty = analyze_attendance_impact(pd.DataFrame())
    assert res_empty["bucket_summary"].empty


def test_run_full_eda_pipeline(sample_student_df: pd.DataFrame):
    """Test full EDA orchestration pipeline with mock and real dataset."""
    full_report = run_full_eda(sample_student_df)

    assert "dataset_summary" in full_report
    assert "subject_analysis" in full_report
    assert "attendance_analysis" in full_report
    assert "all_takeaways" in full_report
    assert "executive_summary" in full_report

    assert len(full_report["all_takeaways"]) >= 7
    assert "•" in full_report["executive_summary"]


def test_eda_on_real_csv_dataset():
    """Integration test loading dataset/students.csv and executing the EDA suite."""
    csv_path = _pkg_root / "dataset" / "students.csv"
    if not csv_path.exists():
        pytest.skip("dataset/students.csv not found.")

    df_raw = pd.read_csv(csv_path)
    df_cleaned = clean_academic_data(df_raw)

    full_report = run_full_eda(df_cleaned)

    # Verify summary
    ds = full_report["dataset_summary"]
    assert ds["num_rows"] > 100
    assert ds["missing_counts"]["missing_count"].sum() == 0

    # Verify subject
    sa = full_report["subject_analysis"]
    assert not sa["subject_summary"].empty
    assert sa["strongest_subject"] in df_raw["subject"].values

    # Verify attendance
    aa = full_report["attendance_analysis"]
    assert not aa["bucket_summary"].empty
    assert not aa["correlations"].empty


def test_compare_cohorts_departments_and_semesters(sample_student_df: pd.DataFrame):
    """Test compare_cohorts across departments and semesters with specific values."""
    from src.eda import compare_cohorts

    df = sample_student_df.copy()
    df["department"] = ["Computer Science"] * 6 + ["Mathematics"] * 6
    df["semester"] = [3] * 6 + [5] * 6

    res_dept = compare_cohorts(df, group_col="department", values=["Computer Science", "Mathematics"])
    summary_df = res_dept["cohort_summary"]
    assert len(summary_df) == 2
    assert set(summary_df["cohort"]) == {"Computer Science", "Mathematics"}
    assert {"avg_score", "avg_attendance", "risk_share_pct", "high_risk_pct"}.issubset(summary_df.columns)
    assert len(res_dept["takeaways"]) >= 2

    res_sem = compare_cohorts(df, group_col="semester", values=[3, 5])
    assert len(res_sem["cohort_summary"]) == 2
    assert set(res_sem["cohort_summary"]["cohort"]) == {"3", "5"}


def test_compare_cohorts_empty_and_missing_column(sample_student_df: pd.DataFrame):
    """Test compare_cohorts guards for empty DataFrame, missing group_col, and None."""
    from src.eda import compare_cohorts

    empty_res = compare_cohorts(pd.DataFrame(), group_col="department")
    assert empty_res["cohort_summary"].empty

    missing_col_res = compare_cohorts(sample_student_df, group_col="nonexistent_col")
    assert missing_col_res["cohort_summary"].empty
    assert "not found" in missing_col_res["summary_text"]

    no_match_res = compare_cohorts(sample_student_df, group_col="subject", values=["Unknown Subject"])
    assert no_match_res["cohort_summary"].empty

    with pytest.raises(ValueError):
        compare_cohorts(None)
