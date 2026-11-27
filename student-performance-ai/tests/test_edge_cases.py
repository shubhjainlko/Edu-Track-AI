"""
tests/test_edge_cases.py - Rigorous Edge-Case Testing Suite for Edu Track AI.

Covers:
1. Empty tables, None inputs, and empty DataFrames across preprocessing, prediction,
   recommendations, and reports.
2. Missing model artifact files in models/ and handling when custom paths do not exist.
3. Zero total attendance sessions (division-by-zero safety).
4. Boundary marks (0.0%, 100.0%, negative inputs, perfect scores).
5. Recommendation plans with no prior follow-up data or minimal inputs.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

# Project root resolution
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.db import init_db, get_connection
from src.academic_manager import (
    calculate_attendance_summary,
    calculate_marks_summary,
    compute_attendance_percentage,
    compute_score_percentage,
    record_assessment,
    record_attendance
)
from src.prediction import (
    load_artifact,
    predict_marks,
    predict_risk,
    predict_cluster,
    predict_student_profile,
    predict_batch
)
from src.recommendations import (
    compute_weakness_priority,
    identify_weak_topics,
    recommend_learning_resources,
    generate_daily_study_timetable,
    generate_weekly_targets,
    compare_progress_after_recommendations,
    build_recommendation_plan
)
from src.reports import (
    generate_student_report,
    generate_class_report,
    generate_semester_report,
    export_report_to_csv
)
from src.preprocessing import clean_academic_data, safe_divide


# =============================================================================
# 1. Zero Attendance & Division by Zero Edge Cases
# =============================================================================
def test_zero_total_attendance_sessions_safe_division():
    """Verify compute_attendance_percentage handles zero total sessions without division by zero."""
    res = compute_attendance_percentage(present_count=0, late_count=0, total_sessions=0)
    assert res == 0.0

    res_with_classes = compute_attendance_percentage(present_count=0, late_count=0, total_sessions=10)
    assert res_with_classes == 0.0

    # Negative sessions boundary safety
    res_neg = compute_attendance_percentage(present_count=-5, late_count=0, total_sessions=10)
    assert res_neg == 0.0

    # Safe divide function on series
    s_num = pd.Series([10.0, 0.0, 50.0])
    s_den = pd.Series([0.0, 0.0, 100.0])
    s_res = safe_divide(s_num, s_den, fill_value=0.0)
    assert s_res.iloc[0] == 0.0
    assert s_res.iloc[1] == 0.0
    assert s_res.iloc[2] == 0.5


def test_zero_total_marks_safe_division():
    """Verify compute_score_percentage handles zero max marks cleanly."""
    assert compute_score_percentage(total_obtained=0.0, total_max=0.0) == 0.0
    assert compute_score_percentage(total_obtained=10.0, total_max=0.0) == 0.0
    assert compute_score_percentage(total_obtained=-5.0, total_max=100.0) == 0.0
    assert compute_score_percentage(total_obtained=110.0, total_max=100.0) == 100.0


def test_attendance_summary_with_zero_records(tmp_path):
    """Test calculate_attendance_summary on a fresh database with zero records."""
    db_file = tmp_path / "zero_att.db"
    init_db(db_file)

    summary = calculate_attendance_summary("STU_NONEXISTENT", db_path=db_file)
    assert summary["total_classes"] == 0
    assert summary["attended_count"] == 0
    assert summary["attendance_percentage"] == 0.0
    # With 0 total classes, student is not marked as having attended < 75% of classes
    assert summary["is_low_attendance"] is False


# =============================================================================
# 2. Boundary Marks (0.0%, 100.0%, Extreme Values)
# =============================================================================
def test_boundary_marks_evaluations():
    """Test boundary score inputs for compute_weakness_priority and inference."""
    # Absolute zero
    assert compute_weakness_priority(score_pct=0.0, attendance_pct=100.0) == "High"
    assert compute_weakness_priority(score_pct=49.9, attendance_pct=100.0) == "High"
    assert compute_weakness_priority(score_pct=50.0, attendance_pct=100.0) == "Medium"
    assert compute_weakness_priority(score_pct=69.9, attendance_pct=100.0) == "Medium"
    assert compute_weakness_priority(score_pct=70.0, attendance_pct=100.0) == "Low"
    assert compute_weakness_priority(score_pct=100.0, attendance_pct=100.0) == "Low"

    # Extreme low attendance boundaries
    assert compute_weakness_priority(score_pct=95.0, attendance_pct=69.9) == "High"
    assert compute_weakness_priority(score_pct=95.0, attendance_pct=74.9) == "Medium"
    assert compute_weakness_priority(score_pct=95.0, attendance_pct=75.0) == "Low"


# =============================================================================
# 3. Missing Model Artifact Files in models/
# =============================================================================
def test_prediction_with_missing_model_files(tmp_path):
    """Verify predictive inference falls back gracefully when model files do not exist."""
    fake_models_dir = tmp_path / "non_existent_models"

    # 1. load_artifact should return None without throwing unhandled exception
    art = load_artifact(fake_models_dir / "marks.joblib")
    assert art is None

    # 2. predict_marks fallback mode
    profile = {
        "attendance_pct": 50.0,
        "study_hours_per_week": 4.0,
        "assignment_avg": 45.0,
        "quiz_avg": 40.0,
        "historical_score": 42.0
    }
    marks_res = predict_marks(profile, models_dir=fake_models_dir)
    assert marks_res["is_fallback"] is True
    assert 0.0 <= marks_res["predicted_marks"] <= 100.0
    assert marks_res["status"] == "fallback"

    # 3. predict_risk fallback mode
    risk_res = predict_risk(profile, models_dir=fake_models_dir)
    assert risk_res["is_fallback"] is True
    assert risk_res["risk_tier"] == "High Risk"  # Low scores and low attendance
    assert "probabilities" in risk_res

    # 4. predict_cluster fallback mode
    cluster_res = predict_cluster(profile, models_dir=fake_models_dir)
    assert cluster_res["is_fallback"] is True
    assert cluster_res["cluster_id"] in [0, 1, 2]
    assert isinstance(cluster_res["archetype_name"], str)


def test_predict_student_profile_with_missing_artifacts(tmp_path):
    """Verify unified student profile prediction works when models directory is missing or empty."""
    empty_models_dir = tmp_path / "empty_models"
    empty_models_dir.mkdir(parents=True, exist_ok=True)

    profile = {"student_id": "STU_EDGE", "name": "Edge Student", "attendance_pct": 85.0}
    result = predict_student_profile(
        profile,
        models_dir=empty_models_dir
    )

    assert result["student_id"] == "STU_EDGE"
    assert "predicted_marks" in result
    assert "risk_tier" in result
    assert "cluster_id" in result
    assert result["marks_result"]["is_fallback"] is True
    assert result["risk_result"]["is_fallback"] is True
    assert result["cluster_result"]["is_fallback"] is True


# =============================================================================
# 4. Empty Tables, None Inputs, and Empty DataFrames
# =============================================================================
def test_clean_academic_data_empty_and_all_nan():
    """Verify clean_academic_data handles empty DataFrames and DataFrames with all NaNs."""
    df_empty = pd.DataFrame()
    cleaned_empty = clean_academic_data(df_empty)
    assert cleaned_empty.empty

    df_nan = pd.DataFrame({
        "student_id": ["STU999", "STU998"],
        "attendance_pct": [np.nan, np.nan],
        "final_exam_score": [np.nan, np.nan]
    })
    cleaned_nan = clean_academic_data(df_nan)
    assert len(cleaned_nan) == 2
    assert cleaned_nan["attendance_pct"].iloc[0] == 0.0


def test_predict_batch_empty_dataframe():
    """Verify predict_batch handles empty DataFrames gracefully."""
    empty_df = pd.DataFrame()
    batch_res = predict_batch(empty_df)
    assert batch_res.empty


def test_identify_weak_topics_empty_inputs():
    """Verify identify_weak_topics handles completely empty student profile."""
    empty_student = {}
    weak_topics = identify_weak_topics(empty_student)
    assert isinstance(weak_topics, list)
    assert len(weak_topics) >= 1  # Should provide a safe fallback topic


def test_recommend_learning_resources_empty_list():
    """Verify recommend_learning_resources handles empty weak topics list."""
    res = recommend_learning_resources([])
    assert res == []


def test_generate_daily_study_timetable_empty_weak_topics():
    """Verify daily timetable returns an empty list when weak_topics is empty."""
    timetable = generate_daily_study_timetable([])
    assert isinstance(timetable, list)
    assert len(timetable) == 0


def test_generate_weekly_targets_empty_inputs():
    """Verify weekly targets generation handles empty inputs safely."""
    targets = generate_weekly_targets({}, [])
    assert isinstance(targets, list)
    assert len(targets) == 2


# =============================================================================
# 5. Recommendation Plans with No Prior Follow-Up Data
# =============================================================================
def test_build_recommendation_plan_minimal_profile_no_followup():
    """Verify build_recommendation_plan runs cleanly without any prior follow-up summary."""
    minimal_student = {"student_id": "STU_MINIMAL"}
    plan = build_recommendation_plan(minimal_student, previous_summary=None)

    assert plan["student_id"] == "STU_MINIMAL"
    assert "weak_topics" in plan
    assert "learning_resources" in plan
    assert "daily_study_timetable" in plan
    assert "weekly_targets" in plan
    assert plan["progress_comparison"] is None  # Clean None when no follow-up provided


def test_compare_progress_after_recommendations_identical_baselines():
    """Verify compare_progress_after_recommendations handles identical before and after metrics."""
    baseline = {"average_score": 70.0, "attendance_pct": 80.0, "predicted_marks": 72.0, "risk_tier": "Low Risk"}
    followup = {"average_score": 70.0, "attendance_pct": 80.0, "predicted_marks": 72.0, "risk_tier": "Low Risk"}

    comparison = compare_progress_after_recommendations(baseline, followup)
    assert comparison["trajectory"] == "Steady"
    assert comparison["score_delta"] == 0.0
    assert comparison["attendance_delta"] == 0.0


def test_compare_progress_with_missing_keys_in_summaries():
    """Verify compare_progress handles summaries missing optional keys."""
    b_sparse = {"average_score": 55.0}
    f_sparse = {"average_score": 65.0}

    comp = compare_progress_after_recommendations(b_sparse, f_sparse)
    assert comp["trajectory"] == "Improving"
    assert comp["score_delta"] == 10.0


# =============================================================================
# 6. Reports Engine Empty State Boundaries
# =============================================================================
def test_reports_on_empty_database(tmp_path):
    """Test generating reports when database has tables initialized but 0 rows."""
    empty_db = tmp_path / "empty_db_reports.db"
    init_db(empty_db)

    # Class report on non-existent department
    c_rep = generate_class_report("Unknown Dept", 1, db_path=empty_db)
    assert c_rep["total_students"] == 0
    assert c_rep["student_roster"] == []

    # Semester report on empty database
    s_rep = generate_semester_report(1, db_path=empty_db)
    assert s_rep["total_enrolled_students"] == 0
    assert s_rep["departments_summary"] == []

    # Export empty data to CSV
    csv_out = tmp_path / "empty_export.csv"
    exported_path = export_report_to_csv([], csv_out)
    assert Path(exported_path).exists()
