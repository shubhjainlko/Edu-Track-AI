"""Tests for Model Governance, Explainability, Fairness/Drift, Risk Overrides, and Upload Data Quality."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db import init_db, list_audit_logs
from src.model_registry import (
    list_model_versions,
    register_model_version,
    sync_active_model_artifacts_to_registry,
)
from src.monitoring import compute_fairness_diagnostics, compute_feature_and_prediction_drift
from src.prediction import (
    explain_risk_prediction,
    export_feedback_dataset,
    list_risk_feedback,
    record_risk_feedback,
)
from src.preprocessing import validate_upload_dataframe


def test_model_versioning_and_metrics_registry(tmp_path: Path) -> None:
    """Verify model_versions registration, active flag rotation, and artifact sync."""
    db_file = tmp_path / "gov_registry.db"
    init_db(db_file)

    synced = sync_active_model_artifacts_to_registry(db_path=db_file)
    assert len(synced) == 3

    reg = register_model_version(
        version_tag="v1.1.0",
        model_type="risk_classification",
        algorithm="RandomForestClassifier Pipeline",
        metrics={"accuracy": 0.952, "high_risk_recall": 0.88},
        training_rows=500,
        features=["attendance_pct", "assignment_avg"],
        is_active=True,
        db_path=db_file,
    )
    assert reg["version_tag"] == "v1.1.0"
    assert reg["primary_metric_name"] == "accuracy"

    versions = list_model_versions(model_type="risk_classification", db_path=db_file)
    assert versions[0]["version_tag"] == "v1.1.0"
    assert versions[0]["is_active"] is True
    assert versions[1]["is_active"] is False


def test_explain_risk_prediction_top_3_reasons() -> None:
    """Verify explain_risk_prediction returns Top 3 reasons with direction and non-judgmental text."""
    profile = {
        "student_id": "STU_EXP1",
        "attendance_pct": 58.0,
        "study_hours_per_week": 3.0,
        "assignment_avg": 42.0,
        "quiz_avg": 48.0,
        "historical_score": 52.0,
        "past_failures": 1,
    }
    res = explain_risk_prediction(profile)
    assert len(res["top_reasons"]) == 3
    for reason in res["top_reasons"]:
        assert reason["direction"] in ("increasing_risk", "decreasing_risk")
        assert isinstance(reason["explanation"], str) and len(reason["explanation"]) > 10
    assert "decision-support" in res["decision_support_note"].lower()


def test_drift_and_fairness_monitoring() -> None:
    """Verify feature/prediction drift detection and subgroup fairness diagnostics."""
    base_df = pd.DataFrame(
        {
            "attendance_pct": [85.0, 88.0, 82.0, 90.0],
            "assignment_avg": [78.0, 80.0, 75.0, 84.0],
            "department": ["CSE", "CSE", "ECE", "ECE"],
            "risk_tier": ["Low Risk", "Low Risk", "Low Risk", "Low Risk"],
        }
    )
    healthy = compute_feature_and_prediction_drift(base_df, base_df.copy())
    assert healthy["status"] == "healthy"

    shifted_df = pd.DataFrame(
        {
            "attendance_pct": [55.0, 52.0, 58.0, 50.0],
            "assignment_avg": [45.0, 48.0, 42.0, 40.0],
            "department": ["CSE", "CSE", "ECE", "ECE"],
            "risk_tier": ["High Risk", "High Risk", "Low Risk", "Low Risk"],
        }
    )
    drifted = compute_feature_and_prediction_drift(base_df, shifted_df)
    assert drifted["status"] == "drift_detected"
    assert "attendance_pct" in drifted["drifted_features"]

    fairness = compute_fairness_diagnostics(shifted_df, subgroup_col="department")
    assert fairness["status"] == "disparity_flagged"
    assert fairness["max_rate_gap_pct"] == 100.0


def test_human_in_the_loop_risk_feedback_and_overrides(tmp_path: Path) -> None:
    """Verify Teacher/Admin confirm/override persistence, audit logging, and Student denial."""
    db_file = tmp_path / "gov_feedback.db"
    init_db(db_file)

    with pytest.raises(PermissionError):
        record_risk_feedback(
            "STU101", "High Risk", "Low", "override", "stu_user", "Student", db_path=db_file
        )

    res = record_risk_feedback(
        student_id="STU101",
        original_risk_label="High Risk",
        reviewed_risk_label="Medium",
        action_type="override",
        reviewer_username="prof_sharma",
        reviewer_role="Teacher",
        reason_notes="Recovered after medical leave",
        db_path=db_file,
    )
    assert res["ok"] is True
    assert res["reviewed_risk_label"] == "Medium"

    fb_rows = list_risk_feedback(student_id="STU101", db_path=db_file)
    assert len(fb_rows) == 1
    assert fb_rows[0]["action_type"] == "override"

    fb_df = export_feedback_dataset(db_path=db_file)
    assert len(fb_df) == 1

    logs = list_audit_logs(db_path=db_file)
    assert any(l["action"] == "Risk Override" and l["target"] == "STU101" for l in logs)


def test_validate_upload_dataframe_rejects_bad_data_and_sanitizes() -> None:
    """Verify upload validation flags impossible marks, duplicates, missing attendance, and formula prefixes."""
    bad_df = pd.DataFrame(
        [
            {"student_id": "STU1", "full_name": "=1+1", "attendance_pct": 85.0, "marks_obtained": 120.0, "max_marks": 100.0},
            {"student_id": "STU1", "full_name": "Dup Student", "attendance_pct": None, "marks_obtained": -5.0, "max_marks": 100.0},
            {"student_id": "STU2", "full_name": "+cmd", "attendance_pct": 92.0, "marks_obtained": 88.0, "max_marks": 100.0},
        ]
    )
    res = validate_upload_dataframe(bad_df, require_attendance=True)
    assert res["valid"] is False
    assert "STU1" in res["duplicate_ids"]
    assert 1 in res["impossible_marks_rows"]
    assert 2 in res["missing_attendance_rows"]
    assert len(res["valid_rows"]) == 1
    assert res["valid_rows"][0]["full_name"] == "'+cmd"
