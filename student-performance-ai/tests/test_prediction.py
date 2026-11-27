"""
test_prediction.py - Unit & Integration Tests for Edu Track AI Inference Engine.

Validates:
1. Artifact Loading: load_artifact, load_marks_model, load_risk_model, load_cluster_model, load_all_models.
2. Marks Prediction: predict_marks with trained pipeline and baseline heuristic fallback.
3. Risk Classification: predict_risk with class probabilities and rule-based fallback.
4. Cohort Clustering: predict_cluster with K-Means pipeline and archetype mapping.
5. End-to-end Student Profile & Batch Inference: predict_student_profile and predict_batch.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd

# Ensure student-performance-ai package is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.prediction import (
    load_artifact,
    load_marks_model,
    load_risk_model,
    load_cluster_model,
    load_all_models,
    predict_marks,
    predict_risk,
    predict_cluster,
    predict_student_profile,
    predict_batch
)


def test_load_artifact_valid_and_invalid():
    """Verify load_artifact deserializes existing artifacts and returns None for missing ones."""
    models_dir = _pkg_root / "models"
    marks_path = models_dir / "marks_model.joblib"

    if marks_path.exists():
        art = load_artifact(marks_path)
        assert art is not None
        assert isinstance(art, dict)
        assert "pipeline" in art

    # Non-existent file
    missing = load_artifact(models_dir / "non_existent_file.joblib")
    assert missing is None


def test_load_models_status():
    """Verify load_all_models reports complete artifact availability."""
    models_info = load_all_models()
    assert "status" in models_info
    status = models_info["status"]
    assert "marks_available" in status
    assert "risk_available" in status
    assert "cluster_available" in status

    # Verify existing models in models/
    models_dir = _pkg_root / "models"
    if (models_dir / "marks_model.joblib").exists():
        assert models_info["marks_model"] is not None
        assert status["marks_available"] is True


def test_predict_marks_trained_model():
    """Verify predict_marks outputs bounded, numeric exam forecasts using trained pipeline."""
    student_profile = {
        "student_id": "STU1001",
        "semester": 4,
        "department": "Computer Science",
        "subject": "Data Structures",
        "weak_topic": "Binary Trees",
        "attendance_pct": 82.0,
        "study_hours_per_week": 14.0,
        "assignment_avg": 75.0,
        "quiz_avg": 70.0,
        "historical_score": 72.0
    }

    result = predict_marks(student_profile)
    assert result["status"] == "success"
    assert result["is_fallback"] is False
    assert 0.0 <= result["predicted_marks"] <= 100.0
    assert "message" in result


def test_predict_marks_fallback_mode():
    """Verify predict_marks triggers graceful academic heuristic fallback when artifact is absent."""
    student_profile = {
        "assignment_avg": 50.0,
        "quiz_avg": 40.0,
        "historical_score": 45.0,
        "attendance_pct": 60.0
    }

    fallback_res = predict_marks(student_profile, models_dir="nonexistent_dir")
    assert fallback_res["status"] == "fallback"
    assert fallback_res["is_fallback"] is True
    assert 0.0 <= fallback_res["predicted_marks"] <= 100.0
    assert "not yet trained" in fallback_res["message"]


def test_predict_risk_trained_model():
    """Verify predict_risk outputs multi-tier classification and class probability distributions."""
    student_profile = {
        "student_id": "STU1002",
        "semester": 3,
        "department": "Electrical",
        "subject": "Circuit Theory",
        "weak_topic": "Network Theorems",
        "attendance_pct": 60.0,
        "study_hours_per_week": 6.0,
        "assignment_avg": 42.0,
        "quiz_avg": 38.0,
        "historical_score": 40.0
    }

    risk_res = predict_risk(student_profile)
    assert risk_res["status"] == "success"
    assert risk_res["risk_tier"] in ["High Risk", "Medium Risk", "Low Risk"]
    # Probability distribution
    probs = risk_res["probabilities"]
    assert len(probs) >= 2
    assert "High Risk" in probs
    assert sum(probs.values()) == pytest.approx(1.0, abs=0.05)


def test_predict_risk_fallback_mode():
    """Verify predict_risk generates rule-based risk tiers when artifact is missing."""
    high_risk_stu = {"attendance_pct": 55.0, "assignment_avg": 40.0}
    res_hr = predict_risk(high_risk_stu, models_dir="nonexistent_dir")
    assert res_hr["status"] == "fallback"
    assert res_hr["risk_tier"] == "High Risk"

    low_risk_stu = {"attendance_pct": 92.0, "assignment_avg": 88.0}
    res_lr = predict_risk(low_risk_stu, models_dir="nonexistent_dir")
    assert res_lr["status"] == "fallback"
    assert res_lr["risk_tier"] == "Low Risk"


def test_predict_cluster_trained_model():
    """Verify predict_cluster assigns student to K-Means archetype with descriptive profile."""
    student_profile = {
        "attendance_pct": 94.0,
        "study_hours_per_week": 18.0,
        "assignment_avg": 88.0,
        "quiz_avg": 86.0,
        "historical_score": 90.0,
        "final_exam_score": 88.0
    }

    cluster_res = predict_cluster(student_profile)
    assert cluster_res["status"] == "success"
    assert isinstance(cluster_res["cluster_id"], int)
    assert cluster_res["cluster_id"] in [0, 1, 2]
    assert len(cluster_res["archetype_name"]) > 0


def test_predict_cluster_fallback_mode():
    """Verify predict_cluster fallback archetype assignment when artifact is missing."""
    at_risk = {"attendance_pct": 58.0, "final_exam_score": 42.0}
    res_at_risk = predict_cluster(at_risk, models_dir="nonexistent_dir")
    assert res_at_risk["status"] == "fallback"
    assert res_at_risk["archetype_name"] == "At-Risk / High Vulnerability"


def test_predict_student_profile_unified():
    """Verify unified single-call inference across marks, risk, and cluster pipelines."""
    student = {
        "student_id": "STU1005",
        "name": "Kavya Sharma",
        "semester": 4,
        "department": "Computer Science",
        "subject": "Data Structures",
        "weak_topic": "Binary Trees",
        "attendance_pct": 78.0,
        "study_hours_per_week": 12.0,
        "assignment_avg": 68.0,
        "quiz_avg": 65.0,
        "historical_score": 66.0
    }

    full_pred = predict_student_profile(student)

    assert full_pred["student_id"] == "STU1005"
    assert full_pred["name"] == "Kavya Sharma"
    assert isinstance(full_pred["predicted_marks"], float)
    assert full_pred["risk_tier"] in ["High Risk", "Medium Risk", "Low Risk"]
    assert isinstance(full_pred["risk_probabilities"], dict)
    assert isinstance(full_pred["cluster_id"], int)
    assert len(full_pred["archetype_name"]) > 0


def test_predict_batch():
    """Verify predict_batch augments DataFrame with inference columns."""
    df_input = pd.DataFrame([
        {
            "student_id": "STU1001",
            "name": "Student A",
            "attendance_pct": 85.0,
            "assignment_avg": 78.0,
            "quiz_avg": 74.0,
            "historical_score": 75.0
        },
        {
            "student_id": "STU1002",
            "name": "Student B",
            "attendance_pct": 58.0,
            "assignment_avg": 42.0,
            "quiz_avg": 38.0,
            "historical_score": 40.0
        }
    ])

    batch_res = predict_batch(df_input)
    assert len(batch_res) == 2
    for col in ["predicted_marks", "risk_tier", "cluster_id", "archetype_name"]:
        assert col in batch_res.columns

    # Empty DataFrame edge case
    assert predict_batch(pd.DataFrame()).empty
