"""
tests/test_prediction_bounds.py - Tests for feature-bounds checking, confidence flags, and fallbacks.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_normal_inputs_high_confidence() -> None:
    from src.prediction import predict_student_profile

    normal_stu = {
        "student_id": "STU201",
        "name": "Aarav Sharma",
        "semester": 4,
        "department": "CSE",
        "attendance_pct": 88.0,
        "study_hours_per_week": 14.0,
        "assignment_avg": 82.0,
        "quiz_avg": 79.0,
        "historical_score": 80.0,
    }
    res = predict_student_profile(normal_stu)
    assert res["out_of_bounds_features"] == []
    assert res["confidence_level"] == "High"
    assert "within expected training bounds" in res["confidence_note"]
    assert 0.0 <= res["predicted_marks"] <= 100.0


def test_out_of_range_features_trigger_warnings() -> None:
    from src.prediction import evaluate_feature_bounds, predict_marks, predict_risk

    extreme_stu = {
        "student_id": "STU_EXT",
        "attendance_pct": 145.0,
        "study_hours_per_week": 110.0,
        "assignment_avg": -15.0,
        "quiz_avg": 70.0,
        "historical_score": 72.0,
    }
    bounds = evaluate_feature_bounds(extreme_stu)
    flagged = {item["feature"] for item in bounds["out_of_bounds_features"]}
    assert flagged == {"attendance_pct", "study_hours_per_week", "assignment_avg"}
    assert bounds["confidence_level"] == "Moderate"
    assert "out-of-range" in bounds["confidence_note"].lower()

    marks_res = predict_marks(extreme_stu)
    risk_res = predict_risk(extreme_stu)
    assert 0.0 <= marks_res["predicted_marks"] <= 100.0
    assert len(marks_res["out_of_bounds_features"]) == 3
    assert len(risk_res["out_of_bounds_features"]) == 3

    # Custom artifact feature_bounds override
    custom = evaluate_feature_bounds(
        {"attendance_pct": 40.0},
        artifact={"feature_bounds": {"attendance_pct": (50.0, 100.0)}},
    )
    assert custom["out_of_bounds_features"][0]["feature"] == "attendance_pct"


def test_missing_artifacts_and_sparse_profile_fallbacks(tmp_path: Path) -> None:
    import pandas as pd
    from src.prediction import predict_batch, predict_student_profile

    missing_dir = tmp_path / "empty_models"
    missing_dir.mkdir(parents=True, exist_ok=True)

    res = predict_student_profile({}, models_dir=missing_dir)
    assert res["marks_result"]["is_fallback"] is True
    assert res["risk_result"]["is_fallback"] is True
    assert res["cluster_result"]["is_fallback"] is True
    assert res["confidence_level"] == "Moderate"
    assert "Sparse profile" in res["confidence_note"]
    assert len(res["missing_features"]) == 5
    for sub_key in ("marks_result", "risk_result", "cluster_result"):
        assert "confidence_note" in res[sub_key]
        assert "out_of_bounds_features" in res[sub_key]

    batch_df = predict_batch(pd.DataFrame([{"student_id": "S1"}]), models_dir=missing_dir)
    assert len(batch_df) == 1
    assert "predicted_marks" in batch_df.columns
