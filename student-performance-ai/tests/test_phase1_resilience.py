"""Phase 1 (Zero Error Handling, Latency & Resilience) pytest suite."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.integrations.gemini_client import generate_assistant_reply
from src.integrations.youtube_client import search_youtube_lessons
from src.prediction import load_all_models, predict_marks, predict_risk
from src.resilience import (
    clear_latency_metrics,
    get_latency_metrics,
    measure_latency,
    safe_call,
    zero_error_boundary,
)


def test_safe_call_and_zero_error_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify safe_call and @zero_error_boundary catch errors, log safely, and clone defaults."""
    clear_latency_metrics()
    captured_errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "src.error_tracking.capture_exception",
        lambda exc, source="app", **kw: captured_errors.append((type(exc).__name__, source)),
    )

    assert safe_call(lambda x, y: x + y, 2, 3, default=0, context="math.add") == 5

    def _boom() -> dict:
        raise RuntimeError("postgresql://user:secret@host/db crashed")

    fallback1 = safe_call(_boom, default={"items": []}, context="db.query")
    assert fallback1 == {"items": []}
    fallback1["items"].append("mutated")

    @zero_error_boundary(default={"items": []}, context="ml.infer")
    def _decorated_boom() -> dict:
        raise ValueError("bad input")

    fallback2 = _decorated_boom()
    assert fallback2 == {"items": []}
    assert len(captured_errors) == 2
    assert captured_errors[0] == ("RuntimeError", "db.query")
    assert captured_errors[1] == ("ValueError", "ml.infer")


def test_measure_latency_and_metrics_summary() -> None:
    """Verify measure_latency records durations and error counts per operation."""
    clear_latency_metrics()

    with measure_latency("op.fast"):
        time.sleep(0.01)

    with pytest.raises(ZeroDivisionError):
        with measure_latency("op.fail"):
            _ = 1 / 0

    summary = get_latency_metrics()
    assert summary["total_samples"] == 2
    ops = {row["operation"]: row for row in summary["operations"]}
    assert ops["op.fast"]["count"] == 1
    assert ops["op.fast"]["error_count"] == 0
    assert ops["op.fast"]["avg_ms"] >= 5.0
    assert ops["op.fail"]["count"] == 1
    assert ops["op.fail"]["error_count"] == 1


def test_graceful_degradation_missing_models_and_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify missing ML artifacts and missing API keys degrade gracefully without crashing."""
    empty_models = tmp_path / "no_models"
    empty_models.mkdir()
    loaded = load_all_models(models_dir=empty_models)
    assert loaded["status"]["all_available"] is False

    sample_student = {
        "student_id": "STU_RES_1",
        "attendance_pct": 80.0,
        "study_hours_per_week": 10.0,
        "assignment_avg": 75.0,
        "quiz_avg": 72.0,
        "historical_score": 74.0,
    }
    marks_res = predict_marks(sample_student, models_dir=empty_models)
    risk_res = predict_risk(sample_student, models_dir=empty_models)
    assert "predicted_marks" in marks_res
    assert "risk_tier" in risk_res or "risk_label" in risk_res or "predicted_risk" in risk_res

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)

    g_res = generate_assistant_reply("How do I improve?", "Be helpful.")
    y_res = search_youtube_lessons("Dynamic Programming")
    assert g_res["source"] == "fallback"
    assert y_res["source"] == "fallback"
    assert len(y_res["items"]) >= 1
