"""Phase 3 (Onboarding, Trust & Observability) pytest suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analytics import get_analytics_summary, track_event
from src.db import get_connection, init_db
from src.error_tracking import capture_exception, get_error_summary
from ui.pages.onboarding_and_privacy import (
    get_onboarding_state,
    get_onboarding_steps,
    render_privacy_policy_view,
    save_onboarding_state,
)


def test_phase3_onboarding_state_progression(tmp_path: Path) -> None:
    """Verify role-specific onboarding steps and pending -> completed/skipped persistence."""
    db_file = tmp_path / "phase3_onb.db"
    init_db(db_file)

    for role in ("Admin", "Teacher", "Student"):
        assert len(get_onboarding_steps(role)) == 3

    init_state = get_onboarding_state("alice_stu", role="Student", db_path=db_file)
    assert init_state["status"] == "pending"
    assert init_state["current_step"] == 0

    save_onboarding_state("alice_stu", "Student", "pending", current_step=1, db_path=db_file)
    mid_state = get_onboarding_state("alice_stu", role="Student", db_path=db_file)
    assert mid_state["status"] == "pending"
    assert mid_state["current_step"] == 1

    save_onboarding_state("alice_stu", "Student", "completed", current_step=2, db_path=db_file)
    done_state = get_onboarding_state("alice_stu", role="Student", db_path=db_file)
    assert done_state["status"] == "completed"

    save_onboarding_state("bob_tea", "Teacher", "skipped", current_step=0, db_path=db_file)
    assert get_onboarding_state("bob_tea", role="Teacher", db_path=db_file)["status"] == "skipped"


def test_phase3_privacy_policy_rendering_and_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Privacy Policy renders without private records and is wired on login and app."""
    rendered: list[str] = []
    monkeypatch.setattr("ui.pages.onboarding_and_privacy.info_callout", lambda kind, text: rendered.append(text))
    monkeypatch.setattr("ui.pages.onboarding_and_privacy.st.markdown", lambda body, **kw: rendered.append(body))

    render_privacy_policy_view(embedded=True)
    combined = "\n".join(rendered)
    assert "Argon2id" in combined
    assert "decision-support" in combined
    assert "STU216" not in combined

    login_src = (ROOT_DIR / "ui" / "pages" / "login.py").read_text(encoding="utf-8")
    app_src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    assert "render_privacy_policy_view" in login_src
    assert app_src.count("render_privacy_policy_view") >= 3


def test_phase3_analytics_event_recording_and_pii_stripping(tmp_path: Path) -> None:
    """Verify non-PII event recording, PII key stripping, and Admin-only summary access."""
    db_file = tmp_path / "phase3_analytics.db"
    init_db(db_file)

    ok = track_event(
        event_name="page_view",
        category="navigation",
        role="Student",
        page_or_feature="My Academic Dashboard",
        metadata={"tab": "overview", "password": "secret", "email": "a@b.com", "student_id": "STU101"},
        db_path=db_file,
    )
    assert ok is True

    with get_connection(db_file) as conn:
        row = conn.execute("SELECT metadata_json FROM usage_events LIMIT 1").fetchone()
    assert "secret" not in str(row["metadata_json"])
    assert "a@b.com" not in str(row["metadata_json"])
    assert "STU101" not in str(row["metadata_json"])
    assert "overview" in str(row["metadata_json"])

    with pytest.raises(PermissionError):
        get_analytics_summary(actor_role="Student", db_path=db_file)
    with pytest.raises(PermissionError):
        get_analytics_summary(actor_role="Teacher", db_path=db_file)

    summary = get_analytics_summary(actor_role="Admin", db_path=db_file)
    assert summary["total_events"] == 1
    assert summary["top_features"][0]["page_or_feature"] == "My Academic Dashboard"


def test_phase3_error_tracking_capture_and_redaction(tmp_path: Path) -> None:
    """Verify exception capture redacts secrets/tracebacks, calls external sink, and enforces Admin."""
    db_file = tmp_path / "phase3_errors.db"
    init_db(db_file)

    sink_events: list[dict] = []
    captured = capture_exception(
        RuntimeError("postgresql://owner:topsecret@db.host:5432/prod Traceback (most recent call last): boom"),
        source="admin_import",
        severity="error",
        status_code=500,
        db_path=db_file,
        external_sink=lambda payload: sink_events.append(payload),
    )
    assert "topsecret" not in captured["message_sanitized"]
    assert "Traceback" not in captured["message_sanitized"]
    assert len(sink_events) == 1

    with pytest.raises(PermissionError):
        get_error_summary(actor_role="Student", db_path=db_file)

    summary = get_error_summary(actor_role="Admin", db_path=db_file)
    assert summary["total_errors"] == 1
    assert summary["recent_errors"][0]["source"] == "admin_import"
