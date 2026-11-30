"""Phase 1 (Alerts, Intervention Effectiveness, Parent Role & CSV/Excel Upload) pytest suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.alerts import (
    evaluate_student_alerts,
    list_alerts_for_actor,
    send_email_alert,
    trigger_and_log_alert,
)
from src.auth import ROLE_GUARDIAN, ROLE_PARENT, create_user
from src.db import init_db
from src.interventions import (
    InterventionValidationError,
    filter_interventions,
    log_intervention,
    update_intervention,
)
from src.preprocessing import export_sanitized_csv_bytes, preview_tabular_upload
from src.security.rbac import (
    PERM_MANAGE_ACADEMICS,
    PERM_MANAGE_INTERVENTIONS,
    PERM_MANAGE_USERS,
    PERM_VIEW_OWN_REPORT,
    can_access_student_data,
    filter_authorized_students,
    has_permission,
)


def test_early_warning_alerts_and_email_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify threshold alert evaluation, SMTP fallback/mocking, and role-scoped listing."""
    db_file = tmp_path / "alerts.db"
    init_db(db_file)

    alerts = evaluate_student_alerts(
        {"student_id": "STU301", "attendance_pct": 60.0, "assignment_avg": 42.0, "risk_tier": "High Risk"}
    )
    assert len(alerts) == 3

    monkeypatch.delenv("SMTP_HOST", raising=False)
    fb_email = send_email_alert("advisor@edu.local", "Alert", "Body")
    assert fb_email["sent"] is False
    assert fb_email["channel"] == "in_app"

    sent_calls: list[str] = []
    res = trigger_and_log_alert(
        student_id="STU301",
        severity="high",
        alert_type="critical_attendance_drop",
        message="Attendance dropped below 65%",
        recipient_email="advisor@edu.local",
        db_path=db_file,
        smtp_sender=lambda to, _s, _b: sent_calls.append(to),
    )
    assert res["channel"] == "email"
    assert sent_calls == ["advisor@edu.local"]

    assert len(list_alerts_for_actor({"role": "Teacher"}, db_path=db_file)) == 1
    assert len(list_alerts_for_actor({"role": "Parent", "student_id": "STU301"}, db_path=db_file)) == 1
    assert len(list_alerts_for_actor({"role": "Parent", "student_id": "STU999"}, db_path=db_file)) == 0


def test_intervention_effectiveness_tracking(tmp_path: Path) -> None:
    """Verify helped_status and follow_up_notes persistence and validation."""
    db_file = tmp_path / "interv_eff.db"
    init_db(db_file)

    iid = log_intervention(
        student_id="STU401",
        action_taken="Weekly peer mentoring",
        topic="Recursion",
        db_path=db_file,
    )
    assert update_intervention(
        iid,
        db_path=db_file,
        status="Completed",
        helped_status="Helped",
        follow_up_notes="Quiz score improved from 45% to 74%",
    )

    with pytest.raises(InterventionValidationError):
        update_intervention(iid, db_path=db_file, helped_status="InvalidOutcome")

    rows = filter_interventions(student_id="STU401", db_path=db_file)
    assert rows[0]["helped_status"] == "Helped"
    assert "74%" in rows[0]["follow_up_notes"]


def test_parent_guardian_read_only_role_and_scoping(tmp_path: Path) -> None:
    """Verify Parent/Guardian role is strictly read-only and scoped to linked student_id."""
    for role_name in (ROLE_PARENT, ROLE_GUARDIAN):
        assert has_permission(role_name, PERM_VIEW_OWN_REPORT) is True
        assert has_permission(role_name, PERM_MANAGE_ACADEMICS) is False
        assert has_permission(role_name, PERM_MANAGE_INTERVENTIONS) is False
        assert has_permission(role_name, PERM_MANAGE_USERS) is False

    parent_actor = {"role": ROLE_PARENT, "student_id": "STU101"}
    assert can_access_student_data(parent_actor, "STU101") is True
    assert can_access_student_data(parent_actor, "STU202") is False

    records = [{"student_id": "STU101", "name": "A"}, {"student_id": "STU202", "name": "B"}]
    scoped = filter_authorized_students(parent_actor, records)
    assert [r["student_id"] for r in scoped] == ["STU101"]

    db_file = tmp_path / "parent_auth.db"
    created = create_user(
        "guardian_rao",
        "Guardian#2026",
        ROLE_PARENT,
        "Mr. Rao",
        student_id="STU101",
        db_path=db_file,
        actor_role="Admin",
        use_argon2=True,
    )
    assert created["role"] == ROLE_PARENT


def test_bulk_csv_and_excel_preview_validation_and_export() -> None:
    """Verify CSV/Excel preview-and-validate catches bad rows and neutralizes formula exports."""
    csv_bytes = (
        b"student_id,full_name,attendance_pct,marks_obtained,max_marks\n"
        b"STU1,=1+1,88,85,100\n"
        b"STU2,Bad Marks,90,120,100\n"
        b"STU1,Dup Row,80,70,100\n"
    )
    prev = preview_tabular_upload("cohort.csv", csv_bytes, require_attendance=True)
    assert prev["valid"] is False
    assert "STU1" in prev["duplicate_ids"]
    assert 2 in prev["impossible_marks_rows"]
    assert len(prev["valid_rows"]) == 1
    assert prev["valid_rows"][0]["full_name"] == "'=1+1"

    bad_ext = preview_tabular_upload("bad.json", b"{}")
    assert bad_ext["valid"] is False

    export_bytes = export_sanitized_csv_bytes(pd.DataFrame([{"name": "@SUM(A1)", "score": 90}]))
    assert b"'@SUM(A1)" in export_bytes
