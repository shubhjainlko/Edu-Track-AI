"""
tests/test_phase4_interventions_rbac.py - Tests for Phase 4 Interventions CRUD, department filter & RBAC.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_interventions_crud_department_filter_and_rbac(tmp_path: Path) -> None:
    from src.db import init_db, list_audit_logs, upsert_student
    from src.interventions import filter_interventions, get_intervention, log_intervention, update_intervention
    from src.security.rbac import ROLE_ADMIN, ROLE_STUDENT, ROLE_TEACHER, PermissionDeniedError

    db_file = tmp_path / "phase4_interv.db"
    init_db(db_file)
    upsert_student({"student_id": "STU501", "full_name": "Aarav", "department": "CSE", "semester": 4}, db_path=db_file)
    upsert_student({"student_id": "STU502", "full_name": "Diya", "department": "ECE", "semester": 4}, db_path=db_file)

    teacher_actor = {"username": "teacher.sec@edutrack.local", "role": ROLE_TEACHER}
    admin_actor = {"username": "admin@edutrack.local", "role": ROLE_ADMIN}
    student_actor = {"username": "aarav@edutrack.local", "role": ROLE_STUDENT, "student_id": "STU501"}

    # Student cannot log, list, or update interventions
    with pytest.raises(PermissionDeniedError):
        log_intervention("STU501", "Self log", actor=student_actor, db_path=db_file)
    with pytest.raises(PermissionDeniedError):
        filter_interventions(actor=student_actor, db_path=db_file)

    i1 = log_intervention("STU501", "Weekly DSA mentoring", subject_code="CS401", status="Open", actor=teacher_actor, db_path=db_file)
    i2 = log_intervention("STU502", "Signal Processing lab support", subject_code="EC401", status="In Progress", actor=admin_actor, db_path=db_file)
    assert i1 > 0 and i2 > 0

    cse_rows = filter_interventions(department="CSE", actor=teacher_actor, db_path=db_file)
    assert len(cse_rows) == 1
    assert cse_rows[0]["student_id"] == "STU501"
    assert cse_rows[0]["department"] == "CSE"

    with pytest.raises(PermissionDeniedError):
        update_intervention(i1, db_path=db_file, actor=student_actor, status="Completed")

    assert update_intervention(i1, db_path=db_file, actor=admin_actor, status="Completed") is True
    assert get_intervention(i1, db_path=db_file)["status"] == "Completed"

    logs = list_audit_logs(limit=10, db_path=db_file)
    assert any(entry["action"] == "Update Intervention" for entry in logs)
