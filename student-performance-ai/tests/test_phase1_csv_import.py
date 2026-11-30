"""
tests/test_phase1_csv_import.py - Tests for Phase 1 Cohort CSV Preview, Sanitization, Commit & RBAC.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_cohort_csv_preview_no_mutation_and_validation(tmp_path: Path) -> None:
    from src.db import init_db, list_students, upsert_student
    from src.preprocessing import (
        format_sanitized_csv_rows,
        preview_cohort_csv_import,
        sanitize_csv_value,
    )

    db_file = tmp_path / "phase1_csv.db"
    init_db(db_file)
    upsert_student(
        {"student_id": "STU301", "full_name": "Existing Student", "department": "CSE", "semester": 4},
        db_path=db_file,
    )

    csv_payload = (
        "student_id,full_name,department,semester,section,attendance_pct,marks_pct\n"
        "STU301,Riya Nair,CSE,4,Sec-A,88.0,84.0\n"
        "STU302,=HYPERLINK(\"http://evil\"),ECE,3,Sec-B,91.0,78.0\n"
        "STU302,+DuplicateInCsv,ECE,3,Sec-B,91.0,78.0\n"
        ",BlankId,CSE,4,Sec-A,80.0,75.0\n"
        "STU304,BadRange,CSE,15,Sec-A,120.0,-5.0\n"
    )
    preview = preview_cohort_csv_import(csv_payload, db_path=db_file)
    assert preview["ok"] is True
    assert preview["total_rows"] == 5
    assert len(preview["valid_rows"]) == 3
    assert len(preview["error_rows"]) == 2
    assert any("Existing student_id" in w for w in preview["warnings"])
    assert any("Duplicate student_id" in w for w in preview["warnings"])

    # Formula prefixes neutralized in preview & exported error CSV
    assert preview["preview_rows"][1]["full_name"].startswith("'=HYPERLINK")
    assert preview["preview_rows"][2]["full_name"].startswith("'+DuplicateInCsv")
    for prefix in ("=", "+", "-", "@", "\t", "\r"):
        assert sanitize_csv_value(f"{prefix}PAYLOAD").startswith("'")

    exported = format_sanitized_csv_rows(preview["preview_rows"])
    assert "'=HYPERLINK" in exported
    assert "'+DuplicateInCsv" in exported

    # Database was NOT mutated during preview
    assert len(list_students(db_path=db_file)) == 1


def test_cohort_csv_missing_columns_and_commit_with_audit_and_rbac(tmp_path: Path) -> None:
    from src.db import init_db, list_audit_logs, list_students
    from src.preprocessing import commit_cohort_csv_import, preview_cohort_csv_import

    db_file = tmp_path / "phase1_commit.db"
    init_db(db_file)

    bad_header = preview_cohort_csv_import("student_id,department\nSTU1,CSE\n", db_path=db_file)
    assert bad_header["ok"] is False
    assert "Missing required CSV columns" in bad_header["error"]

    good_csv = (
        "student_id,full_name,department,semester,section\n"
        "STU401,Aarav Rao,CSE,4,Sec-A\n"
        "STU402,Neha Iyer,ISE,4,Sec-B\n"
    )
    preview = preview_cohort_csv_import(good_csv, db_path=db_file)
    assert len(preview["valid_rows"]) == 2

    with pytest.raises(PermissionError):
        commit_cohort_csv_import(preview["valid_rows"], actor_username="stu", actor_role="Student", db_path=db_file)

    saved = commit_cohort_csv_import(
        preview["valid_rows"],
        actor_username="teacher.sec@edutrack.local",
        actor_role="Teacher",
        db_path=db_file,
    )
    assert saved == 2
    assert len(list_students(db_path=db_file)) == 2

    logs = list_audit_logs(limit=5, db_path=db_file)
    assert any(entry["action"] == "Batch Cohort CSV Import" and "2 students" in str(entry["target"]) for entry in logs)
