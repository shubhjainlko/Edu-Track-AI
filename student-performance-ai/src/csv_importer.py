"""
src/csv_importer.py - Validated Batch CSV Marks Import & Sanitized Export Helpers.

Provides dry-run CSV parsing & row-level validation before writing any academic
marks to SQLite/PostgreSQL, commits validated rows via `upsert_faculty_exam_marks`,
and logs batch imports to `audit_logs`.
"""

from __future__ import annotations

import csv
import io
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from src.academic_manager import ALLOWED_ASSESSMENT_TYPES, upsert_faculty_exam_marks
    from src.db import get_connection, init_db, log_audit_event, rows_to_dicts
    from src.security.sanitization import sanitize_csv_cell
except ImportError:
    from academic_manager import ALLOWED_ASSESSMENT_TYPES, upsert_faculty_exam_marks
    from db import get_connection, init_db, log_audit_event, rows_to_dicts
    from security.sanitization import sanitize_csv_cell


REQUIRED_COLUMNS = ("student_id", "subject_code", "assessment_type", "marks_obtained")


def build_marks_csv_template() -> str:
    """Return a clean CSV template string for batch marks import."""
    return (
        "student_id,subject_code,assessment_type,marks_obtained,max_marks,topic,recorded_date\n"
        "STU201,CS401,Mid-Sem,84,100,Dynamic Programming,2026-11-15\n"
    )


def parse_and_validate_marks_csv(
    csv_payload: Union[bytes, str],
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Parse a CSV marks upload and validate every row without mutating the database.
    Checks required columns, existing `student_id` & `subject_code`, valid `assessment_type`,
    bounds `0 <= marks_obtained <= max_marks`, and optional ISO date `YYYY-MM-DD`.
    """
    if isinstance(csv_payload, (bytes, bytearray)):
        text = bytes(csv_payload).decode("utf-8-sig", errors="replace")
    else:
        text = str(csv_payload or "")

    reader = csv.DictReader(io.StringIO(text.strip()))
    fieldnames = [f.strip() for f in (reader.fieldnames or []) if f]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
    if missing_cols:
        return {
            "ok": False,
            "error": f"Missing required CSV columns: {', '.join(missing_cols)}",
            "total_rows": 0,
            "valid_rows": [],
            "invalid_rows": [],
        }

    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT student_id FROM students;")
        known_students = {str(r["student_id"]).strip() for r in rows_to_dicts(cur)}
        cur.execute("SELECT subject_code FROM subjects;")
        known_subjects = {str(r["subject_code"]).strip().upper() for r in rows_to_dicts(cur)}

    valid_rows: List[Dict[str, Any]] = []
    invalid_rows: List[Dict[str, Any]] = []
    total_rows = 0

    for idx, raw_row in enumerate(reader, start=2):
        total_rows += 1
        row = {str(k).strip(): (str(v).strip() if v is not None else "") for k, v in raw_row.items() if k is not None}
        sid = row.get("student_id", "")
        scode = row.get("subject_code", "").upper()
        atype = row.get("assessment_type", "")
        topic = row.get("topic", "") or atype
        rec_date = row.get("recorded_date", "")
        reasons: List[str] = []

        if not sid:
            reasons.append("Blank student_id")
        elif known_students and sid not in known_students:
            reasons.append(f"Unknown student_id '{sid}'")

        if not scode:
            reasons.append("Blank subject_code")
        elif known_subjects and scode not in known_subjects:
            reasons.append(f"Unknown subject_code '{scode}'")

        if atype not in ALLOWED_ASSESSMENT_TYPES:
            reasons.append(f"Invalid assessment_type '{atype}'")

        try:
            max_m = float(row.get("max_marks") or 100.0)
            if max_m <= 0:
                reasons.append("max_marks must be > 0")
        except ValueError:
            max_m = 100.0
            reasons.append("Non-numeric max_marks")

        try:
            marks = float(row.get("marks_obtained", ""))
            if marks < 0 or marks > max_m:
                reasons.append(f"marks_obtained ({marks}) out of range [0, {max_m}]")
        except ValueError:
            marks = 0.0
            reasons.append("Non-numeric marks_obtained")

        if rec_date:
            try:
                date.fromisoformat(rec_date)
            except ValueError:
                reasons.append(f"Invalid recorded_date '{rec_date}' (expected YYYY-MM-DD)")

        if reasons:
            invalid_rows.append(
                {
                    "row_number": idx,
                    "student_id": sanitize_csv_cell(sid),
                    "subject_code": sanitize_csv_cell(scode),
                    "assessment_type": sanitize_csv_cell(atype),
                    "marks_obtained": sanitize_csv_cell(row.get("marks_obtained", "")),
                    "reason": "; ".join(reasons),
                }
            )
        else:
            valid_rows.append(
                {
                    "student_id": sid,
                    "subject_code": scode,
                    "assessment_type": atype,
                    "marks_obtained": marks,
                    "max_marks": max_m,
                    "topic": topic,
                    "recorded_date": rec_date or None,
                }
            )

    return {
        "ok": True,
        "error": None,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
    }


def commit_validated_marks_rows(
    valid_rows: List[Dict[str, Any]],
    actor_username: str = "educator",
    actor_role: str = "Teacher",
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """Commit pre-validated CSV marks rows and record an audit log entry."""
    if not valid_rows:
        return 0
    saved = 0
    for item in valid_rows:
        upsert_faculty_exam_marks(
            student_id=item["student_id"],
            subject_code=item["subject_code"],
            assessment_type=item["assessment_type"],
            marks_obtained=item["marks_obtained"],
            max_marks=item["max_marks"],
            topic=item.get("topic"),
            recorded_date=item.get("recorded_date"),
            db_path=db_path,
        )
        saved += 1

    log_audit_event(
        actor_username=actor_username,
        actor_role=actor_role,
        action="Batch CSV Marks Import",
        target=f"{saved} academic records",
        details=f"Committed {saved} validated assessment rows",
        db_path=db_path,
    )
    return saved
