"""
test_interventions.py - Unit and Integration Tests for the Intervention Tracker engine.

Covers:
- Logging new interventions (happy path, validation errors, blank inputs)
- Filtering with composable conditions (student_id, subject_code, status, due_date ranges)
- Updating status and other fields (happy path, invalid status, unknown ID)
- Deleting interventions
- Cohort summary aggregation
- Edge cases: empty table, all-status traversal, partial update
"""

import sys
from pathlib import Path
import pytest

_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.db import init_db
from src.student_manager import add_student
from src.academic_manager import add_subject
from src.interventions import (
    log_intervention,
    get_intervention,
    filter_interventions,
    update_intervention,
    delete_intervention,
    get_intervention_summary,
    InterventionValidationError,
    InterventionNotFoundError,
    ALLOWED_STATUSES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db(tmp_path: Path) -> Path:
    """Isolated initialized SQLite database for each test."""
    db_file = tmp_path / "test_interventions.db"
    init_db(db_file)
    # Seed a student so we have a valid student_id
    add_student("STU0001", "Alice Test", "Computer Science", 3, db_path=db_file)
    add_student("STU0002", "Bob Test", "Mathematics", 2, db_path=db_file)
    add_subject("CS101", "Intro CS", "Computer Science", 3, db_path=db_file)
    return db_file


# ---------------------------------------------------------------------------
# log_intervention tests
# ---------------------------------------------------------------------------

def test_log_intervention_basic(db):
    """Happy path: log a minimal intervention, verify it round-trips via get_intervention."""
    iid = log_intervention("STU0001", "Scheduled tutoring", db_path=db)
    assert isinstance(iid, int) and iid > 0
    rec = get_intervention(iid, db_path=db)
    assert rec["student_id"] == "STU0001"
    assert rec["action_taken"] == "Scheduled tutoring"
    assert rec["status"] == "Open"
    assert rec["subject_code"] is None
    assert rec["topic"] is None


def test_log_intervention_full_fields(db):
    """All optional fields persist correctly."""
    iid = log_intervention(
        student_id="STU0002",
        action_taken="Sent resource pack",
        subject_code="cs101",   # should be uppercased
        topic="Sorting Algorithms",
        notes="Student expressed difficulty with Big-O notation.",
        status="In Progress",
        due_date="2026-12-01",
        db_path=db,
    )
    rec = get_intervention(iid, db_path=db)
    assert rec["subject_code"] == "CS101"
    assert rec["topic"] == "Sorting Algorithms"
    assert rec["notes"] == "Student expressed difficulty with Big-O notation."
    assert rec["status"] == "In Progress"
    assert rec["due_date"] == "2026-12-01"


def test_log_intervention_empty_student_id_raises(db):
    with pytest.raises(InterventionValidationError):
        log_intervention("", "Some action", db_path=db)


def test_log_intervention_blank_action_raises(db):
    with pytest.raises(InterventionValidationError):
        log_intervention("STU0001", "   ", db_path=db)


def test_log_intervention_invalid_status_raises(db):
    with pytest.raises(InterventionValidationError):
        log_intervention("STU0001", "action", status="Done", db_path=db)


# ---------------------------------------------------------------------------
# filter_interventions tests
# ---------------------------------------------------------------------------

def test_filter_all_returns_all(db):
    """No filters → all records returned."""
    log_intervention("STU0001", "Action A", db_path=db)
    log_intervention("STU0002", "Action B", db_path=db)
    recs = filter_interventions(db_path=db)
    assert len(recs) == 2


def test_filter_by_student_id(db):
    log_intervention("STU0001", "A1", db_path=db)
    log_intervention("STU0001", "A2", db_path=db)
    log_intervention("STU0002", "B1", db_path=db)
    recs = filter_interventions(student_id="STU0001", db_path=db)
    assert len(recs) == 2
    assert all(r["student_id"] == "STU0001" for r in recs)


def test_filter_by_status(db):
    log_intervention("STU0001", "Open one", status="Open", db_path=db)
    log_intervention("STU0001", "Resolved one", status="Resolved", db_path=db)
    recs = filter_interventions(status="Resolved", db_path=db)
    assert len(recs) == 1
    assert recs[0]["status"] == "Resolved"


def test_filter_by_subject_code(db):
    log_intervention("STU0001", "CS action", subject_code="CS101", db_path=db)
    log_intervention("STU0001", "No subject", db_path=db)
    recs = filter_interventions(subject_code="CS101", db_path=db)
    assert len(recs) == 1
    assert recs[0]["subject_code"] == "CS101"


def test_filter_by_due_before(db):
    log_intervention("STU0001", "Past", due_date="2025-01-01", db_path=db)
    log_intervention("STU0001", "Future", due_date="2030-12-31", db_path=db)
    recs = filter_interventions(due_before="2026-01-01", db_path=db)
    assert len(recs) == 1
    assert "Past" in recs[0]["action_taken"]


def test_filter_by_due_after(db):
    log_intervention("STU0001", "Past", due_date="2025-01-01", db_path=db)
    log_intervention("STU0001", "Future", due_date="2030-12-31", db_path=db)
    recs = filter_interventions(due_after="2027-01-01", db_path=db)
    assert len(recs) == 1
    assert "Future" in recs[0]["action_taken"]


def test_filter_empty_table_returns_empty_list(db):
    recs = filter_interventions(db_path=db)
    assert recs == []


def test_filter_invalid_status_raises(db):
    with pytest.raises(InterventionValidationError):
        filter_interventions(status="Pending", db_path=db)


# ---------------------------------------------------------------------------
# update_intervention tests
# ---------------------------------------------------------------------------

def test_update_status_lifecycle(db):
    """Full Open → In Progress → Resolved lifecycle."""
    iid = log_intervention("STU0001", "Check-in", db_path=db)

    update_intervention(iid, db_path=db, status="In Progress")
    assert get_intervention(iid, db_path=db)["status"] == "In Progress"

    update_intervention(iid, db_path=db, status="Resolved")
    assert get_intervention(iid, db_path=db)["status"] == "Resolved"


def test_update_notes_and_due_date(db):
    iid = log_intervention("STU0001", "Initial", db_path=db)
    update_intervention(iid, db_path=db, notes="Follow-up meeting set", due_date="2026-12-15")
    rec = get_intervention(iid, db_path=db)
    assert "Follow-up" in rec["notes"]
    assert rec["due_date"] == "2026-12-15"


def test_update_invalid_status_raises(db):
    iid = log_intervention("STU0001", "Action", db_path=db)
    with pytest.raises(InterventionValidationError):
        update_intervention(iid, db_path=db, status="Pending")


def test_update_invalid_field_raises(db):
    iid = log_intervention("STU0001", "Action", db_path=db)
    with pytest.raises(InterventionValidationError):
        update_intervention(iid, db_path=db, unknown_field="value")


def test_update_nonexistent_id_raises(db):
    with pytest.raises(InterventionNotFoundError):
        update_intervention(99999, db_path=db, status="Resolved")


def test_update_empty_kwargs_raises(db):
    iid = log_intervention("STU0001", "Action", db_path=db)
    with pytest.raises(InterventionValidationError):
        update_intervention(iid, db_path=db)


# ---------------------------------------------------------------------------
# delete_intervention tests
# ---------------------------------------------------------------------------

def test_delete_existing_returns_true(db):
    iid = log_intervention("STU0001", "To delete", db_path=db)
    assert delete_intervention(iid, db_path=db) is True
    with pytest.raises(InterventionNotFoundError):
        get_intervention(iid, db_path=db)


def test_delete_nonexistent_returns_false(db):
    result = delete_intervention(99999, db_path=db)
    assert result is False


# ---------------------------------------------------------------------------
# get_intervention_summary tests
# ---------------------------------------------------------------------------

def test_summary_empty_table(db):
    summary = get_intervention_summary(db_path=db)
    assert summary["total"] == 0
    for s in ALLOWED_STATUSES:
        assert summary["by_status"][s] == 0


def test_summary_counts_per_status(db):
    log_intervention("STU0001", "A", status="Open", db_path=db)
    log_intervention("STU0001", "B", status="Open", db_path=db)
    log_intervention("STU0002", "C", status="In Progress", db_path=db)
    log_intervention("STU0002", "D", status="Resolved", db_path=db)

    summary = get_intervention_summary(db_path=db)
    assert summary["total"] == 4
    assert summary["by_status"]["Open"] == 2
    assert summary["by_status"]["In Progress"] == 1
    assert summary["by_status"]["Resolved"] == 1
    assert summary["by_status"]["Cancelled"] == 0


# ---------------------------------------------------------------------------
# get_intervention tests
# ---------------------------------------------------------------------------

def test_get_nonexistent_raises(db):
    with pytest.raises(InterventionNotFoundError):
        get_intervention(99999, db_path=db)
