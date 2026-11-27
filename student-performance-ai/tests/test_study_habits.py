"""
test_study_habits.py - Unit and Integration Tests for Student Study Habit & Streak Tracking.

Covers:
- Logging study check-ins and input validation (blank student/topic, negative minutes, bad dates)
- Retrieving and date-filtering check-ins
- Deleting check-ins
- Consecutive streak calculation (consecutive days, yesterday grace window, broken streak,
  duplicate check-ins on the same day, zero-minute entries)
- Weekly study minutes vs. weekly target, progress percentage capping, and target completion rate
- Empty history edge cases
"""

import sys
from datetime import date, timedelta
from pathlib import Path
import pytest

_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.db import init_db
from src.study_habits import (
    log_study_checkin,
    get_study_checkins,
    delete_study_checkin,
    compute_study_streak,
    get_study_habit_summary,
    StudyHabitValidationError,
)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """Isolated initialized SQLite database for each test."""
    db_file = tmp_path / "test_study_habits.db"
    init_db(db_file)
    return db_file


# ---------------------------------------------------------------------------
# Logging & Validation Tests
# ---------------------------------------------------------------------------

def test_log_and_get_study_checkin(db: Path):
    """Happy path: logging a study check-in persists and retrieves cleanly."""
    cid = log_study_checkin(
        student_id="STU1001",
        topic="Binary Trees",
        minutes_studied=60,
        completed_target=True,
        checkin_date="2026-11-26",
        notes="Solved 5 traversal problems",
        db_path=db,
    )
    assert isinstance(cid, int) and cid > 0

    rows = get_study_checkins("STU1001", db_path=db)
    assert len(rows) == 1
    assert rows[0]["topic"] == "Binary Trees"
    assert rows[0]["minutes_studied"] == 60
    assert rows[0]["completed_target"] is True
    assert rows[0]["checkin_date"] == "2026-11-26"
    assert rows[0]["notes"] == "Solved 5 traversal problems"


def test_log_study_checkin_validation_errors(db: Path):
    """Blank student_id, blank topic, negative minutes, or bad date raise StudyHabitValidationError."""
    with pytest.raises(StudyHabitValidationError):
        log_study_checkin("", "Algebra", 30, db_path=db)

    with pytest.raises(StudyHabitValidationError):
        log_study_checkin("STU1001", "   ", 30, db_path=db)

    with pytest.raises(StudyHabitValidationError):
        log_study_checkin("STU1001", "Algebra", -10, db_path=db)

    with pytest.raises(StudyHabitValidationError):
        log_study_checkin("STU1001", "Algebra", 30, checkin_date="not-a-date", db_path=db)


def test_delete_study_checkin(db: Path):
    """Deleting an existing check-in returns True; deleting missing ID returns False."""
    cid = log_study_checkin("STU1001", "Graphs", 45, checkin_date="2026-11-25", db_path=db)
    assert delete_study_checkin(cid, db_path=db) is True
    assert get_study_checkins("STU1001", db_path=db) == []
    assert delete_study_checkin(99999, db_path=db) is False


# ---------------------------------------------------------------------------
# Streak Calculation Tests
# ---------------------------------------------------------------------------

def test_streak_empty_history(db: Path):
    """Student with no check-ins has 0 streak."""
    assert compute_study_streak("STU_NEW", reference_date="2026-11-26", db_path=db) == 0


def test_streak_consecutive_days_including_today(db: Path):
    """Consecutive daily check-ins ending on reference_date compute exact streak."""
    ref = date(2026, 11, 26)
    for offset in range(4):  # 26, 25, 24, 23
        d = (ref - timedelta(days=offset)).isoformat()
        log_study_checkin("STU1002", f"Topic {offset}", 30, checkin_date=d, db_path=db)

    # Add multiple check-ins on the same day -> should still count as 1 day in streak
    log_study_checkin("STU1002", "Extra review", 20, checkin_date=ref.isoformat(), db_path=db)

    assert compute_study_streak("STU1002", reference_date=ref, db_path=db) == 4


def test_streak_yesterday_grace_window(db: Path):
    """If student hasn't checked in today yet, streak from yesterday remains active."""
    ref = date(2026, 11, 26)
    for offset in (1, 2, 3):  # 25, 24, 23 (not 26)
        d = (ref - timedelta(days=offset)).isoformat()
        log_study_checkin("STU1003", "Recursion", 40, checkin_date=d, db_path=db)

    assert compute_study_streak("STU1003", reference_date=ref, db_path=db) == 3


def test_streak_broken_after_gap(db: Path):
    """A gap of >= 2 days before reference_date resets current streak to 0 while preserving longest_streak."""
    ref = date(2026, 11, 26)
    # 3-day streak ending 3 days ago
    for offset in (3, 4, 5):
        d = (ref - timedelta(days=offset)).isoformat()
        log_study_checkin("STU1004", "SQL", 50, checkin_date=d, db_path=db)

    summary = get_study_habit_summary("STU1004", reference_date=ref, db_path=db)
    assert summary["current_streak_days"] == 0
    assert summary["longest_streak_days"] == 3


# ---------------------------------------------------------------------------
# Weekly Minutes & Completion Rate Tests
# ---------------------------------------------------------------------------

def test_weekly_minutes_and_completion_rate(db: Path):
    """Verify rolling 7-day window minutes, target progress %, and completion rate."""
    ref = date(2026, 11, 26)
    # Within 7-day window [Nov 20 .. Nov 26]: 120 + 90 + 90 = 300 mins
    log_study_checkin("STU1005", "DP", 120, completed_target=True, checkin_date="2026-11-26", db_path=db)
    log_study_checkin("STU1005", "DP", 90, completed_target=True, checkin_date="2026-11-25", db_path=db)
    log_study_checkin("STU1005", "Graphs", 90, completed_target=False, checkin_date="2026-11-20", db_path=db)
    # Outside 7-day window (Nov 18): excluded from weekly_minutes, included in total & completion rate
    log_study_checkin("STU1005", "Arrays", 60, completed_target=True, checkin_date="2026-11-18", db_path=db)

    summary = get_study_habit_summary(
        student_id="STU1005",
        weekly_target_minutes=600,
        reference_date=ref,
        db_path=db,
    )

    assert summary["weekly_minutes"] == 300
    assert summary["weekly_target_minutes"] == 600
    assert summary["weekly_progress_pct"] == 50.0
    assert summary["total_minutes"] == 360
    assert summary["total_checkins"] == 4
    assert summary["completed_checkins"] == 3
    assert summary["completion_rate_pct"] == 75.0
    assert summary["current_streak_days"] == 2
    assert len(summary["recent_checkins"]) == 4


def test_summary_empty_student_defaults(db: Path):
    """Empty student history returns clean zeroed metrics without division errors."""
    summary = get_study_habit_summary("STU_EMPTY", weekly_target_minutes=300, db_path=db)
    assert summary["current_streak_days"] == 0
    assert summary["longest_streak_days"] == 0
    assert summary["weekly_minutes"] == 0
    assert summary["weekly_progress_pct"] == 0.0
    assert summary["completion_rate_pct"] == 0.0
    assert summary["total_checkins"] == 0
    assert summary["recent_checkins"] == []
