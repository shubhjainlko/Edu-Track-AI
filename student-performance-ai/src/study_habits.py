"""
study_habits.py - Student Study Habit & Streak Tracking Engine for Edu Track AI.

Backed by the SQLite `study_checkins` table (`id`, `student_id`, `checkin_date`,
`topic`, `minutes_studied`, `completed_target`, `notes`).
Computes consecutive study streak days, weekly study minutes vs. weekly target,
and target completion rates using parameterized SQL.
"""

import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

try:
    from src.db import get_connection, get_db_path, init_db, rows_to_dicts
except ImportError:
    from db import get_connection, get_db_path, init_db, rows_to_dicts


class StudyHabitError(Exception):
    """Base exception for study habit tracking errors."""


class StudyHabitValidationError(StudyHabitError, ValueError):
    """Raised when study check-in input parameters fail validation."""


def _parse_iso_date(date_val: Optional[Union[str, date]]) -> date:
    """Parse an ISO YYYY-MM-DD string or date object into a datetime.date."""
    if date_val is None:
        return date.today()
    if isinstance(date_val, datetime):
        return date_val.date()
    if isinstance(date_val, date):
        return date_val
    try:
        return date.fromisoformat(str(date_val).strip())
    except ValueError as exc:
        raise StudyHabitValidationError(
            f"Invalid date '{date_val}'. Expected ISO format YYYY-MM-DD."
        ) from exc


def log_study_checkin(
    student_id: str,
    topic: str,
    minutes_studied: int,
    completed_target: bool = False,
    checkin_date: Optional[Union[str, date]] = None,
    notes: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """
    Record a daily study check-in for a student.

    Args:
        student_id: Target student identifier (non-empty).
        topic: Topic or subject area studied (non-empty).
        minutes_studied: Number of minutes studied (>= 0).
        completed_target: Whether the student met their daily/session study target.
        checkin_date: Optional ISO date string (YYYY-MM-DD) or date object. Defaults to today.
        notes: Optional reflection or session notes.
        db_path: Optional SQLite database path override.

    Returns:
        int: Inserted row ID in `study_checkins`.

    Raises:
        StudyHabitValidationError: If required fields are blank, minutes < 0, or date invalid.
    """
    if not student_id or not str(student_id).strip():
        raise StudyHabitValidationError("'student_id' is required and cannot be blank.")
    if not topic or not str(topic).strip():
        raise StudyHabitValidationError("'topic' is required and cannot be blank.")

    try:
        mins = int(minutes_studied)
        if mins < 0:
            raise ValueError()
    except (TypeError, ValueError) as exc:
        raise StudyHabitValidationError(
            f"'minutes_studied' must be a non-negative integer. Got: {minutes_studied}"
        ) from exc

    parsed_date = _parse_iso_date(checkin_date).isoformat()
    sid = str(student_id).strip()
    topic_clean = str(topic).strip()
    completed_int = 1 if bool(completed_target) else 0
    notes_clean = str(notes).strip() if notes and str(notes).strip() else None

    resolved = get_db_path(db_path)
    init_db(resolved)

    sql = """
    INSERT INTO study_checkins
        (student_id, checkin_date, topic, minutes_studied, completed_target, notes)
    VALUES
        (?, ?, ?, ?, ?, ?);
    """
    with get_connection(resolved) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, (sid, parsed_date, topic_clean, mins, completed_int, notes_clean))
        return cursor.lastrowid


def get_study_checkins(
    student_id: str,
    start_date: Optional[Union[str, date]] = None,
    end_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve study check-in records for a student, optionally bounded by date range.

    Args:
        student_id: Target student identifier.
        start_date: Optional inclusive lower bound (YYYY-MM-DD).
        end_date: Optional inclusive upper bound (YYYY-MM-DD).
        db_path: Optional SQLite database path override.

    Returns:
        List[Dict[str, Any]]: Matching check-ins ordered newest-first.
    """
    if not student_id or not str(student_id).strip():
        raise StudyHabitValidationError("'student_id' is required and cannot be blank.")

    sid = str(student_id).strip()
    conditions = ["student_id = ?"]
    params: List[Any] = [sid]

    if start_date is not None:
        conditions.append("checkin_date >= ?")
        params.append(_parse_iso_date(start_date).isoformat())

    if end_date is not None:
        conditions.append("checkin_date <= ?")
        params.append(_parse_iso_date(end_date).isoformat())

    where_clause = " AND ".join(conditions)
    sql = f"""
    SELECT id, student_id, checkin_date, topic, minutes_studied, completed_target, notes, created_at
    FROM study_checkins
    WHERE {where_clause}
    ORDER BY checkin_date DESC, id DESC;
    """

    resolved = get_db_path(db_path)
    init_db(resolved)
    with get_connection(resolved) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        rows = rows_to_dicts(cursor)
        for item in rows:
            item["completed_target"] = bool(item["completed_target"])
        return rows


def delete_study_checkin(
    checkin_id: int,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Delete a study check-in by primary key. Returns True if a row was removed."""
    resolved = get_db_path(db_path)
    init_db(resolved)
    with get_connection(resolved) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM study_checkins WHERE id = ?;", (int(checkin_id),))
        return cursor.rowcount > 0


def _calculate_streaks_from_dates(
    unique_dates: List[date],
    ref_date: date,
) -> Dict[str, int]:
    """
    Compute current streak and longest streak from a sorted (ascending) list of unique dates.

    A current streak is active if the most recent check-in is on `ref_date` or `ref_date - 1 day`
    (grace window for today before the student checks in).
    """
    if not unique_dates:
        return {"current_streak_days": 0, "longest_streak_days": 0}

    date_set = set(unique_dates)
    sorted_dates = sorted(date_set)

    # Longest streak across all history
    longest = 1
    run = 1
    for i in range(1, len(sorted_dates)):
        if (sorted_dates[i] - sorted_dates[i - 1]).days == 1:
            run += 1
            if run > longest:
                longest = run
        else:
            run = 1

    # Current streak anchored to ref_date (today or yesterday)
    if ref_date in date_set:
        cursor_date = ref_date
    elif (ref_date - timedelta(days=1)) in date_set:
        cursor_date = ref_date - timedelta(days=1)
    else:
        return {"current_streak_days": 0, "longest_streak_days": longest}

    current = 0
    while cursor_date in date_set:
        current += 1
        cursor_date -= timedelta(days=1)

    return {"current_streak_days": current, "longest_streak_days": longest}


def compute_study_streak(
    student_id: str,
    reference_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """
    Compute the student's current consecutive study streak in days.

    Args:
        student_id: Target student identifier.
        reference_date: Anchor date for evaluating streak (defaults to today).
        db_path: Optional SQLite database path override.

    Returns:
        int: Current consecutive days with at least one logged check-in.
    """
    ref_d = _parse_iso_date(reference_date)
    checkins = get_study_checkins(student_id=student_id, end_date=ref_d, db_path=db_path)
    dates = [_parse_iso_date(c["checkin_date"]) for c in checkins if int(c["minutes_studied"]) > 0]
    return _calculate_streaks_from_dates(dates, ref_d)["current_streak_days"]


def get_study_habit_summary(
    student_id: str,
    weekly_target_minutes: int = 600,
    reference_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive study habit metrics for a student:
    - Current & longest consecutive streak days
    - Weekly study minutes (rolling 7-day window ending on reference_date) vs. weekly target
    - Target completion rate (%) across logged check-ins
    - Total minutes & recent check-in history

    Args:
        student_id: Target student identifier.
        weekly_target_minutes: Weekly study goal in minutes (default 600 = 10 hrs/wk).
        reference_date: Optional anchor date (defaults to today).
        db_path: Optional SQLite database path override.

    Returns:
        Dict[str, Any]: Structured study habit summary dictionary.
    """
    if weekly_target_minutes <= 0:
        raise StudyHabitValidationError("'weekly_target_minutes' must be a positive integer.")

    ref_d = _parse_iso_date(reference_date)
    week_start = ref_d - timedelta(days=6)  # Inclusive 7-day window: [ref_d - 6, ref_d]

    all_checkins = get_study_checkins(student_id=student_id, end_date=ref_d, db_path=db_path)

    total_checkins = len(all_checkins)
    completed_checkins = sum(1 for c in all_checkins if c["completed_target"])
    total_minutes = sum(int(c["minutes_studied"]) for c in all_checkins)

    completion_rate_pct = (
        round((completed_checkins / total_checkins) * 100.0, 1)
        if total_checkins > 0
        else 0.0
    )

    weekly_checkins = [
        c for c in all_checkins
        if week_start <= _parse_iso_date(c["checkin_date"]) <= ref_d
    ]
    weekly_minutes = sum(int(c["minutes_studied"]) for c in weekly_checkins)
    weekly_progress_pct = round(
        min(100.0, (weekly_minutes / float(weekly_target_minutes)) * 100.0), 1
    )

    active_dates = [
        _parse_iso_date(c["checkin_date"])
        for c in all_checkins
        if int(c["minutes_studied"]) > 0
    ]
    streaks = _calculate_streaks_from_dates(active_dates, ref_d)

    return {
        "student_id": str(student_id).strip(),
        "reference_date": ref_d.isoformat(),
        "week_window_start": week_start.isoformat(),
        "current_streak_days": streaks["current_streak_days"],
        "longest_streak_days": streaks["longest_streak_days"],
        "weekly_minutes": weekly_minutes,
        "weekly_target_minutes": int(weekly_target_minutes),
        "weekly_progress_pct": weekly_progress_pct,
        "total_checkins": total_checkins,
        "completed_checkins": completed_checkins,
        "completion_rate_pct": completion_rate_pct,
        "total_minutes": total_minutes,
        "recent_checkins": all_checkins[:10],
    }


def get_spaced_repetition_schedule(
    student_id: str,
    as_of_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """
    Compute a `+1`, `+3`, `+7` day spaced-repetition review checklist scoped strictly
    to `student_id`'s logged study check-ins.
    """
    ref_d = _parse_iso_date(as_of_date)
    checkins = get_study_checkins(student_id=student_id, db_path=db_path)
    if not checkins:
        return []

    by_topic: Dict[str, List[date]] = {}
    for row in checkins:
        topic = str(row.get("topic") or "").strip()
        if not topic:
            continue
        dt = _parse_iso_date(row.get("checkin_date"))
        by_topic.setdefault(topic, []).append(dt)

    schedule: List[Dict[str, Any]] = []
    for topic, dates in sorted(by_topic.items()):
        sorted_dates = sorted(dates)
        anchor = sorted_dates[0]
        latest = sorted_dates[-1]
        intervals: Dict[str, str] = {}
        for offset in (1, 3, 7):
            due_dt = anchor + timedelta(days=offset)
            key = f"+{offset}d"
            if any(d >= due_dt for d in sorted_dates[1:]):
                intervals[key] = f"Reviewed ({due_dt.isoformat()})"
            elif ref_d > due_dt:
                intervals[key] = f"Overdue ({due_dt.isoformat()})"
            elif ref_d == due_dt:
                intervals[key] = f"Due Today ({due_dt.isoformat()})"
            else:
                intervals[key] = f"Upcoming ({due_dt.isoformat()})"

        schedule.append(
            {
                "topic": topic,
                "first_studied": anchor.isoformat(),
                "last_studied": latest.isoformat(),
                "sessions_count": len(sorted_dates),
                "+1d": intervals["+1d"],
                "+3d": intervals["+3d"],
                "+7d": intervals["+7d"],
            }
        )
    return schedule
