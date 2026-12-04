"""
tests/test_focus_timer.py - Unit Tests for Live Pomodoro & Deep-Work Focus Timer.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.learner_profile import get_or_create_learner_profile, list_personal_subjects, upsert_personal_subject
from src.study_habits import get_study_checkins
from ui.focus_timer import (
    TIMER_PRESETS,
    complete_focus_session,
    compute_timer_remaining_seconds,
    format_mm_ss,
)


def test_timer_presets_and_countdown_math() -> None:
    assert TIMER_PRESETS["25/5 min (Pomodoro)"] == (25, 5)
    assert TIMER_PRESETS["50/10 min (Deep Work)"] == (50, 10)
    assert format_mm_ss(1500) == "25:00"
    assert format_mm_ss(65) == "01:05"

    # Running countdown
    running_state = {"running": True, "started_at": 100.0, "elapsed_seconds": 0.0, "total_seconds": 1500}
    assert compute_timer_remaining_seconds(running_state, now_ts=160.0) == 1440

    # Paused countdown preserves elapsed_seconds
    paused_state = {"running": False, "started_at": None, "elapsed_seconds": 300.0, "total_seconds": 1500}
    assert compute_timer_remaining_seconds(paused_state, now_ts=999.0) == 1200

    # Clamps cleanly at 0
    done_state = {"running": True, "started_at": 100.0, "elapsed_seconds": 0.0, "total_seconds": 1500}
    assert compute_timer_remaining_seconds(done_state, now_ts=2000.0) == 0


def test_complete_focus_session_logs_habit_hours_and_streak(tmp_path: Path) -> None:
    db_file = tmp_path / "focus_timer.db"
    get_or_create_learner_profile("timer_u1", db_path=db_file, seed_starter_subjects=False)
    upsert_personal_subject(
        profile_key="timer_u1",
        subject_name="Algorithms",
        topic_focus="Graph Traversal",
        baseline_score=65.0,
        target_score=90.0,
        priority_weight=5,
        hours_completed=1.0,
        db_path=db_file,
    )

    yesterday = (date.today() - timedelta(days=1)).isoformat()
    today = date.today().isoformat()

    res1 = complete_focus_session(
        profile_key="timer_u1",
        topic="Algorithms: Graph Traversal",
        minutes_studied=30,
        subject_name="Algorithms",
        session_mode="25/5 min (Pomodoro)",
        session_date=yesterday,
        db_path=db_file,
    )
    assert res1["minutes_logged"] == 30
    assert res1["habit_summary"]["current_streak_days"] == 1

    res2 = complete_focus_session(
        profile_key="timer_u1",
        topic="Algorithms: Dijkstra",
        minutes_studied=50,
        subject_name="Algorithms",
        session_mode="50/10 min (Deep Work)",
        session_date=today,
        db_path=db_file,
    )
    assert res2["habit_summary"]["current_streak_days"] == 2
    assert res2["habit_summary"]["weekly_minutes"] == 80

    checkins = get_study_checkins(student_id="TIMER_U1", db_path=db_file)
    assert len(checkins) == 2

    subjs = {s["subject_name"]: s for s in list_personal_subjects("timer_u1", db_path=db_file)}
    # 1.0 initial + 0.50 (30m) + 0.83 (50m) = 2.33 hrs
    assert round(float(subjs["Algorithms"]["hours_completed"]), 2) == 2.33
