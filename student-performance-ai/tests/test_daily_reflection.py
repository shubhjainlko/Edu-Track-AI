"""
tests/test_daily_reflection.py - Daily Morning Briefing & Evening Check-In Tests.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.daily_reflection import (
    get_daily_reflection,
    get_recent_blockers,
    save_evening_checkin,
    save_morning_briefing,
    scale_duration_for_energy,
)
from src.learner_profile import (
    get_or_create_learner_profile,
    list_personal_subjects,
    upsert_personal_subject,
)
from src.study_planner import build_todays_study_blocks
from ui.chatbot import build_personal_coach_context


def test_morning_briefing_persists_and_scales_low_energy_blocks(tmp_path: Path) -> None:
    db_file = tmp_path / "morning.db"
    today = date.today().isoformat()
    profile = get_or_create_learner_profile("morn@example.com", db_path=db_file, seed_starter_subjects=True)
    subjects = list_personal_subjects("morn@example.com", db_path=db_file)

    blocks_before = build_todays_study_blocks(profile, subjects, scheduled_date=today, db_path=db_file)
    assert len(blocks_before) >= 2
    orig_durations = [int(b["duration_mins"]) for b in blocks_before]

    assert scale_duration_for_energy(60, 1) == 36
    assert scale_duration_for_energy(60, 5) == 72

    with pytest.raises(ValueError):
        save_morning_briefing("morn@example.com", "Top 3", energy_level=7, db_path=db_file)

    saved = save_morning_briefing(
        user_email="morn@example.com",
        morning_top3="Graphs, SQL Joins, Eigenvalues",
        energy_level=1,
        log_date=today,
        scale_blocks=True,
        db_path=db_file,
    )
    assert saved["energy_level"] == 1
    assert saved["scaled_blocks_count"] == len(blocks_before)

    blocks_after = build_todays_study_blocks(profile, subjects, scheduled_date=today, db_path=db_file)
    new_durations = [int(b["duration_mins"]) for b in blocks_after]
    assert all(new_d <= old_d for new_d, old_d in zip(new_durations, orig_durations))


def test_evening_checkin_boosts_blocked_subject_and_feeds_ai_coach(tmp_path: Path) -> None:
    db_file = tmp_path / "evening.db"
    today = date.today().isoformat()
    profile = get_or_create_learner_profile("eve@example.com", db_path=db_file, seed_starter_subjects=False)
    upsert_personal_subject(
        profile_key="eve@example.com",
        subject_name="Operating Systems",
        topic_focus="Deadlocks & Semaphores",
        baseline_score=65.0,
        target_score=88.0,
        priority_weight=3,
        db_path=db_file,
    )

    res = save_evening_checkin(
        user_email="eve@example.com",
        evening_wins="Completed 2 Pomodoros cleanly",
        evening_blockers="Got stuck on Semaphores synchronization in Operating Systems",
        target_hit=True,
        log_date=today,
        db_path=db_file,
    )
    assert "Operating Systems" in res["boosted_subjects"]
    assert int(res["target_hit"]) == 1

    # Priority weight should now be boosted from 3 -> 4
    subjs = list_personal_subjects("eve@example.com", db_path=db_file)
    assert int(subjs[0]["priority_weight"]) == 4

    # Recent blockers feed directly into Gemini AI Coach context
    recent_b = get_recent_blockers("eve@example.com", as_of_date=today, db_path=db_file)
    assert len(recent_b) == 1
    ctx = build_personal_coach_context(
        profile=profile,
        subjects=subjs,
        recent_blockers=recent_b,
    )
    assert "Semaphores synchronization" in ctx

    fetched = get_daily_reflection("eve@example.com", log_date=today, db_path=db_file)
    assert fetched is not None
    assert fetched["evening_wins"] == "Completed 2 Pomodoros cleanly"
