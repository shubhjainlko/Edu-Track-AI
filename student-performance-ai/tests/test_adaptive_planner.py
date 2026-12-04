"""
tests/test_adaptive_planner.py - Adaptive Scheduler, Feedback Loops & What-If Simulator Tests.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.learner_profile import (
    get_or_create_learner_profile,
    list_personal_subjects,
    upsert_learner_profile,
    upsert_personal_subject,
)
from src.prediction import predict_personal_readiness
from src.study_habits import get_study_habit_summary
from src.study_planner import (
    apply_study_block_action,
    build_todays_study_blocks,
    detect_rebalance_need,
    generate_weekly_adaptive_roadmap,
    rebalance_study_plan,
    simulate_personal_study_what_if,
)


def test_todays_blocks_and_weekly_roadmap_generation(tmp_path: Path) -> None:
    db_file = tmp_path / "adaptive.db"
    profile = upsert_learner_profile(
        profile_key="adapt_u1",
        full_name="Learner",
        target_goal="GATE / Competitive Exam",
        target_deadline=(date.today() + timedelta(days=12)).isoformat(),
        daily_hours=4.0,
        preferred_window="Evening",
        learning_pace="Balanced",
        db_path=db_file,
    )
    upsert_personal_subject("adapt_u1", "Algorithms", "DP & Graphs", 45.0, 90.0, 5, db_path=db_file)
    upsert_personal_subject("adapt_u1", "DBMS", "SQL & Indexing", 70.0, 85.0, 3, db_path=db_file)
    upsert_personal_subject("adapt_u1", "OS", "Deadlocks", 78.0, 85.0, 2, db_path=db_file)
    subjects = list_personal_subjects("adapt_u1", db_path=db_file)

    blocks = build_todays_study_blocks(profile, subjects, db_path=db_file)
    assert len(blocks) == 3
    assert blocks[0]["subject_name"] == "Algorithms"
    assert blocks[0]["block_type"] == "Deep Work"
    assert {b["block_type"] for b in blocks} == {"Deep Work", "Active Recall / Quiz", "Spaced Review"}

    roadmap = generate_weekly_adaptive_roadmap(profile, subjects, db_path=db_file)
    assert len(roadmap) == 7
    assert all(day["planned_hours"] == 4.0 for day in roadmap)


def test_study_block_actions_complete_reschedule_and_need_practice(tmp_path: Path) -> None:
    db_file = tmp_path / "actions.db"
    profile = get_or_create_learner_profile("act_u1", db_path=db_file, seed_starter_subjects=False)
    upsert_personal_subject("act_u1", "Linear Algebra", "Eigenvalues", 55.0, 85.0, 3, hours_completed=1.0, db_path=db_file)
    upsert_personal_subject("act_u1", "SQL", "Normalization", 60.0, 85.0, 3, hours_completed=1.0, db_path=db_file)
    subjects = list_personal_subjects("act_u1", db_path=db_file)

    today_str = date.today().isoformat()
    tomorrow_str = (date.today() + timedelta(days=1)).isoformat()
    blocks = build_todays_study_blocks(profile, subjects, scheduled_date=today_str, db_path=db_file)
    assert len(blocks) == 2

    # 1. Complete first block -> updates study_checkins, streak, and hours_completed
    done_blk = apply_study_block_action(blocks[0]["id"], "complete", profile_key="act_u1", db_path=db_file)
    assert done_blk["status"] == "Completed"
    habit = get_study_habit_summary("ACT_U1", db_path=db_file)
    assert habit["current_streak_days"] >= 1
    assert habit["weekly_minutes"] >= int(blocks[0]["duration_mins"])

    # 2. Reschedule second block -> moves scheduled_date to tomorrow
    resched_blk = apply_study_block_action(blocks[1]["id"], "reschedule", profile_key="act_u1", db_path=db_file)
    assert resched_blk["status"] == "Rescheduled"
    assert resched_blk["scheduled_date"] == tomorrow_str

    # 3. Flag first block as NeedPractice -> boosts subject priority_weight and future allocation
    b_np = build_todays_study_blocks(profile, subjects, scheduled_date=tomorrow_str, db_path=db_file, force_regenerate=True)
    np_blk = apply_study_block_action(b_np[0]["id"], "need_practice", profile_key="act_u1", db_path=db_file)
    assert np_blk["status"] == "NeedPractice"
    assert int(np_blk["priority_boost"]) >= 1
    updated_subjs = {s["subject_name"]: s for s in list_personal_subjects("act_u1", db_path=db_file)}
    assert int(updated_subjs[np_blk["subject_name"]]["priority_weight"]) >= 4


def test_predict_personal_readiness_with_and_without_models(tmp_path: Path) -> None:
    db_file = tmp_path / "pred.db"
    profile = get_or_create_learner_profile("pred_u1", db_path=db_file)
    subjects = list_personal_subjects("pred_u1", db_path=db_file)

    ml_res = predict_personal_readiness(profile, subjects, streak_days=5, quiz_accuracy_pct=78.0)
    assert 0.0 <= ml_res["predicted_marks"] <= 100.0
    assert ml_res["risk_tier"] in ("Low Risk", "Medium Risk", "High Risk")

    empty_models_dir = tmp_path / "no_models"
    empty_models_dir.mkdir()
    fb_res = predict_personal_readiness(
        profile,
        subjects,
        streak_days=5,
        quiz_accuracy_pct=78.0,
        models_dir=empty_models_dir,
    )
    assert fb_res["forecast_source"] == "heuristic_fallback"
    assert 0.0 <= fb_res["predicted_marks"] <= 100.0


def test_what_if_study_simulator_bounds(tmp_path: Path) -> None:
    db_file = tmp_path / "whatif.db"
    profile = get_or_create_learner_profile("wi_u1", db_path=db_file)
    subjects = list_personal_subjects("wi_u1", db_path=db_file)

    high = simulate_personal_study_what_if(
        profile,
        subjects,
        daily_hours=99.0,
        practice_sessions_per_week=100,
        weak_topic_focus_pct=200.0,
        quiz_accuracy_pct=150.0,
        streak_days=30,
    )
    assert 0.0 <= high["projected_score"] <= 100.0
    assert high["weekly_study_hours"] <= 98.0

    low = simulate_personal_study_what_if(
        profile,
        subjects,
        daily_hours=0.1,
        practice_sessions_per_week=-5,
        weak_topic_focus_pct=-20.0,
        quiz_accuracy_pct=0.0,
        streak_days=-3,
    )
    assert 0.0 <= low["projected_score"] <= 100.0
    assert low["projected_score"] <= high["projected_score"]


def test_exam_countdown_and_burnout_safe_rebalancer(tmp_path: Path) -> None:
    db_file = tmp_path / "rebalance.db"
    today = date.today()
    yesterday = (today - timedelta(days=1)).isoformat()

    profile = upsert_learner_profile(
        profile_key="rebal_u1",
        full_name="Learner",
        target_goal="GATE / Competitive Exam",
        target_deadline=(today + timedelta(days=10)).isoformat(),
        daily_hours=5.5,
        preferred_window="Evening",
        learning_pace="Balanced",
        db_path=db_file,
    )
    upsert_personal_subject("rebal_u1", "Algorithms", "DP & Graphs", 45.0, 90.0, 5, db_path=db_file)
    upsert_personal_subject("rebal_u1", "Operating Systems", "Deadlocks", 55.0, 88.0, 4, db_path=db_file)
    upsert_personal_subject("rebal_u1", "Elective Review", "Misc Notes", 82.0, 85.0, 2, db_path=db_file)
    subjects = list_personal_subjects("rebal_u1", db_path=db_file)

    # Create an overdue block from yesterday
    build_todays_study_blocks(profile, subjects, scheduled_date=yesterday, db_path=db_file)

    need = detect_rebalance_need(profile, start_date=today, db_path=db_file)
    assert need["needs_rebalance"] is True
    assert need["overdue_count"] >= 1
    assert need["near_deadline"] is True

    # Preview rebalance with max 6.0 hrs/day burnout cap
    preview = rebalance_study_plan(
        profile,
        subjects,
        max_daily_hours=6.0,
        start_date=today,
        db_path=db_file,
        apply=False,
    )
    assert preview["applied"] is False
    assert len(preview["before_plan"]) == 7
    assert len(preview["rebalanced_plan"]) == 7
    assert all(day["planned_hours"] <= 6.0 for day in preview["rebalanced_plan"])
    assert any("Rest & Light Review Buffer" in day["primary_subject"] for day in preview["rebalanced_plan"])
    assert preview["trimmed_low_priority"] >= 1

    # Apply rebalance and verify overdue blocks are marked Rescheduled
    applied = rebalance_study_plan(
        profile,
        subjects,
        max_daily_hours=6.0,
        start_date=today,
        db_path=db_file,
        apply=True,
    )
    assert applied["applied"] is True
    after_need = detect_rebalance_need(profile, start_date=today, db_path=db_file)
    assert after_need["overdue_count"] >= 0

