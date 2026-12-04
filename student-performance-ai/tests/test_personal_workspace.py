"""
tests/test_personal_workspace.py - Verification for Personalized AI Study Planning Agent.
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
    build_personal_student_proxy,
    compute_next_best_action,
    delete_personal_subject,
    generate_personal_daily_plan,
    get_or_create_learner_profile,
    list_personal_subjects,
    upsert_learner_profile,
    upsert_personal_subject,
)


def test_learner_profile_and_starter_subjects_seed(tmp_path: Path) -> None:
    db_file = tmp_path / "personal_ws.db"
    profile = get_or_create_learner_profile("local_learner", full_name="Shubham", db_path=db_file)
    assert profile["profile_key"] == "local_learner"
    assert profile["full_name"] == "Shubham"

    subjects = list_personal_subjects("local_learner", db_path=db_file)
    assert len(subjects) >= 4
    assert all(0.0 <= s["baseline_score"] <= 100.0 for s in subjects)


def test_upsert_learner_profile_validation_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "personal_ws.db"
    deadline = (date.today() + timedelta(days=30)).isoformat()

    updated = upsert_learner_profile(
        profile_key="local_learner",
        full_name="Shubham",
        target_goal="GATE / Competitive Exam",
        target_deadline=deadline,
        daily_hours=4.5,
        preferred_window="Morning",
        learning_pace="Intensive",
        weekly_goal_note="Finish Graph DP + 2 mock tests",
        db_path=db_file,
    )
    assert updated["target_goal"] == "GATE / Competitive Exam"
    assert updated["daily_hours"] == 4.5
    assert updated["preferred_window"] == "Morning"
    assert updated["learning_pace"] == "Intensive"

    with pytest.raises(ValueError):
        upsert_learner_profile("local_learner", "Shubham", "GATE", deadline, daily_hours=24.0, db_path=db_file)

    with pytest.raises(ValueError):
        upsert_learner_profile("local_learner", "Shubham", "GATE", "not-a-date", daily_hours=3.0, db_path=db_file)


def test_personal_subjects_crud_and_validation(tmp_path: Path) -> None:
    db_file = tmp_path / "personal_ws.db"
    get_or_create_learner_profile("u1", db_path=db_file, seed_starter_subjects=False)

    created = upsert_personal_subject(
        profile_key="u1",
        subject_name="Compiler Design",
        topic_focus="LL(1) & LR(1) Parsers",
        baseline_score=52.0,
        target_score=85.0,
        priority_weight=5,
        hours_completed=2.5,
        db_path=db_file,
    )
    assert created["subject_name"] == "Compiler Design"
    assert created["priority_weight"] == 5

    with pytest.raises(ValueError):
        upsert_personal_subject("u1", "Bad Subject", baseline_score=120.0, db_path=db_file)

    assert delete_personal_subject("u1", "Compiler Design", db_path=db_file) is True
    assert list_personal_subjects("u1", db_path=db_file) == []


def test_next_best_action_and_daily_plan_alignment(tmp_path: Path) -> None:
    db_file = tmp_path / "personal_ws.db"
    profile = upsert_learner_profile(
        profile_key="planner_user",
        full_name="Learner",
        target_goal="Coding Interviews & DSA",
        target_deadline=(date.today() + timedelta(days=10)).isoformat(),
        daily_hours=3.0,
        preferred_window="Morning",
        learning_pace="Balanced",
        db_path=db_file,
    )
    upsert_personal_subject("planner_user", "Graphs", "Dijkstra & BFS", 40.0, 90.0, 5, db_path=db_file)
    upsert_personal_subject("planner_user", "SQL", "Joins", 80.0, 85.0, 2, db_path=db_file)

    subjects = list_personal_subjects("planner_user", db_path=db_file)
    nba = compute_next_best_action(profile, subjects)
    assert nba["top_subject"] == "Graphs"
    assert nba["days_remaining"] == 10
    assert nba["suggested_minutes"] > 0

    plan = generate_personal_daily_plan(profile, subjects)
    assert len(plan) == 2
    assert plan[0]["subject"] == "Graphs"
    assert "07:00 AM" in plan[0]["time_range"]


def test_personal_proxy_integrates_with_ml_prediction(tmp_path: Path) -> None:
    from src.prediction import explain_risk_prediction, predict_student_profile

    db_file = tmp_path / "personal_ws.db"
    profile = get_or_create_learner_profile("ml_user", db_path=db_file)
    subjects = list_personal_subjects("ml_user", db_path=db_file)

    proxy = build_personal_student_proxy(profile, subjects)
    pred = predict_student_profile(proxy)
    exp = explain_risk_prediction(proxy)

    assert "predicted_marks" in pred
    assert "risk_tier" in pred
    assert len(exp.get("top_reasons", [])) == 3


def test_app_has_individual_navigation_without_institutional_roles() -> None:
    app_text = (PKG_ROOT / "app.py").read_text(encoding="utf-8")
    for expected_view in (
        "Today's Study Plan",
        "My Subjects & Weak Areas",
        "Smart Timetable & Goals",
        "Practice & Code Lab",
        "Personal AI Study Coach (Gemini)",
    ):
        assert expected_view in app_text

    assert "render_email_login_page" in app_text
    assert 'if selected_role == "Teacher":' not in app_text
    assert 'elif selected_role in ("Parent", "Guardian"):' not in app_text
