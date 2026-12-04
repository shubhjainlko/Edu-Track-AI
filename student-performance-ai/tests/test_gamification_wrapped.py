"""
tests/test_gamification_wrapped.py - XP, Milestone Badges & Weekly Study Wrapped Tests.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.gamification import (
    XP_PER_LEVEL,
    XP_REWARDS,
    award_xp,
    build_weekly_study_wrapped,
    get_learner_xp_profile,
)
from src.integrations.gemini_client import clear_gemini_cache
from src.learner_profile import get_or_create_learner_profile, list_personal_subjects
from src.spaced_repetition import record_mistake, review_mistake
from src.study_planner import apply_study_block_action, build_todays_study_blocks, record_quiz_feedback_to_subjects
from ui.focus_timer import complete_focus_session
from ui.weekly_wrapped import build_weekly_wrapped_html


def test_xp_awarding_across_all_triggers_levels_and_badges(tmp_path: Path) -> None:
    db_file = tmp_path / "xp.db"
    profile = get_or_create_learner_profile("xp_u1", db_path=db_file)
    subjects = list_personal_subjects("xp_u1", db_path=db_file)

    # 1. Complete study block (+30 XP)
    blocks = build_todays_study_blocks(profile, subjects, db_path=db_file)
    apply_study_block_action(blocks[0]["id"], "complete", profile_key="xp_u1", db_path=db_file)

    # 2. Complete Pomodoro session (+25 XP)
    complete_focus_session("xp_u1", "Algorithms", 25, db_path=db_file)

    # 3. High quiz score >= 80% (+40 XP)
    record_quiz_feedback_to_subjects("xp_u1", "Algorithms", score_pct=90.0, db_path=db_file)

    # 4. Clear Mistake Notebook review (+20 XP)
    m = record_mistake("xp_u1", "Algorithms", "Sorting", "Worst case of quicksort?", "O(n log n)", "O(n^2)", db_path=db_file)
    review_mistake(m["id"], "xp_u1", "O(n^2)", db_path=db_file)

    # Extra XP to cross Level 2 (>= 150 XP)
    award_xp("xp_u1", "quiz_high_score", db_path=db_file)

    xp_prof = get_learner_xp_profile("xp_u1", db_path=db_file)
    expected_total = (
        XP_REWARDS["study_block_complete"]
        + XP_REWARDS["pomodoro_complete"]
        + XP_REWARDS["quiz_high_score"] * 2
        + XP_REWARDS["mistake_cleared"]
    )
    assert xp_prof["total_xp"] == expected_total
    assert xp_prof["level"] == 1 + (expected_total // XP_PER_LEVEL) == 2
    badge_titles = {b["title"] for b in xp_prof["badges"]}
    assert {"First Focus", "Consistency Spark", "Quiz Ace", "Mistake Slayer"}.issubset(badge_titles)


def test_weekly_study_wrapped_and_xss_escaping(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clear_gemini_cache()
    db_file = tmp_path / "wrapped.db"
    profile = get_or_create_learner_profile("wrap_u1", full_name="<script>alert(1)</script>", db_path=db_file)
    subjects = list_personal_subjects("wrap_u1", db_path=db_file)
    xp_prof = award_xp("wrap_u1", "pomodoro_complete", db_path=db_file)
    habit = {"weekly_minutes": 300, "longest_streak_days": 5}
    attempts = [{"pct": 88.0}, {"pct": 72.0}]

    # Mocked Gemini takeaway
    monkeypatch.setenv("GEMINI_API_KEY", "test-mock-key")
    fake_factory = lambda _k: SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text="Awesome 5h focus week! Keep going."))
    )
    wrapped = build_weekly_study_wrapped(
        profile=profile,
        subjects=subjects,
        habit_summary=habit,
        quiz_attempts=attempts,
        xp_profile=xp_prof,
        client_factory=fake_factory,
    )
    assert wrapped["takeaway_source"] == "gemini"
    assert wrapped["total_hours_focused"] == 5.0
    assert wrapped["longest_streak_days"] == 5
    assert "+16.0%" in wrapped["quiz_accuracy_trend"]

    # Offline fallback & XSS escaping
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    wrapped_fb = build_weekly_study_wrapped(
        profile=profile,
        subjects=subjects,
        habit_summary=habit,
        quiz_attempts=attempts,
        xp_profile=xp_prof,
    )
    assert wrapped_fb["takeaway_source"] == "fallback"

    rendered_html = build_weekly_wrapped_html(wrapped_fb, xp_prof)
    assert "<script>" not in rendered_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered_html
