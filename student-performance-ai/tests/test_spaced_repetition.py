"""
tests/test_spaced_repetition.py - Mistake Notebook & Leitner Spaced-Repetition Tests.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.learner_profile import get_or_create_learner_profile, list_personal_subjects
from src.spaced_repetition import (
    BOX_INTERVAL_DAYS,
    get_due_mistakes,
    list_all_mistakes,
    record_mistake,
    review_mistake,
)
from src.study_planner import build_todays_study_blocks


def test_mistake_recording_due_filtering_and_box_promotion_reset(tmp_path: Path) -> None:
    db_file = tmp_path / "mistakes.db"
    today = date(2026, 12, 2)

    item = record_mistake(
        user_id="sr_u1",
        subject="Algorithms",
        topic="Binary Search",
        question_text="What is the time complexity of binary search?",
        user_answer="O(n)",
        correct_answer="O(log n)",
        explanation="Search space halves each step.",
        review_date=today,
        db_path=db_file,
    )
    assert item["mastery_box"] == 1
    assert item["next_review_date"] == today.isoformat()

    due_today = get_due_mistakes("sr_u1", as_of_date=today, db_path=db_file)
    assert len(due_today) == 1

    # Correct review 1 -> promotes Box 1 -> Box 2 (+3 days)
    r1 = review_mistake(item["id"], "sr_u1", "o(log n)", as_of_date=today, db_path=db_file)
    assert r1["is_correct"] is True
    assert r1["new_box"] == 2
    assert r1["interval_days"] == BOX_INTERVAL_DAYS[2] == 3
    assert r1["next_review_date"] == (today + timedelta(days=3)).isoformat()
    assert get_due_mistakes("sr_u1", as_of_date=today, db_path=db_file) == []

    # Correct review 2 on due date -> promotes Box 2 -> Box 3 (+7 days)
    day3 = today + timedelta(days=3)
    r2 = review_mistake(item["id"], "sr_u1", "O(log n)", as_of_date=day3, db_path=db_file)
    assert r2["new_box"] == 3
    assert r2["interval_days"] == 7

    # Incorrect review on day 10 -> resets to Box 1 (+1 day)
    day10 = day3 + timedelta(days=7)
    r3 = review_mistake(item["id"], "sr_u1", "O(n^2)", as_of_date=day10, db_path=db_file)
    assert r3["is_correct"] is False
    assert r3["new_box"] == 1
    assert r3["interval_days"] == 1
    assert r3["next_review_date"] == (day10 + timedelta(days=1)).isoformat()
    assert len(list_all_mistakes("sr_u1", db_path=db_file)) == 1


def test_todays_study_plan_auto_inserts_15_min_mistake_review(tmp_path: Path) -> None:
    db_file = tmp_path / "planner_sr.db"
    today = date.today().isoformat()
    profile = get_or_create_learner_profile("sr_planner_u1", db_path=db_file)
    subjects = list_personal_subjects("sr_planner_u1", db_path=db_file)

    record_mistake(
        user_id="sr_planner_u1",
        subject="DBMS",
        topic="Normalization",
        question_text="Which normal form removes transitive dependencies?",
        user_answer="2NF",
        correct_answer="3NF",
        review_date=today,
        db_path=db_file,
    )

    blocks = build_todays_study_blocks(profile, subjects, scheduled_date=today, db_path=db_file)
    review_blocks = [b for b in blocks if b["subject_name"] == "15-Min Mistake Review"]
    assert len(review_blocks) == 1
    assert review_blocks[0]["duration_mins"] == 15
    assert review_blocks[0]["block_type"] == "Spaced Review"
