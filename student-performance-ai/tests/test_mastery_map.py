"""
tests/test_mastery_map.py - Topic Mastery & Prerequisite Roadmap Tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from ui.mastery_map import (
    TOPIC_STATUSES,
    build_mastery_roadmap_chart,
    list_subject_topics,
    update_subject_topic_status,
    upsert_subject_topic,
)


def test_subject_topics_crud_auto_seed_and_validation(tmp_path: Path) -> None:
    db_file = tmp_path / "mastery.db"
    assert set(TOPIC_STATUSES) == {"Not Started", "In Progress", "Needs Revision", "Mastered"}

    # Auto-seed starter chapters from topic_focus_hint
    seeded = list_subject_topics(
        user_email="map@example.com",
        subject_name="Data Structures & Algorithms",
        topic_focus_hint="Trees, Graphs & Dynamic Programming",
        auto_seed=True,
        db_path=db_file,
    )
    assert len(seeded) == 3
    assert [t["order_index"] for t in seeded] == [1, 2, 3]

    # Validation checks
    with pytest.raises(ValueError):
        upsert_subject_topic("map@example.com", "DSA", "Heaps", status="InvalidStatus", db_path=db_file)

    with pytest.raises(ValueError):
        upsert_subject_topic("map@example.com", "DSA", "Heaps", mastery_score=140.0, db_path=db_file)


def test_topic_status_toggle_and_plotly_roadmap_chart(tmp_path: Path) -> None:
    db_file = tmp_path / "mastery_chart.db"
    t1 = upsert_subject_topic(
        user_email="chart@example.com",
        subject_name="Operating Systems",
        topic_name="Process Scheduling",
        order_index=1,
        status="In Progress",
        mastery_score=65.0,
        est_hours_remaining=2.0,
        db_path=db_file,
    )
    t2 = upsert_subject_topic(
        user_email="chart@example.com",
        subject_name="Operating Systems",
        topic_name="Deadlocks",
        order_index=2,
        status="Not Started",
        mastery_score=35.0,
        est_hours_remaining=3.5,
        db_path=db_file,
    )

    # 1-click toggle to Mastered sets hours_remaining -> 0.0 and mastery_score >= 90.0
    mastered = update_subject_topic_status(t1["id"], "chart@example.com", "Mastered", db_path=db_file)
    assert mastered["status"] == "Mastered"
    assert float(mastered["mastery_score"]) >= 90.0
    assert float(mastered["est_hours_remaining"]) == 0.0

    # 1-click toggle to Needs Revision
    rev = update_subject_topic_status(t2["id"], "chart@example.com", "Needs Revision", db_path=db_file)
    assert rev["status"] == "Needs Revision"

    topics = list_subject_topics("chart@example.com", subject_name="Operating Systems", db_path=db_file)
    fig = build_mastery_roadmap_chart(topics, subject_name="Operating Systems")
    assert len(fig.data) == 1
    assert len(fig.data[0].x) == 2
