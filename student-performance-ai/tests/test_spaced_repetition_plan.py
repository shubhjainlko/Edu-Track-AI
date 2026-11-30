"""
tests/test_spaced_repetition_plan.py - Tests for Phase 3 spaced-repetition scheduler.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_spaced_repetition_exact_offsets_and_structure() -> None:
    from src.recommendations import generate_spaced_repetition_plan

    start = date(2026, 11, 1)
    weak = [
        {"topic": "Dynamic Programming", "subject": "Data Structures", "priority": "High"},
        {"topic": "Eigenvalues", "subject": "Mathematics", "priority": "Medium"},
    ]
    plan = generate_spaced_repetition_plan(weak, start_date=start)
    assert plan["start_date"] == "2026-11-01"
    assert plan["total_reviews"] == 6
    assert plan["topics_covered"] == ["Dynamic Programming", "Eigenvalues"]
    assert plan["total_estimated_minutes"] > 0

    dp_rows = [c for c in plan["checkpoints"] if c["topic"] == "Dynamic Programming"]
    assert [c["offset_days"] for c in dp_rows] == [1, 3, 7]
    assert [c["review_date"] for c in dp_rows] == ["2026-11-02", "2026-11-04", "2026-11-08"]
    for row in dp_rows:
        assert row["focus_action"]
        assert row["estimated_minutes"] >= 20
        assert row["interval_label"].startswith("+")


def test_spaced_repetition_empty_and_string_inputs() -> None:
    from src.recommendations import generate_spaced_repetition_plan

    empty_plan = generate_spaced_repetition_plan([])
    assert empty_plan["checkpoints"] == []
    assert empty_plan["total_reviews"] == 0
    assert empty_plan["total_estimated_minutes"] == 0

    none_plan = generate_spaced_repetition_plan(None)
    assert none_plan["checkpoints"] == []

    str_plan = generate_spaced_repetition_plan(["Graph Traversal", "Graph Traversal"], start_date="2026-11-10")
    assert str_plan["total_reviews"] == 3
    assert [c["review_date"] for c in str_plan["checkpoints"]] == ["2026-11-11", "2026-11-13", "2026-11-17"]
