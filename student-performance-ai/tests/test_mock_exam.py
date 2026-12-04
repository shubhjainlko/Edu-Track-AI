"""
tests/test_mock_exam.py - Timed Mock Exam & Self-Assessment Simulator Tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.integrations.gemini_client import clear_gemini_cache
from src.learner_profile import (
    get_or_create_learner_profile,
    list_personal_subjects,
    upsert_personal_subject,
)
from src.mock_exam import (
    MOCK_DURATIONS,
    generate_mock_exam_questions,
    grade_and_record_mock_exam,
    list_mock_exam_results,
)


def test_generate_mock_exam_questions_offline_and_mocked_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_gemini_cache()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    assert "15 min Quick Drill" in MOCK_DURATIONS
    assert "30 min Sectional Test" in MOCK_DURATIONS
    assert "60 min Full Mock" in MOCK_DURATIONS

    offline = generate_mock_exam_questions(
        ["Data Structures & Algorithms", "Operating Systems"],
        total_questions=6,
    )
    assert offline["source"] == "offline_bank"
    assert len(offline["questions"]) == 6
    assert {q["subject"] for q in offline["questions"]} == {"Data Structures & Algorithms", "Operating Systems"}

    # Mocked Gemini generation
    monkeypatch.setenv("GEMINI_API_KEY", "test-mock-key")
    payload = [
        {
            "subject": "Data Structures & Algorithms",
            "prompt": "What is BFS queue order?",
            "options": ["FIFO", "LIFO", "Random", "Priority"],
            "answer": "FIFO",
            "explanation": "BFS uses a FIFO queue.",
        },
        {
            "subject": "Operating Systems",
            "prompt": "Which avoids thrashing?",
            "options": ["Working set model", "Zero swap", "Busy waiting", "Polling"],
            "answer": "Working set model",
            "explanation": "Working set tracks active frames.",
        },
    ]
    fake_factory = lambda _k: SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kw: SimpleNamespace(text=f"```json\n{json.dumps(payload)}\n```")
        )
    )
    live = generate_mock_exam_questions(
        ["Data Structures & Algorithms", "Operating Systems"],
        total_questions=2,
        client_factory=fake_factory,
    )
    assert live["source"] == "gemini"
    assert len(live["questions"]) == 2


def test_grade_and_record_mock_exam_updates_mastery_and_priority(tmp_path: Path) -> None:
    db_file = tmp_path / "mock_exam.db"
    get_or_create_learner_profile("mock@example.com", db_path=db_file, seed_starter_subjects=False)
    upsert_personal_subject(
        "mock@example.com",
        "Data Structures & Algorithms",
        "Graphs",
        baseline_score=70.0,
        target_score=90.0,
        priority_weight=3,
        db_path=db_file,
    )
    upsert_personal_subject(
        "mock@example.com",
        "Operating Systems",
        "Scheduling",
        baseline_score=70.0,
        target_score=90.0,
        priority_weight=3,
        db_path=db_file,
    )

    gen = generate_mock_exam_questions(
        ["Data Structures & Algorithms", "Operating Systems"],
        total_questions=4,
    )
    questions = gen["questions"]

    # Answer all DSA questions correctly, miss all OS questions
    answers = {}
    for q in questions:
        if q["subject"] == "Data Structures & Algorithms":
            answers[q["id"]] = q["answer"]
        else:
            answers[q["id"]] = "WRONG_OPTION"

    res = grade_and_record_mock_exam(
        user_email="mock@example.com",
        questions=questions,
        answers=answers,
        duration_label="15 min Quick Drill",
        elapsed_seconds=360,
        auto_submitted=True,
        db_path=db_file,
    )
    assert res["overall_pct"] == 50.0
    assert res["sec_per_question"] == 90.0
    assert res["auto_submitted"] is True
    assert res["section_breakdown"]["Data Structures & Algorithms"]["pct"] == 100.0
    assert res["section_breakdown"]["Operating Systems"]["pct"] == 0.0

    history = list_mock_exam_results("mock@example.com", db_path=db_file)
    assert len(history) == 1
    assert int(history[0]["auto_submitted"]) == 1

    # Verify OS (0%) got priority boosted (3 -> 4) & baseline decreased, while DSA (100%) mastery rose
    subjs = {s["subject_name"]: s for s in list_personal_subjects("mock@example.com", db_path=db_file)}
    assert int(subjs["Operating Systems"]["priority_weight"]) == 4
    assert float(subjs["Operating Systems"]["baseline_score"]) < 70.0
    assert float(subjs["Data Structures & Algorithms"]["baseline_score"]) > 70.0
