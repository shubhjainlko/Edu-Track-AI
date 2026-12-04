"""
src/break_quiz.py - 5-MCQ Wake-Up Gate Generator & Completion-Based Unlock Engine.

Generates 5 quick MCQs from the learner's active personal subjects (via Gemini when
configured, or fast built-in multi-subject offline bank). Unlocks the study workspace
as soon as all 5 questions have a selected answer, regardless of accuracy.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

try:
    from src.mock_exam import generate_mock_exam_questions
except ImportError:
    from mock_exam import generate_mock_exam_questions


def generate_break_mcqs(
    subjects: Optional[List[Dict[str, Any]]] = None,
    count: int = 5,
    client_factory: Optional[Callable[[str], Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Generate `count` (default 5) quick multiple-choice questions drawn from the
    learner's active personal subjects/topics with instant offline fallback.
    """
    subj_names: List[str] = []
    for s in (subjects or []):
        if str(s.get("status", "Active")) != "Paused":
            name = str(s.get("subject_name") or "").strip()
            if name:
                subj_names.append(name)
    if not subj_names:
        subj_names = [
            "Data Structures & Algorithms",
            "Database Management Systems",
            "Operating Systems",
            "Engineering Mathematics",
        ]

    res = generate_mock_exam_questions(
        subjects=subj_names,
        total_questions=max(1, int(count)),
        client_factory=client_factory,
    )
    questions = list(res.get("questions", []))
    # Normalize sequential 1..count IDs
    return [{**q, "id": idx} for idx, q in enumerate(questions[:count], 1)]


def evaluate_break_unlock(
    questions: List[Dict[str, Any]],
    answers: Dict[int, str],
) -> Dict[str, Any]:
    """
    Evaluate 5-MCQ completion for unlocking the break alarm.
    - Requires every question (`len(questions)`) to have a non-empty selected option.
    - Accuracy does NOT block unlocking: 0/5 correct still unlocks as long as 5/5 are answered.
    """
    required = len(questions)
    answered_count = 0
    correct_count = 0
    details: List[Dict[str, Any]] = []

    for q in questions:
        qid = int(q["id"])
        given = str(answers.get(qid, "") or "").strip()
        expected = str(q.get("answer") or "").strip()
        if given:
            answered_count += 1
        is_ok = bool(given) and (given.lower() == expected.lower())
        if is_ok:
            correct_count += 1
        details.append(
            {
                "id": qid,
                "subject": str(q.get("subject") or "General"),
                "prompt": str(q.get("prompt") or ""),
                "given": given,
                "expected": expected,
                "is_correct": is_ok,
                "explanation": str(q.get("explanation") or ""),
            }
        )

    if required == 0 or answered_count < required:
        remaining = max(0, required - answered_count)
        return {
            "unlocked": False,
            "answered_count": answered_count,
            "required_count": required,
            "correct_count": correct_count,
            "details": details,
            "message": f"Please answer all {required} questions to silence the alarm ({remaining} remaining).",
        }

    return {
        "unlocked": True,
        "answered_count": answered_count,
        "required_count": required,
        "correct_count": correct_count,
        "details": details,
        "message": (
            f"Alarm silenced! You answered all {required}/{required} questions "
            f"({correct_count}/{required} correct). Welcome back to studying!"
        ),
    }
