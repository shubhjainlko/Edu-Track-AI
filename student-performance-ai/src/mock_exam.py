"""
src/mock_exam.py - Timed Mock Exam & Self-Assessment Simulator Engine.

Supports:
- Multi-subject balanced question generation via Gemini (with rich offline question bank fallback)
- Configurable timed drills (15 min Quick Drill, 30 min Sectional Test, 60 min Full Mock)
- Section-wise accuracy, seconds-per-question metrics, and auto-submit handling
- Persistence in `mock_exam_results` and automatic sync to `personal_subjects` mastery & priority
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
    from src.integrations.gemini_client import _parse_json_array_from_reply, generate_assistant_reply
    from src.study_planner import record_quiz_feedback_to_subjects
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
    from integrations.gemini_client import _parse_json_array_from_reply, generate_assistant_reply
    from study_planner import record_quiz_feedback_to_subjects

MOCK_DURATIONS: Dict[str, Tuple[int, int]] = {
    "15 min Quick Drill": (15 * 60, 6),
    "30 min Sectional Test": (30 * 60, 12),
    "60 min Full Mock": (60 * 60, 20),
}

_OFFLINE_BANK: Dict[str, List[Dict[str, Any]]] = {
    "Data Structures & Algorithms": [
        {
            "prompt": "What is the worst-case time complexity of searching in a balanced Binary Search Tree (AVL)?",
            "options": ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
            "answer": "O(log n)",
            "explanation": "AVL trees maintain O(log n) height.",
        },
        {
            "prompt": "Which graph algorithm finds shortest paths in a weighted graph with non-negative edges?",
            "options": ["DFS", "Kruskal's", "Dijkstra's", "Topological Sort"],
            "answer": "Dijkstra's",
            "explanation": "Dijkstra's greedy relaxation handles non-negative edge weights.",
        },
        {
            "prompt": "Which data structure is primarily used to implement Breadth-First Search (BFS)?",
            "options": ["Stack", "Queue", "Max-Heap", "Trie"],
            "answer": "Queue",
            "explanation": "BFS explores vertices level-by-level using a FIFO queue.",
        },
        {
            "prompt": "What technique avoids recomputing overlapping subproblems in Fibonacci or Knapsack?",
            "options": ["Dynamic Programming", "Linear Probing", "Selection Sort", "Reservoir Sampling"],
            "answer": "Dynamic Programming",
            "explanation": "Memoization / tabulation caches overlapping subproblem results.",
        },
    ],
    "Database Management Systems": [
        {
            "prompt": "Which normal form eliminates transitive functional dependencies on non-prime attributes?",
            "options": ["1NF", "2NF", "3NF", "UNF"],
            "answer": "3NF",
            "explanation": "3NF requires no non-prime attribute to be transitively dependent on a candidate key.",
        },
        {
            "prompt": "In ACID transactions, which property guarantees committed changes survive system crashes?",
            "options": ["Atomicity", "Consistency", "Isolation", "Durability"],
            "answer": "Durability",
            "explanation": "Durability ensures committed writes persist via WAL/redo logs.",
        },
        {
            "prompt": "Which SQL clause filters grouped aggregate rows after GROUP BY?",
            "options": ["WHERE", "HAVING", "ORDER BY", "DISTINCT"],
            "answer": "HAVING",
            "explanation": "HAVING filters groups after aggregation, whereas WHERE filters individual rows before grouping.",
        },
    ],
    "Engineering Mathematics": [
        {
            "prompt": "What is the determinant of a 2x2 identity matrix?",
            "options": ["0", "1", "2", "-1"],
            "answer": "1",
            "explanation": "det(I) = 1 for any identity matrix.",
        },
        {
            "prompt": "If P(A) = 0.4 and P(B) = 0.5 for independent events A and B, what is P(A and B)?",
            "options": ["0.90", "0.20", "0.10", "0.45"],
            "answer": "0.20",
            "explanation": "For independent events, P(A ∩ B) = P(A) * P(B) = 0.4 * 0.5 = 0.20.",
        },
        {
            "prompt": "The sum of eigenvalues of a square matrix equals its:",
            "options": ["Determinant", "Rank", "Trace", "Nullity"],
            "answer": "Trace",
            "explanation": "The trace (sum of main diagonal entries) equals the sum of eigenvalues.",
        },
    ],
    "Operating Systems": [
        {
            "prompt": "Which scheduling algorithm gives minimum average waiting time for a fixed set of processes?",
            "options": ["FCFS", "Round Robin", "Shortest Job First (SJF)", "Random"],
            "answer": "Shortest Job First (SJF)",
            "explanation": "SJF is provably optimal for minimizing average waiting time.",
        },
        {
            "prompt": "Which condition is NOT one of Coffman's four deadlock conditions?",
            "options": ["Mutual Exclusion", "Hold and Wait", "Circular Wait", "Preemption"],
            "answer": "Preemption",
            "explanation": "Deadlock requires *No* Preemption, along with Mutual Exclusion, Hold and Wait, and Circular Wait.",
        },
        {
            "prompt": "Thrashing occurs in virtual memory systems primarily due to:",
            "options": ["Excessive page faults", "Zero context switches", "Large L1 cache", "Static linking"],
            "answer": "Excessive page faults",
            "explanation": "When working sets exceed available frames, the OS spends more time paging than executing.",
        },
    ],
}


def _fallback_questions_for_subject(subject: str, needed: int) -> List[Dict[str, Any]]:
    """Return offline questions for `subject` (matching bank or synthesized concept checks)."""
    s_clean = str(subject or "General").strip() or "General"
    bank = _OFFLINE_BANK.get(s_clean)
    if bank is None:
        low = s_clean.lower()
        for k, v in _OFFLINE_BANK.items():
            if low in k.lower() or k.lower() in low:
                bank = v
                break

    if not bank:
        bank = [
            {
                "prompt": f"[{s_clean}] Which study strategy maximizes long-term retention for {s_clean}?",
                "options": ["Active recall & spaced practice", "Passive re-reading once", "Skipping weak topics", "No review"],
                "answer": "Active recall & spaced practice",
                "explanation": "Active recall paired with spaced intervals produces the strongest retention.",
            },
            {
                "prompt": f"[{s_clean}] When solving timed problems in {s_clean}, what is the best first step?",
                "options": ["Identify constraints & edge cases", "Guess immediately", "Ignore units/bounds", "Skip verification"],
                "answer": "Identify constraints & edge cases",
                "explanation": "Clarifying constraints and edge cases prevents avoidable errors.",
            },
        ]

    out: List[Dict[str, Any]] = []
    for i in range(needed):
        tpl = bank[i % len(bank)]
        out.append(
            {
                "subject": s_clean,
                "prompt": tpl["prompt"],
                "options": list(tpl["options"]),
                "answer": tpl["answer"],
                "explanation": tpl["explanation"],
            }
        )
    return out


def generate_mock_exam_questions(
    subjects: List[str],
    total_questions: int = 6,
    client_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """
    Generate a balanced MCQ question set across `subjects` using Gemini when configured,
    falling back cleanly to the built-in offline question bank.
    """
    clean_subjects = [str(s).strip() for s in subjects if str(s).strip()] or ["Data Structures & Algorithms"]
    target_n = max(2, min(30, int(total_questions)))

    prompt = (
        f"Create {target_n} balanced multiple-choice questions evenly distributed across: {', '.join(clean_subjects)}. "
        "Return ONLY a JSON array of objects with keys: "
        "'subject', 'prompt', 'options' (array of 4 strings), 'answer' (exact string from options), 'explanation'."
    )
    res = generate_assistant_reply(
        prompt=prompt,
        system_instruction="You are an academic exam generator. Output valid JSON arrays only.",
        client_factory=client_factory,
    )
    if res.get("ok"):
        parsed = _parse_json_array_from_reply(res.get("text", ""))
        if parsed:
            questions: List[Dict[str, Any]] = []
            for idx, item in enumerate(parsed[:target_n], 1):
                opts = item.get("options")
                ans = str(item.get("answer") or "").strip()
                q_txt = str(item.get("prompt") or "").strip()
                if isinstance(opts, list) and len(opts) >= 2 and q_txt and ans:
                    questions.append(
                        {
                            "id": idx,
                            "subject": str(item.get("subject") or clean_subjects[(idx - 1) % len(clean_subjects)]).strip(),
                            "prompt": q_txt,
                            "options": [str(o) for o in opts[:4]],
                            "answer": ans,
                            "explanation": str(item.get("explanation") or "").strip(),
                        }
                    )
            if questions:
                return {"source": "gemini", "questions": questions}

    # Balanced offline question bank distribution
    per_subj = max(1, target_n // len(clean_subjects))
    pool: List[Dict[str, Any]] = []
    for idx, subj in enumerate(clean_subjects):
        extra = 1 if idx < (target_n - per_subj * len(clean_subjects)) else 0
        pool.extend(_fallback_questions_for_subject(subj, per_subj + extra))

    questions = [{**q, "id": i + 1} for i, q in enumerate(pool[:target_n])]
    return {"source": "offline_bank", "questions": questions}


def grade_and_record_mock_exam(
    user_email: str,
    questions: List[Dict[str, Any]],
    answers: Dict[int, str],
    duration_label: str,
    elapsed_seconds: int,
    auto_submitted: bool = False,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Grade a mock exam submission, compute section-wise accuracy & sec/question,
    persist into `mock_exam_results`, and update `personal_subjects` mastery/priority.
    """
    email = str(user_email or "local_learner").strip().lower() or "local_learner"
    dur_secs = int(MOCK_DURATIONS.get(duration_label, (15 * 60, 6))[0])
    elapsed_val = max(1, min(dur_secs, int(elapsed_seconds)))

    section_stats: Dict[str, Dict[str, Any]] = {}
    correct_count = 0
    details: List[Dict[str, Any]] = []

    for q in questions:
        qid = int(q["id"])
        subj = str(q.get("subject") or "General")
        expected = str(q.get("answer") or "").strip()
        given = str(answers.get(qid, "") or "").strip()
        is_ok = bool(given) and (given.lower() == expected.lower())
        if is_ok:
            correct_count += 1

        sec = section_stats.setdefault(subj, {"correct": 0, "total": 0, "pct": 0.0})
        sec["total"] += 1
        if is_ok:
            sec["correct"] += 1

        details.append(
            {
                "id": qid,
                "subject": subj,
                "is_correct": is_ok,
                "expected": expected,
                "given": given,
                "explanation": str(q.get("explanation") or ""),
            }
        )

    total_q = max(1, len(questions))
    overall_pct = round((correct_count / float(total_q)) * 100.0, 1)
    sec_per_q = round(elapsed_val / float(total_q), 1)

    for subj, st_dict in section_stats.items():
        st_dict["pct"] = round((st_dict["correct"] / float(max(1, st_dict["total"]))) * 100.0, 1)

    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO mock_exam_results (
                user_email, subjects_json, duration_label, duration_seconds, elapsed_seconds,
                total_questions, correct_count, overall_pct, sec_per_question,
                section_breakdown_json, auto_submitted
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                email,
                json.dumps(list(section_stats.keys())),
                str(duration_label),
                dur_secs,
                elapsed_val,
                len(questions),
                correct_count,
                overall_pct,
                sec_per_q,
                json.dumps(section_stats),
                1 if auto_submitted else 0,
            ),
        )
        exam_id = int(cur.lastrowid or 0)

    # Sync each section score into personal_subjects mastery & weak-topic priority
    updated_subjects: List[Dict[str, Any]] = []
    for subj, st_dict in section_stats.items():
        fb = record_quiz_feedback_to_subjects(
            profile_key=email,
            topic=subj,
            score_pct=float(st_dict["pct"]),
            db_path=db_path,
        )
        if fb:
            updated_subjects.append(fb)

    return {
        "exam_id": exam_id,
        "overall_pct": overall_pct,
        "correct_count": correct_count,
        "total_questions": len(questions),
        "elapsed_seconds": elapsed_val,
        "sec_per_question": sec_per_q,
        "auto_submitted": bool(auto_submitted),
        "section_breakdown": section_stats,
        "details": details,
        "updated_subjects": updated_subjects,
    }


def list_mock_exam_results(
    user_email: str,
    limit: int = 10,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Return recent mock exam results for `user_email`."""
    email = str(user_email or "local_learner").strip().lower() or "local_learner"
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM mock_exam_results WHERE user_email = ? ORDER BY id DESC LIMIT ?;",
            (email, max(1, int(limit))),
        )
        return rows_to_dicts(cur.fetchall(), cursor=cur)
