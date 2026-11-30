"""
src/exam_prep.py - BMSIT Practice Quiz, Lab Exam & GATE Engineering Math Engine.

Supports MCQ, Numerical / Fill-in-the-Blank, and Code Output Trace questions across:
- `Lab Exams` (debugging, code logic, viva/procedure checks, syntax/output trace)
- `GATE Engineering Math` (Linear Algebra, Calculus, Probability & Statistics, Differential Equations)
- `General` (CIE/SEE core CS fundamentals)

Persists attempts to `quiz_attempts` in SQLite/PostgreSQL via `src/db.py`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from pathlib import Path

try:
    from src.db import get_connection, init_db, rows_to_dicts
except ImportError:
    from db import get_connection, init_db, rows_to_dicts

QUIZ_MODES: Tuple[str, ...] = ("Lab Exams", "GATE Engineering Math", "General")
QUESTION_TYPES: Tuple[str, ...] = ("mcq", "numerical", "output_trace")

QUESTION_BANK: Tuple[Dict[str, Any], ...] = (
    # --- GATE Engineering Mathematics ---
    {
        "id": "GATE_LA_01",
        "mode": "GATE Engineering Math",
        "topic": "Linear Algebra",
        "question_type": "numerical",
        "prompt": "If A = [[4, 2], [1, 3]], what is the sum of its eigenvalues (trace of A)?",
        "code_snippet": None,
        "options": [],
        "correct_answer": "7",
        "tolerance": 0.01,
        "explanation": "The sum of eigenvalues of a square matrix equals its trace: 4 + 3 = 7.",
    },
    {
        "id": "GATE_LA_02",
        "mode": "GATE Engineering Math",
        "topic": "Linear Algebra",
        "question_type": "mcq",
        "prompt": "A 3x3 matrix has rank 2. Which of the following MUST be true?",
        "code_snippet": None,
        "options": [
            "Its determinant is 0 and at least one eigenvalue is 0.",
            "It is invertible.",
            "All three eigenvalues are non-zero.",
            "Its nullity is 2.",
        ],
        "correct_answer": "Its determinant is 0 and at least one eigenvalue is 0.",
        "tolerance": 0.0,
        "explanation": "Rank < n implies the matrix is singular (det = 0), so 0 is an eigenvalue and nullity = 3 - 2 = 1.",
    },
    {
        "id": "GATE_CALC_01",
        "mode": "GATE Engineering Math",
        "topic": "Calculus",
        "question_type": "numerical",
        "prompt": "Evaluate the limit: lim (x -> 0) of (sin(5x) / x).",
        "code_snippet": None,
        "options": [],
        "correct_answer": "5",
        "tolerance": 0.01,
        "explanation": "Using standard limit lim(x->0) sin(kx)/x = k, here k = 5.",
    },
    {
        "id": "GATE_CALC_02",
        "mode": "GATE Engineering Math",
        "topic": "Calculus",
        "question_type": "mcq",
        "prompt": "At what value of x in [0, 4] does f(x) = x^2 - 6x + 10 attain its minimum?",
        "code_snippet": None,
        "options": ["0", "2", "3", "4"],
        "correct_answer": "3",
        "tolerance": 0.0,
        "explanation": "f'(x) = 2x - 6 = 0 => x = 3, and f''(3) = 2 > 0 confirms a local/global minimum on [0, 4].",
    },
    {
        "id": "GATE_PROB_01",
        "mode": "GATE Engineering Math",
        "topic": "Probability & Statistics",
        "question_type": "numerical",
        "prompt": "Two fair dice are rolled independently. What is the probability (in decimal, e.g. 0.167) that the sum is 7?",
        "code_snippet": None,
        "options": [],
        "correct_answer": "0.1667",
        "tolerance": 0.01,
        "explanation": "6 favorable outcomes ((1,6),(2,5),(3,4),(4,3),(5,2),(6,1)) out of 36 => 6/36 = 1/6 ≈ 0.1667.",
    },
    {
        "id": "GATE_PROB_02",
        "mode": "GATE Engineering Math",
        "topic": "Probability & Statistics",
        "question_type": "mcq",
        "prompt": "For a Binomial(n=10, p=0.4) random variable X, what is E[X] and Var(X)?",
        "code_snippet": None,
        "options": [
            "E[X] = 4, Var(X) = 2.4",
            "E[X] = 4, Var(X) = 4.0",
            "E[X] = 2.4, Var(X) = 4",
            "E[X] = 6, Var(X) = 2.4",
        ],
        "correct_answer": "E[X] = 4, Var(X) = 2.4",
        "tolerance": 0.0,
        "explanation": "E[X] = n*p = 10*0.4 = 4, Var(X) = n*p*(1-p) = 10*0.4*0.6 = 2.4.",
    },
    {
        "id": "GATE_DE_01",
        "mode": "GATE Engineering Math",
        "topic": "Differential Equations",
        "question_type": "mcq",
        "prompt": "What is the integrating factor for the linear ODE: dy/dx + (2/x)y = x^2 (x > 0)?",
        "code_snippet": None,
        "options": ["x^2", "2x", "ln(x)", "e^(2x)"],
        "correct_answer": "x^2",
        "tolerance": 0.0,
        "explanation": "IF = exp(integral (2/x) dx) = exp(2 ln x) = x^2.",
    },
    {
        "id": "GATE_DE_02",
        "mode": "GATE Engineering Math",
        "topic": "Differential Equations",
        "question_type": "numerical",
        "prompt": "What is the order of the differential equation: (d^3y/dx^3)^2 + 5(dy/dx)^4 + y = 0?",
        "code_snippet": None,
        "options": [],
        "correct_answer": "3",
        "tolerance": 0.0,
        "explanation": "Order is the highest derivative present in the equation, which is d^3y/dx^3 (order = 3).",
    },
    # --- Lab Exams & Lab Tests ---
    {
        "id": "LAB_C_01",
        "mode": "Lab Exams",
        "topic": "C Programming & Pointers",
        "question_type": "output_trace",
        "prompt": "Trace the exact stdout output of this C snippet:",
        "code_snippet": "int a[] = {10, 20, 30, 40};\nint *p = a + 1;\nprintf(\"%d\", *(p + 2));",
        "options": [],
        "correct_answer": "40",
        "tolerance": 0.0,
        "explanation": "p points to a[1] (20). p + 2 points to a[3], so *(p + 2) prints 40.",
    },
    {
        "id": "LAB_PY_01",
        "mode": "Lab Exams",
        "topic": "Python & Data Structures",
        "question_type": "output_trace",
        "prompt": "What exact output does the following Python code print?",
        "code_snippet": "nums = [2, 4, 6, 8]\nres = [x // 2 for x in nums if x > 3]\nprint(sum(res))",
        "options": [],
        "correct_answer": "9",
        "tolerance": 0.0,
        "explanation": "Filtered elements > 3 are [4, 6, 8]; integer-halved -> [2, 3, 4]; sum = 9.",
    },
    {
        "id": "LAB_DS_01",
        "mode": "Lab Exams",
        "topic": "Data Structures Lab",
        "question_type": "mcq",
        "prompt": "During Data Structures Lab viva, which traversal of a Binary Search Tree yields keys in sorted ascending order?",
        "code_snippet": None,
        "options": ["Inorder", "Preorder", "Postorder", "Level-order"],
        "correct_answer": "Inorder",
        "tolerance": 0.0,
        "explanation": "Inorder traversal visits Left -> Root -> Right, producing sorted ascending order for a valid BST.",
    },
    {
        "id": "LAB_OS_01",
        "mode": "Lab Exams",
        "topic": "Operating Systems Lab",
        "question_type": "mcq",
        "prompt": "In Banker's Algorithm lab verification, a system is in a safe state if:",
        "code_snippet": None,
        "options": [
            "There exists at least one safe sequence where every process can finish with available + released resources.",
            "All processes have zero allocated resources.",
            "CPU utilization is 100%.",
            "Round-Robin quantum equals burst time.",
        ],
        "correct_answer": "There exists at least one safe sequence where every process can finish with available + released resources.",
        "tolerance": 0.0,
        "explanation": "Banker's Algorithm checks Need[i] <= Work iteratively to confirm a complete safe execution sequence.",
    },
    {
        "id": "LAB_SQL_01",
        "mode": "Lab Exams",
        "topic": "DBMS Lab (SQL)",
        "question_type": "mcq",
        "prompt": "Which SQL clause filters aggregated groups AFTER `GROUP BY` is computed?",
        "code_snippet": "SELECT dept, COUNT(*) FROM students GROUP BY dept _____ COUNT(*) > 5;",
        "options": ["HAVING", "WHERE", "ORDER BY", "DISTINCT"],
        "correct_answer": "HAVING",
        "tolerance": 0.0,
        "explanation": "WHERE filters individual rows before grouping; HAVING filters grouped aggregates after GROUP BY.",
    },
    # --- General (CIE / SEE Core) ---
    {
        "id": "GEN_ALGO_01",
        "mode": "General",
        "topic": "Algorithms & Complexity",
        "question_type": "mcq",
        "prompt": "What is the worst-case time complexity of Binary Search on a sorted array of n elements?",
        "code_snippet": None,
        "options": ["O(log n)", "O(n)", "O(n log n)", "O(1)"],
        "correct_answer": "O(log n)",
        "tolerance": 0.0,
        "explanation": "Each comparison halves the remaining search interval, giving O(log n) worst-case steps.",
    },
    {
        "id": "GEN_CN_01",
        "mode": "General",
        "topic": "Computer Networks",
        "question_type": "numerical",
        "prompt": "How many usable host IPv4 addresses exist in a /26 subnet?",
        "code_snippet": None,
        "options": [],
        "correct_answer": "62",
        "tolerance": 0.0,
        "explanation": "A /26 subnet leaves 32 - 26 = 6 host bits: 2^6 - 2 = 64 - 2 = 62 usable host addresses.",
    },
)


def list_questions(
    mode: Optional[str] = None,
    topic: Optional[str] = None,
    question_type: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Filter curated questions by mode, topic, and question type."""
    results: List[Dict[str, Any]] = []
    for q in QUESTION_BANK:
        if mode and mode != "All" and q["mode"] != mode:
            continue
        if topic and topic != "All" and q["topic"] != topic:
            continue
        if question_type and question_type != "All" and q["question_type"] != question_type:
            continue
        results.append(dict(q))
    return results


def list_topics(mode: Optional[str] = None) -> List[str]:
    """Return sorted unique topics for a quiz mode."""
    qs = list_questions(mode=mode)
    return sorted({q["topic"] for q in qs})


def grade_quiz_submission(
    questions: Sequence[Dict[str, Any]],
    user_answers: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Grade MCQ, Numerical (tolerance-aware), and Code Output Trace responses.
    Returns total score, max_score, accuracy_pct, and per-question explanations.
    """
    breakdown: List[Dict[str, Any]] = []
    score = 0.0
    max_score = float(len(questions))

    for q in questions:
        qid = q["id"]
        qtype = q["question_type"]
        expected = str(q["correct_answer"]).strip()
        raw_user = user_answers.get(qid, "")
        user_str = "" if raw_user is None else str(raw_user).strip()
        is_correct = False

        if user_str != "":
            if qtype == "numerical":
                try:
                    tol = float(q.get("tolerance", 0.01) or 0.01)
                    is_correct = abs(float(user_str) - float(expected)) <= max(tol, 1e-9)
                except ValueError:
                    is_correct = False
            else:
                is_correct = user_str.lower() == expected.lower()

        if is_correct:
            score += 1.0

        breakdown.append(
            {
                "id": qid,
                "topic": q["topic"],
                "question_type": qtype,
                "prompt": q["prompt"],
                "user_answer": user_str,
                "correct_answer": expected,
                "is_correct": is_correct,
                "explanation": q["explanation"],
            }
        )

    accuracy_pct = round((score / max_score) * 100.0, 2) if max_score > 0 else 0.0
    return {
        "score": score,
        "max_score": max_score,
        "accuracy_pct": accuracy_pct,
        "breakdown": breakdown,
    }


def record_quiz_attempt(
    student_id: Optional[str],
    mode: str,
    topic: str,
    score: float,
    max_score: float,
    accuracy_pct: float,
    duration_sec: float = 0.0,
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """Persist a graded quiz attempt in `quiz_attempts`."""
    init_db(db_path)
    sid_clean = str(student_id).strip() if student_id and str(student_id).strip() else None
    mode_clean = str(mode or "General").strip()
    topic_clean = str(topic or "All").strip()

    sql = """
    INSERT INTO quiz_attempts (
        student_id, mode, topic, score, max_score, accuracy_pct, duration_sec
    ) VALUES (?, ?, ?, ?, ?, ?, ?);
    """
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            sql,
            (
                sid_clean,
                mode_clean,
                topic_clean,
                float(score),
                float(max_score),
                float(accuracy_pct),
                max(0.0, float(duration_sec)),
            ),
        )
        return int(cur.lastrowid or 0)


def list_quiz_attempts(
    student_id: Optional[str] = None,
    mode: Optional[str] = None,
    limit: int = 50,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Fetch quiz attempts filtered by `student_id` and optional `mode`."""
    init_db(db_path)
    safe_limit = max(1, min(int(limit or 50), 500))
    conditions: List[str] = []
    params: List[Any] = []

    if student_id and str(student_id).strip():
        conditions.append("student_id = ?")
        params.append(str(student_id).strip())
    if mode and str(mode).strip() and str(mode).strip() != "All":
        conditions.append("mode = ?")
        params.append(str(mode).strip())

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
    SELECT id, student_id, mode, topic, score, max_score, accuracy_pct, duration_sec, submitted_at
    FROM quiz_attempts
    {where_clause}
    ORDER BY id DESC
    LIMIT ?;
    """
    params.append(safe_limit)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        return rows_to_dicts(cur)


def get_quiz_progress_summary(
    student_id: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compute summary metrics (attempts, avg accuracy, GATE/Lab averages) for progress dashboard."""
    attempts = list_quiz_attempts(student_id=student_id, limit=200, db_path=db_path)
    if not attempts:
        return {
            "total_attempts": 0,
            "avg_accuracy_pct": 0.0,
            "avg_duration_sec": 0.0,
            "gate_avg_pct": 0.0,
            "lab_avg_pct": 0.0,
            "by_mode": {},
        }

    total = len(attempts)
    avg_acc = round(sum(float(a["accuracy_pct"]) for a in attempts) / total, 1)
    avg_dur = round(sum(float(a["duration_sec"]) for a in attempts) / total, 1)

    by_mode: Dict[str, Dict[str, Any]] = {}
    for m in QUIZ_MODES:
        m_rows = [a for a in attempts if a["mode"] == m]
        if m_rows:
            by_mode[m] = {
                "attempts": len(m_rows),
                "avg_accuracy_pct": round(sum(float(r["accuracy_pct"]) for r in m_rows) / len(m_rows), 1),
            }

    return {
        "total_attempts": total,
        "avg_accuracy_pct": avg_acc,
        "avg_duration_sec": avg_dur,
        "gate_avg_pct": by_mode.get("GATE Engineering Math", {}).get("avg_accuracy_pct", 0.0),
        "lab_avg_pct": by_mode.get("Lab Exams", {}).get("avg_accuracy_pct", 0.0),
        "by_mode": by_mode,
    }
