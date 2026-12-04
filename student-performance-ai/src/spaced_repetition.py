"""
src/spaced_repetition.py - Mistake Notebook & Leitner Spaced-Repetition Engine.

Tracks missed quiz and Code Lab questions in `mistake_notebook` (`mastery_box` 1-4)
and schedules reviews using spaced intervals:
- Box 1: +1 day
- Box 2: +3 days
- Box 3: +7 days
- Box 4: +14 days
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict, rows_to_dicts
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict, rows_to_dicts

BOX_INTERVAL_DAYS: Dict[int, int] = {
    1: 1,
    2: 3,
    3: 7,
    4: 14,
}


def _norm_user_id(user_id: Optional[str]) -> str:
    return str(user_id or "local_learner").strip().lower() or "local_learner"


def _norm_date_str(d: Optional[Union[str, date]]) -> str:
    if isinstance(d, date):
        return d.isoformat()
    if d and str(d).strip():
        return str(d).strip()[:10]
    return date.today().isoformat()


def _answers_match(attempted: str, expected: str) -> bool:
    return str(attempted or "").strip().lower() == str(expected or "").strip().lower()


def record_mistake(
    user_id: str,
    subject: str,
    topic: str,
    question_text: str,
    user_answer: str,
    correct_answer: str,
    explanation: str = "",
    review_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Record a missed quiz or Code Lab question into `mistake_notebook` at `mastery_box = 1`.
    Defaults `next_review_date` to today so newly missed items are immediately reviewable.
    """
    uid = _norm_user_id(user_id)
    q_clean = str(question_text or "").strip()
    c_clean = str(correct_answer or "").strip()
    if not q_clean or not c_clean:
        raise ValueError("question_text and correct_answer are required.")

    due_str = _norm_date_str(review_date)
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO mistake_notebook (
                user_id, subject, topic, question_text, user_answer,
                correct_answer, explanation, mastery_box, next_review_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?);
            """,
            (
                uid,
                str(subject or "General").strip() or "General",
                str(topic or "").strip(),
                q_clean,
                str(user_answer or "").strip(),
                c_clean,
                str(explanation or "").strip(),
                due_str,
            ),
        )
        row_id = int(cur.lastrowid or 0)
        cur.execute("SELECT * FROM mistake_notebook WHERE id = ? LIMIT 1;", (row_id,))
        return row_to_dict(cur.fetchone(), cursor=cur)


def get_due_mistakes(
    user_id: str,
    as_of_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Return all mistake notebook entries due on or before `as_of_date`."""
    uid = _norm_user_id(user_id)
    cutoff = _norm_date_str(as_of_date)
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT * FROM mistake_notebook
            WHERE user_id = ? AND next_review_date <= ?
            ORDER BY mastery_box ASC, next_review_date ASC, id ASC;
            """,
            (uid, cutoff),
        )
        return rows_to_dicts(cur.fetchall(), cursor=cur)


def list_all_mistakes(
    user_id: str,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Return all mistake notebook entries for `user_id`."""
    uid = _norm_user_id(user_id)
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM mistake_notebook WHERE user_id = ? ORDER BY next_review_date ASC, id DESC;",
            (uid,),
        )
        return rows_to_dicts(cur.fetchall(), cursor=cur)


def review_mistake(
    mistake_id: int,
    user_id: str,
    attempted_answer: str,
    as_of_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Re-attempt a mistake notebook item:
    - Correct answer: promote `mastery_box` (up to 4) and schedule `next_review_date` by `BOX_INTERVAL_DAYS[new_box]`.
    - Incorrect answer: reset `mastery_box = 1` and schedule `next_review_date` to Day 1 (`+1 day`).
    """
    uid = _norm_user_id(user_id)
    anchor = date.fromisoformat(_norm_date_str(as_of_date))
    init_db(db_path)

    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM mistake_notebook WHERE id = ? AND user_id = ? LIMIT 1;",
            (int(mistake_id), uid),
        )
        row = cur.fetchone()
        if row is None:
            raise ValueError(f"Mistake item #{mistake_id} not found for user.")
        item = row_to_dict(row, cursor=cur)

        is_correct = _answers_match(attempted_answer, str(item["correct_answer"]))
        cur_box = int(item.get("mastery_box", 1))
        new_box = min(4, cur_box + 1) if is_correct else 1
        interval_days = BOX_INTERVAL_DAYS[new_box]
        next_due = (anchor + timedelta(days=interval_days)).isoformat()

        cur.execute(
            """
            UPDATE mistake_notebook
            SET mastery_box = ?, next_review_date = ?, user_answer = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ? AND user_id = ?;
            """,
            (new_box, next_due, str(attempted_answer or "").strip(), int(mistake_id), uid),
        )
        cur.execute("SELECT * FROM mistake_notebook WHERE id = ? LIMIT 1;", (int(mistake_id),))
        updated = row_to_dict(cur.fetchone(), cursor=cur)

    if is_correct:
        try:
            from src.gamification import award_xp
            award_xp(uid, "mistake_cleared", description=f"Cleared {item.get('topic') or item.get('subject')}", db_path=db_path)
        except Exception:
            pass

    return {
        "is_correct": is_correct,
        "previous_box": cur_box,
        "new_box": new_box,
        "interval_days": interval_days,
        "next_review_date": next_due,
        "item": updated,
    }
