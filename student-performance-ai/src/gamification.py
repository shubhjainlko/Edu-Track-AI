"""
src/gamification.py - Motivation, XP, Milestone Badges & Weekly Study Wrapped Engine.

Pure-Python module (no Streamlit dependency) tracking learner XP across:
- Completed study blocks (`study_block_complete`: +30 XP)
- Completed Pomodoro / Deep-Work sessions (`pomodoro_complete`: +25 XP)
- High-scoring practice quizzes >= 80% (`quiz_high_score`: +40 XP)
- Cleared Mistake Notebook reviews (`mistake_cleared`: +20 XP)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
    from src.integrations.gemini_client import generate_assistant_reply
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
    from integrations.gemini_client import generate_assistant_reply

XP_REWARDS: Dict[str, int] = {
    "study_block_complete": 30,
    "pomodoro_complete": 25,
    "quiz_high_score": 40,
    "mistake_cleared": 20,
}
XP_PER_LEVEL: int = 150


def _norm_user(user_id: Optional[str]) -> str:
    return str(user_id or "local_learner").strip().lower() or "local_learner"


def _compute_badges(total_xp: int, event_counts: Dict[str, int]) -> List[Dict[str, str]]:
    badges: List[Dict[str, str]] = []
    if total_xp >= 25:
        badges.append({"icon": "🌱", "title": "First Focus", "desc": "Earned your first 25+ XP"})
    if total_xp >= 100:
        badges.append({"icon": "🔥", "title": "Consistency Spark", "desc": "Reached 100+ total XP"})
    if event_counts.get("quiz_high_score", 0) >= 1:
        badges.append({"icon": "🎯", "title": "Quiz Ace", "desc": "Scored >= 80% on a practice quiz"})
    if event_counts.get("mistake_cleared", 0) >= 1:
        badges.append({"icon": "🧠", "title": "Mistake Slayer", "desc": "Cleared a Mistake Notebook review"})
    if total_xp >= 300:
        badges.append({"icon": "🏆", "title": "Deep Work Scholar", "desc": "Crossed 300+ XP milestone"})
    return badges


def get_learner_xp_profile(
    user_id: str,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Compute total XP, current level, progress bar %, and unlocked milestone badges."""
    uid = _norm_user(user_id)
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT event_type, xp_points FROM xp_events WHERE user_id = ?;",
            (uid,),
        )
        rows = rows_to_dicts(cur.fetchall(), cursor=cur)

    total_xp = sum(int(r.get("xp_points", 0)) for r in rows)
    counts: Dict[str, int] = {}
    for r in rows:
        et = str(r.get("event_type") or "")
        counts[et] = counts.get(et, 0) + 1

    level = 1 + (total_xp // XP_PER_LEVEL)
    xp_into_level = total_xp % XP_PER_LEVEL
    level_progress_pct = round((xp_into_level / float(XP_PER_LEVEL)) * 100.0, 1)
    badges = _compute_badges(total_xp, counts)

    return {
        "user_id": uid,
        "total_xp": total_xp,
        "level": level,
        "xp_into_level": xp_into_level,
        "xp_for_next_level": XP_PER_LEVEL,
        "level_progress_pct": level_progress_pct,
        "event_counts": counts,
        "badges": badges,
    }


def award_xp(
    user_id: str,
    event_type: str,
    description: str = "",
    xp_override: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Award XP points for a learner achievement and return the updated XP profile."""
    uid = _norm_user(user_id)
    et = str(event_type or "").strip()
    points = int(xp_override) if xp_override is not None else int(XP_REWARDS.get(et, 15))
    if points <= 0:
        raise ValueError("XP points must be positive.")

    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO xp_events (user_id, event_type, xp_points, description) VALUES (?, ?, ?, ?);",
            (uid, et, points, str(description or "")[:200]),
        )

    prof = get_learner_xp_profile(uid, db_path=db_path)
    prof["last_awarded_xp"] = points
    prof["last_event_type"] = et
    return prof


def build_weekly_study_wrapped(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    habit_summary: Dict[str, Any],
    quiz_attempts: Optional[List[Dict[str, Any]]] = None,
    xp_profile: Optional[Dict[str, Any]] = None,
    client_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """
    Build the Weekly Study Wrapped summary with total hours focused, most-improved subject,
    longest streak, quiz accuracy trend, and a personalized Gemini encouragement takeaway.
    """
    weekly_mins = int(habit_summary.get("weekly_minutes", 0) or 0)
    total_hours_focused = round(weekly_mins / 60.0, 1)
    longest_streak = int(habit_summary.get("longest_streak_days", 0) or 0)

    if subjects:
        top_subj_row = max(
            subjects,
            key=lambda s: (float(s.get("hours_completed", 0.0)), float(s.get("baseline_score", 0.0))),
        )
        most_improved_subject = str(top_subj_row.get("subject_name") or "General")
    else:
        most_improved_subject = "Getting Started"

    attempts = list(quiz_attempts or [])
    if len(attempts) >= 2:
        newest = float(attempts[0].get("pct", 0.0))
        older = sum(float(a.get("pct", 0.0)) for a in attempts[1:]) / (len(attempts) - 1)
        delta = round(newest - older, 1)
        quiz_trend = f"{newest:.1f}% ({delta:+.1f}% vs prior)"
    elif len(attempts) == 1:
        quiz_trend = f"{float(attempts[0].get('pct', 0.0)):.1f}% (first logged quiz)"
    else:
        quiz_trend = "No quizzes logged yet"

    name = str(profile.get("full_name") or "Learner")
    goal = str(profile.get("target_goal") or "Self-Study")
    xp_total = int((xp_profile or {}).get("total_xp", 0))
    level = int((xp_profile or {}).get("level", 1))

    prompt = (
        f"Write a concise, motivating 2-sentence Weekly Study Wrapped takeaway for {name} "
        f"(Level {level}, {xp_total} XP, goal: {goal}). Stats: {total_hours_focused}h focused this week, "
        f"top subject: {most_improved_subject}, longest streak: {longest_streak} day(s), quiz trend: {quiz_trend}."
    )
    ai_res = generate_assistant_reply(
        prompt=prompt,
        system_instruction="You are an encouraging study coach writing a brief 2-sentence Weekly Study Wrapped summary.",
        client_factory=client_factory,
    )
    if ai_res.get("ok") and ai_res.get("text"):
        takeaway = str(ai_res["text"]).strip()
        takeaway_source = "gemini"
    else:
        takeaway = (
            f"Great momentum, {name}! You focused {total_hours_focused:.1f} hrs this week "
            f"(longest streak: {longest_streak} day(s)) with strong progress in {most_improved_subject} — "
            "keep stacking daily wins toward your goal."
        )
        takeaway_source = "fallback"

    return {
        "total_hours_focused": total_hours_focused,
        "most_improved_subject": most_improved_subject,
        "longest_streak_days": longest_streak,
        "quiz_accuracy_trend": quiz_trend,
        "total_xp": xp_total,
        "level": level,
        "takeaway": takeaway,
        "takeaway_source": takeaway_source,
    }
