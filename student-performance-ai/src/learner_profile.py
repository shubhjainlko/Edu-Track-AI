"""
src/learner_profile.py - Individual Learner Profile, Personal Subjects & Adaptive Study Planning Engine.

Provides pure-Python (Streamlit-independent) persistence and planning helpers for a
self-directed learner:
- `learner_profile` CRUD (target exam/goal, deadline, daily study hours, preferred window, pace)
- `personal_subjects` CRUD (baseline confidence/score, target score, priority weight, hours)
- Next-best-action prioritization, deadline countdown, and time-blocked daily study plans
- Proxy feature builder connecting personal subjects to `src/prediction.py` and `src/recommendations.py`
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict, rows_to_dicts
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict, rows_to_dicts

STUDY_WINDOWS = ("Morning", "Afternoon", "Evening", "Night")
LEARNING_PACES = ("Steady", "Balanced", "Intensive")
TARGET_GOALS = (
    "Semester Exams",
    "GATE / Competitive Exam",
    "Coding Interviews & DSA",
    "Self-Study & Skill Mastery",
)
SUBJECT_STATUSES = ("Active", "Mastered", "Paused")

_WINDOW_START_HOUR: Dict[str, int] = {
    "Morning": 7,
    "Afternoon": 14,
    "Evening": 18,
    "Night": 21,
}

_STARTER_SUBJECTS: List[Dict[str, Any]] = [
    {
        "subject_name": "Data Structures & Algorithms",
        "topic_focus": "Trees, Graphs & Dynamic Programming",
        "baseline_score": 64.0,
        "target_score": 88.0,
        "priority_weight": 5,
        "hours_completed": 4.5,
        "status": "Active",
    },
    {
        "subject_name": "Database Management Systems",
        "topic_focus": "SQL Joins, Normalization & Indexing",
        "baseline_score": 72.0,
        "target_score": 85.0,
        "priority_weight": 4,
        "hours_completed": 3.0,
        "status": "Active",
    },
    {
        "subject_name": "Engineering Mathematics",
        "topic_focus": "Linear Algebra & Probability",
        "baseline_score": 58.0,
        "target_score": 82.0,
        "priority_weight": 5,
        "hours_completed": 2.0,
        "status": "Active",
    },
    {
        "subject_name": "Operating Systems",
        "topic_focus": "CPU Scheduling, Deadlocks & Virtual Memory",
        "baseline_score": 76.0,
        "target_score": 86.0,
        "priority_weight": 3,
        "hours_completed": 3.5,
        "status": "Active",
    },
]


def _clean_profile_key(profile_key: Optional[str]) -> str:
    cleaned = str(profile_key or "local_learner").strip().lower()
    return cleaned or "local_learner"


def _default_deadline_str(days_ahead: int = 45) -> str:
    return (date.today() + timedelta(days=days_ahead)).isoformat()


def get_or_create_learner_profile(
    profile_key: str = "local_learner",
    full_name: str = "Self-Directed Learner",
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    seed_starter_subjects: bool = True,
) -> Dict[str, Any]:
    """Fetch an individual learner profile, creating a sensible default if none exists."""
    key = _clean_profile_key(profile_key)
    init_db(db_path)

    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM learner_profile WHERE profile_key = ? LIMIT 1;", (key,))
        row = cur.fetchone()
        if row is not None:
            return row_to_dict(row, cursor=cur)

        default_deadline = _default_deadline_str(45)
        clean_name = str(full_name or "Self-Directed Learner").strip() or "Self-Directed Learner"
        cur.execute(
            """
            INSERT INTO learner_profile (
                profile_key, full_name, target_goal, target_deadline,
                daily_hours, preferred_window, learning_pace, weekly_goal_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                key,
                clean_name,
                TARGET_GOALS[0],
                default_deadline,
                3.0,
                "Evening",
                "Balanced",
                "Complete 2 focused deep-work blocks and 1 timed practice set daily.",
            ),
        )
        cur.execute("SELECT * FROM learner_profile WHERE profile_key = ? LIMIT 1;", (key,))
        created = cur.fetchone()
        profile = row_to_dict(created, cursor=cur)

    if seed_starter_subjects:
        existing = list_personal_subjects(profile_key=key, db_path=db_path, auto_seed=False)
        if not existing:
            for subj in _STARTER_SUBJECTS:
                upsert_personal_subject(
                    profile_key=key,
                    subject_name=subj["subject_name"],
                    topic_focus=subj["topic_focus"],
                    baseline_score=subj["baseline_score"],
                    target_score=subj["target_score"],
                    priority_weight=subj["priority_weight"],
                    hours_completed=subj["hours_completed"],
                    status=subj["status"],
                    db_path=db_path,
                )

    return profile


def upsert_learner_profile(
    profile_key: str,
    full_name: str,
    target_goal: str,
    target_deadline: str,
    daily_hours: float,
    preferred_window: str = "Evening",
    learning_pace: str = "Balanced",
    weekly_goal_note: str = "",
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Validate and save updates to the learner's profile and study goals."""
    key = _clean_profile_key(profile_key)
    name_clean = str(full_name or "").strip()
    if not name_clean:
        raise ValueError("Learner name cannot be empty.")

    goal_clean = str(target_goal or "").strip() or TARGET_GOALS[0]
    deadline_clean = str(target_deadline or "").strip()
    if deadline_clean:
        try:
            date.fromisoformat(deadline_clean[:10])
            deadline_clean = deadline_clean[:10]
        except ValueError as exc:
            raise ValueError("Target deadline must be a valid YYYY-MM-DD date.") from exc

    hours_val = float(daily_hours)
    if not (0.5 <= hours_val <= 16.0):
        raise ValueError("Daily available study hours must be between 0.5 and 16.0.")

    window_clean = str(preferred_window or "Evening").strip()
    if window_clean not in STUDY_WINDOWS:
        raise ValueError(f"preferred_window must be one of {STUDY_WINDOWS}.")

    pace_clean = str(learning_pace or "Balanced").strip()
    if pace_clean not in LEARNING_PACES:
        raise ValueError(f"learning_pace must be one of {LEARNING_PACES}.")

    note_clean = str(weekly_goal_note or "").strip()[:300]

    init_db(db_path)
    sql = """
    INSERT INTO learner_profile (
        profile_key, full_name, target_goal, target_deadline,
        daily_hours, preferred_window, learning_pace, weekly_goal_note
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(profile_key) DO UPDATE SET
        full_name = excluded.full_name,
        target_goal = excluded.target_goal,
        target_deadline = excluded.target_deadline,
        daily_hours = excluded.daily_hours,
        preferred_window = excluded.preferred_window,
        learning_pace = excluded.learning_pace,
        weekly_goal_note = excluded.weekly_goal_note,
        updated_at = CURRENT_TIMESTAMP;
    """
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            sql,
            (key, name_clean, goal_clean, deadline_clean, hours_val, window_clean, pace_clean, note_clean),
        )
        cur.execute("SELECT * FROM learner_profile WHERE profile_key = ? LIMIT 1;", (key,))
        row = cur.fetchone()
        return row_to_dict(row, cursor=cur)


def list_personal_subjects(
    profile_key: str = "local_learner",
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    auto_seed: bool = False,
) -> List[Dict[str, Any]]:
    """Return all personal subjects ordered by priority weight (desc) and baseline score (asc)."""
    key = _clean_profile_key(profile_key)
    init_db(db_path)
    if auto_seed:
        get_or_create_learner_profile(profile_key=key, db_path=db_path, seed_starter_subjects=True)

    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT * FROM personal_subjects
            WHERE profile_key = ?
            ORDER BY priority_weight DESC, baseline_score ASC, subject_name ASC;
            """,
            (key,),
        )
        return rows_to_dicts(cur.fetchall(), cursor=cur)


def upsert_personal_subject(
    profile_key: str,
    subject_name: str,
    topic_focus: str = "",
    baseline_score: float = 65.0,
    target_score: float = 85.0,
    priority_weight: int = 3,
    hours_completed: float = 0.0,
    status: str = "Active",
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Create or update a personal subject with confidence/score, target, and priority weight."""
    key = _clean_profile_key(profile_key)
    subj_clean = str(subject_name or "").strip()
    if not subj_clean:
        raise ValueError("Subject name is required.")

    base_val = float(baseline_score)
    target_val = float(target_score)
    if not (0.0 <= base_val <= 100.0):
        raise ValueError("Baseline score must be between 0 and 100.")
    if not (0.0 <= target_val <= 100.0):
        raise ValueError("Target score must be between 0 and 100.")

    prio_val = int(priority_weight)
    if not (1 <= prio_val <= 5):
        raise ValueError("Priority weight must be between 1 and 5.")

    hrs_val = max(0.0, float(hours_completed))
    status_clean = str(status or "Active").strip()
    if status_clean not in SUBJECT_STATUSES:
        raise ValueError(f"Subject status must be one of {SUBJECT_STATUSES}.")

    init_db(db_path)
    sql = """
    INSERT INTO personal_subjects (
        profile_key, subject_name, topic_focus, baseline_score,
        target_score, priority_weight, hours_completed, status
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(profile_key, subject_name) DO UPDATE SET
        topic_focus = excluded.topic_focus,
        baseline_score = excluded.baseline_score,
        target_score = excluded.target_score,
        priority_weight = excluded.priority_weight,
        hours_completed = excluded.hours_completed,
        status = excluded.status,
        updated_at = CURRENT_TIMESTAMP;
    """
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            sql,
            (
                key,
                subj_clean,
                str(topic_focus or "").strip(),
                round(base_val, 1),
                round(target_val, 1),
                prio_val,
                round(hrs_val, 2),
                status_clean,
            ),
        )
        cur.execute(
            "SELECT * FROM personal_subjects WHERE profile_key = ? AND subject_name = ? LIMIT 1;",
            (key, subj_clean),
        )
        return row_to_dict(cur.fetchone(), cursor=cur)


def delete_personal_subject(
    profile_key: str,
    subject_name: str,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> bool:
    """Remove a personal subject from the learner's workspace."""
    key = _clean_profile_key(profile_key)
    subj_clean = str(subject_name or "").strip()
    if not subj_clean:
        return False
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM personal_subjects WHERE profile_key = ? AND subject_name = ?;",
            (key, subj_clean),
        )
        return (cur.rowcount or 0) > 0


def days_until_deadline(target_deadline: Optional[str], today: Optional[date] = None) -> Optional[int]:
    """Compute remaining calendar days until `target_deadline` (None if unset/invalid)."""
    if not target_deadline or not str(target_deadline).strip():
        return None
    try:
        dl = date.fromisoformat(str(target_deadline).strip()[:10])
    except ValueError:
        return None
    ref = today or date.today()
    return (dl - ref).days


def build_personal_student_proxy(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Convert an individual learner's profile + personal subjects into the feature dictionary
    consumed by `src/prediction.py` (`predict_student_profile`, `explain_risk_prediction`)
    and `src/recommendations.py`.
    """
    active = [s for s in subjects if str(s.get("status", "Active")) != "Paused"] or list(subjects)
    avg_base = (
        sum(float(s.get("baseline_score", 65.0)) for s in active) / len(active)
        if active
        else 65.0
    )
    avg_target = (
        sum(float(s.get("target_score", 85.0)) for s in active) / len(active)
        if active
        else 85.0
    )
    total_hours_logged = sum(float(s.get("hours_completed", 0.0)) for s in active)
    daily_hours = float(profile.get("daily_hours", 3.0) or 3.0)
    weekly_hours = round(daily_hours * 7.0, 1)

    # Map personal study consistency & baseline mastery onto ML pipeline features cleanly
    consistency_proxy = min(98.0, max(55.0, 62.0 + daily_hours * 6.0 + min(total_hours_logged, 20.0) * 0.5))
    pace = str(profile.get("learning_pace", "Balanced"))
    practice_factor = 1.08 if pace == "Intensive" else (0.95 if pace == "Steady" else 1.0)

    return {
        "student_id": str(profile.get("profile_key", "local_learner")).upper(),
        "full_name": str(profile.get("full_name", "Self-Directed Learner")),
        "department": str(profile.get("target_goal", "Self-Study")),
        "semester": 1,
        "attendance_pct": round(consistency_proxy, 1),
        "study_hours_per_week": weekly_hours,
        "assignment_avg": round(min(100.0, avg_base * 1.02 * practice_factor), 1),
        "quiz_avg": round(min(100.0, avg_base), 1),
        "midterm_score": round(min(100.0, avg_base * 0.98), 1),
        "internal_marks": round(min(50.0, (avg_base / 100.0) * 45.0), 1),
        "previous_gpa": round(min(10.0, max(4.0, (avg_base / 10.0))), 2),
        "lms_logins_per_week": int(min(35, max(3, round(daily_hours * 4)))),
        "backlog_count": sum(1 for s in active if float(s.get("baseline_score", 65.0)) < 50.0),
        "target_avg_score": round(avg_target, 1),
        "subjects": active,
    }


def compute_next_best_action(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Rank active personal subjects by weighted gap `(target - baseline) * priority_weight`
    and return the #1 next-best-action recommendation + daily hour allocations.
    """
    active = [s for s in subjects if str(s.get("status", "Active")) == "Active"]
    if not active:
        active = list(subjects)

    days_left = days_until_deadline(profile.get("target_deadline"))
    daily_hours = float(profile.get("daily_hours", 3.0) or 3.0)

    if not active:
        return {
            "top_subject": None,
            "action_title": "Add your first study subject",
            "action_reason": "Configure at least one subject in My Study Profile & Goals to unlock daily scheduling.",
            "suggested_minutes": int(round(daily_hours * 60)),
            "days_remaining": days_left,
            "allocations": [],
        }

    scored: List[Dict[str, Any]] = []
    for s in active:
        base = float(s.get("baseline_score", 65.0))
        target = float(s.get("target_score", 85.0))
        prio = int(s.get("priority_weight", 3))
        gap = max(2.0, target - base)
        urgency_mult = 1.25 if (days_left is not None and days_left <= 14) else 1.0
        need_score = round(gap * prio * urgency_mult, 2)
        scored.append(
            {
                "subject_name": s["subject_name"],
                "topic_focus": s.get("topic_focus") or "Core Concepts",
                "baseline_score": base,
                "target_score": target,
                "gap": round(max(0.0, target - base), 1),
                "priority_weight": prio,
                "need_score": need_score,
            }
        )

    scored.sort(key=lambda x: (-x["need_score"], x["baseline_score"]))
    total_need = sum(x["need_score"] for x in scored) or 1.0
    total_minutes = int(round(daily_hours * 60))

    allocations: List[Dict[str, Any]] = []
    for item in scored:
        mins = max(25, int(round((item["need_score"] / total_need) * total_minutes)))
        allocations.append({**item, "allocated_minutes": mins})

    top = allocations[0]
    deadline_note = (
        f" with {days_left} day(s) left before your target deadline"
        if days_left is not None and days_left >= 0
        else ""
    )
    return {
        "top_subject": top["subject_name"],
        "top_topic": top["topic_focus"],
        "action_title": f"Focus {top['allocated_minutes']} mins on {top['subject_name']} ({top['topic_focus']})",
        "action_reason": (
            f"Largest weighted gap: currently at {top['baseline_score']:.0f}% vs {top['target_score']:.0f}% target "
            f"(Priority {top['priority_weight']}/5){deadline_note}."
        ),
        "suggested_minutes": top["allocated_minutes"],
        "days_remaining": days_left,
        "allocations": allocations,
    }


def generate_personal_daily_plan(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Build a time-blocked daily study schedule aligned to the learner's preferred study window
    (`Morning`, `Afternoon`, `Evening`, `Night`) and daily hour budget.
    """
    nba = compute_next_best_action(profile, subjects)
    allocations = nba.get("allocations", [])
    if not allocations:
        return []

    window = str(profile.get("preferred_window", "Evening"))
    start_hour = _WINDOW_START_HOUR.get(window, 18)
    pace = str(profile.get("learning_pace", "Balanced"))
    block_cap = 90 if pace == "Intensive" else (50 if pace == "Steady" else 60)

    cursor_dt = datetime.combine(date.today(), datetime.min.time()).replace(hour=start_hour, minute=0)
    plan: List[Dict[str, Any]] = []

    for idx, alloc in enumerate(allocations[:4], start=1):
        duration = min(block_cap, max(30, int(alloc["allocated_minutes"])))
        end_dt = cursor_dt + timedelta(minutes=duration)
        mode = "Deep Concept + Problem Solving" if idx == 1 else ("Timed Practice & Recall" if idx == 2 else "Active Revision")
        plan.append(
            {
                "slot_id": f"slot_{idx}",
                "time_range": f"{cursor_dt.strftime('%I:%M %p')} – {end_dt.strftime('%I:%M %p')}",
                "subject": alloc["subject_name"],
                "topic_focus": alloc["topic_focus"],
                "duration_mins": duration,
                "mode": mode,
                "priority_weight": alloc["priority_weight"],
            }
        )
        # 10-minute recovery break between study blocks
        cursor_dt = end_dt + timedelta(minutes=10)

    return plan
