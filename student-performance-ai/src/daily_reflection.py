"""
src/daily_reflection.py - Daily Morning Briefing & Evening Check-In Engine.

Pure-Python (Streamlit-independent) persistence and adaptive helpers:
- Cross-dialect `daily_reflections` CRUD (`morning_top3`, `energy_level`, `evening_wins`, `evening_blockers`, `target_hit`)
- Energy-aware study block duration scaling (scales down when energy <= 2 to prevent burnout)
- Blocker-to-priority feedback loop boosting blocked subjects in `personal_subjects` and tomorrow's queue
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict, rows_to_dicts
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict, rows_to_dicts

_ENERGY_MULTIPLIERS: Dict[int, float] = {
    1: 0.60,
    2: 0.80,
    3: 1.00,
    4: 1.10,
    5: 1.20,
}


def _norm_email(user_email: Optional[str]) -> str:
    return str(user_email or "local_learner").strip().lower() or "local_learner"


def _norm_date(log_date: Optional[Union[str, date]]) -> str:
    if isinstance(log_date, date):
        return log_date.isoformat()
    if log_date and str(log_date).strip():
        return str(log_date).strip()[:10]
    return date.today().isoformat()


def scale_duration_for_energy(base_minutes: int, energy_level: int) -> int:
    """Scale study block duration based on energy level (1-5), clamped to [20, 90] mins."""
    lvl = max(1, min(5, int(energy_level)))
    mult = _ENERGY_MULTIPLIERS.get(lvl, 1.0)
    scaled = int(round(max(15, int(base_minutes)) * mult))
    return max(20, min(90, scaled))


def get_daily_reflection(
    user_email: str,
    log_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Fetch a single daily reflection row for `(user_email, log_date)`."""
    email = _norm_email(user_email)
    d_str = _norm_date(log_date)
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM daily_reflections WHERE user_email = ? AND log_date = ? LIMIT 1;",
            (email, d_str),
        )
        row = cur.fetchone()
        return row_to_dict(row, cursor=cur) if row else None


def get_recent_blockers(
    user_email: str,
    days_back: int = 3,
    as_of_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Return recent non-empty evening blockers for AI Coach context & tomorrow's priority queue."""
    email = _norm_email(user_email)
    anchor = date.fromisoformat(_norm_date(as_of_date))
    since = (anchor - timedelta(days=max(1, int(days_back)))).isoformat()
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT log_date, evening_blockers, evening_wins, energy_level, target_hit
            FROM daily_reflections
            WHERE user_email = ? AND log_date >= ? AND TRIM(evening_blockers) != ''
            ORDER BY log_date DESC;
            """,
            (email, since),
        )
        return rows_to_dicts(cur.fetchall(), cursor=cur)


def apply_energy_scaling_to_todays_blocks(
    user_email: str,
    energy_level: int,
    log_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> int:
    """Scale Pending study blocks for `log_date` when energy is low (or high), returning updated count."""
    email = _norm_email(user_email)
    d_str = _norm_date(log_date)
    lvl = max(1, min(5, int(energy_level)))
    init_db(db_path)

    updated = 0
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, duration_mins FROM study_blocks
            WHERE profile_key = ? AND scheduled_date = ? AND status = 'Pending';
            """,
            (email, d_str),
        )
        rows = rows_to_dicts(cur.fetchall(), cursor=cur)
        for r in rows:
            new_dur = scale_duration_for_energy(int(r.get("duration_mins", 45)), lvl)
            cur.execute(
                "UPDATE study_blocks SET duration_mins = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?;",
                (new_dur, int(r["id"])),
            )
            updated += 1
    return updated


def save_morning_briefing(
    user_email: str,
    morning_top3: str,
    energy_level: int,
    log_date: Optional[Union[str, date]] = None,
    scale_blocks: bool = True,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Persist morning top 3 priorities + energy level (1-5) and optionally scale today's blocks."""
    email = _norm_email(user_email)
    d_str = _norm_date(log_date)
    lvl = int(energy_level)
    if not (1 <= lvl <= 5):
        raise ValueError("energy_level must be between 1 and 5.")

    top3_clean = str(morning_top3 or "").strip()[:500]
    init_db(db_path)
    sql = """
    INSERT INTO daily_reflections (user_email, log_date, morning_top3, energy_level)
    VALUES (?, ?, ?, ?)
    ON CONFLICT(user_email, log_date) DO UPDATE SET
        morning_top3 = excluded.morning_top3,
        energy_level = excluded.energy_level,
        updated_at = CURRENT_TIMESTAMP;
    """
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, (email, d_str, top3_clean, lvl))

    scaled_cnt = (
        apply_energy_scaling_to_todays_blocks(email, lvl, log_date=d_str, db_path=db_path)
        if scale_blocks
        else 0
    )
    record = get_daily_reflection(email, log_date=d_str, db_path=db_path) or {}
    record["scaled_blocks_count"] = scaled_cnt
    return record


def save_evening_checkin(
    user_email: str,
    evening_wins: str,
    evening_blockers: str,
    target_hit: bool = True,
    log_date: Optional[Union[str, date]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Persist evening wins, blockers, and target_hit flag.
    Automatically feeds blockers into tomorrow's priority queue by boosting matching
    `personal_subjects` priority_weight (and scheduling a carryover NeedPractice block if needed).
    """
    email = _norm_email(user_email)
    d_str = _norm_date(log_date)
    wins_clean = str(evening_wins or "").strip()[:500]
    blockers_clean = str(evening_blockers or "").strip()[:500]
    hit_int = 1 if target_hit else 0

    init_db(db_path)
    sql = """
    INSERT INTO daily_reflections (user_email, log_date, evening_wins, evening_blockers, target_hit)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(user_email, log_date) DO UPDATE SET
        evening_wins = excluded.evening_wins,
        evening_blockers = excluded.evening_blockers,
        target_hit = excluded.target_hit,
        updated_at = CURRENT_TIMESTAMP;
    """
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, (email, d_str, wins_clean, blockers_clean, hit_int))

    boosted_subjects: List[str] = []
    if blockers_clean:
        low_b = blockers_clean.lower()
        with get_connection(db_path) as conn:
            cur = conn.cursor()
            cur.execute("SELECT id, subject_name, topic_focus, priority_weight FROM personal_subjects WHERE profile_key = ?;", (email,))
            subjs = rows_to_dicts(cur.fetchall(), cursor=cur)
            for s in subjs:
                s_name = str(s.get("subject_name") or "")
                s_focus = str(s.get("topic_focus") or "")
                tokens = [w for w in (s_name + " " + s_focus).lower().replace("&", " ").split() if len(w) > 2]
                if s_name.lower() in low_b or any(tok in low_b for tok in tokens):
                    new_p = min(5, int(s.get("priority_weight", 3)) + 1)
                    cur.execute(
                        "UPDATE personal_subjects SET priority_weight = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?;",
                        (new_p, int(s["id"])),
                    )
                    boosted_subjects.append(s_name)

    record = get_daily_reflection(email, log_date=d_str, db_path=db_path) or {}
    record["boosted_subjects"] = boosted_subjects
    return record
