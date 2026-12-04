"""
src/study_planner.py - Dynamic Priority & Spaced-Revision Study Scheduler.

Pure-Python adaptive planning engine for an individual learner:
- Generates Today's Time-Blocked Study Plan (`Deep Work`, `Active Recall / Quiz`, `Spaced Review`)
- Generates a 7-day Weekly Adaptive Roadmap shifting extra hours toward weak/urgent topics
- Supports one-click block actions (`complete`, `reschedule`, `need_practice`) with feedback loops
- Provides bounded What-If Study Simulator calculations
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict, rows_to_dicts
    from src.learner_profile import days_until_deadline
    from src.study_habits import log_study_checkin
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict, rows_to_dicts
    from learner_profile import days_until_deadline
    from study_habits import log_study_checkin

_WINDOW_START_HOUR: Dict[str, int] = {
    "Morning": 7,
    "Afternoon": 14,
    "Evening": 18,
    "Night": 21,
}


def _score_subjects_by_urgency(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    boost_map: Optional[Dict[str, int]] = None,
    quiz_accuracy_by_topic: Optional[Dict[str, float]] = None,
    ref_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """Rank active subjects by weighted gap, deadline urgency, quiz accuracy, and practice boosts."""
    active = [s for s in subjects if str(s.get("status", "Active")) == "Active"]
    if not active:
        active = list(subjects)

    days_left = days_until_deadline(profile.get("target_deadline"), today=ref_date)
    urgency_mult = 1.35 if (days_left is not None and days_left <= 14) else (1.15 if days_left is not None and days_left <= 30 else 1.0)
    boosts = boost_map or {}
    quiz_map = quiz_accuracy_by_topic or {}

    ranked: List[Dict[str, Any]] = []
    for s in active:
        name = str(s.get("subject_name") or "").strip()
        if not name:
            continue
        base = float(s.get("baseline_score", 65.0))
        target = float(s.get("target_score", 85.0))
        prio = int(s.get("priority_weight", 3))
        boost = int(boosts.get(name, 0))
        quiz_acc = quiz_map.get(name)
        effective_base = (base * 0.7 + float(quiz_acc) * 0.3) if quiz_acc is not None else base
        gap = max(2.0, target - effective_base)
        need_score = round(gap * (prio + boost * 1.5) * urgency_mult, 2)
        ranked.append(
            {
                "subject_name": name,
                "topic_focus": str(s.get("topic_focus") or "Core Concepts"),
                "baseline_score": round(base, 1),
                "target_score": round(target, 1),
                "effective_score": round(effective_base, 1),
                "gap": round(max(0.0, target - effective_base), 1),
                "priority_weight": prio,
                "practice_boost": boost,
                "need_score": need_score,
            }
        )

    ranked.sort(key=lambda x: (-x["need_score"], x["effective_score"], x["subject_name"]))
    return ranked


def _get_need_practice_boosts(
    profile_key: str,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, int]:
    """Count recent NeedPractice flags per subject to increase future study allocation."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT subject_name, COUNT(*) AS cnt
            FROM study_blocks
            WHERE profile_key = ? AND (status = 'NeedPractice' OR priority_boost > 0)
            GROUP BY subject_name;
            """,
            (profile_key,),
        )
        rows = rows_to_dicts(cur.fetchall(), cursor=cur)
    return {str(r["subject_name"]): int(r["cnt"]) for r in rows}


def build_todays_study_blocks(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    scheduled_date: Optional[Union[str, date]] = None,
    quiz_accuracy_by_topic: Optional[Dict[str, float]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    force_regenerate: bool = False,
) -> List[Dict[str, Any]]:
    """
    Return (or generate & persist) Today's Time-Blocked Study Plan in `study_blocks`.
    Combines Deep Work (weakest/urgent), Active Recall / Quiz, and Spaced Review slots.
    """
    profile_key = str(profile.get("profile_key") or "local_learner").strip().lower()
    target_date = (
        scheduled_date.isoformat()
        if isinstance(scheduled_date, date)
        else (str(scheduled_date).strip()[:10] if scheduled_date else date.today().isoformat())
    )
    init_db(db_path)

    if not force_regenerate:
        with get_connection(db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT * FROM study_blocks
                WHERE profile_key = ? AND scheduled_date = ?
                ORDER BY id ASC;
                """,
                (profile_key, target_date),
            )
            existing = rows_to_dicts(cur.fetchall(), cursor=cur)
        if existing:
            return existing

    boosts = _get_need_practice_boosts(profile_key, db_path=db_path)
    ranked = _score_subjects_by_urgency(
        profile,
        subjects,
        boost_map=boosts,
        quiz_accuracy_by_topic=quiz_accuracy_by_topic,
        ref_date=date.fromisoformat(target_date),
    )
    if not ranked:
        return []

    daily_hours = max(0.5, float(profile.get("daily_hours", 3.0) or 3.0))
    total_mins = int(round(daily_hours * 60))
    total_need = sum(r["need_score"] for r in ranked) or 1.0

    window = str(profile.get("preferred_window", "Evening"))
    start_hour = _WINDOW_START_HOUR.get(window, 18)
    cursor_dt = datetime.combine(date.fromisoformat(target_date), datetime.min.time()).replace(hour=start_hour, minute=0)

    # Create up to 4 blocks: Deep Work for top need, Active Recall for #2, Spaced Review for #3/#1
    block_specs: List[Dict[str, Any]] = []
    block_types = ("Deep Work", "Active Recall / Quiz", "Spaced Review", "Deep Work")
    selected = ranked[:3]
    if len(ranked) >= 1 and total_mins >= 150:
        selected = ranked[: min(4, len(ranked))]

    allocated_sum = 0
    for idx, item in enumerate(selected):
        share = max(25, int(round((item["need_score"] / total_need) * total_mins)))
        duration = min(90, share)
        if idx == len(selected) - 1 and allocated_sum + duration < total_mins:
            duration = min(90, max(25, total_mins - allocated_sum))
        allocated_sum += duration
        end_dt = cursor_dt + timedelta(minutes=duration)
        b_type = block_types[idx % len(block_types)]
        block_specs.append(
            {
                "profile_key": profile_key,
                "scheduled_date": target_date,
                "time_range": f"{cursor_dt.strftime('%I:%M %p')} – {end_dt.strftime('%I:%M %p')}",
                "subject_name": item["subject_name"],
                "topic_focus": item["topic_focus"],
                "block_type": b_type,
                "duration_mins": duration,
                "priority_boost": int(item["practice_boost"]),
                "status": "Pending",
            }
        )
        cursor_dt = end_dt + timedelta(minutes=10)

    # Automatically insert a 15-Min Mistake Review block when due items exist
    try:
        try:
            from src.spaced_repetition import get_due_mistakes
        except ImportError:
            from spaced_repetition import get_due_mistakes
        due_mistakes = get_due_mistakes(profile_key, as_of_date=target_date, db_path=db_path)
    except Exception:
        due_mistakes = []

    if due_mistakes:
        end_rev = cursor_dt + timedelta(minutes=15)
        first_topic = str(due_mistakes[0].get("topic") or due_mistakes[0].get("subject") or "Missed Questions")
        block_specs.insert(
            0,
            {
                "profile_key": profile_key,
                "scheduled_date": target_date,
                "time_range": f"{cursor_dt.strftime('%I:%M %p')} – {end_rev.strftime('%I:%M %p')}",
                "subject_name": "15-Min Mistake Review",
                "topic_focus": f"{len(due_mistakes)} due item(s) — {first_topic}",
                "block_type": "Spaced Review",
                "duration_mins": 15,
                "priority_boost": 1,
                "status": "Pending",
            },
        )

    with get_connection(db_path) as conn:
        cur = conn.cursor()
        if force_regenerate:
            cur.execute(
                "DELETE FROM study_blocks WHERE profile_key = ? AND scheduled_date = ? AND status = 'Pending';",
                (profile_key, target_date),
            )
        for spec in block_specs:
            cur.execute(
                """
                INSERT INTO study_blocks (
                    profile_key, scheduled_date, time_range, subject_name, topic_focus,
                    block_type, duration_mins, priority_boost, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    spec["profile_key"],
                    spec["scheduled_date"],
                    spec["time_range"],
                    spec["subject_name"],
                    spec["topic_focus"],
                    spec["block_type"],
                    spec["duration_mins"],
                    spec["priority_boost"],
                    spec["status"],
                ),
            )
        cur.execute(
            "SELECT * FROM study_blocks WHERE profile_key = ? AND scheduled_date = ? ORDER BY id ASC;",
            (profile_key, target_date),
        )
        return rows_to_dicts(cur.fetchall(), cursor=cur)


def apply_study_block_action(
    block_id: int,
    action: str,
    profile_key: str = "local_learner",
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Apply a one-click action on a scheduled study block:
    - 'complete': mark Completed, log study check-in to `study_checkins`, increment subject hours_completed
    - 'reschedule': shift scheduled_date by +1 day and mark status 'Rescheduled'
    - 'need_practice': mark 'NeedPractice', increment priority_boost, and boost subject priority_weight (up to 5)
    """
    act = str(action or "").strip().lower()
    if act not in ("complete", "reschedule", "need_practice"):
        raise ValueError(f"Unsupported block action '{action}'.")

    key = str(profile_key or "local_learner").strip().lower()
    init_db(db_path)

    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM study_blocks WHERE id = ? AND profile_key = ? LIMIT 1;",
            (int(block_id), key),
        )
        row = cur.fetchone()
        if row is None:
            raise ValueError(f"Study block #{block_id} not found.")
        blk = row_to_dict(row, cursor=cur)

        if act == "complete":
            cur.execute(
                "UPDATE study_blocks SET status = 'Completed', updated_at = CURRENT_TIMESTAMP WHERE id = ?;",
                (int(block_id),),
            )
            hours_delta = round(float(blk.get("duration_mins", 45)) / 60.0, 2)
            cur.execute(
                """
                UPDATE personal_subjects
                SET hours_completed = hours_completed + ?, updated_at = CURRENT_TIMESTAMP
                WHERE profile_key = ? AND subject_name = ?;
                """,
                (hours_delta, key, blk["subject_name"]),
            )
        elif act == "reschedule":
            cur_date = date.fromisoformat(str(blk["scheduled_date"])[:10])
            next_day = (cur_date + timedelta(days=1)).isoformat()
            cur.execute(
                """
                UPDATE study_blocks
                SET scheduled_date = ?, status = 'Rescheduled', updated_at = CURRENT_TIMESTAMP
                WHERE id = ?;
                """,
                (next_day, int(block_id)),
            )
        else:  # need_practice
            cur.execute(
                """
                UPDATE study_blocks
                SET status = 'NeedPractice', priority_boost = priority_boost + 1, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?;
                """,
                (int(block_id),),
            )
            cur.execute(
                """
                UPDATE personal_subjects
                SET priority_weight = CASE WHEN priority_weight < 5 THEN priority_weight + 1 ELSE 5 END,
                    updated_at = CURRENT_TIMESTAMP
                WHERE profile_key = ? AND subject_name = ?;
                """,
                (key, blk["subject_name"]),
            )

        cur.execute("SELECT * FROM study_blocks WHERE id = ? LIMIT 1;", (int(block_id),))
        updated_blk = row_to_dict(cur.fetchone(), cursor=cur)

    if act == "complete":
        log_study_checkin(
            student_id=key.upper(),
            topic=f"{blk['subject_name']}: {blk.get('topic_focus') or blk['block_type']}",
            minutes_studied=int(blk.get("duration_mins", 45)),
            completed_target=True,
            checkin_date=str(blk["scheduled_date"])[:10],
            notes=f"Completed {blk['block_type']} block",
            db_path=db_path,
        )
        try:
            from src.gamification import award_xp
            award_xp(key, "study_block_complete", description=f"Completed {blk['subject_name']}", db_path=db_path)
        except Exception:
            pass

    return updated_blk


def generate_weekly_adaptive_roadmap(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    start_date: Optional[date] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """
    Generate a 7-day Weekly Adaptive Roadmap shifting extra hours toward weak topics,
    `NeedPractice` boosts, and approaching deadlines, including spaced-repetition checkpoints.
    """
    profile_key = str(profile.get("profile_key") or "local_learner").strip().lower()
    boosts = _get_need_practice_boosts(profile_key, db_path=db_path) if db_path is not None else {}
    anchor = start_date or date.today()
    ranked = _score_subjects_by_urgency(profile, subjects, boost_map=boosts, ref_date=anchor)
    if not ranked:
        return []

    daily_hours = max(0.5, float(profile.get("daily_hours", 3.0) or 3.0))
    weekly_hours = round(daily_hours * 7.0, 1)
    total_need = sum(r["need_score"] for r in ranked) or 1.0

    # Allocate weekly hours proportionally to need_score
    subject_hours: List[Dict[str, Any]] = []
    for r in ranked:
        hrs = round(max(0.5, (r["need_score"] / total_need) * weekly_hours), 1)
        subject_hours.append({**r, "weekly_hours": hrs})

    roadmap: List[Dict[str, Any]] = []
    n_subj = len(subject_hours)
    for offset in range(7):
        day_dt = anchor + timedelta(days=offset)
        primary = subject_hours[offset % min(n_subj, 2)]
        secondary = subject_hours[(offset + 1) % n_subj]
        focus_mode = (
            "Mock & Spaced Review (+3/+7)"
            if offset in (2, 5, 6)
            else ("Deep Work + Active Recall" if primary["gap"] >= 15.0 else "Concept Consolidation")
        )
        roadmap.append(
            {
                "date": day_dt.isoformat(),
                "day": day_dt.strftime("%a"),
                "primary_subject": primary["subject_name"],
                "secondary_subject": secondary["subject_name"],
                "planned_hours": daily_hours,
                "focus_mode": focus_mode,
                "allocated_weekly_share_hrs": primary["weekly_hours"],
            }
        )

    return roadmap


def simulate_personal_study_what_if(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    daily_hours: float,
    practice_sessions_per_week: int,
    weak_topic_focus_pct: float,
    quiz_accuracy_pct: Optional[float] = None,
    streak_days: int = 0,
) -> Dict[str, Any]:
    """
    Bounded [0.0, 100.0] What-If Study Simulator predicting projected readiness/score gains
    and updated weekly targets from daily hours, practice frequency, and weak-topic focus.
    """
    active = [s for s in subjects if str(s.get("status", "Active")) != "Paused"] or list(subjects)
    baseline_avg = (
        sum(float(s.get("baseline_score", 65.0)) for s in active) / len(active)
        if active
        else 65.0
    )
    baseline_avg = max(0.0, min(100.0, baseline_avg))

    hrs = max(0.5, min(14.0, float(daily_hours)))
    practice = max(0, min(21, int(practice_sessions_per_week)))
    weak_focus = max(0.0, min(100.0, float(weak_topic_focus_pct)))
    streak_bonus = min(6.0, max(0, int(streak_days)) * 0.6)
    quiz_component = float(quiz_accuracy_pct) if quiz_accuracy_pct is not None else baseline_avg

    # Bounded readiness gain formula
    study_gain = min(14.0, max(-4.0, (hrs - 2.0) * 2.2))
    practice_gain = min(8.0, practice * 0.9)
    focus_gain = min(6.0, (weak_focus / 100.0) * 6.0)

    blended_base = baseline_avg * 0.8 + max(0.0, min(100.0, quiz_component)) * 0.2
    projected = max(0.0, min(100.0, round(blended_base + study_gain + practice_gain + focus_gain + streak_bonus, 1)))
    delta = round(projected - baseline_avg, 1)

    if projected >= 78.0:
        standing = "Low Risk"
    elif projected >= 60.0:
        standing = "Medium Risk"
    else:
        standing = "High Risk"

    weekly_hours = round(hrs * 7.0, 1)
    weak_hrs = round(weekly_hours * (weak_focus / 100.0), 1)

    return {
        "baseline_score": round(baseline_avg, 1),
        "projected_score": projected,
        "score_delta": delta,
        "projected_standing": standing,
        "weekly_study_hours": weekly_hours,
        "weak_topic_hours": weak_hrs,
        "practice_sessions_per_week": practice,
        "updated_target_note": (
            f"Dedicate {weak_hrs:.1f} hrs/week ({weak_focus:.0f}%) to weak subjects and complete "
            f"{practice} active-recall quiz sessions/week to target {projected:.1f}% readiness."
        ),
    }


def record_quiz_feedback_to_subjects(
    profile_key: str,
    topic: str,
    score_pct: float,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    weak_threshold: float = 65.0,
) -> Optional[Dict[str, Any]]:
    """
    Connect quiz outcomes to `personal_subjects`:
    - Matches the closest personal subject by topic/subject name (or creates a focused entry if none matches).
    - Blends the quiz score into `baseline_score` and, when `score_pct < weak_threshold`,
      automatically boosts `priority_weight` (up to 5) so the planner allocates extra study time.
    """
    key = str(profile_key or "local_learner").strip().lower()
    topic_clean = str(topic or "").strip()
    if not topic_clean:
        return None

    score_val = max(0.0, min(100.0, float(score_pct)))
    if score_val >= 80.0:
        try:
            from src.gamification import award_xp
            award_xp(key, "quiz_high_score", description=f"Scored {score_val:.0f}% on {topic_clean}", db_path=db_path)
        except Exception:
            pass
    init_db(db_path)

    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM personal_subjects WHERE profile_key = ?;", (key,))
        subjects = rows_to_dicts(cur.fetchall(), cursor=cur)

        low_topic = topic_clean.lower()
        matched: Optional[Dict[str, Any]] = None
        for s in subjects:
            s_name = str(s.get("subject_name", "")).lower()
            s_focus = str(s.get("topic_focus", "")).lower()
            if low_topic in s_name or s_name in low_topic or low_topic in s_focus:
                matched = s
                break
        if matched is None and subjects:
            # Match by any shared keyword (>2 chars)
            words = [w for w in low_topic.replace("&", " ").split() if len(w) > 2]
            for s in subjects:
                blob = f"{s.get('subject_name', '')} {s.get('topic_focus', '')}".lower()
                if any(w in blob for w in words):
                    matched = s
                    break

        if matched is None:
            new_prio = 5 if score_val < weak_threshold else 3
            cur.execute(
                """
                INSERT INTO personal_subjects (
                    profile_key, subject_name, topic_focus, baseline_score,
                    target_score, priority_weight, hours_completed, status
                ) VALUES (?, ?, ?, ?, 85.0, ?, 0.0, 'Active');
                """,
                (key, topic_clean, topic_clean, round(score_val, 1), new_prio),
            )
            cur.execute(
                "SELECT * FROM personal_subjects WHERE profile_key = ? AND subject_name = ? LIMIT 1;",
                (key, topic_clean),
            )
            return {
                "subject": row_to_dict(cur.fetchone(), cursor=cur),
                "flagged_weak": score_val < weak_threshold,
            }

        blended = round((float(matched["baseline_score"]) * 0.65) + (score_val * 0.35), 1)
        cur_prio = int(matched.get("priority_weight", 3))
        new_prio = min(5, cur_prio + 1) if score_val < weak_threshold else cur_prio
        cur.execute(
            """
            UPDATE personal_subjects
            SET baseline_score = ?, priority_weight = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?;
            """,
            (blended, new_prio, int(matched["id"])),
        )
        cur.execute("SELECT * FROM personal_subjects WHERE id = ? LIMIT 1;", (int(matched["id"]),))
        return {
            "subject": row_to_dict(cur.fetchone(), cursor=cur),
            "flagged_weak": score_val < weak_threshold,
        }


def build_personal_study_plan_csv(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    todays_blocks: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build a formula-injection-safe CSV export of the learner's subjects and today's study blocks."""
    import csv
    import io

    try:
        from src.security.sanitization import sanitize_csv_cell
    except Exception:
        def sanitize_csv_cell(value: Any) -> str:  # type: ignore[misc]
            text = "" if value is None else str(value)
            return "'" + text if text and text[0] in ("=", "+", "-", "@", "\t", "\r") else text

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Section", "Name / Time", "Topic Focus / Type", "Baseline / Duration", "Target / Status", "Priority"])

    for s in subjects:
        writer.writerow(
            [
                sanitize_csv_cell("Subject"),
                sanitize_csv_cell(s.get("subject_name", "")),
                sanitize_csv_cell(s.get("topic_focus", "")),
                sanitize_csv_cell(f"{float(s.get('baseline_score', 0)):.1f}%"),
                sanitize_csv_cell(f"{float(s.get('target_score', 85)):.1f}%"),
                sanitize_csv_cell(s.get("priority_weight", 3)),
            ]
        )

    for b in (todays_blocks or []):
        writer.writerow(
            [
                sanitize_csv_cell("Today Block"),
                sanitize_csv_cell(f"{b.get('time_range', '')} - {b.get('subject_name', '')}"),
                sanitize_csv_cell(b.get("block_type", "")),
                sanitize_csv_cell(f"{b.get('duration_mins', 0)} mins"),
                sanitize_csv_cell(b.get("status", "Pending")),
                sanitize_csv_cell(profile.get("target_goal", "")),
            ]
        )

    return buf.getvalue()


def detect_rebalance_need(
    profile: Dict[str, Any],
    start_date: Optional[date] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Detect whether the learner has overdue/missed study blocks or an exam deadline
    within 14 days, returning structured trigger info for the Rebalance banner.
    """
    profile_key = str(profile.get("profile_key") or "local_learner").strip().lower()
    anchor = start_date or date.today()
    anchor_str = anchor.isoformat()
    days_left = days_until_deadline(profile.get("target_deadline"), today=anchor)

    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT * FROM study_blocks
            WHERE profile_key = ? AND scheduled_date < ? AND status IN ('Pending', 'Rescheduled', 'NeedPractice')
            ORDER BY scheduled_date ASC, id ASC;
            """,
            (profile_key, anchor_str),
        )
        overdue_blocks = rows_to_dicts(cur.fetchall(), cursor=cur)

    near_deadline = days_left is not None and 0 <= days_left <= 14
    needs_rebalance = len(overdue_blocks) > 0 or near_deadline
    return {
        "needs_rebalance": needs_rebalance,
        "overdue_count": len(overdue_blocks),
        "overdue_blocks": overdue_blocks,
        "days_remaining": days_left,
        "near_deadline": near_deadline,
    }


def rebalance_study_plan(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    max_daily_hours: float = 7.0,
    start_date: Optional[date] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    apply: bool = False,
) -> Dict[str, Any]:
    """
    Burnout-safe auto-replanner:
    - Collects overdue/missed blocks and ranks high-priority/weak subjects
    - Redistributes missed high-priority topics across the next 7 days
    - Trims low-priority review load when needed to stay <= `max_daily_hours` (cap 1.0-8.0 hrs/day)
    - Enforces at least one Rest / Light Review Buffer day to prevent burnout
    - Optionally applies changes to `study_blocks` when `apply=True`
    """
    profile_key = str(profile.get("profile_key") or "local_learner").strip().lower()
    anchor = start_date or date.today()
    cap_hours = max(1.0, min(8.0, float(max_daily_hours)))

    trigger = detect_rebalance_need(profile, start_date=anchor, db_path=db_path)
    before_plan = generate_weekly_adaptive_roadmap(profile, subjects, start_date=anchor, db_path=db_path)

    boosts = _get_need_practice_boosts(profile_key, db_path=db_path) if db_path is not None else {}
    overdue_subjects = {str(b.get("subject_name") or "").strip(): 1 for b in trigger["overdue_blocks"]}
    merged_boosts = {**boosts}
    for s_name, cnt in overdue_subjects.items():
        if s_name:
            merged_boosts[s_name] = merged_boosts.get(s_name, 0) + cnt

    ranked = _score_subjects_by_urgency(profile, subjects, boost_map=merged_boosts, ref_date=anchor)
    high_prio = [r for r in ranked if r["priority_weight"] >= 4 or r["gap"] >= 15.0] or ranked
    low_prio = [r for r in ranked if r not in high_prio]

    base_daily = min(cap_hours, max(0.5, float(profile.get("daily_hours", 3.0) or 3.0)))
    # Add modest catch-up load if overdue or near deadline, strictly capped at `cap_hours`
    catch_up_extra = 1.0 if (trigger["overdue_count"] > 0 or trigger["near_deadline"]) else 0.0
    work_day_hours = round(min(cap_hours, base_daily + catch_up_extra), 1)
    trimmed_count = len(low_prio) if catch_up_extra > 0 and len(low_prio) > 0 else 0

    rebalanced_plan: List[Dict[str, Any]] = []
    for offset in range(7):
        day_dt = anchor + timedelta(days=offset)
        if offset == 6:
            # Enforce at least one burnout-safe Rest / Light Review Buffer day
            buf_hours = round(min(cap_hours, max(0.5, min(1.5, base_daily * 0.5))), 1)
            rebalanced_plan.append(
                {
                    "date": day_dt.isoformat(),
                    "day": day_dt.strftime("%a"),
                    "primary_subject": "Rest & Light Review Buffer",
                    "secondary_subject": high_prio[0]["subject_name"] if high_prio else "Light Flashcards",
                    "planned_hours": buf_hours,
                    "focus_mode": "Burnout-Safe Recovery & Light Recall",
                }
            )
            continue

        prim = high_prio[offset % len(high_prio)] if high_prio else {"subject_name": "Self-Study", "gap": 10.0}
        sec_pool = high_prio if len(high_prio) > 1 else (low_prio or high_prio)
        sec = sec_pool[(offset + 1) % len(sec_pool)] if sec_pool else prim
        rebalanced_plan.append(
            {
                "date": day_dt.isoformat(),
                "day": day_dt.strftime("%a"),
                "primary_subject": prim["subject_name"],
                "secondary_subject": sec["subject_name"],
                "planned_hours": work_day_hours,
                "focus_mode": "Catch-Up Deep Work" if prim["subject_name"] in overdue_subjects else "Priority Mastery",
            }
        )

    applied = False
    if apply:
        init_db(db_path)
        with get_connection(db_path) as conn:
            conn.execute(
                """
                UPDATE study_blocks
                SET status = 'Rescheduled', updated_at = CURRENT_TIMESTAMP
                WHERE profile_key = ? AND scheduled_date < ? AND status = 'Pending';
                """,
                (profile_key, anchor.isoformat()),
            )
        build_todays_study_blocks(
            {**profile, "daily_hours": work_day_hours},
            subjects,
            scheduled_date=anchor.isoformat(),
            db_path=db_path,
            force_regenerate=True,
        )
        applied = True

    return {
        "needs_rebalance": trigger["needs_rebalance"],
        "overdue_count": trigger["overdue_count"],
        "days_remaining": trigger["days_remaining"],
        "max_daily_hours": cap_hours,
        "before_plan": before_plan,
        "rebalanced_plan": rebalanced_plan,
        "trimmed_low_priority": trimmed_count,
        "applied": applied,
    }
