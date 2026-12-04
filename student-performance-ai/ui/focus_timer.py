"""
ui/focus_timer.py - Live Pomodoro & Deep-Work Focus Timer for EduTrack AI.

Supports:
- Picking any block from today's study plan or entering a custom topic
- 25/5 min (Pomodoro) and 50/10 min (Deep Work) countdown presets
- Start, Pause, Reset, and Complete Session controls
- Automatic logging to `src/study_habits.py` (`study_checkins`), subject hours increment,
  and consecutive study streak updates
"""

from __future__ import annotations

import html
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import streamlit as st

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db
    from src.study_habits import get_study_habit_summary, log_study_checkin
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db
    from study_habits import get_study_habit_summary, log_study_checkin

TIMER_PRESETS: Dict[str, Tuple[int, int]] = {
    "25/5 min (Pomodoro)": (25, 5),
    "50/10 min (Deep Work)": (50, 10),
}


def compute_timer_remaining_seconds(
    state: Dict[str, Any],
    now_ts: Optional[float] = None,
) -> int:
    """Compute remaining focus seconds cleanly from running/paused timer state."""
    total_sec = int(state.get("total_seconds", 25 * 60))
    elapsed_accum = float(state.get("elapsed_seconds", 0.0))
    if state.get("running") and state.get("started_at") is not None:
        now = time.time() if now_ts is None else float(now_ts)
        elapsed_accum += max(0.0, now - float(state["started_at"]))
    return max(0, int(round(total_sec - elapsed_accum)))


def format_mm_ss(seconds: int) -> str:
    """Format integer seconds as MM:SS."""
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    return f"{mins:02d}:{rem:02d}"


def complete_focus_session(
    profile_key: str,
    topic: str,
    minutes_studied: int,
    subject_name: Optional[str] = None,
    session_mode: str = "25/5 min (Pomodoro)",
    session_date: Optional[Union[str, date]] = None,
    weekly_target_minutes: int = 600,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Persist a completed Pomodoro / Deep-Work session:
    - Logs studied minutes, topic, and date into `study_checkins` (`src/study_habits.py`)
    - Increments `hours_completed` on the matching `personal_subjects` row (if any)
    - Returns updated `study_habit_summary` (including consecutive `current_streak_days`)
    """
    key_clean = str(profile_key or "local_learner").strip().lower()
    student_id = key_clean.upper()
    topic_clean = str(topic or "").strip() or "Focused Study Session"
    mins_val = max(1, int(minutes_studied))
    ref_date = (
        session_date.isoformat()
        if isinstance(session_date, date)
        else (str(session_date).strip()[:10] if session_date else date.today().isoformat())
    )

    init_db(db_path)
    checkin_id = log_study_checkin(
        student_id=student_id,
        topic=topic_clean,
        minutes_studied=mins_val,
        completed_target=True,
        checkin_date=ref_date,
        notes=f"Focus Timer ({session_mode})",
        db_path=db_path,
    )

    if subject_name and str(subject_name).strip():
        hours_delta = round(mins_val / 60.0, 2)
        with get_connection(db_path) as conn:
            conn.execute(
                """
                UPDATE personal_subjects
                SET hours_completed = hours_completed + ?, updated_at = CURRENT_TIMESTAMP
                WHERE profile_key = ? AND subject_name = ?;
                """,
                (hours_delta, key_clean, str(subject_name).strip()),
            )

    summary = get_study_habit_summary(
        student_id=student_id,
        weekly_target_minutes=max(60, int(weekly_target_minutes)),
        reference_date=ref_date,
        db_path=db_path,
    )
    try:
        from src.gamification import award_xp
        xp_profile = award_xp(key_clean, "pomodoro_complete", description=f"Focus: {topic_clean}", db_path=db_path)
    except Exception:
        xp_profile = None
    return {
        "checkin_id": checkin_id,
        "minutes_logged": mins_val,
        "topic": topic_clean,
        "session_date": ref_date,
        "habit_summary": summary,
        "xp_profile": xp_profile,
    }


def render_focus_timer_widget(
    profile: Dict[str, Any],
    todays_blocks: Optional[List[Dict[str, Any]]] = None,
    habit: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> None:
    """Render the interactive Pomodoro & Deep-Work Focus Timer inside Today's Study Plan."""
    profile_key = str(profile.get("profile_key") or "local_learner").strip().lower()
    weekly_target_mins = max(60, int(round(float(profile.get("daily_hours", 3.0) or 3.0) * 7 * 60)))

    st.markdown("#### ⏱️ Pomodoro & Deep-Work Focus Timer")

    # Topic selector: today's study blocks or custom topic
    block_options: Dict[str, Tuple[str, Optional[str]]] = {}
    for blk in (todays_blocks or []):
        label = f"{blk.get('subject_name')} — {blk.get('topic_focus') or blk.get('block_type')} ({blk.get('duration_mins')}m)"
        block_options[label] = (
            f"{blk.get('subject_name')}: {blk.get('topic_focus') or blk.get('block_type')}",
            str(blk.get("subject_name") or ""),
        )
    custom_opt = "Custom Study Topic..."
    choices = list(block_options.keys()) + [custom_opt]
    selected_choice = st.selectbox("Focus Target", choices, key="ft_target_select")

    if selected_choice == custom_opt:
        active_topic = st.text_input(
            "Custom Topic",
            value="Active Recall & Problem Solving",
            key="ft_custom_topic_input",
        )
        active_subject: Optional[str] = None
    else:
        active_topic, active_subject = block_options[selected_choice]

    preset_label = st.radio(
        "Timer Preset (Focus / Break)",
        list(TIMER_PRESETS.keys()),
        horizontal=True,
        key="ft_preset_radio",
    )
    focus_mins, break_mins = TIMER_PRESETS[preset_label]

    timer_state = st.session_state.setdefault(
        "focus_timer_state",
        {
            "running": False,
            "started_at": None,
            "elapsed_seconds": 0.0,
            "total_seconds": focus_mins * 60,
            "preset": preset_label,
        },
    )

    if not timer_state["running"] and timer_state.get("preset") != preset_label and timer_state.get("elapsed_seconds", 0.0) == 0.0:
        timer_state["total_seconds"] = focus_mins * 60
        timer_state["preset"] = preset_label

    @st.fragment(run_every=1 if timer_state.get("running") else None)
    def _timer_clock_fragment() -> None:
        t_state = st.session_state["focus_timer_state"]
        rem_sec = compute_timer_remaining_seconds(t_state)
        total_sec = max(1, int(t_state.get("total_seconds", focus_mins * 60)))
        progress_pct = min(1.0, max(0.0, (total_sec - rem_sec) / float(total_sec)))

        status_lbl = "🔥 Focusing" if t_state.get("running") else ("⏸️ Paused" if t_state.get("elapsed_seconds", 0.0) > 0 else "🟢 Ready")
        st.markdown(
            f"""
            <div style="padding:14px;border-radius:12px;border:1px solid var(--edu-border);background:var(--edu-surface);text-align:center;margin-bottom:10px;">
                <div style="font-size:0.8rem;font-weight:700;color:var(--edu-primary);text-transform:uppercase;">
                    {html.escape(status_lbl)} • {focus_mins}m Focus / {break_mins}m Break
                </div>
                <div style="font-size:2.35rem;font-weight:800;letter-spacing:0.04em;margin:4px 0;">
                    {format_mm_ss(rem_sec)}
                </div>
                <div style="font-size:0.84rem;color:var(--edu-muted);">
                    {html.escape(active_topic)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(progress_pct)

    _timer_clock_fragment()

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("▶ Start", type="primary", use_container_width=True, key="ft_start_btn"):
            if not timer_state["running"]:
                timer_state["started_at"] = time.time()
                timer_state["running"] = True
                st.rerun()
    with b2:
        if st.button("⏸ Pause", use_container_width=True, key="ft_pause_btn"):
            if timer_state["running"] and timer_state.get("started_at") is not None:
                timer_state["elapsed_seconds"] += max(0.0, time.time() - float(timer_state["started_at"]))
                timer_state["started_at"] = None
                timer_state["running"] = False
                st.rerun()
    with b3:
        if st.button("↺ Reset", use_container_width=True, key="ft_reset_btn"):
            st.session_state["focus_timer_state"] = {
                "running": False,
                "started_at": None,
                "elapsed_seconds": 0.0,
                "total_seconds": focus_mins * 60,
                "preset": preset_label,
            }
            st.rerun()
    with b4:
        if st.button("✅ Complete", use_container_width=True, key="ft_complete_btn"):
            rem_sec = compute_timer_remaining_seconds(timer_state)
            elapsed_mins = max(1, int(round((timer_state["total_seconds"] - rem_sec) / 60.0))) if timer_state.get("elapsed_seconds", 0.0) > 0 or timer_state.get("running") else focus_mins
            res = complete_focus_session(
                profile_key=profile_key,
                topic=active_topic,
                minutes_studied=elapsed_mins,
                subject_name=active_subject,
                session_mode=preset_label,
                weekly_target_minutes=weekly_target_mins,
                db_path=db_path,
            )
            st.session_state["focus_timer_state"] = {
                "running": False,
                "started_at": None,
                "elapsed_seconds": 0.0,
                "total_seconds": focus_mins * 60,
                "preset": preset_label,
            }
            new_streak = res["habit_summary"].get("current_streak_days", 1)
            st.toast(
                f"Logged {res['minutes_logged']} mins for {res['topic']}! 🔥 Streak: {new_streak} day(s)",
                icon="🎉",
            )
            st.rerun()

    # Habit & Streak summary bar below timer
    cur_habit = habit or get_study_habit_summary(
        student_id=profile_key.upper(),
        weekly_target_minutes=weekly_target_mins,
        db_path=db_path,
    )
    st.caption(f"🔥 **Current Streak:** {cur_habit.get('current_streak_days', 0)} day(s) • **Longest:** {cur_habit.get('longest_streak_days', 0)} day(s)")
    st.progress(
        min(1.0, float(cur_habit.get("weekly_progress_pct", 0.0)) / 100.0),
        text=f"Weekly Study Goal: {cur_habit.get('weekly_minutes', 0)} / {cur_habit.get('weekly_target_minutes', weekly_target_mins)} mins",
    )
