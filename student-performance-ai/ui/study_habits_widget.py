"""
ui/study_habits_widget.py - Study Habit & Streak Check-In Widget for Edu Track AI.

Renders an interactive check-in form, current streak counter, weekly study minutes
progress bar, target completion rate, and recent check-in log using @st.fragment
so check-ins update immediately without reloading the entire page.
"""

from datetime import date
from pathlib import Path
from typing import Optional, Union
import pandas as pd
import streamlit as st

from src.resilience import tab_error_boundary
from src.study_habits import (
    log_study_checkin,
    get_study_habit_summary,
    get_spaced_repetition_schedule,
    delete_study_checkin,
    StudyHabitValidationError,
)


@st.fragment
def render_study_habit_widget(
    student_id: str,
    weekly_target_minutes: int = 600,
    db_path: Optional[Union[str, Path]] = None,
    default_topic: Optional[str] = None,
) -> None:
    """
    Render the Study Habit & Streak Check-In widget for a given student.
    """
    with tab_error_boundary("Study Habit & Streak Check-In", context="ui.study_habits.widget"):
        _render_study_habit_widget_inner(
            student_id=student_id,
            weekly_target_minutes=weekly_target_minutes,
            db_path=db_path,
            default_topic=default_topic,
        )


def _render_study_habit_widget_inner(
    student_id: str,
    weekly_target_minutes: int = 600,
    db_path: Optional[Union[str, Path]] = None,
    default_topic: Optional[str] = None,
) -> None:
    st.markdown("### 🔥 Study Habit & Streak Check-In")
    st.caption(
        "Log daily study sessions to build momentum, track weekly study minutes against your target, "
        "and maintain your learning streak."
    )

    summary = get_study_habit_summary(
        student_id=student_id,
        weekly_target_minutes=weekly_target_minutes,
        db_path=db_path,
    )

    # Top KPI Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    streak = summary["current_streak_days"]
    m1.metric(
        "Current Streak",
        f"{streak} {'Day' if streak == 1 else 'Days'}",
        delta=f"Best: {summary['longest_streak_days']}d",
    )
    m2.metric(
        "Weekly Study Time",
        f"{summary['weekly_minutes']} / {summary['weekly_target_minutes']} min",
        delta=f"{summary['weekly_progress_pct']:.1f}% of goal",
    )
    m3.metric(
        "Target Completion Rate",
        f"{summary['completion_rate_pct']:.1f}%",
        delta=f"{summary['completed_checkins']}/{summary['total_checkins']} sessions",
    )
    m4.metric(
        "Total Logged Time",
        f"{summary['total_minutes']} min",
    )

    # Weekly Progress Bar
    st.progress(
        min(1.0, summary["weekly_progress_pct"] / 100.0),
        text=f"Weekly Goal Progress: {summary['weekly_minutes']} / {summary['weekly_target_minutes']} mins ({summary['weekly_progress_pct']:.1f}%)",
    )

    # Log Check-In Form
    with st.expander("➕ Log Today's Study Check-In", expanded=True):
        with st.form(f"study_checkin_form_{student_id}", clear_on_submit=True):
            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                in_topic = st.text_input(
                    "Topic Studied *",
                    value=default_topic or "",
                    placeholder="e.g. Binary Trees, Dynamic Programming",
                )
            with c2:
                in_minutes = st.number_input(
                    "Minutes Studied *",
                    min_value=5,
                    max_value=720,
                    value=45,
                    step=5,
                )
            with c3:
                in_date = st.date_input("Date", value=date.today())

            in_completed = st.checkbox("Completed today's study target", value=True)
            in_notes = st.text_input(
                "Session Notes (optional)",
                placeholder="Key takeaways or questions for your next review",
            )

            submitted = st.form_submit_button("✅ Save Study Check-In", type="primary", use_container_width=True)
            if submitted:
                try:
                    log_study_checkin(
                        student_id=student_id,
                        topic=in_topic,
                        minutes_studied=int(in_minutes),
                        completed_target=in_completed,
                        checkin_date=in_date,
                        notes=in_notes or None,
                        db_path=db_path,
                    )
                    st.success(f"Logged {int(in_minutes)} mins on '{in_topic.strip()}'!")
                    st.rerun(scope="fragment")
                except StudyHabitValidationError as err:
                    st.error(str(err))

    # Recent Check-Ins History
    recent = summary["recent_checkins"]
    if recent:
        with st.expander(f"📜 Recent Study Check-Ins ({len(recent)})", expanded=False):
            disp_df = pd.DataFrame(recent)[
                ["id", "checkin_date", "topic", "minutes_studied", "completed_target", "notes"]
            ].rename(
                columns={
                    "id": "ID",
                    "checkin_date": "Date",
                    "topic": "Topic",
                    "minutes_studied": "Minutes",
                    "completed_target": "Target Met",
                    "notes": "Notes",
                }
            )
            st.dataframe(disp_df, use_container_width=True, hide_index=True)

            del_col1, del_col2 = st.columns([3, 1])
            with del_col1:
                del_id = st.selectbox(
                    "Remove a check-in entry",
                    options=[r["id"] for r in recent],
                    format_func=lambda cid: next(
                        (f"#{r['id']} — {r['checkin_date']} ({r['topic']}, {r['minutes_studied']}m)" for r in recent if r["id"] == cid),
                        str(cid),
                    ),
                    key=f"del_checkin_sel_{student_id}",
                )
            with del_col2:
                st.write("")
                st.write("")
                if st.button("🗑️ Remove", key=f"del_checkin_btn_{student_id}", use_container_width=True):
                    delete_study_checkin(int(del_id), db_path=db_path)
                    st.rerun(scope="fragment")
    else:
        st.info("No study check-ins logged yet. Log your first session above to start a streak!")

    # Spaced-Repetition (+1, +3, +7 day) Checklist
    sr_rows = get_spaced_repetition_schedule(student_id=student_id, db_path=db_path)
    if sr_rows:
        with st.expander(f"🔁 Spaced-Repetition Review Checklist (+1 / +3 / +7 Days)", expanded=False):
            st.dataframe(
                pd.DataFrame(sr_rows)[["topic", "first_studied", "+1d", "+3d", "+7d", "sessions_count"]].rename(
                    columns={
                        "topic": "Topic",
                        "first_studied": "Started",
                        "sessions_count": "Sessions",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            sr_col1, sr_col2 = st.columns([3, 1])
            with sr_col1:
                sr_topic = st.selectbox(
                    "Quick-complete spaced repetition review for topic",
                    options=[r["topic"] for r in sr_rows],
                    key=f"sr_topic_sel_{student_id}",
                )
            with sr_col2:
                st.write("")
                st.write("")
                if st.button("✅ Log Review (+15m)", key=f"sr_log_btn_{student_id}", use_container_width=True):
                    log_study_checkin(
                        student_id=student_id,
                        topic=sr_topic,
                        minutes_studied=15,
                        completed_target=True,
                        checkin_date=date.today(),
                        notes="Spaced-repetition review check-in",
                        db_path=db_path,
                    )
                    st.rerun(scope="fragment")
