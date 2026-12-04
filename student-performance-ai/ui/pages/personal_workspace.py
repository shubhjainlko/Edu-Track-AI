"""
ui/pages/personal_workspace.py - Personalized AI Study Planning Agent Views.

Provides the 5 individual learner views + interactive My Study Profile & Goals card:
1. Today's Study Plan (Home) — dynamic blocks with Complete / Reschedule / Need More Practice,
   focus timer, streak & habit tracker (`src/study_habits.py`)
2. My Subjects & Weak Areas — personal topic mastery, ML readiness forecast (`predict_personal_readiness`),
   top 3 explainability drivers, and subject progression charts
3. Smart Timetable & Goals — Weekly Adaptive Roadmap, planned vs. actual hours,
   `src/goals.py` target tracking, and `@st.fragment` What-If Study Simulator
4. Practice & Code Lab — topic-wise quizzes, personal PDFs/notes, and Code Editor
5. Personal AI Study Coach (Gemini) — 1-on-1 AI tutor & study strategist
"""

from __future__ import annotations

import html
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from src.goals import list_student_goals, set_student_goal
    from src.learner_profile import (
        LEARNING_PACES,
        STUDY_WINDOWS,
        SUBJECT_STATUSES,
        TARGET_GOALS,
        build_personal_student_proxy,
        compute_next_best_action,
        days_until_deadline,
        delete_personal_subject,
        get_or_create_learner_profile,
        list_personal_subjects,
        upsert_learner_profile,
        upsert_personal_subject,
    )
    from src.prediction import explain_risk_prediction, predict_personal_readiness
    from src.study_habits import get_study_habit_summary
    from src.study_planner import (
        apply_study_block_action,
        build_personal_study_plan_csv,
        build_todays_study_blocks,
        detect_rebalance_need,
        generate_weekly_adaptive_roadmap,
        rebalance_study_plan,
        record_quiz_feedback_to_subjects,
        simulate_personal_study_what_if,
    )
    from src.pdf_reports import generate_personal_study_plan_pdf
    from ui.chatbot import render_personal_ai_study_coach
    from ui.code_editor import render_code_editor_view
    from ui.components.primitives import (
        empty_state,
        info_callout,
        kpi_card,
        progress_ring,
        section_header,
        status_chip,
    )
    from ui.theme import CHART_PALETTE, CHART_PALETTE_DARK, get_theme_mode, style_plotly_chart
except ImportError:
    from goals import list_student_goals, set_student_goal
    from learner_profile import (
        LEARNING_PACES,
        STUDY_WINDOWS,
        SUBJECT_STATUSES,
        TARGET_GOALS,
        build_personal_student_proxy,
        compute_next_best_action,
        days_until_deadline,
        delete_personal_subject,
        get_or_create_learner_profile,
        list_personal_subjects,
        upsert_learner_profile,
        upsert_personal_subject,
    )
    from prediction import explain_risk_prediction, predict_personal_readiness
    from study_habits import get_study_habit_summary
    from study_planner import (
        apply_study_block_action,
        build_todays_study_blocks,
        generate_weekly_adaptive_roadmap,
        simulate_personal_study_what_if,
    )
    from chatbot import render_role_chatbot
    from code_editor import render_code_editor_view
    from components.primitives import (
        empty_state,
        info_callout,
        kpi_card,
        progress_ring,
        section_header,
        status_chip,
    )
    from theme import CHART_PALETTE, CHART_PALETTE_DARK, get_theme_mode, style_plotly_chart


def _get_learner_habit_and_quiz_context(
    profile: Dict[str, Any],
    db_path: Optional[Union[str, Path]],
) -> Dict[str, Any]:
    """Fetch consecutive study streak, weekly actual minutes, and recent quiz accuracy."""
    key_upper = str(profile.get("profile_key") or "local_learner").strip().upper()
    weekly_target_mins = max(60, int(round(float(profile.get("daily_hours", 3.0) or 3.0) * 7 * 60)))
    try:
        habit = get_study_habit_summary(
            student_id=key_upper,
            weekly_target_minutes=weekly_target_mins,
            db_path=db_path,
        )
    except Exception:
        habit = {
            "current_streak_days": 0,
            "longest_streak_days": 0,
            "weekly_minutes": 0,
            "weekly_target_minutes": weekly_target_mins,
            "weekly_progress_pct": 0.0,
            "completion_rate_pct": 0.0,
        }

    quiz_acc: Optional[float] = None
    try:
        from src.exam_prep import get_quiz_progress_summary
        q_sum = get_quiz_progress_summary(student_id=key_upper, db_path=db_path)
        if q_sum and int(q_sum.get("total_attempts", 0)) > 0:
            quiz_acc = float(q_sum.get("avg_pct", 0.0))
    except Exception:
        pass

    return {"habit": habit, "quiz_accuracy_pct": quiz_acc}


def render_profile_and_goals_card(
    profile_key: str,
    default_name: str,
    db_path: Union[str, Path],
    expanded: bool = False,
) -> Dict[str, Any]:
    """Render the interactive My Study Profile & Goals setup card (editable anytime)."""
    profile = get_or_create_learner_profile(
        profile_key=profile_key,
        full_name=default_name,
        db_path=db_path,
        seed_starter_subjects=True,
    )
    subjects = list_personal_subjects(profile_key=profile_key, db_path=db_path)

    with st.expander("⚙️ My Study Profile & Goals (Edit Subjects, Deadlines & Daily Budget)", expanded=expanded):
        tab_goal, tab_subj = st.tabs(["🎯 Study Profile & Deadline", "📚 Manage Personal Subjects"])

        with tab_goal:
            with st.form("personal_profile_form"):
                c1, c2 = st.columns(2)
                with c1:
                    name_val = st.text_input("Your Name", value=str(profile.get("full_name", default_name)))
                    goal_options = list(TARGET_GOALS)
                    cur_goal = str(profile.get("target_goal", goal_options[0]))
                    if cur_goal not in goal_options:
                        goal_options.append(cur_goal)
                    goal_val = st.selectbox("Primary Target / Exam", goal_options, index=goal_options.index(cur_goal))

                    raw_dl = str(profile.get("target_deadline") or "").strip()
                    try:
                        dl_default = date.fromisoformat(raw_dl[:10]) if raw_dl else (date.today() + timedelta(days=45))
                    except ValueError:
                        dl_default = date.today() + timedelta(days=45)
                    deadline_val = st.date_input("Target Deadline Date", value=dl_default)

                with c2:
                    hours_val = st.slider(
                        "Daily Available Study Hours",
                        min_value=0.5,
                        max_value=14.0,
                        value=float(profile.get("daily_hours", 3.0) or 3.0),
                        step=0.5,
                    )
                    win_idx = STUDY_WINDOWS.index(profile["preferred_window"]) if profile.get("preferred_window") in STUDY_WINDOWS else 2
                    window_val = st.selectbox("Preferred Study Window", list(STUDY_WINDOWS), index=win_idx)

                    pace_idx = LEARNING_PACES.index(profile["learning_pace"]) if profile.get("learning_pace") in LEARNING_PACES else 1
                    pace_val = st.selectbox("Learning Pace", list(LEARNING_PACES), index=pace_idx)

                note_val = st.text_input(
                    "Weekly Focus Intention",
                    value=str(profile.get("weekly_goal_note") or ""),
                    placeholder="e.g., Finish Graph algorithms + 2 timed mock sets",
                )

                if st.form_submit_button("Save Study Profile", type="primary", use_container_width=True):
                    try:
                        upsert_learner_profile(
                            profile_key=profile_key,
                            full_name=name_val,
                            target_goal=goal_val,
                            target_deadline=deadline_val.isoformat(),
                            daily_hours=hours_val,
                            preferred_window=window_val,
                            learning_pace=pace_val,
                            weekly_goal_note=note_val,
                            db_path=db_path,
                        )
                        st.toast("Study profile & goals saved!", icon="✅")
                        st.rerun()
                    except ValueError as err:
                        st.error(str(err))

        with tab_subj:
            with st.form("add_or_update_personal_subject_form", clear_on_submit=True):
                s_col1, s_col2 = st.columns(2)
                with s_col1:
                    s_name = st.text_input("Subject / Skill Name", placeholder="e.g., Computer Networks")
                    s_topic = st.text_input("Key Topics to Master", placeholder="e.g., TCP/IP, Routing, Subnetting")
                with s_col2:
                    s_base = st.slider("Current Confidence / Baseline Score (%)", 0, 100, 60)
                    s_target = st.slider("Target Score (%)", 50, 100, 85)

                p_col1, p_col2, p_col3 = st.columns(3)
                with p_col1:
                    s_prio = st.slider("Priority Weight (1–5)", 1, 5, 4)
                with p_col2:
                    s_hours = st.number_input("Hours Completed So Far", min_value=0.0, max_value=500.0, value=0.0, step=0.5)
                with p_col3:
                    s_status = st.selectbox("Status", list(SUBJECT_STATUSES), index=0)

                if st.form_submit_button("Add / Update Subject", type="primary", use_container_width=True):
                    try:
                        upsert_personal_subject(
                            profile_key=profile_key,
                            subject_name=s_name,
                            topic_focus=s_topic,
                            baseline_score=float(s_base),
                            target_score=float(s_target),
                            priority_weight=int(s_prio),
                            hours_completed=float(s_hours),
                            status=s_status,
                            db_path=db_path,
                        )
                        st.toast(f"Saved subject '{s_name.strip()}'", icon="📚")
                        st.rerun()
                    except ValueError as err:
                        st.error(str(err))

            if subjects:
                st.markdown("##### Current Subjects")
                for subj in subjects:
                    r1, r2, r3 = st.columns([3.5, 1.5, 1.0])
                    with r1:
                        st.markdown(
                            f"**{html.escape(str(subj['subject_name']))}** — "
                            f"{html.escape(str(subj.get('topic_focus') or 'Core topics'))}"
                        )
                    with r2:
                        st.caption(
                            f"Score: {subj['baseline_score']:.0f}% → {subj['target_score']:.0f}% | "
                            f"Priority {subj['priority_weight']}/5"
                        )
                    with r3:
                        if st.button("Remove", key=f"del_psubj_{subj['id']}", use_container_width=True):
                            delete_personal_subject(profile_key, subj["subject_name"], db_path=db_path)
                            st.rerun()

    return {"profile": profile, "subjects": subjects}


def render_todays_study_plan_view(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """View 1: Today's Study Plan (Home) — adaptive study blocks, one-click actions, streak & focus timer."""
    safe_name = html.escape(str(profile.get("full_name", "Learner")), quote=True)
    safe_goal = html.escape(str(profile.get("target_goal", "Self-Study")), quote=True)
    profile_key = str(profile.get("profile_key") or "local_learner").strip().lower()
    days_left = days_until_deadline(profile.get("target_deadline"))
    daily_hours = float(profile.get("daily_hours", 3.0) or 3.0)

    ctx = _get_learner_habit_and_quiz_context(profile, db_path=db_path)
    habit = ctx["habit"]
    streak_days = int(habit.get("current_streak_days", 0))
    quiz_acc = ctx["quiz_accuracy_pct"]

    nba = compute_next_best_action(profile, subjects)
    blocks = build_todays_study_blocks(profile, subjects, db_path=db_path)
    pred = predict_personal_readiness(profile, subjects, streak_days=streak_days, quiz_accuracy_pct=quiz_acc)

    st.markdown(
        f"""
        <div class="edu-card" style="margin-bottom:14px;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
                <div>
                    <div style="font-size:0.82rem;font-weight:700;color:var(--edu-primary);text-transform:uppercase;">
                        Personal AI Study Agent • {safe_goal}
                    </div>
                    <h2 style="margin:2px 0 4px 0;">Welcome back, {safe_name}</h2>
                    <div style="color:var(--edu-muted);font-size:0.92rem;">
                        Preferred window: <strong>{html.escape(str(profile.get('preferred_window', 'Evening')))}</strong>
                        • Pace: <strong>{html.escape(str(profile.get('learning_pace', 'Balanced')))}</strong>
                        • Study Streak: <strong>🔥 {streak_days} day(s)</strong>
                    </div>
                </div>
                <div>{status_chip(pred['risk_tier'], variant='success' if 'Low' in pred['risk_tier'] else ('warning' if 'Medium' in pred['risk_tier'] else 'danger'))}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Readiness Forecast", f"{pred['predicted_marks']:.1f}%", delta=f"Source: {pred.get('forecast_source', 'ml')}", icon="🎯", trend="up")
    with k2:
        dl_label = f"{days_left} days" if days_left is not None and days_left >= 0 else "Flexible"
        kpi_card("Days to Target", dl_label, delta=str(profile.get("target_deadline") or "No deadline set"), icon="⏳")
    with k3:
        actual_hrs = round(float(habit.get("weekly_minutes", 0)) / 60.0, 1)
        planned_hrs = round(daily_hours * 7.0, 1)
        kpi_card("Weekly Study Hours", f"{actual_hrs:.1f} / {planned_hrs:.1f}h", delta=f"🔥 {streak_days}-day streak", icon="⏱️", trend="up")
    with k4:
        kpi_card("Top Priority", str(nba.get("top_subject") or "None"), delta=f"{nba['suggested_minutes']} mins recommended", icon="🔥", trend="warning")

    st.markdown("")
    info_callout(
        "info",
        f"🤖 AI Next-Best-Action: {nba['action_title']} — {nba['action_reason']}",
    )

    from ui.daily_checkin import render_daily_reflection_card
    render_daily_reflection_card(profile=profile, subjects=subjects, db_path=db_path)

    rebal_check = detect_rebalance_need(profile, db_path=db_path)
    if rebal_check["needs_rebalance"]:
        reason_bits = []
        if rebal_check["overdue_count"] > 0:
            reason_bits.append(f"{rebal_check['overdue_count']} overdue study block(s)")
        if rebal_check["near_deadline"]:
            reason_bits.append(f"target exam deadline in {rebal_check['days_remaining']} day(s)")
        info_callout(
            "warning",
            f"🌿 Calm Check-In (Rebalance My Week): Detected {' and '.join(reason_bits)}. "
            "You can safely redistribute high-priority topics without exceeding your daily study cap or skipping recovery time.",
        )

    with st.expander("🔄 Rebalance My Week (Before vs. Rebalanced Plan Preview)", expanded=bool(rebal_check["needs_rebalance"])):
        max_cap = st.slider(
            "Maximum Daily Study Cap (hrs/day, burnout-safe)",
            min_value=4.0,
            max_value=8.0,
            value=7.0,
            step=0.5,
            key="rebal_max_daily_cap",
        )
        preview = rebalance_study_plan(
            profile,
            subjects,
            max_daily_hours=max_cap,
            db_path=db_path,
            apply=False,
        )
        col_before, col_after = st.columns(2, gap="medium")
        with col_before:
            st.markdown("##### Before Plan")
            st.dataframe(pd.DataFrame(preview["before_plan"])[["day", "primary_subject", "planned_hours", "focus_mode"]], use_container_width=True, hide_index=True)
        with col_after:
            st.markdown("##### Rebalanced Plan (Burnout-Safe)")
            st.dataframe(pd.DataFrame(preview["rebalanced_plan"])[["day", "primary_subject", "planned_hours", "focus_mode"]], use_container_width=True, hide_index=True)
        if st.button("✅ Apply Rebalanced Plan", type="primary", use_container_width=True, key="btn_apply_rebalance"):
            rebalance_study_plan(profile, subjects, max_daily_hours=max_cap, db_path=db_path, apply=True)
            st.toast("Your week has been rebalanced with a burnout-safe recovery buffer!", icon="🌿")
            st.rerun()

    col_sched, col_timer = st.columns([1.55, 1.0], gap="large")
    with col_sched:
        h_l, h_r = st.columns([3, 1.2])
        with h_l:
            section_header("📅 Today's Time-Blocked Study Plan", "Complete, reschedule to tomorrow, or flag topics needing extra practice.")
        with h_r:
            if st.button("🔄 Refresh Plan", key="btn_regen_today_plan", use_container_width=True):
                build_todays_study_blocks(profile, subjects, db_path=db_path, force_regenerate=True)
                st.rerun()

        if not blocks:
            empty_state("No subjects scheduled", "Add at least one Active subject in My Study Profile & Goals.")
        else:
            completed_cnt = sum(1 for b in blocks if b.get("status") == "Completed")
            pct = int(round((completed_cnt / len(blocks)) * 100)) if blocks else 0
            st.progress(pct / 100.0, text=f"Daily Execution: {completed_cnt}/{len(blocks)} blocks completed ({pct}%)")

            for blk in blocks:
                status = str(blk.get("status", "Pending"))
                tone = "success" if status == "Completed" else ("warning" if status in ("Rescheduled", "NeedPractice") else "info")
                with st.container(border=True):
                    top_l, top_r = st.columns([3, 1])
                    with top_l:
                        st.markdown(
                            f"**{html.escape(str(blk['time_range']))}** • "
                            f"**{html.escape(str(blk['subject_name']))}** "
                            f"({blk['duration_mins']} mins)"
                        )
                        st.caption(
                            f"{html.escape(str(blk['block_type']))} — {html.escape(str(blk.get('topic_focus') or 'Core Concepts'))}"
                        )
                    with top_r:
                        st.markdown(status_chip(status, variant=tone), unsafe_allow_html=True)

                    if status == "Pending":
                        b1, b2, b3 = st.columns(3)
                        with b1:
                            if st.button("✅ Complete", key=f"blk_done_{blk['id']}", use_container_width=True):
                                apply_study_block_action(blk["id"], "complete", profile_key=profile_key, db_path=db_path)
                                st.toast(f"Completed {blk['subject_name']}! Streak & hours updated.", icon="✅")
                                st.rerun()
                        with b2:
                            if st.button("⏭️ Tomorrow", key=f"blk_resched_{blk['id']}", use_container_width=True):
                                apply_study_block_action(blk["id"], "reschedule", profile_key=profile_key, db_path=db_path)
                                st.toast(f"Rescheduled {blk['subject_name']} to tomorrow.", icon="📅")
                                st.rerun()
                        with b3:
                            if st.button("🔁 Need Practice", key=f"blk_needp_{blk['id']}", use_container_width=True):
                                apply_study_block_action(blk["id"], "need_practice", profile_key=profile_key, db_path=db_path)
                                st.toast(f"Boosted future study priority for {blk['subject_name']}!", icon="🔁")
                                st.rerun()

    with col_timer:
        from ui.focus_timer import render_focus_timer_widget

        render_focus_timer_widget(
            profile=profile,
            todays_blocks=blocks,
            habit=habit,
            db_path=db_path,
        )
        from ui.break_alarm import render_break_alarm_controls
        render_break_alarm_controls(profile=profile, subjects=subjects)
        if profile.get("weekly_goal_note"):
            st.caption(f"📌 Weekly Intention: {profile['weekly_goal_note']}")

    from ui.weekly_wrapped import render_xp_and_weekly_wrapped_card

    render_xp_and_weekly_wrapped_card(
        profile=profile,
        subjects=subjects,
        habit_summary=habit,
        db_path=db_path,
    )


def render_subjects_and_weak_areas_view(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """View 2: My Subjects & Weak Areas — mastery progression, ML readiness forecast, and top 3 drivers."""
    section_header("📚 My Subjects & Weak Areas", "Personal topic mastery, ML readiness forecast, and gap analysis.")
    if not subjects:
        empty_state("No subjects configured", "Open 'My Study Profile & Goals' above to add your subjects.")
        return

    ctx = _get_learner_habit_and_quiz_context(profile, db_path=db_path)
    habit = ctx["habit"]
    pred = predict_personal_readiness(
        profile,
        subjects,
        streak_days=int(habit.get("current_streak_days", 0)),
        quiz_accuracy_pct=ctx["quiz_accuracy_pct"],
    )
    proxy = build_personal_student_proxy(profile, subjects)
    exp = explain_risk_prediction(proxy)

    m1, m2, m3 = st.columns([1.2, 1.2, 1.6])
    with m1:
        progress_ring(pred["predicted_marks"], label="Predicted Score / Readiness")
    with m2:
        avg_base = sum(float(s["baseline_score"]) for s in subjects) / len(subjects)
        avg_target = sum(float(s["target_score"]) for s in subjects) / len(subjects)
        kpi_card("Current Avg vs Target", f"{avg_base:.1f}%", delta=f"Target: {avg_target:.1f}%", icon="📈")
    with m3:
        st.markdown("##### 🔍 Top 3 Readiness Drivers (AI Explainability)")
        for r in exp.get("top_reasons", [])[:3]:
            direction_icon = "🔼" if "decreas" in str(r.get("direction", "")).lower() else "⚠️"
            st.markdown(f"- {direction_icon} {r.get('reason_text', '')}")

    df = pd.DataFrame(subjects)
    df["gap"] = (df["target_score"] - df["baseline_score"]).clip(lower=0.0).round(1)
    palette = CHART_PALETTE_DARK if get_theme_mode() == "dark" else CHART_PALETTE

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Current Baseline (%)", x=df["subject_name"], y=df["baseline_score"], marker_color=palette[0]))
    fig.add_trace(go.Bar(name="Target Score (%)", x=df["subject_name"], y=df["target_score"], marker_color=palette[2]))
    fig.update_layout(barmode="group", title="Subject Mastery Progression vs. Target", yaxis_title="Score (%)", height=360)
    style_plotly_chart(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Subject Mastery & Hours Breakdown")
    display_df = df[["subject_name", "topic_focus", "baseline_score", "target_score", "gap", "priority_weight", "hours_completed", "status"]].rename(
        columns={
            "subject_name": "Subject",
            "topic_focus": "Topic Focus",
            "baseline_score": "Baseline (%)",
            "target_score": "Target (%)",
            "gap": "Gap (%)",
            "priority_weight": "Priority (1-5)",
            "hours_completed": "Hours Logged",
            "status": "Status",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.divider()
    from ui.mastery_map import render_topic_mastery_roadmap_view
    render_topic_mastery_roadmap_view(profile=profile, subjects=subjects, db_path=db_path)

    st.divider()
    st.markdown("##### 📺 Curated Video Tutorials & Personal Revision Notes")

    @st.cache_data(ttl=3600, show_spinner=False)
    def _cached_subject_tutorials(subj_name: str, topic_focus: str) -> Dict[str, Any]:
        from src.integrations.youtube_client import search_youtube_lessons
        return search_youtube_lessons(query=topic_focus or subj_name, subject=subj_name, max_results=3)

    from src.integrations.youtube_client import list_video_study_notes, upsert_video_study_note

    user_email = str(profile.get("profile_key") or "local_learner").strip().lower()
    subj_map = {str(s["subject_name"]): str(s.get("topic_focus") or s["subject_name"]) for s in subjects}
    sel_vid_subj = st.selectbox("Select Subject for Video Lessons", list(subj_map.keys()), key="vid_subj_select")
    sel_vid_topic = subj_map.get(sel_vid_subj, sel_vid_subj)

    yt_res = _cached_subject_tutorials(sel_vid_subj, sel_vid_topic)
    saved_notes = {
        str(n["video_id"]): n
        for n in list_video_study_notes(user_email=user_email, subject=sel_vid_subj, db_path=db_path)
    }

    for idx, vid in enumerate(yt_res.get("items", [])[:3]):
        vid_id = str(vid.get("video_id") or f"fallback_{sel_vid_subj}_{idx}")
        vid_title = str(vid.get("title") or "Video Lesson")
        existing_note = saved_notes.get(vid_id, {})
        with st.container(border=True):
            st.markdown(
                f"**{html.escape(vid_title)}** — *{html.escape(str(vid.get('channel_title', 'YouTube')))}* "
                f"([Watch on YouTube]({vid.get('url', '')}))"
            )
            if vid.get("embed_url"):
                st.video(vid["url"])
            with st.form(f"vid_note_form_{idx}_{vid_id}"):
                watched_val = st.checkbox(
                    "Watched ✅",
                    value=bool(int(existing_note.get("watched") or 0)),
                    key=f"vn_watch_{idx}_{vid_id}",
                )
                note_val = st.text_area(
                    "Personal Revision Notes",
                    value=str(existing_note.get("notes") or ""),
                    height=75,
                    key=f"vn_txt_{idx}_{vid_id}",
                    placeholder="Key formulas, takeaways, or timestamps to revisit...",
                )
                if st.form_submit_button("Save Video Progress & Notes", use_container_width=True):
                    upsert_video_study_note(
                        user_email=user_email,
                        subject=sel_vid_subj,
                        topic=sel_vid_topic,
                        video_id=vid_id,
                        video_title=vid_title,
                        watched=watched_val,
                        notes=note_val,
                        db_path=db_path,
                    )
                    st.toast("Saved video progress & revision notes!", icon="📝")
                    st.rerun()


@st.fragment
def _render_what_if_study_simulator_fragment(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    streak_days: int,
    quiz_accuracy_pct: Optional[float],
) -> None:
    """Interactive @st.fragment What-If Study Simulator without full-page reloads."""
    st.markdown("##### 🔮 Interactive What-If Study Simulator")
    sim_hours = st.slider(
        "Daily Study Hours",
        min_value=1.0,
        max_value=10.0,
        value=float(profile.get("daily_hours", 3.0) or 3.0),
        step=0.5,
        key="whatif_frag_hours",
    )
    sim_practice = st.slider(
        "Practice Quiz Sessions / Week",
        min_value=0,
        max_value=14,
        value=4,
        step=1,
        key="whatif_frag_practice",
    )
    sim_weak_focus = st.slider(
        "Weak-Topic Focus Allocation (%)",
        min_value=20,
        max_value=90,
        value=60,
        step=5,
        key="whatif_frag_weak_focus",
    )

    sim_res = simulate_personal_study_what_if(
        profile=profile,
        subjects=subjects,
        daily_hours=sim_hours,
        practice_sessions_per_week=sim_practice,
        weak_topic_focus_pct=sim_weak_focus,
        quiz_accuracy_pct=quiz_accuracy_pct,
        streak_days=streak_days,
    )
    c1, c2 = st.columns(2)
    with c1:
        st.metric(
            "Projected Readiness Score",
            f"{sim_res['projected_score']:.1f}%",
            delta=f"{sim_res['score_delta']:+.1f}% vs baseline",
        )
    with c2:
        st.metric(
            "Weekly Focus Budget",
            f"{sim_res['weekly_study_hours']:.1f} hrs",
            delta=f"{sim_res['weak_topic_hours']:.1f}h on weak topics",
        )
    st.caption(f"Projected Standing: **{sim_res['projected_standing']}** — {sim_res['updated_target_note']}")


def render_smart_timetable_and_goals_view(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """View 3: Smart Timetable & Goals — Weekly Adaptive Roadmap, Planned vs Actual Hours, Goals & What-If Simulator."""
    section_header("🗓️ Smart Timetable & Goals", "Weekly adaptive roadmap, planned vs. actual hours, and What-If study simulator.")

    ctx = _get_learner_habit_and_quiz_context(profile, db_path=db_path)
    habit = ctx["habit"]
    streak_days = int(habit.get("current_streak_days", 0))
    days_left = days_until_deadline(profile.get("target_deadline"))

    c1, c2 = st.columns([1.25, 1.0], gap="large")
    with c1:
        st.markdown("##### 📅 Weekly Adaptive Roadmap")
        roadmap = generate_weekly_adaptive_roadmap(profile, subjects, db_path=db_path)
        if roadmap:
            st.dataframe(pd.DataFrame(roadmap), use_container_width=True, hide_index=True)
        else:
            empty_state("No roadmap generated", "Add subjects in My Study Profile & Goals to build your weekly roadmap.")

        # Planned vs Actual Hours chart
        if subjects:
            palette = CHART_PALETTE_DARK if get_theme_mode() == "dark" else CHART_PALETTE
            daily_hrs = float(profile.get("daily_hours", 3.0) or 3.0)
            planned_per_subj = round((daily_hrs * 7.0) / max(1, len(subjects)), 1)
            sdf = pd.DataFrame(subjects)
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Planned Weekly Hrs", x=sdf["subject_name"], y=[planned_per_subj] * len(sdf), marker_color=palette[1]))
            fig.add_trace(go.Bar(name="Logged Hours", x=sdf["subject_name"], y=sdf["hours_completed"], marker_color=palette[0]))
            fig.update_layout(barmode="group", title="Planned Weekly Budget vs. Logged Study Hours", yaxis_title="Hours", height=320)
            style_plotly_chart(fig)
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("##### ⏳ Target Deadline & Milestone Tracker")
        if days_left is not None and days_left >= 0:
            st.metric("Time Remaining", f"{days_left} days", delta=f"Target: {profile.get('target_deadline')}")
        else:
            st.info("Set a future target deadline in My Study Profile & Goals.")

        sid = str(profile.get("profile_key") or "local_learner").strip().upper()
        with st.form("personal_goal_quick_form", clear_on_submit=True):
            g_type = st.selectbox("Goal Type", ["marks", "study_hours"], key="pg_type")
            g_subj = st.text_input("Subject Tag (optional)", placeholder="e.g., DSA")
            g_target = st.number_input("Target Value (% or hrs/wk)", min_value=1.0, max_value=100.0, value=85.0)
            if st.form_submit_button("Add Milestone Goal", use_container_width=True):
                set_student_goal(
                    student_id=sid,
                    goal_type=g_type,
                    target_value=float(g_target),
                    subject_code=g_subj or None,
                    current_value=float(habit.get("weekly_minutes", 0)) / 60.0 if g_type == "study_hours" else 65.0,
                    db_path=db_path,
                )
                st.toast("Milestone goal added!", icon="🎯")
                st.rerun()

        goals = list_student_goals(student_id=sid, db_path=db_path)
        if goals:
            for g in goals[:4]:
                st.caption(f"🎯 **{g['goal_type']}** ({g.get('subject_code') or 'Overall'}): {g['current_value']} / {g['target_value']} [{g['status']}]")

        st.divider()
        _render_what_if_study_simulator_fragment(
            profile=profile,
            subjects=subjects,
            streak_days=streak_days,
            quiz_accuracy_pct=ctx["quiz_accuracy_pct"],
        )

        from src.calendar_export import (
            build_weekly_printable_html,
            build_weekly_schedule_csv,
            generate_study_schedule_ics,
        )

        st.divider()
        st.markdown("##### 📥 Calendar (`.ics`) & Schedule Export")
        todays_blocks = build_todays_study_blocks(profile, subjects, db_path=db_path)
        pdf_bytes = generate_personal_study_plan_pdf(
            profile=profile,
            subjects=subjects,
            todays_blocks=todays_blocks,
            weekly_roadmap=roadmap,
            habit_summary=habit,
        )
        csv_text = build_weekly_schedule_csv(
            profile=profile,
            subjects=subjects,
            weekly_roadmap=roadmap,
            todays_blocks=todays_blocks,
        )
        ics_text = generate_study_schedule_ics(
            profile=profile,
            weekly_roadmap=roadmap,
            todays_blocks=todays_blocks,
        )
        printable_html = build_weekly_printable_html(
            profile=profile,
            weekly_roadmap=roadmap,
            todays_blocks=todays_blocks,
        )
        ex_c1, ex_c2 = st.columns(2)
        with ex_c1:
            st.download_button(
                "📅 Download Study Schedule (.ics)",
                data=ics_text.encode("utf-8"),
                file_name="edutrack_study_schedule.ics",
                mime="text/calendar",
                use_container_width=True,
                key="dl_personal_plan_ics",
            )
            st.download_button(
                "📄 Download PDF Report",
                data=pdf_bytes,
                file_name="edutrack_personal_study_plan.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="dl_personal_plan_pdf",
            )
        with ex_c2:
            st.download_button(
                "🖨️ Printable HTML Schedule",
                data=printable_html.encode("utf-8"),
                file_name="edutrack_weekly_schedule.html",
                mime="text/html",
                use_container_width=True,
                key="dl_personal_plan_html",
            )
            st.download_button(
                "📊 Download CSV Plan",
                data=csv_text.encode("utf-8"),
                file_name="edutrack_personal_study_plan.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_personal_plan_csv",
            )


def render_practice_and_code_lab_view(
    profile: Dict[str, Any],
    db_path: Union[str, Path],
) -> None:
    """View 4: Practice & Code Lab — topic-wise quizzes, personal PDF notes, and multi-language code runner."""
    section_header("🧪 Practice & Code Lab", "Topic-wise quizzes (MCQ, numerical, code trace), personal notes, and live code runner.")

    tab_quiz, tab_mock, tab_mistakes, tab_code, tab_notes = st.tabs(
        [
            "📝 Topic-Wise Practice Quizzes",
            "⏱️ Timed Mock Exam",
            "📓 Mistake Notebook",
            "💻 Multi-Language Code Lab",
            "🗂️ My Study Vault (PDFs & Links)",
        ]
    )

    with tab_quiz:
        try:
            from src.exam_prep import grade_quiz_submission, list_questions, list_topics, record_quiz_attempt
            topics = list_topics()
            if not topics:
                st.info("No quiz topics available.")
            else:
                sel_topic = st.selectbox("Select Practice Topic", topics, key="personal_quiz_topic")
                questions = list_questions(topic=sel_topic, limit=5)
                if not questions:
                    st.info("No questions available for this topic yet.")
                else:
                    with st.form("personal_practice_quiz_form"):
                        answers: Dict[int, str] = {}
                        for idx, q in enumerate(questions, 1):
                            st.markdown(f"**Q{idx}. [{q['question_type'].upper()}]** {q['prompt']}")
                            if q["question_type"] == "mcq" and q.get("options"):
                                answers[q["id"]] = st.radio(
                                    f"Select answer for Q{idx}",
                                    q["options"],
                                    key=f"pq_ans_{q['id']}",
                                    label_visibility="collapsed",
                                )
                            else:
                                answers[q["id"]] = st.text_input(
                                    f"Your answer for Q{idx}",
                                    key=f"pq_txt_{q['id']}",
                                    placeholder="Enter exact numerical value or output",
                                )
                        if st.form_submit_button("Check Answers & Sync to Planner", type="primary", use_container_width=True):
                            graded = grade_quiz_submission(questions, answers)
                            profile_key = str(profile.get("profile_key", "local_learner")).strip().lower()
                            record_quiz_attempt(
                                student_id=profile_key.upper(),
                                topic=sel_topic,
                                mode="Practice",
                                score=float(graded["score"]),
                                total=float(graded["total"]),
                                duration_sec=0,
                                db_path=db_path,
                            )
                            fb = record_quiz_feedback_to_subjects(
                                profile_key=profile_key,
                                topic=sel_topic,
                                score_pct=float(graded["pct"]),
                                db_path=db_path,
                            )
                            st.success(f"Score: **{graded['score']}/{graded['total']} ({graded['pct']:.1f}%)**")
                            if fb and fb.get("flagged_weak"):
                                st.warning(
                                    f"🔁 Weak-topic alert: **{fb['subject']['subject_name']}** priority was automatically boosted in your study planner."
                                )
                            q_lookup = {int(q["id"]): q for q in questions}
                            for d in graded.get("details", []):
                                icon = "✅" if d["is_correct"] else "❌"
                                st.markdown(f"{icon} **Q{d['question_id']}:** {d.get('explanation', '')}")
                                if not d["is_correct"]:
                                    try:
                                        from src.spaced_repetition import record_mistake
                                        q_obj = q_lookup.get(int(d["question_id"]), {})
                                        record_mistake(
                                            user_id=profile_key,
                                            subject=sel_topic,
                                            topic=sel_topic,
                                            question_text=str(q_obj.get("prompt") or f"Question #{d['question_id']}"),
                                            user_answer=str(answers.get(d["question_id"], "")),
                                            correct_answer=str(d.get("correct_answer") or q_obj.get("answer") or ""),
                                            explanation=str(d.get("explanation") or ""),
                                            db_path=db_path,
                                        )
                                    except Exception:
                                        pass
        except Exception as err:
            st.warning(f"Quiz module unavailable: {type(err).__name__}")

    with tab_mock:
        try:
            from ui.mock_exam import render_mock_exam_simulator_view
            render_mock_exam_simulator_view(profile=profile, db_path=db_path)
        except Exception as err:
            st.warning(f"Mock Exam error: {type(err).__name__}")

    with tab_mistakes:
        try:
            from src.spaced_repetition import get_due_mistakes, list_all_mistakes, review_mistake

            profile_key = str(profile.get("profile_key", "local_learner")).strip().lower()
            due_list = get_due_mistakes(profile_key, db_path=db_path)
            all_mistakes = list_all_mistakes(profile_key, db_path=db_path)
            st.caption(f"Due for review today: **{len(due_list)}** | Total tracked in Mistake Notebook: **{len(all_mistakes)}**")

            if not due_list:
                st.success("🎉 Zero mistakes due today! Keep practicing quizzes or Code Lab to stay sharp.")
            else:
                for item in due_list:
                    mid = int(item["id"])
                    with st.container(border=True):
                        st.markdown(
                            f"**Box {item['mastery_box']}/4** • `{html.escape(str(item['subject']))}` — "
                            f"{html.escape(str(item.get('topic') or 'Review'))}"
                        )
                        st.markdown(html.escape(str(item["question_text"])))
                        with st.form(f"mistake_review_form_{mid}"):
                            ans_in = st.text_input("Your Re-Attempt Answer", key=f"mr_ans_{mid}")
                            if st.form_submit_button("Check & Update Schedule", type="primary"):
                                rev = review_mistake(mid, user_id=profile_key, attempted_answer=ans_in, db_path=db_path)
                                if rev["is_correct"]:
                                    st.success(
                                        f"✅ Correct! Promoted to **Box {rev['new_box']}** "
                                        f"(next review in {rev['interval_days']} day(s) on {rev['next_review_date']})."
                                    )
                                else:
                                    st.error(
                                        f"❌ Not quite. Reset to **Box 1** (next review tomorrow). "
                                        f"Expected: `{item['correct_answer']}` — {item.get('explanation', '')}"
                                    )
                                st.rerun()
        except Exception as err:
            st.warning(f"Mistake Notebook error: {type(err).__name__}")

    with tab_code:
        render_code_editor_view(
            student_id=str(profile.get("profile_key", "local_learner")).upper(),
            db_path=db_path,
        )

    with tab_notes:
        try:
            from ui.study_vault import render_study_vault_view
            render_study_vault_view(profile=profile, db_path=db_path)
        except Exception as err:
            st.warning(f"Study Vault error: {type(err).__name__}")


def render_personal_ai_coach_view(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """View 5: Personal AI Study Coach (Gemini) — 1-on-1 AI tutor & study strategist."""
    section_header("🤖 Personal AI Study Coach (Gemini)", "1-on-1 AI tutor and study strategist grounded in your subjects, quizzes & schedule.")

    days_left = days_until_deadline(profile.get("target_deadline"))
    todays_blocks = build_todays_study_blocks(profile, subjects, db_path=db_path) if db_path else []
    recent_quizzes: List[Dict[str, Any]] = []
    if db_path:
        try:
            from src.exam_prep import list_quiz_attempts
            recent_quizzes = list_quiz_attempts(
                student_id=str(profile.get("profile_key", "local_learner")).upper(),
                limit=5,
                db_path=db_path,
            )
        except Exception:
            pass

    recent_blockers: List[Dict[str, Any]] = []
    if db_path:
        try:
            from src.daily_reflection import get_recent_blockers
            recent_blockers = get_recent_blockers(
                user_email=str(profile.get("profile_key", "local_learner")),
                db_path=db_path,
            )
        except Exception:
            pass

    render_personal_ai_study_coach(
        profile=profile,
        subjects=subjects,
        todays_blocks=todays_blocks,
        recent_quiz_attempts=recent_quizzes,
        days_remaining=days_left,
        recent_blockers=recent_blockers,
    )
