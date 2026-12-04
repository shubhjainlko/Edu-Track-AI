"""
ui/study_planner.py - Personalized Learning & Study Planner View for Edu Track AI.

Powered by src/recommendations.py and src/prediction.py.
Features:
1. Student selector (or logged-in student's personal profile view).
2. Ranked Weak Topics with priority badge (High, Medium, Low) and diagnostic reasons.
3. Recommended Practice Questions (Tiered: Foundational, Intermediate, Exam-level) & Video Lectures.
4. Daily Study Timetable with balanced focus blocks (Deep Concept, Problem Solving, Active Recall).
5. Quantitative Weekly Improvement Targets (Score targets, practice targets, attendance threshold).
6. Interactive Before & After Progress Tracker with trajectory classification (Improving, Steady, Needs Intervention)
   and metric deltas.
"""

import html
from pathlib import Path
from typing import Optional, Dict, Any, List
import pandas as pd
import streamlit as st

from src.db import get_connection, get_db_path
from src.student_manager import get_all_students
from src.academic_manager import calculate_marks_summary, calculate_attendance_summary
from src.prediction import predict_student_profile
from src.recommendations import (
    identify_weak_topics,
    recommend_learning_resources,
    generate_daily_study_timetable,
    generate_weekly_targets,
    compare_progress_after_recommendations,
    build_recommendation_plan
)
from src.integrations.youtube_client import search_youtube_lessons
from src.resilience import safe_dict, safe_float, safe_get, tab_error_boundary
from ui.study_habits_widget import render_study_habit_widget


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_youtube_lessons(subject: str, topic: str, max_results: int = 3) -> Dict[str, Any]:
    """Cached wrapper around YouTube Data API v3 lesson search."""
    return search_youtube_lessons(query=topic, subject=subject, max_results=max_results)


def _load_students_dataframe(db_path: Optional[Path] = None) -> pd.DataFrame:
    """Load all students into a DataFrame from SQLite or CSV fallback."""
    resolved_db = Path(db_path) if db_path else get_db_path()
    students = get_all_students(db_path=resolved_db)
    if students:
        return pd.DataFrame(students)
    csv_file = Path(__file__).resolve().parent.parent / "dataset" / "students.csv"
    if csv_file.exists():
        return pd.read_csv(csv_file)
    return pd.DataFrame()


def render_study_planner_view(
    db_path: Optional[Path] = None,
    default_student_id: Optional[str] = None,
    is_student_mode: bool = False
) -> None:
    """
    Render the comprehensive Personalized Learning & Study Planner view.

    Args:
        db_path: Optional path to SQLite database.
        default_student_id: Optional active student ID pre-selected (e.g. from Student role).
        is_student_mode: Whether the view is rendered in Student portal mode.
    """
    st.subheader("🎯 Personalized Learning & Adaptive Study Planner")
    st.markdown(
        "Tailored diagnostic recovery plans, progressive practice questions, curated video lectures, "
        "and structured daily study timetables to systematically overcome academic challenges."
    )

    df_students = _load_students_dataframe(db_path=db_path)
    if df_students.empty:
        st.warning("⚠️ No student records available to generate recommendations. Please seed the database.")
        return

    # Student Selection Flow
    if is_student_mode and default_student_id:
        selected_student_id = default_student_id
        student_row_matches = df_students[df_students["student_id"] == selected_student_id]
        if not student_row_matches.empty:
            student_dict = student_row_matches.iloc[0].to_dict()
        else:
            student_dict = df_students.iloc[0].to_dict()
            selected_student_id = safe_get(student_dict, "student_id", default_student_id)
    else:
        # Build student select list
        student_options = []
        id_index = 0
        for idx, (_, r) in enumerate(df_students.iterrows()):
            s_id = r.get("student_id", "")
            s_name = r.get("name") or r.get("full_name") or "Student"
            student_options.append(f"{s_id} — {s_name}")
            if default_student_id and s_id == default_student_id:
                id_index = idx

        sel_item = st.selectbox(
            "Select Student Profile to View / Customize Learning Plan:",
            student_options,
            index=id_index
        )
        selected_student_id = sel_item.split(" — ")[0] if sel_item else safe_get(df_students.iloc[0].to_dict(), "student_id", "")
        sel_matches = df_students[df_students["student_id"] == selected_student_id]
        student_dict = sel_matches.iloc[0].to_dict() if not sel_matches.empty else df_students.iloc[0].to_dict()

    # Generate or retrieve recommendation plan
    with st.spinner("Compiling personalized recovery plan and diagnostic targets..."):
        rec_plan = safe_dict(build_recommendation_plan(student_dict, target_horizon_weeks=2))

    # Student Header Banner
    st.markdown(
        f"### 👤 Student: **{safe_get(rec_plan, 'full_name', 'Student')}** (`{selected_student_id}`) "
        f"| Department: `{safe_get(student_dict, 'department', 'General') or 'General'}` "
        f"| Semester: `{safe_get(student_dict, 'semester', 1) or 1}`"
    )
    st.caption(
        "💡 **Assistive Decision-Support Guidance:** Personalized learning plans, weakness diagnoses, "
        "and timetables are designed to guide formative study interventions collaboratively with educators, "
        "not as punitive or rigid mandates."
    )

    # Core Telemetry KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Attendance Rate", f"{safe_float(safe_get(student_dict, 'attendance_pct', 0.0), 0.0):.1f}%")
    k2.metric("Assignment Score", f"{safe_float(safe_get(student_dict, 'assignment_avg', 0.0), 0.0):.1f}%")
    k3.metric("Predicted Marks", f"{safe_float(safe_get(rec_plan, 'predicted_marks', 0.0), 0.0):.1f}%")
    priority_level = str(safe_get(rec_plan, "priority_level", "Medium") or "Medium")
    k4.metric("Support Priority", priority_level)

    st.info(rec_plan.get("executive_summary", ""))

    # Tabbed Navigation across Recommendation Components
    t_weakness, t_resources, t_timetable, t_targets, t_tracker = st.tabs([
        "🔍 Diagnosed Weak Topics",
        "📚 Curated Practice & Video Lessons",
        "📅 Daily Study Timetable",
        "🎯 Weekly Targets & Milestones",
        "📊 Before / After Progress Comparison",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: Diagnosed Weak Topics
    # -------------------------------------------------------------------------
    with t_weakness:
      with tab_error_boundary("Diagnosed Weak Topics", context="ui.study_planner.weak_topics"):
        st.markdown("#### 🔍 Prioritized Conceptual Weaknesses")
        st.caption(
            "Identified using continuous assessment telemetry, low score thresholds (<50% High, <70% Medium), "
            "and statutory attendance risks (<70%). Ranked by urgency."
        )

        weak_topics = rec_plan.get("weak_topics", [])
        if not weak_topics:
            st.success("🎉 No acute conceptual weaknesses detected! Student is performing well above risk thresholds.")
        else:
            for idx, wt in enumerate(weak_topics, 1):
                prio = wt.get("priority", "Medium")
                prio_color = "#EF4444" if prio == "High" else "#F59E0B" if prio == "Medium" else "#10B981"
                safe_prio = html.escape(str(prio), quote=True)
                safe_subj = html.escape(str(wt.get("subject", "")), quote=True)
                safe_topic = html.escape(str(wt.get("topic", "")), quote=True)
                safe_reason = html.escape(str(wt.get("reason", "")), quote=True)

                with st.container():
                    st.markdown(
                        f"<div style='border-left: 5px solid {prio_color}; padding: 12px; margin-bottom: 12px; background: #fdfdfd; border-radius: 6px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);'>"
                        f"<span style='float: right; background: {prio_color}25; color: {prio_color}; font-weight: bold; padding: 2px 8px; border-radius: 12px;'>Priority: {safe_prio}</span>"
                        f"<h4 style='margin: 0 0 6px 0;'>#{idx}. {safe_subj}: <strong>{safe_topic}</strong></h4>"
                        f"<p style='margin: 0; color: #4B5563;'>• <strong>Current Mastery:</strong> {wt.get('current_score_pct', 0.0):.1f}% &nbsp;|&nbsp; <strong>Diagnostic Reason:</strong> {safe_reason}</p>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

    # -------------------------------------------------------------------------
    # TAB 2: Curated Practice & Video Lessons
    # -------------------------------------------------------------------------
    with t_resources:
      with tab_error_boundary("Curated Practice & Video Lessons", context="ui.study_planner.resources"):
        st.markdown("#### 📚 Targeted Practice Questions & Video Lesson References")
        st.caption(
            "Tiered practice questions designed for progressive skill acquisition: "
            "Foundational (definitions/concepts) ➔ Intermediate (applied problems) ➔ Exam-Level (synthesis/rigor)."
        )

        learning_resources = rec_plan.get("learning_resources", [])
        if not learning_resources:
            st.info("No specific resources currently required for this profile.")
        else:
            for lr in learning_resources:
                st.markdown(f"### 📖 {lr.get('subject')}: **{lr.get('topic')}**")
                st.markdown(f"**Action Plan:** *{lr.get('study_action_plan', '')}*")

                col_vid, col_prac = st.columns([1, 1])
                with col_vid:
                    st.markdown("##### 📺 Curated Video Lecture & Reading")
                    st.write(f"**Lecture Topic:** {lr.get('video_title', 'Concept Deep Dive')}")
                    v_url = lr.get("video_url")
                    if v_url:
                        st.markdown(f"[▶️ Watch Recommended Lecture]({v_url})")
                    if lr.get("reading_ref"):
                        st.write(f"**Textbook Reference:** `{lr.get('reading_ref')}`")

                    yt_res = _cached_youtube_lessons(
                        subject=str(lr.get("subject") or ""),
                        topic=str(lr.get("topic") or ""),
                        max_results=3,
                    )
                    yt_items = lr.get("youtube_lessons") or yt_res.get("items", [])
                    if yt_items:
                        st.markdown("**🎥 YouTube Video Lessons:**")
                        for vid in yt_items[:3]:
                            ch = vid.get("channel_title")
                            ch_suffix = f" — *{ch}*" if ch else ""
                            st.markdown(f"- [{vid.get('title', 'Video Lesson')}]({vid.get('url')}){ch_suffix}")

                with col_prac:
                    st.markdown("##### 📝 Progressive Practice Problem Sets")
                    sets = lr.get("practice_question_sets", {})

                    with st.expander("🟢 Tier 1: Foundational Practice", expanded=True):
                        for q in sets.get("foundational", []):
                            st.write(f"• {q}")

                    with st.expander("🟡 Tier 2: Intermediate Problem Solving"):
                        for q in sets.get("intermediate", []):
                            st.write(f"• {q}")

                    with st.expander("🔴 Tier 3: Exam-Level Application"):
                        for q in sets.get("exam_level", []):
                            st.write(f"• {q}")

                st.markdown("---")

    # -------------------------------------------------------------------------
    # TAB 3: Daily Study Timetable
    # -------------------------------------------------------------------------
    with t_timetable:
      with tab_error_boundary("Daily Study Timetable", context="ui.study_planner.timetable"):
        st.markdown("#### 📅 6-Day Structured Study Timetable")
        st.caption(
            "Scientifically balanced study distribution allocating 50% time to Concept Mastery, "
            "35% to Guided Practice, and 15% to Active Recall without exceeding daily cognitive limits (max 5 hrs/day)."
        )

        timetable = rec_plan.get("daily_study_timetable", [])
        if not timetable:
            st.info("Study timetable not generated. Student may have no urgent weak topics.")
        else:
            for day_info in timetable:
                day_name = day_info.get("day", "Day")
                hrs = day_info.get("allocated_hours", 0.0)
                focus_topic = day_info.get("topic", "General Revision")
                focus_type = day_info.get("focus_type", "Standard Review")

                with st.expander(f"📌 {day_name} — {hrs} Hours Dedicated ({focus_topic})", expanded=True):
                    st.write(f"**Daily Focus Strategy:** `{focus_type}`")
                    for blk in day_info.get("study_blocks", []):
                        st.markdown(
                            f"• **{blk.get('block_name')}** ({blk.get('duration_minutes')} mins / {blk.get('allocated_hours')} hrs): "
                            f"{blk.get('activity')}"
                        )

    # -------------------------------------------------------------------------
    # TAB 4: Weekly Targets & Milestones
    # -------------------------------------------------------------------------
    with t_targets:
      with tab_error_boundary("Weekly Targets & Milestones", context="ui.study_planner.targets"):
        st.markdown("#### 🎯 Quantitative Weekly Milestones")
        st.caption("Concrete, achievable milestones across a 2-week learning horizon to measure recovery.")

        targets = rec_plan.get("weekly_targets", [])
        for tgt in targets:
            st.markdown(f"### {tgt.get('week_label', 'Week Target')}")
            col_t1, col_t2, col_t3 = st.columns(3)
            col_t1.metric(
                "Target Score Goal",
                f"{tgt.get('target_score_pct', 0.0)}%",
                delta=tgt.get("target_score_improvement", "+0.0%")
            )
            col_t2.metric(
                "Practice Questions Required",
                f"{tgt.get('practice_questions_target', 0)} Questions"
            )
            col_t3.metric(
                "Attendance Floor",
                f"{tgt.get('attendance_threshold_pct', 0.0)}%"
            )

            st.write(f"**Primary Objective:** {tgt.get('goal', '')}")
            st.write(f"**Success Criteria:** `{tgt.get('success_metric', '')}`")
            st.write("**Action Checklist:**")
            for action in tgt.get("action_items", []):
                st.write(f"- [ ] {action}")
            st.markdown("---")

    # -------------------------------------------------------------------------
    # TAB 5: Before / After Progress Comparison Tracker
    # -------------------------------------------------------------------------
    with t_tracker:
      with tab_error_boundary("Before / After Progress Comparison", context="ui.study_planner.tracker"):
        st.markdown("#### 📊 Before vs. After Progress Comparison Tracker")
        st.caption(
            "Evaluate intervention efficacy by comparing pre-recommendation baseline metrics "
            "against recent follow-up assessments."
        )

        # Baseline summary from student profile
        baseline_avg_score = safe_float(
            safe_get(student_dict, "final_exam_score", None)
            if safe_get(student_dict, "final_exam_score", None) is not None
            else safe_get(student_dict, "assignment_avg", 60.0),
            60.0,
        )
        baseline_att = safe_float(safe_get(student_dict, "attendance_pct", 75.0), 75.0)
        baseline_predicted = safe_float(safe_get(rec_plan, "predicted_marks", 60.0), 60.0)
        baseline_risk = f"{safe_get(rec_plan, 'priority_level', 'Medium') or 'Medium'} Risk"

        with st.expander("📝 Simulate Follow-Up / Re-Assessment Outcomes", expanded=True):
            st.write("Enter the student's post-intervention follow-up scores to compute progress trajectory:")
            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                followup_score = st.number_input(
                    "Follow-Up Average Score (%)",
                    min_value=0.0, max_value=100.0,
                    value=min(100.0, round(baseline_avg_score + 8.5, 1)),
                    step=0.5
                )
            with f_col2:
                followup_att = st.number_input(
                    "Follow-Up Attendance Rate (%)",
                    min_value=0.0, max_value=100.0,
                    value=min(100.0, round(baseline_att + 6.0, 1)),
                    step=0.5
                )
            with f_col3:
                followup_risk = st.selectbox(
                    "Follow-Up Assessed Risk Tier",
                    ["Low Risk", "Medium Risk", "High Risk"],
                    index=0 if baseline_risk == "High Risk" else (1 if baseline_risk == "Medium Risk" else 0)
                )

        baseline_summary = {
            "average_score": baseline_avg_score,
            "attendance_pct": baseline_att,
            "predicted_marks": baseline_predicted,
            "risk_tier": baseline_risk
        }

        follow_up_summary = {
            "average_score": followup_score,
            "attendance_pct": followup_att,
            "predicted_marks": min(100.0, followup_score + 2.0),
            "risk_tier": followup_risk
        }

        # Run comparison engine
        prog_result = compare_progress_after_recommendations(baseline_summary, follow_up_summary)

        st.markdown("##### 📈 Intervention Trajectory Analysis")
        traj = prog_result.get("trajectory", "Steady")
        badge_color = "#10B981" if traj == "Improving" else "#F59E0B" if traj == "Steady" else "#EF4444"
        safe_traj = html.escape(str(traj), quote=True)
        safe_summary = html.escape(str(prog_result.get("summary", "")), quote=True)

        st.markdown(
            f"<div style='border: 2px solid {badge_color}; background-color: {badge_color}15; padding: 12px; border-radius: 8px; margin-bottom: 15px;'>"
            f"<h3 style='margin: 0; color: {badge_color};'>Student Trajectory: {safe_traj}</h3>"
            f"<p style='margin: 6px 0 0 0; font-size: 1rem;'>{safe_summary}</p>"
            f"</div>",
            unsafe_allow_html=True
        )

        # Delta Metrics Table
        deltas = prog_result.get("deltas", {})
        d1, d2, d3 = st.columns(3)
        d1.metric(
            "Average Score Delta",
            f"{followup_score:.1f}%",
            delta=f"{deltas.get('average_score', 0.0):+.1f}%"
        )
        d2.metric(
            "Attendance Delta",
            f"{followup_att:.1f}%",
            delta=f"{deltas.get('attendance_pct', 0.0):+.1f}%"
        )
        d3.metric(
            "Predicted Marks Delta",
            f"{follow_up_summary['predicted_marks']:.1f}%",
            delta=f"{deltas.get('predicted_marks', 0.0):+.1f}%"
        )

        with st.expander("📋 Detailed Comparison Telemetry"):
            comp_df = pd.DataFrame([
                {
                    "Metric": "Average Score (%)",
                    "Before (Baseline)": baseline_avg_score,
                    "After (Follow-Up)": followup_score,
                    "Net Delta": f"{deltas.get('average_score', 0.0):+.2f}%"
                },
                {
                    "Metric": "Attendance Rate (%)",
                    "Before (Baseline)": baseline_att,
                    "After (Follow-Up)": followup_att,
                    "Net Delta": f"{deltas.get('attendance_pct', 0.0):+.2f}%"
                },
                {
                    "Metric": "Risk Classification",
                    "Before (Baseline)": baseline_risk,
                    "After (Follow-Up)": followup_risk,
                    "Net Delta": f"{baseline_risk} ➔ {followup_risk}"
                }
            ])
            st.table(comp_df)

    # -------------------------------------------------------------------------
    # Study Habit & Streak Check-In Widget
    # -------------------------------------------------------------------------
    st.markdown("---")
    suggested_topic = None
    weak_list = safe_get(rec_plan, "weak_topics", []) or []
    if weak_list:
        suggested_topic = safe_get(weak_list[0], "topic")
    with tab_error_boundary("Study Habit & Streak Check-In", context="ui.study_planner.study_habits"):
        render_study_habit_widget(
            student_id=selected_student_id,
            weekly_target_minutes=600,
            db_path=db_path,
            default_topic=suggested_topic,
        )
