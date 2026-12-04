"""
ui/pages/student_portal.py - Calm, Encouraging Student Learning Dashboard for Edu Track AI.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from src.academic_manager import get_faculty_records
    from src.prediction import predict_student_profile
    from src.recommendations import generate_spaced_repetition_plan, simulate_student_what_if
    from src.reports import build_escaped_html_summary_report, build_sanitized_summary_csv
    from src.resilience import safe_dict, safe_float, safe_get, tab_error_boundary
    from ui.components.primitives import (
        empty_state,
        info_callout,
        kpi_card,
        progress_bar,
        progress_ring,
        section_header,
        status_chip,
        student_profile_header,
    )
    from ui.study_habits_widget import render_study_habit_widget
    from ui.theme import CHART_PALETTE, CHART_PALETTE_DARK, get_theme_mode, style_plotly_chart
except ImportError:
    from academic_manager import get_faculty_records
    from prediction import predict_student_profile
    from recommendations import generate_spaced_repetition_plan, simulate_student_what_if
    from reports import build_escaped_html_summary_report, build_sanitized_summary_csv
    from resilience import safe_dict, safe_float, safe_get, tab_error_boundary
    from components.primitives import (
        empty_state,
        info_callout,
        kpi_card,
        progress_bar,
        progress_ring,
        section_header,
        status_chip,
        student_profile_header,
    )
    from study_habits_widget import render_study_habit_widget
    from theme import CHART_PALETTE, CHART_PALETTE_DARK, get_theme_mode, style_plotly_chart


def _plain_language_risk_note(risk_tier: str, att_pct: float) -> str:
    """Translate risk tier into supportive, non-judgmental plain language."""
    low = str(risk_tier or "").lower()
    if "high" in low:
        return (
            f"Your current indicators suggest you could benefit from extra support right now "
            f"(attendance is {att_pct:.1f}%). Focusing on upcoming classes and your top weak topic this week will make a big difference."
        )
    if "medium" in low or "moderate" in low:
        return (
            f"You are on a steady track with a few areas to strengthen (attendance: {att_pct:.1f}%). "
            "Consistent weekly practice and timely assignment submissions will keep you comfortably ahead."
        )
    return (
        f"You are in strong academic standing (attendance: {att_pct:.1f}%). "
        "Keep up your study streak and challenge yourself with exam-level synthesis problems."
    )


def render_student_dashboard_page(
    student_data: Dict[str, Any],
    plan: Dict[str, Any],
    active_student_id: str,
    db_path: Path,
) -> None:
    """Render the redesigned Student Personal Academic Dashboard."""
    student_data = safe_dict(student_data)
    plan = safe_dict(plan)
    pred = safe_dict(predict_student_profile(student_data))
    risk_tier = str(safe_get(pred, "risk_tier", "Low Risk") or "Low Risk")
    pred_marks = safe_float(safe_get(pred, "predicted_marks", safe_get(student_data, "final_exam_score", 70.0)), 70.0)
    actual_avg = safe_float(safe_get(student_data, "assignment_avg", 65.0), 65.0)
    att_pct = safe_float(safe_get(student_data, "attendance_pct", 75.0), 75.0)

    student_profile_header(
        name=str(plan.get("full_name") or student_data.get("full_name") or "Student"),
        student_id=active_student_id,
        department=str(student_data.get("department") or "CSE"),
        semester=student_data.get("semester", 4),
        section=student_data.get("section"),
        risk_level=risk_tier,
    )

    info_callout("info", _plain_language_risk_note(risk_tier, att_pct))

    try:
        from src.prediction import explain_risk_prediction
        exp_stu = explain_risk_prediction(student_data)
        with st.expander("🔍 Top 3 Factors Driving Your Academic Risk Standing", expanded=False):
            for idx, r in enumerate(exp_stu.get("top_reasons", []), start=1):
                arrow = "🔺" if r["direction"] == "increasing_risk" else "🟢"
                st.markdown(f"{idx}. {arrow} **{r['label']}**: {r['explanation']}")
            st.caption(exp_stu.get("decision_support_note", ""))
    except Exception:
        pass

    # Row 1: Attendance Ring + Core KPIs
    ring_col, k1_col, k2_col, k3_col = st.columns([1.0, 1.2, 1.2, 1.2])
    with ring_col:
        with st.container(border=True):
            progress_ring(att_pct, label="Class Attendance")
    with k1_col:
        kpi_card("Predicted Exam", f"{pred_marks:.1f}%", f"vs Assignment {actual_avg:.1f}%", icon="🎯", trend="up" if pred_marks >= actual_avg else "neutral")
    with k2_col:
        kpi_card("Learning Archetype", str(pred.get("archetype_name", "Steady Core")), f"Cluster {pred.get('cluster_id', 0)}", icon="🧭", trend="neutral")
    with k3_col:
        kpi_card("Support Priority", str(plan.get("priority_level", "Balanced")), f"Focus: {plan.get('subject', 'Core')}", icon="📌", trend="warning" if plan.get("priority_level") == "High" else "up")

    # Row 2: Recorded Assessment Standing & Strengths/Weaknesses Chart
    stu_fac = get_faculty_records(student_id=active_student_id, db_path=db_path)
    exam_latest: Dict[str, str] = {}
    subj_scores: Dict[str, List[float]] = {}
    for mr in stu_fac.get("marks_records", []):
        atype = mr.get("assessment_type")
        if atype in ("Mid-Sem", "End-Sem", "CCA") and atype not in exam_latest:
            exam_latest[atype] = f"{mr.get('marks_obtained', 0.0):.1f}/{mr.get('max_marks', 100.0):.0f}"
        scode = str(mr.get("subject_code") or "").strip()
        if scode and mr.get("percentage") is not None:
            subj_scores.setdefault(scode, []).append(float(mr["percentage"]))

    att_rows = stu_fac.get("attendance_records", [])
    att_pct_db = (
        f"{(sum(1 for a in att_rows if a.get('status') in ('Present', 'Late')) / len(att_rows) * 100.0):.1f}%"
        if att_rows
        else f"{att_pct:.1f}%"
    )

    col_left, col_right = st.columns([1.15, 1.0], gap="medium")
    with col_left:
        section_header("Subject Strengths & Focus Areas", "Average recorded percentage across your subjects.")
        if subj_scores:
            subjects = sorted(subj_scores.keys())
            avgs = [round(sum(subj_scores[s]) / len(subj_scores[s]), 1) for s in subjects]
            palette = CHART_PALETTE_DARK if get_theme_mode() == "dark" else CHART_PALETTE
            if len(subjects) >= 3:
                fig = go.Figure(
                    data=go.Scatterpolar(
                        r=avgs + [avgs[0]],
                        theta=subjects + [subjects[0]],
                        fill="toself",
                        line={"color": palette[0], "width": 2.5},
                        name="Subject Avg (%)",
                    )
                )
                fig.update_layout(polar={"radialaxis": {"visible": True, "range": [0, 100]}})
            else:
                fig = go.Figure(
                    data=go.Bar(x=subjects, y=avgs, marker_color=palette[0], name="Subject Avg (%)")
                )
            style_plotly_chart(fig, title="Subject Performance Profile", subtitle="Hover a subject to inspect average %", height=300)
            st.plotly_chart(fig, use_container_width=True)
            best_s = subjects[avgs.index(max(avgs))]
            weak_s = subjects[avgs.index(min(avgs))]
            st.caption(f"Summary: Strongest in **{best_s}** ({max(avgs):.1f}%); prioritize **{weak_s}** ({min(avgs):.1f}%).")
        else:
            empty_state("📚", "No subject exam records logged yet—your Mid-Sem/End-Sem/CCA chart will appear once faculty post marks.")

    with col_right:
        section_header("Recorded CIE / SEE Standing", "Latest Mid-Sem, End-Sem & CCA assessments.")
        e1, e2 = st.columns(2)
        with e1:
            kpi_card("Recorded Attendance", att_pct_db, icon="🗓️")
            st.write("")
            kpi_card("End-Sem", exam_latest.get("End-Sem", "Pending"), icon="📘")
        with e2:
            kpi_card("Mid-Sem", exam_latest.get("Mid-Sem", "Pending"), icon="📝")
            st.write("")
            kpi_card("CCA", exam_latest.get("CCA", "Pending"), icon="⚡")

    # Row 3: Personal What-If Simulator (@st.fragment)
    @st.fragment
    def _render_student_what_if_simulator() -> None:
        with tab_error_boundary("Personal What-If Simulator", context="ui.student_portal.what_if"):
            _render_student_what_if_inner()

    def _render_student_what_if_inner() -> None:
        with st.container(border=True):
            section_header("Personal What-If Simulator", "Preview how target attendance and upcoming scores influence your projected standing.")
            with st.form("student_what_if_form", clear_on_submit=False):
                w1, w2 = st.columns(2)
                with w1:
                    tgt_att = st.slider(
                        "Target Attendance (%)",
                        min_value=0.0,
                        max_value=100.0,
                        value=safe_float(safe_get(student_data, "attendance_pct", 75.0), 75.0),
                        step=0.5,
                        key=f"whatif_att_{active_student_id}",
                    )
                with w2:
                    tgt_assess = st.slider(
                        "Target Upcoming Assessment Score (%)",
                        min_value=0.0,
                        max_value=100.0,
                        value=safe_float(safe_get(student_data, "final_exam_score", 70.0), 70.0),
                        step=0.5,
                        key=f"whatif_assess_{active_student_id}",
                    )
                st.form_submit_button("Preview Decision-Support Estimate", type="primary")

            sim = safe_dict(simulate_student_what_if(student_data, tgt_att, tgt_assess))
            est_score = safe_float(safe_get(sim, "estimated_score_pct", 0.0), 0.0)
            score_delta = safe_float(safe_get(sim, "score_delta", 0.0), 0.0)
            est_tier = str(safe_get(sim, "estimated_risk_tier", "Medium Risk") or "Medium Risk")
            rec_hrs = safe_float(safe_get(sim, "recommended_weekly_hours", 8.0), 8.0)
            s1, s2, s3 = st.columns(3)
            with s1:
                kpi_card("Estimated Standing", f"{est_score:.1f}%", f"{score_delta:+.1f}% vs current", icon="📈", trend="up" if score_delta >= 0 else "down")
            with s2:
                kpi_card("Estimated Risk Tier", est_tier, icon="🛡️")
            with s3:
                kpi_card("Suggested Weekly Study", f"{rec_hrs:.0f} hrs/wk", icon="⏱️")
            st.caption(str(safe_get(sim, "updated_study_focus", "")))

    _render_student_what_if_simulator()

    # Row 4: Study Habit & Spaced-Repetition Checklist
    dw = safe_dict(safe_get(plan, "diagnosed_weakness", {}))
    with tab_error_boundary("Study Habit & Streak Check-In", context="ui.student_portal.study_habits"):
        render_study_habit_widget(
            student_id=active_student_id,
            weekly_target_minutes=600,
            db_path=db_path,
            default_topic=safe_get(dw, "topic"),
        )

    # Row 5: Downloadable Personal Summary Report
    personal_summary_rows = [{
        "student_id": active_student_id,
        "full_name": plan.get("full_name", ""),
        "subject": plan.get("subject", ""),
        "attendance_pct": att_pct_db,
        "mid_sem": exam_latest.get("Mid-Sem", "Pending"),
        "end_sem": exam_latest.get("End-Sem", "Pending"),
        "cca": exam_latest.get("CCA", "Pending"),
        "support_priority": plan.get("priority_level", "Medium"),
        "focus_topic": dw.get("topic", ""),
    }]
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "📥 Download My Summary (CSV)",
            data=build_sanitized_summary_csv(personal_summary_rows),
            file_name=f"edutrack_summary_{active_student_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "📄 Download My Summary (HTML)",
            data=build_escaped_html_summary_report(
                f"Edu Track AI — Personal Academic Summary ({active_student_id})",
                f"Student: {plan.get('full_name', '')} | Focus: {dw.get('topic', '')}",
                personal_summary_rows,
            ),
            file_name=f"edutrack_summary_{active_student_id}.html",
            mime="text/html",
            use_container_width=True,
        )

    try:
        from src.pdf_reports import generate_student_report_pdf
        pdf_bytes = generate_student_report_pdf(
            student_data,
            academic_records=stu_fac.get("marks_records", []),
            attendance_pct=att_pct,
            predicted_marks=pred_marks,
            risk_tier=risk_tier,
        )
        st.download_button(
            "📄 Download One-Click PDF Report Card",
            data=pdf_bytes,
            file_name=f"edutrack_report_card_{active_student_id}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    except Exception:
        pass

    st.markdown("---")
    section_header("My Target Goals & Progress", "Set personal targets for marks, attendance, or weekly study hours.")
    try:
        from src.goals import list_student_goals, set_student_goal, update_goal_progress

        stu_actor = {"role": "Student", "student_id": active_student_id}
        goals = list_student_goals(active_student_id, actor=stu_actor, db_path=db_path)
        for g in goals[:5]:
            g_dict = safe_dict(g)
            g_id = safe_get(g_dict, "id", "")
            g_type_lbl = str(safe_get(g_dict, "goal_type", "goal")).replace("_", " ").title()
            g_curr_val = safe_float(safe_get(g_dict, "current_value", 0.0), 0.0)
            g_tgt_val = safe_float(safe_get(g_dict, "target_value", 100.0), 100.0)
            g_status = str(safe_get(g_dict, "status", "Active") or "Active")
            progress_bar(
                safe_float(safe_get(g_dict, "progress_pct", 0.0), 0.0),
                label=f"{g_type_lbl} ({g_curr_val}/{g_tgt_val}) — {g_status}",
                variant="success" if g_status == "Achieved" else "brand",
            )
            with st.form(f"upd_goal_{g_id}", clear_on_submit=False):
                ug1, ug2 = st.columns([2, 1])
                with ug1:
                    new_cv = st.number_input("Current Progress", min_value=0.0, max_value=100.0, value=g_curr_val, key=f"gcv_{g_id}")
                with ug2:
                    if st.form_submit_button("Update Goal", use_container_width=True):
                        update_goal_progress(g_id, new_cv, actor=stu_actor, db_path=db_path)
                        st.rerun()

        with st.form(f"add_goal_form_{active_student_id}", clear_on_submit=True):
            ag1, ag2, ag3 = st.columns(3)
            with ag1:
                g_type = st.selectbox("Goal Type", ["marks", "attendance", "study_hours"], key="new_g_type")
            with ag2:
                g_target = st.number_input("Target Value", min_value=1.0, max_value=100.0, value=85.0, key="new_g_target")
            with ag3:
                g_curr = st.number_input("Starting Value", min_value=0.0, max_value=100.0, value=70.0, key="new_g_curr")
            g_note = st.text_input("Milestone Note (optional)", key="new_g_note")
            if st.form_submit_button("🎯 Set New Goal", type="primary"):
                set_student_goal(
                    active_student_id,
                    g_type,
                    g_target,
                    current_value=g_curr,
                    milestone_note=g_note,
                    actor=stu_actor,
                    db_path=db_path,
                )
                st.success("Goal saved!")
                st.rerun()
    except Exception:
        pass


def render_student_resources_cards(plan: Dict[str, Any]) -> None:
    """Render clean video & practice resource cards for the Student resources view."""
    section_header("Diagnosed Weak Topics & Curated Resources", "Structured video lessons and tiered practice questions.")
    plan_dict = safe_dict(plan)
    resources = safe_get(plan_dict, "learning_resources", []) or []
    if not resources:
        empty_state("🎥", "No weak-topic resource cards generated yet.")
        return

    for raw_lr in resources:
        lr = safe_dict(raw_lr)
        with st.container(border=True):
            st.markdown(f"#### {safe_get(lr, 'subject', 'Core')} — {safe_get(lr, 'topic', 'Topic')}")
            st.caption(str(safe_get(lr, "study_action_plan") or ""))

            r_col1, r_col2 = st.columns([1.1, 1.0])
            with r_col1:
                yt_list = lr.get("youtube_lessons") or []
                if yt_list:
                    for yt in yt_list[:2]:
                        vid = str(yt.get("video_id") or "").strip()
                        title = html.escape(str(yt.get("title") or "Video Lesson"))
                        ch = html.escape(str(yt.get("channel_title") or "YouTube"))
                        url = str(yt.get("url") or lr.get("video_url") or "#")
                        with st.container(border=True):
                            if vid:
                                st.image(f"https://img.youtube.com/vi/{vid}/hqdefault.jpg", use_container_width=True)
                            st.markdown(f"**{title}**")
                            st.markdown(f"{status_chip(ch, 'info')} {status_chip('Video Lesson', 'brand')}", unsafe_allow_html=True)
                            st.link_button("▶ Watch Lesson", url, use_container_width=True)
                else:
                    st.markdown(f"**{html.escape(str(lr.get('video_title') or 'Recommended Lecture'))}**")
                    st.link_button("▶ Watch Lecture", str(lr.get("video_url") or "https://youtube.com"), use_container_width=True)
                if safe_get(lr, "reading_ref"):
                    st.caption(f"Textbook Reference: {safe_get(lr, 'reading_ref', '')}")

            with r_col2:
                st.markdown("##### 📝 Progressive Practice Questions")
                p_sets = lr.get("practice_question_sets", {})
                for tier_name in ("foundational", "intermediate", "exam_level"):
                    with st.expander(f"{tier_name.replace('_', ' ').title()} Practice"):
                        for q in p_sets.get(tier_name, []):
                            st.write(f"• {q}")
