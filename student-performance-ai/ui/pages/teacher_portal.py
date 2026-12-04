"""
ui/pages/teacher_portal.py - Teacher / Faculty Cohort Overview, Charts, Fast Entry & Drill-Down.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from src.academic_manager import ALLOWED_ASSESSMENT_TYPES, list_subjects, upsert_faculty_exam_marks
    from src.db import log_audit_event
    from src.reports import build_escaped_html_summary_report, build_sanitized_summary_csv
    from src.resilience import tab_error_boundary
    from src.security.rbac import PERM_EXPORT_REPORTS, has_permission
    from ui.components.primitives import (
        empty_state,
        info_callout,
        kpi_card,
        progress_ring,
        risk_badge,
        section_header,
        student_profile_header,
    )
    from ui.theme import CHART_PALETTE, CHART_PALETTE_DARK, get_theme_mode, style_plotly_chart
except ImportError:
    from academic_manager import ALLOWED_ASSESSMENT_TYPES, list_subjects, upsert_faculty_exam_marks
    from db import log_audit_event
    from reports import build_escaped_html_summary_report, build_sanitized_summary_csv
    from resilience import tab_error_boundary
    from security.rbac import PERM_EXPORT_REPORTS, has_permission
    from components.primitives import (
        empty_state,
        info_callout,
        kpi_card,
        progress_ring,
        risk_badge,
        section_header,
        student_profile_header,
    )
    from theme import CHART_PALETTE, CHART_PALETTE_DARK, get_theme_mode, style_plotly_chart


def render_teacher_cohort_overview_page(
    df_students: pd.DataFrame,
    predict_batch_fn: Callable[[pd.DataFrame], pd.DataFrame],
    auth_user: Dict[str, Any],
    db_path: Path,
) -> None:
    """Render the redesigned Teacher Cohort Overview, Priority Queue, Charts, and Fast Entry."""
    info_callout(
        "info",
        "Assistive Decision-Support Guidance: Risk tiers and mark forecasts prioritize supportive advising—never punitive evaluations.",
    )

    with st.spinner("Evaluating cohort analytics..."):
        if "risk_tier" not in df_students.columns or "predicted_marks" not in df_students.columns:
            df_cohort = predict_batch_fn(df_students)
        else:
            df_cohort = df_students.copy()

    if df_cohort is None or df_cohort.empty:
        empty_state("👥", "No student cohort data available yet.")
        return

    total_students = len(df_cohort)
    high_risk_count = int((df_cohort["risk_tier"] == "High Risk").sum())
    avg_score = float(df_cohort["final_exam_score"].mean()) if "final_exam_score" in df_cohort.columns else float(df_cohort["predicted_marks"].mean())
    avg_att = float(df_cohort["attendance_pct"].mean()) if "attendance_pct" in df_cohort.columns else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Total Students", f"{total_students:,}", "Active cohort", icon="👥")
    with k2:
        kpi_card("High-Risk Alerts", f"{high_risk_count}", "Needing advising", icon="🚨", trend="down" if high_risk_count else "up")
    with k3:
        kpi_card("Avg Score", f"{avg_score:.1f}%", "Cohort baseline", icon="📊", trend="up" if avg_score >= 65 else "neutral")
    with k4:
        kpi_card("Avg Attendance", f"{avg_att:.1f}%", "Target ≥ 75%", icon="📅", trend="up" if avg_att >= 75 else "warning")

    tab_prio, tab_charts, tab_fast, tab_drill = st.tabs([
        "🚨 At-Risk Priority List",
        "📊 Cohort & Subject Charts",
        "⚡ Fast Marks Entry (Data Editor)",
        "🔍 Student Drill-Down",
    ])

    with tab_prio:
        with tab_error_boundary("At-Risk Priority List", context="ui.teacher_portal.priority"):
            section_header("At-Risk Students Needing Attention", "Sorted by lowest attendance and projected performance.")
            at_risk = df_cohort[df_cohort["risk_tier"].isin(["High Risk", "Medium Risk"])].copy()
            if at_risk.empty:
                empty_state("🎉", "No High-Risk or Medium-Risk students flagged right now.")
            else:
                sort_cols = [c for c in ("attendance_pct", "predicted_marks") if c in at_risk.columns]
                if sort_cols:
                    at_risk = at_risk.sort_values(sort_cols, ascending=True)
                for _, row in at_risk.head(15).iterrows():
                    sid = str(row.get("student_id", ""))
                    fname = str(row.get("full_name") or row.get("name") or sid)
                    att = float(row.get("attendance_pct", 0.0) or 0.0)
                    pm = float(row.get("predicted_marks", 0.0) or 0.0)
                    tier = str(row.get("risk_tier", "Medium Risk"))
                    reasons = []
                    if att < 75.0:
                        reasons.append(f"Low attendance ({att:.1f}%)")
                    if pm < 55.0:
                        reasons.append(f"Projected score {pm:.1f}%")
                    reason_txt = ", ".join(reasons) if reasons else "Combined engagement drop"
                    action = "Schedule 1-on-1 check-in & share study plan" if "High" in tier else "Assign targeted practice set"

                    with st.container(border=True):
                        c_info, c_badge = st.columns([3.5, 1.2])
                        with c_info:
                            st.markdown(
                                f"**{html.escape(fname)}** (`{html.escape(sid)}`) · {html.escape(str(row.get('department', 'CSE')))}  \n"
                                f"Reason: {html.escape(reason_txt)} · Suggested Action: *{html.escape(action)}*"
                            )
                        with c_badge:
                            st.markdown(risk_badge(tier), unsafe_allow_html=True)

            if has_permission(auth_user.get("role"), PERM_EXPORT_REPORTS):
                export_cols = [c for c in ("student_id", "full_name", "name", "department", "section", "attendance_pct", "predicted_marks", "risk_tier") if c in df_cohort.columns]
                cohort_rows = df_cohort[export_cols].head(250).to_dict(orient="records")
                ex1, ex2 = st.columns(2)
                with ex1:
                    st.download_button(
                        "📥 Download Cohort CSV",
                        data=build_sanitized_summary_csv(cohort_rows),
                        file_name="edutrack_faculty_cohort.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with ex2:
                    st.download_button(
                        "📄 Download Cohort HTML",
                        data=build_escaped_html_summary_report(
                            "Edu Track AI — Faculty Cohort Summary",
                            f"Students: {total_students} | High-Risk: {high_risk_count}",
                            cohort_rows,
                        ),
                        file_name="edutrack_faculty_cohort.html",
                        mime="text/html",
                        use_container_width=True,
                    )
                try:
                    from src.pdf_reports import generate_class_summary_pdf
                    cls_pdf = generate_class_summary_pdf(df_cohort, section_label="Faculty Cohort", actor=auth_user)
                    st.download_button(
                        "📄 Download Class Summary PDF",
                        data=cls_pdf,
                        file_name="edutrack_class_summary.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except Exception:
                    pass

    with tab_charts:
        with tab_error_boundary("Cohort & Subject Charts", context="ui.teacher_portal.charts"):
            palette = CHART_PALETTE_DARK if get_theme_mode() == "dark" else CHART_PALETTE
            ch1, ch2 = st.columns(2)
            with ch1:
                subj_col = "subject" if "subject" in df_cohort.columns else ("department" if "department" in df_cohort.columns else None)
                score_col = "predicted_marks" if "predicted_marks" in df_cohort.columns else "final_exam_score"
                if subj_col and score_col in df_cohort.columns:
                    grp = df_cohort.groupby(subj_col, as_index=False)[score_col].mean().sort_values(score_col, ascending=False)
                    fig_bar = px.bar(grp, x=subj_col, y=score_col, color_discrete_sequence=[palette[0]])
                    style_plotly_chart(fig_bar, title="Average Score by Subject / Dept", subtitle="Mean predicted performance across groups", height=320)
                    st.plotly_chart(fig_bar, use_container_width=True)
                    st.caption("Bar comparison of average scores across subjects or departments.")
                else:
                    empty_state("📊", "Subject score columns unavailable.")

            with ch2:
                if "predicted_marks" in df_cohort.columns:
                    fig_hist = px.histogram(df_cohort, x="predicted_marks", nbins=15, color_discrete_sequence=[palette[1]])
                    style_plotly_chart(fig_hist, title="Mark Distribution Histogram", subtitle="Spread of projected student marks", height=320)
                    st.plotly_chart(fig_hist, use_container_width=True)
                    st.caption("Distribution of predicted final scores across the cohort.")
                else:
                    empty_state("📈", "No score distribution available.")

            piv = pd.DataFrame()
            if "section" in df_cohort.columns and "department" in df_cohort.columns and "attendance_pct" in df_cohort.columns:
                piv = df_cohort.pivot_table(index="department", columns="section", values="attendance_pct", aggfunc="mean")

            try:
                from src.eda import compute_semester_and_cohort_trends
                trends = compute_semester_and_cohort_trends(df_cohort)
                st.markdown("##### 📈 Semester-over-Semester & Cohort Trends")
                st.caption(trends["summary"])
                if not trends["semester_trends"].empty:
                    st.dataframe(trends["semester_trends"], use_container_width=True)
            except Exception:
                pass
            if not piv.empty:
                fig_hm = go.Figure(
                    data=go.Heatmap(
                        z=piv.values,
                        x=[str(c) for c in piv.columns],
                        y=[str(r) for r in piv.index],
                        colorscale="Teal",
                        zmin=50,
                        zmax=100,
                    )
                )
                style_plotly_chart(fig_hm, title="Attendance Heatmap (Department × Section)", subtitle="Mean attendance % across sections", height=300)
                st.plotly_chart(fig_hm, use_container_width=True)

    with tab_fast:
        with tab_error_boundary("Fast Marks Entry", context="ui.teacher_portal.fast_marks"):
            section_header("Fast Marks Entry", "Edit scores inline and click Save Validated Marks.")
            subjects = list_subjects(db_path=db_path)
            if not subjects:
                empty_state("📘", "No subjects registered yet. Seed or add a subject first.")
            else:
                subj_codes = [s["subject_code"] for s in subjects]
                fc1, fc2 = st.columns(2)
                with fc1:
                    sel_subj = st.selectbox("Target Subject", subj_codes, key="fast_entry_subj")
                with fc2:
                    sel_type = st.selectbox("Assessment Type", sorted(ALLOWED_ASSESSMENT_TYPES), index=sorted(ALLOWED_ASSESSMENT_TYPES).index("Mid-Sem") if "Mid-Sem" in ALLOWED_ASSESSMENT_TYPES else 0, key="fast_entry_type")

                base_df = df_cohort[["student_id", "full_name"]].head(15).copy() if "full_name" in df_cohort.columns else df_cohort[["student_id"]].head(15).copy()
                base_df["marks_obtained"] = 75.0
                base_df["max_marks"] = 100.0
                edited = st.data_editor(
                    base_df,
                    use_container_width=True,
                    hide_index=True,
                    disabled=["student_id", "full_name"] if "full_name" in base_df.columns else ["student_id"],
                    key="fast_marks_editor",
                )
                if st.button("💾 Save Marks Batch", type="primary", key="fast_marks_save_btn"):
                    invalid_cnt = 0
                    saved_cnt = 0
                    for _, erow in edited.iterrows():
                        m_val = float(erow["marks_obtained"])
                        m_max = float(erow["max_marks"])
                        if m_max <= 0 or m_val < 0 or m_val > m_max:
                            invalid_cnt += 1
                            continue
                        try:
                            upsert_faculty_exam_marks(
                                student_id=str(erow["student_id"]),
                                subject_code=sel_subj,
                                assessment_type=sel_type,
                                marks_obtained=m_val,
                                max_marks=m_max,
                                db_path=db_path,
                                actor_username=str(auth_user.get("username") or "teacher"),
                                actor_role=str(auth_user.get("role") or "Teacher"),
                            )
                            saved_cnt += 1
                        except Exception:
                            invalid_cnt += 1
                    if saved_cnt:
                        log_audit_event(
                            actor_username=str(auth_user.get("username") or "teacher"),
                            actor_role="Teacher",
                            action="Fast Marks Entry",
                            target=f"{sel_subj} ({sel_type})",
                            details=f"Saved {saved_cnt} records",
                            db_path=db_path,
                        )
                        st.toast(f"Saved {saved_cnt} mark records for {sel_subj}!", icon="✅")
                    if invalid_cnt:
                        st.warning(f"{invalid_cnt} row(s) skipped due to out-of-range marks (0 <= marks <= max_marks).")

    with tab_drill:
        with tab_error_boundary("Student Drill-Down", context="ui.teacher_portal.drill_down"):
            student_ids = df_cohort["student_id"].tolist()
            sel_sid = st.selectbox("Select Student", student_ids, key="teacher_drill_sid")
            if sel_sid:
                s_row = df_cohort[df_cohort["student_id"] == sel_sid].iloc[0].to_dict()
                student_profile_header(
                    name=str(s_row.get("full_name") or s_row.get("name") or sel_sid),
                    student_id=str(sel_sid),
                    department=str(s_row.get("department") or "CSE"),
                    semester=s_row.get("semester", 4),
                    section=s_row.get("section"),
                    risk_level=str(s_row.get("risk_tier", "Low Risk")),
                )
                d1, d2, d3 = st.columns([1.0, 1.2, 1.2])
                with d1:
                    progress_ring(float(s_row.get("attendance_pct", 0.0) or 0.0), label="Attendance")
                with d2:
                    kpi_card("Predicted Marks", f"{float(s_row.get('predicted_marks', 0.0) or 0.0):.1f}%", icon="🎯")
                with d3:
                    kpi_card("Academic Risk", str(s_row.get("risk_tier", "Low Risk")), icon="🧭")

                try:
                    from src.prediction import explain_risk_prediction, record_risk_feedback
                except ImportError:
                    from prediction import explain_risk_prediction, record_risk_feedback

                exp = explain_risk_prediction(s_row)
                st.markdown("##### 🔍 Top 3 Reasons Driving Risk Score (Decision Support)")
                for idx, r in enumerate(exp.get("top_reasons", []), start=1):
                    arrow = "🔺" if r["direction"] == "increasing_risk" else "🟢"
                    st.markdown(f"{idx}. {arrow} **{r['label']}** (`{r['value']}`): {r['explanation']}")

                with st.form(f"teacher_risk_override_{sel_sid}", clear_on_submit=True):
                    st.markdown("##### ⚖️ Confirm or Override Risk Flag (Human-in-the-Loop)")
                    ov1, ov2 = st.columns(2)
                    with ov1:
                        ov_action = st.selectbox("Action", ["confirm", "override"], key=f"ov_act_{sel_sid}")
                    with ov2:
                        ov_label = st.selectbox("Reviewed Risk Label", ["Low", "Medium", "High"], key=f"ov_lbl_{sel_sid}")
                    ov_notes = st.text_input("Advisor Reason / Context Notes", key=f"ov_notes_{sel_sid}")
                    if st.form_submit_button("Save Risk Review", type="secondary"):
                        try:
                            record_risk_feedback(
                                student_id=str(sel_sid),
                                original_risk_label=str(s_row.get("risk_tier", "Medium Risk")),
                                reviewed_risk_label=ov_label,
                                action_type=ov_action,
                                reviewer_username=str(auth_user.get("username") or "teacher"),
                                reviewer_role=str(auth_user.get("role") or "Teacher"),
                                reason_notes=ov_notes,
                                db_path=db_path,
                            )
                            st.success(f"Recorded '{ov_action}' -> '{ov_label}' for {sel_sid} in risk_feedback and audit_logs.")
                        except Exception as ov_err:
                            st.error(f"Could not save risk feedback: {ov_err}")
                with d3:
                    kpi_card("Archetype", str(s_row.get("archetype_name", "Steady Core")), icon="🧭")
