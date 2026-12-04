"""
ui/reports_view.py - Comprehensive Reporting & Export View for Edu Track AI.

Provides individual, class, and semester report previews and CSV download buttons
powered by src/reports.py. Optimized with @st.cache_data for instant retrieval
and @st.fragment for isolated interactive filtering sections.
"""

from pathlib import Path
from typing import Optional, Dict, Any, List
import pandas as pd
import streamlit as st

from src.db import get_connection, get_db_path
from src.resilience import safe_dict, safe_get, tab_error_boundary
from src.student_manager import get_all_students
from src.reports import (
    generate_student_report,
    generate_class_report,
    generate_semester_report,
    render_student_summary_html,
)


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_student_report(student_id: str, db_path_str: Optional[str] = None) -> Dict[str, Any]:
    """Cache individual student diagnostic report data."""
    return generate_student_report(student_id=student_id, db_path=db_path_str)


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_class_report(department: str, semester: int, db_path_str: Optional[str] = None) -> Dict[str, Any]:
    """Cache class cohort report data."""
    return generate_class_report(department=department, semester=semester, db_path=db_path_str)


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_semester_report(semester: int, db_path_str: Optional[str] = None) -> Dict[str, Any]:
    """Cache institution-level semester roll-up report data."""
    return generate_semester_report(semester=semester, db_path=db_path_str)


@st.fragment
def _render_individual_student_report_section(
    students: List[Dict[str, Any]],
    db_path: Optional[Path] = None,
    user_role: str = "Teacher",
) -> None:
    """Isolated interactive fragment for individual student report preview and CSV export."""
    with tab_error_boundary("Individual Student Report", context="ui.reports.individual_fragment"):
        _render_individual_student_report_inner(students, db_path=db_path, user_role=user_role)


def _render_individual_student_report_inner(
    students: List[Dict[str, Any]],
    db_path: Optional[Path] = None,
    user_role: str = "Teacher",
) -> None:
    st.markdown("#### 👤 Individual Student Diagnostic Report")
    st.caption("Deep-dive diagnostic summary covering attendance compliance, overall marks, strongest/weakest topics, and attention flags.")

    student_options = [f"{s['student_id']} — {s.get('full_name') or s.get('name')}" for s in students]
    selected_option = st.selectbox("Select Student:", student_options, key="reports_student_selector")

    if selected_option:
        student_id = selected_option.split(" — ")[0]
        db_path_str = str(db_path) if db_path else str(get_db_path())

        try:
            report = get_cached_student_report(student_id, db_path_str)
        except Exception as err:
            st.error(f"Error compiling student report for {student_id}: {err}")
            return

        # Snapshot KPIs
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Overall Attendance", f"{report.get('overall_attendance_pct', 0.0):.1f}%")
        k2.metric("Overall Average Marks", f"{report.get('overall_marks_pct', 0.0):.1f}%")
        k3.metric("Enrolled Classes", f"{report.get('attended_classes', 0)} / {report.get('total_classes', 0)}")
        needs_att = report.get("needs_attention", False)
        k4.metric("Status Flag", "⚠️ Needs Attention" if needs_att else "✅ On Track")

        if needs_att:
            st.warning(f"**Attention Required:** {', '.join(report.get('attention_reasons', []))}")

        # Subject-Level Performance Breakdown Table
        st.markdown("##### 📚 Subject-Level Performance & Attendance")
        subj_summary = report.get("subjects_summary", {})
        if subj_summary:
            subj_rows = []
            for code, s_data in subj_summary.items():
                subj_rows.append({
                    "Subject Code": code,
                    "Subject Name": s_data.get("subject_name", code),
                    "Marks Percentage (%)": s_data.get("marks_percentage", 0.0),
                    "Total Marks": f"{s_data.get('total_marks_obtained', 0)} / {s_data.get('total_max_marks', 0)}",
                    "Attendance Rate (%)": s_data.get("attendance_percentage", 0.0),
                    "Low Attendance": "Yes" if s_data.get("is_low_attendance") else "No"
                })
            df_subj = pd.DataFrame(subj_rows)
            st.dataframe(df_subj, use_container_width=True)
        else:
            st.info("No recorded subject assessments found for this student.")

        # Strongest and Weakest Topics
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("##### 🌟 Strongest Topics")
            strong = report.get("strongest_topics", [])
            if strong:
                for item in strong:
                    st.write(f"• **{item['topic']}**: `{item['percentage']:.1f}%`")
            else:
                st.write("No topics recorded yet.")

        with t_col2:
            st.markdown("##### ⚠️ Weakest Topics")
            weak = report.get("weakest_topics", [])
            if weak:
                for item in weak:
                    st.write(f"• **{item['topic']}**: `{item['percentage']:.1f}%`")
            else:
                st.write("No weak topics detected.")

        # CSV Download
        # Prepare flat export DataFrame
        flat_records = []
        if subj_summary:
            for code, s_data in subj_summary.items():
                flat_records.append({
                    "student_id": report["student_id"],
                    "full_name": report["full_name"],
                    "department": report["department"],
                    "semester": report["semester"],
                    "subject_code": code,
                    "subject_name": s_data.get("subject_name", code),
                    "marks_percentage": s_data.get("marks_percentage", 0.0),
                    "attendance_percentage": s_data.get("attendance_percentage", 0.0),
                    "needs_attention": report["needs_attention"]
                })
            df_export = pd.DataFrame(flat_records)
        else:
            df_export = pd.DataFrame([{
                "student_id": report["student_id"],
                "full_name": report["full_name"],
                "department": report["department"],
                "semester": report["semester"],
                "overall_marks_pct": report.get("overall_marks_pct", 0.0),
                "overall_attendance_pct": report.get("overall_attendance_pct", 0.0),
                "needs_attention": report["needs_attention"]
            }])

        from src.security.sanitization import sanitize_dataframe_for_csv
        csv_data = sanitize_dataframe_for_csv(df_export).to_csv(index=False).encode("utf-8")
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label=f"📥 Download {student_id} Report CSV",
                data=csv_data,
                file_name=f"student_report_{student_id}.csv",
                mime="text/csv",
                key=f"dl_btn_student_{student_id}"
            )

        if user_role in ("Teacher", "Admin"):
            with dl_col2:
                pred_summary = None
                rec_plan = None
                matched_rows = [s for s in students if str(s.get("student_id", "")).strip() == student_id]
                if matched_rows:
                    try:
                        from src.prediction import predict_student_profile
                        from src.recommendations import build_recommendation_plan
                        stu_row = matched_rows[0]
                        pred_summary = predict_student_profile(stu_row)
                        rec_plan = build_recommendation_plan(stu_row, target_horizon_weeks=2)
                    except Exception:
                        pred_summary = None
                        rec_plan = None

                html_bytes = render_student_summary_html(
                    report,
                    prediction_summary=pred_summary,
                    recommendation_plan=rec_plan,
                ).encode("utf-8")
                st.download_button(
                    label=f"🖨️ Download {student_id} Summary (.html)",
                    data=html_bytes,
                    file_name=f"student_summary_{student_id}.html",
                    mime="text/html",
                    key=f"dl_html_btn_student_{student_id}",
                )


@st.fragment
def _render_class_report_section(departments: List[str], db_path: Optional[Path] = None) -> None:
    """Isolated interactive fragment for class cohort report preview and CSV export."""
    with tab_error_boundary("Class Cohort Report", context="ui.reports.class_fragment"):
        _render_class_report_inner(departments, db_path=db_path)


def _render_class_report_inner(departments: List[str], db_path: Optional[Path] = None) -> None:
    st.markdown("#### 👥 Class & Cohort Analytics Report")
    st.caption("Class-wide cohort performance, mean attendance, and prioritized at-risk student intervention list.")

    col1, col2 = st.columns(2)
    with col1:
        selected_dept = st.selectbox("Department:", departments if departments else ["Computer Science"], key="reports_class_dept")
    with col2:
        selected_sem = st.selectbox("Semester:", list(range(1, 9)), index=0, key="reports_class_sem")

    db_path_str = str(db_path) if db_path else str(get_db_path())
    class_report = get_cached_class_report(selected_dept, selected_sem, db_path_str)

    # Class High-level metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Enrolled Cohort", f"{class_report.get('total_students', 0)} Students")
    c2.metric("Class Average Marks", f"{class_report.get('class_average_marks_pct', 0.0):.1f}%")
    c3.metric("Class Average Attendance", f"{class_report.get('class_average_attendance_pct', 0.0):.1f}%")
    at_risk = class_report.get("at_risk_count", 0)
    c4.metric("At-Risk Count", f"{at_risk}", delta=f"{at_risk} needing support" if at_risk > 0 else "0", delta_color="inverse")

    # At-Risk Callout Roster
    st.markdown("##### 🚨 Students Needing Immediate Attention")
    at_risk_roster = class_report.get("students_needing_attention", [])
    if at_risk_roster:
        df_at_risk = pd.DataFrame(at_risk_roster)
        cols_show = [c for c in ["student_id", "full_name", "marks_percentage", "attendance_percentage", "attention_reasons"] if c in df_at_risk.columns]
        st.dataframe(df_at_risk[cols_show], use_container_width=True)
    else:
        st.success("✅ No students in this class currently meet the at-risk criteria.")

    # Full Class Roster Preview
    with st.expander("📋 View Complete Cohort Roster Table", expanded=False):
        roster = class_report.get("student_roster", [])
        if roster:
            df_roster = pd.DataFrame(roster)
            st.dataframe(df_roster, use_container_width=True)
        else:
            st.info("No enrolled students found for this department and semester.")

    # CSV Download
    roster = class_report.get("student_roster", [])
    if roster:
        df_export = pd.DataFrame(roster)
    else:
        df_export = pd.DataFrame([class_report])

    from src.security.sanitization import sanitize_dataframe_for_csv
    csv_data = sanitize_dataframe_for_csv(df_export).to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"📥 Download {selected_dept} Sem-{selected_sem} Class Report CSV",
        data=csv_data,
        file_name=f"class_report_{selected_dept.replace(' ', '_')}_sem_{selected_sem}.csv",
        mime="text/csv",
        key=f"dl_btn_class_{selected_dept}_{selected_sem}"
    )


@st.fragment
def _render_semester_report_section(db_path: Optional[Path] = None) -> None:
    """Isolated interactive fragment for semester roll-up report preview and CSV export."""
    with tab_error_boundary("Semester Roll-Up Report", context="ui.reports.semester_fragment"):
        _render_semester_report_inner(db_path=db_path)


def _render_semester_report_inner(db_path: Optional[Path] = None) -> None:
    st.markdown("#### 🏛️ Institution-Level Semester Roll-Up Report")
    st.caption("Aggregated institutional overview across academic departments, enrolled curriculum subjects, and total at-risk volume.")

    selected_sem = st.selectbox("Select Academic Semester for Roll-Up:", list(range(1, 9)), index=0, key="reports_sem_selector")
    db_path_str = str(db_path) if db_path else str(get_db_path())

    sem_report = get_cached_semester_report(selected_sem, db_path_str)

    # Roll-up metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Departments Represented", f"{sem_report.get('total_departments', 0)}")
    m2.metric("Enrolled Student Volume", f"{sem_report.get('total_enrolled_students', 0)}")
    m3.metric("Semester Average Marks", f"{sem_report.get('overall_average_marks_pct', 0.0):.1f}%")
    m4.metric("Semester Avg Attendance", f"{sem_report.get('overall_average_attendance_pct', 0.0):.1f}%")

    st.markdown("##### 🏢 Department-by-Department Performance Roll-Up")
    dept_summary = sem_report.get("departments_summary", [])
    if dept_summary:
        df_dept = pd.DataFrame(dept_summary)
        st.dataframe(df_dept, use_container_width=True)
    else:
        st.info("No department data available for this semester.")

    st.markdown("##### 📖 Semester Curriculum Subjects Summary")
    subj_summary = sem_report.get("subjects_summary", [])
    if subj_summary:
        df_subj = pd.DataFrame(subj_summary)
        st.dataframe(df_subj, use_container_width=True)
    else:
        st.info("No subject curriculum data found for this semester.")

    # CSV Download
    if dept_summary:
        df_export = pd.DataFrame(dept_summary)
    else:
        df_export = pd.DataFrame([sem_report])

    from src.security.sanitization import sanitize_dataframe_for_csv
    csv_data = sanitize_dataframe_for_csv(df_export).to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"📥 Download Semester {selected_sem} Roll-Up CSV",
        data=csv_data,
        file_name=f"semester_{selected_sem}_rollup_report.csv",
        mime="text/csv",
        key=f"dl_btn_sem_{selected_sem}"
    )


def render_reports_and_export_view(
    db_path: Optional[Path] = None,
    user_role: str = "Admin",
    active_student_id: Optional[str] = None
) -> None:
    """
    Render the complete Academic & Attendance Reports & Exports Hub.

    Features:
    - Cached report computations via @st.cache_data
    - Isolated interactive filtering using @st.fragment
    - Individual student diagnostic preview & CSV download
    - Class cohort analytics & CSV download (restricted to Admin/Teacher)
    - Institution-wide semester roll-up & CSV download (restricted to Admin/Teacher)
    - Student privacy controls preventing unauthorized cross-student data exposure
    """
    st.subheader("📑 Academic & Attendance Reports & CSV Export Hub")
    st.markdown(
        "Generate formal diagnostic reports, cohort evaluations, and semester roll-ups "
        "with instant browser previews and one-click CSV downloads."
    )

    resolved_db = Path(db_path) if db_path else get_db_path()
    students = get_all_students(db_path=resolved_db)

    if not students:
        st.warning("⚠️ No student records found. Please seed the database via Admin mode to generate reports.")
        return

    # Student-data privacy boundary enforcement
    is_student_user = (user_role == "Student")
    if is_student_user:
        if active_student_id:
            filtered_students = [
                s for s in students
                if str(s.get("student_id", "")).strip().upper() == str(active_student_id).strip().upper()
            ]
        else:
            filtered_students = [students[0]] if students else []

        st.info("🔒 **Student Privacy Active:** Access is strictly restricted to your individual academic diagnostic report.")
        _render_individual_student_report_section(filtered_students, db_path=resolved_db, user_role=user_role)
        return

    # Extract distinct departments for educator/admin cohort views
    departments = sorted(list({s["department"] for s in students if s.get("department")}))

    tab_individual, tab_class, tab_semester = st.tabs([
        "👤 Individual Student Report",
        "👥 Class Cohort Report",
        "🏛️ Semester Roll-Up Report"
    ])

    with tab_individual:
        with tab_error_boundary("Individual Student Report", context="ui.reports.individual"):
            _render_individual_student_report_section(students, db_path=resolved_db, user_role=user_role)

    with tab_class:
        with tab_error_boundary("Class Cohort Report", context="ui.reports.class"):
            _render_class_report_section(departments, db_path=resolved_db)

    with tab_semester:
        with tab_error_boundary("Semester Roll-Up Report", context="ui.reports.semester"):
            _render_semester_report_section(db_path=resolved_db)
