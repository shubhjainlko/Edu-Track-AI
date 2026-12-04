"""
ui/academic_attendance.py - Streamlit UI Component for Academic Telemetry & Attendance Tracking.

Provides interactive interfaces for:
1. Recording Assessment Marks (Quiz, Assignment, Midterm, Final, Lab, Project) per topic.
2. Logging Daily / Session Attendance (Present, Absent, Late).
3. Live Telemetry Dashboard displaying real-time attendance compliance % and average score %.
"""

from datetime import date
from typing import Optional, List, Dict, Any
import streamlit as st
import pandas as pd

from src.db import get_db_path
from src.resilience import tab_error_boundary
from src.student_manager import get_all_students
from src.academic_manager import (
    list_subjects,
    record_assessment,
    record_attendance,
    calculate_attendance_summary,
    calculate_marks_summary,
    compute_attendance_percentage,
    compute_score_percentage,
    ALLOWED_ASSESSMENT_TYPES,
    ALLOWED_ATTENDANCE_STATUSES,
    ValidationError,
    StudentNotFoundError,
    SubjectNotFoundError
)


def render_academic_attendance_tab() -> None:
    """Render the full interactive Academic & Attendance Management interface."""
    st.markdown("## 📊 Academic Telemetry & Attendance Tracking")
    st.markdown("Record formative/summative marks per conceptual topic, log class session attendance, and inspect live performance metrics.")

    db_path = get_db_path()
    students = get_all_students(db_path=db_path)
    subjects = list_subjects(db_path=db_path)

    if not students:
        st.warning("No student records found in database. Please register students in the Student Management tab first.")
        return

    student_id_options = [s["student_id"] for s in students]
    student_labels = {s["student_id"]: f"{s['student_id']} - {s['full_name']}" for s in students}

    subject_options = [s["subject_code"] for s in subjects] if subjects else ["CS301", "CS302", "MATH201", "DB401", "OS301", "MATH202"]
    subject_labels = {s["subject_code"]: f"{s['subject_code']} - {s['subject_name']}" for s in subjects} if subjects else {}

    sub_tab1, sub_tab2, sub_tab3 = st.tabs([
        "📈 Live Telemetry & Insights",
        "📝 Record Assessment Score",
        "📅 Mark Session Attendance"
    ])

    # -------------------------------------------------------------
    # SUB-TAB 1: Live Telemetry & Insights
    # -------------------------------------------------------------
    with sub_tab1:
      with tab_error_boundary("Live Telemetry & Insights", context="ui.academic.live_telemetry"):
        st.subheader("📊 Live Student Academic & Attendance Telemetry")

        selected_student = st.selectbox(
            "Select Student for Live Diagnostic",
            student_id_options,
            format_func=lambda x: student_labels.get(x, x),
            key="live_telemetry_selector"
        )

        if selected_student:
            try:
                live_att = compute_attendance_percentage(selected_student, db_path=db_path)
            except Exception:
                live_att = 0.0

            try:
                live_score = compute_score_percentage(selected_student, db_path=db_path)
            except Exception:
                live_score = 0.0

            try:
                marks_summary = calculate_marks_summary(selected_student, db_path=db_path)
            except Exception:
                marks_summary = {}

            try:
                att_summaries = calculate_attendance_summary(selected_student, db_path=db_path)
            except Exception:
                att_summaries = []

            # Metric KPI Cards
            kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)

            # Attendance status styling
            att_delta_color = "normal" if live_att >= 75.0 else "inverse"
            kpi_c1.metric(
                "Live Attendance Compliance",
                f"{live_att:.1f}%",
                delta="Sufficient" if live_att >= 75.0 else "Warning Deficit (<75%)",
                delta_color=att_delta_color
            )

            # Score status styling
            score_delta_color = "normal" if live_score >= 50.0 else "inverse"
            kpi_c2.metric(
                "Live Assessment Average",
                f"{live_score:.1f}%",
                delta="Passing Threshold" if live_score >= 50.0 else "Failing (<50%)",
                delta_color=score_delta_color
            )

            total_obt = marks_summary.get("total_marks_obtained", 0.0)
            total_max = marks_summary.get("total_max_marks", 0.0)
            kpi_c3.metric("Total Marks Logged", f"{total_obt:.1f} / {total_max:.1f}")

            # Risk indicator based on live metrics
            if live_score < 50.0 or live_att < 70.0:
                risk_tag = "🔴 High Risk"
            elif live_score < 70.0 or live_att < 75.0:
                risk_tag = "🟡 Medium Risk"
            else:
                risk_tag = "🟢 Low Risk"
            kpi_c4.metric("Real-Time Diagnostic Tier", risk_tag)

            st.markdown("---")

            col_left, col_right = st.columns(2)

            with col_left:
                st.markdown("#### 🎯 Topic-Level Mastery Breakdown")
                topic_bd = marks_summary.get("topic_breakdown", {})
                if topic_bd:
                    topic_rows = []
                    for topic_name, t_data in topic_bd.items():
                        topic_rows.append({
                            "Topic": topic_name,
                            "Assessments": t_data.get("count", 1),
                            "Score (%)": f"{t_data.get('percentage', 0.0):.1f}%",
                            "Marks Obtained": f"{t_data.get('marks_obtained', 0.0):.1f} / {t_data.get('max_marks', 100.0):.1f}"
                        })
                    st.dataframe(pd.DataFrame(topic_rows), use_container_width=True)
                else:
                    st.info("No topic-specific assessments recorded yet for this student.")

            with col_right:
                st.markdown("#### 📅 Attendance by Subject Breakdown")
                if att_summaries:
                    att_rows = []
                    for att_item in att_summaries:
                        att_rows.append({
                            "Subject": att_item.get("subject_code", "N/A"),
                            "Total Classes": att_item.get("total_classes", 0),
                            "Attended": att_item.get("attended_count", 0),
                            "Absent": att_item.get("absent_count", 0),
                            "Attendance (%)": f"{att_item.get('attendance_percentage', 0.0):.1f}%",
                            "Deficit Alert": "⚠️ Yes" if att_item.get("is_low_attendance") else "✅ No"
                        })
                    st.dataframe(pd.DataFrame(att_rows), use_container_width=True)
                else:
                    st.info("No session attendance logs recorded yet for this student.")

            # Assessment type distribution
            assess_bd = marks_summary.get("assessment_breakdown", {})
            if assess_bd:
                st.markdown("#### 📑 Assessment Category Telemetry")
                cat_rows = []
                for cat_name, c_data in assess_bd.items():
                    cat_rows.append({
                        "Assessment Type": cat_name,
                        "Count": c_data.get("count", 0),
                        "Average Score (%)": f"{c_data.get('percentage', 0.0):.1f}%",
                        "Marks Achieved": f"{c_data.get('marks_obtained', 0.0):.1f} / {c_data.get('max_marks', 0.0):.1f}"
                    })
                st.dataframe(pd.DataFrame(cat_rows), use_container_width=True)

    # -------------------------------------------------------------
    # SUB-TAB 2: Record Assessment Score
    # -------------------------------------------------------------
    with sub_tab2:
      with tab_error_boundary("Record Assessment Score", context="ui.academic.record_assessment"):
        st.subheader("📝 Record Subject Marks / Topic Assessment")
        st.write("Log formative assessment scores to evaluate topic mastery and update predictive signals.")

        with st.form("record_assessment_form"):
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                as_student = st.selectbox(
                    "Student *",
                    student_id_options,
                    format_func=lambda x: student_labels.get(x, x),
                    key="as_stu_select"
                )
                as_subject = st.selectbox(
                    "Subject Code *",
                    subject_options,
                    format_func=lambda x: subject_labels.get(x, x),
                    key="as_sub_select"
                )
                as_type = st.selectbox("Assessment Type *", sorted(ALLOWED_ASSESSMENT_TYPES))
            with r_col2:
                as_topic = st.text_input("Conceptual Topic Tested", placeholder="e.g. Binary Trees or SQL Joins")
                as_obtained = st.number_input("Marks Obtained *", min_value=0.0, max_value=200.0, value=75.0, step=0.5)
                as_max = st.number_input("Maximum Baselines Marks *", min_value=1.0, max_value=200.0, value=100.0, step=1.0)
                as_date = st.date_input("Assessment Date", value=date.today())

            submit_assessment = st.form_submit_button("Record Assessment Score")
            if submit_assessment:
                if as_obtained > as_max:
                    st.error("Marks obtained cannot exceed maximum marks.")
                else:
                    try:
                        record_id = record_assessment(
                            student_id=as_student,
                            subject_code=as_subject,
                            assessment_type=as_type,
                            marks_obtained=float(as_obtained),
                            max_marks=float(as_max),
                            topic=as_topic.strip() if as_topic.strip() else None,
                            recorded_date=str(as_date),
                            db_path=db_path
                        )
                        pct = (as_obtained / as_max) * 100.0
                        st.success(
                            f"Assessment logged successfully! (ID: `{record_id}`). "
                            f"Score: **{as_obtained}/{as_max}** ({pct:.1f}%) on '{as_topic or as_type}'."
                        )
                        st.cache_data.clear()
                    except (ValidationError, StudentNotFoundError, SubjectNotFoundError) as err:
                        st.error(f"Error: {err}")
                    except Exception as err:
                        st.error(f"Failed to record assessment: {err}")

    # -------------------------------------------------------------
    # SUB-TAB 3: Mark Session Attendance
    # -------------------------------------------------------------
    with sub_tab3:
      with tab_error_boundary("Mark Session Attendance", context="ui.academic.mark_attendance"):
        st.subheader("📅 Log Daily & Session Attendance")
        st.write("Record student attendance compliance to track early-warning absenteeism triggers.")

        with st.form("record_attendance_form"):
            att_col1, att_col2 = st.columns(2)
            with att_col1:
                at_student = st.selectbox(
                    "Student *",
                    student_id_options,
                    format_func=lambda x: student_labels.get(x, x),
                    key="at_stu_select"
                )
                at_subject = st.selectbox(
                    "Subject Code *",
                    subject_options,
                    format_func=lambda x: subject_labels.get(x, x),
                    key="at_sub_select"
                )
            with att_col2:
                at_status = st.selectbox("Attendance Status *", sorted(ALLOWED_ATTENDANCE_STATUSES))
                at_date = st.date_input("Session Date", value=date.today(), key="at_date_picker")

            submit_attendance = st.form_submit_button("Log Attendance Session")
            if submit_attendance:
                try:
                    _actor = st.session_state.get("logged_in_user") or {}
                    att_id = record_attendance(
                        student_id=at_student,
                        subject_code=at_subject,
                        status=at_status,
                        session_date=str(at_date),
                        db_path=db_path,
                        actor_username=str(_actor.get("username") or "faculty"),
                        actor_role=str(_actor.get("role") or "Faculty"),
                    )
                    st.success(f"Attendance logged! Status: **{at_status}** for student `{at_student}` in `{at_subject}` (ID: `{att_id}`).")
                    st.cache_data.clear()
                except (ValidationError, StudentNotFoundError, SubjectNotFoundError) as err:
                    st.error(f"Error: {err}")
                except Exception as err:
                    st.error(f"Failed to log attendance: {err}")

    st.markdown("---")
    render_batch_csv_marks_importer(db_path=db_path, key_prefix="acad_tab")


def render_batch_csv_marks_importer(
    db_path: Optional[Any] = None,
    actor_username: str = "educator",
    actor_role: str = "Teacher",
    key_prefix: str = "csv_imp",
) -> None:
    """Render dry-run CSV marks upload preview, invalid-row diagnostics, and commit button."""
    from src.csv_importer import (
        build_marks_csv_template,
        commit_validated_marks_rows,
        parse_and_validate_marks_csv,
    )
    from src.reports import build_sanitized_summary_csv

    with st.expander("📥 Batch CSV Marks Import Preview & Validation", expanded=False):
        st.caption(
            "Upload a marks CSV to preview valid vs. invalid rows (missing students/subjects, out-of-range scores, "
            "or invalid dates) before committing anything to the database."
        )
        st.download_button(
            "⬇ Download CSV Template",
            data=build_marks_csv_template(),
            file_name="marks_import_template.csv",
            mime="text/csv",
            key=f"{key_prefix}_tpl_dl",
        )
        uploaded = st.file_uploader(
            "Upload Marks CSV",
            type=["csv"],
            key=f"{key_prefix}_uploader",
        )
        if uploaded is not None:
            parsed = parse_and_validate_marks_csv(uploaded.getvalue(), db_path=db_path)
            if not parsed["ok"]:
                st.error(parsed["error"])
                return

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Rows", parsed["total_rows"])
            c2.metric("Valid Rows", len(parsed["valid_rows"]))
            c3.metric("Invalid Rows", len(parsed["invalid_rows"]))

            if parsed["invalid_rows"]:
                st.warning("Flagged invalid rows (will NOT be imported):")
                st.dataframe(pd.DataFrame(parsed["invalid_rows"]), use_container_width=True, hide_index=True)
                err_csv = build_sanitized_summary_csv(parsed["invalid_rows"])
                st.download_button(
                    "⬇ Download Invalid Rows CSV",
                    data=err_csv,
                    file_name="marks_import_errors.csv",
                    mime="text/csv",
                    key=f"{key_prefix}_err_dl",
                )

            if parsed["valid_rows"]:
                st.markdown("##### Valid Rows Preview")
                st.dataframe(pd.DataFrame(parsed["valid_rows"]).head(25), use_container_width=True, hide_index=True)
                if st.button(
                    f"✅ Commit {len(parsed['valid_rows'])} Valid Rows",
                    type="primary",
                    key=f"{key_prefix}_commit_btn",
                ):
                    saved = commit_validated_marks_rows(
                        parsed["valid_rows"],
                        actor_username=actor_username,
                        actor_role=actor_role,
                        db_path=db_path,
                    )
                    st.success(f"Committed {saved} validated academic mark rows!")
                    st.cache_data.clear()
