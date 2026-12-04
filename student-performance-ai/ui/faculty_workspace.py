"""
ui/faculty_workspace.py - Staff / Faculty Workspace for Edu Track AI.

Provides dedicated SQLite-backed workflows for:
1. Filtering students by section, subject, or student ID.
2. Marking session attendance (Present / Absent / Late) with live percentage calculation.
3. Entering/updating Mid-Sem, End-Sem, and CCA marks with range validation and composite scores.
"""

from datetime import date
from pathlib import Path
from typing import Optional, Union
import pandas as pd
import streamlit as st

from src.academic_manager import (
    list_subjects,
    record_attendance,
    upsert_faculty_exam_marks,
    get_faculty_records,
    calculate_attendance_summary,
    calculate_marks_summary,
    ValidationError,
)
from src.db import log_audit_event
from src.resilience import tab_error_boundary
from src.student_manager import get_all_students


@st.fragment
def render_faculty_workspace_view(
    db_path: Optional[Union[str, Path]] = None,
    actor_username: str = "faculty",
    actor_role: str = "Teacher",
) -> None:
  """Render the Staff / Faculty Workspace for Attendance and Mid-Sem / End-Sem / CCA marks."""
  with tab_error_boundary("Faculty Workspace", context="ui.faculty.workspace"):
    _render_faculty_workspace_body(db_path=db_path, actor_username=actor_username, actor_role=actor_role)


def _render_faculty_workspace_body(
    db_path: Optional[Union[str, Path]] = None,
    actor_username: str = "faculty",
    actor_role: str = "Teacher",
) -> None:
    st.subheader("🧑‍🏫 Staff / Faculty Workspace — Attendance & Exam Marks")
    st.caption(
        "Filter by section, subject, or student to mark attendance and record **Mid-Sem**, "
        "**End-Sem**, and **CCA** marks directly into SQLite (`edutrack.db`)."
    )

    students = get_all_students(db_path=db_path)
    subjects = list_subjects(db_path=db_path)

    if not students:
        st.warning("No students found in the database. Ask an Admin to seed the cohort first.")
        return

    if not subjects:
        st.warning("No subjects registered in the database. Ask an Admin to seed curriculum subjects.")
        return

    df_students = pd.DataFrame(students)
    if "section" not in df_students.columns:
        df_students["section"] = "Sec-A"
    df_students["section"] = df_students["section"].fillna("Sec-A")
    if "cluster_id" not in df_students.columns:
        df_students["cluster_id"] = "Cluster-1"
    df_students["cluster_id"] = df_students["cluster_id"].fillna("Cluster-1")

    # Filters (Cluster, Section, Subject, Search & Row Limit)
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            cluster_options = ["All"] + sorted(df_students["cluster_id"].astype(str).unique().tolist())
            sel_cluster = st.selectbox("Cluster", cluster_options, key="fac_cluster_filter")
        with f2:
            df_cluster = df_students if sel_cluster == "All" else df_students[df_students["cluster_id"] == sel_cluster]
            sec_options = ["All"] + sorted(df_cluster["section"].astype(str).unique().tolist())
            sel_section = st.selectbox("Section", sec_options, key="fac_sec_filter")
        with f3:
            subj_options = [f"{s['subject_code']} — {s['subject_name']}" for s in subjects]
            sel_subj_label = st.selectbox("Subject", subj_options, key="fac_subj_filter")
            sel_subj_code = sel_subj_label.split(" — ")[0].strip()
        with f4:
            rec_limit = st.selectbox("Record Limit", [25, 50, 100, 250], index=1, key="fac_rec_limit")

        s_col1, s_col2 = st.columns([1.2, 2.0])
        with s_col1:
            search_txt = st.text_input("Search Student (ID or Name)", placeholder="e.g. STU1001 or Aarav", key="fac_stu_search")
        with s_col2:
            df_filtered = df_cluster if sel_section == "All" else df_cluster[df_cluster["section"] == sel_section]
            if search_txt.strip():
                q_low = search_txt.strip().lower()
                mask = (
                    df_filtered["student_id"].astype(str).str.lower().str.contains(q_low, na=False)
                    | df_filtered["full_name"].astype(str).str.lower().str.contains(q_low, na=False)
                )
                df_filtered = df_filtered[mask]
            stu_options = [f"{r['student_id']} — {r['full_name']}" for _, r in df_filtered.head(150).iterrows()]
            if not stu_options:
                st.info("No students match the selected cluster/section/search filters.")
                return
            sel_stu_label = st.selectbox("Student", stu_options, key="fac_stu_filter")
            sel_stu_id = sel_stu_label.split(" — ")[0].strip()
            stu_section = str(df_filtered[df_filtered["student_id"] == sel_stu_id].iloc[0]["section"])

    # Live KPI snapshot for selected student + subject
    att_sum = calculate_attendance_summary(student_id=sel_stu_id, subject_code=sel_subj_code, db_path=db_path)
    marks_sum = calculate_marks_summary(student_id=sel_stu_id, subject_code=sel_subj_code, db_path=db_path)

    k1, k2, k3 = st.columns(3)
    k1.metric("Attendance %", f"{att_sum['attendance_percentage']:.1f}%", delta=f"{att_sum['attended_count']}/{att_sum['total_classes']} sessions")
    k2.metric("Composite Marks %", f"{marks_sum['average_percentage']:.1f}%")
    k3.metric("Total Marks", f"{marks_sum['total_marks_obtained']:.1f} / {marks_sum['total_max_marks']:.1f}")

    tab_att, tab_marks = st.tabs(["📅 Attendance Marking", "📝 Mid-Sem / End-Sem / CCA Marks"])

    with tab_att:
      with tab_error_boundary("Attendance Marking", context="ui.faculty.attendance"):
        with st.container(border=True):
            with st.form("faculty_attendance_form", clear_on_submit=False):
                a1, a2, a3 = st.columns(3)
                with a1:
                    att_date = st.date_input("Session Date", value=date.today(), key="fac_att_date")
                with a2:
                    att_status = st.selectbox("Status", ["Present", "Absent", "Late"], key="fac_att_status")
                with a3:
                    att_section = st.text_input("Section", value=stu_section, key="fac_att_section")
                if st.form_submit_button("✅ Save Attendance Record", type="primary", use_container_width=True):
                    try:
                        record_attendance(
                            student_id=sel_stu_id,
                            subject_code=sel_subj_code,
                            status=att_status,
                            session_date=str(att_date),
                            section=att_section,
                            db_path=db_path,
                        )
                        log_audit_event(
                            actor_username=actor_username,
                            actor_role=actor_role,
                            action="Mark Attendance",
                            target=f"{sel_stu_id} / {sel_subj_code}",
                            details=f"Status: {att_status} | Date: {att_date} | Section: {att_section}",
                            db_path=db_path,
                        )
                        st.success(f"Saved {att_status} for {sel_stu_id} ({sel_subj_code}) on {att_date}.")
                        st.rerun(scope="fragment")
                    except ValidationError as err:
                        st.error(str(err))

    with tab_marks:
      with tab_error_boundary("Mid-Sem / End-Sem / CCA Marks", context="ui.faculty.marks"):
        with st.container(border=True):
            with st.form("faculty_marks_form", clear_on_submit=False):
                m1, m2, m3 = st.columns(3)
                with m1:
                    exam_type = st.selectbox("Assessment Type", ["Mid-Sem", "End-Sem", "CCA"], key="fac_exam_type")
                with m2:
                    marks_val = st.number_input("Marks Obtained", min_value=0.0, max_value=100.0, value=75.0, step=0.5, key="fac_marks_val")
                with m3:
                    max_val = st.number_input("Max Marks", min_value=1.0, max_value=200.0, value=100.0, step=1.0, key="fac_max_val")
                exam_date = st.date_input("Recorded Date", value=date.today(), key="fac_exam_date")
                if st.form_submit_button("💾 Save / Update Exam Marks", type="primary", use_container_width=True):
                    try:
                        upsert_faculty_exam_marks(
                            student_id=sel_stu_id,
                            subject_code=sel_subj_code,
                            assessment_type=exam_type,
                            marks_obtained=float(marks_val),
                            max_marks=float(max_val),
                            recorded_date=str(exam_date),
                            db_path=db_path,
                        )
                        log_audit_event(
                            actor_username=actor_username,
                            actor_role=actor_role,
                            action=f"Save {exam_type} Marks",
                            target=f"{sel_stu_id} / {sel_subj_code}",
                            details=f"Score: {marks_val:.1f}/{max_val:.1f} | Date: {exam_date}",
                            db_path=db_path,
                        )
                        st.success(f"Saved {exam_type}: {marks_val:.1f}/{max_val:.1f} for {sel_stu_id} ({sel_subj_code}).")
                        st.rerun(scope="fragment")
                    except ValidationError as err:
                        st.error(str(err))

    # Immediate SQLite view of saved records in clean full-width tabs
    saved = get_faculty_records(
        section=sel_section,
        subject_code=sel_subj_code,
        cluster_id=sel_cluster,
        search_query=search_txt,
        limit=int(rec_limit),
        db_path=db_path,
    )
    with st.container(border=True):
        st.markdown("#### 📋 Saved SQLite Records (Filtered View)")
        tab_saved_att, tab_saved_marks = st.tabs([
            f"📅 Recent Attendance ({len(saved['attendance_records'])})",
            f"📝 Mid-Sem / End-Sem / CCA Marks ({len(saved['marks_records'])})",
        ])
        with tab_saved_att:
            with tab_error_boundary("Recent Attendance Table", context="ui.faculty.saved_attendance"):
                if saved.get("attendance_records"):
                    st.dataframe(pd.DataFrame(saved["attendance_records"]), use_container_width=True, hide_index=True)
                else:
                    st.info("No attendance records yet for this filter.")
        with tab_saved_marks:
            with tab_error_boundary("Saved Marks Table", context="ui.faculty.saved_marks"):
                if saved.get("marks_records"):
                    st.dataframe(pd.DataFrame(saved["marks_records"]), use_container_width=True, hide_index=True)
                else:
                    st.info("No assessment marks yet for this filter.")
