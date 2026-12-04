"""
ui/student_management.py - Streamlit UI Component for Student Lifecycle Management.

Provides interactive interfaces for:
1. Student Roster Search & Dynamic Filtering (by ID, Name, Department, Semester).
2. Registering New Students with input validation.
3. Updating Existing Student Profiles.
4. Safe Record Deletion with explicit confirmation prompts.
"""

import html
from typing import Optional, List, Dict, Any
import streamlit as st
import pandas as pd

from src.db import get_db_path, get_student_by_id
from src.resilience import tab_error_boundary
from src.academic_manager import StudentNotFoundError
from src.student_manager import (
    get_all_students,
    search_students,
    filter_students,
    add_student,
    update_student,
    delete_student,
    ValidationError,
    DuplicateStudentError
)

DEPARTMENTS = [
    "Computer Science",
    "Data Science",
    "Electrical Engineering",
    "Mechanical Engineering",
    "Civil Engineering",
    "Mathematics",
    "Physics"
]


def render_student_management_tab() -> None:
    """Render the full interactive Student Management tab."""
    st.markdown("## 👥 Student Lifecycle & Records Management")
    st.markdown("Search student profiles, register new enrollments, update academic metadata, and manage records.")

    sub_tab1, sub_tab2, sub_tab3, sub_tab4 = st.tabs([
        "🔍 Search & Filter Roster",
        "➕ Add New Student",
        "✏️ Update Profile",
        "🗑️ Delete Record"
    ])

    db_path = get_db_path()

    # -------------------------------------------------------------
    # SUB-TAB 1: Search & Filter Roster
    # -------------------------------------------------------------
    with sub_tab1:
      with tab_error_boundary("Search & Filter Roster", context="ui.student_mgmt.search"):
        st.subheader("📋 Student Roster Explorer")

        f_col1, f_col2, f_col3 = st.columns([2, 1, 1])
        with f_col1:
            search_query = st.text_input("🔍 Search by Student ID or Name", placeholder="e.g. STU1001 or Sharma")
        with f_col2:
            dept_filter = st.selectbox("Department Filter", ["All"] + DEPARTMENTS)
        with f_col3:
            sem_filter = st.selectbox("Semester Filter", ["All"] + [str(s) for s in range(1, 13)])

        # Query database
        all_students = get_all_students(db_path=db_path)
        if not all_students:
            st.info("No student records found in the database. Use 'Add New Student' to enroll students or seed from Admin.")
        else:
            df = pd.DataFrame(all_students)

            # Apply filters
            if search_query:
                q = search_query.strip().lower()
                df = df[
                    df["student_id"].astype(str).str.lower().str.contains(q) |
                    df["full_name"].astype(str).str.lower().str.contains(q)
                ]

            if dept_filter != "All":
                df = df[df["department"] == dept_filter]

            if sem_filter != "All":
                df = df[df["semester"] == int(sem_filter)]

            m1, m2, m3 = st.columns(3)
            m1.metric("Matching Students", len(df))
            active_cnt = (df["status"] == "Active").sum() if "status" in df.columns else len(df)
            m2.metric("Active Enrollments", int(active_cnt))
            depts_represented = df["department"].nunique() if "department" in df.columns else 0
            m3.metric("Departments Represented", depts_represented)

            st.dataframe(df, use_container_width=True)

    # -------------------------------------------------------------
    # SUB-TAB 2: Add New Student
    # -------------------------------------------------------------
    with sub_tab2:
      with tab_error_boundary("Add New Student", context="ui.student_mgmt.add"):
        st.subheader("➕ Register New Student Profile")
        st.write("Input student enrollment credentials. All fields are validated before database entry.")

        with st.form("add_student_form", clear_on_submit=False):
            a_col1, a_col2 = st.columns(2)
            with a_col1:
                new_id = st.text_input("Student ID *", placeholder="e.g. STU2050")
                new_name = st.text_input("Full Name *", placeholder="e.g. Ananya Roy")
                new_email = st.text_input("Email Address", placeholder="e.g. ananya.roy@university.edu")
            with a_col2:
                new_dept = st.selectbox("Department *", DEPARTMENTS)
                new_sem = st.number_input("Semester *", min_value=1, max_value=12, value=1)
                new_year = st.number_input("Enrollment Year", min_value=2015, max_value=2030, value=2024)
                new_status = st.selectbox("Enrollment Status", ["Active", "Inactive", "Suspended", "Graduated"])

            submitted = st.form_submit_button("Register Student")
            if submitted:
                if not new_id.strip() or not new_name.strip():
                    st.error("Fields 'Student ID' and 'Full Name' cannot be blank.")
                else:
                    try:
                        add_student(
                            student_id=new_id.strip(),
                            full_name=new_name.strip(),
                            department=new_dept,
                            semester=int(new_sem),
                            email=new_email.strip() if new_email.strip() else None,
                            enrollment_year=int(new_year),
                            status=new_status,
                            db_path=db_path
                        )
                        st.success(f"Student '{new_name}' (`{new_id}`) registered successfully!")
                        st.cache_data.clear()
                    except DuplicateStudentError as dup_err:
                        st.error(f"Duplicate Error: {dup_err}")
                    except ValidationError as val_err:
                        st.error(f"Validation Error: {val_err}")
                    except Exception as err:
                        st.error(f"Unexpected Error: {err}")

    # -------------------------------------------------------------
    # SUB-TAB 3: Update Profile
    # -------------------------------------------------------------
    with sub_tab3:
      with tab_error_boundary("Update Profile", context="ui.student_mgmt.update"):
        st.subheader("✏️ Update Existing Student Profile")

        students = get_all_students(db_path=db_path)
        if not students:
            st.info("No students registered to update.")
        else:
            student_id_options = [s["student_id"] for s in students]
            student_labels = {s["student_id"]: f"{s['student_id']} - {s['full_name']}" for s in students}

            selected_update_id = st.selectbox(
                "Select Student to Update",
                student_id_options,
                format_func=lambda x: student_labels.get(x, x)
            )

            current_stu = get_student_by_id(selected_update_id, db_path=db_path)
            if current_stu:
                st.write(f"Editing profile for: **{current_stu['full_name']}**")

                with st.form("update_student_form"):
                    u_col1, u_col2 = st.columns(2)
                    with u_col1:
                        up_name = st.text_input("Full Name", value=current_stu.get("full_name", ""))
                        up_email = st.text_input("Email", value=current_stu.get("email") or "")
                        cur_dept = current_stu.get("department", DEPARTMENTS[0])
                        dept_idx = DEPARTMENTS.index(cur_dept) if cur_dept in DEPARTMENTS else 0
                        up_dept = st.selectbox("Department", DEPARTMENTS, index=dept_idx)
                    with u_col2:
                        up_sem = st.number_input("Semester", min_value=1, max_value=12, value=int(current_stu.get("semester", 1)))
                        cur_year = int(current_stu.get("enrollment_year") or 2024)
                        up_year = st.number_input("Enrollment Year", min_value=2015, max_value=2030, value=cur_year)
                        statuses = ["Active", "Inactive", "Suspended", "Graduated"]
                        cur_status = current_stu.get("status", "Active")
                        stat_idx = statuses.index(cur_status) if cur_status in statuses else 0
                        up_status = st.selectbox("Status", statuses, index=stat_idx)

                    update_btn = st.form_submit_button("Save Profile Changes")
                    if update_btn:
                        update_payload = {
                            "full_name": up_name.strip(),
                            "email": up_email.strip() if up_email.strip() else None,
                            "department": up_dept,
                            "semester": int(up_sem),
                            "enrollment_year": int(up_year),
                            "status": up_status
                        }
                        try:
                            update_student(selected_update_id, update_payload, db_path=db_path)
                            st.success(f"Profile for `{selected_update_id}` updated successfully!")
                            st.cache_data.clear()
                        except ValidationError as err:
                            st.error(f"Validation Error: {err}")
                        except Exception as err:
                            st.error(f"Update failed: {err}")

    # -------------------------------------------------------------
    # SUB-TAB 4: Delete Record
    # -------------------------------------------------------------
    with sub_tab4:
      with tab_error_boundary("Delete Record", context="ui.student_mgmt.delete"):
        st.subheader("🗑️ Delete Student Record")
        st.warning("Caution: Deleting a student record will cascade delete all associated academic telemetry and attendance records.")

        students = get_all_students(db_path=db_path)
        if not students:
            st.info("No students registered to delete.")
        else:
            del_options = [s["student_id"] for s in students]
            del_labels = {s["student_id"]: f"{s['student_id']} - {s['full_name']} ({s['department']})" for s in students}

            selected_del_id = st.selectbox(
                "Select Student to Permanently Remove",
                del_options,
                format_func=lambda x: del_labels.get(x, x),
                key="del_selector"
            )

            del_stu = get_student_by_id(selected_del_id, db_path=db_path)
            if del_stu:
                safe_name = html.escape(str(del_stu.get("full_name", "")), quote=True)
                safe_sid = html.escape(str(del_stu.get("student_id", "")), quote=True)
                safe_dept = html.escape(str(del_stu.get("department", "")), quote=True)
                safe_sem = html.escape(str(del_stu.get("semester", "")), quote=True)
                safe_status = html.escape(str(del_stu.get("status", "")), quote=True)
                st.markdown(
                    f"""
                    <div style="background-color: #f8d7da; padding: 12px; border-radius: 8px; border: 1px solid #f5c6cb;">
                        <strong>Target Student:</strong> {safe_name} (<code>{safe_sid}</code>)<br>
                        <strong>Department:</strong> {safe_dept} | <strong>Semester:</strong> {safe_sem}<br>
                        <strong>Status:</strong> {safe_status}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write("")
                confirm_check = st.checkbox("I confirm that I want to permanently delete this student record and all associated records.")

                if st.button("Permanently Delete Student", type="primary", disabled=not confirm_check):
                    try:
                        delete_student(selected_del_id, db_path=db_path)
                        st.success(f"Student record `{selected_del_id}` successfully deleted from database.")
                        st.cache_data.clear()
                        st.rerun()
                    except StudentNotFoundError as err:
                        st.error(f"Student Not Found: {err}")
                    except Exception as err:
                        st.error(f"Deletion failed: {err}")
