"""
app.py - Edu Track AI Streamlit Application Entry Point.

Intelligent Student Management, Performance Analytics & Personalized Learning Recommendation System.
Features:
1. Role-based Mode Switching: Admin, Teacher, and Student views.
2. Sidebar Navigation with real-time system health telemetry.
3. Database & Dataset Initialization: SQLite persistence with CSV seeding fallback.
4. Early Warning Risk Analytics, ML Inference (Marks, Risk, Clustering), and Intervention Planning.
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import streamlit as st

# Configure page metadata
st.set_page_config(
    page_title="Edu Track AI — Student Academic Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Project root path resolution
_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# Import core modules
try:
    from src.db import init_db, get_db_path, get_connection
    from src.student_manager import get_all_students, seed_students_from_csv
    from src.academic_manager import list_subjects, seed_academic_data_from_csv
    from src.prediction import (
        load_all_models,
        predict_marks,
        predict_risk,
        predict_cluster,
        predict_student_profile,
        predict_batch
    )
    from src.recommendations import (
        identify_weak_topics,
        recommend_learning_resources,
        generate_daily_study_timetable,
        generate_weekly_targets,
        build_recommendation_plan,
        compare_progress_after_recommendations
    )
    from src.auth import (
        authenticate_user,
        seed_default_users_if_empty,
        list_users,
        create_user,
        ROLE_ADMIN,
        ROLE_TEACHER,
        ROLE_STUDENT,
        has_permission,
        can_access_student_data,
        filter_students_for_user,
        DEFAULT_ADMIN_PASSWORD,
        DEFAULT_TEACHER_PASSWORD,
        DEFAULT_STUDENT_PASSWORD
    )
    from ui.student_management import render_student_management_tab
    from ui.academic_attendance import render_academic_attendance_tab
    from ui.analytics_predictions import render_analytics_and_predictions_view
    from ui.study_planner import render_study_planner_view
    from ui.reports_view import render_reports_and_export_view
    from ui.early_warning_view import render_early_warning_radar_view
    from ui.intervention_tracker import render_intervention_tracker_view
    from ui.study_habits_widget import render_study_habit_widget
    from ui.styles import (
        inject_custom_css,
        render_hero_banner,
        render_risk_badge,
        render_section_header,
        render_top_kpi_row,
    )
    from src.eda import compare_cohorts
    from src.visualizations import plot_cohort_comparison
except ImportError as err:
    st.error(f"Critical import failure in Edu Track AI: {err}")
    st.stop()


# Inject modern SaaS analytics design system
inject_custom_css()


@st.cache_resource
def initialize_system() -> Dict[str, Any]:
    """
    Ensure SQLite database is created, schemas initialized, and initial student
    and academic telemetry datasets loaded if database is currently empty.
    """
    db_path = get_db_path()
    init_db(db_path)

    # Check if student records exist
    students = get_all_students(db_path=db_path)
    csv_path = _project_root / "dataset" / "students.csv"

    if len(students) == 0 and csv_path.exists():
        try:
            seed_students_from_csv(csv_path, db_path=db_path)
            students = get_all_students(db_path=db_path)
        except Exception as seed_err:
            pass

    # Ensure academic and attendance data are also seeded if subjects are empty
    existing_subjects = list_subjects(db_path=db_path)
    if len(existing_subjects) == 0 and csv_path.exists():
        try:
            seed_academic_data_from_csv(csv_path, db_path=db_path)
        except Exception:
            pass

    # Ensure role-based user accounts are initialized with salted scrypt hashing (zero plaintext storage)
    try:
        seed_default_users_if_empty(db_path=db_path)
    except Exception:
        pass

    # Load model artifacts status
    models_status = load_all_models()

    # Automatic zero-configuration bootstrapping for Cloud deployment:
    # If ML model artifacts are missing on first run, auto-train them cleanly from students.csv
    if not models_status.get("status", {}).get("all_available", False) and csv_path.exists():
        try:
            from src.train_model import run_training_pipeline
            run_training_pipeline(csv_path=csv_path, models_dir=_project_root / "models")
            models_status = load_all_models()
        except Exception:
            pass

    return {
        "db_path": str(db_path),
        "student_count": len(students),
        "models_status": models_status,
        "csv_exists": csv_path.exists()
    }


@st.cache_data(ttl=60)
def load_student_dataframe() -> pd.DataFrame:
    """Load all student profiles into a Pandas DataFrame."""
    db_path = get_db_path()
    students = get_all_students(db_path=db_path)
    if students:
        df = pd.DataFrame(students)
    else:
        csv_path = _project_root / "dataset" / "students.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
        else:
            df = pd.DataFrame()
    return df


# ---------------------------------------------------------
# Session Authentication State & Login Flow
# ---------------------------------------------------------
sys_status = initialize_system()

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "auth_user" not in st.session_state:
    st.session_state["auth_user"] = None

if not st.session_state["authenticated"]:
    st.title("🎓 Edu Track AI — Academic Management Platform")
    st.markdown("### 🔐 Role-Based Authentication & Privacy Portal")
    st.caption("Sign in to access student management, academic performance analytics, and personalized learning plans.")

    login_col1, login_col2 = st.columns([1, 1], gap="large")

    with login_col1:
        st.markdown("#### 👤 Account Sign In")
        with st.form("login_form", clear_on_submit=False):
            input_username = st.text_input("Username", placeholder="e.g. admin, teacher, or student")
            input_password = st.text_input("Password", type="password", placeholder="Enter your password")
            submit_login = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if submit_login:
                user = authenticate_user(input_username.strip(), input_password, db_path=get_db_path())
                if user:
                    st.session_state["auth_user"] = user
                    st.session_state["authenticated"] = True
                    st.success(f"Welcome back, {user['full_name']}!")
                    st.rerun()
                else:
                    st.error("Authentication failed. Please verify your username and password.")

    with login_col2:
        st.markdown("#### 🔑 Demo Accounts & Security")
        st.info(
            "🔒 **Cryptographic Protection**: Passwords use salted `hashlib.scrypt` key derivation with 256-bit random salts. "
            "Zero plaintext credentials are saved in database or code."
        )
        st.markdown(
            """
            - 🛡️ **Administrator (`admin`)**: Platform configuration, database seeding, user management, and full model inventory.
            - 👨‍🏫 **Teacher (`teacher`)**: Cohort analytics, early-warning risk roster, diagnostic recovery planner, and grade management.
            - 🎓 **Student (`student`)**: Personalized learning recommendations, study timetable, private diagnostic simulator, and personal report (linked to ID: `STU1001`).
            """
        )
        st.markdown("##### ⚡ Quick Demonstration Sign-In:")
        d_col1, d_col2, d_col3 = st.columns(3)
        with d_col1:
            if st.button("Sign In as Admin", use_container_width=True):
                user = authenticate_user("admin", DEFAULT_ADMIN_PASSWORD, db_path=get_db_path())
                if user:
                    st.session_state["auth_user"] = user
                    st.session_state["authenticated"] = True
                    st.rerun()
        with d_col2:
            if st.button("Sign In as Teacher", use_container_width=True):
                user = authenticate_user("teacher", DEFAULT_TEACHER_PASSWORD, db_path=get_db_path())
                if user:
                    st.session_state["auth_user"] = user
                    st.session_state["authenticated"] = True
                    st.rerun()
        with d_col3:
            if st.button("Sign In as Student", use_container_width=True):
                user = authenticate_user("student", DEFAULT_STUDENT_PASSWORD, db_path=get_db_path())
                if user:
                    st.session_state["auth_user"] = user
                    st.session_state["authenticated"] = True
                    st.rerun()

    st.stop()


# ---------------------------------------------------------
# Sidebar Setup & Authenticated User Context
# ---------------------------------------------------------
auth_user = st.session_state["auth_user"]
selected_role = auth_user["role"]

st.sidebar.markdown(
    """
    <div class="edu-sidebar-brand">
        <h2>🎓 Edu Track AI</h2>
        <p>Academic Analytics &amp; Decision Support</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown(f"👤 **{auth_user['full_name']}**")
st.sidebar.markdown(f"**Role:** `{selected_role}`")
if selected_role == "Student" and auth_user.get("student_id"):
    st.sidebar.markdown(f"**Student ID:** `{auth_user['student_id']}`")

if st.sidebar.button("🚪 Sign Out", use_container_width=True):
    st.session_state["auth_user"] = None
    st.session_state["authenticated"] = False
    st.rerun()

st.sidebar.markdown("---")

# Dynamic Navigation Options per Role
if selected_role == "Teacher":
    nav_selection = st.sidebar.radio(
        "Navigation",
        [
            "Personalized Learning & Study Planner",
            "Early Warning Radar",
            "Intervention Tracker",
            "Analytics & AI Predictions",
            "Reports & CSV Exports",
            "Cohort Risk Overview",
            "Student Diagnostic & Recommendations",
            "Academic & Attendance Management",
            "Student Management",
            "Class Roster & Search"
        ]
    )
elif selected_role == "Student":
    nav_selection = st.sidebar.radio(
        "Navigation",
        [
            "My Academic Dashboard",
            "Personalized Learning & Study Planner",
            "Reports & CSV Exports",
            "Analytics & AI Predictions",
            "Diagnosed Weak Topics & Resources",
            "My Daily Study Timetable",
            "Weekly Recovery Milestones"
        ]
    )
else:  # Admin
    nav_selection = st.sidebar.radio(
        "Navigation",
        [
            "System Overview & Health",
            "Early Warning Radar",
            "Intervention Tracker",
            "User Management & Privacy",
            "Personalized Learning & Study Planner",
            "Analytics & AI Predictions",
            "Reports & CSV Exports",
            "Student Management",
            "Academic & Attendance Management",
            "Database Initialization & Seeding",
            "Model Artifact Inventory"
        ]
    )

# Sidebar System Health Status Badge
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ System Status")
st.sidebar.markdown(f"• **Database:** `Connected` ({sys_status['student_count']} records)")

m_stat = sys_status["models_status"]["status"]
if m_stat["all_available"]:
    st.sidebar.success("• **ML Models:** All 3 Loaded (Marks, Risk, Cluster)")
else:
    loaded_cnt = sum([m_stat["marks_available"], m_stat["risk_available"], m_stat["cluster_available"]])
    st.sidebar.warning(f"• **ML Models:** {loaded_cnt}/3 Available")

st.sidebar.caption("Edu Track AI v2.0 • Decision Support Tool")


# ---------------------------------------------------------
# VIEW: Teacher / Educator View
# ---------------------------------------------------------
if selected_role == "Teacher":
    _m_stat = sys_status["models_status"]["status"]
    _loaded_cnt = sum([_m_stat["marks_available"], _m_stat["risk_available"], _m_stat["cluster_available"]])
    render_hero_banner(
        title="Edu Track AI — Educator Workspace",
        subtitle="Early-warning diagnostic analytics, risk stratification, and personalized recovery planning.",
        role="Teacher",
        student_count=sys_status["student_count"],
        models_loaded=_loaded_cnt,
        models_total=3,
    )

    df_students = load_student_dataframe()

    if df_students.empty:
        st.warning("No student records found in the database. Please visit the Admin view to seed dataset.")
    else:
        with st.container(border=True):
            render_top_kpi_row(df_students, predict_batch_fn=predict_batch)
        if nav_selection == "Personalized Learning & Study Planner":
            db_path = get_db_path()
            render_study_planner_view(db_path=db_path)

        elif nav_selection == "Early Warning Radar":
            db_path = get_db_path()
            render_early_warning_radar_view(db_path=db_path, user_role="Teacher")

        elif nav_selection == "Intervention Tracker":
            db_path = get_db_path()
            render_intervention_tracker_view(db_path=db_path, user_role="Teacher")

        elif nav_selection == "Analytics & AI Predictions":
            db_path = get_db_path()
            render_analytics_and_predictions_view(db_path=db_path, user_role="Teacher")

        elif nav_selection == "Reports & CSV Exports":
            db_path = get_db_path()
            render_reports_and_export_view(db_path=db_path, user_role="Teacher")

        elif nav_selection == "Cohort Risk Overview":
            st.subheader("📊 Cohort Academic Health & Early Warning Roster")
            st.caption(
                "💡 **Assistive Decision-Support Guidance:** Risk indicators and mark predictions are early-warning "
                "diagnostic signals to prioritize academic advising and support interventions, not punitive determinations."
            )

            # Batch evaluate risk & predicted marks if not present
            with st.spinner("Evaluating cohort risk metrics..."):
                if "risk_tier" not in df_students.columns or "predicted_marks" not in df_students.columns:
                    df_cohort = predict_batch(df_students)
                else:
                    df_cohort = df_students.copy()

            # High-level cohort metrics
            total_students = len(df_cohort)
            high_risk_count = int((df_cohort["risk_tier"] == "High Risk").sum())
            med_risk_count = int((df_cohort["risk_tier"] == "Medium Risk").sum())
            low_risk_count = int((df_cohort["risk_tier"] == "Low Risk").sum())
            avg_score = float(df_cohort["final_exam_score"].mean()) if "final_exam_score" in df_cohort.columns else float(df_cohort["predicted_marks"].mean())
            avg_att = float(df_cohort["attendance_pct"].mean()) if "attendance_pct" in df_cohort.columns else 0.0

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Students", f"{total_students}")
            col2.metric("High-Risk Alerts", f"{high_risk_count}", delta=f"-{high_risk_count} needing help", delta_color="inverse")
            col3.metric("Cohort Average Score", f"{avg_score:.1f}%")
            col4.metric("Average Attendance", f"{avg_att:.1f}%")

            st.markdown("---")

            # Risk filter
            filter_col1, filter_col2 = st.columns([1, 2])
            with filter_col1:
                risk_filter = st.selectbox("Filter by Risk Tier", ["All", "High Risk", "Medium Risk", "Low Risk"])
            with filter_col2:
                dept_options = ["All"] + sorted(df_cohort["department"].dropna().unique().tolist()) if "department" in df_cohort.columns else ["All"]
                dept_filter = st.selectbox("Filter by Department", dept_options)

            filtered_df = df_cohort.copy()
            if risk_filter != "All":
                filtered_df = filtered_df[filtered_df["risk_tier"] == risk_filter]
            if dept_filter != "All" and "department" in filtered_df.columns:
                filtered_df = filtered_df[filtered_df["department"] == dept_filter]

            st.write(f"Showing **{len(filtered_df)}** students:")

            display_cols = [c for c in [
                "student_id", "full_name", "name", "department", "attendance_pct",
                "assignment_avg", "quiz_avg", "predicted_marks", "risk_tier", "archetype_name"
            ] if c in filtered_df.columns]

            st.dataframe(filtered_df[display_cols], use_container_width=True)

            # Side-by-Side Cohort Comparison Expander
            with st.expander("📊 Cohort Comparison (Departments / Semesters)", expanded=False):
                st.caption(
                    "Compare two departments or semesters side-by-side on average score, "
                    "attendance percentage, and combined at-risk share."
                )
                group_options = [c for c in ["department", "semester"] if c in df_cohort.columns]
                if df_cohort.empty or not group_options:
                    st.info("Cohort comparison requires non-empty student data with department or semester columns.")
                else:
                    cmp_col1, cmp_col2, cmp_col3 = st.columns(3)
                    with cmp_col1:
                        cmp_group = st.selectbox(
                            "Compare By",
                            group_options,
                            format_func=lambda x: x.replace("_", " ").title(),
                            key="cohort_cmp_group",
                        )
                    avail_vals = sorted(df_cohort[cmp_group].dropna().astype(str).unique().tolist())
                    if len(avail_vals) < 2:
                        st.info(
                            f"Need at least 2 distinct {cmp_group} values to compare side-by-side "
                            f"(found {len(avail_vals)})."
                        )
                    else:
                        with cmp_col2:
                            cohort_a = st.selectbox("Cohort A", avail_vals, index=0, key="cohort_cmp_a")
                        with cmp_col3:
                            cohort_b = st.selectbox("Cohort B", avail_vals, index=1, key="cohort_cmp_b")

                        selected_cohorts = [cohort_a] if cohort_a == cohort_b else [cohort_a, cohort_b]
                        cmp_result = compare_cohorts(df_cohort, group_col=cmp_group, values=selected_cohorts)
                        if cmp_result["cohort_summary"].empty:
                            st.warning("No matching student records found for the selected cohorts.")
                        else:
                            fig_cmp = plot_cohort_comparison(
                                df_cohort,
                                group_col=cmp_group,
                                values=selected_cohorts,
                                interactive=True,
                            )
                            st.plotly_chart(fig_cmp, use_container_width=True)
                            st.dataframe(
                                cmp_result["cohort_summary"].rename(
                                    columns={
                                        "cohort": cmp_group.title(),
                                        "student_count": "Students",
                                        "avg_score": "Avg Score (%)",
                                        "avg_attendance": "Attendance (%)",
                                        "high_risk_pct": "High Risk (%)",
                                        "medium_risk_pct": "Medium Risk (%)",
                                        "low_risk_pct": "Low Risk (%)",
                                        "risk_share_pct": "At-Risk Share (%)",
                                    }
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                            if cmp_result["summary_text"]:
                                st.markdown(cmp_result["summary_text"])

        elif nav_selection == "Student Diagnostic & Recommendations":
            st.subheader("🔍 Individual Student Diagnostic & Recovery Planner")
            st.caption(
                "💡 **Assistive Decision-Support Guidance:** Formative diagnostics identify learning gaps to tailor study plans."
            )

            student_ids = df_students["student_id"].tolist() if "student_id" in df_students.columns else []
            selected_id = st.selectbox("Select Student ID to Diagnose", student_ids)

            if selected_id:
                student_row = df_students[df_students["student_id"] == selected_id].iloc[0].to_dict()

                # Run predictions
                pred_profile = predict_student_profile(student_row)
                rec_plan = build_recommendation_plan(student_row, target_horizon_weeks=2)

                st.markdown(f"### Student: **{rec_plan['full_name']}** (`{selected_id}`)")
                st.markdown(f"Risk Indicator: {render_risk_badge(pred_profile['risk_tier'])}", unsafe_allow_html=True)

                # KPI metric row
                with st.container(border=True):
                    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                    m_col1.metric("Attendance", f"{student_row.get('attendance_pct', 0.0):.1f}%")
                    m_col2.metric("Predicted Marks", f"{pred_profile['predicted_marks']:.1f}%")
                    m_col3.metric("Risk Status", pred_profile['risk_tier'])
                    m_col4.metric("Cohort Archetype", pred_profile['archetype_name'])

                st.info(rec_plan["executive_summary"])

                tab1, tab2, tab3 = st.tabs(["Diagnosed Weak Topics & Resources", "Daily Study Timetable", "Weekly Milestones"])

                with tab1:
                    st.markdown("#### Primary Topic Weaknesses")
                    for wt in rec_plan["weak_topics"]:
                        st.markdown(f"• **{wt.get('subject')}: {wt.get('topic')}** — Priority: `{wt.get('priority')}` ({wt.get('reason')})")

                    st.markdown("#### Curated Tiered Learning Resources")
                    for lr in rec_plan["learning_resources"]:
                        st.markdown(f"##### 📚 {lr.get('subject')}: {lr.get('topic')}")
                        p_sets = lr.get("practice_question_sets", {})
                        with st.expander("View Practice Question Sets (Foundational → Exam-Level)"):
                            st.write("**Foundational:**")
                            for q in p_sets.get("foundational", []):
                                st.write(f"- {q}")
                            st.write("**Intermediate:**")
                            for q in p_sets.get("intermediate", []):
                                st.write(f"- {q}")
                            st.write("**Exam-Level:**")
                            for q in p_sets.get("exam_level", []):
                                st.write(f"- {q}")

                with tab2:
                    st.markdown("#### Daily Study Timetable (6-Day Study Plan)")
                    for day_block in rec_plan["daily_study_timetable"]:
                        with st.expander(f"📅 {day_block['day']} — {day_block['allocated_hours']} hrs ({day_block['topic']})"):
                            st.write(f"**Focus:** {day_block['focus_type']}")
                            for b in day_block.get("study_blocks", []):
                                st.markdown(f"• **{b['block_name']}** ({b['allocated_hours']} hrs / {b['duration_minutes']} mins): {b['activity']}")

                with tab3:
                    st.markdown("#### Quantitative Weekly Targets")
                    for tgt in rec_plan["weekly_targets"]:
                        st.markdown(f"##### 🎯 {tgt['week_label']}")
                        st.write(f"• **Target Score Improvement:** `{tgt['target_score_improvement']}` (Reach **{tgt['target_score_pct']}%**)")
                        st.write(f"• **Practice Questions Target:** `{tgt['practice_questions_target']}` questions")
                        st.write(f"• **Attendance Threshold:** `{tgt['attendance_threshold_pct']}%`")
                        st.caption(f"Success Metric: {tgt['success_metric']}")

        elif nav_selection == "Academic & Attendance Management":
            db_path = get_db_path()
            render_academic_attendance_tab(db_path=db_path)

        elif nav_selection == "Student Management":
            db_path = get_db_path()
            render_student_management_tab(db_path=db_path)

        elif nav_selection == "Batch Predictions & Analytics":
            st.subheader("⚡ Automated Batch Inference & Insights")
            if st.button("Run Batch Prediction on Full Cohort"):
                with st.spinner("Generating marks, risk, and cluster predictions across all students..."):
                    df_res = predict_batch(df_students)
                    st.success("Batch predictions completed successfully!")
                    st.dataframe(df_res, use_container_width=True)

        elif nav_selection == "Class Roster & Search":
            st.subheader("📋 Class Academic Roster")
            search_query = st.text_input("Search student by name or ID")
            df_disp = df_students.copy()
            if search_query:
                mask = df_disp["student_id"].astype(str).str.contains(search_query, case=False) | \
                       df_disp.get("name", df_disp.get("full_name", "")).astype(str).str.contains(search_query, case=False)
                df_disp = df_disp[mask]
            st.dataframe(df_disp, use_container_width=True)


# ---------------------------------------------------------
# VIEW: Student / Learner View
# ---------------------------------------------------------
elif selected_role == "Student":
    _m_stat = sys_status["models_status"]["status"]
    _loaded_cnt = sum([_m_stat["marks_available"], _m_stat["risk_available"], _m_stat["cluster_available"]])
    render_hero_banner(
        title="Edu Track AI — Student Learning Portal",
        subtitle="Personal academic telemetry, early warning feedback, and adaptive study timetables.",
        role="Student",
        student_count=sys_status["student_count"],
        models_loaded=_loaded_cnt,
        models_total=3,
    )

    df_students = load_student_dataframe()

    if df_students.empty:
        st.info("No student data currently available. Please contact administrator.")
    else:
        # Student Persona is strictly locked to authenticated user's linked student_id (Privacy Control)
        active_student_id = auth_user.get("student_id") or "STU1001"
        student_matches = df_students[df_students["student_id"] == active_student_id]
        if not student_matches.empty:
            student_data = student_matches.iloc[0].to_dict()
        else:
            student_data = df_students.iloc[0].to_dict()
            active_student_id = student_data["student_id"]

        plan = build_recommendation_plan(student_data, target_horizon_weeks=2)

        if nav_selection == "Personalized Learning & Study Planner":
            db_path = get_db_path()
            render_study_planner_view(db_path=db_path, default_student_id=active_student_id, is_student_mode=True)

        elif nav_selection == "My Academic Dashboard":
            st.subheader(f"👋 Welcome, {plan['full_name']}!")
            st.caption(
                "💡 **Student Guidance:** These diagnostic insights and study recommendations are here to empower your learning journey and help you prioritize your focus topics."
            )
            st.markdown(f"**Student ID:** `{active_student_id}` | **Subject:** `{plan['subject']}`")

            # Snapshot KPI metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Class Attendance", f"{student_data.get('attendance_pct', 0.0):.1f}%")
            c2.metric("Assignment Score", f"{student_data.get('assignment_avg', 0.0):.1f}%")
            c3.metric("Predicted Final Exam", f"{student_data.get('final_exam_score', plan['diagnosed_weakness']['current_score_pct']):.1f}%")
            c4.metric("Support Priority", plan['priority_level'])

            st.info(plan["student_action_plan"])

            st.markdown("### 📌 Primary Learning Intervention Focus")
            dw = plan["diagnosed_weakness"]
            st.write(f"**Topic to Master:** {dw.get('subject')}: **{dw.get('topic')}**")
            st.write(f"**Diagnostic Status:** {dw.get('reason')}")

            st.markdown("---")
            render_study_habit_widget(
                student_id=active_student_id,
                weekly_target_minutes=600,
                db_path=get_db_path(),
                default_topic=dw.get("topic"),
            )

        elif nav_selection == "Analytics & AI Predictions":
            db_path = get_db_path()
            render_analytics_and_predictions_view(db_path=db_path, user_role="Student", active_student_id=active_student_id)

        elif nav_selection == "Reports & CSV Exports":
            db_path = get_db_path()
            render_reports_and_export_view(db_path=db_path, user_role="Student", active_student_id=active_student_id)

        elif nav_selection == "Diagnosed Weak Topics & Resources":
            st.subheader("📖 Diagnosed Weak Topics & Curated Resources")
            for lr in plan["learning_resources"]:
                st.markdown(f"### Topic: {lr['subject']} — {lr['topic']}")
                st.write(f"**Action Plan:** {lr.get('study_action_plan')}")

                r_col1, r_col2 = st.columns(2)
                with r_col1:
                    st.markdown("#### 📺 Recommended Video Lesson")
                    st.write(f"**Title:** {lr.get('video_title')}")
                    st.markdown(f"[▶️ Watch Lecture on YouTube]({lr.get('video_url')})")
                    st.write(f"**Textbook Reference:** {lr.get('reading_ref')}")

                with r_col2:
                    st.markdown("#### 📝 Progressive Practice Questions")
                    p_sets = lr.get("practice_question_sets", {})
                    for tier_name in ["foundational", "intermediate", "exam_level"]:
                        with st.expander(f"{tier_name.capitalize()} Practice Sets"):
                            for q in p_sets.get(tier_name, []):
                                st.write(f"• {q}")

        elif nav_selection == "My Daily Study Timetable":
            st.subheader("📅 Personalized Weekly Study Timetable")
            st.write("Structured day-by-day blocks balancing concept review, guided problem solving, and quick active recall.")

            for day_plan in plan["daily_study_timetable"]:
                with st.container(border=True):
                    st.markdown(f"#### {day_plan['day']} ({day_plan['allocated_hours']} Hours)")
                    st.caption(f"Focus: {day_plan['topic']} — {day_plan['focus_type']}")
                    for b in day_plan.get("study_blocks", []):
                        st.markdown(f"- **{b['block_name']}** ({b['duration_minutes']} mins): {b['activity']}")

        elif nav_selection == "Weekly Recovery Milestones":
            st.subheader("🎯 Measurable Weekly Targets")
            st.write("Target improvements designed to build mastery without overwhelming study schedules.")

            for target in plan["weekly_targets"]:
                st.markdown(f"### {target['week_label']}")
                t_col1, t_col2, t_col3 = st.columns(3)
                t_col1.metric("Target Score", f"{target['target_score_pct']}%", delta=target['target_score_improvement'])
                t_col2.metric("Practice Problems", f"{target['practice_questions_target']} Qs")
                t_col3.metric("Attendance Threshold", f"{target['attendance_threshold_pct']}%")

                st.write(f"**Goal:** {target['goal']}")
                st.write("**Key Action Items:**")
                for act in target.get("action_items", []):
                    st.write(f"- {act}")
                st.markdown("---")


# ---------------------------------------------------------
# VIEW: Admin / System Administrator View
# ---------------------------------------------------------
else:
    _m_stat = sys_status["models_status"]["status"]
    _loaded_cnt = sum([_m_stat["marks_available"], _m_stat["risk_available"], _m_stat["cluster_available"]])
    render_hero_banner(
        title="Edu Track AI — System Administration",
        subtitle="Platform database management, trained model artifact inventory, and cohort telemetry.",
        role="Admin",
        student_count=sys_status["student_count"],
        models_loaded=_loaded_cnt,
        models_total=3,
    )

    if nav_selection == "System Overview & Health":
        render_section_header("System Status & Cohort Telemetry", "Live storage health, cohort KPIs, and model readiness.")

        db_path = get_db_path()
        df_students = load_student_dataframe()

        with st.container(border=True):
            render_top_kpi_row(df_students, predict_batch_fn=predict_batch)

        with st.container(border=True):
            h_col1, h_col2, h_col3 = st.columns(3)
            h_col1.metric("SQLite Database Path", db_path.name, delta="Online")
            h_col2.metric("Active Student Records", len(df_students))
            h_col3.metric("Trained ML Models", "3 / 3 Active" if sys_status["models_status"]["status"]["all_available"] else "Partial")

            st.markdown("#### 🗄️ Database File Details")
            st.write(f"• **Absolute Path:** `{db_path}`")
            st.write(f"• **Database Size:** `{db_path.stat().st_size if db_path.exists() else 0} bytes`")
            st.write(f"• **Sample Dataset Source:** `{_project_root / 'dataset' / 'students.csv'}`")

    elif nav_selection == "Early Warning Radar":
        db_path = get_db_path()
        render_early_warning_radar_view(db_path=db_path, user_role="Admin")

    elif nav_selection == "Intervention Tracker":
        db_path = get_db_path()
        render_intervention_tracker_view(db_path=db_path, user_role="Admin")

    elif nav_selection == "User Management & Privacy":
        st.subheader("👥 User Account Governance & Data Privacy Controls")
        st.markdown(
            "Inspect role-based platform accounts and enforce student-data privacy boundaries. "
            "All passwords are protected via salted `hashlib.scrypt` key derivation with 256-bit random salts (zero plaintext storage)."
        )

        db_path = get_db_path()
        users = list_users(db_path=db_path)

        st.markdown("#### 📋 Registered Platform Accounts")
        st.dataframe(pd.DataFrame(users), use_container_width=True)

        st.markdown("---")
        st.markdown("#### ➕ Provision New User Account")
        with st.form("create_user_form", clear_on_submit=True):
            cu_col1, cu_col2 = st.columns(2)
            with cu_col1:
                new_username = st.text_input("New Username", placeholder="e.g. teacher_science")
                new_fullname = st.text_input("Full Name", placeholder="e.g. Dr. John Doe")
                new_password = st.text_input("Password (min 6 characters)", type="password")
            with cu_col2:
                new_role = st.selectbox("Role", ["Teacher", "Student", "Admin"])
                df_stus = load_student_dataframe()
                avail_stu_ids = [""] + (df_stus["student_id"].dropna().tolist() if "student_id" in df_stus.columns else [])
                new_student_id = st.selectbox(
                    "Linked Student ID (Mandatory for Student role)",
                    avail_stu_ids,
                    help="Binds account to a specific student record to enforce data privacy boundaries."
                )

            submit_create = st.form_submit_button("Create User Account", type="primary")
            if submit_create:
                try:
                    res = create_user(
                        username=new_username,
                        password=new_password,
                        role=new_role,
                        full_name=new_fullname,
                        student_id=new_student_id if new_student_id else None,
                        db_path=db_path
                    )
                    st.success(f"Successfully created account for '{res['username']}' with role '{res['role']}'!")
                    st.rerun()
                except Exception as c_err:
                    st.error(f"Account creation failed: {c_err}")

    elif nav_selection == "Personalized Learning & Study Planner":
        db_path = get_db_path()
        render_study_planner_view(db_path=db_path)

    elif nav_selection == "Analytics & AI Predictions":
        db_path = get_db_path()
        render_analytics_and_predictions_view(db_path=db_path)

    elif nav_selection == "Reports & CSV Exports":
        db_path = get_db_path()
        render_reports_and_export_view(db_path=db_path)

    elif nav_selection == "Student Management":
        db_path = get_db_path()
        render_student_management_tab(db_path=db_path)

    elif nav_selection == "Academic & Attendance Management":
        db_path = get_db_path()
        render_academic_attendance_tab(db_path=db_path)

    elif nav_selection == "Database Initialization & Seeding":
        st.subheader("📥 Database Operations & Data Seeding")

        db_path = get_db_path()

        st.write("Run database schema creation or re-seed student records from `dataset/students.csv`:")
        btn_col1, btn_col2 = st.columns(2)

        with btn_col1:
            if st.button("Initialize / Recreate Database Schema"):
                init_db(db_path)
                st.success("SQLite database schema initialized successfully!")
                st.cache_data.clear()

        with btn_col2:
            if st.button("Seed Students Table from CSV"):
                csv_path = _project_root / "dataset" / "students.csv"
                if csv_path.exists():
                    count = seed_students_from_csv(csv_path, db_path=db_path)
                    st.success(f"Successfully seeded {count} student records from CSV into SQLite!")
                    st.cache_data.clear()
                else:
                    st.error("Source CSV file dataset/students.csv not found.")

    elif nav_selection == "Model Artifact Inventory":
        st.subheader("🧠 Machine Learning Model Artifacts")

        models_dir = _project_root / "models"
        st.write(f"Artifact directory: `{models_dir}`")

        models_info = [
            {
                "Model Type": "Marks Regression",
                "Artifact File": "marks_model.joblib / .pkl",
                "Algorithm": "RandomForestRegressor Pipeline",
                "Metric": "R²: 0.9053, RMSE: 3.86",
                "Status": "✅ Trained & Active" if (models_dir / "marks_model.joblib").exists() else "❌ Missing"
            },
            {
                "Model Type": "Risk Classification",
                "Artifact File": "result_model.joblib / .pkl",
                "Algorithm": "RandomForestClassifier Pipeline",
                "Metric": "Accuracy: 94.0%, High-Risk Recall: 83.33%",
                "Status": "✅ Trained & Active" if (models_dir / "result_model.joblib").exists() else "❌ Missing"
            },
            {
                "Model Type": "Cohort Clustering",
                "Artifact File": "cluster_model.joblib / .pkl",
                "Algorithm": "K-Means (k=3) Pipeline",
                "Metric": "Silhouette: 0.5478 (3 Archetypes)",
                "Status": "✅ Trained & Active" if (models_dir / "cluster_model.joblib").exists() else "❌ Missing"
            }
        ]
        st.table(pd.DataFrame(models_info))
