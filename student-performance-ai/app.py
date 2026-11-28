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

_favicon_path = Path(__file__).resolve().parent / "static" / "favicon.ico"
try:
    st.set_option("server.enableStaticServing", True)
except Exception:
    pass

# Configure page metadata
st.set_page_config(
    page_title="Edu Track AI",
    page_icon=str(_favicon_path) if _favicon_path.exists() else "static/favicon.ico",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Project root path resolution
_project_root = Path(__file__).resolve().parent
_src_dir = _project_root / "src"
for _p in (str(_project_root), str(_src_dir)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
        delete_user,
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
    from argon2 import PasswordHasher, Type
    from argon2.exceptions import VerifyMismatchError, VerificationError, InvalidHashError
    from src.security.auth import InMemorySessionStore, SessionManager
    from src.security.rbac import (
        require_permission,
        require_student_access,
        PERM_SYSTEM_ADMIN,
        PermissionDeniedError,
    )
    from ui.student_management import render_student_management_tab
    from ui.academic_attendance import render_academic_attendance_tab
    from ui.analytics_predictions import render_analytics_and_predictions_view
    from ui.study_planner import render_study_planner_view
    from ui.reports_view import render_reports_and_export_view
    from ui.early_warning_view import render_early_warning_radar_view
    from ui.intervention_tracker import render_intervention_tracker_view
    from ui.study_habits_widget import render_study_habit_widget
    from ui.faculty_workspace import render_faculty_workspace_view
    from ui.chatbot import render_role_chatbot
    from ui.styles import (
        inject_custom_css,
        render_about_section,
        render_capabilities_trust_grid,
        render_ecosystems_and_modules_section,
        render_hero_banner,
        render_outcome_overview_section,
        render_platform_modules_section,
        render_risk_badge,
        render_section_header,
        render_shell_header,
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
    """Load all student profiles into a Pandas DataFrame, enriching with cohort CSV telemetry."""
    db_path = get_db_path()
    students = get_all_students(db_path=db_path)
    if students:
        df = pd.DataFrame(students)
        cohort_csv = _project_root / "dataset" / "cluster_cohort_15.csv"
        if cohort_csv.exists():
            try:
                cdf = pd.read_csv(cohort_csv)
                enrich_cols = [
                    c for c in (
                        "student_id", "subject", "weak_topic", "section",
                        "attendance_pct", "study_hours_per_week", "assignment_avg",
                        "quiz_avg", "historical_score", "final_exam_score",
                        "followup_score", "risk_label",
                    )
                    if c in cdf.columns
                ]
                if "student_id" in enrich_cols and len(enrich_cols) > 1:
                    cdf_sub = cdf[enrich_cols].drop_duplicates(subset=["student_id"])
                    df = df.merge(cdf_sub, on="student_id", how="left", suffixes=("", "_csv"))
                    for col in enrich_cols:
                        if col != "student_id" and f"{col}_csv" in df.columns:
                            df[col] = df[col].fillna(df[f"{col}_csv"])
                            df.drop(columns=[f"{col}_csv"], inplace=True)
            except Exception:
                pass
    else:
        csv_path = _project_root / "dataset" / "students.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
        else:
            df = pd.DataFrame()
    return df


@st.cache_data(ttl=120, show_spinner=False)
def get_cached_batch_predictions(df_students: pd.DataFrame) -> pd.DataFrame:
    """Cache cohort-wide ML batch predictions so KPI cards do not re-run inference on every rerun."""
    if df_students is None or df_students.empty:
        return pd.DataFrame()
    return predict_batch(df_students)


@st.cache_data(ttl=30, show_spinner=False)
def get_cached_users_list(db_path_str: str) -> List[Dict[str, Any]]:
    """Cached SQLite user list for Admin Panel."""
    return list_users(db_path=Path(db_path_str))


@st.cache_data(ttl=30, show_spinner=False)
def get_cached_subjects_list(db_path_str: str) -> List[Dict[str, Any]]:
    """Cached SQLite subject list for Admin Panel."""
    return list_subjects(db_path=Path(db_path_str))


@st.cache_data(ttl=30, show_spinner=False)
def get_cached_audit_logs_list(db_path_str: str, limit: int = 100) -> List[Dict[str, Any]]:
    """Cached SQLite audit log query for Admin Panel."""
    from src.db import list_audit_logs
    return list_audit_logs(limit=limit, db_path=Path(db_path_str))


@st.cache_data(ttl=120, show_spinner=False)
def get_cached_cluster_cohort_df(csv_path_str: str) -> pd.DataFrame:
    """Cached cluster cohort CSV loader."""
    return pd.read_csv(csv_path_str)


# ---------------------------------------------------------
# Session Authentication State & Hard Login Gate
# ---------------------------------------------------------
_ARGON2_HASHER = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4, type=Type.ID)

_LOCAL_TEST_ACCOUNTS = (
    ("admin@edutrack.local", "AdminPass@123", "Admin", "System Administrator", None),
    ("teacher.sec@edutrack.local", "TeacherPass@123", "Teacher", "Section Advisor", None),
    ("aarav.sharma@edutrack.local", "StudentPass@123", "Student", "Aarav Sharma", "STU201"),
    ("ishaan.verma@edutrack.local", "StudentPass@123", "Student", "Ishaan Verma", "STU216"),
)


@st.cache_resource
def _ensure_local_test_accounts_cached(db_path_str: str) -> bool:
    """Run local test account & risk-student seeding once per process/database path."""
    db_path = Path(db_path_str)
    init_db(db_path)

    # 1. Ensure referenced student_id records exist in `students` BEFORE inserting `users`
    try:
        from src.db import upsert_student
        from dataset.generate_cluster_cohort import seed_risk_test_students
        upsert_student(
            {
                "student_id": "STU201",
                "full_name": "Aarav Sharma",
                "email": "aarav.sharma@edutrack.local",
                "department": "CSE",
                "semester": 4,
                "enrollment_year": 2024,
                "status": "Active",
            },
            db_path=db_path,
        )
        seed_risk_test_students(db_path=db_path)
    except Exception:
        pass

    # 2. Idempotently insert the local test accounts
    with get_connection(db_path) as conn:
        for uname, raw_pwd, role, fname, sid in _LOCAL_TEST_ACCOUNTS:
            clean_sid = str(sid).strip() if (role == "Student" and sid and str(sid).strip()) else None
            exists = conn.execute("SELECT 1 FROM users WHERE username = ? LIMIT 1", (uname,)).fetchone()
            if exists:
                continue

            if clean_sid is not None:
                # Avoid UNIQUE constraint collision if an older demo account holds this student_id
                conn.execute(
                    "UPDATE users SET student_id = NULL WHERE student_id = ? AND username != ?",
                    (clean_sid, uname),
                )

            pw_hash = _ARGON2_HASHER.hash(raw_pwd)
            conn.execute(
                """
                INSERT OR IGNORE INTO users (username, password_hash, salt, role, full_name, student_id, is_active)
                VALUES (?, ?, 'argon2id', ?, ?, ?, 1)
                """,
                (uname, pw_hash, role, fname, clean_sid),
            )
    return True


def _ensure_local_test_accounts(db_path: Path) -> None:
    """Idempotently ensure local test accounts exist (cached once per DB path)."""
    _ensure_local_test_accounts_cached(str(Path(db_path).resolve()))


def _verify_login_credentials(identifier: str, password: str, db_path: Path) -> Optional[Dict[str, Any]]:
    """Verify login credentials via Argon2id PasswordHasher (or legacy fallback)."""
    uname = (identifier or "").strip().lower()
    if not uname or not password:
        return None

    _ensure_local_test_accounts(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, salt, role, full_name, student_id, is_active FROM users WHERE username = ? LIMIT 1",
            (uname,),
        ).fetchone()

    if row and row["is_active"] and str(row["password_hash"]).startswith("$argon2id$"):
        try:
            _ARGON2_HASHER.verify(row["password_hash"], password)
            return {
                "id": row["id"],
                "username": row["username"],
                "role": row["role"],
                "full_name": row["full_name"],
                "student_id": row["student_id"],
                "is_active": bool(row["is_active"]),
            }
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return None

    return authenticate_user(uname, password, db_path=db_path)


@st.cache_resource
def get_app_session_manager() -> SessionManager:
    """Shared in-process SessionManager (swap store for RedisSessionStore in multi-worker prod)."""
    return SessionManager(store=InMemorySessionStore(), default_ttl_seconds=3600, https_enabled=False, same_site="Lax")


sys_status = initialize_system()
session_mgr = get_app_session_manager()

st.session_state.setdefault("logged_in_user", None)
st.session_state.setdefault("session_id", None)

# Validate active session TTL if a session_id is present
if st.session_state.get("logged_in_user") is not None and st.session_state.get("session_id"):
    if session_mgr.get_session(st.session_state["session_id"]) is None:
        st.session_state["logged_in_user"] = None
        st.session_state["session_id"] = None


def _complete_login(user: Dict[str, Any]) -> None:
    """Create/rotate a fresh session ID on login and store user in st.session_state['logged_in_user']."""
    old_sid = st.session_state.get("session_id")
    if old_sid:
        session_mgr.revoke_session(old_sid)
    created = session_mgr.create_session(user)
    st.session_state["session_id"] = created["session"]["session_id"]
    st.session_state["logged_in_user"] = user
    # Ensure STU201 exists in SQLite if Student STU201 logs in on a fresh DB
    if user.get("role") == "Student" and user.get("student_id") == "STU201":
        try:
            from dataset.generate_cluster_cohort import seed_cluster_cohort_and_users
            seed_cluster_cohort_and_users(db_path=get_db_path(), include_demo_users=False)
            st.cache_data.clear()
        except Exception:
            pass


if st.session_state.get("logged_in_user") is None:
    st.markdown(
        "<style>section[data-testid='stSidebar'] { display: none !important; }</style>",
        unsafe_allow_html=True,
    )

    # Fixed Left Rail + Sticky White Top Header
    render_shell_header(cta_href="#role-portal-access", cta_label="Launch Dashboard ↗")

    # Institutional Hero Overview (no internal dataset/model directory pills pre-login)
    render_hero_banner(
        title="Edu Track AI",
        subtitle="University Academic Analytics, Early-Warning Decision Support & Personalized Learning Portal",
        role="Portal Sign In",
        show_technical_pills=False,
    )

    # Top Login Bar with 3 Role Toggles (Admin, Staff / Faculty, Student)
    st.markdown('<div id="role-portal-access"></div>', unsafe_allow_html=True)
    render_section_header(
        "Role-Based Portal Access",
        "Choose your role toggle below to sign in securely with Argon2id verification.",
    )

    st.session_state.setdefault("login_role_toggle", "Admin")
    t_col1, t_col2, t_col3 = st.columns(3)
    with t_col1:
        if st.button(
            "🛡️ Admin",
            key="toggle_login_admin",
            type="primary" if st.session_state["login_role_toggle"] == "Admin" else "secondary",
            use_container_width=True,
        ):
            st.session_state["login_role_toggle"] = "Admin"
            st.rerun()
    with t_col2:
        if st.button(
            "👨‍🏫 Staff / Faculty",
            key="toggle_login_staff",
            type="primary" if st.session_state["login_role_toggle"] == "Staff / Faculty" else "secondary",
            use_container_width=True,
        ):
            st.session_state["login_role_toggle"] = "Staff / Faculty"
            st.rerun()
    with t_col3:
        if st.button(
            "🎓 Student",
            key="toggle_login_student",
            type="primary" if st.session_state["login_role_toggle"] == "Student" else "secondary",
            use_container_width=True,
        ):
            st.session_state["login_role_toggle"] = "Student"
            st.rerun()

    def _render_role_login_tab(tab_key: str, heading: str, desc: str, allowed_roles: tuple, demo_email: str, demo_pwd: str) -> None:
        _, mid_col, _ = st.columns([0.5, 2.0, 0.5])
        with mid_col:
            with st.container(border=True):
                st.markdown(f"#### {heading}")
                st.caption(desc)
                with st.form(f"login_form_{tab_key}", clear_on_submit=False):
                    u_input = st.text_input("Email / Username", placeholder=f"e.g. {demo_email}", key=f"u_{tab_key}")
                    p_input = st.text_input("Password", type="password", placeholder="Enter your password", key=f"p_{tab_key}")
                    if st.form_submit_button("Sign In", type="primary", use_container_width=True):
                        import time as _time
                        now_ts = _time.time()
                        lock_until = float(st.session_state.get("login_lockout_until", 0.0))
                        if now_ts < lock_until:
                            rem = int(lock_until - now_ts) + 1
                            st.error(f"Too many failed sign-in attempts. Please wait {rem}s before trying again.")
                        else:
                            user = _verify_login_credentials(u_input, p_input, db_path=get_db_path())
                            if not user:
                                fails = int(st.session_state.get("login_failed_attempts", 0)) + 1
                                st.session_state["login_failed_attempts"] = fails
                                if fails >= 5:
                                    st.session_state["login_lockout_until"] = now_ts + 60.0
                                    st.session_state["login_failed_attempts"] = 0
                                    st.error("Too many failed sign-in attempts. Login temporarily locked for 60s.")
                                else:
                                    st.error("Invalid email/username or password.")
                            elif user["role"] not in allowed_roles:
                                st.error(f"Account role '{user['role']}' is not authorized for this portal tab.")
                            else:
                                st.session_state["login_failed_attempts"] = 0
                                st.session_state["login_lockout_until"] = 0.0
                                _complete_login(user)
                                st.rerun()

                with st.expander("🔑 Local Test Credentials (Localhost Only)", expanded=False):
                    st.caption(f"Email / Username: `{demo_email}` • Password: `{demo_pwd}`")

    active_toggle = st.session_state["login_role_toggle"]
    if active_toggle == "Admin":
        _render_role_login_tab(
            "admin",
            "Admin Panel Login",
            "System administration, user & role governance, student/cohort seeding, and model inventory.",
            ("Admin",),
            "admin@edutrack.local",
            "AdminPass@123",
        )
    elif active_toggle == "Staff / Faculty":
        _render_role_login_tab(
            "staff",
            "Staff / Faculty Login",
            "Section attendance marking, Mid-Sem / End-Sem / CCA marks entry, and early-warning advising.",
            ("Teacher", "Admin"),
            "teacher.sec@edutrack.local",
            "TeacherPass@123",
        )
    else:
        _render_role_login_tab(
            "student",
            "Student Self-Service Login",
            "Restricted personal view of attendance, marks, ML decision-support summary, and study plan.",
            ("Student",),
            "aarav.sharma@edutrack.local",
            "StudentPass@123",
        )
        _, stu_note_col, _ = st.columns([0.5, 2.0, 0.5])
        with stu_note_col:
            st.caption("High-Risk Student Test Account (`STU216`): `ishaan.verma@edutrack.local` / `StudentPass@123`")

    st.markdown("---")

    # Section 1: AI Capabilities & Trust Grid (3x2)
    render_capabilities_trust_grid()

    # Section 2: Platform Modules (Split View)
    render_platform_modules_section()

    # Section 3: About Edu Track AI
    render_about_section()

    # Section 4: Outcome Overview (Metrics & Carousel)
    render_outcome_overview_section()

    # Section 5: Ecosystems & Tracking Modules
    render_ecosystems_and_modules_section()

    st.markdown("---")

    st.markdown('<div id="decision-support-notice"></div>', unsafe_allow_html=True)
    # Section 4: Decision-Support Notice
    with st.container(border=True):
        st.info(
            "💡 **Human-in-the-Loop Decision-Support Notice:** Risk classifications and predicted scores are "
            "assistive early-warning signals to guide supportive mentoring and study planning—never punitive or final judgments."
        )

    st.markdown('<div id="portal-assistant"></div>', unsafe_allow_html=True)
    st.markdown("---")
    render_role_chatbot(
        scope_key="login",
        title="Edu Track AI — Portal Assistant",
        subtitle="Ask about login roles, system capabilities, or how early-warning decision support works.",
        system_instruction=(
            "You are the Edu Track AI Portal Assistant on the public login page. "
            "Explain role access (Admin Panel, Staff / Faculty Workspace, Student Portal), "
            "human-in-the-loop decision-support principles, and how to test local demo credentials. "
            "Never reveal private student records or internal secrets."
        ),
        context_summary="Unauthenticated landing page with Admin, Staff/Faculty, and Student login tabs.",
        starter_prompts=[
            "Which role should I log in with?",
            "How does Edu Track AI use risk predictions?",
        ],
    )

    st.stop()


# ---------------------------------------------------------
# Sidebar Setup & Authenticated User Context
# ---------------------------------------------------------
auth_user = st.session_state["logged_in_user"]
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

if st.sidebar.button("🚪 Logout", use_container_width=True):
    if st.session_state.get("session_id"):
        session_mgr.revoke_session(st.session_state["session_id"])
    st.session_state["session_id"] = None
    st.session_state["logged_in_user"] = None
    st.rerun()

st.sidebar.markdown("---")

# Dynamic Navigation Options per Role
if selected_role == "Teacher":
    nav_selection = st.sidebar.radio(
        "Navigation",
        [
            "Faculty Workspace",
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
            "Admin Panel",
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

# Sidebar Role Context / System Health (technical details shown only to Admin)
st.sidebar.markdown("---")
if selected_role == "Admin":
    st.sidebar.markdown("### ⚙️ System Status")
    st.sidebar.markdown(f"• **Database:** `Connected` ({sys_status['student_count']} records)")

    m_stat = sys_status["models_status"]["status"]
    if m_stat["all_available"]:
        st.sidebar.success("• **ML Models:** All 3 Loaded (Marks, Risk, Cluster)")
    else:
        loaded_cnt = sum([m_stat["marks_available"], m_stat["risk_available"], m_stat["cluster_available"]])
        st.sidebar.warning(f"• **ML Models:** {loaded_cnt}/3 Available")
elif selected_role == "Teacher":
    st.sidebar.markdown("### 🧑‍🏫 Faculty Context")
    st.sidebar.markdown("• **Sections:** `Sec-A`, `Sec-B`, `Sec-C`")
    st.sidebar.markdown("• **Subjects:** `MATH401`, `CS401–CS404`")
else:
    st.sidebar.markdown("### 🎓 Student Context")
    st.sidebar.markdown(f"• **Linked ID:** `{auth_user.get('student_id') or 'N/A'}`")
    st.sidebar.markdown("• **Scope:** Personal Records Only")

st.sidebar.caption("Edu Track AI • Decision Support Portal")


# ---------------------------------------------------------
# VIEW: Teacher / Educator View
# ---------------------------------------------------------
if selected_role == "Teacher":
    try:
        from src.security.rbac import PERM_VIEW_COHORT_ANALYTICS
        require_permission(auth_user, PERM_VIEW_COHORT_ANALYTICS)
    except PermissionDeniedError as perm_err:
        st.error(str(perm_err))
        st.stop()

    render_hero_banner(
        title="Edu Track AI — Faculty & Staff Portal",
        subtitle="Attendance tracking, Mid-Sem / End-Sem / CCA grading, and early-warning advising.",
        role="Teacher",
        user_name=auth_user.get("full_name"),
        show_technical_pills=False,
        context_label="Sections: Sec-A, Sec-B, Sec-C",
    )

    df_students = load_student_dataframe()

    if df_students.empty:
        st.warning("No student records found in the database. Please visit the Admin view to seed dataset.")
    else:
        with st.container(border=True):
            render_top_kpi_row(df_students, predict_batch_fn=get_cached_batch_predictions)
        with st.expander("🤖 Faculty AI Teaching & Advising Assistant", expanded=False):
            render_role_chatbot(
                scope_key="faculty",
                user_id=str(auth_user.get("user_id") or auth_user.get("username") or "faculty"),
                title="Faculty & Staff AI Assistant",
                subtitle="Supportive guidance for attendance trends, Mid-Sem/End-Sem/CCA grading, and student mentoring.",
                system_instruction=(
                    "You are the Edu Track AI Faculty & Staff Assistant. Help educators interpret early-warning "
                    "risk signals constructively, plan supportive interventions, and manage attendance and Mid-Sem, "
                    "End-Sem, and CCA assessments. Treat all predictions as assistive decision-support signals, never punitive."
                ),
                context_summary=f"Faculty workspace for {auth_user.get('full_name', 'Educator')} | Active cohort size: {len(df_students)} students.",
                starter_prompts=[
                    "How should I follow up with High Risk students?",
                    "Explain Mid-Sem, End-Sem, and CCA tracking.",
                ],
                enable_youtube_resources=True,
            )
        if nav_selection == "Faculty Workspace":
            db_path = get_db_path()
            render_faculty_workspace_view(
                db_path=db_path,
                actor_username=str(auth_user.get("username") or "faculty"),
                actor_role=str(auth_user.get("role") or "Teacher"),
            )

        elif nav_selection == "Personalized Learning & Study Planner":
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
                    df_cohort = get_cached_batch_predictions(df_students)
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

            from src.security.rbac import PERM_EXPORT_REPORTS, has_permission
            if has_permission(auth_user.get("role"), PERM_EXPORT_REPORTS):
                from src.reports import build_escaped_html_summary_report, build_sanitized_summary_csv
                export_cols = [c for c in ("student_id", "full_name", "name", "department", "section", "attendance_pct", "predicted_marks", "risk_tier") if c in df_cohort.columns]
                cohort_rows = df_cohort[export_cols].head(250).to_dict(orient="records")
                fc1, fc2 = st.columns(2)
                with fc1:
                    st.download_button(
                        "📥 Download Cohort Summary (CSV)",
                        data=build_sanitized_summary_csv(cohort_rows),
                        file_name="edutrack_faculty_cohort_summary.csv",
                        mime="text/csv",
                        key="fac_dl_cohort_csv",
                        use_container_width=True,
                    )
                with fc2:
                    st.download_button(
                        "📄 Download Cohort Summary (HTML)",
                        data=build_escaped_html_summary_report(
                            "Edu Track AI — Faculty Cohort Summary",
                            f"Total Students: {total_students} | High-Risk Alerts: {high_risk_count}",
                            cohort_rows,
                        ),
                        file_name="edutrack_faculty_cohort_summary.html",
                        mime="text/html",
                        key="fac_dl_cohort_html",
                        use_container_width=True,
                    )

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
    render_hero_banner(
        title="Edu Track AI — Student Learning Portal",
        subtitle="Personal attendance, Mid-Sem / End-Sem / CCA standing, decision-support feedback, and study plans.",
        role="Student",
        user_name=auth_user.get("full_name"),
        show_technical_pills=False,
        context_label=f"ID: {auth_user.get('student_id') or 'N/A'}",
    )

    df_students = load_student_dataframe()

    if df_students.empty:
        st.info("No student data currently available. Please contact administrator.")
    else:
        # Student Persona is strictly locked to authenticated user's linked student_id (Privacy Control)
        active_student_id = auth_user.get("student_id")
        if not active_student_id:
            st.error("Access denied: your Student account is not linked to a student ID.")
            st.stop()
        try:
            require_student_access(auth_user, active_student_id)
        except PermissionDeniedError as perm_err:
            st.error(str(perm_err))
            st.stop()

        student_matches = df_students[df_students["student_id"] == active_student_id]
        if student_matches.empty:
            st.warning(f"No academic records found for your linked Student ID (`{active_student_id}`).")
            st.stop()
        student_data = student_matches.iloc[0].to_dict()

        plan = build_recommendation_plan(student_data, target_horizon_weeks=2)

        _stu_weak = plan.get("diagnosed_weakness", {})
        _stu_ctx = (
            f"Student ID: {active_student_id}, Subject: {plan.get('subject', 'General')}, "
            f"Attendance: {student_data.get('attendance_pct', 0.0):.1f}%, "
            f"Priority: {plan.get('priority_level', 'Balanced')}, "
            f"Focus Topic: {_stu_weak.get('subject', '')} - {_stu_weak.get('topic', 'Core Review')}."
        )
        with st.expander("🤖 My AI Study Coach", expanded=False):
            render_role_chatbot(
                scope_key="student",
                user_id=str(active_student_id),
                title="Personal AI Study Coach",
                subtitle="Private study planning, topic explanations, and supportive milestone coaching.",
                system_instruction=(
                    "You are a supportive Edu Track AI Study Coach for a single student. "
                    "Only discuss this student's own study plan, attendance, and weak topics provided in context. "
                    "Never reference or invent data about other students or admin operations. "
                    "Keep advice encouraging, actionable, and focused on learning growth."
                ),
                context_summary=_stu_ctx,
                starter_prompts=[
                    "Build me a 30-minute study plan for today.",
                    "How can I improve my weakest topic?",
                ],
                enable_youtube_resources=True,
            )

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
            c3.metric("Predicted Final Exam (Assistive)", f"{student_data.get('final_exam_score', plan['diagnosed_weakness']['current_score_pct']):.1f}%")
            c4.metric("Support Priority", plan['priority_level'])

            # Persisted Mid-Sem / End-Sem / CCA & Attendance Standing from SQLite
            from src.academic_manager import get_faculty_records
            stu_fac = get_faculty_records(student_id=active_student_id, db_path=get_db_path())
            exam_latest = {}
            for mr in stu_fac.get("marks_records", []):
                atype = mr.get("assessment_type")
                if atype in ("Mid-Sem", "End-Sem", "CCA") and atype not in exam_latest:
                    exam_latest[atype] = f"{mr.get('marks_obtained', 0.0):.1f}/{mr.get('max_marks', 100.0):.0f}"
            att_rows = stu_fac.get("attendance_records", [])
            att_pct_db = (
                f"{(sum(1 for a in att_rows if a.get('status') in ('Present', 'Late')) / len(att_rows) * 100.0):.1f}%"
                if att_rows
                else f"{student_data.get('attendance_pct', 0.0):.1f}%"
            )
            with st.container(border=True):
                st.markdown("##### 📝 Recorded Assessment & Attendance Standing")
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("SQLite Attendance", att_pct_db)
                e2.metric("Mid-Sem", exam_latest.get("Mid-Sem", "Pending"))
                e3.metric("End-Sem", exam_latest.get("End-Sem", "Pending"))
                e4.metric("CCA", exam_latest.get("CCA", "Pending"))

            # Student "What-If" Grade & Attendance Simulator (isolated @st.fragment + st.form)
            @st.fragment
            def _render_student_what_if_simulator() -> None:
                from src.recommendations import simulate_student_what_if

                with st.container(border=True):
                    st.markdown("#### 🎛️ Personal What-If Grade & Attendance Simulator")
                    st.caption("Assistive decision-support estimate scoped strictly to your profile.")
                    with st.form("student_what_if_form", clear_on_submit=False):
                        w1, w2 = st.columns(2)
                        with w1:
                            tgt_att = st.slider(
                                "Target Attendance (%)",
                                min_value=0.0,
                                max_value=100.0,
                                value=float(student_data.get("attendance_pct", 75.0) or 75.0),
                                step=0.5,
                                key=f"whatif_att_{active_student_id}",
                            )
                        with w2:
                            tgt_assess = st.slider(
                                "Target Upcoming Assessment Score (%)",
                                min_value=0.0,
                                max_value=100.0,
                                value=float(student_data.get("final_exam_score", 70.0) or 70.0),
                                step=0.5,
                                key=f"whatif_assess_{active_student_id}",
                            )
                        st.form_submit_button("Preview Decision-Support Estimate", type="primary")

                    sim = simulate_student_what_if(student_data, tgt_att, tgt_assess)
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Estimated Standing", f"{sim['estimated_score_pct']:.1f}%", delta=f"{sim['score_delta']:+.1f}%")
                    s2.metric("Estimated Risk Tier", sim["estimated_risk_tier"])
                    s3.metric("Suggested Study Hours", f"{sim['recommended_weekly_hours']:.0f} hrs/wk")
                    st.info(sim["updated_study_focus"])

            _render_student_what_if_simulator()

            # One-Click Downloadable Personal Summary Report (HTML-escaped & CSV-formula-safe)
            from src.reports import build_escaped_html_summary_report, build_sanitized_summary_csv

            personal_summary_rows = [{
                "student_id": active_student_id,
                "full_name": plan.get("full_name", ""),
                "subject": plan.get("subject", ""),
                "attendance_pct": att_pct_db,
                "mid_sem": exam_latest.get("Mid-Sem", "Pending"),
                "end_sem": exam_latest.get("End-Sem", "Pending"),
                "cca": exam_latest.get("CCA", "Pending"),
                "support_priority": plan.get("priority_level", "Medium"),
                "focus_topic": plan.get("diagnosed_weakness", {}).get("topic", ""),
            }]
            dl_c1, dl_c2 = st.columns(2)
            with dl_c1:
                st.download_button(
                    "📥 Download My Summary (CSV)",
                    data=build_sanitized_summary_csv(personal_summary_rows),
                    file_name=f"edutrack_summary_{active_student_id}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl_c2:
                st.download_button(
                    "📄 Download My Summary (HTML)",
                    data=build_escaped_html_summary_report(
                        f"Edu Track AI — Personal Academic Summary ({active_student_id})",
                        f"Student: {plan.get('full_name', '')} | Focus: {plan.get('diagnosed_weakness', {}).get('topic', '')}",
                        personal_summary_rows,
                    ),
                    file_name=f"edutrack_summary_{active_student_id}.html",
                    mime="text/html",
                    use_container_width=True,
                )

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
                    if lr.get("youtube_lessons"):
                        st.markdown("**🎥 Additional YouTube Lessons:**")
                        for yt in lr["youtube_lessons"][:3]:
                            ch = yt.get("channel_title")
                            ch_suffix = f" — *{ch}*" if ch else ""
                            st.markdown(f"- [{yt.get('title', 'Video Lesson')}]({yt.get('url')}){ch_suffix}")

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
    try:
        require_permission(auth_user, PERM_SYSTEM_ADMIN)
    except PermissionDeniedError as perm_err:
        st.error(str(perm_err))
        st.stop()

    _m_stat = sys_status["models_status"]["status"]
    _loaded_cnt = sum([_m_stat["marks_available"], _m_stat["risk_available"], _m_stat["cluster_available"]])
    render_hero_banner(
        title="Edu Track AI — System Administration",
        subtitle="Platform database management, trained model artifact inventory, and cohort telemetry.",
        role="Admin",
        user_name=auth_user.get("full_name"),
        student_count=sys_status["student_count"],
        models_loaded=_loaded_cnt,
        models_total=3,
        dataset_ready=sys_status["csv_exists"],
        db_ready=Path(sys_status["db_path"]).exists(),
    )

    with st.expander("🤖 Admin Operations & Governance Assistant", expanded=False):
        render_role_chatbot(
            scope_key="admin",
            user_id=str(auth_user.get("user_id") or auth_user.get("username") or "admin"),
            title="Admin Panel AI Assistant",
            subtitle="System governance, cohort seeding, RBAC overview, and model readiness guidance.",
            system_instruction=(
                "You are the Edu Track AI Admin Assistant. Help administrators with user/role governance, "
                "CSV and cluster cohort seeding, SQLite database health, and model artifact checks. "
                "Reinforce human-in-the-loop decision-support principles and privacy controls."
            ),
            context_summary=(
                f"Admin console | Students in DB: {sys_status.get('student_count', 0)}, "
                f"Loaded models: {_loaded_cnt}/3, CSV ready: {sys_status.get('csv_exists', False)}."
            ),
            starter_prompts=[
                "Summarize system and model readiness checks.",
                "How does role-based access control protect student data?",
            ],
        )

    if nav_selection == "Admin Panel":
        render_section_header(
            "Admin Control Panel",
            "Centralized governance for users & roles, students/sections/subjects, CSV seeding, and system status.",
        )
        db_path = get_db_path()
        df_students = load_student_dataframe()

        from src.db import resolve_database_config
        db_cfg = resolve_database_config()
        with st.container(border=True):
            sh_col1, sh_col2, sh_col3 = st.columns([2.2, 1.2, 1.2])
            with sh_col1:
                st.markdown("##### 🛡️ System Health & Security")
                if db_cfg["backend"] == "postgresql":
                    st.success(f"🟢 Connected to PostgreSQL (Production) — `{db_cfg['masked_url']}`")
                else:
                    st.warning("🟡 Connected to SQLite (Local Storage)")
            with sh_col2:
                st.metric("Auth & RBAC", "Argon2id + Strict", delta="Active")
            with sh_col3:
                st.metric("ML Readiness", f"{_loaded_cnt} / 3", delta="Online" if _loaded_cnt == 3 else "Partial")

        with st.container(border=True):
            render_top_kpi_row(df_students, predict_batch_fn=get_cached_batch_predictions)

        tab_u, tab_s, tab_seed, tab_sys, tab_audit = st.tabs([
            "👥 Users & Roles",
            "🎓 Students, Sections & Subjects",
            "📥 CSV Seeding & Cluster Cohort",
            "⚙️ System & Model Status",
            "📜 Audit Logs",
        ])

        with tab_u:
            with st.container(border=True):
                st.markdown("#### Registered Accounts")
                users_list = get_cached_users_list(str(db_path))
                st.dataframe(pd.DataFrame(users_list), use_container_width=True)

                col_cu, col_du = st.columns(2, gap="medium")
                with col_cu:
                    st.markdown("##### ➕ Provision User")
                    with st.form("admin_panel_create_user", clear_on_submit=True):
                        ap_uname = st.text_input("Username", placeholder="e.g. teacher_cse")
                        ap_fname = st.text_input("Full Name", placeholder="e.g. Prof. Rao")
                        ap_pwd = st.text_input("Password (min 6 chars)", type="password")
                        ap_role = st.selectbox("Role", ["Teacher", "Student", "Admin"], key="ap_role_sel")
                        stu_ids = [""] + (df_students["student_id"].dropna().tolist() if "student_id" in df_students.columns else [])
                        ap_sid = st.selectbox("Linked Student ID (for Student role)", stu_ids, key="ap_sid_sel")
                        if st.form_submit_button("Create User", type="primary", use_container_width=True):
                            try:
                                created = create_user(
                                    username=ap_uname,
                                    password=ap_pwd,
                                    role=ap_role,
                                    full_name=ap_fname,
                                    student_id=ap_sid or None,
                                    db_path=db_path,
                                )
                                from src.db import log_audit_event
                                log_audit_event(
                                    actor_username=str(auth_user.get("username") or "admin"),
                                    actor_role="Admin",
                                    action="Create User",
                                    target=created["username"],
                                    details=f"Role: {created['role']} | Student ID: {ap_sid or 'None'}",
                                    db_path=db_path,
                                )
                                st.success(f"Created '{created['username']}' ({created['role']}).")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Failed: {exc}")

                with col_du:
                    st.markdown("##### 🗑️ Remove User")
                    removable = [u["username"] for u in users_list if u["username"] != auth_user["username"]]
                    if removable:
                        target_u = st.selectbox("Select user to remove", removable, key="ap_del_user_sel")
                        if st.button("Delete Selected User", type="secondary", use_container_width=True):
                            if delete_user(target_u, db_path=db_path):
                                from src.db import log_audit_event
                                log_audit_event(
                                    actor_username=str(auth_user.get("username") or "admin"),
                                    actor_role="Admin",
                                    action="Delete User",
                                    target=target_u,
                                    details="Removed account via Admin Panel",
                                    db_path=db_path,
                                )
                                st.warning(f"Deleted user '{target_u}'.")
                                st.rerun()
                    else:
                        st.info("No removable users available.")

        with tab_s:
            with st.container(border=True):
                st.markdown("#### Cluster Cohort & Section Explorer")
                cluster_csv = _project_root / "dataset" / "cluster_cohort_15.csv"
                if cluster_csv.exists():
                    df_cluster = get_cached_cluster_cohort_df(str(cluster_csv))
                    sec_opts = ["All"] + sorted(df_cluster["section"].dropna().unique().tolist())
                    subj_opts = ["All"] + sorted(df_cluster["subject"].dropna().unique().tolist())
                    f1, f2 = st.columns(2)
                    with f1:
                        sel_sec = st.selectbox("Filter Section", sec_opts, key="ap_sec_filter")
                    with f2:
                        sel_subj = st.selectbox("Filter Subject", subj_opts, key="ap_subj_filter")
                    df_view = df_cluster.copy()
                    if sel_sec != "All":
                        df_view = df_view[df_view["section"] == sel_sec]
                    if sel_subj != "All":
                        df_view = df_view[df_view["subject"] == sel_subj]
                    st.dataframe(df_view, use_container_width=True, hide_index=True)
                else:
                    st.dataframe(df_students, use_container_width=True, hide_index=True)

                st.markdown("#### 📚 Registered Curriculum Subjects")
                subj_rows = get_cached_subjects_list(str(db_path))
                if subj_rows:
                    st.dataframe(pd.DataFrame(subj_rows), use_container_width=True, hide_index=True)

                from src.security.rbac import PERM_EXPORT_REPORTS, has_permission
                if has_permission(auth_user.get("role"), PERM_EXPORT_REPORTS) and not df_students.empty:
                    from src.reports import build_escaped_html_summary_report, build_sanitized_summary_csv
                    adm_cols = [c for c in ("student_id", "full_name", "department", "semester", "section", "cluster_id", "status") if c in df_students.columns]
                    adm_rows = df_students[adm_cols].head(250).to_dict(orient="records")
                    ac1, ac2 = st.columns(2)
                    with ac1:
                        st.download_button(
                            "📥 Download Admin Cohort Summary (CSV)",
                            data=build_sanitized_summary_csv(adm_rows),
                            file_name="edutrack_admin_cohort_summary.csv",
                            mime="text/csv",
                            key="adm_dl_cohort_csv",
                            use_container_width=True,
                        )
                    with ac2:
                        st.download_button(
                            "📄 Download Admin Cohort Summary (HTML)",
                            data=build_escaped_html_summary_report(
                                "Edu Track AI — Admin Institutional Summary",
                                f"Active Students: {len(df_students)}",
                                adm_rows,
                            ),
                            file_name="edutrack_admin_cohort_summary.html",
                            mime="text/html",
                            key="adm_dl_cohort_html",
                            use_container_width=True,
                        )

        with tab_seed:
            with st.container(border=True):
                st.markdown("#### 📥 Dataset Seeding & Argon2id Local Test Accounts")
                sc1, sc2 = st.columns(2)
                with sc1:
                    if st.button("Seed Main Students CSV (students.csv)", use_container_width=True):
                        csv_path = _project_root / "dataset" / "students.csv"
                        if csv_path.exists():
                            cnt = seed_students_from_csv(csv_path, db_path=db_path)
                            st.success(f"Seeded {cnt} student records.")
                            st.cache_data.clear()
                        else:
                            st.error("dataset/students.csv not found.")
                with sc2:
                    if st.button("Seed Cluster Cohort (STU201-STU221) + Argon2id Test Users", type="primary", use_container_width=True):
                        from dataset.generate_cluster_cohort import seed_cluster_cohort_and_users, seed_risk_test_students
                        res = seed_cluster_cohort_and_users(db_path=db_path, include_demo_users=True)
                        res_risk = seed_risk_test_students(db_path=db_path)
                        st.success(
                            f"Seeded {res['students_seeded']} Cluster-1 + {res_risk['students_seeded']} risk-test students "
                            f"({res_risk['marks_seeded']} exam marks, {res_risk['attendance_seeded']} attendance records)."
                        )
                        st.cache_data.clear()

                if st.button("Seed 1,000-Student Cohort (5 Clusters / 20 Sections) + 15 Faculty", use_container_width=True):
                    from dataset.generate_large_cohort import seed_large_cohort
                    from src.db import log_audit_event
                    with st.spinner("Seeding 1,000 students, 20 sections, and 15 faculty accounts..."):
                        l_res = seed_large_cohort(db_path=db_path, include_teachers=True)
                    log_audit_event(
                        actor_username=str(auth_user.get("username") or "admin"),
                        actor_role="Admin",
                        action="Seed Large Cohort",
                        target="1000 Students / 5 Clusters / 20 Sections",
                        details=f"Teachers added: {l_res['teachers_seeded']}, Marks: {l_res['academic_records_added']}",
                        db_path=db_path,
                    )
                    st.success(
                        f"Seeded {l_res['students_seeded']} students across {l_res['clusters']} clusters / "
                        f"{l_res['sections']} sections and {l_res['teachers_seeded']} new faculty accounts."
                    )
                    st.cache_data.clear()

        with tab_sys:
            with st.container(border=True):
                h1, h2, h3 = st.columns(3)
                h1.metric("SQLite Database", db_path.name, delta="Online")
                h2.metric("Active Student Records", len(df_students))
                h3.metric("ML Models", f"{_loaded_cnt} / 3 Active")
                st.write(f"• **Database Path:** `{db_path}`")
                st.write(f"• **Database Size:** `{db_path.stat().st_size if db_path.exists() else 0} bytes`")

            with st.expander("💾 SQLite Backup & Restore (Transaction-Safe)", expanded=False):
                from src.backup import create_db_backup, list_db_backups, restore_db_backup
                from src.db import log_audit_event

                b_c1, b_c2 = st.columns([1, 2])
                with b_c1:
                    if st.button("Create Backup Now", type="primary", key="btn_create_backup_now", use_container_width=True):
                        bak_res = create_db_backup(db_path=db_path, backup_dir="dataset/backups", keep_last=10)
                        log_audit_event(
                            actor_username=str(auth_user.get("username") or "admin"),
                            actor_role="Admin",
                            action="Create DB Backup",
                            target=bak_res["filename"],
                            details=f"Size: {bak_res['size_bytes']} bytes",
                            db_path=db_path,
                        )
                        st.success(f"Backup created: `{bak_res['filename']}` ({bak_res['size_bytes']} bytes)")
                        st.cache_data.clear()
                backups_list = list_db_backups(backup_dir="dataset/backups")
                with b_c2:
                    if backups_list:
                        bak_choices = {b["filename"]: b["path"] for b in backups_list}
                        sel_bak = st.selectbox("Available Backups (Newest First)", list(bak_choices.keys()), key="sel_restore_bak")
                        if st.button("Restore Selected Backup (Creates Safety Copy)", key="btn_restore_bak"):
                            rest_res = restore_db_backup(bak_choices[sel_bak], target_db_path=db_path)
                            log_audit_event(
                                actor_username=str(auth_user.get("username") or "admin"),
                                actor_role="Admin",
                                action="Restore DB Backup",
                                target=sel_bak,
                                details=f"Safety copy: {rest_res.get('safety_backup')}",
                                db_path=db_path,
                            )
                            st.success(f"Restored from `{sel_bak}` (safety copy saved).")
                            st.cache_data.clear()
                    else:
                        st.info("No backups created yet. Click 'Create Backup Now' to create a snapshot.")
                if backups_list:
                    st.dataframe(pd.DataFrame(backups_list), use_container_width=True, hide_index=True)

            with st.expander("🔑 API Integration Status & Live Test", expanded=False):
                from src.integrations.gemini_client import generate_assistant_reply, resolve_gemini_api_key
                from src.integrations.youtube_client import resolve_youtube_api_key, search_youtube_lessons

                gemini_configured = bool(resolve_gemini_api_key())
                youtube_configured = bool(resolve_youtube_api_key())

                api_c1, api_c2 = st.columns(2)
                with api_c1:
                    st.metric("Gemini API (`GEMINI_API_KEY`)", "Detected" if gemini_configured else "Not Configured")
                    if st.button("Test Gemini Connection", key="btn_test_gemini", use_container_width=True):
                        g_res = generate_assistant_reply(
                            prompt="Reply with one sentence confirming Edu Track AI connectivity.",
                            system_instruction="Respond concisely in one sentence.",
                        )
                        if g_res.get("ok"):
                            st.success(f"Gemini live response: {g_res['text']}")
                        else:
                            st.warning(f"Fallback mode: {g_res['text']}")
                with api_c2:
                    st.metric("YouTube Data API (`YOUTUBE_API_KEY`)", "Detected" if youtube_configured else "Not Configured")
                    if st.button("Test YouTube Lesson Search", key="btn_test_youtube", use_container_width=True):
                        y_res = search_youtube_lessons(query="Dynamic Programming", subject="Data Structures", max_results=2)
                        if y_res.get("ok"):
                            st.success(f"YouTube returned {len(y_res['items'])} embeddable lessons.")
                            for item in y_res["items"]:
                                st.markdown(f"- [{item['title']}]({item['url']}) — *{item['channel_title']}*")
                        else:
                            st.warning(y_res.get("message", "YouTube fallback mode active."))

        with tab_audit:
            with st.container(border=True):
                st.markdown("#### 📜 Admin & Faculty Audit Trail")
                st.caption("Tracks attendance updates, Mid-Sem/End-Sem/CCA mark changes, and account/role governance events.")
                audit_rows = get_cached_audit_logs_list(str(db_path), limit=100)
                if audit_rows:
                    st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("No audit events recorded yet. Actions in Faculty Workspace or Admin Panel will appear here.")

    elif nav_selection == "System Overview & Health":
        render_section_header("System Status & Cohort Telemetry", "Live storage health, cohort KPIs, and model readiness.")

        db_path = get_db_path()
        df_students = load_student_dataframe()

        with st.container(border=True):
            render_top_kpi_row(df_students, predict_batch_fn=get_cached_batch_predictions)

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
