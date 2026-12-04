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

# Configure page metadata (sidebar collapsed on login gate)
st.set_page_config(
    page_title="EduTrack AI — Personal Study Agent",
    page_icon=str(_favicon_path) if _favicon_path.exists() else "static/favicon.ico",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Project root path resolution
_project_root = Path(__file__).resolve().parent
_src_dir = _project_root / "src"
for _p in (str(_project_root), str(_src_dir)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Import core modules
try:
    from src.db import init_db, get_db_path, get_connection, resolve_database_config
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
        authorize_email_account,
        build_nav_groups_for_user,
        get_creator_email,
        get_login_audit_summary,
        is_creator_user,
        list_login_events,
        seed_default_users_if_empty,
        seed_demo_learner_account,
        list_users,
        create_user,
        update_user_password,
        update_user_role,
        delete_user,
        get_user_credential_security_summary,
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
    from src.security.auth import InMemorySessionStore, SessionManager, hash_password_argon2, verify_password_argon2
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
    from ui.bmsit_workspace import render_admin_materials_manager, render_bmsit_study_workspace
    from ui.chatbot import render_role_chatbot
    from ui.styles import (
        empty_state,
        format_user_error,
        inject_custom_css,
        render_about_section,
        render_capabilities_trust_grid,
        render_ecosystems_and_modules_section,
        render_hero_banner,
        render_not_found_view,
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


_SYS_STATUS_SCHEMA_VERSION = "2026-12-04-v2"


@st.cache_resource(show_spinner=False)
def initialize_system(schema_version: str = _SYS_STATUS_SCHEMA_VERSION) -> Dict[str, Any]:
    """
    Ensure SQLite/PostgreSQL database is created, schemas initialized, and initial student
    and academic telemetry datasets loaded if database is currently empty.
    """
    from src.resilience import measure_latency, safe_call

    with measure_latency("startup.initialize_system"):
        db_path = get_db_path()
        safe_call(init_db, db_path, default=None, context="startup.init_db")

        # Check if student records exist
        students = safe_call(get_all_students, db_path=db_path, default=[], context="startup.get_all_students")
        csv_path = _project_root / "dataset" / "students.csv"

        if len(students) == 0 and csv_path.exists():
            safe_call(seed_students_from_csv, csv_path, db_path=db_path, default=0, context="startup.seed_students")
            students = safe_call(get_all_students, db_path=db_path, default=[], context="startup.get_all_students")

        # Ensure academic and attendance data are also seeded if subjects are empty
        existing_subjects = safe_call(list_subjects, db_path=db_path, default=[], context="startup.list_subjects")
        if len(existing_subjects) == 0 and csv_path.exists():
            safe_call(seed_academic_data_from_csv, csv_path, db_path=db_path, default=None, context="startup.seed_academic")

        # Ensure role-based user accounts are initialized with salted hashing (zero plaintext storage)
        safe_call(seed_default_users_if_empty, db_path=db_path, default=None, context="startup.seed_users")
        safe_call(seed_demo_learner_account, db_path=db_path, default=None, context="startup.seed_demo_learner")

        # Idempotently seed BMSIT starter study materials (Drive links, CIE/SEE papers, Lab Manuals)
        try:
            from src.study_materials import seed_default_bmsit_materials
            safe_call(seed_default_bmsit_materials, db_path=db_path, default=None, context="startup.seed_bmsit")
        except Exception:
            pass

        # Load model artifacts status
        models_status = safe_call(
            load_all_models,
            default={"status": {"all_available": False, "marks_available": False, "risk_available": False, "cluster_available": False}},
            context="startup.load_all_models",
        )

        # Automatic zero-configuration bootstrapping for Cloud deployment:
        # If ML model artifacts are missing on first run, auto-train them cleanly from students.csv
        if not (models_status or {}).get("status", {}).get("all_available", False) and csv_path.exists():
            try:
                from src.train_model import run_training_pipeline
                safe_call(
                    run_training_pipeline,
                    csv_path=csv_path,
                    models_dir=_project_root / "models",
                    default=None,
                    context="startup.train_models",
                )
                models_status = safe_call(
                    load_all_models,
                    default=models_status,
                    context="startup.reload_models",
                )
            except Exception:
                pass

    return {
        "schema_version": schema_version,
        "db_path": str(db_path),
        "db_backend": safe_call(lambda: resolve_database_config().get("backend", "sqlite"), default="sqlite", context="startup.db_backend"),
        "student_count": len(students),
        "models_status": models_status,
        "csv_exists": csv_path.exists(),
    }


@st.cache_data(ttl=60, show_spinner=False)
def load_student_dataframe() -> pd.DataFrame:
    """Load all student profiles into a Pandas DataFrame, enriching with cohort CSV telemetry."""
    from src.resilience import measure_latency, safe_call

    with measure_latency("db.load_student_dataframe"):
        db_path = get_db_path()
        students = safe_call(get_all_students, db_path=db_path, default=[], context="db.load_students")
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
                df = safe_call(pd.read_csv, csv_path, default=pd.DataFrame(), context="csv.load_students")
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
_LOCAL_TEST_ACCOUNTS = (
    ("admin@edutrack.local", "AdminPass@123", "Admin", "System Administrator", None),
    ("teacher.sec@edutrack.local", "TeacherPass@123", "Teacher", "Section Advisor", None),
    ("aarav.sharma@edutrack.local", "StudentPass@123", "Student", "Aarav Sharma", "STU201"),
    ("ishaan.verma@edutrack.local", "StudentPass@123", "Student", "Ishaan Verma", "STU216"),
)


@st.cache_resource(show_spinner=False)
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

            pw_hash = hash_password_argon2(raw_pwd)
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

    if row:
        row_dict = dict(row)
        if row_dict.get("is_active") and str(row_dict.get("password_hash") or "").startswith(("$argon2id$", "$scrypt_fallback$")):
            if verify_password_argon2(password, str(row_dict.get("password_hash") or "")):
                return {
                    "id": row_dict.get("id", 0),
                    "username": row_dict.get("username", uname),
                    "role": row_dict.get("role", "Learner"),
                    "full_name": row_dict.get("full_name", "Self-Directed Learner"),
                    "student_id": row_dict.get("student_id"),
                    "is_active": bool(row_dict.get("is_active")),
                }
            return None

    return authenticate_user(uname, password, db_path=db_path)


@st.cache_resource(show_spinner=False)
def get_app_session_manager() -> SessionManager:
    """Shared in-process SessionManager (swap store for RedisSessionStore in multi-worker prod)."""
    return SessionManager(store=InMemorySessionStore(), default_ttl_seconds=3600, https_enabled=False, same_site="Lax")


def _get_safe_sys_status() -> Dict[str, Any]:
    """Fetch `initialize_system()` and clear stale cached dicts on schema mismatch."""
    status = initialize_system(_SYS_STATUS_SCHEMA_VERSION)
    if (
        not isinstance(status, dict)
        or status.get("schema_version") != _SYS_STATUS_SCHEMA_VERSION
        or "db_backend" not in status
    ):
        st.cache_resource.clear()
        status = initialize_system(_SYS_STATUS_SCHEMA_VERSION)
        if not isinstance(status, dict):
            status = {
                "schema_version": _SYS_STATUS_SCHEMA_VERSION,
                "db_backend": "sqlite",
                "student_count": 0,
                "models_status": {},
                "csv_exists": False,
            }
    return status


sys_status = _get_safe_sys_status()
session_mgr = get_app_session_manager()

st.session_state.setdefault("logged_in_user", None)
st.session_state.setdefault("session_id", None)

# Validate active session TTL if a session_id is present
_active_sid = st.session_state.get("session_id")
if st.session_state.get("logged_in_user") is not None and _active_sid:
    if session_mgr.get_session(_active_sid) is None:
        st.session_state["logged_in_user"] = None
        st.session_state["session_id"] = None


def _complete_login(user: Dict[str, Any]) -> None:
    """Create/rotate a fresh session ID on login and store user in st.session_state['logged_in_user']."""
    safe_user = dict(user) if isinstance(user, dict) else {}
    old_sid = st.session_state.get("session_id")
    if old_sid:
        session_mgr.revoke_session(old_sid)
    created = session_mgr.create_session(safe_user)
    new_sid = ((created or {}).get("session") or {}).get("session_id")
    st.session_state["session_id"] = new_sid
    st.session_state["logged_in_user"] = safe_user
    # Ensure STU201 exists in SQLite if Student STU201 logs in on a fresh DB
    if safe_user.get("role") == "Student" and safe_user.get("student_id") == "STU201":
        try:
            from dataset.generate_cluster_cohort import seed_cluster_cohort_and_users
            seed_cluster_cohort_and_users(db_path=get_db_path(), include_demo_users=False)
            st.cache_data.clear()
        except Exception:
            pass



if st.session_state.get("logged_in_user") is None:
    from ui.login_page import render_email_login_page

    render_email_login_page(
        complete_login_fn=_complete_login,
        db_path=get_db_path(),
        verify_credentials_fn=_verify_login_credentials,
    )
    st.stop()


# ---------------------------------------------------------
# Sidebar Setup & Individual Learner Workspace Navigation
# ---------------------------------------------------------
from ui.components.layout import render_grouped_sidebar, render_top_bar
from ui.pages.personal_workspace import (
    render_personal_ai_coach_view,
    render_practice_and_code_lab_view,
    render_profile_and_goals_card,
    render_smart_timetable_and_goals_view,
    render_subjects_and_weak_areas_view,
    render_todays_study_plan_view,
)

_raw_user = st.session_state.get("logged_in_user")
auth_user: Dict[str, Any] = dict(_raw_user) if isinstance(_raw_user, dict) else {}
selected_role = "Learner"
profile_key = str(auth_user.get("username") or auth_user.get("email") or "local_learner").strip().lower() or "local_learner"
learner_name = str(auth_user.get("full_name") or "Self-Directed Learner")


def _handle_logout() -> None:
    actor = st.session_state.get("logged_in_user")
    actor_dict = dict(actor) if isinstance(actor, dict) else {}
    actor_uname = str(actor_dict.get("username") or actor_dict.get("email") or "")
    if actor_uname:
        try:
            log_audit_event(
                actor_username=actor_uname,
                actor_role="Learner",
                action="Exit Workspace",
                target="Session",
                db_path=get_db_path(),
            )
        except Exception:
            pass
    sid = st.session_state.get("session_id")
    if sid:
        session_mgr.revoke_session(sid)
    st.session_state["session_id"] = None
    st.session_state["logged_in_user"] = None
    for k in list(st.session_state.keys()):
        if k.startswith("chat_") or k in ("selected_nav", "nav_selection"):
            st.session_state.pop(k, None)
    st.rerun()


_creator_email = get_creator_email()
_nav_groups = build_nav_groups_for_user(auth_user, creator_email=_creator_email)
_backend_name = str(
    (sys_status if isinstance(sys_status, dict) else {}).get("db_backend")
    or resolve_database_config().get("backend", "sqlite")
).upper()
_ctx_lines = [
    f"Profile: {learner_name}",
    f"Backend: {_backend_name}",
]

nav_selection = render_grouped_sidebar(
    auth_user={**auth_user, "role": "Learner"},
    nav_groups=_nav_groups,
    on_logout=_handle_logout,
    context_lines=_ctx_lines,
)
render_top_bar(
    page_title=nav_selection,
    breadcrumb=f"Edu Track AI / Personal Study Agent / {nav_selection}",
    role="Learner",
    user_name=learner_name,
)

from src.analytics import track_event
from src.resilience import render_tab_with_boundary, safe_call

_track_key = f"Learner:{nav_selection}"
if st.session_state.get("_last_tracked_nav") != _track_key:
    safe_call(
        track_event,
        event_name="page_view",
        category="navigation",
        role="Learner",
        page_or_feature=nav_selection,
        db_path=get_db_path(),
        default=None,
        context="nav.track_event",
    )
    st.session_state["_last_tracked_nav"] = _track_key

_db_path = get_db_path()
_bundle = safe_call(
    render_profile_and_goals_card,
    profile_key=profile_key,
    default_name=learner_name,
    db_path=_db_path,
    expanded=False,
    default={},
    context="workspace.profile_card",
)
_bundle_dict = _bundle if isinstance(_bundle, dict) else {}
_profile = _bundle_dict.get("profile") if isinstance(_bundle_dict.get("profile"), dict) else {
    "profile_key": profile_key,
    "full_name": learner_name,
    "target_goal": "Semester Exams",
    "daily_hours": 3.0,
    "preferred_window": "Evening",
    "learning_pace": "Balanced",
}
_subjects = _bundle_dict.get("subjects") if isinstance(_bundle_dict.get("subjects"), list) else []

from ui.break_alarm import render_break_alarm_gate_if_ringing

if render_break_alarm_gate_if_ringing(st.session_state, _profile, _subjects):
    st.stop()

def render_creator_monitor_view(db_path: Path) -> None:
    """Render Creator-Only Login Activity & User Audit Monitor."""
    from src.learner_profile import TARGET_GOALS

    st.subheader("👑 Creator Monitor — Login Activity & User Audit")
    st.caption(f"Restricted to Creator Email: `{_creator_email}`")

    summary = get_login_audit_summary(db_path=db_path) or {}
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Registered Email Accounts", int(summary.get("total_registered_emails", 0) or 0))
    m2.metric("Successful Logins Today", int(summary.get("total_logins_today", 0) or 0))
    m3.metric("Failed Logins Today", int(summary.get("failed_logins_today", 0) or 0))
    m4.metric("Total Login Events", int(summary.get("total_events", 0) or 0))

    st.markdown("---")
    st.markdown("#### Recent Login Activity")
    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        search_q = st.text_input("Filter by Email or Name", placeholder="e.g. demo@edutrack.ai", key="creator_audit_search")
    with f2:
        status_opt = st.selectbox("Status", ["All", "SUCCESS", "FAILED"], key="creator_audit_status")
    with f3:
        mode_opt = st.selectbox("Login Mode", ["All", "email", "demo"], key="creator_audit_mode")

    events = list_login_events(
        limit=200,
        status_filter=None if status_opt == "All" else status_opt,
        mode_filter=None if mode_opt == "All" else mode_opt,
        search_query=search_q,
        db_path=db_path,
    )
    if events:
        df_raw = pd.DataFrame(events)
        cols = [c for c in ("email", "user_name", "status", "login_mode", "logged_in_at") if c in df_raw.columns]
        df_events = df_raw[cols].rename(
            columns={
                "email": "Email ID",
                "user_name": "Name",
                "status": "Status",
                "login_mode": "Mode",
                "logged_in_at": "Timestamp (UTC)",
            }
        )
        st.dataframe(df_events, use_container_width=True, hide_index=True)
    else:
        st.info("No login events match the current filter.")

    st.markdown("---")
    st.markdown("#### Add / Authorize Email Account")
    with st.form("creator_authorize_account_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        with c1:
            new_name = st.text_input("Full Name", placeholder="e.g., Priya Nair", key="creator_new_name")
            new_email = st.text_input("Email Address", placeholder="student@example.com", key="creator_new_email")
        with c2:
            new_goal = st.selectbox("Target Exam / Study Goal", list(TARGET_GOALS), key="creator_new_goal")
            new_pwd = st.text_input("Temporary Password", type="password", placeholder="Minimum 6 characters", key="creator_new_pwd")

        if st.form_submit_button("Add / Authorize Email Account", type="primary", use_container_width=True):
            try:
                created = authorize_email_account(
                    full_name=new_name,
                    email=new_email,
                    password=new_pwd,
                    target_goal=new_goal,
                    db_path=db_path,
                )
                st.success(f"Authorized email account `{created.get('email', '')}` for {created.get('full_name', '')}.")
                st.rerun()
            except ValueError as err:
                st.warning(str(err))


if nav_selection == "Today's Study Plan":
    render_tab_with_boundary("Today's Study Plan", render_todays_study_plan_view, _profile, _subjects, db_path=_db_path, warning_fn=st.warning)
elif nav_selection == "My Subjects & Weak Areas":
    render_tab_with_boundary("My Subjects & Weak Areas", render_subjects_and_weak_areas_view, _profile, _subjects, db_path=_db_path, warning_fn=st.warning)
elif nav_selection == "Smart Timetable & Goals":
    render_tab_with_boundary("Smart Timetable & Goals", render_smart_timetable_and_goals_view, _profile, _subjects, db_path=_db_path, warning_fn=st.warning)
elif nav_selection == "Practice & Code Lab":
    render_tab_with_boundary("Practice & Code Lab", render_practice_and_code_lab_view, _profile, db_path=_db_path, warning_fn=st.warning)
elif nav_selection == "Personal AI Study Coach (Gemini)":
    render_tab_with_boundary("Personal AI Study Coach (Gemini)", render_personal_ai_coach_view, _profile, _subjects, db_path=_db_path, warning_fn=st.warning)
elif nav_selection == "Creator Monitor" and is_creator_user(auth_user, creator_email=_creator_email):
    render_tab_with_boundary("Creator Monitor", render_creator_monitor_view, _db_path, warning_fn=st.warning)
else:
    render_tab_with_boundary("Today's Study Plan", render_todays_study_plan_view, _profile, _subjects, db_path=_db_path, warning_fn=st.warning)
