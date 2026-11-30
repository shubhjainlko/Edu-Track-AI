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


@st.cache_resource(show_spinner=False)
def initialize_system() -> Dict[str, Any]:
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
        if not models_status.get("status", {}).get("all_available", False) and csv_path.exists():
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
        "db_path": str(db_path),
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
_ARGON2_HASHER = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4, type=Type.ID)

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


@st.cache_resource(show_spinner=False)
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
    from ui.pages.login import render_split_login_page

    render_split_login_page(
        verify_credentials_fn=_verify_login_credentials,
        complete_login_fn=_complete_login,
        db_path=get_db_path(),
    )
    st.stop()


# ---------------------------------------------------------
# Sidebar Setup & Authenticated User Context
# ---------------------------------------------------------
from ui.components.layout import render_grouped_sidebar, render_top_bar

auth_user = st.session_state["logged_in_user"]
selected_role = auth_user["role"]

def _handle_logout() -> None:
    actor = st.session_state.get("logged_in_user") or {}
    if actor.get("username"):
        try:
            log_audit_event(
                actor_username=str(actor["username"]),
                actor_role=str(actor.get("role") or "Unknown"),
                action="Logout",
                target="Session",
                db_path=get_db_path(),
            )
        except Exception:
            pass
    if st.session_state.get("session_id"):
        session_mgr.revoke_session(st.session_state["session_id"])
    st.session_state["session_id"] = None
    st.session_state["logged_in_user"] = None
    for k in list(st.session_state.keys()):
        if k.startswith("chat_history_") or k in ("selected_nav", "nav_selection"):
            st.session_state.pop(k, None)
    st.rerun()

if selected_role == "Teacher":
    _nav_groups = [
        ("Teaching Workspace", [("Faculty Workspace", "📋"), ("Academic & Attendance Management", "📝"), ("Student Management", "👥"), ("Class Roster & Search", "🔍")]),
        ("Advising & Risk", [("Early Warning Radar", "🚨"), ("Intervention Tracker", "🛠️"), ("Cohort Risk Overview", "📊"), ("Student Diagnostic & Recommendations", "🎯")]),
        ("Analytics & Prep", [("Analytics & AI Predictions", "🔮"), ("Reports & CSV Exports", "📥"), ("Personalized Learning & Study Planner", "🧭"), ("Study & Exam Prep", "🎓"), ("Privacy Policy", "🔒")]),
    ]
    _ctx_lines = ["Sections: Sec-A, Sec-B, Sec-C", "Subjects: MATH401, CS401–CS404"]
elif selected_role == "Student":
    _nav_groups = [
        ("Overview", [("My Academic Dashboard", "🏠"), ("Analytics & AI Predictions", "📊"), ("Reports & CSV Exports", "📥"), ("Privacy Policy", "🔒")]),
        ("Study & Exam Prep", [("Study & Exam Prep", "🎓"), ("Personalized Learning & Study Planner", "🧭"), ("Diagnosed Weak Topics & Resources", "🎯"), ("My Daily Study Timetable", "📅"), ("Weekly Recovery Milestones", "✅")]),
    ]
    _ctx_lines = [f"Student ID: {auth_user.get('student_id') or 'N/A'}", "Scope: Personal Records Only"]
elif selected_role in ("Parent", "Guardian"):
    _nav_groups = [
        ("Guardian Read-Only Portal", [("Guardian Summary", "👨‍👩‍👧"), ("Privacy Policy", "🔒")]),
    ]
    _ctx_lines = [f"Linked Student: {auth_user.get('student_id') or 'N/A'}", "Access: Read-Only Summary"]
else:
    _m_stat = sys_status["models_status"]["status"]
    _loaded_cnt = sum([_m_stat["marks_available"], _m_stat["risk_available"], _m_stat["cluster_available"]])
    _nav_groups = [
        ("Governance", [("Admin Panel", "🛡️"), ("System Overview & Health", "⚙️"), ("User Management & Privacy", "🔐"), ("Database Initialization & Seeding", "🗄️"), ("Model Artifact Inventory", "🧠"), ("Privacy Policy", "🔒")]),
        ("Academics & Support", [("Early Warning Radar", "🚨"), ("Intervention Tracker", "🛠️"), ("Student Management", "👥"), ("Academic & Attendance Management", "📝")]),
        ("Analytics & Prep", [("Analytics & AI Predictions", "📊"), ("Reports & CSV Exports", "📥"), ("Personalized Learning & Study Planner", "🧭"), ("Study & Exam Prep", "🎓")]),
    ]
    _ctx_lines = [f"Database: {sys_status['student_count']} records", f"ML Models: {_loaded_cnt}/3 active"]

nav_selection = render_grouped_sidebar(
    auth_user=auth_user,
    nav_groups=_nav_groups,
    on_logout=_handle_logout,
    context_lines=_ctx_lines,
)
render_top_bar(
    page_title=nav_selection,
    breadcrumb=f"Edu Track AI / {selected_role} Portal / {nav_selection}",
    role=selected_role,
    user_name=str(auth_user.get("full_name") or auth_user.get("username") or "User"),
)

from src.analytics import track_event
from ui.pages.onboarding_and_privacy import render_onboarding_guide, render_privacy_policy_view

_track_key = f"{selected_role}:{nav_selection}"
if st.session_state.get("_last_tracked_nav") != _track_key:
    track_event(
        event_name="page_view",
        category="navigation",
        role=selected_role,
        page_or_feature=nav_selection,
        db_path=get_db_path(),
    )
    st.session_state["_last_tracked_nav"] = _track_key

render_onboarding_guide(
    username=str(auth_user.get("username") or ""),
    role=selected_role,
    db_path=get_db_path(),
)


def _render_phase1_cohort_csv_importer(
    db_path: Path,
    auth_user: Dict[str, Any],
    key_prefix: str = "cohort_imp",
) -> None:
    """Render Phase 1 Cohort CSV upload with dry-run preview & RBAC enforcement."""
    from src.preprocessing import (
        build_cohort_csv_template,
        commit_cohort_csv_import,
        format_sanitized_csv_rows,
        preview_cohort_csv_import,
    )
    from src.security.rbac import PERM_MANAGE_STUDENTS

    if not has_permission(auth_user.get("role"), PERM_MANAGE_STUDENTS):
        st.error("Access denied: Admin or Teacher/Faculty role required for batch cohort CSV import.")
        return

    with st.expander("📥 Phase 1 Batch Cohort CSV Import (Preview & Confirm)", expanded=False):
        st.caption(
            "Upload a student cohort CSV (`student_id, full_name, department, semester, section, ...`) "
            "to inspect row-level validation, duplicate warnings, and formula-sanitized previews before committing."
        )
        st.download_button(
            "⬇ Download Cohort CSV Template",
            data=build_cohort_csv_template(),
            file_name="cohort_import_template.csv",
            mime="text/csv",
            key=f"{key_prefix}_tpl_dl",
        )
        uploaded = st.file_uploader("Upload Cohort CSV or Excel (.xlsx)", type=["csv", "xlsx"], key=f"{key_prefix}_uploader")
        if uploaded is None:
            return

        if str(uploaded.name).lower().endswith(".xlsx"):
            from src.preprocessing import preview_tabular_upload
            x_prev = preview_tabular_upload(uploaded.name, uploaded.getvalue())
            preview = {
                "ok": bool(x_prev["valid_rows"] or x_prev["errors"]),
                "error": x_prev["errors"][0]["issue"] if x_prev["errors"] and not x_prev["valid_rows"] else "",
                "total_rows": len(x_prev["valid_rows"]) + len(x_prev["errors"]),
                "valid_rows": x_prev["valid_rows"],
                "error_rows": x_prev["errors"],
                "preview_rows": x_prev["valid_rows"],
                "warnings": (
                    [f"Duplicate IDs: {x_prev['duplicate_ids']}"] if x_prev["duplicate_ids"] else []
                ),
            }
        else:
            preview = preview_cohort_csv_import(uploaded.getvalue(), db_path=db_path)
        if not preview["ok"]:
            st.error(preview["error"])
            return

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", preview["total_rows"])
        c2.metric("Valid Rows", len(preview["valid_rows"]))
        c3.metric("Error Rows", len(preview["error_rows"]))

        if preview["warnings"]:
            for w in preview["warnings"][:10]:
                st.warning(w)

        if preview["error_rows"]:
            st.error("Row-level validation errors (excluded from commit):")
            st.dataframe(pd.DataFrame(preview["error_rows"]), use_container_width=True, hide_index=True)
            st.download_button(
                "⬇ Download Sanitized Errors CSV",
                data=format_sanitized_csv_rows(preview["error_rows"]),
                file_name="cohort_import_errors.csv",
                mime="text/csv",
                key=f"{key_prefix}_err_dl",
            )

        if preview["preview_rows"]:
            st.markdown("##### Sanitized Valid Rows Preview")
            st.dataframe(pd.DataFrame(preview["preview_rows"]).head(25), use_container_width=True, hide_index=True)
            if st.button(
                f"✅ Confirm & Commit {len(preview['valid_rows'])} Students",
                type="primary",
                key=f"{key_prefix}_confirm_btn",
            ):
                saved = commit_cohort_csv_import(
                    preview["valid_rows"],
                    actor_username=str(auth_user.get("username") or "educator"),
                    actor_role=str(auth_user.get("role") or "Teacher"),
                    db_path=db_path,
                )
                st.success(f"Committed {saved} validated student records!")
                st.cache_data.clear()
                st.rerun()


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
        from ui.pages.admin_portal import render_admin_institutional_overview, trigger_delete_user_dialog

        users_list_all = get_cached_users_list(str(db_path))
        with st.container(border=True):
            render_admin_institutional_overview(
                df_students=df_students,
                users_list=users_list_all,
                predict_batch_fn=get_cached_batch_predictions,
            )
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

        elif nav_selection in ("Study & Exam Prep", "BMSIT Study & Exam Prep"):
            db_path = get_db_path()
            render_bmsit_study_workspace(
                db_path=db_path,
                user_role="Teacher",
                user_id=auth_user.get("id"),
                student_id=None,
                actor_username=str(auth_user.get("username") or "faculty"),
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
            from ui.pages.teacher_portal import render_teacher_cohort_overview_page

            render_teacher_cohort_overview_page(
                df_students=df_students,
                predict_batch_fn=get_cached_batch_predictions,
                auth_user=auth_user,
                db_path=get_db_path(),
            )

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
            _render_phase1_cohort_csv_importer(db_path, auth_user, key_prefix="teacher_cohort_imp")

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
            if df_disp.empty:
                empty_state(
                    "🔍",
                    "No matching students found. Try clearing or broadening your search query.",
                )
            else:
                st.dataframe(df_disp, use_container_width=True)

        elif nav_selection == "Privacy Policy":
            render_privacy_policy_view()

        else:
            render_not_found_view(
                resource_label=f"Faculty page '{nav_selection}'",
                home_nav_value="Faculty Workspace",
                actor_username=auth_user.get("username"),
                actor_role=auth_user.get("role"),
                db_path=get_db_path(),
                key_suffix="teacher_404",
            )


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

        elif nav_selection in ("Study & Exam Prep", "BMSIT Study & Exam Prep"):
            db_path = get_db_path()
            render_bmsit_study_workspace(
                db_path=db_path,
                user_role="Student",
                user_id=auth_user.get("id"),
                student_id=active_student_id,
                actor_username=str(auth_user.get("username") or active_student_id),
            )

        elif nav_selection == "My Academic Dashboard":
            from ui.pages.student_portal import render_student_dashboard_page

            render_student_dashboard_page(
                student_data=student_data,
                plan=plan,
                active_student_id=active_student_id,
                db_path=get_db_path(),
            )
            with st.expander("📤 Feed / Upload My Required PDFs, Notes & Project Files", expanded=False):
                from ui.bmsit_workspace import render_student_personal_materials_uploader

                render_student_personal_materials_uploader(
                    actor_username=str(auth_user.get("username") or active_student_id),
                    actor_role=selected_role,
                    db_path=get_db_path(),
                    key_prefix=f"stu_dash_mat_{active_student_id}",
                )

        elif nav_selection == "Analytics & AI Predictions":
            db_path = get_db_path()
            render_analytics_and_predictions_view(db_path=db_path, user_role="Student", active_student_id=active_student_id)

        elif nav_selection == "Reports & CSV Exports":
            db_path = get_db_path()
            render_reports_and_export_view(db_path=db_path, user_role="Student", active_student_id=active_student_id)

        elif nav_selection == "Diagnosed Weak Topics & Resources":
            from ui.pages.student_portal import render_student_resources_cards

            render_student_resources_cards(plan)

        elif nav_selection == "My Daily Study Timetable":
            st.subheader("📅 Personalized Weekly Study Timetable")
            st.write("Structured day-by-day blocks balancing concept review, guided problem solving, and quick active recall.")

            for day_plan in plan["daily_study_timetable"]:
                with st.container(border=True):
                    st.markdown(f"#### {day_plan['day']} ({day_plan['allocated_hours']} Hours)")
                    st.caption(f"Focus: {day_plan['topic']} — {day_plan['focus_type']}")
                    for b in day_plan.get("study_blocks", []):
                        st.markdown(f"- **{b['block_name']}** ({b['duration_minutes']} mins): {b['activity']}")

            from src.recommendations import generate_spaced_repetition_plan
            sr_plan = generate_spaced_repetition_plan(
                plan.get("weak_topics") or ([plan["diagnosed_weakness"]] if plan.get("diagnosed_weakness") else [])
            )
            st.markdown("---")
            st.markdown(f"#### 🔁 Upcoming Spaced-Repetition Review Queue (`{active_student_id}`)")
            st.caption(sr_plan["message"])
            if sr_plan["checkpoints"]:
                st.dataframe(
                    pd.DataFrame(sr_plan["checkpoints"])[
                        ["review_date", "interval_label", "topic", "focus_action", "estimated_minutes"]
                    ].rename(
                        columns={
                            "review_date": "Review Date",
                            "interval_label": "Interval",
                            "topic": "Weak Topic",
                            "focus_action": "Focus Action",
                            "estimated_minutes": "Est. Minutes",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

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

        elif nav_selection == "Privacy Policy":
            render_privacy_policy_view()

        else:
            render_not_found_view(
                resource_label=f"Student page '{nav_selection}'",
                home_nav_value="My Academic Dashboard",
                actor_username=auth_user.get("username"),
                actor_role=auth_user.get("role"),
                db_path=get_db_path(),
                key_suffix="student_404",
            )


# ---------------------------------------------------------
# VIEW: Parent / Guardian Read-Only Summary View
# ---------------------------------------------------------
elif selected_role in ("Parent", "Guardian"):
    linked_sid = str(auth_user.get("student_id") or "").strip()
    if nav_selection == "Privacy Policy":
        render_privacy_policy_view()
    elif not linked_sid:
        render_not_found_view(
            resource_label="Linked student record",
            home_nav_value="Guardian Summary",
            actor_username=auth_user.get("username"),
            actor_role=selected_role,
            db_path=get_db_path(),
            key_suffix="parent_missing_404",
        )
    else:
        from src.alerts import list_alerts_for_actor
        from src.interventions import filter_interventions
        from src.prediction import explain_risk_prediction

        df_all = load_student_dataframe()
        df_linked = df_all[df_all["student_id"].astype(str).str.upper() == linked_sid.upper()] if not df_all.empty else pd.DataFrame()
        if df_linked.empty:
            render_not_found_view(
                resource_label=f"Student {linked_sid}",
                home_nav_value="Guardian Summary",
                actor_username=auth_user.get("username"),
                actor_role=selected_role,
                db_path=get_db_path(),
                key_suffix="parent_404",
            )
        else:
            stu_row = df_linked.iloc[0].to_dict()
            pred = predict_student_profile(stu_row)
            exp = explain_risk_prediction(stu_row)
            st.subheader(f"👨‍👩‍👧 Guardian Read-Only Academic Summary — {stu_row.get('full_name', linked_sid)}")
            st.caption("Read-only view strictly scoped to your linked student. Contact faculty for record updates.")

            g1, g2, g3 = st.columns(3)
            g1.metric("Attendance", f"{float(stu_row.get('attendance_pct') or 0.0):.1f}%")
            g2.metric("Predicted Standing", f"{float(pred.get('predicted_marks') or 0.0):.1f}%")
            g3.metric("Support Priority", str(pred.get("risk_tier", "Low Risk")))

            st.markdown("#### 🔍 Top 3 Factors Driving Academic Standing")
            for idx, r in enumerate(exp.get("top_reasons", []), start=1):
                st.markdown(f"{idx}. **{r['label']}**: {r['explanation']}")

            alerts = list_alerts_for_actor(auth_user, limit=10, db_path=get_db_path())
            if alerts:
                st.markdown("#### 🔔 Early-Warning Notifications")
                st.dataframe(pd.DataFrame(alerts)[["created_at", "severity", "alert_type", "message"]], use_container_width=True)

            intervs = filter_interventions(student_id=linked_sid, db_path=get_db_path())
            if intervs:
                st.markdown("#### 🤝 Recent Mentoring & Support Updates (Read-Only)")
                st.dataframe(
                    pd.DataFrame(intervs)[["created_at", "action_taken", "status", "helped_status", "follow_up_notes"]],
                    use_container_width=True,
                )

            try:
                from src.goals import list_student_goals
                from src.pdf_reports import generate_student_report_pdf

                p_goals = list_student_goals(linked_sid, actor=auth_user, db_path=get_db_path())
                if p_goals:
                    st.markdown("#### 🎯 Student Target Goals (Read-Only)")
                    st.dataframe(
                        pd.DataFrame(p_goals)[["goal_type", "current_value", "target_value", "progress_pct", "status"]],
                        use_container_width=True,
                    )
                p_pdf = generate_student_report_pdf(
                    stu_row,
                    attendance_pct=float(stu_row.get("attendance_pct") or 0.0),
                    predicted_marks=float(pred.get("predicted_marks") or 0.0),
                    risk_tier=str(pred.get("risk_tier", "Low Risk")),
                    top_reasons=exp.get("top_reasons", []),
                    actor=auth_user,
                )
                st.download_button(
                    "📄 Download Student Progress Report (PDF)",
                    data=p_pdf,
                    file_name=f"edutrack_guardian_report_{linked_sid}.pdf",
                    mime="application/pdf",
                )
            except Exception:
                pass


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

        from src.db import get_system_health_summary, resolve_database_config
        from src.analytics import get_analytics_summary
        from src.error_tracking import get_error_summary
        from src.failover import get_failover_status
        from src.resilience import get_latency_metrics

        db_cfg = resolve_database_config()
        health_summary = get_system_health_summary(db_path=db_path)
        usage_summary = get_analytics_summary(actor_role=auth_user["role"], db_path=db_path)
        err_summary = get_error_summary(actor_role=auth_user["role"], db_path=db_path)
        latency_summary = get_latency_metrics()
        failover_summary = get_failover_status()
        with st.expander("📊 Platform Usage Telemetry, Latency, Failover & Error Tracking (Non-Sensitive)", expanded=False):
            t_c1, t_c2, t_c3, t_c4 = st.columns(4)
            t_c1.metric("Tracked Usage Events", usage_summary.get("total_events", 0))
            t_c2.metric("Captured Errors", err_summary.get("total_errors", 0))
            t_c3.metric("Latency Samples", latency_summary.get("total_samples", 0))
            t_c4.metric("Failover Mode", str(failover_summary.get("active_mode", "primary")).upper())
            st.caption(
                f"Primary: `{failover_summary.get('primary_backend')}` | "
                f"Replica Configured: `{failover_summary.get('replica_configured')}` | "
                f"Failover Count: `{failover_summary.get('failover_count', 0)}` | "
                f"External Error Sink: `{'Configured' if err_summary.get('external_sink_configured') else 'Local DB'}`"
            )
            if latency_summary.get("operations"):
                st.caption("Operation Latency Summary (ms)")
                st.dataframe(pd.DataFrame(latency_summary["operations"]), use_container_width=True)
            if usage_summary.get("top_features"):
                st.dataframe(pd.DataFrame(usage_summary["top_features"]), use_container_width=True)
            if err_summary.get("recent_errors"):
                st.dataframe(pd.DataFrame(err_summary["recent_errors"]), use_container_width=True)
            if st.button("⚡ Refresh Scaling Indexes & Denormalized Summary", key="btn_refresh_scaling_summary"):
                from src.db_scaling import ensure_scaling_indexes, refresh_student_performance_summary
                idx_res = ensure_scaling_indexes(db_path=db_path)
                sum_res = refresh_student_performance_summary(db_path=db_path)
                st.success(
                    f"Ensured {len(idx_res['indexes_ensured'])} indexes and refreshed "
                    f"{sum_res['rows_refreshed']} denormalized summary rows."
                )

        with st.expander("🧬 Model Versioning, Fairness & Drift Monitoring", expanded=False):
            from src.model_registry import sync_active_model_artifacts_to_registry
            from src.monitoring import compute_fairness_diagnostics, compute_feature_and_prediction_drift
            from src.prediction import export_feedback_dataset

            versions = sync_active_model_artifacts_to_registry(db_path=db_path)
            if versions:
                st.caption("Registered Model Versions & Evaluation Metrics")
                st.dataframe(
                    pd.DataFrame(versions)[
                        [
                            "version_tag",
                            "model_type",
                            "algorithm",
                            "primary_metric_name",
                            "primary_metric_value",
                            "training_rows",
                            "trained_at",
                            "is_active",
                        ]
                    ],
                    use_container_width=True,
                )

            if df_students is not None and not df_students.empty:
                df_pred = get_cached_batch_predictions(df_students)
                mid = max(1, len(df_pred) // 2)
                drift_res = compute_feature_and_prediction_drift(df_pred.iloc[:mid], df_pred.iloc[mid:])
                if drift_res["status"] == "drift_detected":
                    st.warning(f"⚠️ Drift Alert: {drift_res['alert_message']}")
                else:
                    st.success(f"✅ Drift Check: {drift_res['alert_message']}")
                if drift_res.get("feature_checks"):
                    st.dataframe(pd.DataFrame(drift_res["feature_checks"]), use_container_width=True)

                fair_res = compute_fairness_diagnostics(df_pred, subgroup_col="department")
                st.caption(f"Fairness Diagnostic ({fair_res['status']} · Max Gap: {fair_res['max_rate_gap_pct']}%) — {fair_res['notice']}")
                if fair_res.get("subgroups"):
                    st.dataframe(pd.DataFrame(fair_res["subgroups"]), use_container_width=True)

            fb_df = export_feedback_dataset(db_path=db_path)
            st.caption(f"Human-in-the-Loop Risk Feedback Records ({len(fb_df)})")
            if not fb_df.empty:
                st.dataframe(fb_df.head(20), use_container_width=True)
                st.download_button(
                    "⬇ Export Risk Feedback Dataset (CSV)",
                    data=fb_df.to_csv(index=False).encode("utf-8"),
                    file_name="edutrack_risk_feedback.csv",
                    mime="text/csv",
                )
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

            tc = health_summary.get("table_counts", {})
            hc1, hc2, hc3, hc4, hc5 = st.columns(5)
            hc1.metric("Students", tc.get("students", 0))
            hc2.metric("Users", tc.get("users", 0))
            hc3.metric("Academic Marks", tc.get("academic_records", 0))
            hc4.metric("Attendance", tc.get("attendance_records", 0))
            hc5.metric("Audit Logs", tc.get("audit_logs", 0))

        from ui.pages.admin_portal import render_admin_institutional_overview, trigger_delete_user_dialog

        users_list_all = get_cached_users_list(str(db_path))
        with st.container(border=True):
            render_admin_institutional_overview(
                df_students=df_students,
                users_list=users_list_all,
                predict_batch_fn=get_cached_batch_predictions,
            )

        tab_u, tab_s, tab_materials, tab_seed, tab_sys, tab_audit = st.tabs([
            "👥 Users & Roles",
            "🎓 Students, Sections & Subjects",
            "📚 BMSIT Study Materials",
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
                            trigger_delete_user_dialog(
                                target_username=target_u,
                                db_path=db_path,
                                actor_username=str(auth_user.get("username") or "admin"),
                                delete_user_fn=delete_user,
                            )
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

        with tab_materials:
            with st.container(border=True):
                render_admin_materials_manager(
                    db_path=db_path,
                    actor_username=str(auth_user.get("username") or "admin"),
                    actor_role="Admin",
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

                from ui.academic_attendance import render_batch_csv_marks_importer
                render_batch_csv_marks_importer(
                    db_path=db_path,
                    actor_username=str(auth_user.get("username") or "admin"),
                    actor_role="Admin",
                    key_prefix="admin_csv_imp",
                )

        with tab_sys:
            with st.container(border=True):
                h1, h2, h3 = st.columns(3)
                if db_cfg["backend"] == "postgresql":
                    h1.metric("PostgreSQL Database", "Production (Neon)", delta="Online")
                    h2.metric("Active Student Records", len(df_students))
                    h3.metric("ML Models", f"{_loaded_cnt} / 3 Active")
                    st.write(f"• **Database Endpoint:** `{db_cfg['masked_url']}`")
                else:
                    h1.metric("SQLite Database", db_path.name, delta="Online")
                    h2.metric("Active Student Records", len(df_students))
                    h3.metric("ML Models", f"{_loaded_cnt} / 3 Active")
                    st.write(f"• **Database Path:** `{db_path}`")
                    st.write(f"• **Database Size:** `{db_path.stat().st_size if db_path.exists() else 0} bytes`")

            with st.expander("💾 Database Backup & Restore", expanded=False):
                if db_cfg["backend"] == "postgresql":
                    st.info(
                        "Managed PostgreSQL backend is active. Use PostgreSQL/Neon branching & point-in-time "
                        "snapshots for backups instead of local SQLite file copies."
                    )
                else:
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

    elif nav_selection == "BMSIT Study & Exam Prep":
        db_path = get_db_path()
        render_bmsit_study_workspace(
            db_path=db_path,
            user_role="Admin",
            user_id=auth_user.get("id"),
            student_id=None,
            actor_username=str(auth_user.get("username") or "admin"),
        )

    elif nav_selection == "System Overview & Health":
        render_section_header("System Status & Cohort Telemetry", "Live storage health, cohort KPIs, and model readiness.")

        db_path = get_db_path()
        df_students = load_student_dataframe()

        from ui.pages.admin_portal import render_admin_institutional_overview, trigger_delete_user_dialog

        users_list_all = get_cached_users_list(str(db_path))
        with st.container(border=True):
            render_admin_institutional_overview(
                df_students=df_students,
                users_list=users_list_all,
                predict_batch_fn=get_cached_batch_predictions,
            )

        with st.container(border=True):
            from src.db import resolve_database_config
            sys_db_cfg = resolve_database_config()
            h_col1, h_col2, h_col3 = st.columns(3)
            if sys_db_cfg["backend"] == "postgresql":
                h_col1.metric("Database Backend", "PostgreSQL", delta="Online")
            else:
                h_col1.metric("SQLite Database Path", db_path.name, delta="Online")
            h_col2.metric("Active Student Records", len(df_students))
            h_col3.metric("Trained ML Models", "3 / 3 Active" if sys_status["models_status"]["status"]["all_available"] else "Partial")

            st.markdown("#### 🗄️ Database Connection Details")
            if sys_db_cfg["backend"] == "postgresql":
                st.write(f"• **Backend:** `PostgreSQL` (`{sys_db_cfg['masked_url']}`)")
            else:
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
            "All passwords are stored exclusively in encrypted/salted `Argon2id` form in the database (zero plaintext storage); "
            "only authenticated **Admin** accounts can access credential governance or reset user passwords."
        )

        db_path = get_db_path()
        users = list_users(db_path=db_path, actor_role=auth_user["role"])

        st.markdown("#### 📋 Registered Platform Accounts")
        st.dataframe(pd.DataFrame(users), use_container_width=True)

        with st.expander("🔐 Database Password Encryption Audit (Admin Only)", expanded=False):
            cred_audit = get_user_credential_security_summary(actor_role=auth_user["role"], db_path=db_path)
            st.dataframe(pd.DataFrame(cred_audit), use_container_width=True)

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
                        db_path=db_path,
                        actor_role=auth_user["role"],
                        use_argon2=True,
                    )
                    st.success(f"Successfully created account for '{res['username']}' with role '{res['role']}' (Argon2id encrypted)!")
                    st.rerun()
                except Exception as c_err:
                    st.error(format_user_error(c_err))

        st.markdown("---")
        st.markdown("#### 🔑 Reset User Password (Admin Only)")
        with st.form("admin_reset_password_form", clear_on_submit=True):
            rp_c1, rp_c2 = st.columns(2)
            with rp_c1:
                target_uname = st.selectbox(
                    "Select User",
                    [u["username"] for u in users] if users else [""],
                )
            with rp_c2:
                reset_pwd = st.text_input("New Password (min 6 characters)", type="password", key="admin_reset_pwd_input")
            if st.form_submit_button("Update & Encrypt Password", type="secondary"):
                try:
                    if target_uname and update_user_password(
                        target_uname,
                        reset_pwd,
                        db_path=db_path,
                        actor_role=auth_user["role"],
                        use_argon2=True,
                    ):
                        log_audit_event(
                            actor_username=auth_user["username"],
                            actor_role=auth_user["role"],
                            action="Reset Password (Admin)",
                            target=target_uname,
                            db_path=db_path,
                        )
                        st.success(f"Password updated and Argon2id-encrypted for '{target_uname}'.")
                    else:
                        st.warning("User not found.")
                except Exception as rp_err:
                    st.error(format_user_error(rp_err))

        st.markdown("---")
        st.markdown("#### 🔄 Change User Role (Admin Only)")
        with st.form("admin_change_role_form", clear_on_submit=False):
            cr_c1, cr_c2 = st.columns(2)
            with cr_c1:
                role_target_uname = st.selectbox(
                    "Target User",
                    [u["username"] for u in users] if users else [""],
                    key="admin_role_target_user",
                )
            with cr_c2:
                next_role = st.selectbox("New Role", ["Student", "Teacher", "Admin"], key="admin_new_role_select")
            if st.form_submit_button("Update User Role", type="secondary"):
                try:
                    if role_target_uname and update_user_role(
                        role_target_uname,
                        next_role,
                        db_path=db_path,
                        actor_role=auth_user["role"],
                        actor_username=auth_user["username"],
                    ):
                        st.success(f"Updated role for '{role_target_uname}' to '{next_role}' (recorded in audit_logs).")
                        st.rerun()
                    else:
                        st.warning("User not found.")
                except Exception as cr_err:
                    st.error(format_user_error(cr_err))

        with st.expander("📜 Audit Log Trail (Marks, Attendance & Role Changes)", expanded=False):
            audit_rows = list_audit_logs(limit=100, db_path=db_path)
            if audit_rows:
                st.dataframe(pd.DataFrame(audit_rows), use_container_width=True)
            else:
                empty_state("📜", "No audit log entries recorded yet.")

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
        _render_phase1_cohort_csv_importer(db_path, auth_user, key_prefix="admin_cohort_imp")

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
                from src.db import get_database_backend
                with st.spinner("Initializing database schema..."):
                    init_db(db_path, force=True)
                st.success(f"{get_database_backend().upper()} database schema initialized successfully!")
                st.cache_data.clear()

        with btn_col2:
            if st.button("Seed Students Table from CSV"):
                csv_path = _project_root / "dataset" / "students.csv"
                if csv_path.exists():
                    from src.db import get_database_backend
                    with st.spinner("Seeding student records from CSV..."):
                        count = seed_students_from_csv(csv_path, db_path=db_path)
                    st.success(f"Successfully seeded {count} student records from CSV into {get_database_backend().upper()}!")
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

    elif nav_selection == "Privacy Policy":
        render_privacy_policy_view()

    else:
        render_not_found_view(
            resource_label=f"Admin page '{nav_selection}'",
            home_nav_value="Admin Panel",
            actor_username=auth_user.get("username"),
            actor_role=auth_user.get("role"),
            db_path=get_db_path(),
            key_suffix="admin_404",
        )
