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
_IMPORT_ERROR: Optional[str] = None
try:
    from src.db import (
        init_db,
        get_db_path,
        get_connection,
        list_audit_logs,
        log_audit_event,
        resolve_database_config,
    )
    from src.resilience import (
        measure_latency,
        safe_call,
        safe_dict,
        safe_float,
        safe_get,
        safe_int,
        safe_nested_get,
        tab_error_boundary,
    )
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
    from ui.subject_hub import render_my_five_subjects_view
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
    _IMPORT_ERROR = str(err)
    st.error(f"Critical import failure in Edu Track AI: {err}")
    st.stop()


if _IMPORT_ERROR is None:
    # Inject modern SaaS analytics design system
    inject_custom_css()


SYSTEM_CACHE_SCHEMA_VERSION = "2026-12-04.v2"
_SYSTEM_STATUS_REQUIRED_KEYS = (
    "schema_version",
    "db_path",
    "student_count",
    "models_status",
    "csv_exists",
)
_DEFAULT_MODELS_STATUS: Dict[str, Any] = {
    "status": {
        "all_available": False,
        "marks_available": False,
        "risk_available": False,
        "cluster_available": False,
    }
}


def _normalize_models_status(raw_models: Any) -> Dict[str, Any]:
    """Ensure models_status always exposes a valid nested `status` dictionary."""
    models_dict = safe_dict(raw_models, default=_DEFAULT_MODELS_STATUS)
    raw_stat = safe_dict(safe_get(models_dict, "status", {}), default={})
    norm_stat = {
        "all_available": bool(safe_get(raw_stat, "all_available", False)),
        "marks_available": bool(safe_get(raw_stat, "marks_available", False)),
        "risk_available": bool(safe_get(raw_stat, "risk_available", False)),
        "cluster_available": bool(safe_get(raw_stat, "cluster_available", False)),
    }
    out = dict(models_dict)
    out["status"] = norm_stat
    return out


def _normalize_system_status(
    raw_status: Any,
    default_db_path: Optional[Path] = None,
    default_db_key: str = "",
) -> Dict[str, Any]:
    """Normalize `initialize_system()` output so missing/stale keys never cause KeyError."""
    raw_dict = safe_dict(raw_status, default={})
    resolved_db = str(safe_get(raw_dict, "db_path", "") or (default_db_path or get_db_path()))
    student_cnt = safe_int(safe_get(raw_dict, "student_count", 0), default=0)
    return {
        "schema_version": str(safe_get(raw_dict, "schema_version", SYSTEM_CACHE_SCHEMA_VERSION) or SYSTEM_CACHE_SCHEMA_VERSION),
        "db_key": str(safe_get(raw_dict, "db_key", default_db_key) or default_db_key),
        "db_path": resolved_db,
        "student_count": student_cnt,
        "models_status": _normalize_models_status(safe_get(raw_dict, "models_status", _DEFAULT_MODELS_STATUS)),
        "csv_exists": bool(safe_get(raw_dict, "csv_exists", (_project_root / "dataset" / "students.csv").exists())),
    }


def _is_system_status_schema_valid(raw_status: Any, expected_db_key: str = "") -> bool:
    """Return True only when cached `sys_status` matches the current schema version and shape."""
    if not isinstance(raw_status, dict):
        return False
    if safe_get(raw_status, "schema_version") != SYSTEM_CACHE_SCHEMA_VERSION:
        return False
    if expected_db_key and safe_get(raw_status, "db_key") != expected_db_key:
        return False
    for req_key in _SYSTEM_STATUS_REQUIRED_KEYS:
        if req_key not in raw_status:
            return False
    models_stat = safe_get(raw_status, "models_status")
    if not isinstance(models_stat, dict) or not isinstance(safe_get(models_stat, "status"), dict):
        return False
    return True


@st.cache_resource(show_spinner=False)
def initialize_system(
    schema_version: str = SYSTEM_CACHE_SCHEMA_VERSION,
    db_key: str = "",
) -> Dict[str, Any]:
    """
    Ensure SQLite/PostgreSQL database is created, schemas initialized, and initial student
    and academic telemetry datasets loaded if database is currently empty.
    """
    with measure_latency("startup.initialize_system"):
        db_path = get_db_path()
        safe_call(init_db, db_path, default=None, context="startup.init_db")

        # Check if student records exist
        students = safe_call(get_all_students, db_path=db_path, default=[], context="startup.get_all_students")
        if not isinstance(students, list):
            students = []
        csv_path = _project_root / "dataset" / "students.csv"

        if len(students) == 0 and csv_path.exists():
            safe_call(seed_students_from_csv, csv_path, db_path=db_path, default=0, context="startup.seed_students")
            students = safe_call(get_all_students, db_path=db_path, default=[], context="startup.get_all_students")
            if not isinstance(students, list):
                students = []

        # Ensure academic and attendance data are also seeded if subjects are empty
        existing_subjects = safe_call(list_subjects, db_path=db_path, default=[], context="startup.list_subjects")
        if not isinstance(existing_subjects, list):
            existing_subjects = []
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
        models_status = _normalize_models_status(
            safe_call(
                load_all_models,
                default=_DEFAULT_MODELS_STATUS,
                context="startup.load_all_models",
            )
        )

        # Automatic zero-configuration bootstrapping for Cloud deployment:
        # If ML model artifacts are missing on first run, auto-train them cleanly from students.csv
        if not safe_nested_get(models_status, "status", "all_available", default=False) and csv_path.exists():
            try:
                from src.train_model import run_training_pipeline
                safe_call(
                    run_training_pipeline,
                    csv_path=csv_path,
                    models_dir=_project_root / "models",
                    default=None,
                    context="startup.train_models",
                )
                reloaded = safe_call(
                    load_all_models,
                    default=models_status,
                    context="startup.reload_models",
                )
                models_status = _normalize_models_status(reloaded)
            except Exception:
                pass

    return {
        "schema_version": str(schema_version),
        "db_key": str(db_key),
        "db_path": str(db_path),
        "student_count": len(students),
        "models_status": models_status,
        "csv_exists": csv_path.exists(),
    }


def _current_db_cache_key() -> str:
    """Build a secret-free cache discriminator for the active database target."""
    cfg = safe_call(resolve_database_config, default={}, context="startup.resolve_db_cfg")
    backend = str(safe_get(cfg, "backend", "sqlite") or "sqlite")
    masked = str(safe_get(cfg, "masked_url", "") or "")
    db_path = safe_call(get_db_path, default=_project_root / "dataset" / "edutrack.db", context="startup.get_db_path")
    return f"{backend}:{masked}:{db_path}"


def get_initialized_system() -> Dict[str, Any]:
    """Return schema-validated `initialize_system()` output, clearing stale resource cache on mismatch."""
    db_key = _current_db_cache_key()
    raw_status = safe_call(
        initialize_system,
        SYSTEM_CACHE_SCHEMA_VERSION,
        db_key,
        default={},
        context="startup.get_initialized_system",
    )
    if not _is_system_status_schema_valid(raw_status, expected_db_key=db_key):
        try:
            st.cache_resource.clear()
        except Exception:
            pass
        raw_status = safe_call(
            initialize_system,
            SYSTEM_CACHE_SCHEMA_VERSION,
            db_key,
            default={},
            context="startup.reinitialize_system",
        )
    return _normalize_system_status(raw_status, default_db_key=db_key)


@st.cache_data(ttl=60, show_spinner=False)
def _load_student_dataframe_cached(
    db_key: str,
    schema_version: str = SYSTEM_CACHE_SCHEMA_VERSION,
) -> pd.DataFrame:
    """Cached student DataFrame loader keyed by DB backend/path and schema version."""
    _ = (db_key, schema_version)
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
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()


def load_student_dataframe(db_key: str = "") -> pd.DataFrame:
    """Load all student profiles into a Pandas DataFrame keyed by the active DB backend/path."""
    resolved_key = db_key or _current_db_cache_key()
    df = safe_call(
        _load_student_dataframe_cached,
        resolved_key,
        SYSTEM_CACHE_SCHEMA_VERSION,
        default=pd.DataFrame(),
        context="db.load_student_dataframe",
    )
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()


@st.cache_data(ttl=120, show_spinner=False)
def get_cached_batch_predictions(df_students: pd.DataFrame) -> pd.DataFrame:
    """Cache cohort-wide ML batch predictions so KPI cards do not re-run inference on every rerun."""
    if df_students is None or df_students.empty:
        return pd.DataFrame()
    res = safe_call(predict_batch, df_students, default=df_students.copy(), context="ml.predict_batch")
    return res if isinstance(res, pd.DataFrame) else df_students.copy()


@st.cache_data(ttl=30, show_spinner=False)
def get_cached_users_list(db_path_str: str) -> List[Dict[str, Any]]:
    """Cached SQLite user list for Admin Panel."""
    res = safe_call(list_users, db_path=Path(db_path_str), default=[], context="db.get_cached_users_list")
    return res if isinstance(res, list) else []


@st.cache_data(ttl=30, show_spinner=False)
def get_cached_subjects_list(db_path_str: str) -> List[Dict[str, Any]]:
    """Cached SQLite subject list for Admin Panel."""
    res = safe_call(list_subjects, db_path=Path(db_path_str), default=[], context="db.get_cached_subjects_list")
    return res if isinstance(res, list) else []


@st.cache_data(ttl=30, show_spinner=False)
def get_cached_audit_logs_list(db_path_str: str, limit: int = 100) -> List[Dict[str, Any]]:
    """Cached SQLite audit log query for Admin Panel."""
    res = safe_call(list_audit_logs, limit=limit, db_path=Path(db_path_str), default=[], context="db.get_cached_audit_logs_list")
    return res if isinstance(res, list) else []


@st.cache_data(ttl=120, show_spinner=False)
def get_cached_cluster_cohort_df(csv_path_str: str) -> pd.DataFrame:
    """Cached cluster cohort CSV loader."""
    res = safe_call(pd.read_csv, csv_path_str, default=pd.DataFrame(), context="csv.get_cached_cluster_cohort_df")
    return res if isinstance(res, pd.DataFrame) else pd.DataFrame()


# ---------------------------------------------------------
# Session Authentication State & Hard Login Gate
# ---------------------------------------------------------
_ARGON2_HASHER = (
    PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4, type=Type.ID)
    if _IMPORT_ERROR is None
    else None
)

_LOCAL_TEST_ACCOUNTS = (
    ("admin@edutrack.local", "AdminPass@123", "Admin", "System Administrator", None),
    ("teacher.sec@edutrack.local", "TeacherPass@123", "Teacher", "Section Advisor", None),
    ("aarav.sharma@edutrack.local", "StudentPass@123", "Student", "Aarav Sharma", "STU201"),
    ("ishaan.verma@edutrack.local", "StudentPass@123", "Student", "Ishaan Verma", "STU216"),
)


@st.cache_resource(show_spinner=False)
def _ensure_local_test_accounts_cached(db_path_str: str, db_key: str = "") -> bool:
    """Run local test account & risk-student seeding once per process/database target."""
    _ = db_key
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
    """Idempotently ensure local test accounts exist (cached once per DB target)."""
    _ensure_local_test_accounts_cached(str(Path(db_path).resolve()), _current_db_cache_key())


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

    row_dict = safe_dict(row)
    pw_hash = str(safe_get(row_dict, "password_hash", "") or "")
    if row_dict and safe_get(row_dict, "is_active", False) and pw_hash.startswith("$argon2id$") and _ARGON2_HASHER is not None:
        try:
            _ARGON2_HASHER.verify(pw_hash, password)
            return {
                "id": safe_get(row_dict, "id"),
                "username": safe_get(row_dict, "username"),
                "role": safe_get(row_dict, "role", "Student"),
                "full_name": safe_get(row_dict, "full_name", ""),
                "student_id": safe_get(row_dict, "student_id"),
                "is_active": bool(safe_get(row_dict, "is_active", False)),
            }
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return None

    return authenticate_user(uname, password, db_path=db_path)


@st.cache_resource(show_spinner=False)
def get_app_session_manager() -> SessionManager:
    """Shared in-process SessionManager (swap store for RedisSessionStore in multi-worker prod)."""
    return SessionManager(store=InMemorySessionStore(), default_ttl_seconds=3600, https_enabled=False, same_site="Lax")


def _in_streamlit_runtime() -> bool:
    """Return True when running inside an active Streamlit ScriptRunContext (not bare `import app`)."""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        try:
            from streamlit.runtime.scriptrunner.script_run_context import get_script_run_ctx
            return get_script_run_ctx() is not None
        except Exception:
            return True


_IS_STREAMLIT_RUNTIME = _in_streamlit_runtime()
sys_status = (
    get_initialized_system()
    if (_IMPORT_ERROR is None and _IS_STREAMLIT_RUNTIME)
    else _normalize_system_status({})
)
session_mgr = get_app_session_manager()

st.session_state.setdefault("logged_in_user", None)
st.session_state.setdefault("session_id", None)

# Validate active session TTL if a session_id is present
_cur_session_id = safe_get(st.session_state, "session_id", None)
if safe_get(st.session_state, "logged_in_user", None) is not None and _cur_session_id:
    if session_mgr.get_session(_cur_session_id) is None:
        st.session_state["logged_in_user"] = None
        st.session_state["session_id"] = None


def _complete_login(user: Dict[str, Any]) -> None:
    """Create/rotate a fresh session ID on login and store user in st.session_state['logged_in_user']."""
    user_dict = safe_dict(user)
    old_sid = safe_get(st.session_state, "session_id", None)
    if old_sid:
        session_mgr.revoke_session(old_sid)
    created = safe_dict(session_mgr.create_session(user_dict))
    st.session_state["session_id"] = safe_nested_get(created, "session", "session_id", default=None)
    st.session_state["logged_in_user"] = user_dict
    # Ensure STU201 exists in SQLite if Student STU201 logs in on a fresh DB
    if safe_get(user_dict, "role") == "Student" and safe_get(user_dict, "student_id") == "STU201":
        try:
            from dataset.generate_cluster_cohort import seed_cluster_cohort_and_users
            seed_cluster_cohort_and_users(db_path=get_db_path(), include_demo_users=False)
            st.cache_data.clear()
        except Exception:
            pass


_raw_logged_in = safe_get(st.session_state, "logged_in_user", None)
if not isinstance(_raw_logged_in, dict) or not safe_get(_raw_logged_in, "role"):
    if _raw_logged_in is not None:
        st.session_state["logged_in_user"] = None

_HALT_UNAUTHENTICATED = False
if not _IS_STREAMLIT_RUNTIME:
    _HALT_UNAUTHENTICATED = True
elif st.session_state.get("logged_in_user") is None:
    _HALT_UNAUTHENTICATED = True
    from ui.pages.login import render_split_login_page

    with tab_error_boundary("Login Page", context="ui.login_page"):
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

auth_user = safe_dict(safe_get(st.session_state, "logged_in_user", {})) if not _HALT_UNAUTHENTICATED else {}
selected_role = str(safe_get(auth_user, "role", "Student") or "Student") if not _HALT_UNAUTHENTICATED else ""


def _handle_logout() -> None:
    actor = safe_dict(safe_get(st.session_state, "logged_in_user", {}))
    actor_uname = safe_get(actor, "username")
    if actor_uname:
        try:
            log_audit_event(
                actor_username=str(actor_uname),
                actor_role=str(safe_get(actor, "role", "Unknown") or "Unknown"),
                action="Logout",
                target="Session",
                db_path=get_db_path(),
            )
        except Exception:
            pass
    _sid = safe_get(st.session_state, "session_id", None)
    if _sid:
        session_mgr.revoke_session(_sid)
    st.session_state["session_id"] = None
    st.session_state["logged_in_user"] = None
    for k in list(st.session_state.keys()):
        if k.startswith("chat_history_") or k in ("selected_nav", "nav_selection"):
            st.session_state.pop(k, None)
    st.rerun()


_m_stat = safe_dict(safe_nested_get(sys_status, "models_status", "status", default={}))
_loaded_cnt = sum([
    bool(safe_get(_m_stat, "marks_available", False)),
    bool(safe_get(_m_stat, "risk_available", False)),
    bool(safe_get(_m_stat, "cluster_available", False)),
])
_sys_student_cnt = safe_int(safe_get(sys_status, "student_count", 0), default=0)
_sys_csv_exists = bool(safe_get(sys_status, "csv_exists", False))
_sys_db_path_str = str(safe_get(sys_status, "db_path", "") or "")
_sys_db_ready = bool(_sys_db_path_str) and Path(_sys_db_path_str).exists()

if not _HALT_UNAUTHENTICATED:
    if selected_role == "Teacher":
        _nav_groups = [
            ("Teaching Workspace", [("Faculty Workspace", "📋"), ("Academic & Attendance Management", "📝"), ("Student Management", "👥"), ("Class Roster & Search", "🔍")]),
            ("Advising & Risk", [("Early Warning Radar", "🚨"), ("Intervention Tracker", "🛠️"), ("Cohort Risk Overview", "📊"), ("Student Diagnostic & Recommendations", "🎯")]),
            ("Analytics & Prep", [("Analytics & AI Predictions", "🔮"), ("Reports & CSV Exports", "📥"), ("My 5 Subjects", "📚"), ("Personalized Learning & Study Planner", "🧭"), ("Study & Exam Prep", "🎓"), ("Privacy Policy", "🔒")]),
        ]
        _ctx_lines = ["Sections: Sec-A, Sec-B, Sec-C", "Subjects: MATH401, CS401–CS404"]
    elif selected_role == "Student":
        _nav_groups = [
            ("Overview", [("My Academic Dashboard", "🏠"), ("Analytics & AI Predictions", "📊"), ("Reports & CSV Exports", "📥"), ("Privacy Policy", "🔒")]),
            ("Study & Exam Prep", [("My 5 Subjects", "📚"), ("Study & Exam Prep", "🎓"), ("Personalized Learning & Study Planner", "🧭"), ("Diagnosed Weak Topics & Resources", "🎯"), ("My Daily Study Timetable", "📅"), ("Weekly Recovery Milestones", "✅")]),
        ]
        _ctx_lines = [f"Student ID: {safe_get(auth_user, 'student_id') or 'N/A'}", "Scope: Personal Records Only"]
    elif selected_role in ("Parent", "Guardian"):
        _nav_groups = [
            ("Guardian Read-Only Portal", [("Guardian Summary", "👨‍👩‍👧"), ("Privacy Policy", "🔒")]),
        ]
        _ctx_lines = [f"Linked Student: {safe_get(auth_user, 'student_id') or 'N/A'}", "Access: Read-Only Summary"]
    else:
        _nav_groups = [
            ("Governance", [("Admin Panel", "🛡️"), ("System Overview & Health", "⚙️"), ("User Management & Privacy", "🔐"), ("Database Initialization & Seeding", "🗄️"), ("Model Artifact Inventory", "🧠"), ("Privacy Policy", "🔒")]),
            ("Academics & Support", [("Early Warning Radar", "🚨"), ("Intervention Tracker", "🛠️"), ("Student Management", "👥"), ("Academic & Attendance Management", "📝")]),
            ("Analytics & Prep", [("Analytics & AI Predictions", "📊"), ("Reports & CSV Exports", "📥"), ("My 5 Subjects", "📚"), ("Personalized Learning & Study Planner", "🧭"), ("Study & Exam Prep", "🎓")]),
        ]
        _ctx_lines = [f"Database: {_sys_student_cnt} records", f"ML Models: {_loaded_cnt}/3 active"]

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
        user_name=str(safe_get(auth_user, "full_name") or safe_get(auth_user, "username") or "User"),
    )

    from src.analytics import track_event
    from ui.pages.onboarding_and_privacy import render_onboarding_guide, render_privacy_policy_view

    _track_key = f"{selected_role}:{nav_selection}"
    if safe_get(st.session_state, "_last_tracked_nav") != _track_key:
        safe_call(
            track_event,
            event_name="page_view",
            category="navigation",
            role=selected_role,
            page_or_feature=nav_selection,
            db_path=get_db_path(),
            default=None,
            context="analytics.page_view",
        )
        st.session_state["_last_tracked_nav"] = _track_key

    with tab_error_boundary("Onboarding Guide", context="ui.onboarding_guide"):
        render_onboarding_guide(
            username=str(safe_get(auth_user, "username") or ""),
            role=selected_role,
            db_path=get_db_path(),
        )
else:
    nav_selection = ""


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

    if not has_permission(safe_get(auth_user, "role"), PERM_MANAGE_STUDENTS):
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

        if str(getattr(uploaded, "name", "")).lower().endswith(".xlsx"):
            from src.preprocessing import preview_tabular_upload
            x_prev = safe_dict(preview_tabular_upload(uploaded.name, uploaded.getvalue()))
            x_valid = safe_get(x_prev, "valid_rows", []) or []
            x_errs = safe_get(x_prev, "errors", []) or []
            x_dups = safe_get(x_prev, "duplicate_ids", []) or []
            first_err = x_errs[0] if isinstance(x_errs, list) and x_errs else None
            first_issue = safe_get(first_err, "issue", "")
            preview = {
                "ok": bool(x_valid or x_errs),
                "error": first_issue if x_errs and not x_valid else "",
                "total_rows": len(x_valid) + len(x_errs),
                "valid_rows": x_valid,
                "error_rows": x_errs,
                "preview_rows": x_valid,
                "warnings": [f"Duplicate IDs: {x_dups}"] if x_dups else [],
            }
        else:
            preview = safe_dict(preview_cohort_csv_import(uploaded.getvalue(), db_path=db_path))
        if not safe_get(preview, "ok", False):
            st.error(str(safe_get(preview, "error", "Failed to parse uploaded cohort file.")))
            return

        valid_rows = safe_get(preview, "valid_rows", []) or []
        error_rows = safe_get(preview, "error_rows", []) or []
        preview_rows = safe_get(preview, "preview_rows", []) or []
        warnings_list = safe_get(preview, "warnings", []) or []

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", safe_get(preview, "total_rows", 0))
        c2.metric("Valid Rows", len(valid_rows))
        c3.metric("Error Rows", len(error_rows))

        if warnings_list:
            for w in warnings_list[:10]:
                st.warning(w)

        if error_rows:
            st.error("Row-level validation errors (excluded from commit):")
            st.dataframe(pd.DataFrame(error_rows), use_container_width=True, hide_index=True)
            st.download_button(
                "⬇ Download Sanitized Errors CSV",
                data=format_sanitized_csv_rows(error_rows),
                file_name="cohort_import_errors.csv",
                mime="text/csv",
                key=f"{key_prefix}_err_dl",
            )

        if preview_rows:
            st.markdown("##### Sanitized Valid Rows Preview")
            st.dataframe(pd.DataFrame(preview_rows).head(25), use_container_width=True, hide_index=True)
            if st.button(
                f"✅ Confirm & Commit {len(valid_rows)} Students",
                type="primary",
                key=f"{key_prefix}_confirm_btn",
            ):
                saved = commit_cohort_csv_import(
                    valid_rows,
                    actor_username=str(safe_get(auth_user, "username") or "educator"),
                    actor_role=str(safe_get(auth_user, "role") or "Teacher"),
                    db_path=db_path,
                )
                st.success(f"Committed {saved} validated student records!")
                st.cache_data.clear()
                st.rerun()


if _HALT_UNAUTHENTICATED:
    pass
elif selected_role == "Teacher":
    try:
        from src.security.rbac import PERM_VIEW_COHORT_ANALYTICS
        require_permission(auth_user, PERM_VIEW_COHORT_ANALYTICS)
    except PermissionDeniedError as perm_err:
        st.error(str(perm_err))
        st.stop()

    db_path = get_db_path()
    render_hero_banner(
        title="Edu Track AI — Faculty & Staff Portal",
        subtitle="Attendance tracking, Mid-Sem / End-Sem / CCA grading, and early-warning advising.",
        role="Teacher",
        user_name=safe_get(auth_user, "full_name"),
        show_technical_pills=False,
        context_label="Sections: Sec-A, Sec-B, Sec-C",
    )

    df_students = load_student_dataframe()

    if df_students is None or df_students.empty:
        st.warning("No student records found in the database. Please visit the Admin view to seed dataset.")
    else:
        from ui.pages.admin_portal import render_admin_institutional_overview

        with tab_error_boundary("Institutional Cohort Overview", context="ui.teacher.overview"):
            users_list_all = get_cached_users_list(str(db_path))
            with st.container(border=True):
                render_admin_institutional_overview(
                    df_students=df_students,
                    users_list=users_list_all,
                    predict_batch_fn=get_cached_batch_predictions,
                )

        with st.expander("🤖 Faculty AI Teaching & Advising Assistant", expanded=False):
            with tab_error_boundary("Faculty AI Teaching & Advising Assistant", context="ui.teacher.chatbot"):
                render_role_chatbot(
                    scope_key="faculty",
                    user_id=str(safe_get(auth_user, "user_id") or safe_get(auth_user, "username") or "faculty"),
                    title="Faculty & Staff AI Assistant",
                    subtitle="Supportive guidance for attendance trends, Mid-Sem/End-Sem/CCA grading, and student mentoring.",
                    system_instruction=(
                        "You are the Edu Track AI Faculty & Staff Assistant. Help educators interpret early-warning "
                        "risk signals constructively, plan supportive interventions, and manage attendance and Mid-Sem, "
                        "End-Sem, and CCA assessments. Treat all predictions as assistive decision-support signals, never punitive."
                    ),
                    context_summary=f"Faculty workspace for {safe_get(auth_user, 'full_name', 'Educator')} | Active cohort size: {len(df_students)} students.",
                    starter_prompts=[
                        "How should I follow up with High Risk students?",
                        "Explain Mid-Sem, End-Sem, and CCA tracking.",
                    ],
                    enable_youtube_resources=True,
                )

        if nav_selection == "Faculty Workspace":
            with tab_error_boundary("Faculty Workspace", context="ui.teacher.faculty_workspace"):
                render_faculty_workspace_view(
                    db_path=db_path,
                    actor_username=str(safe_get(auth_user, "username") or "faculty"),
                    actor_role=str(safe_get(auth_user, "role") or "Teacher"),
                )

        elif nav_selection == "My 5 Subjects":
            with tab_error_boundary("My 5 Subjects", context="ui.teacher.my_five_subjects"):
                render_my_five_subjects_view(
                    user_email=str(safe_get(auth_user, "username") or "faculty"),
                    user_role="Teacher",
                    db_path=db_path,
                    key_prefix="teacher_subject_hub",
                )

        elif nav_selection in ("Study & Exam Prep", "BMSIT Study & Exam Prep"):
            with tab_error_boundary("Study & Exam Prep", context="ui.teacher.study_exam_prep"):
                render_bmsit_study_workspace(
                    db_path=db_path,
                    user_role="Teacher",
                    user_id=safe_get(auth_user, "id"),
                    student_id=None,
                    actor_username=str(safe_get(auth_user, "username") or "faculty"),
                )

        elif nav_selection == "Personalized Learning & Study Planner":
            with tab_error_boundary("Personalized Learning & Study Planner", context="ui.teacher.study_planner"):
                render_study_planner_view(db_path=db_path)

        elif nav_selection == "Early Warning Radar":
            with tab_error_boundary("Early Warning Radar", context="ui.teacher.early_warning"):
                render_early_warning_radar_view(db_path=db_path, user_role="Teacher")

        elif nav_selection == "Intervention Tracker":
            with tab_error_boundary("Intervention Tracker", context="ui.teacher.interventions"):
                render_intervention_tracker_view(db_path=db_path, user_role="Teacher")

        elif nav_selection == "Analytics & AI Predictions":
            with tab_error_boundary("Analytics & AI Predictions", context="ui.teacher.analytics"):
                render_analytics_and_predictions_view(db_path=db_path, user_role="Teacher")

        elif nav_selection == "Reports & CSV Exports":
            with tab_error_boundary("Reports & CSV Exports", context="ui.teacher.reports"):
                render_reports_and_export_view(db_path=db_path, user_role="Teacher")

        elif nav_selection == "Cohort Risk Overview":
            with tab_error_boundary("Cohort Risk Overview", context="ui.teacher.cohort_risk"):
                from ui.pages.teacher_portal import render_teacher_cohort_overview_page

                render_teacher_cohort_overview_page(
                    df_students=df_students,
                    predict_batch_fn=get_cached_batch_predictions,
                    auth_user=auth_user,
                    db_path=db_path,
                )

        elif nav_selection == "Student Diagnostic & Recommendations":
            with tab_error_boundary("Student Diagnostic & Recommendations", context="ui.teacher.student_diagnostic"):
                st.subheader("🔍 Individual Student Diagnostic & Recovery Planner")
                st.caption(
                    "💡 **Assistive Decision-Support Guidance:** Formative diagnostics identify learning gaps to tailor study plans."
                )

                student_ids = df_students["student_id"].tolist() if "student_id" in df_students.columns else []
                selected_id = st.selectbox("Select Student ID to Diagnose", student_ids)

                if selected_id and "student_id" in df_students.columns:
                    matches = df_students[df_students["student_id"] == selected_id]
                    student_row = matches.iloc[0].to_dict() if not matches.empty else {}

                    # Run predictions
                    pred_profile = safe_dict(predict_student_profile(student_row))
                    rec_plan = safe_dict(build_recommendation_plan(student_row, target_horizon_weeks=2))

                    st.markdown(f"### Student: **{safe_get(rec_plan, 'full_name', selected_id)}** (`{selected_id}`)")
                    risk_tier_val = str(safe_get(pred_profile, "risk_tier", "Low Risk") or "Low Risk")
                    st.markdown(f"Risk Indicator: {render_risk_badge(risk_tier_val)}", unsafe_allow_html=True)

                    # KPI metric row
                    with st.container(border=True):
                        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                        m_col1.metric("Attendance", f"{safe_float(safe_get(student_row, 'attendance_pct', 0.0), 0.0):.1f}%")
                        m_col2.metric("Predicted Marks", f"{safe_float(safe_get(pred_profile, 'predicted_marks', 0.0), 0.0):.1f}%")
                        m_col3.metric("Risk Status", risk_tier_val)
                        m_col4.metric("Cohort Archetype", str(safe_get(pred_profile, "archetype_name", "Steady Core")))

                    st.info(str(safe_get(rec_plan, "executive_summary", "Personalized study plan ready.")))

                    tab1, tab2, tab3 = st.tabs(["Diagnosed Weak Topics & Resources", "Daily Study Timetable", "Weekly Milestones"])

                    with tab1:
                        with tab_error_boundary("Diagnosed Weak Topics & Resources", context="ui.teacher.diag_weak_topics"):
                            st.markdown("#### Primary Topic Weaknesses")
                            for wt in (safe_get(rec_plan, "weak_topics", []) or []):
                                st.markdown(f"• **{safe_get(wt, 'subject', 'Core')}: {safe_get(wt, 'topic', 'Review')}** — Priority: `{safe_get(wt, 'priority', 'Medium')}` ({safe_get(wt, 'reason', '')})")

                            st.markdown("#### Curated Tiered Learning Resources")
                            for lr in (safe_get(rec_plan, "learning_resources", []) or []):
                                st.markdown(f"##### 📚 {safe_get(lr, 'subject', 'Core')}: {safe_get(lr, 'topic', 'Topic')}")
                                p_sets = safe_dict(safe_get(lr, "practice_question_sets", {}))
                                with st.expander("View Practice Question Sets (Foundational → Exam-Level)"):
                                    st.write("**Foundational:**")
                                    for q in (safe_get(p_sets, "foundational", []) or []):
                                        st.write(f"- {q}")
                                    st.write("**Intermediate:**")
                                    for q in (safe_get(p_sets, "intermediate", []) or []):
                                        st.write(f"- {q}")
                                    st.write("**Exam-Level:**")
                                    for q in (safe_get(p_sets, "exam_level", []) or []):
                                        st.write(f"- {q}")

                    with tab2:
                        with tab_error_boundary("Daily Study Timetable", context="ui.teacher.diag_timetable"):
                            st.markdown("#### Daily Study Timetable (6-Day Study Plan)")
                            for day_block in (safe_get(rec_plan, "daily_study_timetable", []) or []):
                                with st.expander(f"📅 {safe_get(day_block, 'day', 'Day')} — {safe_get(day_block, 'allocated_hours', 0)} hrs ({safe_get(day_block, 'topic', 'Study')})"):
                                    st.write(f"**Focus:** {safe_get(day_block, 'focus_type', 'Balanced')}")
                                    for b in (safe_get(day_block, "study_blocks", []) or []):
                                        st.markdown(f"• **{safe_get(b, 'block_name', 'Block')}** ({safe_get(b, 'allocated_hours', 0)} hrs / {safe_get(b, 'duration_minutes', 0)} mins): {safe_get(b, 'activity', '')}")

                    with tab3:
                        with tab_error_boundary("Weekly Milestones", context="ui.teacher.diag_milestones"):
                            st.markdown("#### Quantitative Weekly Targets")
                            for tgt in (safe_get(rec_plan, "weekly_targets", []) or []):
                                st.markdown(f"##### 🎯 {safe_get(tgt, 'week_label', 'Week')}")
                                st.write(f"• **Target Score Improvement:** `{safe_get(tgt, 'target_score_improvement', '+0%')}` (Reach **{safe_get(tgt, 'target_score_pct', 0)}%**)")
                                st.write(f"• **Practice Questions Target:** `{safe_get(tgt, 'practice_questions_target', 0)}` questions")
                                st.write(f"• **Attendance Threshold:** `{safe_get(tgt, 'attendance_threshold_pct', 75)}%`")
                                st.caption(f"Success Metric: {safe_get(tgt, 'success_metric', '')}")

        elif nav_selection == "Academic & Attendance Management":
            with tab_error_boundary("Academic & Attendance Management", context="ui.teacher.academic_attendance"):
                render_academic_attendance_tab(db_path=db_path)

        elif nav_selection == "Student Management":
            with tab_error_boundary("Student Management", context="ui.teacher.student_management"):
                render_student_management_tab(db_path=db_path)
                _render_phase1_cohort_csv_importer(db_path, auth_user, key_prefix="teacher_cohort_imp")

        elif nav_selection == "Batch Predictions & Analytics":
            with tab_error_boundary("Batch Predictions & Analytics", context="ui.teacher.batch_predictions"):
                st.subheader("⚡ Automated Batch Inference & Insights")
                if st.button("Run Batch Prediction on Full Cohort"):
                    with st.spinner("Generating marks, risk, and cluster predictions across all students..."):
                        df_res = predict_batch(df_students)
                        st.success("Batch predictions completed successfully!")
                        st.dataframe(df_res, use_container_width=True)

        elif nav_selection == "Class Roster & Search":
            with tab_error_boundary("Class Roster & Search", context="ui.teacher.class_roster"):
                st.subheader("📋 Class Academic Roster")
                search_query = st.text_input("Search student by name or ID")
                df_disp = df_students.copy()
                if search_query and "student_id" in df_disp.columns:
                    name_series = df_disp["name"] if "name" in df_disp.columns else (df_disp["full_name"] if "full_name" in df_disp.columns else pd.Series("", index=df_disp.index))
                    mask = (
                        df_disp["student_id"].astype(str).str.contains(search_query, case=False, na=False)
                        | name_series.astype(str).str.contains(search_query, case=False, na=False)
                    )
                    df_disp = df_disp[mask]
                if df_disp.empty:
                    empty_state(
                        "🔍",
                        "No matching students found. Try clearing or broadening your search query.",
                    )
                else:
                    st.dataframe(df_disp, use_container_width=True)

        elif nav_selection == "Privacy Policy":
            with tab_error_boundary("Privacy Policy", context="ui.teacher.privacy"):
                render_privacy_policy_view()

        else:
            render_not_found_view(
                resource_label=f"Faculty page '{nav_selection}'",
                home_nav_value="Faculty Workspace",
                actor_username=safe_get(auth_user, "username"),
                actor_role=safe_get(auth_user, "role"),
                db_path=db_path,
                key_suffix="teacher_404",
            )


# ---------------------------------------------------------
# VIEW: Student / Learner View
# ---------------------------------------------------------
elif selected_role == "Student":
    db_path = get_db_path()
    render_hero_banner(
        title="Edu Track AI — Student Learning Portal",
        subtitle="Personal attendance, Mid-Sem / End-Sem / CCA standing, decision-support feedback, and study plans.",
        role="Student",
        user_name=safe_get(auth_user, "full_name"),
        show_technical_pills=False,
        context_label=f"ID: {safe_get(auth_user, 'student_id') or 'N/A'}",
    )

    df_students = load_student_dataframe()

    if df_students is None or df_students.empty:
        st.info("No student data currently available. Please contact administrator.")
    else:
        # Student Persona is strictly locked to authenticated user's linked student_id (Privacy Control)
        active_student_id = safe_get(auth_user, "student_id")
        if not active_student_id:
            st.error("Access denied: your Student account is not linked to a student ID.")
            st.stop()
        try:
            require_student_access(auth_user, active_student_id)
        except PermissionDeniedError as perm_err:
            st.error(str(perm_err))
            st.stop()

        student_matches = (
            df_students[
                df_students["student_id"].astype(str).str.strip().str.upper()
                == str(active_student_id).strip().upper()
            ]
            if "student_id" in df_students.columns
            else pd.DataFrame()
        )
        if student_matches.empty:
            st.warning(f"No academic records found for your linked Student ID (`{active_student_id}`).")
            st.stop()
        student_data = student_matches.iloc[0].to_dict() if not student_matches.empty else {}

        plan = safe_dict(
            safe_call(
                build_recommendation_plan,
                student_data,
                target_horizon_weeks=2,
                default={
                    "full_name": safe_get(student_data, "full_name", active_student_id),
                    "subject": safe_get(student_data, "subject", "General"),
                    "priority_level": "Balanced",
                    "diagnosed_weakness": {"subject": "General", "topic": "Core Review"},
                    "weak_topics": [],
                    "learning_resources": [],
                    "daily_study_timetable": [],
                    "weekly_targets": [],
                },
                context="student.build_recommendation_plan",
            )
        )

        _stu_weak = safe_dict(safe_get(plan, "diagnosed_weakness", {}))
        _stu_ctx = (
            f"Student ID: {active_student_id}, Subject: {safe_get(plan, 'subject', 'General')}, "
            f"Attendance: {safe_float(safe_get(student_data, 'attendance_pct', 0.0), 0.0):.1f}%, "
            f"Priority: {safe_get(plan, 'priority_level', 'Balanced')}, "
            f"Focus Topic: {safe_get(_stu_weak, 'subject', '')} - {safe_get(_stu_weak, 'topic', 'Core Review')}."
        )
        with st.expander("🤖 My AI Study Coach", expanded=False):
            with tab_error_boundary("Personal AI Study Coach", context="ui.student.ai_study_coach"):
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
            with tab_error_boundary("Today's Study Plan", context="ui.student.study_planner"):
                render_study_planner_view(db_path=db_path, default_student_id=active_student_id, is_student_mode=True)

        elif nav_selection == "My 5 Subjects":
            with tab_error_boundary("My 5 Subjects", context="ui.student.my_five_subjects"):
                render_my_five_subjects_view(
                    user_email=str(safe_get(auth_user, "username") or active_student_id),
                    user_role="Student",
                    db_path=db_path,
                    key_prefix=f"student_subject_hub_{active_student_id}",
                )

        elif nav_selection in ("Study & Exam Prep", "BMSIT Study & Exam Prep"):
            with tab_error_boundary("Practice & Code Lab", context="ui.student.study_exam_prep"):
                render_bmsit_study_workspace(
                    db_path=db_path,
                    user_role="Student",
                    user_id=safe_get(auth_user, "id"),
                    student_id=active_student_id,
                    actor_username=str(safe_get(auth_user, "username") or active_student_id),
                )

        elif nav_selection == "My Academic Dashboard":
            with tab_error_boundary("My Academic Dashboard", context="ui.student.dashboard"):
                from ui.pages.student_portal import render_student_dashboard_page

                render_student_dashboard_page(
                    student_data=student_data,
                    plan=plan,
                    active_student_id=active_student_id,
                    db_path=db_path,
                )
            with st.expander("📤 Feed / Upload My Required PDFs, Notes & Project Files", expanded=False):
                with tab_error_boundary("Upload Study Materials", context="ui.student.upload_materials"):
                    from ui.bmsit_workspace import render_student_personal_materials_uploader

                    render_student_personal_materials_uploader(
                        actor_username=str(safe_get(auth_user, "username") or active_student_id),
                        actor_role=selected_role,
                        db_path=db_path,
                        key_prefix=f"stu_dash_mat_{active_student_id}",
                    )

        elif nav_selection == "Analytics & AI Predictions":
            with tab_error_boundary("Analytics & AI Predictions", context="ui.student.analytics"):
                render_analytics_and_predictions_view(db_path=db_path, user_role="Student", active_student_id=active_student_id)

        elif nav_selection == "Reports & CSV Exports":
            with tab_error_boundary("Reports & CSV Exports", context="ui.student.reports"):
                render_reports_and_export_view(db_path=db_path, user_role="Student", active_student_id=active_student_id)

        elif nav_selection == "Diagnosed Weak Topics & Resources":
            with tab_error_boundary("My Subjects & Weak Areas", context="ui.student.weak_areas"):
                from ui.pages.student_portal import render_student_resources_cards

                render_student_resources_cards(plan)

        elif nav_selection == "My Daily Study Timetable":
            with tab_error_boundary("Smart Timetable & Goals", context="ui.student.timetable"):
                st.subheader("📅 Personalized Weekly Study Timetable")
                st.write("Structured day-by-day blocks balancing concept review, guided problem solving, and quick active recall.")

                for day_plan in (safe_get(plan, "daily_study_timetable", []) or []):
                    with st.container(border=True):
                        st.markdown(f"#### {safe_get(day_plan, 'day', 'Day')} ({safe_get(day_plan, 'allocated_hours', 0)} Hours)")
                        st.caption(f"Focus: {safe_get(day_plan, 'topic', 'Core Review')} — {safe_get(day_plan, 'focus_type', 'Balanced')}")
                        for b in (safe_get(day_plan, "study_blocks", []) or []):
                            st.markdown(f"- **{safe_get(b, 'block_name', 'Study Block')}** ({safe_get(b, 'duration_minutes', 0)} mins): {safe_get(b, 'activity', '')}")

                from src.recommendations import generate_spaced_repetition_plan
                dw_fallback = [safe_get(plan, "diagnosed_weakness")] if safe_get(plan, "diagnosed_weakness") else []
                sr_plan = safe_dict(
                    generate_spaced_repetition_plan(
                        safe_get(plan, "weak_topics") or dw_fallback
                    )
                )
                st.markdown("---")
                st.markdown(f"#### 🔁 Upcoming Spaced-Repetition Review Queue (`{active_student_id}`)")
                st.caption(str(safe_get(sr_plan, "message", "")))
                checkpoints = safe_get(sr_plan, "checkpoints", []) or []
                if checkpoints:
                    cp_df = pd.DataFrame(checkpoints)
                    cp_cols = [c for c in ("review_date", "interval_label", "topic", "focus_action", "estimated_minutes") if c in cp_df.columns]
                    st.dataframe(
                        cp_df[cp_cols].rename(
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
            with tab_error_boundary("Weekly Recovery Milestones", context="ui.student.milestones"):
                st.subheader("🎯 Measurable Weekly Targets")
                st.write("Target improvements designed to build mastery without overwhelming study schedules.")

                for target in (safe_get(plan, "weekly_targets", []) or []):
                    st.markdown(f"### {safe_get(target, 'week_label', 'Week')}")
                    t_col1, t_col2, t_col3 = st.columns(3)
                    t_col1.metric(
                        "Target Score",
                        f"{safe_get(target, 'target_score_pct', 0)}%",
                        delta=safe_get(target, "target_score_improvement", "+0%"),
                    )
                    t_col2.metric("Practice Problems", f"{safe_get(target, 'practice_questions_target', 0)} Qs")
                    t_col3.metric("Attendance Threshold", f"{safe_get(target, 'attendance_threshold_pct', 75)}%")

                    st.write(f"**Goal:** {safe_get(target, 'goal', '')}")
                    st.write("**Key Action Items:**")
                    for act in (safe_get(target, "action_items", []) or []):
                        st.write(f"- {act}")
                    st.markdown("---")

        elif nav_selection == "Privacy Policy":
            with tab_error_boundary("Privacy Policy", context="ui.student.privacy"):
                render_privacy_policy_view()

        else:
            render_not_found_view(
                resource_label=f"Student page '{nav_selection}'",
                home_nav_value="My Academic Dashboard",
                actor_username=safe_get(auth_user, "username"),
                actor_role=safe_get(auth_user, "role"),
                db_path=db_path,
                key_suffix="student_404",
            )


# ---------------------------------------------------------
# VIEW: Parent / Guardian Read-Only Summary View
# ---------------------------------------------------------
elif selected_role in ("Parent", "Guardian"):
    db_path = get_db_path()
    linked_sid = str(safe_get(auth_user, "student_id") or "").strip()
    if nav_selection == "Privacy Policy":
        with tab_error_boundary("Privacy Policy", context="ui.parent.privacy"):
            render_privacy_policy_view()
    elif not linked_sid:
        render_not_found_view(
            resource_label="Linked student record",
            home_nav_value="Guardian Summary",
            actor_username=safe_get(auth_user, "username"),
            actor_role=selected_role,
            db_path=db_path,
            key_suffix="parent_missing_404",
        )
    else:
        with tab_error_boundary("Guardian Summary", context="ui.parent.guardian_summary"):
            from src.alerts import list_alerts_for_actor
            from src.interventions import filter_interventions
            from src.prediction import explain_risk_prediction

            df_all = load_student_dataframe()
            df_linked = (
                df_all[df_all["student_id"].astype(str).str.upper() == linked_sid.upper()]
                if not df_all.empty and "student_id" in df_all.columns
                else pd.DataFrame()
            )
            if df_linked.empty:
                render_not_found_view(
                    resource_label=f"Student {linked_sid}",
                    home_nav_value="Guardian Summary",
                    actor_username=safe_get(auth_user, "username"),
                    actor_role=selected_role,
                    db_path=db_path,
                    key_suffix="parent_404",
                )
            else:
                stu_row = df_linked.iloc[0].to_dict()
                pred = safe_dict(predict_student_profile(stu_row))
                exp = safe_dict(explain_risk_prediction(stu_row))
                st.subheader(f"👨‍👩‍👧 Guardian Read-Only Academic Summary — {safe_get(stu_row, 'full_name', linked_sid)}")
                st.caption("Read-only view strictly scoped to your linked student. Contact faculty for record updates.")

                g1, g2, g3 = st.columns(3)
                g1.metric("Attendance", f"{safe_float(safe_get(stu_row, 'attendance_pct', 0.0), 0.0):.1f}%")
                g2.metric("Predicted Standing", f"{safe_float(safe_get(pred, 'predicted_marks', 0.0), 0.0):.1f}%")
                g3.metric("Support Priority", str(safe_get(pred, "risk_tier", "Low Risk")))

                st.markdown("#### 🔍 Top 3 Factors Driving Academic Standing")
                for idx, r in enumerate((safe_get(exp, "top_reasons", []) or []), start=1):
                    st.markdown(f"{idx}. **{safe_get(r, 'label', 'Factor')}**: {safe_get(r, 'explanation', '')}")

                alerts = list_alerts_for_actor(auth_user, limit=10, db_path=db_path)
                if alerts:
                    st.markdown("#### 🔔 Early-Warning Notifications")
                    a_df = pd.DataFrame(alerts)
                    a_cols = [c for c in ("created_at", "severity", "alert_type", "message") if c in a_df.columns]
                    st.dataframe(a_df[a_cols] if a_cols else a_df, use_container_width=True)

                intervs = filter_interventions(student_id=linked_sid, db_path=db_path)
                if intervs:
                    st.markdown("#### 🤝 Recent Mentoring & Support Updates (Read-Only)")
                    i_df = pd.DataFrame(intervs)
                    i_cols = [c for c in ("created_at", "action_taken", "status", "helped_status", "follow_up_notes") if c in i_df.columns]
                    st.dataframe(i_df[i_cols] if i_cols else i_df, use_container_width=True)

                try:
                    from src.goals import list_student_goals
                    from src.pdf_reports import generate_student_report_pdf

                    p_goals = list_student_goals(linked_sid, actor=auth_user, db_path=db_path)
                    if p_goals:
                        st.markdown("#### 🎯 Student Target Goals (Read-Only)")
                        g_df = pd.DataFrame(p_goals)
                        g_cols = [c for c in ("goal_type", "current_value", "target_value", "progress_pct", "status") if c in g_df.columns]
                        st.dataframe(g_df[g_cols] if g_cols else g_df, use_container_width=True)
                    p_pdf = generate_student_report_pdf(
                        stu_row,
                        attendance_pct=safe_float(safe_get(stu_row, "attendance_pct", 0.0), 0.0),
                        predicted_marks=safe_float(safe_get(pred, "predicted_marks", 0.0), 0.0),
                        risk_tier=str(safe_get(pred, "risk_tier", "Low Risk")),
                        top_reasons=safe_get(exp, "top_reasons", []) or [],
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

    db_path = get_db_path()
    _admin_role = str(safe_get(auth_user, "role", "Admin") or "Admin")
    _admin_uname = str(safe_get(auth_user, "username", "admin") or "admin")

    render_hero_banner(
        title="Edu Track AI — System Administration",
        subtitle="Platform database management, trained model artifact inventory, and cohort telemetry.",
        role="Admin",
        user_name=safe_get(auth_user, "full_name"),
        student_count=_sys_student_cnt,
        models_loaded=_loaded_cnt,
        models_total=3,
        dataset_ready=_sys_csv_exists,
        db_ready=_sys_db_ready,
    )

    with st.expander("🤖 Admin Operations & Governance Assistant", expanded=False):
        with tab_error_boundary("Admin Operations & Governance Assistant", context="ui.admin.chatbot"):
            render_role_chatbot(
                scope_key="admin",
                user_id=str(safe_get(auth_user, "user_id") or _admin_uname),
                title="Admin Panel AI Assistant",
                subtitle="System governance, cohort seeding, RBAC overview, and model readiness guidance.",
                system_instruction=(
                    "You are the Edu Track AI Admin Assistant. Help administrators with user/role governance, "
                    "CSV and cluster cohort seeding, SQLite database health, and model artifact checks. "
                    "Reinforce human-in-the-loop decision-support principles and privacy controls."
                ),
                context_summary=(
                    f"Admin console | Students in DB: {_sys_student_cnt}, "
                    f"Loaded models: {_loaded_cnt}/3, CSV ready: {_sys_csv_exists}."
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
        df_students = load_student_dataframe()

        from src.db import get_system_health_summary
        from src.analytics import get_analytics_summary
        from src.error_tracking import get_error_summary
        from src.failover import get_failover_status
        from src.resilience import get_latency_metrics

        db_cfg = safe_dict(safe_call(resolve_database_config, default={"backend": "sqlite", "masked_url": str(db_path)}, context="admin.db_cfg"))
        health_summary = safe_dict(safe_call(get_system_health_summary, db_path=db_path, default={"table_counts": {}}, context="admin.health_summary"))
        usage_summary = safe_dict(safe_call(get_analytics_summary, actor_role=_admin_role, db_path=db_path, default={}, context="admin.usage_summary"))
        err_summary = safe_dict(safe_call(get_error_summary, actor_role=_admin_role, db_path=db_path, default={}, context="admin.err_summary"))
        latency_summary = safe_dict(safe_call(get_latency_metrics, default={}, context="admin.latency_summary"))
        failover_summary = safe_dict(safe_call(get_failover_status, default={}, context="admin.failover_summary"))

        with st.expander("📊 Platform Usage Telemetry, Latency, Failover & Error Tracking (Non-Sensitive)", expanded=False):
            with tab_error_boundary("Creator Monitor", context="ui.admin.creator_monitor"):
                t_c1, t_c2, t_c3, t_c4 = st.columns(4)
                t_c1.metric("Tracked Usage Events", safe_get(usage_summary, "total_events", 0))
                t_c2.metric("Captured Errors", safe_get(err_summary, "total_errors", 0))
                t_c3.metric("Latency Samples", safe_get(latency_summary, "total_samples", 0))
                t_c4.metric("Failover Mode", str(safe_get(failover_summary, "active_mode", "primary")).upper())
                st.caption(
                    f"Primary: `{safe_get(failover_summary, 'primary_backend', 'sqlite')}` | "
                    f"Replica Configured: `{safe_get(failover_summary, 'replica_configured', False)}` | "
                    f"Failover Count: `{safe_get(failover_summary, 'failover_count', 0)}` | "
                    f"External Error Sink: `{'Configured' if safe_get(err_summary, 'external_sink_configured', False) else 'Local DB'}`"
                )
                if safe_get(latency_summary, "operations"):
                    st.caption("Operation Latency Summary (ms)")
                    st.dataframe(pd.DataFrame(safe_get(latency_summary, "operations", [])), use_container_width=True)
                if safe_get(usage_summary, "top_features"):
                    st.dataframe(pd.DataFrame(safe_get(usage_summary, "top_features", [])), use_container_width=True)
                if safe_get(err_summary, "recent_errors"):
                    st.dataframe(pd.DataFrame(safe_get(err_summary, "recent_errors", [])), use_container_width=True)
                if st.button("⚡ Refresh Scaling Indexes & Denormalized Summary", key="btn_refresh_scaling_summary"):
                    from src.db_scaling import ensure_scaling_indexes, refresh_student_performance_summary
                    idx_res = safe_dict(ensure_scaling_indexes(db_path=db_path))
                    sum_res = safe_dict(refresh_student_performance_summary(db_path=db_path))
                    st.success(
                        f"Ensured {len(safe_get(idx_res, 'indexes_ensured', []) or [])} indexes and refreshed "
                        f"{safe_get(sum_res, 'rows_refreshed', 0)} denormalized summary rows."
                    )

        with st.expander("🧬 Model Versioning, Fairness & Drift Monitoring", expanded=False):
            with tab_error_boundary("Model Versioning & Drift Monitor", context="ui.admin.model_monitoring"):
                from src.model_registry import sync_active_model_artifacts_to_registry
                from src.monitoring import compute_fairness_diagnostics, compute_feature_and_prediction_drift
                from src.prediction import export_feedback_dataset

                versions = sync_active_model_artifacts_to_registry(db_path=db_path)
                if versions:
                    st.caption("Registered Model Versions & Evaluation Metrics")
                    ver_df = pd.DataFrame(versions)
                    ver_cols = [
                        c for c in (
                            "version_tag",
                            "model_type",
                            "algorithm",
                            "primary_metric_name",
                            "primary_metric_value",
                            "training_rows",
                            "trained_at",
                            "is_active",
                        )
                        if c in ver_df.columns
                    ]
                    st.dataframe(ver_df[ver_cols] if ver_cols else ver_df, use_container_width=True)

                if df_students is not None and not df_students.empty:
                    df_pred = get_cached_batch_predictions(df_students)
                    if len(df_pred) >= 2:
                        mid = max(1, len(df_pred) // 2)
                        drift_res = safe_dict(compute_feature_and_prediction_drift(df_pred.iloc[:mid], df_pred.iloc[mid:]))
                        if safe_get(drift_res, "status") == "drift_detected":
                            st.warning(f"⚠️ Drift Alert: {safe_get(drift_res, 'alert_message', 'Drift detected.')}")
                        else:
                            st.success(f"✅ Drift Check: {safe_get(drift_res, 'alert_message', 'No significant drift.')}")
                        if safe_get(drift_res, "feature_checks"):
                            st.dataframe(pd.DataFrame(safe_get(drift_res, "feature_checks", [])), use_container_width=True)

                    if not df_pred.empty:
                        fair_res = safe_dict(compute_fairness_diagnostics(df_pred, subgroup_col="department"))
                        st.caption(
                            f"Fairness Diagnostic ({safe_get(fair_res, 'status', 'ok')} · "
                            f"Max Gap: {safe_get(fair_res, 'max_rate_gap_pct', 0.0)}%) — {safe_get(fair_res, 'notice', '')}"
                        )
                        if safe_get(fair_res, "subgroups"):
                            st.dataframe(pd.DataFrame(safe_get(fair_res, "subgroups", [])), use_container_width=True)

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
            with tab_error_boundary("System Health & Security", context="ui.admin.health_banner"):
                sh_col1, sh_col2, sh_col3 = st.columns([2.2, 1.2, 1.2])
                with sh_col1:
                    st.markdown("##### 🛡️ System Health & Security")
                    if safe_get(db_cfg, "backend") == "postgresql":
                        st.success(f"🟢 Connected to PostgreSQL (Production) — `{safe_get(db_cfg, 'masked_url', 'postgresql://***')}`")
                    else:
                        st.warning("🟡 Connected to SQLite (Local Storage)")
                with sh_col2:
                    st.metric("Auth & RBAC", "Argon2id + Strict", delta="Active")
                with sh_col3:
                    st.metric("ML Readiness", f"{_loaded_cnt} / 3", delta="Online" if _loaded_cnt == 3 else "Partial")

                tc = safe_dict(safe_get(health_summary, "table_counts", {}))
                hc1, hc2, hc3, hc4, hc5 = st.columns(5)
                hc1.metric("Students", safe_get(tc, "students", 0))
                hc2.metric("Users", safe_get(tc, "users", 0))
                hc3.metric("Academic Marks", safe_get(tc, "academic_records", 0))
                hc4.metric("Attendance", safe_get(tc, "attendance_records", 0))
                hc5.metric("Audit Logs", safe_get(tc, "audit_logs", 0))

        from ui.pages.admin_portal import render_admin_institutional_overview, trigger_delete_user_dialog

        with tab_error_boundary("Admin Institutional Overview", context="ui.admin.institutional_overview"):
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
            with tab_error_boundary("Users & Roles", context="ui.admin.tab_users"):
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
                            stu_ids = [""] + (
                                df_students["student_id"].dropna().tolist()
                                if df_students is not None and not df_students.empty and "student_id" in df_students.columns
                                else []
                            )
                            ap_sid = st.selectbox("Linked Student ID (for Student role)", stu_ids, key="ap_sid_sel")
                            if st.form_submit_button("Create User", type="primary", use_container_width=True):
                                try:
                                    created = safe_dict(
                                        create_user(
                                            username=ap_uname,
                                            password=ap_pwd,
                                            role=ap_role,
                                            full_name=ap_fname,
                                            student_id=ap_sid or None,
                                            db_path=db_path,
                                        )
                                    )
                                    created_uname = str(safe_get(created, "username", ap_uname))
                                    created_role = str(safe_get(created, "role", ap_role))
                                    log_audit_event(
                                        actor_username=_admin_uname,
                                        actor_role="Admin",
                                        action="Create User",
                                        target=created_uname,
                                        details=f"Role: {created_role} | Student ID: {ap_sid or 'None'}",
                                        db_path=db_path,
                                    )
                                    st.success(f"Created '{created_uname}' ({created_role}).")
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Failed: {exc}")

                    with col_du:
                        st.markdown("##### 🗑️ Remove User")
                        removable = [
                            safe_get(u, "username")
                            for u in (users_list or [])
                            if safe_get(u, "username") and safe_get(u, "username") != _admin_uname
                        ]
                        if removable:
                            target_u = st.selectbox("Select user to remove", removable, key="ap_del_user_sel")
                            if st.button("Delete Selected User", type="secondary", use_container_width=True):
                                trigger_delete_user_dialog(
                                    target_username=target_u,
                                    db_path=db_path,
                                    actor_username=_admin_uname,
                                    delete_user_fn=delete_user,
                                )
                        else:
                            st.info("No removable users available.")

        with tab_s:
            with tab_error_boundary("Students, Sections & Subjects", context="ui.admin.tab_students"):
                with st.container(border=True):
                    st.markdown("#### Cluster Cohort & Section Explorer")
                    cluster_csv = _project_root / "dataset" / "cluster_cohort_15.csv"
                    if cluster_csv.exists():
                        df_cluster = get_cached_cluster_cohort_df(str(cluster_csv))
                        sec_opts = ["All"] + (sorted(df_cluster["section"].dropna().unique().tolist()) if "section" in df_cluster.columns else [])
                        subj_opts = ["All"] + (sorted(df_cluster["subject"].dropna().unique().tolist()) if "subject" in df_cluster.columns else [])
                        f1, f2 = st.columns(2)
                        with f1:
                            sel_sec = st.selectbox("Filter Section", sec_opts, key="ap_sec_filter")
                        with f2:
                            sel_subj = st.selectbox("Filter Subject", subj_opts, key="ap_subj_filter")
                        df_view = df_cluster.copy()
                        if sel_sec != "All" and "section" in df_view.columns:
                            df_view = df_view[df_view["section"] == sel_sec]
                        if sel_subj != "All" and "subject" in df_view.columns:
                            df_view = df_view[df_view["subject"] == sel_subj]
                        st.dataframe(df_view, use_container_width=True, hide_index=True)
                    else:
                        st.dataframe(df_students, use_container_width=True, hide_index=True)

                    st.markdown("#### 📚 Registered Curriculum Subjects")
                    subj_rows = get_cached_subjects_list(str(db_path))
                    if subj_rows:
                        st.dataframe(pd.DataFrame(subj_rows), use_container_width=True, hide_index=True)

                    from src.security.rbac import PERM_EXPORT_REPORTS, has_permission as _has_perm_export
                    if _has_perm_export(_admin_role, PERM_EXPORT_REPORTS) and df_students is not None and not df_students.empty:
                        from src.reports import build_escaped_html_summary_report, build_sanitized_summary_csv
                        adm_cols = [c for c in ("student_id", "full_name", "department", "semester", "section", "cluster_id", "status") if c in df_students.columns]
                        adm_rows = df_students[adm_cols].head(250).to_dict(orient="records") if adm_cols else []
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
            with tab_error_boundary("BMSIT Study Materials", context="ui.admin.tab_materials"):
                with st.container(border=True):
                    render_admin_materials_manager(
                        db_path=db_path,
                        actor_username=_admin_uname,
                        actor_role="Admin",
                    )

        with tab_seed:
            with tab_error_boundary("CSV Seeding & Cluster Cohort", context="ui.admin.tab_seed"):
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
                            res = safe_dict(seed_cluster_cohort_and_users(db_path=db_path, include_demo_users=True))
                            res_risk = safe_dict(seed_risk_test_students(db_path=db_path))
                            st.success(
                                f"Seeded {safe_get(res, 'students_seeded', 0)} Cluster-1 + {safe_get(res_risk, 'students_seeded', 0)} risk-test students "
                                f"({safe_get(res_risk, 'marks_seeded', 0)} exam marks, {safe_get(res_risk, 'attendance_seeded', 0)} attendance records)."
                            )
                            st.cache_data.clear()

                    if st.button("Seed 1,000-Student Cohort (5 Clusters / 20 Sections) + 15 Faculty", use_container_width=True):
                        from dataset.generate_large_cohort import seed_large_cohort
                        with st.spinner("Seeding 1,000 students, 20 sections, and 15 faculty accounts..."):
                            l_res = safe_dict(seed_large_cohort(db_path=db_path, include_teachers=True))
                        log_audit_event(
                            actor_username=_admin_uname,
                            actor_role="Admin",
                            action="Seed Large Cohort",
                            target="1000 Students / 5 Clusters / 20 Sections",
                            details=f"Teachers added: {safe_get(l_res, 'teachers_seeded', 0)}, Marks: {safe_get(l_res, 'academic_records_added', 0)}",
                            db_path=db_path,
                        )
                        st.success(
                            f"Seeded {safe_get(l_res, 'students_seeded', 0)} students across {safe_get(l_res, 'clusters', 0)} clusters / "
                            f"{safe_get(l_res, 'sections', 0)} sections and {safe_get(l_res, 'teachers_seeded', 0)} new faculty accounts."
                        )
                        st.cache_data.clear()

                    from ui.academic_attendance import render_batch_csv_marks_importer
                    render_batch_csv_marks_importer(
                        db_path=db_path,
                        actor_username=_admin_uname,
                        actor_role="Admin",
                        key_prefix="admin_csv_imp",
                    )

        with tab_sys:
            with tab_error_boundary("System & Model Status", context="ui.admin.tab_system"):
                with st.container(border=True):
                    h1, h2, h3 = st.columns(3)
                    if safe_get(db_cfg, "backend") == "postgresql":
                        h1.metric("PostgreSQL Database", "Production (Neon)", delta="Online")
                        h2.metric("Active Student Records", len(df_students))
                        h3.metric("ML Models", f"{_loaded_cnt} / 3 Active")
                        st.write(f"• **Database Endpoint:** `{safe_get(db_cfg, 'masked_url', 'postgresql://***')}`")
                    else:
                        h1.metric("SQLite Database", db_path.name, delta="Online")
                        h2.metric("Active Student Records", len(df_students))
                        h3.metric("ML Models", f"{_loaded_cnt} / 3 Active")
                        st.write(f"• **Database Path:** `{db_path}`")
                        st.write(f"• **Database Size:** `{db_path.stat().st_size if db_path.exists() else 0} bytes`")

                with st.expander("💾 Database Backup & Restore", expanded=False):
                    if safe_get(db_cfg, "backend") == "postgresql":
                        st.info(
                            "Managed PostgreSQL backend is active. Use PostgreSQL/Neon branching & point-in-time "
                            "snapshots for backups instead of local SQLite file copies."
                        )
                    else:
                        from src.backup import create_db_backup, list_db_backups, restore_db_backup

                        b_c1, b_c2 = st.columns([1, 2])
                        with b_c1:
                            if st.button("Create Backup Now", type="primary", key="btn_create_backup_now", use_container_width=True):
                                bak_res = safe_dict(create_db_backup(db_path=db_path, backup_dir="dataset/backups", keep_last=10))
                                bak_fname = str(safe_get(bak_res, "filename", "backup.db"))
                                bak_size = safe_get(bak_res, "size_bytes", 0)
                                log_audit_event(
                                    actor_username=_admin_uname,
                                    actor_role="Admin",
                                    action="Create DB Backup",
                                    target=bak_fname,
                                    details=f"Size: {bak_size} bytes",
                                    db_path=db_path,
                                )
                                st.success(f"Backup created: `{bak_fname}` ({bak_size} bytes)")
                                st.cache_data.clear()
                        backups_list = safe_call(
                            list_db_backups,
                            backup_dir="dataset/backups",
                            default=[],
                            context="admin.list_db_backups",
                        ) or []
                        with b_c2:
                            if backups_list:
                                bak_choices = {
                                    str(safe_get(b, "filename", "")): safe_get(b, "path", "")
                                    for b in backups_list
                                    if safe_get(b, "filename")
                                }
                                sel_bak = st.selectbox("Available Backups (Newest First)", list(bak_choices.keys()), key="sel_restore_bak")
                                if st.button("Restore Selected Backup (Creates Safety Copy)", key="btn_restore_bak") and sel_bak:
                                    rest_res = safe_dict(restore_db_backup(safe_get(bak_choices, sel_bak), target_db_path=db_path))
                                    log_audit_event(
                                        actor_username=_admin_uname,
                                        actor_role="Admin",
                                        action="Restore DB Backup",
                                        target=sel_bak,
                                        details=f"Safety copy: {safe_get(rest_res, 'safety_backup')}",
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
                            g_res = safe_dict(
                                generate_assistant_reply(
                                    prompt="Reply with one sentence confirming Edu Track AI connectivity.",
                                    system_instruction="Respond concisely in one sentence.",
                                )
                            )
                            if safe_get(g_res, "ok", False):
                                st.success(f"Gemini live response: {safe_get(g_res, 'text', '')}")
                            else:
                                st.warning(f"Fallback mode: {safe_get(g_res, 'text', '')}")
                    with api_c2:
                        st.metric("YouTube Data API (`YOUTUBE_API_KEY`)", "Detected" if youtube_configured else "Not Configured")
                        if st.button("Test YouTube Lesson Search", key="btn_test_youtube", use_container_width=True):
                            y_res = safe_dict(search_youtube_lessons(query="Dynamic Programming", subject="Data Structures", max_results=2))
                            y_items = safe_get(y_res, "items", []) or []
                            if safe_get(y_res, "ok", False):
                                st.success(f"YouTube returned {len(y_items)} embeddable lessons.")
                                for item in y_items:
                                    st.markdown(
                                        f"- [{safe_get(item, 'title', 'Lesson')}]({safe_get(item, 'url', '#')}) — "
                                        f"*{safe_get(item, 'channel_title', 'YouTube')}*"
                                    )
                            else:
                                st.warning(str(safe_get(y_res, "message", "YouTube fallback mode active.")))

        with tab_audit:
            with tab_error_boundary("Audit Logs", context="ui.admin.tab_audit"):
                with st.container(border=True):
                    st.markdown("#### 📜 Admin & Faculty Audit Trail")
                    st.caption("Tracks attendance updates, Mid-Sem/End-Sem/CCA mark changes, and account/role governance events.")
                    audit_rows = get_cached_audit_logs_list(str(db_path), limit=100)
                    if audit_rows:
                        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
                    else:
                        st.info("No audit events recorded yet. Actions in Faculty Workspace or Admin Panel will appear here.")

    elif nav_selection == "My 5 Subjects":
        with tab_error_boundary("My 5 Subjects", context="ui.admin.my_five_subjects"):
            render_my_five_subjects_view(
                user_email=str(_admin_uname or "admin"),
                user_role="Admin",
                db_path=db_path,
                key_prefix="admin_subject_hub",
            )

    elif nav_selection in ("Study & Exam Prep", "BMSIT Study & Exam Prep"):
        with tab_error_boundary("Study & Exam Prep", context="ui.admin.study_exam_prep"):
            render_bmsit_study_workspace(
                db_path=db_path,
                user_role="Admin",
                user_id=safe_get(auth_user, "id"),
                student_id=None,
                actor_username=_admin_uname,
            )

    elif nav_selection == "System Overview & Health":
        with tab_error_boundary("System Overview & Health", context="ui.admin.system_overview"):
            render_section_header("System Status & Cohort Telemetry", "Live storage health, cohort KPIs, and model readiness.")

            df_students = load_student_dataframe()

            from ui.pages.admin_portal import render_admin_institutional_overview

            users_list_all = get_cached_users_list(str(db_path))
            with st.container(border=True):
                render_admin_institutional_overview(
                    df_students=df_students,
                    users_list=users_list_all,
                    predict_batch_fn=get_cached_batch_predictions,
                )

            with st.container(border=True):
                sys_db_cfg = safe_dict(safe_call(resolve_database_config, default={"backend": "sqlite", "masked_url": str(db_path)}, context="admin.sys_db_cfg"))
                h_col1, h_col2, h_col3 = st.columns(3)
                if safe_get(sys_db_cfg, "backend") == "postgresql":
                    h_col1.metric("Database Backend", "PostgreSQL", delta="Online")
                else:
                    h_col1.metric("SQLite Database Path", db_path.name, delta="Online")
                h_col2.metric("Active Student Records", len(df_students))
                h_col3.metric(
                    "Trained ML Models",
                    "3 / 3 Active" if safe_nested_get(sys_status, "models_status", "status", "all_available", default=False) else "Partial",
                )

                st.markdown("#### 🗄️ Database Connection Details")
                if safe_get(sys_db_cfg, "backend") == "postgresql":
                    st.write(f"• **Backend:** `PostgreSQL` (`{safe_get(sys_db_cfg, 'masked_url', 'postgresql://***')}`)")
                else:
                    st.write(f"• **Absolute Path:** `{db_path}`")
                    st.write(f"• **Database Size:** `{db_path.stat().st_size if db_path.exists() else 0} bytes`")
                st.write(f"• **Sample Dataset Source:** `{_project_root / 'dataset' / 'students.csv'}`")

    elif nav_selection == "Early Warning Radar":
        with tab_error_boundary("Early Warning Radar", context="ui.admin.early_warning"):
            render_early_warning_radar_view(db_path=db_path, user_role="Admin")

    elif nav_selection == "Intervention Tracker":
        with tab_error_boundary("Intervention Tracker", context="ui.admin.interventions"):
            render_intervention_tracker_view(db_path=db_path, user_role="Admin")

    elif nav_selection == "User Management & Privacy":
        with tab_error_boundary("User Management & Privacy", context="ui.admin.user_management"):
            st.subheader("👥 User Account Governance & Data Privacy Controls")
            st.markdown(
                "Inspect role-based platform accounts and enforce student-data privacy boundaries. "
                "All passwords are stored exclusively in encrypted/salted `Argon2id` form in the database (zero plaintext storage); "
                "only authenticated **Admin** accounts can access credential governance or reset user passwords."
            )

            users = list_users(db_path=db_path, actor_role=_admin_role) or []

            st.markdown("#### 📋 Registered Platform Accounts")
            st.dataframe(pd.DataFrame(users), use_container_width=True)

            with st.expander("🔐 Database Password Encryption Audit (Admin Only)", expanded=False):
                cred_audit = get_user_credential_security_summary(actor_role=_admin_role, db_path=db_path)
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
                    avail_stu_ids = [""] + (
                        df_stus["student_id"].dropna().tolist()
                        if df_stus is not None and not df_stus.empty and "student_id" in df_stus.columns
                        else []
                    )
                    new_student_id = st.selectbox(
                        "Linked Student ID (Mandatory for Student role)",
                        avail_stu_ids,
                        help="Binds account to a specific student record to enforce data privacy boundaries."
                    )

                submit_create = st.form_submit_button("Create User Account", type="primary")
                if submit_create:
                    try:
                        res = safe_dict(
                            create_user(
                                username=new_username,
                                password=new_password,
                                role=new_role,
                                full_name=new_fullname,
                                student_id=new_student_id if new_student_id else None,
                                db_path=db_path,
                                actor_role=_admin_role,
                                use_argon2=True,
                            )
                        )
                        st.success(
                            f"Successfully created account for '{safe_get(res, 'username', new_username)}' "
                            f"with role '{safe_get(res, 'role', new_role)}' (Argon2id encrypted)!"
                        )
                        st.rerun()
                    except Exception as c_err:
                        st.error(format_user_error(c_err))

            st.markdown("---")
            st.markdown("#### 🔑 Reset User Password (Admin Only)")
            with st.form("admin_reset_password_form", clear_on_submit=True):
                rp_c1, rp_c2 = st.columns(2)
                with rp_c1:
                    user_names_list = [safe_get(u, "username", "") for u in users if safe_get(u, "username")]
                    target_uname = st.selectbox(
                        "Select User",
                        user_names_list if user_names_list else [""],
                    )
                with rp_c2:
                    reset_pwd = st.text_input("New Password (min 6 characters)", type="password", key="admin_reset_pwd_input")
                if st.form_submit_button("Update & Encrypt Password", type="secondary"):
                    try:
                        if target_uname and update_user_password(
                            target_uname,
                            reset_pwd,
                            db_path=db_path,
                            actor_role=_admin_role,
                            use_argon2=True,
                        ):
                            log_audit_event(
                                actor_username=_admin_uname,
                                actor_role=_admin_role,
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
                    user_names_list = [safe_get(u, "username", "") for u in users if safe_get(u, "username")]
                    role_target_uname = st.selectbox(
                        "Target User",
                        user_names_list if user_names_list else [""],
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
                            actor_role=_admin_role,
                            actor_username=_admin_uname,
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
        with tab_error_boundary("Personalized Learning & Study Planner", context="ui.admin.study_planner"):
            render_study_planner_view(db_path=db_path)

    elif nav_selection == "Analytics & AI Predictions":
        with tab_error_boundary("Analytics & AI Predictions", context="ui.admin.analytics"):
            render_analytics_and_predictions_view(db_path=db_path)

    elif nav_selection == "Reports & CSV Exports":
        with tab_error_boundary("Reports & CSV Exports", context="ui.admin.reports"):
            render_reports_and_export_view(db_path=db_path)

    elif nav_selection == "Student Management":
        with tab_error_boundary("Student Management", context="ui.admin.student_management"):
            render_student_management_tab(db_path=db_path)
            _render_phase1_cohort_csv_importer(db_path, auth_user, key_prefix="admin_cohort_imp")

    elif nav_selection == "Academic & Attendance Management":
        with tab_error_boundary("Academic & Attendance Management", context="ui.admin.academic_attendance"):
            render_academic_attendance_tab(db_path=db_path)

    elif nav_selection == "Database Initialization & Seeding":
        with tab_error_boundary("Database Initialization & Seeding", context="ui.admin.db_seeding"):
            st.subheader("📥 Database Operations & Data Seeding")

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
        with tab_error_boundary("Model Artifact Inventory", context="ui.admin.model_inventory"):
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
        with tab_error_boundary("Privacy Policy", context="ui.admin.privacy"):
            render_privacy_policy_view()

    else:
        render_not_found_view(
            resource_label=f"Admin page '{nav_selection}'",
            home_nav_value="Admin Panel",
            actor_username=safe_get(auth_user, "username"),
            actor_role=_admin_role,
            db_path=db_path,
            key_suffix="admin_404",
        )
