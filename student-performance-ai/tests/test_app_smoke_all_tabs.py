"""
tests/test_app_smoke_all_tabs.py - Full-App Smoke & Resilience Suite for Edu Track AI.

Covers:
1. Unauthenticated boot via `streamlit.testing.v1.AppTest` (SQLite & mocked PostgreSQL).
2. Role-based sign-in (Admin, Teacher, Student, Parent/Guardian) and stepping through
   every single sidebar navigation tab without uncaught exceptions or secret leaks.
3. Cache-schema versioning for `initialize_system()` / `get_initialized_system()` so stale
   cached dictionaries never raise KeyError/AttributeError.
4. Per-tab exception boundary (`tab_error_boundary`) and safe dict/session helpers.
"""

from __future__ import annotations

import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

APP_FILE = str(ROOT_DIR / "app.py")

ADMIN_TABS = [
    "Admin Panel",
    "System Overview & Health",
    "User Management & Privacy",
    "Database Initialization & Seeding",
    "Model Artifact Inventory",
    "Privacy Policy",
    "Early Warning Radar",
    "Intervention Tracker",
    "Student Management",
    "Academic & Attendance Management",
    "Analytics & AI Predictions",
    "Reports & CSV Exports",
    "Personalized Learning & Study Planner",
    "My 5 Subjects",
    "Study & Exam Prep",
]

TEACHER_TABS = [
    "Faculty Workspace",
    "Academic & Attendance Management",
    "Student Management",
    "Class Roster & Search",
    "Early Warning Radar",
    "Intervention Tracker",
    "Cohort Risk Overview",
    "Student Diagnostic & Recommendations",
    "Analytics & AI Predictions",
    "Reports & CSV Exports",
    "Personalized Learning & Study Planner",
    "My 5 Subjects",
    "Study & Exam Prep",
    "Privacy Policy",
]

STUDENT_TABS = [
    "My Academic Dashboard",
    "Analytics & AI Predictions",
    "Reports & CSV Exports",
    "Privacy Policy",
    "My 5 Subjects",
    "Study & Exam Prep",
    "Personalized Learning & Study Planner",
    "Diagnosed Weak Topics & Resources",
    "My Daily Study Timetable",
    "Weekly Recovery Milestones",
]

GUARDIAN_TABS = [
    "Guardian Summary",
    "Privacy Policy",
]

_FORBIDDEN_TOKENS = ("Traceback (most recent call last)", "SuperSecretPg99", "AIza")


def _collect_all_text(at: AppTest) -> str:
    parts: List[str] = []
    for attr in ("markdown", "caption", "subheader", "title", "info", "warning", "success", "error", "write"):
        elements = getattr(at, attr, [])
        for el in elements:
            val = getattr(el, "value", None)
            if val is not None:
                parts.append(str(val))
    return "\n".join(parts)


def _assert_clean_run(at: AppTest, label: str) -> None:
    assert not at.exception, f"Uncaught exception on '{label}': {[e.value for e in at.exception]}"
    rendered = _collect_all_text(at)
    for tok in _FORBIDDEN_TOKENS:
        assert tok not in rendered, f"Sensitive/traceback token '{tok}' leaked on '{label}'"


def _click_sidebar_nav(at: AppTest, role: str, tab_name: str) -> None:
    target_key = f"nav_btn_{role}_{tab_name}"
    matching = [b for b in at.sidebar.button if b.key == target_key]
    assert matching, f"Sidebar nav button '{target_key}' not found. Available: {[b.key for b in at.sidebar.button]}"
    matching[0].click().run(timeout=45)
    _assert_clean_run(at, f"{role}:{tab_name}")


def _sign_in_via_ui(at: AppTest, role_toggle: str, email: str, password: str) -> None:
    toggle_key = f"toggle_login_{role_toggle.replace(' ', '_').replace('/', '_')}"
    toggles = [b for b in at.button if b.key == toggle_key]
    assert toggles, f"Login toggle '{toggle_key}' not found"
    toggles[0].click().run(timeout=45)
    _assert_clean_run(at, f"login_toggle:{role_toggle}")

    assert len(at.text_input) >= 2, "Expected Email/Username and Password inputs on login form"
    at.text_input[0].set_value(email)
    at.text_input[1].set_value(password)
    submit_btns = [b for b in at.button if "Sign In" in str(b.label)]
    assert submit_btns, "Sign In submit button not found"
    submit_btns[0].click().run(timeout=60)
    _assert_clean_run(at, f"login_submit:{email}")
    assert at.session_state["logged_in_user"] is not None, f"Login did not populate logged_in_user for {email}"


def _prepare_sqlite_env(monkeypatch: pytest.MonkeyPatch, db_file: Path) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("EDUTRACK_DB_PATH", str(db_file))
    st.cache_resource.clear()
    st.cache_data.clear()


def test_app_smoke_unauthenticated_and_all_tabs_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Boot app unauthenticated under SQLite (DATABASE_URL='') and step through all role tabs."""
    db_file = tmp_path / "smoke_sqlite.db"
    _prepare_sqlite_env(monkeypatch, db_file)

    # 1. Unauthenticated boot + role toggles
    at = AppTest.from_file(APP_FILE, default_timeout=60)
    at.run(timeout=60)
    _assert_clean_run(at, "unauthenticated_boot")
    assert "Sign in to your portal" in _collect_all_text(at)

    for toggle_label in ("Staff / Faculty", "Student", "Admin"):
        tkey = f"toggle_login_{toggle_label.replace(' ', '_').replace('/', '_')}"
        [b for b in at.button if b.key == tkey][0].click().run(timeout=30)
        _assert_clean_run(at, f"unauth_toggle:{toggle_label}")

    # 2. Admin sign-in & step through every Admin tab
    _sign_in_via_ui(at, "Admin", "admin@edutrack.local", "AdminPass@123")
    for tab in ADMIN_TABS:
        _click_sidebar_nav(at, "Admin", tab)

    # 3. Sign out -> Teacher sign-in & step through every Teacher tab
    logout_btns = [b for b in at.sidebar.button if b.key == "logout_btn_Admin"]
    assert logout_btns
    logout_btns[0].click().run(timeout=30)
    _assert_clean_run(at, "admin_logout")

    _sign_in_via_ui(at, "Staff / Faculty", "teacher.sec@edutrack.local", "TeacherPass@123")
    for tab in TEACHER_TABS:
        _click_sidebar_nav(at, "Teacher", tab)

    # 4. Sign out -> Student sign-in & step through every Student tab
    [b for b in at.sidebar.button if b.key == "logout_btn_Teacher"][0].click().run(timeout=30)
    _assert_clean_run(at, "teacher_logout")

    _sign_in_via_ui(at, "Student", "aarav.sharma@edutrack.local", "StudentPass@123")
    for tab in STUDENT_TABS:
        _click_sidebar_nav(at, "Student", tab)

    # 5. Parent / Guardian read-only tabs
    at.session_state["logged_in_user"] = {
        "username": "guardian_demo",
        "role": "Guardian",
        "full_name": "Parent Demo",
        "student_id": "STU201",
    }
    at.run(timeout=30)
    _assert_clean_run(at, "guardian_boot")
    for tab in GUARDIAN_TABS:
        _click_sidebar_nav(at, "Guardian", tab)


def test_app_smoke_all_tabs_mocked_postgresql(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Boot app and step through all role tabs with mocked PostgreSQL config (`DATABASE_URL`)."""
    import src.db as db_mod

    pg_shadow = tmp_path / "pg_mock_shadow.db"
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("EDUTRACK_DB_PATH", str(pg_shadow))
    db_mod.init_db(pg_shadow)

    # Pre-seed cluster cohort so Student STU201 works immediately under mocked PG
    from dataset.generate_cluster_cohort import seed_cluster_cohort_and_users
    seed_cluster_cohort_and_users(db_path=pg_shadow, include_demo_users=False)

    pg_url = "postgresql://pg_user:SuperSecretPg99@pg.mock.internal:5432/edutrack"
    monkeypatch.setenv("DATABASE_URL", pg_url)
    st.cache_resource.clear()
    st.cache_data.clear()

    @contextmanager
    def _mock_pg_conn(_db_path: Any = None):
        conn = sqlite3.connect(pg_shadow)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def _mock_pg_read_conn(db_path: Any = None, allow_sqlite_fallback: bool = True):
        with _mock_pg_conn(db_path) as conn:
            yield conn

    def _mock_pg_init_db(_db_path: Any = None, force: bool = False) -> None:
        if force:
            orig_url = db_mod.os.environ.get("DATABASE_URL", "")
            db_mod.os.environ["DATABASE_URL"] = ""
            try:
                sqlite_init_sql_target = pg_shadow
                conn = sqlite3.connect(sqlite_init_sql_target)
                conn.close()
            finally:
                db_mod.os.environ["DATABASE_URL"] = orig_url

    with (
        patch.object(db_mod, "get_connection", side_effect=_mock_pg_conn),
        patch.object(db_mod, "get_db_connection", side_effect=_mock_pg_conn),
        patch.object(db_mod, "get_read_connection", side_effect=_mock_pg_read_conn),
        patch.object(db_mod, "init_db", side_effect=_mock_pg_init_db),
    ):
        at = AppTest.from_file(APP_FILE, default_timeout=30)
        at.run(timeout=30)
        _assert_clean_run(at, "pg_unauthenticated_boot")

        # Admin under mocked PostgreSQL
        _sign_in_via_ui(at, "Admin", "admin@edutrack.local", "AdminPass@123")
        for tab in ADMIN_TABS:
            _click_sidebar_nav(at, "Admin", tab)
            if tab == "System Overview & Health":
                assert "PostgreSQL" in _collect_all_text(at)

        # Student under mocked PostgreSQL
        [b for b in at.sidebar.button if b.key == "logout_btn_Admin"][0].click().run(timeout=30)
        _sign_in_via_ui(at, "Student", "aarav.sharma@edutrack.local", "StudentPass@123")
        for tab in STUDENT_TABS:
            _click_sidebar_nav(at, "Student", tab)

        # Teacher under mocked PostgreSQL
        [b for b in at.sidebar.button if b.key == "logout_btn_Student"][0].click().run(timeout=30)
        _sign_in_via_ui(at, "Staff / Faculty", "teacher.sec@edutrack.local", "TeacherPass@123")
        for tab in TEACHER_TABS:
            _click_sidebar_nav(at, "Teacher", tab)

        # Parent / Guardian under mocked PostgreSQL
        at.session_state["logged_in_user"] = {
            "username": "guardian_pg_demo",
            "role": "Guardian",
            "full_name": "Parent PG Demo",
            "student_id": "STU201",
        }
        at.run(timeout=30)
        _assert_clean_run(at, "pg_guardian_boot")
        for tab in GUARDIAN_TABS:
            _click_sidebar_nav(at, "Guardian", tab)


def test_resilience_safe_dict_and_tab_error_boundary() -> None:
    """Verify safe_get/safe_nested_get/safe_float/tab_error_boundary isolate errors without leaking secrets."""
    from src.resilience import safe_dict, safe_float, safe_get, safe_int, safe_nested_get, tab_error_boundary

    # Fallback non-dict objects, None, NaN, and missing keys never raise KeyError or AttributeError
    assert safe_get(None, "role", "Student") == "Student"
    assert safe_get("fallback-string", "role", "Student") == "Student"
    assert safe_get({"role": "Admin"}, "missing_key", "default") == "default"
    assert safe_nested_get({"models_status": None}, "models_status", "status", "all_available", default=False) is False
    assert safe_dict("not-a-dict", default={"ok": False}) == {"ok": False}
    assert safe_float(None, 75.0) == 75.0
    assert safe_float(float("nan"), 75.0) == 75.0
    assert safe_int(None, 0) == 0

    named_tabs = [
        "Today's Study Plan",
        "My Subjects & Weak Areas",
        "Smart Timetable & Goals",
        "Practice & Code Lab",
        "Personal AI Study Coach",
        "Creator Monitor",
    ]
    warnings: List[str] = []
    for idx, t_name in enumerate(named_tabs):
        if idx % 2 == 0:
            with tab_error_boundary(t_name, warn_fn=warnings.append, record_error=False):
                raise KeyError(f"stale_cache_key_{idx} postgresql://u:SuperSecretPg99@h:5432/db")
        else:
            with tab_error_boundary(t_name, warn_fn=warnings.append, record_error=False):
                healthy_val = f"ok_{idx}"
                assert healthy_val == f"ok_{idx}"

    assert len(warnings) == 3
    assert "Today's Study Plan" in warnings[0]
    assert "stale_cache_key_0" in warnings[0]
    assert "SuperSecretPg99" not in warnings[0]
    assert "Traceback" not in warnings[0]


def test_stale_sys_status_schema_clears_cache_and_normalizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify schema mismatch or stale cached sys_status clears resource cache cleanly."""
    db_file = tmp_path / "stale_cache.db"
    _prepare_sqlite_env(monkeypatch, db_file)

    # Simulate an older cached dict missing schema_version & models_status
    import app as app_mod

    cleared_called = {"count": 0}
    orig_clear = st.cache_resource.clear

    def _tracked_clear() -> None:
        cleared_called["count"] += 1
        orig_clear()

    monkeypatch.setattr(st.cache_resource, "clear", _tracked_clear)
    monkeypatch.setattr(app_mod, "initialize_system", lambda *a, **kw: {"student_count": 7})

    normalized = app_mod.get_initialized_system()
    assert cleared_called["count"] >= 1
    assert normalized["schema_version"] == app_mod.SYSTEM_CACHE_SCHEMA_VERSION
    assert normalized["student_count"] == 7
    assert isinstance(normalized["models_status"]["status"]["all_available"], bool)
    assert normalized["db_path"]

    # Also verify non-dict fallback & mismatched schema version clear cache cleanly
    monkeypatch.setattr(app_mod, "initialize_system", lambda *a, **kw: "stale-non-dict-cached-value")
    fallback_norm = app_mod.get_initialized_system()
    assert fallback_norm["schema_version"] == app_mod.SYSTEM_CACHE_SCHEMA_VERSION
    assert fallback_norm["student_count"] == 0
    assert fallback_norm["models_status"]["status"]["all_available"] is False


def test_corrupt_session_state_recovers_cleanly_to_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrupt or stale non-dict st.session_state['logged_in_user'] falls back to login without KeyError/AttributeError."""
    db_file = tmp_path / "corrupt_sess.db"
    _prepare_sqlite_env(monkeypatch, db_file)

    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.session_state["logged_in_user"] = "stale-string-user"
    at.run(timeout=30)
    _assert_clean_run(at, "corrupt_session_string")
    assert at.session_state["logged_in_user"] is None
    assert "Sign in to your portal" in _collect_all_text(at)

    at.session_state["logged_in_user"] = {"username": "incomplete_user"}
    at.run(timeout=30)
    _assert_clean_run(at, "corrupt_session_missing_role")
    assert at.session_state["logged_in_user"] is None
