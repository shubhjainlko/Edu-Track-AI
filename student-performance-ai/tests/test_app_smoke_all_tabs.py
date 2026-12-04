"""
tests/test_app_smoke_all_tabs.py - Full-App Smoke Tests Across Unauthenticated,
Demo Mode, Creator Monitor, SQLite, and Mocked PostgreSQL Configurations.
"""

from __future__ import annotations

import runpy
import sqlite3
import sys
import types
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set
from unittest.mock import patch

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import src.db as db_mod
from src.auth import register_email_learner
from src.resilience import render_tab_with_boundary


class StopException(BaseException):
    """Sentinel matching Streamlit st.stop() control flow."""


class RerunException(BaseException):
    """Sentinel matching Streamlit st.rerun() control flow."""


class _AttrDict(dict):
    """Dict supporting attribute access like Streamlit SessionState."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class _DummyCtx:
    """Generic container/column/expander/form/sidebar stub."""

    def __init__(self, st_obj: "_FakeStreamlit") -> None:
        self._st = st_obj

    def __enter__(self) -> "_DummyCtx":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._st, name)


class _CacheDecorator:
    def __init__(self) -> None:
        self.clear_calls = 0
        self._store: Dict[tuple, Any] = {}

    def __call__(self, *args: Any, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return self._decorate(args[0])

        def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            return self._decorate(fn)

        return _wrap

    def _decorate(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        store = self._store
        clear_fn = self.clear

        def _cached(*fargs: Any, **fkwargs: Any) -> Any:
            key = (fn.__name__, repr(fargs), repr(sorted(fkwargs.items())))
            if key not in store:
                store[key] = fn(*fargs, **fkwargs)
            return store[key]

        _cached.clear = clear_fn
        _cached.__name__ = fn.__name__
        return _cached

    def clear(self) -> None:
        self.clear_calls += 1
        self._store.clear()


class _FakeStreamlit(types.ModuleType):
    """Deterministic lightweight Streamlit runtime stub for fast headless app.py smoke runs."""

    def __init__(self) -> None:
        super().__init__("streamlit")
        self.session_state = _AttrDict()
        self.secrets: Dict[str, Any] = {}
        self.clicked_keys: Set[str] = set()
        self.widget_values: Dict[str, Any] = {}
        self.warnings: List[str] = []
        self.errors: List[str] = []
        self.captions: List[str] = []
        self.subheaders: List[str] = []
        self.markdowns: List[str] = []
        self.cache_data = _CacheDecorator()
        self.cache_resource = _CacheDecorator()
        self.fragment = lambda *a, **kw: (a[0] if (a and callable(a[0]) and len(a) == 1 and not kw) else (lambda fn: fn))
        self.sidebar = _DummyCtx(self)
        self.components = types.SimpleNamespace(v1=types.SimpleNamespace(html=lambda *a, **kw: None))

    def set_page_config(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_option(self, *args: Any, **kwargs: Any) -> None:
        return None

    def stop(self) -> None:
        raise StopException()

    def rerun(self) -> None:
        raise RerunException()

    def columns(self, spec: Any, *args: Any, **kwargs: Any) -> List[_DummyCtx]:
        count = int(spec) if isinstance(spec, int) else len(list(spec))
        return [_DummyCtx(self) for _ in range(max(1, count))]

    def tabs(self, labels: Iterable[Any], *args: Any, **kwargs: Any) -> List[_DummyCtx]:
        return [_DummyCtx(self) for _ in list(labels)]

    def container(self, *args: Any, **kwargs: Any) -> _DummyCtx:
        return _DummyCtx(self)

    def expander(self, *args: Any, **kwargs: Any) -> _DummyCtx:
        return _DummyCtx(self)

    def form(self, *args: Any, **kwargs: Any) -> _DummyCtx:
        return _DummyCtx(self)

    def spinner(self, *args: Any, **kwargs: Any) -> _DummyCtx:
        return _DummyCtx(self)

    def button(self, label: str = "", key: Optional[str] = None, *args: Any, **kwargs: Any) -> bool:
        if key and key in self.clicked_keys:
            self.clicked_keys.remove(key)
            return True
        return False

    def form_submit_button(self, label: str = "", *args: Any, **kwargs: Any) -> bool:
        submit_key = f"submit:{label}"
        if submit_key in self.clicked_keys:
            self.clicked_keys.remove(submit_key)
            return True
        return False

    def download_button(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def text_input(self, label: str = "", value: str = "", key: Optional[str] = None, **kwargs: Any) -> str:
        if key and key in self.widget_values:
            return str(self.widget_values[key])
        return str(value or "")

    def text_area(self, label: str = "", value: str = "", key: Optional[str] = None, **kwargs: Any) -> str:
        if key and key in self.widget_values:
            return str(self.widget_values[key])
        return str(value or "")

    def number_input(self, label: str = "", min_value: Any = 0, max_value: Any = 100, value: Any = None, key: Optional[str] = None, **kwargs: Any) -> Any:
        if key and key in self.widget_values:
            return self.widget_values[key]
        return min_value if value is None else value

    def slider(self, label: str = "", min_value: Any = 0, max_value: Any = 100, value: Any = None, key: Optional[str] = None, **kwargs: Any) -> Any:
        if key and key in self.widget_values:
            return self.widget_values[key]
        return min_value if value is None else value

    def selectbox(self, label: str = "", options: Iterable[Any] = (), index: int = 0, key: Optional[str] = None, **kwargs: Any) -> Any:
        opts = list(options)
        if key and key in self.widget_values:
            return self.widget_values[key]
        if not opts:
            return None
        return opts[min(max(0, int(index)), len(opts) - 1)]

    def radio(self, label: str = "", options: Iterable[Any] = (), index: int = 0, key: Optional[str] = None, **kwargs: Any) -> Any:
        return self.selectbox(label=label, options=options, index=index, key=key, **kwargs)

    def multiselect(self, label: str = "", options: Iterable[Any] = (), default: Any = None, key: Optional[str] = None, **kwargs: Any) -> List[Any]:
        if key and key in self.widget_values:
            return list(self.widget_values[key])
        return list(default) if default is not None else []

    def checkbox(self, label: str = "", value: bool = False, key: Optional[str] = None, **kwargs: Any) -> bool:
        if key and key in self.widget_values:
            return bool(self.widget_values[key])
        return bool(value)

    def toggle(self, label: str = "", value: bool = False, key: Optional[str] = None, **kwargs: Any) -> bool:
        return self.checkbox(label=label, value=value, key=key, **kwargs)

    def date_input(self, label: str = "", value: Any = None, key: Optional[str] = None, **kwargs: Any) -> Any:
        if key and key in self.widget_values:
            return self.widget_values[key]
        return value if value is not None else date.today()

    def markdown(self, body: Any, *args: Any, **kwargs: Any) -> None:
        self.markdowns.append(str(body))

    def subheader(self, body: Any, *args: Any, **kwargs: Any) -> None:
        self.subheaders.append(str(body))

    def header(self, body: Any, *args: Any, **kwargs: Any) -> None:
        self.subheaders.append(str(body))

    def title(self, body: Any, *args: Any, **kwargs: Any) -> None:
        self.subheaders.append(str(body))

    def caption(self, body: Any, *args: Any, **kwargs: Any) -> None:
        self.captions.append(str(body))

    def warning(self, body: Any, *args: Any, **kwargs: Any) -> None:
        self.warnings.append(str(body))

    def error(self, body: Any, *args: Any, **kwargs: Any) -> None:
        self.errors.append(str(body))

    def info(self, *args: Any, **kwargs: Any) -> None:
        return None

    def success(self, *args: Any, **kwargs: Any) -> None:
        return None

    def toast(self, *args: Any, **kwargs: Any) -> None:
        return None

    def write(self, *args: Any, **kwargs: Any) -> None:
        return None

    def metric(self, *args: Any, **kwargs: Any) -> None:
        return None

    def progress(self, *args: Any, **kwargs: Any) -> None:
        return None

    def dataframe(self, *args: Any, **kwargs: Any) -> None:
        return None

    def plotly_chart(self, *args: Any, **kwargs: Any) -> None:
        return None

    def code(self, *args: Any, **kwargs: Any) -> None:
        return None

    def json(self, *args: Any, **kwargs: Any) -> None:
        return None

    def divider(self, *args: Any, **kwargs: Any) -> None:
        return None

    def chat_input(self, *args: Any, **kwargs: Any) -> None:
        return None

    def chat_message(self, *args: Any, **kwargs: Any) -> _DummyCtx:
        return _DummyCtx(self)

    def __getattr__(self, name: str) -> Any:
        return lambda *a, **kw: None


def _run_app_once(fake_st: _FakeStreamlit) -> str:
    """Execute app.py once against `fake_st` and return termination reason."""
    fake_st.warnings.clear()
    fake_st.errors.clear()
    fake_st.captions.clear()
    fake_st.subheaders.clear()
    fake_st.markdowns.clear()

    # Bind stub to sys.modules and any already-imported UI modules referencing `st`
    saved_modules = {}
    for mod_name in ("streamlit", "streamlit.components", "streamlit.components.v1"):
        saved_modules[mod_name] = sys.modules.get(mod_name)
    sys.modules["streamlit"] = fake_st
    sys.modules["streamlit.components"] = types.SimpleNamespace(v1=fake_st.components.v1)
    sys.modules["streamlit.components.v1"] = fake_st.components.v1

    rebound_ui: List[tuple[Any, Any]] = []
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and (mod_name.startswith("ui.") or mod_name == "ui") and hasattr(mod, "st"):
            rebound_ui.append((mod, getattr(mod, "st")))
            setattr(mod, "st", fake_st)

    try:
        runpy.run_path(str(PKG_ROOT / "app.py"), run_name="__main__")
        return "completed"
    except StopException:
        return "stopped"
    except RerunException:
        return "rerun"
    finally:
        for mod, orig_st in rebound_ui:
            setattr(mod, "st", orig_st)
        for mod_name, orig in saved_modules.items():
            if orig is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = orig


def test_per_tab_exception_boundary_and_stale_cache_safety() -> None:
    warnings: List[str] = []

    def _broken_tab() -> None:
        raise KeyError("missing_cached_key")

    ok = render_tab_with_boundary("Broken Tab", _broken_tab, warning_fn=warnings.append)
    assert ok is False
    assert len(warnings) == 1
    assert "Broken Tab" in warnings[0]

    def _healthy_tab(val: str) -> None:
        assert val == "ok"

    assert render_tab_with_boundary("Healthy Tab", _healthy_tab, "ok", warning_fn=warnings.append) is True

    def _stop_tab() -> None:
        raise StopException()

    with pytest.raises(StopException):
        render_tab_with_boundary("Stop Tab", _stop_tab, warning_fn=warnings.append)

    def _rerun_tab() -> None:
        raise RerunException()

    with pytest.raises(RerunException):
        render_tab_with_boundary("Rerun Tab", _rerun_tab, warning_fn=warnings.append)

    app_src = (PKG_ROOT / "app.py").read_text(encoding="utf-8")
    assert "_SYS_STATUS_SCHEMA_VERSION" in app_src
    assert "_get_safe_sys_status" in app_src
    assert "render_tab_with_boundary" in app_src


def test_app_smoke_unauthenticated_demo_and_all_tabs_sqlite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    test_db = tmp_path / "smoke_sqlite.db"
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("CREATOR_EMAIL", "creator.smoke@edutrack.ai")
    monkeypatch.setattr(db_mod, "DEFAULT_DB_PATH", test_db)
    db_mod._INITIALIZED_SQLITE_PATHS.clear()
    db_mod._WAL_INITIALIZED_SQLITE.clear()

    register_email_learner(
        full_name="Creator Smoke",
        email="creator.smoke@edutrack.ai",
        password="CreatorPass#2026",
        target_goal="Semester Exams",
        db_path=test_db,
    )

    fake_st = _FakeStreamlit()

    # 0. Seed a stale cached `initialize_system` dict missing `db_backend`/`schema_version`
    # and verify `_get_safe_sys_status()` clears cache cleanly without KeyError.
    fake_st.cache_resource._store[("initialize_system", "('2026-12-04-v2',)", "[]")] = {"db_path": str(test_db)}

    # 1. Boot unauthenticated
    outcome = _run_app_once(fake_st)
    assert outcome == "stopped"
    assert not fake_st.errors
    assert fake_st.cache_resource.clear_calls >= 1
    assert fake_st.session_state.get("logged_in_user") is None
    assert any("EduTrack AI" in md for md in fake_st.markdowns)

    # 2. Launch Instant Demo Mode (1-Click)
    fake_st.clicked_keys.add("btn_instant_demo_signin")
    outcome = _run_app_once(fake_st)
    assert outcome == "rerun"
    assert fake_st.session_state.get("logged_in_user") is not None

    # 3. Step through every individual learner tab on SQLite
    for tab_name in (
        "Today's Study Plan",
        "My Subjects & Weak Areas",
        "Smart Timetable & Goals",
        "Practice & Code Lab",
        "Personal AI Study Coach (Gemini)",
    ):
        fake_st.session_state["edu_active_nav_Learner"] = tab_name
        outcome = _run_app_once(fake_st)
        assert outcome == "completed", f"Tab '{tab_name}' ended unexpectedly with '{outcome}'"
        assert not fake_st.errors, f"Tab '{tab_name}' produced errors: {fake_st.errors}"
        assert not any("Unable to load" in w for w in fake_st.warnings), f"Boundary triggered on '{tab_name}': {fake_st.warnings}"
        assert any("Backend: SQLITE" in c for c in fake_st.captions)

    # 4. Non-creator user must NOT see Creator Monitor even if nav state is tampered
    fake_st.session_state["edu_active_nav_Learner"] = "Creator Monitor"
    outcome = _run_app_once(fake_st)
    assert outcome == "completed"
    assert not any("Creator Monitor — Login Activity" in s for s in fake_st.subheaders)

    # 5. Sign out and sign in as Creator to verify Creator Monitor tab
    fake_st.clicked_keys.add("logout_btn_Learner")
    assert _run_app_once(fake_st) == "rerun"
    assert fake_st.session_state.get("logged_in_user") is None

    fake_st.widget_values["signin_email_input"] = "creator.smoke@edutrack.ai"
    fake_st.widget_values["signin_pwd_input"] = "CreatorPass#2026"
    fake_st.clicked_keys.add("submit:Sign in →")
    assert _run_app_once(fake_st) == "rerun"
    assert fake_st.session_state["logged_in_user"]["username"] == "creator.smoke@edutrack.ai"

    fake_st.session_state["edu_active_nav_Learner"] = "Creator Monitor"
    outcome = _run_app_once(fake_st)
    assert outcome == "completed"
    assert not fake_st.errors
    assert any("Creator Monitor" in s for s in fake_st.subheaders)


def test_app_smoke_with_mocked_postgres_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pg_sim_db = tmp_path / "mocked_pg.db"

    @contextmanager
    def _mock_pg_conn(db_path: Any = None):
        conn = sqlite3.connect(str(pg_sim_db), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    monkeypatch.setenv("DATABASE_URL", "postgres://user:secret@db.prod.local:5432/edutrack")
    # Keep DEFAULT_DB_PATH distinct from pg_sim_db so local SQLite simulation uses SQLite DDL
    # while resolve_database_config() for the default target reports backend='postgresql'.
    real_resolve = db_mod.resolve_database_config

    def _mock_resolve(custom_path: Any = None) -> Dict[str, Any]:
        if custom_path is None:
            return real_resolve(custom_path=None)
        return real_resolve(custom_path=pg_sim_db)

    monkeypatch.setattr(db_mod, "resolve_database_config", _mock_resolve)
    monkeypatch.setattr(db_mod, "get_db_path", lambda custom_path=None: pg_sim_db)
    monkeypatch.setattr(db_mod, "get_connection", _mock_pg_conn)
    monkeypatch.setattr(db_mod, "get_database_backend", lambda custom_path=None: "postgresql")
    db_mod._INITIALIZED_SQLITE_PATHS.clear()
    db_mod._WAL_INITIALIZED_SQLITE.clear()
    db_mod._INITIALIZED_PG_URLS.clear()
    db_mod.init_db(pg_sim_db)

    fake_st = _FakeStreamlit()

    # Boot unauthenticated under mocked PostgreSQL config
    assert _run_app_once(fake_st) == "stopped"
    assert not fake_st.errors

    # Launch Demo Mode and step through all workspace tabs
    fake_st.clicked_keys.add("btn_instant_demo_signin")
    assert _run_app_once(fake_st) == "rerun"

    for tab_name in (
        "Today's Study Plan",
        "My Subjects & Weak Areas",
        "Smart Timetable & Goals",
        "Practice & Code Lab",
        "Personal AI Study Coach (Gemini)",
    ):
        fake_st.session_state["edu_active_nav_Learner"] = tab_name
        outcome = _run_app_once(fake_st)
        assert outcome == "completed"
        assert not fake_st.errors
        assert not any("Unable to load" in w for w in fake_st.warnings)
        assert any("Backend: POSTGRESQL" in c for c in fake_st.captions)
