"""Tests for Student What-If simulator, student scoping, HTML escaping, and CSV formula sanitization."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.recommendations import simulate_student_what_if
from src.reports import build_escaped_html_summary_report, build_sanitized_summary_csv
from src.security.rbac import PermissionDeniedError, require_student_access


def test_simulate_student_what_if_bounds_and_estimates() -> None:
    """What-If simulator clamps out-of-range inputs to [0, 100] and computes decision-support estimates."""
    stu = {
        "student_id": "STU216",
        "attendance_pct": 62.0,
        "assignment_avg": 48.0,
        "historical_score": 47.0,
        "final_exam_score": 48.0,
    }

    # Upper bound clamping
    high_res = simulate_student_what_if(stu, target_attendance_pct=150.0, target_assessment_pct=120.0)
    assert high_res["target_attendance_pct"] == 100.0
    assert high_res["target_assessment_pct"] == 100.0
    assert 0.0 <= high_res["estimated_score_pct"] <= 100.0
    assert high_res["is_decision_support_estimate"] is True
    assert high_res["score_delta"] > 0.0

    # Lower bound clamping
    low_res = simulate_student_what_if(stu, target_attendance_pct=-25.0, target_assessment_pct=-10.0)
    assert low_res["target_attendance_pct"] == 0.0
    assert low_res["target_assessment_pct"] == 0.0
    assert 0.0 <= low_res["estimated_score_pct"] <= 100.0
    assert low_res["estimated_risk_tier"] == "High Risk"


def test_student_what_if_scoping_blocks_cross_student_access() -> None:
    """Student role must remain strictly locked to their own student_id."""
    stu_actor = {"username": "ishaan.verma@edutrack.local", "role": "Student", "student_id": "STU216"}
    require_student_access(stu_actor, "STU216")
    with pytest.raises(PermissionDeniedError):
        require_student_access(stu_actor, "STU201")


def test_summary_report_html_escaping_and_csv_formula_sanitization() -> None:
    """Summary report helpers escape HTML XSS payloads and neutralize CSV formula prefixes."""
    rows = [
        {
            "student_id": "STU999",
            "full_name": "<script>alert('xss')</script>",
            "formula_eq": "=CMD|' /C calc'!A0",
            "formula_plus": "+SUM(1,2)",
            "formula_minus": "-1+1",
            "formula_at": "@SUM(A1:A2)",
            "formula_tab": "\t=1+1",
            "formula_cr": "\r=1+1",
            "score": 88.5,
        }
    ]

    html_out = build_escaped_html_summary_report(
        title='<img src=x onerror="alert(1)">',
        subtitle="<script>bad()</script>",
        rows=rows,
    )
    assert "<script>" not in html_out
    assert "onerror=\"alert(1)\"" not in html_out
    assert "&lt;script&gt;" in html_out

    csv_bytes = build_sanitized_summary_csv(rows)
    csv_text = csv_bytes.decode("utf-8")
    assert "'=CMD" in csv_text
    assert "'+SUM" in csv_text
    assert "'-1+1" in csv_text
    assert "'@SUM" in csv_text
    assert "'\t=1+1" in csv_text
    assert "'\r=1+1" in csv_text


def test_sqlalchemy_dual_dialect_and_postgres_url_translation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sqlalchemy")
    """Verify SQLAlchemy engine fallback to SQLite, postgres:// URL normalization, and SQL translation."""
    from src.db import _translate_sql_for_sa, get_sqlalchemy_engine, resolve_database_config

    monkeypatch.delenv("DATABASE_URL", raising=False)
    sqlite_file = tmp_path / "sa_local.db"
    cfg_local = resolve_database_config(custom_path=sqlite_file)
    assert cfg_local["backend"] == "sqlite"
    engine = get_sqlalchemy_engine(custom_path=sqlite_file)
    assert str(engine.url).startswith("sqlite:///")

    monkeypatch.setenv("DATABASE_URL", "postgres://user:secret@db.prod.local:5432/edutrack")
    cfg_pg = resolve_database_config()
    assert cfg_pg["backend"] == "postgresql"
    assert cfg_pg["sqlalchemy_url"].startswith("postgresql+psycopg2://")
    assert "secret" not in cfg_pg["masked_url"]

    sql_out, bound = _translate_sql_for_sa(
        "INSERT OR IGNORE INTO users (username, role) VALUES (?, ?)",
        ("alice", "Teacher"),
        dialect="postgresql",
    )
    assert sql_out.startswith("INSERT INTO users")
    assert sql_out.endswith("ON CONFLICT DO NOTHING")
    assert bound == {"p_0": "alice", "p_1": "Teacher"}

    app_src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    assert "System Health & Security" in app_src
    assert "Connected to PostgreSQL (Production)" in app_src
    assert "Connected to SQLite (Local Storage)" in app_src


def test_cross_dialect_row_to_dict_and_cursor_compat(tmp_path: Path) -> None:
    pytest.importorskip("sqlalchemy")
    """Verify row_to_dict, rows_to_dicts, _CompatRow, _SQLAlchemyCompatCursor, and COALESCE translation."""
    import sqlite3
    from sqlalchemy import create_engine
    from src.db import (
        _CompatRow,
        _SQLAlchemyCompatConnection,
        _translate_sql_for_sa,
        row_to_dict,
        rows_to_dicts,
    )

    # 1. Plain dict passthrough
    assert row_to_dict({"student_id": "STU01", "semester": 4}) == {"student_id": "STU01", "semester": 4}

    # 2. _CompatRow supports indexing, key lookup, _mapping, and dict()
    compat_row = _CompatRow(["student_id", "full_name"], ("STU01", "Aarav Sharma"))
    assert compat_row["student_id"] == "STU01"
    assert compat_row[1] == "Aarav Sharma"
    assert dict(compat_row._mapping) == {"student_id": "STU01", "full_name": "Aarav Sharma"}
    assert row_to_dict(compat_row) == {"student_id": "STU01", "full_name": "Aarav Sharma"}

    # 3. Mock SQLAlchemy Row with ._mapping
    class _FakeSARow:
        _mapping = {"id": 7, "username": "alice"}

    assert row_to_dict(_FakeSARow()) == {"id": 7, "username": "alice"}

    # 4. Raw DB-API tuple rows with cursor.description
    class _FakeTupleCursor:
        description = [("id", None, None, None, None, None, None), ("code", None, None, None, None, None, None)]

        def fetchall(self):
            return [(1, "CS101"), (2, "MA102")]

    assert rows_to_dicts(_FakeTupleCursor()) == [{"id": 1, "code": "CS101"}, {"id": 2, "code": "MA102"}]

    # 5. sqlite3.Row conversion
    lite_conn = sqlite3.connect(":memory:")
    lite_conn.row_factory = sqlite3.Row
    cur = lite_conn.cursor()
    cur.execute("SELECT 42 AS num, 'ok' AS status")
    assert rows_to_dicts(cur) == [{"num": 42, "status": "ok"}]
    lite_conn.close()

    # 6. Stateful _SQLAlchemyCompatCursor execute / fetchone / fetchall / lastrowid
    db_file = tmp_path / "compat_cursor.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}", future=True)
    with engine.begin() as sa_conn:
        compat_conn = _SQLAlchemyCompatConnection(sa_conn, dialect="sqlite")
        c = compat_conn.cursor()
        c.execute("CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL)")
        c.execute("INSERT INTO items (name) VALUES (?)", ("alpha",))
        assert c.lastrowid == 1
        c.execute("INSERT INTO items (name) VALUES (?)", ("beta",))
        assert c.lastrowid == 2
        c.execute("SELECT id, name FROM items ORDER BY id ASC")
        one = row_to_dict(c.fetchone(), c)
        assert one == {"id": 1, "name": "alpha"}
        # PEP 249 cursor consumption: fetchall() yields remaining unconsumed rows
        rest = rows_to_dicts(c)
        assert rest == [{"id": 2, "name": "beta"}]
        c.execute("SELECT id, name FROM items ORDER BY id ASC")
        assert rows_to_dicts(c) == [{"id": 1, "name": "alpha"}, {"id": 2, "name": "beta"}]

        # Batch executemany with both tuple sequences and dict mappings
        c.executemany("INSERT INTO items (name) VALUES (?)", [("gamma",), ("delta",)])
        c.executemany("INSERT INTO items (name) VALUES (:name)", [{"name": "epsilon"}])
        c.execute("SELECT id, name FROM items ORDER BY id ASC")
        assert len(c.fetchmany(2)) == 2
        assert len(rows_to_dicts(c)) == 3

        compat_conn.commit()
    engine.dispose()

    # 7. PostgreSQL COALESCE(..., CURRENT_DATE) + literal '?' preservation + RETURNING id translation
    pg_sql, pg_bound = _translate_sql_for_sa(
        "INSERT INTO academic_records (student_id, topic, recorded_date) VALUES (?, 'Why?', COALESCE(?, CURRENT_DATE));",
        ("STU01", None),
        dialect="postgresql",
        add_returning_id=True,
    )
    assert "'Why?'" in pg_sql
    assert "CAST(:p_1 AS TEXT)" in pg_sql
    assert "CAST(CURRENT_DATE AS TEXT)" in pg_sql
    assert pg_sql.endswith("RETURNING id")
    assert pg_bound == {"p_0": "STU01", "p_1": None}


def test_rows_to_dicts_sa_results_connections_and_integrity_errors(tmp_path: Path) -> None:
    pytest.importorskip("sqlalchemy")
    """Verify rows_to_dicts on SQLAlchemy Result/RowMapping/connections and PG/SQLite unique errors."""
    import sqlite3
    from sqlalchemy import create_engine, text
    from sqlalchemy.exc import IntegrityError as SAIntegrityError
    from src.db import (
        DB_INTEGRITY_ERRORS,
        _CompatRow,
        _SQLAlchemyCompatConnection,
        is_unique_constraint_error,
        rows_to_dicts,
    )

    db_file = tmp_path / "sa_results.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}", future=True)
    with engine.begin() as sa_conn:
        sa_conn.execute(text("CREATE TABLE t (id INTEGER PRIMARY KEY, label TEXT)"))
        sa_conn.execute(text("INSERT INTO t (label) VALUES ('x'), ('y')"))

        # SQLAlchemy CursorResult directly (uses .mappings().all())
        res1 = sa_conn.execute(text("SELECT id, label FROM t ORDER BY id"))
        assert rows_to_dicts(res1) == [{"id": 1, "label": "x"}, {"id": 2, "label": "y"}]

        # SQLAlchemy MappingResult directly
        res2 = sa_conn.execute(text("SELECT id, label FROM t ORDER BY id")).mappings()
        assert rows_to_dicts(res2) == [{"id": 1, "label": "x"}, {"id": 2, "label": "y"}]

        # List of SQLAlchemy Row objects and RowMapping objects
        raw_rows = sa_conn.execute(text("SELECT id, label FROM t ORDER BY id")).fetchall()
        assert rows_to_dicts(raw_rows) == [{"id": 1, "label": "x"}, {"id": 2, "label": "y"}]
        mapped_rows = sa_conn.execute(text("SELECT id, label FROM t ORDER BY id")).mappings().all()
        assert rows_to_dicts(mapped_rows) == [{"id": 1, "label": "x"}, {"id": 2, "label": "y"}]
        assert _CompatRow(["a", "b"], (1, 2)) and list(_CompatRow(["a", "b"], (1, 2))) == [1, 2]

        # Passing a connection raises clear TypeError instead of crashing on conn.fetchall()
        with pytest.raises(TypeError, match="database connection"):
            rows_to_dicts(_SQLAlchemyCompatConnection(sa_conn, dialect="postgresql"))
        with pytest.raises(TypeError, match="database connection"):
            rows_to_dicts(sa_conn)
    engine.dispose()

    lite_conn = sqlite3.connect(":memory:")
    with pytest.raises(TypeError, match="database connection"):
        rows_to_dicts(lite_conn)
    lite_conn.close()

    # Cross-dialect IntegrityError tuple & unique-constraint text matcher
    pg_err = SAIntegrityError("INSERT ...", {}, Exception('duplicate key value violates unique constraint "students_student_id_key"'))
    assert isinstance(pg_err, DB_INTEGRITY_ERRORS)
    assert is_unique_constraint_error(pg_err) is True
    sqlite_err = sqlite3.IntegrityError("UNIQUE constraint failed: subjects.subject_code")
    assert isinstance(sqlite_err, DB_INTEGRITY_ERRORS)
    assert is_unique_constraint_error(sqlite_err) is True
