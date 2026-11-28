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
