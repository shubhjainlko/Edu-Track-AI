"""
tests/test_app_integration.py - Integration checks for Edu Track AI.

Validates that app.py and associated UI modules import cleanly, run without runtime syntax
or execution crashes, and provide expected page components.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock

# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def test_ui_modules_import_cleanly():
    """Verify all UI tab/page modules import without circular dependencies or missing attributes."""
    from ui.student_management import render_student_management_tab
    from ui.academic_attendance import render_academic_attendance_tab
    from ui.analytics_predictions import render_analytics_and_predictions_view
    from ui.study_planner import render_study_planner_view
    from ui.reports_view import render_reports_and_export_view
    from ui.faculty_workspace import render_faculty_workspace_view

    assert callable(render_student_management_tab)
    assert callable(render_academic_attendance_tab)
    assert callable(render_analytics_and_predictions_view)
    assert callable(render_study_planner_view)
    assert callable(render_reports_and_export_view)
    assert callable(render_faculty_workspace_view)


def test_reports_view_caching_and_helpers(tmp_path):
    """Test cached report helpers in ui.reports_view."""
    from ui.reports_view import (
        get_cached_student_report,
        get_cached_class_report,
        get_cached_semester_report
    )

    # Class report for Computer Science Sem 1
    class_rep = get_cached_class_report("Computer Science", 1)
    assert isinstance(class_rep, dict)
    assert "class_average_marks_pct" in class_rep

    # Semester roll-up report for Semester 1
    sem_rep = get_cached_semester_report(1)
    assert isinstance(sem_rep, dict)
    assert "departments_summary" in sem_rep


@patch("ui.reports_view.st")
def test_render_reports_and_export_view_mocked(mock_st, tmp_path):
    """Verify render_reports_and_export_view runs smoothly under mocked Streamlit."""
    from ui.reports_view import render_reports_and_export_view

    mock_st.tabs.return_value = (MagicMock(), MagicMock(), MagicMock())
    mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
    mock_st.selectbox.return_value = "STU1001 — Kavya Sharma"

    render_reports_and_export_view(db_path=tmp_path / "empty.db")
    assert mock_st.subheader.called
    assert mock_st.markdown.called


def test_app_py_syntax_and_structure():
    """Verify app.py source code parses as valid Python AST and contains expected page routes."""
    import ast

    app_path = _project_root / "app.py"
    assert app_path.exists(), "app.py does not exist"

    code = app_path.read_text(encoding="utf-8")
    tree = ast.parse(code, filename="app.py")
    assert isinstance(tree, ast.Module)

    # Check for expected Personal Study Planning Agent routes
    assert "Today's Study Plan" in code
    assert "My Subjects & Weak Areas" in code
    assert "Smart Timetable & Goals" in code
    assert "Practice & Code Lab" in code
    assert "Personal AI Study Coach (Gemini)" in code
    assert "render_email_login_page" in code
    assert "inject_custom_css" in code


def test_styles_module_xss_escaping():
    """Verify ui.styles escapes dynamic HTML inputs safely."""
    from ui.styles import render_risk_badge, render_hero_banner

    badge = render_risk_badge('<script>alert("xss")</script> High Risk')
    assert "<script>" not in badge
    assert "&lt;script&gt;" in badge
    assert "risk-high" in badge

    with patch("ui.styles.st") as mock_st:
        render_hero_banner(
            title="Edu Track AI",
            subtitle="Test",
            role="Admin",
            user_name='<script>alert("x")</script>',
            student_count=10,
            models_loaded=3,
            models_total=3,
            dataset_ready=True,
            db_ready=True,
        )
        rendered_html = mock_st.markdown.call_args[0][0]
        assert "<script>" not in rendered_html
        assert "&lt;script&gt;" in rendered_html
