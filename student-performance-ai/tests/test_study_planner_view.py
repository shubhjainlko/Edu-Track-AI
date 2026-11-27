"""
tests/test_study_planner_view.py - Tests for Personalized Learning & Study Planner UI view.
"""

from pathlib import Path
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock

from ui.study_planner import (
    _load_students_dataframe,
    render_study_planner_view
)


def test_load_students_dataframe_from_csv(tmp_path):
    """Verify students dataframe loading fallback."""
    df = _load_students_dataframe(db_path=tmp_path / "empty.db")
    assert isinstance(df, pd.DataFrame)
    if not df.empty:
        assert "student_id" in df.columns
        assert "attendance_pct" in df.columns


@patch("ui.study_planner.st")
def test_render_study_planner_view_educator_mode(mock_st, tmp_path):
    """Verify render_study_planner_view runs without errors in teacher/admin mode."""
    mock_st.tabs.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock())
    mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
    mock_st.selectbox.return_value = "STU1001 — Kavya Sharma"
    mock_st.number_input.side_effect = [75.0, 85.0]

    render_study_planner_view(db_path=tmp_path / "empty.db", is_student_mode=False)
    assert mock_st.subheader.called
    assert mock_st.markdown.called


@patch("ui.study_planner.st")
def test_render_study_planner_view_student_mode(mock_st, tmp_path):
    """Verify render_study_planner_view runs properly in student persona mode."""
    mock_st.tabs.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock())
    mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
    mock_st.number_input.side_effect = [70.0, 80.0]

    render_study_planner_view(db_path=tmp_path / "empty.db", default_student_id="STU1001", is_student_mode=True)
    assert mock_st.subheader.called
    assert mock_st.markdown.called
