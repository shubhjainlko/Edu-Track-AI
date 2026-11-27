"""
tests/test_analytics_predictions.py - Tests for Analytics & AI Predictions view.
"""

from pathlib import Path
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock

from ui.analytics_predictions import (
    DECISION_SUPPORT_NOTICE,
    _load_analytics_cohort_data,
    render_analytics_and_predictions_view
)


def test_decision_support_notice_content():
    """Verify the decision-support notice contains clear ethical guidelines."""
    assert "Decision-Support Notice" in DECISION_SUPPORT_NOTICE
    assert "must never be used as final automated judgments" in DECISION_SUPPORT_NOTICE
    assert "early-warning decision-support signals" in DECISION_SUPPORT_NOTICE


def test_load_analytics_cohort_data_from_csv(tmp_path):
    """Test loading cohort dataset when database is empty."""
    df = _load_analytics_cohort_data(db_path=tmp_path / "non_existent.db")
    assert isinstance(df, pd.DataFrame)
    if not df.empty:
        assert "attendance_pct" in df.columns
        assert "risk_tier" in df.columns or "risk_label" in df.columns


@patch("ui.analytics_predictions.st")
def test_render_analytics_view_runs_without_exception(mock_st, tmp_path):
    """Verify render_analytics_and_predictions_view runs cleanly with mocked Streamlit calls."""
    mock_st.tabs.return_value = (MagicMock(), MagicMock(), MagicMock())
    mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
    mock_st.radio.return_value = "Interactive (Plotly)"
    mock_st.selectbox.return_value = "STU1001 — Kavya Sharma"
    mock_st.slider.return_value = 75.0
    mock_st.session_state = {}

    render_analytics_and_predictions_view(db_path=tmp_path / "non_existent.db")
    assert mock_st.subheader.called
    assert mock_st.markdown.called
