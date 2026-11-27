"""
test_preprocessing.py - Unit Tests for Edu Track AI Ingestion & Cleaning Pipeline.

Tests:
1. Loading raw data from CSV and SQLite database
2. Whitespace stripping and casing standardization
3. Duplicate detection and dropping
4. Missing value median/mode imputation
5. Boundary clipping for marks and percentages
6. Cleaning summary dictionary logging and attributes
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

# Ensure student-performance-ai package is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.db import init_db, add_student
from src.preprocessing import (
    load_raw_data,
    clean_academic_data,
    safe_divide,
    engineer_features,
    prepare_model_features
)



@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Fixture providing a mock raw DataFrame with dirty data (whitespace, duplicates, NaNs, out-of-bounds)."""
    return pd.DataFrame({
        "student_id": ["STU1001", "STU1002", "STU1002", "STU1003", "STU1004"],
        "name": [" Aarav Sharma ", "Priya Patel", "Priya Patel", "  Rohan Verma", "Kavya Nair"],
        "department": ["computer science", "it", "it", "ELECTronics & communication", "cs"],
        "semester": [3, 3, 3, 4, np.nan],
        "attendance_pct": [85.0, 115.0, 115.0, -10.0, np.nan],  # Out-of-bounds and NaN
        "study_hours_per_week": [12.0, np.nan, np.nan, 20.0, 8.0],  # NaN
        "assignment_avg": [75.0, 80.0, 80.0, 110.0, 60.0],  # 110 out of bounds
        "quiz_avg": [70.0, np.nan, np.nan, 85.0, -5.0],  # NaN and negative
        "subject": ["data structures", "Algorithms", "Algorithms", "Calculus ", "linear algebra"],
        "weak_topic": ["Binary Trees", np.nan, np.nan, "Integration", "None"],
        "historical_score": [72.0, 80.0, 80.0, 65.0, 90.0],
        "final_exam_score": [78.0, 85.0, 85.0, 60.0, np.nan],
        "risk_label": ["Low Risk", "Low Risk", "Low Risk", "Medium Risk", np.nan]
    })


def test_load_raw_data_from_csv():
    """Verify loading dataset from real CSV."""
    df = load_raw_data(csv_path="dataset/students.csv")
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 250
    assert "student_id" in df.columns
    assert "attendance_pct" in df.columns


def test_load_raw_data_from_db(tmp_path: Path):
    """Verify loading student records from SQLite database."""
    test_db = tmp_path / "test_load.db"
    init_db(test_db)
    add_student("STU9001", "Test DB Student", "Computer Science", 1, db_path=test_db)

    df = load_raw_data(db_path=test_db)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert df.iloc[0]["student_id"] == "STU9001"


def test_load_raw_data_file_not_found():
    """Verify FileNotFoundError on non-existent CSV path."""
    with pytest.raises(FileNotFoundError):
        load_raw_data(csv_path="non_existent_folder/missing.csv")


def test_clean_academic_data_pipeline(sample_raw_df: pd.DataFrame):
    """Verify complete cleaning pipeline: whitespace, casing, duplicates, imputation, and clipping."""
    cleaned_df, summary = clean_academic_data(sample_raw_df, return_summary=True)

    # 1. Duplicates: Row 2 was an exact duplicate of Row 1 -> dropped (5 -> 4 rows)
    assert summary["duplicates_dropped"] == 1
    assert len(cleaned_df) == 4

    # 2. Whitespace stripped
    assert cleaned_df.loc[cleaned_df["student_id"] == "STU1001", "name"].iloc[0] == "Aarav Sharma"
    assert cleaned_df.loc[cleaned_df["student_id"] == "STU1003", "name"].iloc[0] == "Rohan Verma"

    # 3. Standardized casing
    depts = set(cleaned_df["department"])
    assert "Computer Science" in depts
    assert "Information Technology" in depts
    assert "Electronics & Communication" in depts

    # 4. Out-of-bounds clipped
    # attendance_pct 115.0 -> clipped to 100.0, -10.0 -> clipped to 0.0
    assert cleaned_df["attendance_pct"].max() <= 100.0
    assert cleaned_df["attendance_pct"].min() >= 0.0

    # assignment_avg 110.0 -> clipped to 100.0
    assert cleaned_df["assignment_avg"].max() <= 100.0

    # quiz_avg -5.0 -> clipped to 0.0
    assert cleaned_df["quiz_avg"].min() >= 0.0

    # 5. Missing values imputed
    assert cleaned_df["study_hours_per_week"].isna().sum() == 0
    assert cleaned_df["quiz_avg"].isna().sum() == 0
    assert cleaned_df["attendance_pct"].isna().sum() == 0

    # Categorical weak_topic missing filled with 'None'
    assert cleaned_df["weak_topic"].isna().sum() == 0
    assert "None" in cleaned_df["weak_topic"].values

    # 6. Summary audit metrics
    assert summary["initial_rows"] == 5
    assert summary["cleaned_rows"] == 4
    assert len(summary["missing_values_imputed"]) > 0
    assert len(summary["values_clipped"]) > 0

    # Also verify df.attrs has the summary attached
    assert "cleaning_summary" in cleaned_df.attrs
    assert cleaned_df.attrs["cleaning_summary"]["duplicates_dropped"] == 1


def test_clean_academic_data_empty_df():
    """Verify safe handling of empty DataFrame."""
    empty_df = pd.DataFrame()
    cleaned = clean_academic_data(empty_df)
    assert cleaned.empty
    assert "cleaning_summary" in cleaned.attrs
    assert cleaned.attrs["cleaning_summary"]["cleaned_rows"] == 0


def test_safe_divide():
    """Verify safe_divide function with normal, zero, NaN, and coerced inputs."""
    s1 = pd.Series([10.0, 20.0, 0.0, 50.0, "15.0", "invalid"])
    s2 = pd.Series([2.0, 0.0, 0.0, np.nan, "3.0", 5.0])

    res = safe_divide(s1, s2, fill_value=0.0)

    assert isinstance(res, pd.Series)
    assert res.dtype == "float64"
    assert list(res.index) == list(s1.index)

    # 10 / 2 = 5.0
    assert res.iloc[0] == 5.0
    # 20 / 0 = 0.0 (safe division fallback)
    assert res.iloc[1] == 0.0
    # 0 / 0 = 0.0
    assert res.iloc[2] == 0.0
    # 50 / NaN = 0.0
    assert res.iloc[3] == 0.0
    # Coerced strings: 15.0 / 3.0 = 5.0
    assert res.iloc[4] == 5.0
    # Invalid string coerced to NaN in numerator: NaN / 5.0 = NaN
    assert np.isnan(res.iloc[5])

    # Custom fill_value
    res_custom = safe_divide(pd.Series([10.0]), pd.Series([0.0]), fill_value=-1.0)
    assert res_custom.iloc[0] == -1.0


def test_engineer_features():
    """Verify pre-exam feature engineering and safe zero-division calculations."""
    df = pd.DataFrame({
        "attendance_pct": [80.0, 0.0, 90.0],
        "study_hours_per_week": [10.0, 5.0, 20.0],
        "assignment_avg": [80.0, 0.0, 95.0],
        "quiz_avg": [70.0, 0.0, 85.0],
        "historical_score": [75.0, 50.0, 80.0]
    })

    feat_df = engineer_features(df)

    # 1. Assessment average: (80 + 70) / 2 = 75.0, (0 + 0) / 2 = 0.0, (95 + 85) / 2 = 90.0
    assert list(feat_df["assessment_average"]) == [75.0, 0.0, 90.0]

    # 2. Attendance score ratio: 80 / 75 = 1.067, 0 / 0 = 0.0 (safe division!), 90 / 90 = 1.0
    assert feat_df["attendance_score_ratio"].iloc[0] == pytest.approx(1.067, abs=1e-3)
    assert feat_df["attendance_score_ratio"].iloc[1] == 0.0
    assert feat_df["attendance_score_ratio"].iloc[2] == 1.0

    # 3. Study effort index: study_hours * (attendance / 100): 10 * 0.8 = 8.0, 5 * 0 = 0.0, 20 * 0.9 = 18.0
    assert list(feat_df["study_effort_index"]) == [8.0, 0.0, 18.0]

    # 4. Academic momentum: assessment_average - historical_score: 75 - 75 = 0.0, 0 - 50 = -50.0, 90 - 80 = 10.0
    assert list(feat_df["academic_momentum"]) == [0.0, -50.0, 10.0]

    # 5. Quiz-Assignment consistency gap: |70 - 80| = 10.0, |0 - 0| = 0.0, |85 - 95| = 10.0
    assert list(feat_df["quiz_assignment_gap"]) == [10.0, 0.0, 10.0]


def test_prepare_model_features_leakage_prevention():
    """Verify zero data leakage: final_exam_score dropped when predicting risk_label."""
    df = pd.DataFrame({
        "student_id": [f"STU{i}" for i in range(1, 21)],
        "name": [f"Student {i}" for i in range(1, 21)],
        "department": ["Computer Science"] * 10 + ["Data Science"] * 10,
        "semester": [3] * 20,
        "attendance_pct": [80.0] * 20,
        "study_hours_per_week": [12.0] * 20,
        "assignment_avg": [70.0] * 20,
        "quiz_avg": [75.0] * 20,
        "historical_score": [72.0] * 20,
        "final_exam_score": [78.0] * 20,  # Post-outcome feature!
        "risk_label": ["Low Risk"] * 10 + ["High Risk"] * 10
    })

    # Prepare features for early warning risk classification
    prep = prepare_model_features(df, target_col="risk_label", test_size=0.2, random_state=42)

    X_train = prep["X_train"]
    X_test = prep["X_test"]
    y_train = prep["y_train"]
    y_test = prep["y_test"]

    # Critical Leakage Guardrails Check
    assert "final_exam_score" not in X_train.columns
    assert "final_exam_score" not in X_test.columns
    assert "risk_label" not in X_train.columns
    assert "risk_label" not in X_test.columns
    assert "student_id" not in X_train.columns
    assert "name" not in X_train.columns

    # Check target
    assert prep["target_col"] == "risk_label"
    assert len(y_train) + len(y_test) == 20


def test_prepare_model_features_group_split():
    """Verify student-level grouped splitting prevents cross-partition student leakage."""
    # 4 students, each having 3 longitudinal assessment records across different subjects (12 total rows)
    student_ids = ["STU1001", "STU1001", "STU1001",
                   "STU1002", "STU1002", "STU1002",
                   "STU1003", "STU1003", "STU1003",
                   "STU1004", "STU1004", "STU1004"]

    df = pd.DataFrame({
        "student_id": student_ids,
        "subject": ["Data Structures", "Algorithms", "Calculus"] * 4,
        "department": ["Computer Science"] * 12,
        "semester": [3] * 12,
        "attendance_pct": [80.0, 85.0, 90.0] * 4,
        "study_hours_per_week": [10.0, 12.0, 14.0] * 4,
        "assignment_avg": [75.0, 78.0, 82.0] * 4,
        "quiz_avg": [70.0, 72.0, 74.0] * 4,
        "historical_score": [72.0, 72.0, 72.0] * 4,
        "final_exam_score": [78.0, 80.0, 85.0] * 4,
        "risk_label": ["Low Risk"] * 6 + ["High Risk"] * 6
    })

    prep = prepare_model_features(
        df,
        target_col="risk_label",
        test_size=0.25,
        random_state=42,
        group_by_student=True
    )

    train_students = set(prep["groups_train"])
    test_students = set(prep["groups_test"])

    # Zero overlap between train and test student IDs!
    assert train_students.intersection(test_students) == set()
    assert len(train_students) == 3
    assert len(test_students) == 1
