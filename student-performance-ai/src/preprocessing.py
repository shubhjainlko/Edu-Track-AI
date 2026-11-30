"""
preprocessing.py - Data Ingestion, Cleaning & Preprocessing Pipeline for Edu Track AI.

Provides modular data loading from CSV/SQLite and robust data cleaning:
- Stripping whitespace & casing standardization
- Duplicate removal
- Median imputation for continuous metrics and mode/default for categorical features
- Range clipping for percentages and academic marks
- Summary audit logging in compliance with AGENTS.md guardrails
"""

import io
import os
import sys
import logging
from pathlib import Path
from typing import Optional, Union, Dict, Any, Tuple, List
import numpy as np
import pandas as pd

# Configure module logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(asctime)s - %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

# Project root resolution
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

try:
    from src.db import get_connection, init_db
except ImportError:
    from db import get_connection, init_db


CANONICAL_DEPARTMENTS = {
    "cs": "Computer Science",
    "computer science": "Computer Science",
    "it": "Information Technology",
    "information technology": "Information Technology",
    "ece": "Electronics & Communication",
    "electronics & communication": "Electronics & Communication",
    "ds": "Data Science",
    "data science": "Data Science",
    "mechanical": "Mechanical Engineering",
    "mechanical engineering": "Mechanical Engineering"
}

CONTINUOUS_METRICS = [
    "attendance_pct",
    "study_hours_per_week",
    "assignment_avg",
    "quiz_avg",
    "historical_score",
    "final_exam_score"
]


def load_raw_data(
    csv_path: Optional[Union[str, Path]] = "dataset/students.csv",
    db_path: Optional[Union[str, Path]] = None
) -> pd.DataFrame:
    """
    Load raw student records from a CSV file or SQLite database.

    Args:
        csv_path: Optional path to students.csv dataset. Defaults to 'dataset/students.csv'.
        db_path: Optional path to SQLite database. If provided, queries SQLite directly.

    Returns:
        pd.DataFrame: Raw ingested student records.

    Raises:
        FileNotFoundError: If the designated source file does not exist.
        ValueError: If neither a valid CSV nor database table could be loaded.
    """
    if db_path is not None:
        resolved_db = Path(db_path).expanduser().resolve()
        if not resolved_db.is_file():
            # Try relative to project root
            candidate = _project_root / db_path
            if candidate.is_file():
                resolved_db = candidate
            else:
                raise FileNotFoundError(f"Database file not found at: {db_path} or {candidate}")

        init_db(resolved_db)
        with get_connection(resolved_db) as conn:
            query = "SELECT * FROM students ORDER BY student_id ASC;"
            df = pd.read_sql_query(query, conn)
            logger.info(f"Loaded {len(df)} records from SQLite database: {resolved_db}")
            return df

    # Load from CSV
    resolved_csv = Path(csv_path) if csv_path else Path("dataset/students.csv")
    if not resolved_csv.is_file():
        candidate = _project_root / resolved_csv
        if candidate.is_file():
            resolved_csv = candidate
        else:
            raise FileNotFoundError(f"Raw CSV dataset not found at: {csv_path} or {candidate}")

    df = pd.read_csv(resolved_csv)
    logger.info(f"Loaded {len(df)} records from CSV file: {resolved_csv}")
    return df


def clean_academic_data(
    df: pd.DataFrame,
    return_summary: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, Any]]]:
    """
    Clean and validate academic records:
    1. Strips leading/trailing whitespace across string/object columns.
    2. Standardizes casing for departments and subjects.
    3. Removes exact row duplicates.
    4. Imputes missing continuous metrics with their respective training medians.
    5. Fills missing categorical values (weak_topic defaults to 'None', department to mode).
    6. Clips invalid percentage and test marks to standard domain boundaries [0.0, 100.0].
    7. Emits an audit summary dictionary logged via Python logging.

    Args:
        df: Input raw student records DataFrame.
        return_summary: If True, returns a tuple of (cleaned_df, summary_dict).
                        If False, returns cleaned_df with summary attached at `df.attrs['cleaning_summary']`.

    Returns:
        Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, Any]]]: Cleaned DataFrame
        (and optionally the audit summary dictionary).
    """
    if df.empty:
        empty_summary = {
            "initial_rows": 0,
            "cleaned_rows": 0,
            "duplicates_dropped": 0,
            "missing_values_imputed": {},
            "values_clipped": {}
        }
        logger.warning("clean_academic_data received an empty DataFrame.")
        if return_summary:
            return df.copy(), empty_summary
        df_copy = df.copy()
        df_copy.attrs["cleaning_summary"] = empty_summary
        return df_copy

    df_cleaned = df.copy()
    initial_rows = len(df_cleaned)

    # 1. Strip Whitespace from all string columns and standardize empty strings to NaN
    for col in df_cleaned.select_dtypes(include=["object"]).columns:
        df_cleaned[col] = df_cleaned[col].astype(str).str.strip()
        # Replace string 'nan', 'None', or empty strings with real NaN
        df_cleaned[col] = df_cleaned[col].replace({"nan": np.nan, "None": np.nan, "": np.nan}).infer_objects(copy=False)

    # 2. Standardize Department & Subject casing
    if "department" in df_cleaned.columns:
        df_cleaned["department"] = df_cleaned["department"].apply(
            lambda x: CANONICAL_DEPARTMENTS.get(str(x).lower(), str(x).title()) if pd.notna(x) else "General Studies"
        )

    if "subject" in df_cleaned.columns:
        df_cleaned["subject"] = df_cleaned["subject"].apply(
            lambda x: str(x).title() if pd.notna(x) else "General Curriculum"
        )

    # 3. Drop Exact Duplicates
    df_cleaned = df_cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_dropped = initial_rows - len(df_cleaned)

    # 4. Handle Missing Values (Continuous Metrics -> Median Imputation)
    imputed_counts: Dict[str, int] = {}
    for col in CONTINUOUS_METRICS:
        if col in df_cleaned.columns:
            # Ensure column is numeric
            df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors="coerce")
            missing_count = int(df_cleaned[col].isna().sum())
            if missing_count > 0:
                # If entire column is NaN, fillna with 0.0 directly to avoid RuntimeWarning from nanmean/median
                if df_cleaned[col].dropna().empty:
                    median_val = 0.0
                else:
                    median_val = float(df_cleaned[col].median(skipna=True))
                if np.isnan(median_val):
                    median_val = 0.0
                df_cleaned[col] = df_cleaned[col].fillna(round(median_val, 1))
                imputed_counts[col] = missing_count

    # Semester Imputation (Discrete)
    if "semester" in df_cleaned.columns:
        df_cleaned["semester"] = pd.to_numeric(df_cleaned["semester"], errors="coerce")
        missing_sem = int(df_cleaned["semester"].isna().sum())
        if missing_sem > 0:
            mode_sem = df_cleaned["semester"].mode(dropna=True)
            fill_sem = int(mode_sem[0]) if not mode_sem.empty else 1
            df_cleaned["semester"] = df_cleaned["semester"].fillna(fill_sem).astype(int)
            imputed_counts["semester"] = missing_sem
        else:
            df_cleaned["semester"] = df_cleaned["semester"].astype(int)

    # 5. Handle Missing Categorical Columns
    if "weak_topic" in df_cleaned.columns:
        missing_weak = int(df_cleaned["weak_topic"].isna().sum())
        if missing_weak > 0:
            df_cleaned["weak_topic"] = df_cleaned["weak_topic"].fillna("None")
            imputed_counts["weak_topic"] = missing_weak

    if "risk_label" in df_cleaned.columns:
        missing_risk = int(df_cleaned["risk_label"].isna().sum())
        if missing_risk > 0:
            mode_risk = df_cleaned["risk_label"].mode(dropna=True)
            default_risk = mode_risk[0] if not mode_risk.empty else "Low Risk"
            df_cleaned["risk_label"] = df_cleaned["risk_label"].fillna(default_risk)
            imputed_counts["risk_label"] = missing_risk

    # 6. Clip Values to Valid Numerical Bounds
    clipped_counts: Dict[str, int] = {}
    bounds_map = {
        "attendance_pct": (0.0, 100.0),
        "study_hours_per_week": (0.0, 168.0),
        "assignment_avg": (0.0, 100.0),
        "quiz_avg": (0.0, 100.0),
        "historical_score": (0.0, 100.0),
        "final_exam_score": (0.0, 100.0),
        "semester": (1, 12)
    }

    for col, (lower, upper) in bounds_map.items():
        if col in df_cleaned.columns:
            out_of_bounds = ((df_cleaned[col] < lower) | (df_cleaned[col] > upper)).sum()
            if out_of_bounds > 0:
                df_cleaned[col] = df_cleaned[col].clip(lower=lower, upper=upper)
                clipped_counts[col] = int(out_of_bounds)

    # 7. Compile and Log Audit Summary
    summary = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(df_cleaned),
        "duplicates_dropped": duplicates_dropped,
        "missing_values_imputed": imputed_counts,
        "values_clipped": clipped_counts,
        "columns_processed": list(df_cleaned.columns)
    }

    logger.info(f"Data Cleaning Completed: {len(df_cleaned)} rows remaining, "
                f"{duplicates_dropped} duplicates dropped, "
                f"{sum(imputed_counts.values())} missing values imputed, "
                f"{sum(clipped_counts.values())} values clipped to bounds.")

    df_cleaned.attrs["cleaning_summary"] = summary

    if return_summary:
        return df_cleaned, summary
    return df_cleaned


def safe_divide(
    numerator: pd.Series,
    denominator: pd.Series,
    fill_value: float = 0.0
) -> pd.Series:
    """
    Safely divide two Pandas Series with numeric coercion and zero/NaN handling.

    Args:
        numerator: Dividend series.
        denominator: Divisor series.
        fill_value: Fallback value for zero divisors or missing values (default: 0.0).

    Returns:
        pd.Series: Resulting float64 series preserving the original index.
    """
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where((den.notna()) & (den != 0), num / den, fill_value)
    return pd.Series(result, index=numerator.index, dtype="float64")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate pre-exam academic indicators and predictive behavioral features.
    Computes metrics with zero-division safety using NumPy and Pandas:
    - assessment_average: mean of in-semester coursework (assignment_avg + quiz_avg) / 2
    - attendance_score_ratio: ratio of attendance percentage to assessment average
    - study_effort_index: interaction between weekly study hours and attendance rate
    - academic_momentum: difference between current in-semester assessment average and historical baseline
    - quiz_assignment_gap: absolute variance between quiz and assignment metrics

    Args:
        df: Input DataFrame containing student metrics.

    Returns:
        pd.DataFrame: Augmented DataFrame with new pre-exam engineered features.
    """
    df_feat = df.copy()

    # 1. Assessment Average (mean of continuous coursework)
    if "assignment_avg" in df_feat.columns and "quiz_avg" in df_feat.columns:
        df_feat["assessment_average"] = np.round((df_feat["assignment_avg"] + df_feat["quiz_avg"]) / 2.0, 2)
    elif "assignment_avg" in df_feat.columns:
        df_feat["assessment_average"] = df_feat["assignment_avg"]
    elif "quiz_avg" in df_feat.columns:
        df_feat["assessment_average"] = df_feat["quiz_avg"]
    else:
        df_feat["assessment_average"] = 0.0

    # 2. Attendance Score Ratio (attendance_pct / assessment_average) using safe_divide
    if "attendance_pct" in df_feat.columns:
        df_feat["attendance_score_ratio"] = np.round(
            safe_divide(df_feat["attendance_pct"], df_feat["assessment_average"], fill_value=0.0),
            3
        )

    # 3. Study Effort Index: study_hours_per_week * (attendance_pct / 100.0)
    if "study_hours_per_week" in df_feat.columns and "attendance_pct" in df_feat.columns:
        effort = df_feat["study_hours_per_week"] * (df_feat["attendance_pct"] / 100.0)
        df_feat["study_effort_index"] = np.round(np.nan_to_num(effort, nan=0.0), 2)

    # 4. Academic Momentum: assessment_average - historical_score
    if "historical_score" in df_feat.columns:
        df_feat["academic_momentum"] = np.round(df_feat["assessment_average"] - df_feat["historical_score"], 2)

    # 5. Quiz-Assignment Gap: |quiz_avg - assignment_avg|
    if "quiz_avg" in df_feat.columns and "assignment_avg" in df_feat.columns:
        df_feat["quiz_assignment_gap"] = np.round(np.abs(df_feat["quiz_avg"] - df_feat["assignment_avg"]), 2)

    return df_feat


def prepare_model_features(
    df: pd.DataFrame,
    target_col: str = "risk_label",
    test_size: float = 0.2,
    random_state: int = 42,
    group_by_student: bool = True,
    encode_categoricals: bool = True
) -> Dict[str, Any]:
    """
    Transform and prepare clean, leakage-free feature matrices (X) and targets (y)
    for model training in compliance with AGENTS.md guardrails.

    Data Leakage Prevention:
    - Drops non-predictive identifiers: 'student_id', 'name', 'email', 'id', 'created_at', 'updated_at'
    - Enforces Target Independence:
        * If target_col == 'risk_label': drops 'final_exam_score' and 'risk_label' from features
        * If target_col == 'final_exam_score': drops 'risk_label' and 'final_exam_score' from features
    - Prevents pipeline leakage by fitting categorical encodings strictly on the training partition.
    - Prevents student-level data leakage by grouping by 'student_id' when multiple rows per student exist.

    Args:
        df: Input DataFrame of student records.
        target_col: Target column name ('risk_label' for classification or 'final_exam_score' for regression).
        test_size: Proportion allocated to test partition (default 0.2). If <= 0, returns full X and y.
        random_state: Deterministic random seed (default 42).
        group_by_student: Prevent same student from appearing across train and test partitions.
        encode_categoricals: One-hot encode categorical features strictly on the training split.

    Returns:
        Dict[str, Any]: Dictionary containing train/test partitions, feature names, and target metadata.
    """
    # Ingest and clean if needed
    if "attendance_pct" in df.columns and "attendance_score_ratio" not in df.columns:
        df_processed = clean_academic_data(df)
        df_processed = engineer_features(df_processed)
    else:
        df_processed = df.copy()

    if target_col not in df_processed.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    # 1. Extract Target Variable y
    y = df_processed[target_col].copy()

    # 2. Strict Zero Data Leakage Drop List
    metadata_cols = ["student_id", "name", "email", "id", "created_at", "updated_at"]
    leakage_cols = ["final_exam_score", "risk_label"]

    cols_to_drop = set(metadata_cols + leakage_cols)
    feature_cols = [c for c in df_processed.columns if c not in cols_to_drop]
    X = df_processed[feature_cols].copy()

    student_groups = df_processed["student_id"].copy() if "student_id" in df_processed.columns else None

    # Full dataset return if test_size <= 0
    if test_size <= 0.0:
        if encode_categoricals:
            cat_cols = list(X.select_dtypes(include=["object", "category"]).columns)
            if cat_cols:
                X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float)
        return {
            "X": X,
            "y": y,
            "feature_names": list(X.columns),
            "target_col": target_col,
            "student_groups": student_groups
        }

    # 3. Student-Level / Stratified Splitting (Pure NumPy implementation for high performance & robustness)
    rng = np.random.RandomState(random_state)
    is_multi_record = (student_groups is not None and student_groups.nunique() < len(df_processed))

    if group_by_student and is_multi_record:
        # Prevent records from the same student appearing across both train & test partitions
        unique_students = student_groups.unique()
        rng.shuffle(unique_students)
        n_test_students = max(1, int(round(len(unique_students) * test_size)))
        test_student_set = set(unique_students[:n_test_students])

        test_mask = student_groups.isin(test_student_set).values
        train_mask = ~test_mask

        X_train, X_test = X[train_mask].copy(), X[test_mask].copy()
        y_train, y_test = y[train_mask].copy(), y[test_mask].copy()
        groups_train = student_groups[train_mask].copy()
        groups_test = student_groups[test_mask].copy()
    else:
        # Stratified / Randomized split
        is_classification = (y.dtype == "object" or len(np.unique(y)) < 10)
        n_samples = len(X)
        n_test = max(1, int(round(n_samples * test_size)))

        if is_classification:
            # Deterministic stratified partition per class label
            train_indices = []
            test_indices = []
            for cls_val in np.unique(y):
                cls_idx = np.where(y.values == cls_val)[0]
                rng.shuffle(cls_idx)
                n_cls_test = max(1, int(round(len(cls_idx) * test_size))) if len(cls_idx) > 1 else 0
                test_indices.extend(cls_idx[:n_cls_test])
                train_indices.extend(cls_idx[n_cls_test:])
            train_idx = np.array(train_indices)
            test_idx = np.array(test_indices)
        else:
            all_idx = np.arange(n_samples)
            rng.shuffle(all_idx)
            test_idx = all_idx[:n_test]
            train_idx = all_idx[n_test:]

        X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
        groups_train = student_groups.iloc[train_idx].copy() if student_groups is not None else None
        groups_test = student_groups.iloc[test_idx].copy() if student_groups is not None else None

    # 4. Categorical Encoding (fit strictly on training partition to prevent pipeline leakage)
    if encode_categoricals:
        cat_cols = list(X_train.select_dtypes(include=["object", "category"]).columns)
        if cat_cols:
            X_train = pd.get_dummies(X_train, columns=cat_cols, drop_first=True, dtype=float)
            X_test = pd.get_dummies(X_test, columns=cat_cols, drop_first=True, dtype=float)
            # Align test columns strictly to train columns
            X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

    logger.info(
        f"Model Features Prepared for target '{target_col}': "
        f"Train shape={X_train.shape}, Test shape={X_test.shape}, Features={len(X_train.columns)}"
    )

    return {
        "X_train": X_train.reset_index(drop=True),
        "X_test": X_test.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "feature_names": list(X_train.columns),
        "target_col": target_col,
        "groups_train": groups_train.reset_index(drop=True) if groups_train is not None else None,
        "groups_test": groups_test.reset_index(drop=True) if groups_test is not None else None
    }


# Convenience re-exports from src.eda
try:
    from src.eda import (
        summarize_dataset,
        analyze_by_subject,
        analyze_attendance_impact,
        run_full_eda
    )
except ImportError:
    from eda import (
        summarize_dataset,
        analyze_by_subject,
        analyze_attendance_impact,
        run_full_eda
    )


_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_value(value: Any) -> str:
    """Neutralize CSV formula-injection prefixes (`=`, `+`, `-`, `@`, `\\t`, `\\r`)."""
    if value is None:
        return ""
    text = str(value)
    if text.startswith(_CSV_FORMULA_PREFIXES):
        return f"'{text}"
    return text


def build_cohort_csv_template() -> str:
    """Return a sample Phase 1 cohort CSV import template."""
    return (
        "student_id,full_name,department,semester,section,email,attendance_pct,marks_pct\n"
        "STU301,Riya Nair,CSE,4,Sec-A,riya.nair@bmsit.in,88.5,84.0\n"
    )


def format_sanitized_csv_rows(rows: List[Dict[str, Any]]) -> str:
    """Serialize row dicts into a CSV string with formula-injection neutralization."""
    import csv
    import io

    if not rows:
        return ""
    fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: sanitize_csv_value(row.get(k, "")) for k in fieldnames})
    return buf.getvalue()


def preview_cohort_csv_import(
    csv_payload: Union[bytes, str],
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Validate uploaded cohort CSV columns and rows without mutating the database.
    Returns structured preview with `valid_rows`, `preview_rows` (formula-sanitized),
    `error_rows` (with row-level messages), and `warnings` (in-CSV / DB duplicates).
    """
    import csv
    import io

    if isinstance(csv_payload, (bytes, bytearray)):
        text = bytes(csv_payload).decode("utf-8-sig", errors="replace")
    else:
        text = str(csv_payload or "")

    reader = csv.DictReader(io.StringIO(text.strip()))
    fieldnames = [f.strip() for f in (reader.fieldnames or []) if f]
    has_name_col = "full_name" in fieldnames or "name" in fieldnames
    missing_cols = [c for c in ("student_id", "department", "semester") if c not in fieldnames]
    if not has_name_col:
        missing_cols.append("full_name")

    if missing_cols:
        return {
            "ok": False,
            "error": f"Missing required CSV columns: {', '.join(missing_cols)}",
            "total_rows": 0,
            "valid_rows": [],
            "preview_rows": [],
            "error_rows": [],
            "warnings": [],
        }

    init_db(db_path)
    try:
        from src.db import rows_to_dicts
    except ImportError:
        from db import rows_to_dicts

    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT student_id FROM students;")
        existing_ids = {str(r["student_id"]).strip().upper() for r in rows_to_dicts(cur)}

    seen_in_csv: set[str] = set()
    valid_rows: List[Dict[str, Any]] = []
    preview_rows: List[Dict[str, Any]] = []
    error_rows: List[Dict[str, Any]] = []
    warnings: List[str] = []
    total_rows = 0

    for row_num, raw in enumerate(reader, start=2):
        total_rows += 1
        row = {str(k).strip(): (str(v).strip() if v is not None else "") for k, v in raw.items() if k is not None}
        sid = row.get("student_id", "")
        fname = row.get("full_name", "") or row.get("name", "")
        dept = row.get("department", "")
        section = row.get("section", "") or "Sec-A"
        email = row.get("email", "") or None
        status = row.get("status", "") or "Active"
        errors: List[str] = []

        if not sid:
            errors.append("Blank student_id")
        if not fname:
            errors.append("Blank full_name")
        if not dept:
            errors.append("Blank department")

        try:
            sem = int(row.get("semester", ""))
            if not (1 <= sem <= 12):
                errors.append(f"semester ({sem}) must be between 1 and 12")
        except ValueError:
            sem = 0
            errors.append("Non-numeric semester")

        att_val: Optional[float] = None
        if row.get("attendance_pct", "") != "":
            try:
                att_val = float(row["attendance_pct"])
                if not (0.0 <= att_val <= 100.0):
                    errors.append(f"attendance_pct ({att_val}) must be between 0 and 100")
            except ValueError:
                errors.append("Non-numeric attendance_pct")

        marks_raw = row.get("marks_pct", "") or row.get("final_exam_score", "")
        marks_val: Optional[float] = None
        if marks_raw != "":
            try:
                marks_val = float(marks_raw)
                if not (0.0 <= marks_val <= 100.0):
                    errors.append(f"marks_pct ({marks_val}) must be between 0 and 100")
            except ValueError:
                errors.append("Non-numeric marks_pct")

        sid_upper = sid.upper()
        if sid_upper and sid_upper in seen_in_csv:
            warnings.append(f"Row {row_num}: Duplicate student_id '{sanitize_csv_value(sid)}' in CSV.")
        elif sid_upper and sid_upper in existing_ids:
            warnings.append(f"Row {row_num}: Existing student_id '{sanitize_csv_value(sid)}' in DB (will update).")
        if sid_upper:
            seen_in_csv.add(sid_upper)

        if errors:
            error_rows.append(
                {
                    "row_number": row_num,
                    "student_id": sanitize_csv_value(sid),
                    "full_name": sanitize_csv_value(fname),
                    "department": sanitize_csv_value(dept),
                    "semester": sanitize_csv_value(row.get("semester", "")),
                    "error": "; ".join(errors),
                }
            )
        else:
            record = {
                "student_id": sid,
                "full_name": fname,
                "department": dept,
                "semester": sem,
                "section": section,
                "email": email,
                "status": status,
                "attendance_pct": att_val,
                "marks_pct": marks_val,
            }
            valid_rows.append(record)
            preview_rows.append(
                {
                    "student_id": sanitize_csv_value(sid),
                    "full_name": sanitize_csv_value(fname),
                    "department": sanitize_csv_value(dept),
                    "semester": sem,
                    "section": sanitize_csv_value(section),
                    "email": sanitize_csv_value(email or ""),
                    "attendance_pct": att_val if att_val is not None else "",
                    "marks_pct": marks_val if marks_val is not None else "",
                }
            )

    return {
        "ok": True,
        "error": None,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "preview_rows": preview_rows,
        "error_rows": error_rows,
        "warnings": warnings,
    }


def commit_cohort_csv_import(
    valid_rows: List[Dict[str, Any]],
    actor_username: str = "admin",
    actor_role: str = "Admin",
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """Commit validated cohort rows to PostgreSQL/SQLite and log bulk import in `audit_logs`."""
    if str(actor_role or "").strip() not in ("Admin", "Teacher"):
        raise PermissionError("Only Admin or Teacher/Faculty roles may commit cohort CSV imports.")
    if not valid_rows:
        return 0

    try:
        from src.db import log_audit_event, upsert_student
    except ImportError:
        from db import log_audit_event, upsert_student

    init_db(db_path)
    saved = 0
    for row in valid_rows:
        upsert_student(row, db_path=db_path)
        saved += 1

    log_audit_event(
        actor_username=actor_username,
        actor_role=actor_role,
        action="Batch Cohort CSV Import",
        target=f"{saved} students",
        details=f"Committed {saved} validated student rows via Phase 1 CSV importer",
        db_path=db_path,
    )
    return saved


def validate_upload_dataframe(
    df: Optional[pd.DataFrame],
    required_columns: Optional[List[str]] = None,
    existing_student_ids: Optional[set[str]] = None,
    require_attendance: bool = False,
) -> Dict[str, Any]:
    """
    Validate an uploaded DataFrame for data-quality issues before ingestion:
      1. Impossible marks (negative, marks_obtained > max_marks, or score pct outside 0–100).
      2. Duplicate student_ids (within upload or conflicting with `existing_student_ids`).
      3. Missing/invalid attendance (`attendance_pct` null or outside 0–100).
      4. CSV formula-injection neutralization (`=`, `+`, `-`, `@`, `\\t`, `\\r`).
    """
    if df is None or df.empty:
        return {
            "valid": False,
            "valid_rows": [],
            "errors": [{"row": 0, "issue": "Uploaded dataset is empty."}],
            "duplicate_ids": [],
            "impossible_marks_rows": [],
            "missing_attendance_rows": [],
        }

    req_cols = list(required_columns) if required_columns else ["student_id"]
    if require_attendance and "attendance_pct" not in req_cols:
        req_cols.append("attendance_pct")
    missing_cols = [c for c in req_cols if c not in df.columns]
    if missing_cols:
        return {
            "valid": False,
            "valid_rows": [],
            "errors": [{"row": 0, "issue": f"Missing required column(s): {missing_cols}"}],
            "duplicate_ids": [],
            "impossible_marks_rows": [],
            "missing_attendance_rows": [],
        }

    seen_ids: set[str] = set()
    existing_clean = {str(s).strip().upper() for s in (existing_student_ids or set())}
    duplicate_ids: List[str] = []
    impossible_marks_rows: List[int] = []
    missing_attendance_rows: List[int] = []
    errors: List[Dict[str, Any]] = []
    valid_rows: List[Dict[str, Any]] = []

    pct_cols = ("assignment_avg", "quiz_avg", "historical_score", "final_exam_score")

    for idx, row in df.iterrows():
        row_num = int(idx) + 1 if isinstance(idx, (int, np.integer)) else 1
        row_errors: List[str] = []

        sid = str(row.get("student_id") or "").strip()
        if not sid:
            row_errors.append("Missing student_id.")
        else:
            sid_u = sid.upper()
            if sid_u in seen_ids or sid_u in existing_clean:
                duplicate_ids.append(sid)
                row_errors.append(f"Duplicate student_id '{sid}'.")
            seen_ids.add(sid_u)

        # Check attendance_pct if present or required
        if "attendance_pct" in df.columns:
            att_raw = row.get("attendance_pct")
            if pd.isna(att_raw) or str(att_raw).strip() == "":
                missing_attendance_rows.append(row_num)
                row_errors.append("Missing attendance_pct.")
            else:
                try:
                    att_val = float(att_raw)
                    if att_val < 0 or att_val > 100:
                        missing_attendance_rows.append(row_num)
                        row_errors.append(f"attendance_pct ({att_val}) out of bounds [0, 100].")
                except (TypeError, ValueError):
                    missing_attendance_rows.append(row_num)
                    row_errors.append("Non-numeric attendance_pct.")

        # Check marks_obtained / max_marks if present
        if "marks_obtained" in df.columns:
            m_raw = row.get("marks_obtained")
            mx_raw = row.get("max_marks", 100.0)
            try:
                m_val = float(m_raw)
                mx_val = float(mx_raw) if not pd.isna(mx_raw) else 100.0
                if mx_val <= 0 or m_val < 0 or m_val > mx_val:
                    impossible_marks_rows.append(row_num)
                    row_errors.append(f"Impossible marks: {m_val}/{mx_val}.")
            except (TypeError, ValueError):
                impossible_marks_rows.append(row_num)
                row_errors.append("Non-numeric marks_obtained/max_marks.")

        for pcol in pct_cols:
            if pcol in df.columns and not pd.isna(row.get(pcol)):
                try:
                    pval = float(row.get(pcol))
                    if pval < 0 or pval > 100:
                        impossible_marks_rows.append(row_num)
                        row_errors.append(f"{pcol} ({pval}) outside [0, 100].")
                except (TypeError, ValueError):
                    impossible_marks_rows.append(row_num)
                    row_errors.append(f"Non-numeric {pcol}.")

        if row_errors:
            errors.append({"row": row_num, "student_id": sid, "issue": " ".join(row_errors)})
        else:
            sanitized = {
                str(k): (sanitize_csv_value(v) if isinstance(v, str) else v)
                for k, v in row.to_dict().items()
            }
            valid_rows.append(sanitized)

    return {
        "valid": len(errors) == 0,
        "valid_rows": valid_rows,
        "errors": errors,
        "duplicate_ids": sorted(set(duplicate_ids)),
        "impossible_marks_rows": sorted(set(impossible_marks_rows)),
        "missing_attendance_rows": sorted(set(missing_attendance_rows)),
    }


def preview_tabular_upload(
    file_name: str,
    raw_bytes: bytes,
    required_columns: Optional[List[str]] = None,
    existing_student_ids: Optional[set[str]] = None,
    require_attendance: bool = False,
) -> Dict[str, Any]:
    """
    Parse and validate a `.csv` or `.xlsx` upload before database commit.
    """
    ext = Path(str(file_name or "")).suffix.lower()
    if ext not in (".csv", ".xlsx"):
        return {
            "valid": False,
            "valid_rows": [],
            "errors": [{"row": 0, "issue": f"Unsupported file extension '{ext or 'none'}'. Use .csv or .xlsx."}],
            "duplicate_ids": [],
            "impossible_marks_rows": [],
            "missing_attendance_rows": [],
        }
    if not raw_bytes:
        return {
            "valid": False,
            "valid_rows": [],
            "errors": [{"row": 0, "issue": "Uploaded file is empty."}],
            "duplicate_ids": [],
            "impossible_marks_rows": [],
            "missing_attendance_rows": [],
        }

    try:
        if ext == ".csv":
            df = pd.read_csv(io.BytesIO(raw_bytes))
        else:
            df = pd.read_excel(io.BytesIO(raw_bytes))
    except Exception as exc:
        return {
            "valid": False,
            "valid_rows": [],
            "errors": [{"row": 0, "issue": f"Could not parse {ext} file ({type(exc).__name__})."}],
            "duplicate_ids": [],
            "impossible_marks_rows": [],
            "missing_attendance_rows": [],
        }

    return validate_upload_dataframe(
        df,
        required_columns=required_columns,
        existing_student_ids=existing_student_ids,
        require_attendance=require_attendance,
    )


def export_sanitized_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export a DataFrame to UTF-8 CSV bytes with formula-injection neutralization."""
    if df is None or df.empty:
        return b""
    safe_df = df.copy()
    for col in safe_df.columns:
        if pd.api.types.is_object_dtype(safe_df[col]) or pd.api.types.is_string_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].map(lambda v: sanitize_csv_value(v) if isinstance(v, str) else v)
    return safe_df.to_csv(index=False).encode("utf-8")


def export_sanitized_excel_bytes(df: pd.DataFrame) -> bytes:
    """Export a DataFrame to `.xlsx` bytes with formula-injection neutralization."""
    if df is None or df.empty:
        return b""
    safe_df = df.copy()
    for col in safe_df.columns:
        if pd.api.types.is_object_dtype(safe_df[col]) or pd.api.types.is_string_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].map(lambda v: sanitize_csv_value(v) if isinstance(v, str) else v)
    buf = io.BytesIO()
    safe_df.to_excel(buf, index=False)
    return buf.getvalue()

