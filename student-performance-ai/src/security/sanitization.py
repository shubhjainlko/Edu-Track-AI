"""
src/security/sanitization.py - Output Escaping, CSV Formula Neutralization & Upload Validation.

Provides defense-in-depth utilities for:
1. Neutralizing spreadsheet formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`) in CSV exports.
2. Validating uploaded CSV files (extension, size limit, UTF-8 decoding, required columns, numeric bounds).
"""

from __future__ import annotations

import html
import io
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import pandas as pd

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> Any:
    """
    Neutralize potential spreadsheet formula injection in string cells by prefixing
    leading `=`, `+`, `-`, `@`, `\\t`, or `\\r` (including after leading spaces) with `'`.
    Numeric values (`int`, `float`) are returned unchanged.
    """
    if not isinstance(value, str):
        return value
    stripped = value.lstrip(" ")
    if value.startswith(_FORMULA_PREFIXES) or stripped.startswith(("=", "+", "-", "@")):
        return f"'{value}"
    return value


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of `df` with all string/object columns and column headers
    neutralized against CSV formula injection.
    """
    if df is None or df.empty:
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()

    safe_df = df.copy()
    safe_df.columns = [sanitize_csv_cell(col) if isinstance(col, str) else col for col in safe_df.columns]
    for col in safe_df.columns:
        if pd.api.types.is_object_dtype(safe_df[col]) or pd.api.types.is_string_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].map(sanitize_csv_cell)
    return safe_df


def validate_uploaded_csv(
    file_name: str,
    raw_bytes: bytes,
    required_columns: Optional[Sequence[str]] = None,
    max_bytes: int = 5 * 1024 * 1024,
    numeric_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> pd.DataFrame:
    """
    Validate an uploaded CSV payload before parsing or ingestion.

    Checks:
      - `.csv` extension
      - Non-empty payload and <= `max_bytes`
      - Valid UTF-8 CSV structure with >= 1 row
      - Presence of `required_columns`
      - Optional `numeric_bounds` (`{col: (min_val, max_val)}`)
    """
    ext = Path(str(file_name or "")).suffix.lower()
    if ext != ".csv":
        raise ValueError(f"Unsupported file extension '{ext or 'none'}'. Only '.csv' files are allowed.")

    if not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Uploaded CSV exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Uploaded CSV must be UTF-8 encoded.") from exc

    df = pd.read_csv(io.StringIO(text))
    if df.empty:
        raise ValueError("Uploaded CSV contains no data rows.")

    if required_columns:
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Uploaded CSV is missing required columns: {missing}")

    if numeric_bounds:
        for col, (lo, hi) in numeric_bounds.items():
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df[col], errors="coerce")
            if vals.isna().any():
                raise ValueError(f"Column '{col}' contains non-numeric or missing values.")
            if ((vals < lo) | (vals > hi)).any():
                raise ValueError(f"Column '{col}' contains values outside allowed range [{lo}, {hi}].")

    return df


def escape_html_text(value: Any) -> str:
    """Safely HTML-escape any dynamic string before rendering in HTML."""
    return html.escape("" if value is None else str(value), quote=True)


def validate_login_inputs(identifier: str, password: str) -> Tuple[str, str]:
    """Validate login form credentials format before authentication."""
    ident = str(identifier or "").strip()
    pwd = str(password or "")
    if len(ident) < 3:
        raise ValueError("Please enter a valid email or username (at least 3 characters).")
    if not pwd:
        raise ValueError("Please enter your password.")
    return ident, pwd


def validate_marks_input(marks_obtained: float, max_marks: float = 100.0) -> Tuple[float, float]:
    """Validate numeric exam marks bounds (`0 <= marks_obtained <= max_marks`, `max_marks > 0`)."""
    try:
        m = float(marks_obtained)
        mx = float(max_marks)
    except (TypeError, ValueError) as exc:
        raise ValueError("Marks and max marks must be valid numbers.") from exc
    if mx <= 0:
        raise ValueError("Maximum marks must be greater than 0.")
    if m < 0 or m > mx:
        raise ValueError(f"Marks obtained ({m}) must be between 0 and {mx}.")
    return m, mx


def validate_attendance_input(attendance_pct: float) -> float:
    """Validate attendance percentage bounds (`0 <= attendance_pct <= 100`)."""
    try:
        att = float(attendance_pct)
    except (TypeError, ValueError) as exc:
        raise ValueError("Attendance percentage must be a valid number.") from exc
    if att < 0 or att > 100:
        raise ValueError(f"Attendance percentage ({att}) must be between 0 and 100.")
    return att
