"""
src/monitoring.py - Feature/Prediction Drift & Subgroup Fairness Monitoring for Edu Track AI.

Provides diagnostic decision-support monitoring:
- Drift checks: compares current vs. baseline feature distributions (mean/std z-shift)
  and predicted High-Risk rate shifts.
- Fairness checks: evaluates predicted High-Risk rate and override disparity across
  subgroups (`department`, `semester`, `section`, or `cluster_id`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

_DEFAULT_DRIFT_FEATURES = (
    "attendance_pct",
    "study_hours_per_week",
    "assignment_avg",
    "quiz_avg",
    "historical_score",
)


def compute_feature_and_prediction_drift(
    baseline_df: Optional[pd.DataFrame],
    current_df: Optional[pd.DataFrame],
    numeric_cols: Optional[Sequence[str]] = None,
    risk_col: str = "risk_tier",
    z_threshold: float = 0.75,
) -> Dict[str, Any]:
    """
    Compare current feature & prediction distributions against baseline data.
    Flags features whose standardized mean shift |mean_cur - mean_base| / std_base >= z_threshold.
    """
    if baseline_df is None or current_df is None or baseline_df.empty or current_df.empty:
        return {
            "status": "insufficient_data",
            "drifted_features": [],
            "feature_checks": [],
            "prediction_shift": {},
            "alert_message": "Insufficient baseline or current cohort data for drift evaluation.",
        }

    cols = list(numeric_cols) if numeric_cols else [c for c in _DEFAULT_DRIFT_FEATURES if c in baseline_df.columns and c in current_df.columns]
    checks: List[Dict[str, Any]] = []
    drifted: List[str] = []

    for col in cols:
        b_vals = pd.to_numeric(baseline_df[col], errors="coerce").dropna()
        c_vals = pd.to_numeric(current_df[col], errors="coerce").dropna()
        if len(b_vals) < 2 or len(c_vals) < 2:
            continue
        b_mean = float(b_vals.mean())
        c_mean = float(c_vals.mean())
        b_std = max(float(b_vals.std(ddof=0)), 1e-6)
        z_shift = abs(c_mean - b_mean) / b_std
        is_shifted = bool(z_shift >= z_threshold)
        if is_shifted:
            drifted.append(col)
        checks.append(
            {
                "feature": col,
                "baseline_mean": round(b_mean, 2),
                "current_mean": round(c_mean, 2),
                "z_shift": round(z_shift, 3),
                "drifted": is_shifted,
            }
        )

    pred_shift: Dict[str, Any] = {}
    if risk_col in baseline_df.columns and risk_col in current_df.columns:
        b_high = float((baseline_df[risk_col].astype(str) == "High Risk").mean() * 100.0)
        c_high = float((current_df[risk_col].astype(str) == "High Risk").mean() * 100.0)
        gap = round(c_high - b_high, 2)
        pred_shift = {
            "baseline_high_risk_pct": round(b_high, 2),
            "current_high_risk_pct": round(c_high, 2),
            "high_risk_rate_delta_pct": gap,
            "shifted": abs(gap) >= 15.0,
        }

    has_drift = bool(drifted) or bool(pred_shift.get("shifted"))
    status = "drift_detected" if has_drift else "healthy"
    alert_msg = (
        f"Distribution shift detected in {', '.join(drifted) or 'prediction rate'}; consider reviewing recent cohort data or retraining."
        if has_drift
        else "Feature and prediction distributions are within expected baseline ranges."
    )

    return {
        "status": status,
        "drifted_features": drifted,
        "feature_checks": checks,
        "prediction_shift": pred_shift,
        "alert_message": alert_msg,
    }


def compute_fairness_diagnostics(
    df: Optional[pd.DataFrame],
    subgroup_col: str = "department",
    risk_col: str = "risk_tier",
    disparity_threshold_pct: float = 20.0,
) -> Dict[str, Any]:
    """
    Evaluate High-Risk prediction rates across demographic/academic subgroups
    as diagnostic decision-support indicators (never punitive judgments).
    """
    notice = "Diagnostic decision-support indicator only — inspect context before acting on subgroup disparities."
    if df is None or df.empty or subgroup_col not in df.columns or risk_col not in df.columns:
        return {
            "status": "insufficient_data",
            "subgroup_col": subgroup_col,
            "subgroups": [],
            "max_rate_gap_pct": 0.0,
            "notice": notice,
        }

    work = df[[subgroup_col, risk_col]].copy()
    work[subgroup_col] = work[subgroup_col].fillna("Unspecified").astype(str)
    work["is_high"] = work[risk_col].astype(str).str.contains("High", case=False, na=False)

    subgroups: List[Dict[str, Any]] = []
    for grp_name, grp_df in work.groupby(subgroup_col):
        cnt = int(len(grp_df))
        if cnt == 0:
            continue
        high_pct = round(float(grp_df["is_high"].mean() * 100.0), 2)
        subgroups.append(
            {
                "subgroup": str(grp_name),
                "count": cnt,
                "high_risk_pct": high_pct,
            }
        )

    if len(subgroups) < 2:
        return {
            "status": "insufficient_data",
            "subgroup_col": subgroup_col,
            "subgroups": subgroups,
            "max_rate_gap_pct": 0.0,
            "notice": notice,
        }

    rates = [s["high_risk_pct"] for s in subgroups]
    max_gap = round(max(rates) - min(rates), 2)
    status = "disparity_flagged" if max_gap >= disparity_threshold_pct else "balanced"
    return {
        "status": status,
        "subgroup_col": subgroup_col,
        "subgroups": sorted(subgroups, key=lambda x: x["high_risk_pct"], reverse=True),
        "max_rate_gap_pct": max_gap,
        "notice": notice,
    }
