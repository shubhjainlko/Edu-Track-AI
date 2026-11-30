"""
eda.py - Exploratory Data Analysis (EDA) Engine for Edu Track AI.

Provides modular, robust diagnostics and exploratory analytics on student & academic data:
1. summarize_dataset: Dataset shape, column missingness, numeric statistical profiles,
   and classification class balance (e.g. risk_label).
2. analyze_by_subject: Cross-subject academic comparisons, score averages, pass/risk rates,
   and identified weak topic clustering.
3. analyze_attendance_impact: Performance stratifications across attendance bands
   (<65%, 65-75%, 75-85%, >85%) and Pearson correlation coefficients.
4. run_full_eda: Comprehensive execution roll-up combining all modular analyses.

All functions return structured Pandas DataFrames alongside curated, human-readable takeaway strings.
"""

import sys
import logging
from pathlib import Path
from typing import Optional, Union, Dict, Any, List, Tuple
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


def summarize_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate an exploratory health check and statistical summary of the student dataset.

    Computes:
    - Shape (row and column counts)
    - Missing value audit (count and percentage per feature)
    - Statistical distribution of all continuous numeric metrics
    - Target class balance for 'risk_label' (if present)
    - Key takeaway strings for diagnostic interpretation

    Args:
        df: Input student DataFrame (raw or cleaned).

    Returns:
        Dict[str, Any]: Structured dictionary with:
            - 'shape': Tuple[int, int]
            - 'num_rows': int
            - 'num_columns': int
            - 'missing_counts': pd.DataFrame with ['column', 'missing_count', 'missing_pct', 'dtype']
            - 'numeric_distributions': pd.DataFrame with statistical summary (mean, std, min, quartiles, max)
            - 'class_balance': Optional[pd.DataFrame] with distribution of risk_label
            - 'takeaways': List[str] containing key observations
            - 'summary_text': Formatted summary string
    """
    if df is None:
        raise ValueError("Input DataFrame cannot be None.")

    num_rows, num_cols = df.shape
    takeaways: List[str] = []

    # 1. Missingness Audit
    missing_series = df.isnull().sum()
    missing_pct_series = (missing_series / max(1, num_rows)) * 100.0
    missing_df = pd.DataFrame({
        "column": df.columns,
        "missing_count": missing_series.values,
        "missing_pct": missing_pct_series.round(2).values,
        "dtype": [str(t) for t in df.dtypes.values]
    })
    total_missing = int(missing_series.sum())

    if num_rows == 0:
        takeaways.append("Dataset is empty (0 rows).")
        return {
            "shape": (0, num_cols),
            "num_rows": 0,
            "num_columns": num_cols,
            "missing_counts": missing_df,
            "numeric_distributions": pd.DataFrame(),
            "class_balance": None,
            "takeaways": takeaways,
            "summary_text": "Dataset is empty (0 rows)."
        }

    takeaways.append(f"Dataset contains {num_rows} records and {num_cols} attributes.")
    if total_missing == 0:
        takeaways.append("Zero missing values detected across all columns.")
    else:
        cols_with_missing = missing_df[missing_df["missing_count"] > 0]
        missing_names = ", ".join(cols_with_missing["column"].tolist())
        takeaways.append(f"{total_missing} missing values observed across {len(cols_with_missing)} column(s): {missing_names}.")

    # 2. Numeric Distributions
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        numeric_desc = df[numeric_cols].describe().T
        # Add median if not present in standard describe
        if "50%" in numeric_desc.columns:
            numeric_desc = numeric_desc.rename(columns={"50%": "median", "25%": "q25", "75%": "q75"})
        numeric_distributions = numeric_desc.round(2)
        
        # Add key takeaways for primary metrics
        if "attendance_pct" in df.columns:
            att_mean = round(float(df["attendance_pct"].mean()), 1)
            att_min = round(float(df["attendance_pct"].min()), 1)
            takeaways.append(f"Cohort attendance averages {att_mean}% (minimum observed: {att_min}%).")
        if "final_exam_score" in df.columns:
            score_mean = round(float(df["final_exam_score"].mean()), 1)
            score_med = round(float(df["final_exam_score"].median()), 1)
            takeaways.append(f"Final exam scores average {score_mean} (median: {score_med}).")
        elif "assignment_avg" in df.columns:
            assign_mean = round(float(df["assignment_avg"].mean()), 1)
            takeaways.append(f"Continuous assessment averages {assign_mean}%.")
    else:
        numeric_distributions = pd.DataFrame()
        takeaways.append("No continuous numeric features found in dataset.")

    # 3. Class Balance (risk_label)
    class_balance_df: Optional[pd.DataFrame] = None
    target_col = "risk_label" if "risk_label" in df.columns else None

    if target_col is not None:
        counts = df[target_col].value_counts(dropna=False)
        pcts = (counts / num_rows) * 100.0
        class_balance_df = pd.DataFrame({
            "risk_label": counts.index.astype(str),
            "count": counts.values,
            "percentage": pcts.round(2).values
        })
        
        # Interpret class proportions
        high_risk_row = class_balance_df[class_balance_df["risk_label"].str.lower().str.contains("high")]
        high_risk_pct = float(high_risk_row["percentage"].iloc[0]) if not high_risk_row.empty else 0.0
        takeaways.append(f"Target '{target_col}' distribution: {high_risk_pct:.1f}% identified as High Risk.")
    else:
        takeaways.append("No 'risk_label' target column found for classification balance analysis.")

    summary_text = "\n".join(f"- {t}" for t in takeaways)

    return {
        "shape": (num_rows, num_cols),
        "num_rows": num_rows,
        "num_columns": num_cols,
        "missing_counts": missing_df,
        "numeric_distributions": numeric_distributions,
        "class_balance": class_balance_df,
        "takeaways": takeaways,
        "summary_text": summary_text
    }


def analyze_by_subject(
    df: pd.DataFrame,
    passing_score: float = 40.0
) -> Dict[str, Any]:
    """
    Perform exploratory grouping and performance comparison by subject.

    Calculates:
    - Number of enrolled/evaluated students per subject
    - Average score metrics (assignment, quiz, final exam, composite)
    - Multi-tier risk proportions (High / Medium / Low Risk)
    - Pass rate percentage (based on passing_score threshold)
    - Identified weak topic clustering per subject

    Args:
        df: Input student DataFrame.
        passing_score: Minimum benchmark score required to pass (default: 40.0).

    Returns:
        Dict[str, Any]: Structured dictionary with:
            - 'subject_summary': pd.DataFrame indexed or keyed by subject
            - 'strongest_subject': str
            - 'weakest_subject': str
            - 'highest_risk_subject': str
            - 'takeaways': List[str]
            - 'summary_text': Formatted summary string
    """
    if df is None:
        raise ValueError("Input DataFrame cannot be None.")

    subject_col = None
    for cand in ["subject", "subject_name", "subject_code"]:
        if cand in df.columns:
            subject_col = cand
            break

    takeaways: List[str] = []

    if df.empty or subject_col is None:
        msg = "No subject column found in dataset." if subject_col is None else "Dataset is empty."
        takeaways.append(msg)
        return {
            "subject_summary": pd.DataFrame(),
            "strongest_subject": "",
            "weakest_subject": "",
            "highest_risk_subject": "",
            "takeaways": takeaways,
            "summary_text": msg
        }

    # Prepare calculation columns
    calc_df = df.copy()

    # Determine composite or available score for ranking
    if "final_exam_score" in calc_df.columns:
        score_eval_col = "final_exam_score"
    elif "assessment_average" in calc_df.columns:
        score_eval_col = "assessment_average"
    elif "assignment_avg" in calc_df.columns and "quiz_avg" in calc_df.columns:
        calc_df["_eval_score"] = (calc_df["assignment_avg"] + calc_df["quiz_avg"]) / 2.0
        score_eval_col = "_eval_score"
    elif "assignment_avg" in calc_df.columns:
        score_eval_col = "assignment_avg"
    elif "quiz_avg" in calc_df.columns:
        score_eval_col = "quiz_avg"
    else:
        score_eval_col = None

    rows: List[Dict[str, Any]] = []

    for subj, group in calc_df.groupby(subject_col, observed=False):
        n_students = len(group)
        row: Dict[str, Any] = {
            "subject": str(subj),
            "student_count": n_students
        }

        # Average Continuous Metrics
        if "assignment_avg" in group.columns:
            row["avg_assignment"] = round(float(group["assignment_avg"].mean()), 2)
        if "quiz_avg" in group.columns:
            row["avg_quiz"] = round(float(group["quiz_avg"].mean()), 2)
        if "final_exam_score" in group.columns:
            row["avg_final_exam"] = round(float(group["final_exam_score"].mean()), 2)
        if "attendance_pct" in group.columns:
            row["avg_attendance"] = round(float(group["attendance_pct"].mean()), 2)

        if score_eval_col and score_eval_col in group.columns:
            avg_score = float(group[score_eval_col].mean())
            row["composite_avg_score"] = round(avg_score, 2)
            passed = (group[score_eval_col] >= passing_score).sum()
            row["pass_rate_pct"] = round((passed / max(1, n_students)) * 100.0, 2)
        else:
            row["composite_avg_score"] = 0.0
            row["pass_rate_pct"] = 100.0

        # Risk proportions
        if "risk_label" in group.columns:
            risk_counts = group["risk_label"].astype(str).str.lower().value_counts()
            n_high = risk_counts.get("high risk", 0)
            n_med = risk_counts.get("medium risk", 0)
            n_low = risk_counts.get("low risk", 0)
            row["high_risk_pct"] = round((n_high / max(1, n_students)) * 100.0, 2)
            row["medium_risk_pct"] = round((n_med / max(1, n_students)) * 100.0, 2)
            row["low_risk_pct"] = round((n_low / max(1, n_students)) * 100.0, 2)
        else:
            row["high_risk_pct"] = 0.0
            row["medium_risk_pct"] = 0.0
            row["low_risk_pct"] = 0.0

        # Most prevalent weak topic
        if "weak_topic" in group.columns:
            valid_topics = group["weak_topic"].dropna().astype(str).str.strip()
            valid_topics = valid_topics[valid_topics != ""]
            if not valid_topics.empty:
                row["most_common_weak_topic"] = valid_topics.mode().iloc[0]
            else:
                row["most_common_weak_topic"] = "None"
        else:
            row["most_common_weak_topic"] = "N/A"

        rows.append(row)

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        return {
            "subject_summary": summary_df,
            "strongest_subject": "",
            "weakest_subject": "",
            "highest_risk_subject": "",
            "takeaways": ["No subject statistics could be generated."],
            "summary_text": "No subject statistics could be generated."
        }

    # Sort descending by composite average score
    summary_df = summary_df.sort_values(by="composite_avg_score", ascending=False).reset_index(drop=True)

    strongest_subject = str(summary_df.iloc[0]["subject"])
    weakest_subject = str(summary_df.iloc[-1]["subject"])
    strongest_score = summary_df.iloc[0]["composite_avg_score"]
    weakest_score = summary_df.iloc[-1]["composite_avg_score"]

    takeaways.append(
        f"Analyzed {len(summary_df)} subjects across {len(df)} student records."
    )
    takeaways.append(
        f"Strongest subject: '{strongest_subject}' with an average score of {strongest_score:.1f}%."
    )
    takeaways.append(
        f"Subject needing primary focus: '{weakest_subject}' with an average score of {weakest_score:.1f}%."
    )

    # Highest risk subject
    if "high_risk_pct" in summary_df.columns and summary_df["high_risk_pct"].max() > 0:
        risk_sorted = summary_df.sort_values(by="high_risk_pct", ascending=False)
        highest_risk_subject = str(risk_sorted.iloc[0]["subject"])
        highest_risk_pct = risk_sorted.iloc[0]["high_risk_pct"]
        takeaways.append(
            f"Highest concentration of at-risk students found in '{highest_risk_subject}' "
            f"({highest_risk_pct:.1f}% High Risk)."
        )
    else:
        highest_risk_subject = weakest_subject

    summary_text = "\n".join(f"- {t}" for t in takeaways)

    return {
        "subject_summary": summary_df,
        "strongest_subject": strongest_subject,
        "weakest_subject": weakest_subject,
        "highest_risk_subject": highest_risk_subject,
        "takeaways": takeaways,
        "summary_text": summary_text
    }


def analyze_attendance_impact(
    df: pd.DataFrame,
    passing_score: float = 40.0
) -> Dict[str, Any]:
    """
    Analyze the direct impact of student attendance on academic performance and risk vulnerability.

    Stratifies records into standard academic intervention bands:
    - '<65%' (Critical Attendance Deficit / High Risk Trigger)
    - '65-75%' (Warning Band / Below 75% Statutory Requirement)
    - '75-85%' (Good Attendance)
    - '>85%' (Exemplary Attendance)

    Computes:
    - Student volume and cohort proportion per band
    - Average score metrics and study hours per band
    - Pass rates and High-Risk percentages per band
    - Pearson correlation coefficients between attendance and outcome metrics

    Args:
        df: Input student DataFrame.
        passing_score: Benchmark score defining passing threshold (default: 40.0).

    Returns:
        Dict[str, Any]: Structured dictionary with:
            - 'bucket_summary': pd.DataFrame with performance breakdown across bands
            - 'correlations': pd.DataFrame with Pearson correlation coefficients against attendance
            - 'critical_deficit_pct': float (percentage of students below 65% attendance)
            - 'statutory_warning_pct': float (percentage of students below 75% attendance)
            - 'takeaways': List[str]
            - 'summary_text': Formatted summary string
    """
    if df is None:
        raise ValueError("Input DataFrame cannot be None.")

    att_col = None
    for cand in ["attendance_pct", "attendance_percentage", "attendance"]:
        if cand in df.columns:
            att_col = cand
            break

    takeaways: List[str] = []

    if df.empty or att_col is None:
        msg = "No attendance column found in dataset." if att_col is None else "Dataset is empty."
        takeaways.append(msg)
        return {
            "bucket_summary": pd.DataFrame(),
            "correlations": pd.DataFrame(),
            "critical_deficit_pct": 0.0,
            "statutory_warning_pct": 0.0,
            "takeaways": takeaways,
            "summary_text": msg
        }

    total_records = len(df)
    calc_df = df.copy()

    # Define standard attendance bands
    bins = [-np.inf, 65.0, 75.0, 85.0, np.inf]
    labels = ["<65%", "65-75%", "75-85%", ">85%"]
    calc_df["attendance_bucket"] = pd.cut(
        calc_df[att_col],
        bins=bins,
        labels=labels,
        right=False
    )

    # Determine primary score metric for evaluation
    if "final_exam_score" in calc_df.columns:
        score_eval_col = "final_exam_score"
    elif "assessment_average" in calc_df.columns:
        score_eval_col = "assessment_average"
    elif "assignment_avg" in calc_df.columns and "quiz_avg" in calc_df.columns:
        calc_df["_eval_score"] = (calc_df["assignment_avg"] + calc_df["quiz_avg"]) / 2.0
        score_eval_col = "_eval_score"
    elif "assignment_avg" in calc_df.columns:
        score_eval_col = "assignment_avg"
    else:
        score_eval_col = None

    rows: List[Dict[str, Any]] = []

    for bucket_name in labels:
        group = calc_df[calc_df["attendance_bucket"] == bucket_name]
        n_group = len(group)
        pct_cohort = round((n_group / max(1, total_records)) * 100.0, 2)

        row: Dict[str, Any] = {
            "attendance_bucket": bucket_name,
            "student_count": n_group,
            "pct_of_cohort": pct_cohort,
            "avg_attendance": round(float(group[att_col].mean()), 2) if n_group > 0 else 0.0
        }

        # Study hours
        if "study_hours_per_week" in group.columns and n_group > 0:
            row["avg_study_hours"] = round(float(group["study_hours_per_week"].mean()), 2)
        else:
            row["avg_study_hours"] = 0.0

        # Continuous academic marks
        if "assignment_avg" in group.columns and n_group > 0:
            row["avg_assignment"] = round(float(group["assignment_avg"].mean()), 2)
        if "quiz_avg" in group.columns and n_group > 0:
            row["avg_quiz"] = round(float(group["quiz_avg"].mean()), 2)
        if "final_exam_score" in group.columns and n_group > 0:
            row["avg_final_exam"] = round(float(group["final_exam_score"].mean()), 2)

        # Composite score & pass rate
        if score_eval_col and score_eval_col in group.columns and n_group > 0:
            avg_score = float(group[score_eval_col].mean())
            row["composite_avg_score"] = round(avg_score, 2)
            passed = (group[score_eval_col] >= passing_score).sum()
            row["pass_rate_pct"] = round((passed / max(1, n_group)) * 100.0, 2)
        else:
            row["composite_avg_score"] = 0.0
            row["pass_rate_pct"] = 100.0 if n_group == 0 else 0.0

        # Risk rate
        if "risk_label" in group.columns and n_group > 0:
            high_count = (group["risk_label"].astype(str).str.lower() == "high risk").sum()
            row["high_risk_pct"] = round((high_count / max(1, n_group)) * 100.0, 2)
        else:
            row["high_risk_pct"] = 0.0

        rows.append(row)

    bucket_df = pd.DataFrame(rows)

    # 2. Pearson Correlations against Attendance
    numeric_df = calc_df.select_dtypes(include=[np.number])
    corr_rows: List[Dict[str, Any]] = []

    if att_col in numeric_df.columns:
        for col in numeric_df.columns:
            if col != att_col and not col.startswith("_"):
                valid_mask = numeric_df[att_col].notnull() & numeric_df[col].notnull()
                if valid_mask.sum() > 2:
                    val_att = numeric_df.loc[valid_mask, att_col]
                    val_col = numeric_df.loc[valid_mask, col]
                    if val_att.std() > 0 and val_col.std() > 0:
                        r = float(np.corrcoef(val_att, val_col)[0, 1])
                        corr_rows.append({
                            "metric": col,
                            "correlation_with_attendance": round(r, 4),
                            "relationship": (
                                "Strong Positive" if r >= 0.6 else
                                "Moderate Positive" if r >= 0.3 else
                                "Weak/Negligible" if r >= -0.3 else
                                "Moderate Negative" if r >= -0.6 else
                                "Strong Negative"
                            )
                        })

    corr_df = pd.DataFrame(corr_rows)
    if not corr_df.empty:
        corr_df = corr_df.sort_values(by="correlation_with_attendance", ascending=False).reset_index(drop=True)

    # 3. Derive Key Takeaways
    critical_group = bucket_df[bucket_df["attendance_bucket"] == "<65%"]
    exemplary_group = bucket_df[bucket_df["attendance_bucket"] == ">85%"]

    n_critical = int(critical_group["student_count"].iloc[0]) if not critical_group.empty else 0
    pct_critical = float(critical_group["pct_of_cohort"].iloc[0]) if not critical_group.empty else 0.0

    statutory_sub75 = float((calc_df[att_col] < 75.0).sum() / max(1, total_records) * 100.0)

    takeaways.append(
        f"{pct_critical:.1f}% of cohort ({n_critical} students) fall into the critical attendance deficit band (<65%)."
    )
    takeaways.append(
        f"{statutory_sub75:.1f}% of students fail the statutory 75% attendance compliance threshold."
    )

    if not exemplary_group.empty and not critical_group.empty:
        score_top = exemplary_group["composite_avg_score"].iloc[0]
        score_low = critical_group["composite_avg_score"].iloc[0]
        risk_top = exemplary_group["high_risk_pct"].iloc[0]
        risk_low = critical_group["high_risk_pct"].iloc[0]

        takeaways.append(
            f"Exemplary attendees (>85%) average {score_top:.1f}% academic performance with {risk_top:.1f}% High Risk, "
            f"whereas <65% attendees average {score_low:.1f}% performance with {risk_low:.1f}% High Risk."
        )

    if not corr_df.empty:
        top_corr = corr_df.iloc[0]
        takeaways.append(
            f"Strongest attendance correlation: '{top_corr['metric']}' (r = {top_corr['correlation_with_attendance']:.3f})."
        )

    summary_text = "\n".join(f"- {t}" for t in takeaways)

    return {
        "bucket_summary": bucket_df,
        "correlations": corr_df,
        "critical_deficit_pct": round(pct_critical, 2),
        "statutory_warning_pct": round(statutory_sub75, 2),
        "takeaways": takeaways,
        "summary_text": summary_text
    }


def run_full_eda(
    df: pd.DataFrame,
    passing_score: float = 40.0
) -> Dict[str, Any]:
    """
    Run the end-to-end Exploratory Data Analysis suite over the provided dataset.

    Executes:
    1. Dataset statistical and missingness profiling (summarize_dataset)
    2. Subject performance and weak-topic breakdown (analyze_by_subject)
    3. Attendance tier stratifications and correlations (analyze_attendance_impact)

    Args:
        df: Input student DataFrame.
        passing_score: Benchmark score defining passing threshold (default: 40.0).

    Returns:
        Dict[str, Any]: Comprehensive dictionary containing all tables, charts, and combined takeaways.
    """
    dataset_summary = summarize_dataset(df)
    subject_analysis = analyze_by_subject(df, passing_score=passing_score)
    attendance_analysis = analyze_attendance_impact(df, passing_score=passing_score)

    combined_takeaways = (
        dataset_summary.get("takeaways", []) +
        subject_analysis.get("takeaways", []) +
        attendance_analysis.get("takeaways", [])
    )

    return {
        "dataset_summary": dataset_summary,
        "subject_analysis": subject_analysis,
        "attendance_analysis": attendance_analysis,
        "all_takeaways": combined_takeaways,
        "executive_summary": "\n".join(f"• {t}" for t in combined_takeaways)
    }


def compare_cohorts(
    df: pd.DataFrame,
    group_col: str = "department",
    values: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """
    Compare academic cohorts (e.g., two departments or semesters) side-by-side
    on student count, average score, average attendance percentage, and risk share.

    Args:
        df: Input student DataFrame.
        group_col: Column defining the cohort grouping (e.g., 'department', 'semester').
        values: Optional list of specific cohort values to compare (e.g., ['Computer Science', 'Mathematics']).
                If None, all unique non-null values in `group_col` are compared.

    Returns:
        Dict[str, Any]: Structured dictionary containing:
            - 'cohort_summary': pd.DataFrame with columns
              ['cohort', 'student_count', 'avg_score', 'avg_attendance',
               'high_risk_pct', 'medium_risk_pct', 'low_risk_pct', 'risk_share_pct']
            - 'group_col': str
            - 'selected_values': List[str]
            - 'takeaways': List[str]
            - 'summary_text': str
    """
    if df is None:
        raise ValueError("Input DataFrame cannot be None.")

    takeaways: List[str] = []
    empty_cols = [
        "cohort", "student_count", "avg_score", "avg_attendance",
        "high_risk_pct", "medium_risk_pct", "low_risk_pct", "risk_share_pct",
    ]

    if df.empty or group_col not in df.columns:
        msg = (
            f"Grouping column '{group_col}' not found in dataset."
            if group_col not in df.columns
            else "Dataset is empty; no cohorts to compare."
        )
        takeaways.append(msg)
        return {
            "cohort_summary": pd.DataFrame(columns=empty_cols),
            "group_col": group_col,
            "selected_values": [],
            "takeaways": takeaways,
            "summary_text": msg,
        }

    work_df = df.dropna(subset=[group_col]).copy()
    work_df["_cohort_key"] = work_df[group_col].astype(str).str.strip()

    if values is not None:
        target_keys = [str(v).strip() for v in values if str(v).strip()]
        work_df = work_df[work_df["_cohort_key"].isin(target_keys)]
    else:
        target_keys = sorted(work_df["_cohort_key"].unique().tolist())

    if work_df.empty:
        msg = f"No matching records found for {group_col} selection."
        takeaways.append(msg)
        return {
            "cohort_summary": pd.DataFrame(columns=empty_cols),
            "group_col": group_col,
            "selected_values": target_keys,
            "takeaways": takeaways,
            "summary_text": msg,
        }

    # Resolve score, attendance, and risk columns flexibly
    score_col = next(
        (c for c in ["final_exam_score", "predicted_marks", "assessment_average", "assignment_avg"]
         if c in work_df.columns),
        None,
    )
    if score_col is None and "assignment_avg" in work_df.columns and "quiz_avg" in work_df.columns:
        work_df["_composite_score"] = (work_df["assignment_avg"] + work_df["quiz_avg"]) / 2.0
        score_col = "_composite_score"

    att_col = next(
        (c for c in ["attendance_pct", "attendance_percentage", "attendance"] if c in work_df.columns),
        None,
    )
    risk_col = next(
        (c for c in ["risk_label", "risk_tier"] if c in work_df.columns),
        None,
    )

    rows: List[Dict[str, Any]] = []
    present_keys = [k for k in target_keys if k in set(work_df["_cohort_key"])]

    for key in present_keys:
        grp = work_df[work_df["_cohort_key"] == key]
        n = len(grp)
        avg_score = round(float(grp[score_col].mean()), 2) if score_col and grp[score_col].notna().any() else 0.0
        avg_att = round(float(grp[att_col].mean()), 2) if att_col and grp[att_col].notna().any() else 0.0

        if risk_col:
            norm_risk = grp[risk_col].astype(str).str.strip().str.lower()
            high_cnt = int((norm_risk == "high risk").sum())
            med_cnt = int((norm_risk == "medium risk").sum())
            low_cnt = int((norm_risk == "low risk").sum())
            high_pct = round((high_cnt / max(1, n)) * 100.0, 2)
            med_pct = round((med_cnt / max(1, n)) * 100.0, 2)
            low_pct = round((low_cnt / max(1, n)) * 100.0, 2)
            risk_share = round(((high_cnt + med_cnt) / max(1, n)) * 100.0, 2)
        else:
            high_pct = med_pct = low_pct = risk_share = 0.0

        rows.append({
            "cohort": key,
            "student_count": n,
            "avg_score": avg_score,
            "avg_attendance": avg_att,
            "high_risk_pct": high_pct,
            "medium_risk_pct": med_pct,
            "low_risk_pct": low_pct,
            "risk_share_pct": risk_share,
        })

    summary_df = pd.DataFrame(rows, columns=empty_cols)

    if len(summary_df) >= 2:
        top_score = summary_df.sort_values("avg_score", ascending=False).iloc[0]
        low_score = summary_df.sort_values("avg_score", ascending=True).iloc[0]
        score_gap = round(float(top_score["avg_score"] - low_score["avg_score"]), 1)
        takeaways.append(
            f"'{top_score['cohort']}' leads in average score ({top_score['avg_score']:.1f}% vs. "
            f"{low_score['avg_score']:.1f}% in '{low_score['cohort']}', gap: {score_gap:.1f} pp)."
        )
        top_att = summary_df.sort_values("avg_attendance", ascending=False).iloc[0]
        takeaways.append(
            f"Highest attendance observed in '{top_att['cohort']}' ({top_att['avg_attendance']:.1f}%)."
        )
        top_risk = summary_df.sort_values("risk_share_pct", ascending=False).iloc[0]
        takeaways.append(
            f"Largest combined at-risk share (High + Medium Risk) is in '{top_risk['cohort']}' "
            f"({top_risk['risk_share_pct']:.1f}%)."
        )
    elif len(summary_df) == 1:
        r0 = summary_df.iloc[0]
        takeaways.append(
            f"Single cohort '{r0['cohort']}' ({int(r0['student_count'])} students): "
            f"avg score {r0['avg_score']:.1f}%, attendance {r0['avg_attendance']:.1f}%, "
            f"at-risk share {r0['risk_share_pct']:.1f}%."
        )

    return {
        "cohort_summary": summary_df,
        "group_col": group_col,
        "selected_values": present_keys,
        "takeaways": takeaways,
        "summary_text": "\n".join(f"- {t}" for t in takeaways),
    }


def compute_semester_and_cohort_trends(df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """
    Compute semester-over-semester performance, attendance, and risk trends
    plus section/cohort comparisons. Handles empty or single-semester datasets cleanly.
    """
    if df is None or df.empty:
        return {
            "semester_trends": pd.DataFrame(columns=["semester", "student_count", "avg_score", "avg_attendance", "high_risk_pct"]),
            "cohort_comparison": pd.DataFrame(),
            "semester_over_semester_delta": None,
            "is_single_term": True,
            "summary": "No records available for multi-term trend analysis.",
        }

    work = df.copy()
    score_col = next((c for c in ("final_exam_score", "predicted_marks", "assignment_avg") if c in work.columns), None)
    sem_col = "semester" if "semester" in work.columns else None

    sem_df = pd.DataFrame(columns=["semester", "student_count", "avg_score", "avg_attendance", "high_risk_pct"])
    delta: Optional[float] = None
    if sem_col:
        work["_sem_num"] = pd.to_numeric(work[sem_col], errors="coerce")
        valid_sem = work.dropna(subset=["_sem_num"])
        rows: List[Dict[str, Any]] = []
        for sem_val, grp in valid_sem.groupby("_sem_num"):
            avg_s = round(float(pd.to_numeric(grp[score_col], errors="coerce").mean() or 0.0), 2) if score_col else 0.0
            avg_a = round(float(pd.to_numeric(grp["attendance_pct"], errors="coerce").mean() or 0.0), 2) if "attendance_pct" in grp.columns else 0.0
            high_p = round(float((grp["risk_tier"].astype(str) == "High Risk").mean() * 100.0), 2) if "risk_tier" in grp.columns else 0.0
            rows.append(
                {
                    "semester": int(sem_val),
                    "student_count": int(len(grp)),
                    "avg_score": avg_s,
                    "avg_attendance": avg_a,
                    "high_risk_pct": high_p,
                }
            )
        if rows:
            sem_df = pd.DataFrame(rows).sort_values("semester").reset_index(drop=True)
            if len(sem_df) >= 2:
                delta = round(float(sem_df.iloc[-1]["avg_score"] - sem_df.iloc[-2]["avg_score"]), 2)

    group_col = "section" if "section" in work.columns else ("department" if "department" in work.columns else "semester")
    cohort_res = compare_cohorts(work, group_col=group_col) if group_col in work.columns else {"cohort_summary": pd.DataFrame()}

    is_single = len(sem_df) <= 1
    if is_single:
        summary_msg = "Single-term dataset detected; semester trend will expand as additional terms are recorded."
    else:
        sign = "+" if (delta or 0.0) >= 0 else ""
        summary_msg = f"Latest semester avg score change vs previous term: {sign}{delta:.2f} percentage points."

    return {
        "semester_trends": sem_df,
        "cohort_comparison": cohort_res.get("cohort_summary", pd.DataFrame()),
        "semester_over_semester_delta": delta,
        "is_single_term": is_single,
        "summary": summary_msg,
    }
