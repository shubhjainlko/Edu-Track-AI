"""
visualizations.py - Visual Analytics & Diagnostic Charts for Edu Track AI.

Provides dual-engine (Plotly interactive & Matplotlib static) charting functions:
1. plot_subject_scores: Cross-subject academic distribution comparison (box or grouped bar).
2. plot_attendance_vs_marks: Scatter analysis of attendance rate vs. academic performance,
   stratified by multi-tier risk status with statutory compliance threshold lines.
3. plot_performance_trend: Longitudinal score progression over time, assessments, or semesters
   (for single student drill-down or cohort semester roll-ups).

Gracefully handles edge cases (empty, missing columns, small sample sizes) with clear annotations.
"""

import os
import sys
import tempfile
import logging
from pathlib import Path
from typing import Optional, Union, Dict, Any, List

# Ensure Matplotlib config directory is set to a writable temporary directory
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for headless environments & servers
import matplotlib.pyplot as plt
import matplotlib.figure
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Configure module logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(asctime)s - %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

# Standardized color scheme for Edu Track AI risk tiers
RISK_COLOR_MAP = {
    "High Risk": "#EF4444",    # Crimson red
    "Medium Risk": "#F59E0B",  # Amber orange
    "Low Risk": "#10B981"      # Emerald green
}

PASSING_BENCHMARK = 40.0
ATTENDANCE_BENCHMARK = 75.0
SAAS_PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#06B6D4", "#8B5CF6"]


def _apply_saas_plotly_theme(fig: go.Figure) -> go.Figure:
    """Apply transparent SaaS dark-slate canvas, unified font, and subtle gridlines."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family='Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
            color="#E2E8F0",
            size=12,
        ),
        title_font=dict(size=16, color="#F8FAFC"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1")),
    )
    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.16)",
        zerolinecolor="rgba(148, 163, 184, 0.25)",
        tickfont=dict(color="#CBD5E1"),
        title_font=dict(color="#E2E8F0"),
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.16)",
        zerolinecolor="rgba(148, 163, 184, 0.25)",
        tickfont=dict(color="#CBD5E1"),
        title_font=dict(color="#E2E8F0"),
    )
    return fig


def _create_empty_plotly_figure(title: str, message: str) -> go.Figure:
    """Helper creating a consistent empty Plotly figure with an informative annotation."""
    fig = go.Figure()
    fig.update_layout(
        title={"text": title, "x": 0.5, "xanchor": "center"},
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[{
            "text": message,
            "xref": "paper",
            "yref": "paper",
            "showarrow": False,
            "font": {"size": 14, "color": "#94A3B8"}
        }],
    )
    return _apply_saas_plotly_theme(fig)


def _create_empty_matplotlib_figure(title: str, message: str) -> matplotlib.figure.Figure:
    """Helper creating a consistent empty Matplotlib figure with an informative annotation."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.text(
        0.5, 0.5, message,
        ha="center", va="center", transform=ax.transAxes,
        fontsize=12, color="#6B7280"
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_subject_scores(
    df: Optional[pd.DataFrame],
    interactive: bool = True,
    chart_type: str = "box"
) -> Union[go.Figure, matplotlib.figure.Figure]:
    """
    Generate a comparative visualization of student academic scores across subjects.

    Supports box plots (showing distributions and outliers) or bar plots (showing averages).

    Args:
        df: Input DataFrame containing student/academic records.
        interactive: If True, returns a Plotly Figure; if False, returns a Matplotlib Figure.
        chart_type: 'box' for score distributions or 'bar' for subject score averages.

    Returns:
        Union[go.Figure, matplotlib.figure.Figure]: Generated interactive or static chart.
    """
    title = "Academic Score Distribution by Subject"

    if df is None or df.empty:
        msg = "No data available to display subject scores."
        return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)

    # Locate subject column
    subject_col = None
    for cand in ["subject", "subject_name", "subject_code"]:
        if cand in df.columns:
            subject_col = cand
            break

    # Locate score column
    score_col = None
    for cand in ["final_exam_score", "marks_obtained", "assessment_average", "assignment_avg"]:
        if cand in df.columns:
            score_col = cand
            break

    if subject_col is None or score_col is None:
        msg = f"Missing required columns ({'subject' if subject_col is None else 'score metric'})."
        return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)

    plot_df = df.dropna(subset=[subject_col, score_col]).copy()
    if plot_df.empty:
        msg = "All records contain missing values for subject or score."
        return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)

    # 1. Interactive Plotly Mode
    if interactive:
        hover_cols = [c for c in ["student_id", "name", "weak_topic", "risk_label"] if c in plot_df.columns]

        if chart_type.lower() == "bar":
            agg_df = plot_df.groupby(subject_col, as_index=False)[score_col].mean().round(2)
            fig = px.bar(
                agg_df,
                x=subject_col,
                y=score_col,
                text=score_col,
                color=subject_col,
                title=f"Average {score_col.replace('_', ' ').title()} Across Subjects",
                labels={subject_col: "Subject", score_col: "Average Score (%)"},
                template="plotly_white"
            )
            fig.update_traces(textposition="outside")
        else:
            fig = px.box(
                plot_df,
                x=subject_col,
                y=score_col,
                color=subject_col,
                points="all",
                hover_data=hover_cols,
                title=f"{score_col.replace('_', ' ').title()} Distribution by Subject",
                labels={subject_col: "Subject", score_col: "Score (%)"},
                template="plotly_white"
            )

        # Benchmark line for passing mark (40%)
        fig.add_hline(
            y=PASSING_BENCHMARK,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Passing Benchmark ({PASSING_BENCHMARK:.0f}%)",
            annotation_position="bottom right"
        )
        fig.update_layout(
            xaxis_title="Subject",
            yaxis_title="Score (%)",
            yaxis_range=[0, max(105.0, float(plot_df[score_col].max()) + 5.0)],
            showlegend=False,
            margin=dict(l=40, r=40, t=60, b=50)
        )
        return _apply_saas_plotly_theme(fig)

    # 2. Static Matplotlib Mode
    fig, ax = plt.subplots(figsize=(10, 6))
    subjects = plot_df[subject_col].unique().tolist()

    if chart_type.lower() == "bar":
        agg_series = plot_df.groupby(subject_col)[score_col].mean()
        bars = ax.bar(agg_series.index, agg_series.values, color="#3B82F6", edgecolor="#1D4ED8", alpha=0.85)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=9
            )
    else:
        grouped_data = [plot_df[plot_df[subject_col] == s][score_col].values for s in subjects]
        bp = ax.boxplot(grouped_data, tick_labels=subjects, patch_artist=True)
        colors = plt.cm.Set3(np.linspace(0, 1, max(1, len(subjects))))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

    # Reference threshold line
    ax.axhline(
        PASSING_BENCHMARK,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Passing Benchmark ({PASSING_BENCHMARK:.0f}%)"
    )
    ax.set_title(f"{score_col.replace('_', ' ').title()} by Subject", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Subject", fontsize=11, fontweight="medium")
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="medium")
    ax.set_ylim(0, max(105.0, float(plot_df[score_col].max()) + 5.0))
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.9)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    return fig


def plot_attendance_vs_marks(
    df: Optional[pd.DataFrame],
    interactive: bool = True
) -> Union[go.Figure, matplotlib.figure.Figure]:
    """
    Generate an attendance vs. academic performance scatter plot categorized by risk tier.

    Visualizes relationship between attendance and scores with statutory compliance
    markers (75% statutory attendance line, 40% passing score line).

    Args:
        df: Input student DataFrame.
        interactive: If True, returns a Plotly Figure; if False, returns a Matplotlib Figure.

    Returns:
        Union[go.Figure, matplotlib.figure.Figure]: Generated interactive or static chart.
    """
    title = "Attendance Rate vs. Academic Performance"

    if df is None or df.empty:
        msg = "No student records available to plot attendance vs. marks."
        return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)

    # Locate attendance column
    att_col = None
    for cand in ["attendance_pct", "attendance_percentage", "attendance"]:
        if cand in df.columns:
            att_col = cand
            break

    # Locate score column
    score_col = None
    for cand in ["final_exam_score", "marks_obtained", "assessment_average", "assignment_avg"]:
        if cand in df.columns:
            score_col = cand
            break

    if att_col is None or score_col is None:
        msg = f"Missing required metrics ({'attendance' if att_col is None else 'academic marks'})."
        return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)

    plot_df = df.dropna(subset=[att_col, score_col]).copy()
    if plot_df.empty:
        msg = "All records contain missing values for attendance or marks."
        return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)

    # Determine risk category column if present
    risk_col = "risk_label" if "risk_label" in plot_df.columns else None

    # 1. Interactive Plotly Mode
    if interactive:
        hover_data = [c for c in ["student_id", "name", "department", "subject", "weak_topic"] if c in plot_df.columns]

        if risk_col:
            fig = px.scatter(
                plot_df,
                x=att_col,
                y=score_col,
                color=risk_col,
                color_discrete_map=RISK_COLOR_MAP,
                hover_data=hover_data,
                title="Attendance Rate vs. Academic Performance by Risk Tier",
                labels={att_col: "Attendance Percentage (%)", score_col: "Exam Score (%)"},
                template="plotly_white",
                opacity=0.85
            )
        else:
            fig = px.scatter(
                plot_df,
                x=att_col,
                y=score_col,
                hover_data=hover_data,
                title="Attendance Rate vs. Academic Performance",
                labels={att_col: "Attendance Percentage (%)", score_col: "Exam Score (%)"},
                template="plotly_white",
                opacity=0.85
            )

        # Statutory 75% attendance compliance line
        fig.add_vline(
            x=ATTENDANCE_BENCHMARK,
            line_dash="dot",
            line_color="#EAB308",
            annotation_text=f"Statutory Threshold ({ATTENDANCE_BENCHMARK:.0f}%)",
            annotation_position="top right"
        )
        # 40% passing benchmark line
        fig.add_hline(
            y=PASSING_BENCHMARK,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Passing Benchmark ({PASSING_BENCHMARK:.0f}%)",
            annotation_position="bottom right"
        )

        fig.update_layout(
            xaxis_title="Attendance Rate (%)",
            yaxis_title=f"{score_col.replace('_', ' ').title()} (%)",
            xaxis_range=[max(0.0, float(plot_df[att_col].min()) - 5.0), 105.0],
            yaxis_range=[max(0.0, float(plot_df[score_col].min()) - 5.0), 105.0],
            margin=dict(l=40, r=40, t=60, b=50)
        )
        return _apply_saas_plotly_theme(fig)

    # 2. Static Matplotlib Mode
    fig, ax = plt.subplots(figsize=(10, 6))

    if risk_col:
        for risk_tier, color in RISK_COLOR_MAP.items():
            subset = plot_df[plot_df[risk_col] == risk_tier]
            if not subset.empty:
                ax.scatter(
                    subset[att_col], subset[score_col],
                    label=risk_tier, color=color, alpha=0.8, edgecolors="none", s=55
                )
    else:
        ax.scatter(
            plot_df[att_col], plot_df[score_col],
            color="#3B82F6", alpha=0.8, edgecolors="none", s=55, label="Students"
        )

    # Linear trendline if sufficient non-degenerate points exist
    if len(plot_df) >= 3 and plot_df[att_col].std() > 0:
        poly_coeff = np.polyfit(plot_df[att_col].values, plot_df[score_col].values, deg=1)
        x_trend = np.linspace(plot_df[att_col].min(), plot_df[att_col].max(), 100)
        y_trend = np.polyval(poly_coeff, x_trend)
        ax.plot(x_trend, y_trend, color="#4B5563", linestyle="-", linewidth=1.8, label="Linear Trend")

    # Benchmark lines
    ax.axvline(
        ATTENDANCE_BENCHMARK, color="#EAB308", linestyle=":", linewidth=1.5,
        label=f"Statutory Attendance ({ATTENDANCE_BENCHMARK:.0f}%)"
    )
    ax.axhline(
        PASSING_BENCHMARK, color="#DC2626", linestyle="--", linewidth=1.5,
        label=f"Passing Benchmark ({PASSING_BENCHMARK:.0f}%)"
    )

    ax.set_title("Attendance Rate vs. Academic Performance", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Attendance Percentage (%)", fontsize=11, fontweight="medium")
    ax.set_ylabel(f"{score_col.replace('_', ' ').title()} (%)", fontsize=11, fontweight="medium")
    ax.set_xlim(max(0.0, float(plot_df[att_col].min()) - 5.0), 105.0)
    ax.set_ylim(max(0.0, float(plot_df[score_col].min()) - 5.0), 105.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", framealpha=0.9)
    fig.tight_layout()
    return fig


def plot_performance_trend(
    df: Optional[pd.DataFrame],
    student_id: Optional[str] = None,
    interactive: bool = True
) -> Union[go.Figure, matplotlib.figure.Figure]:
    """
    Generate a longitudinal score progression line chart over time, assessments, or semesters.

    Supports:
    - Single student longitudinal drill-down across chronological assessments or semesters.
    - Cohort-wide trajectory roll-up across academic semesters.

    Args:
        df: Input DataFrame containing student or assessment records.
        student_id: Optional student identifier (e.g. 'STU1001') to filter for single-student view.
        interactive: If True, returns a Plotly Figure; if False, returns a Matplotlib Figure.

    Returns:
        Union[go.Figure, matplotlib.figure.Figure]: Generated interactive or static line chart.
    """
    title = f"Performance Progression {'for ' + student_id if student_id else 'Across Semesters'}"

    if df is None or df.empty:
        msg = f"No performance data available {'for ' + student_id if student_id else ''}."
        return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)

    plot_df = df.copy()

    # Filter by student_id if provided
    if student_id:
        if "student_id" in plot_df.columns:
            plot_df = plot_df[plot_df["student_id"] == student_id]
            if plot_df.empty:
                msg = f"No records found for student '{student_id}'."
                return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)
        else:
            msg = f"Column 'student_id' not present in dataset to filter for '{student_id}'."
            return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)

    # Determine X-axis and Y-axis
    # Scenario A: Assessment-level records (e.g. academic_records table with recorded_date, topic, marks_obtained)
    if "recorded_date" in plot_df.columns and "marks_obtained" in plot_df.columns:
        plot_df = plot_df.sort_values(by="recorded_date").reset_index(drop=True)
        # Compute percentage if max_marks exists
        if "max_marks" in plot_df.columns and (plot_df["max_marks"] > 0).all():
            plot_df["score_pct"] = (plot_df["marks_obtained"] / plot_df["max_marks"]) * 100.0
            y_col = "score_pct"
        else:
            y_col = "marks_obtained"
        x_col = "recorded_date"
        x_label = "Assessment Date"
        y_label = "Score (%)" if y_col == "score_pct" else "Marks Obtained"

    # Scenario B: Single student semester-level records
    elif student_id and "semester" in plot_df.columns:
        plot_df = plot_df.sort_values(by="semester").reset_index(drop=True)
        x_col = "semester"
        x_label = "Semester"
        # Find score column
        score_candidates = ["final_exam_score", "marks_obtained", "assessment_average", "assignment_avg"]
        y_col = next((c for c in score_candidates if c in plot_df.columns), None)
        if not y_col:
            msg = "No score metrics found in student records to plot trend."
            return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)
        y_label = f"{y_col.replace('_', ' ').title()} (%)"

    # Scenario C: Cohort-wide semester trend (group by semester)
    elif "semester" in plot_df.columns:
        score_candidates = ["final_exam_score", "marks_obtained", "assessment_average", "assignment_avg"]
        y_col = next((c for c in score_candidates if c in plot_df.columns), None)
        if not y_col:
            msg = "No score metrics available to evaluate cohort progression."
            return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)

        # Aggregate across semesters
        agg_df = plot_df.groupby("semester", as_index=False).agg(
            avg_score=(y_col, "mean"),
            std_score=(y_col, "std")
        ).sort_values(by="semester").reset_index(drop=True)
        plot_df = agg_df
        x_col = "semester"
        y_col = "avg_score"
        x_label = "Academic Semester"
        y_label = "Cohort Average Score (%)"

    else:
        # Fallback: sequential row index
        score_candidates = ["final_exam_score", "marks_obtained", "assessment_average", "assignment_avg"]
        y_col = next((c for c in score_candidates if c in plot_df.columns), None)
        if not y_col:
            msg = "Unable to determine progression timeline or score metric."
            return _create_empty_plotly_figure(title, msg) if interactive else _create_empty_matplotlib_figure(title, msg)
        plot_df["_sequence_id"] = np.arange(1, len(plot_df) + 1)
        x_col = "_sequence_id"
        x_label = "Assessment Sequence"
        y_label = f"{y_col.replace('_', ' ').title()} (%)"

    # 1. Interactive Plotly Mode
    if interactive:
        hover_cols = [c for c in ["topic", "assessment_type", "subject_code", "subject"] if c in plot_df.columns]
        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            markers=True,
            hover_data=hover_cols,
            title=title,
            labels={x_col: x_label, y_col: y_label},
            template="plotly_white"
        )
        fig.update_traces(line_color="#4F46E5", line_width=2.8, marker=dict(size=8, color="#6366F1"))

        # Reference line
        fig.add_hline(
            y=PASSING_BENCHMARK,
            line_dash="dash",
            line_color="#EF4444",
            annotation_text=f"Passing Benchmark ({PASSING_BENCHMARK:.0f}%)",
            annotation_position="bottom right"
        )
        fig.update_layout(
            xaxis_title=x_label,
            yaxis_title=y_label,
            yaxis_range=[0, max(105.0, float(plot_df[y_col].max()) + 5.0)],
            margin=dict(l=40, r=40, t=60, b=50)
        )
        return _apply_saas_plotly_theme(fig)

    # 2. Static Matplotlib Mode
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        plot_df[x_col], plot_df[y_col],
        marker="o", color="#2563EB", linewidth=2.2, markersize=7, label="Performance"
    )

    # Reference passing benchmark
    ax.axhline(
        PASSING_BENCHMARK, color="#DC2626", linestyle="--", linewidth=1.5,
        label=f"Passing Benchmark ({PASSING_BENCHMARK:.0f}%)"
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(x_label, fontsize=11, fontweight="medium")
    ax.set_ylabel(y_label, fontsize=11, fontweight="medium")
    ax.set_ylim(0, max(105.0, float(plot_df[y_col].max()) + 5.0))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout()
    return fig


def plot_assessment_gap_heatmap(
    df: Optional[pd.DataFrame],
    student_id: Optional[str] = None,
    interactive: bool = True,
    gap_threshold: float = 15.0,
) -> Union[go.Figure, matplotlib.figure.Figure]:
    """
    Build a subject × assessment-type matrix of mean percentage scores and overlay
    gap annotations where high assignment averages coincide with low quiz/exam scores
    (indicating passive completion without deep understanding).

    Args:
        df: Input DataFrame. Must contain columns that identify subjects and score metrics.
            Supports two layouts:
            - **Wide (CSV/CSV-seeded)**: columns ``subject``, ``assignment_avg``,
              ``quiz_avg``, ``final_exam_score``, optionally ``student_id``.
            - **Long (academic_records table)**: columns ``subject_code``,
              ``assessment_type``, ``marks_obtained``, ``max_marks``,
              optionally ``student_id``.
        student_id: If provided, filter to a single student before building the matrix.
        interactive: If True, returns a Plotly annotated heatmap; if False, Matplotlib.
        gap_threshold: Percentage-point difference that flags a gap cell (e.g. assignment
            avg ≥ mean + gap_threshold while quiz/exam avg ≤ mean − gap_threshold).
            Default 15.0 pp.

    Returns:
        Union[go.Figure, matplotlib.figure.Figure]: Heatmap figure with gap annotations.

    Notes:
        - Empty DataFrame, missing columns, or fewer than 2 subjects/types return an
          informative empty figure without raising exceptions.
        - Sparse cells (no data for a subject/type combination) are shown as NaN and
          rendered with a neutral grey shade.
        - Gap detection: a cell is flagged when its value is ≥ ``column_mean + gap_threshold``
          *and* the same subject has another cell ≤ ``column_mean − gap_threshold``.
    """
    title = (
        f"Assessment Gap Heatmap — {student_id}"
        if student_id else
        "Assessment Gap Heatmap: Subject × Assessment Type"
    )

    empty_msg_base = "No data available to build assessment gap heatmap."

    if df is None or df.empty:
        return (
            _create_empty_plotly_figure(title, empty_msg_base)
            if interactive else
            _create_empty_matplotlib_figure(title, empty_msg_base)
        )

    plot_df = df.copy()

    # -----------------------------------------------------------------------
    # Optional student filter
    # -----------------------------------------------------------------------
    if student_id:
        if "student_id" not in plot_df.columns:
            msg = f"Column 'student_id' not present; cannot filter for '{student_id}'."
            return (
                _create_empty_plotly_figure(title, msg) if interactive
                else _create_empty_matplotlib_figure(title, msg)
            )
        plot_df = plot_df[plot_df["student_id"] == str(student_id).strip()]
        if plot_df.empty:
            msg = f"No records found for student '{student_id}'."
            return (
                _create_empty_plotly_figure(title, msg) if interactive
                else _create_empty_matplotlib_figure(title, msg)
            )

    # -----------------------------------------------------------------------
    # Build subject × assessment_type pivot
    # Supports wide layout (CSV) and long layout (academic_records)
    # -----------------------------------------------------------------------
    pivot: Optional[pd.DataFrame] = None

    # --- Layout A: long format from academic_records table ---
    if "assessment_type" in plot_df.columns and "marks_obtained" in plot_df.columns:
        subj_col = next(
            (c for c in ["subject_code", "subject", "subject_name"] if c in plot_df.columns),
            None,
        )
        if subj_col is not None:
            long_df = plot_df.dropna(subset=[subj_col, "marks_obtained"]).copy()
            # Compute percentage per record
            if "max_marks" in long_df.columns:
                max_m = long_df["max_marks"].where(long_df["max_marks"] > 0, 100.0)
                long_df["_score_pct"] = (long_df["marks_obtained"] / max_m * 100.0).clip(0, 100)
            else:
                long_df["_score_pct"] = long_df["marks_obtained"].clip(0, 100)

            if not long_df.empty:
                pivot = long_df.pivot_table(
                    index=subj_col,
                    columns="assessment_type",
                    values="_score_pct",
                    aggfunc="mean",
                )
                pivot.index.name = "Subject"
                pivot.columns.name = "Assessment Type"

    # --- Layout B: wide format (CSV-style with pre-aggregated columns) ---
    if pivot is None:
        subj_col = next(
            (c for c in ["subject", "subject_name", "subject_code"] if c in plot_df.columns),
            None,
        )
        wide_score_cols: Dict[str, str] = {}
        candidates = {
            "Assignment": ["assignment_avg", "assignment_score"],
            "Quiz": ["quiz_avg", "quiz_score"],
            "Final Exam": ["final_exam_score", "exam_score"],
            "Historical": ["historical_score"],
        }
        for label, options in candidates.items():
            match = next((c for c in options if c in plot_df.columns), None)
            if match:
                wide_score_cols[label] = match

        if subj_col is None or len(wide_score_cols) < 2:
            msg = (
                "Insufficient columns to build heatmap. Need a subject column and "
                "at least two of: assignment_avg, quiz_avg, final_exam_score."
            )
            return (
                _create_empty_plotly_figure(title, msg) if interactive
                else _create_empty_matplotlib_figure(title, msg)
            )

        wide_df = plot_df[[subj_col] + list(wide_score_cols.values())].dropna(subset=[subj_col])
        if wide_df.empty:
            msg = "All records are missing subject values; cannot build heatmap."
            return (
                _create_empty_plotly_figure(title, msg) if interactive
                else _create_empty_matplotlib_figure(title, msg)
            )

        agg_dict = {v: "mean" for v in wide_score_cols.values()}
        grouped = wide_df.groupby(subj_col).agg(agg_dict)
        grouped.index.name = "Subject"
        # Rename to friendly labels
        grouped.rename(columns={v: k for k, v in wide_score_cols.items()}, inplace=True)
        pivot = grouped

    if pivot is None or pivot.empty or pivot.shape[0] < 1 or pivot.shape[1] < 1:
        msg = "Not enough data to form a subject × assessment matrix."
        return (
            _create_empty_plotly_figure(title, msg) if interactive
            else _create_empty_matplotlib_figure(title, msg)
        )

    pivot = pivot.round(1)

    # -----------------------------------------------------------------------
    # Gap detection
    # A cell is a GAP if the same subject has:
    #   • a "completion" type (Assignment / Historical) ≥ col_mean + threshold
    #   • a "depth" type (Quiz / Final Exam) ≤ col_mean − threshold
    # We annotate rather than raise errors; absence of gaps is a valid result.
    # -----------------------------------------------------------------------
    completion_types = {"Assignment", "Historical"}
    depth_types = {"Quiz", "Final Exam"}

    col_means = pivot.mean(skipna=True)
    gap_mask = pd.DataFrame(False, index=pivot.index, columns=pivot.columns)

    pivot_cols_set = set(pivot.columns)
    has_completion = bool(pivot_cols_set & completion_types)
    has_depth = bool(pivot_cols_set & depth_types)

    if has_completion and has_depth:
        for subj in pivot.index:
            row = pivot.loc[subj]
            # Check if any completion type is high
            comp_high = any(
                pd.notna(row.get(c)) and row.get(c) >= col_means.get(c, 0) + gap_threshold
                for c in completion_types if c in pivot_cols_set
            )
            # Check if any depth type is low
            depth_low = any(
                pd.notna(row.get(c)) and row.get(c) <= col_means.get(c, 100) - gap_threshold
                for c in depth_types if c in pivot_cols_set
            )
            if comp_high and depth_low:
                # Flag ALL depth-type cells for this subject as gap
                for c in depth_types:
                    if c in gap_mask.columns:
                        gap_mask.loc[subj, c] = True

    # -----------------------------------------------------------------------
    # Build annotation text matrix
    # -----------------------------------------------------------------------
    ann_text = pivot.map(
        lambda v: f"{v:.1f}%" if pd.notna(v) else "N/A"
    )
    # Append gap marker to flagged cells
    for subj in gap_mask.index:
        for col in gap_mask.columns:
            if gap_mask.loc[subj, col]:
                ann_text.loc[subj, col] = ann_text.loc[subj, col] + " ⚠️"

    # -----------------------------------------------------------------------
    # Rendering
    # -----------------------------------------------------------------------
    z_values = pivot.values.astype(float)
    subjects = list(pivot.index)
    assess_types = list(pivot.columns)

    if interactive:
        # Plotly annotated heatmap
        hover_text = ann_text.values.tolist()
        fig = go.Figure(
            data=go.Heatmap(
                z=z_values,
                x=assess_types,
                y=subjects,
                text=ann_text.values.tolist(),
                texttemplate="%{text}",
                colorscale="RdYlGn",
                zmin=0,
                zmax=100,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Assessment Type: %{x}<br>"
                    "Mean Score: %{text}<br>"
                    "<extra></extra>"
                ),
                colorbar=dict(
                    title="Score (%)",
                    ticksuffix="%",
                    thickness=18,
                ),
            )
        )

        gap_subjects = [s for s in gap_mask.index if gap_mask.loc[s].any()]
        if gap_subjects:
            fig.add_annotation(
                xref="paper",
                yref="paper",
                x=0.0,
                y=-0.14,
                showarrow=False,
                font=dict(size=11, color="#B45309"),
                align="left",
                text=(
                    "⚠️ <b>Gap Detected</b>: High completion scores paired with low quiz/exam "
                    f"scores in: {', '.join(gap_subjects)}. "
                    "These students may benefit from deeper active-recall and exam-simulation practice."
                ),
            )

        fig.update_layout(
            title={"text": title, "x": 0.5, "xanchor": "center"},
            xaxis_title="Assessment Type",
            yaxis_title="Subject",
            margin=dict(l=120, r=40, t=70, b=90),
            height=max(380, 60 * len(subjects) + 120),
        )
        return _apply_saas_plotly_theme(fig)

    # Static Matplotlib heatmap
    n_rows = len(subjects)
    n_cols = len(assess_types)
    fig_h = max(4.5, 0.8 * n_rows + 2.0)
    fig_w = max(6.0, 1.6 * n_cols + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    cmap = plt.cm.RdYlGn.with_extremes(bad="#D1D5DB")  # Neutral grey for NaN cells
    masked_z = np.ma.masked_invalid(z_values)
    im = ax.imshow(masked_z, cmap=cmap, vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(assess_types, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(subjects, fontsize=9)

    # Annotate cells
    for i, subj in enumerate(subjects):
        for j, atype in enumerate(assess_types):
            cell_val = pivot.iloc[i, j]
            is_gap = gap_mask.iloc[i, j]
            label = f"{cell_val:.1f}%" if pd.notna(cell_val) else "N/A"
            if is_gap:
                label += "\n⚠️"
            bg = z_values[i, j] if not np.isnan(z_values[i, j]) else 50
            text_color = "white" if bg < 45 or bg > 82 else "#1F2937"
            ax.text(
                j, i, label,
                ha="center", va="center",
                fontsize=8.5, color=text_color,
                fontweight="bold" if is_gap else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Mean Score (%)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Assessment Type", fontsize=10)
    ax.set_ylabel("Subject", fontsize=10)

    gap_subjects = [s for s in gap_mask.index if gap_mask.loc[s].any()]
    if gap_subjects:
        fig.text(
            0.5, -0.04,
            f"⚠️ Gap Detected in: {', '.join(gap_subjects)} "
            "(high completion, low exam/quiz scores)",
            ha="center", fontsize=8, color="#B45309", wrap=True,
        )

    fig.tight_layout()
    return fig


def plot_cohort_comparison(
    df: Optional[pd.DataFrame],
    group_col: str = "department",
    values: Optional[List[Any]] = None,
    interactive: bool = True,
) -> Union[go.Figure, matplotlib.figure.Figure]:
    """
    Generate a side-by-side grouped bar chart comparing selected cohorts (departments
    or semesters) across Average Score (%), Average Attendance (%), and At-Risk Share (%).

    Args:
        df: Input student DataFrame.
        group_col: Cohort grouping column ('department' or 'semester').
        values: Optional list of cohort values to compare side-by-side.
        interactive: If True, returns a Plotly Figure; if False, returns a Matplotlib Figure.

    Returns:
        Union[go.Figure, matplotlib.figure.Figure]: Side-by-side comparison chart.
    """
    title = f"Cohort Comparison by {group_col.replace('_', ' ').title()}"

    if df is None or df.empty:
        msg = "No student data available to compare cohorts."
        return (
            _create_empty_plotly_figure(title, msg)
            if interactive
            else _create_empty_matplotlib_figure(title, msg)
        )

    try:
        from src.eda import compare_cohorts
    except ImportError:
        from eda import compare_cohorts

    comparison = compare_cohorts(df, group_col=group_col, values=values)
    comp_df = comparison["cohort_summary"]

    if comp_df.empty:
        msg = comparison.get("summary_text") or f"No matching cohorts found for '{group_col}'."
        return (
            _create_empty_plotly_figure(title, msg)
            if interactive
            else _create_empty_matplotlib_figure(title, msg)
        )

    cohorts = comp_df["cohort"].astype(str).tolist()
    metrics = [
        ("avg_score", "Average Score (%)", "#4F46E5"),
        ("avg_attendance", "Attendance (%)", "#10B981"),
        ("risk_share_pct", "At-Risk Share (%)", "#EF4444"),
    ]

    if interactive:
        fig = go.Figure()
        for col_name, label, color in metrics:
            vals = comp_df[col_name].tolist()
            fig.add_trace(
                go.Bar(
                    name=label,
                    x=cohorts,
                    y=vals,
                    text=[f"{v:.1f}%" for v in vals],
                    textposition="outside",
                    marker_color=color,
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        f"{label}: %{{y:.1f}}%<extra></extra>"
                    ),
                )
            )
        fig.update_layout(
            title={"text": title, "x": 0.5, "xanchor": "center"},
            barmode="group",
            xaxis_title=group_col.replace("_", " ").title(),
            yaxis_title="Percentage (%)",
            yaxis_range=[0, 112],
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            margin=dict(l=40, r=40, t=80, b=50),
        )
        return _apply_saas_plotly_theme(fig)

    # Static Matplotlib grouped bar chart
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    x = np.arange(len(cohorts))
    width = 0.25

    for idx, (col_name, label, color) in enumerate(metrics):
        vals = comp_df[col_name].values
        offset = (idx - 1) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.88)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(group_col.replace("_", " ").title(), fontsize=10)
    ax.set_ylabel("Percentage (%)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, rotation=15, ha="right")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    return fig
