"""
ui/styles.py - Modern SaaS Design System & Safe HTML Helpers for Edu Track AI.

Provides cohesive CSS injection, gradient hero banners, KPI card styling,
XSS-safe risk pill badges, and executive section headers.
All dynamic strings rendered into HTML are strictly escaped with html.escape().
"""

import html
from typing import Any, Callable, Optional
import pandas as pd
import streamlit as st


def inject_custom_css() -> None:
    """Inject modern SaaS analytics CSS into the active Streamlit page."""
    st.markdown(
        """
        <style>
        /* Executive layout & tighter top padding */
        .block-container {
            padding-top: 1.6rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1400px;
        }

        /* Hero Banner */
        .edu-hero {
            background: linear-gradient(135deg, rgba(79, 70, 229, 0.24) 0%, rgba(30, 41, 59, 0.92) 58%, rgba(15, 23, 42, 0.96) 100%);
            border: 1px solid rgba(99, 102, 241, 0.35);
            border-radius: 16px;
            padding: 1.35rem 1.65rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 30px -10px rgba(15, 23, 42, 0.65);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
        }
        .edu-hero-title {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
        }
        .edu-hero-subtitle {
            margin: 0.3rem 0 0 0;
            font-size: 0.94rem;
            color: #CBD5E1;
        }
        .edu-hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(15, 23, 42, 0.65);
            color: #E2E8F0;
        }
        .status-pill-indigo {
            border-color: rgba(99, 102, 241, 0.55);
            background: rgba(79, 70, 229, 0.24);
            color: #C7D2FE;
        }
        .status-pill-emerald {
            border-color: rgba(16, 185, 129, 0.45);
            background: rgba(16, 185, 129, 0.16);
            color: #6EE7B7;
        }
        .status-pill-amber {
            border-color: rgba(245, 158, 11, 0.45);
            background: rgba(245, 158, 11, 0.16);
            color: #FCD34D;
        }

        /* Polished Metric KPI Cards */
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.88) 0%, rgba(15, 23, 42, 0.92) 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 0.95rem 1.15rem;
            box-shadow: 0 4px 16px -4px rgba(2, 6, 23, 0.45);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            font-weight: 600;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.6rem;
            font-weight: 700;
            color: #F8FAFC;
        }

        /* Section Headers */
        .edu-section-hdr {
            border-left: 4px solid #4F46E5;
            padding-left: 0.85rem;
            margin: 0.5rem 0 0.85rem 0;
        }
        .edu-section-hdr h3 {
            margin: 0;
            font-size: 1.15rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .edu-section-hdr p {
            margin: 0.18rem 0 0 0;
            font-size: 0.86rem;
            color: #94A3B8;
        }

        /* Modern Risk Pill Badges */
        .risk-badge {
            display: inline-block;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .risk-high {
            color: #FECACA;
            background: rgba(239, 68, 68, 0.20);
            border: 1px solid rgba(239, 68, 68, 0.50);
        }
        .risk-medium {
            color: #FDE68A;
            background: rgba(245, 158, 11, 0.20);
            border: 1px solid rgba(245, 158, 11, 0.50);
        }
        .risk-low {
            color: #A7F3D0;
            background: rgba(16, 185, 129, 0.20);
            border: 1px solid rgba(16, 185, 129, 0.50);
        }

        /* Tabs polish */
        button[data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            font-weight: 600;
            padding: 0.5rem 1rem;
        }

        /* Sidebar branding divider */
        .edu-sidebar-brand {
            padding: 0.5rem 0 0.65rem 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
            margin-bottom: 0.75rem;
        }
        .edu-sidebar-brand h2 {
            margin: 0;
            font-size: 1.25rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .edu-sidebar-brand p {
            margin: 0.15rem 0 0 0;
            font-size: 0.78rem;
            color: #94A3B8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_banner(
    title: str,
    subtitle: str,
    role: str,
    user_name: Optional[str] = None,
    student_count: int = 0,
    models_loaded: int = 0,
    models_total: int = 3,
    dataset_ready: Optional[bool] = None,
    db_ready: bool = True,
    show_technical_pills: bool = True,
    context_label: Optional[str] = None,
) -> None:
    """Render an executive gradient hero banner with escaped dynamic metadata."""
    safe_title = html.escape(str(title), quote=True)
    safe_subtitle = html.escape(str(subtitle), quote=True)
    safe_role = html.escape(str(role), quote=True)
    role_badge = (
        f"{html.escape(str(user_name), quote=True)} ({safe_role})"
        if user_name
        else f"Role: {safe_role}"
    )

    pills_html = f'<span class="status-pill status-pill-indigo">{role_badge}</span>'
    if context_label:
        pills_html += f'<span class="status-pill status-pill-emerald">{html.escape(str(context_label), quote=True)}</span>'

    if show_technical_pills:
        ds_ok = dataset_ready if dataset_ready is not None else (student_count > 0)
        data_cls = "status-pill-emerald" if ds_ok else "status-pill-amber"
        data_lbl = f"dataset/: {int(student_count)} rows" if student_count > 0 else ("dataset/: Ready" if ds_ok else "dataset/: Empty")

        db_cls = "status-pill-emerald" if db_ready else "status-pill-amber"
        db_lbl = "edutrack.db: Online" if db_ready else "edutrack.db: Pending"

        mdl_cls = "status-pill-emerald" if models_loaded >= models_total else "status-pill-amber"
        mdl_lbl = f"models/: {int(models_loaded)}/{int(models_total)} Active"

        pills_html += (
            f'<span class="status-pill {data_cls}">{html.escape(data_lbl, quote=True)}</span>'
            f'<span class="status-pill {mdl_cls}">{html.escape(mdl_lbl, quote=True)}</span>'
            f'<span class="status-pill {db_cls}">{html.escape(db_lbl, quote=True)}</span>'
        )

    st.markdown(
        f"""
        <div class="edu-hero">
            <div>
                <h1 class="edu-hero-title">{safe_title}</h1>
                <p class="edu-hero-subtitle">{safe_subtitle}</p>
            </div>
            <div class="edu-hero-pills">
                {pills_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge(risk_tier: Any) -> str:
    """Return an XSS-safe HTML pill badge string for a risk tier."""
    raw = str(risk_tier or "Unknown").strip()
    safe_text = html.escape(raw, quote=True)
    lower = raw.lower()
    if "high" in lower:
        cls = "risk-high"
    elif "medium" in lower or "moderate" in lower:
        cls = "risk-medium"
    else:
        cls = "risk-low"
    return f'<span class="risk-badge {cls}">{safe_text}</span>'


def render_section_header(title: str, subtitle: str = "") -> None:
    """Render a styled SaaS section header with optional muted subtitle."""
    safe_title = html.escape(str(title), quote=True)
    sub_html = f"<p>{html.escape(str(subtitle), quote=True)}</p>" if subtitle else ""
    st.markdown(
        f'<div class="edu-section-hdr"><h3>{safe_title}</h3>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_top_kpi_row(
    df_students: pd.DataFrame,
    predict_batch_fn: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
) -> None:
    """
    Render a 4-column executive KPI summary row:
    Total Students, Avg Attendance %, Avg Predicted Score, At-Risk Students Count.
    """
    if df_students is None or df_students.empty:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Students", "0", delta="No records")
        k2.metric("Avg Attendance", "0.0%")
        k3.metric("Avg Predicted Score", "0.0%")
        k4.metric("At-Risk Students", "0")
        return

    df_eval = df_students
    if (
        ("risk_tier" not in df_eval.columns or "predicted_marks" not in df_eval.columns)
        and predict_batch_fn is not None
    ):
        try:
            df_eval = predict_batch_fn(df_students)
        except Exception:
            df_eval = df_students

    total_students = len(df_eval)
    avg_att = float(df_eval["attendance_pct"].mean()) if "attendance_pct" in df_eval.columns else 0.0

    if "predicted_marks" in df_eval.columns:
        avg_pred = float(df_eval["predicted_marks"].mean())
    elif "final_exam_score" in df_eval.columns:
        avg_pred = float(df_eval["final_exam_score"].mean())
    elif "assignment_avg" in df_eval.columns:
        avg_pred = float(df_eval["assignment_avg"].mean())
    else:
        avg_pred = 0.0

    risk_col = "risk_tier" if "risk_tier" in df_eval.columns else ("risk_label" if "risk_label" in df_eval.columns else None)
    if risk_col:
        norm_risk = df_eval[risk_col].astype(str).str.lower()
        high_cnt = int((norm_risk == "high risk").sum())
        med_cnt = int((norm_risk == "medium risk").sum())
        at_risk_cnt = high_cnt + med_cnt
    else:
        high_cnt = 0
        at_risk_cnt = 0

    att_delta = f"{avg_att - 75.0:+.1f}% vs 75% target"
    score_delta = f"{avg_pred - 40.0:+.1f}% vs 40% pass"
    risk_share = (at_risk_cnt / max(1, total_students)) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Students", f"{total_students}", delta="Active Cohort")
    k2.metric("Avg Attendance", f"{avg_att:.1f}%", delta=att_delta)
    k3.metric("Avg Predicted Score", f"{avg_pred:.1f}%", delta=score_delta)
    k4.metric(
        "At-Risk Students",
        f"{at_risk_cnt}",
        delta=f"{high_cnt} High Risk ({risk_share:.1f}%)",
        delta_color="inverse",
    )
