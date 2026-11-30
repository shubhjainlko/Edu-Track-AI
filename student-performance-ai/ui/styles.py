"""
ui/styles.py - Backward-Compatible Design System Facade for Edu Track AI.

Delegates CSS injection, tokens, and component rendering to `ui/theme.py`
and `ui/components/primitives.py` so there is zero duplicated CSS/HTML.
"""

from __future__ import annotations

import html
from typing import Any, Callable, Optional

import pandas as pd
import streamlit as st

try:
    from ui.components.primitives import (
        empty_state,
        format_status_badge,
        format_user_error,
        info_callout,
        kpi_card,
        render_not_found_view,
        risk_badge,
        section_header,
        skeleton_loader,
        status_chip,
    )
    from ui.theme import brand_logo_svg, contrast_ratio, inject_design_system
except ImportError:
    from components.primitives import (
        empty_state,
        format_status_badge,
        format_user_error,
        info_callout,
        kpi_card,
        render_not_found_view,
        risk_badge,
        section_header,
        skeleton_loader,
        status_chip,
    )
    from theme import brand_logo_svg, contrast_ratio, inject_design_system


def _render_html(markup: str) -> None:
    clean = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def inject_custom_css() -> None:
    """Inject the central Verdant Scholar design system CSS (Light/Dark tokens)."""
    inject_design_system()


def render_shell_header(cta_href: str = "#role-portal-access", cta_label: str = "Sign In") -> None:
    """Render clean brand header bar (used on pre-login / shell views)."""
    logo = brand_logo_svg(size=34)
    _render_html(
        f"""
        <div class="edu-topbar">
            <div class="edu-topbar-left">
                {logo}
                <div>
                    <div class="edu-page-title">Edu Track AI</div>
                    <div class="edu-breadcrumb">University Academic Analytics &amp; Student Support</div>
                </div>
            </div>
            <div class="edu-topbar-right">
                {status_chip("Decision-Support Platform", variant="brand")}
            </div>
        </div>
        """
    )


def render_hero_banner(
    title: str,
    subtitle: str,
    role: str,
    user_name: Optional[str] = None,
    student_count: Optional[int] = None,
    models_loaded: Optional[int] = None,
    models_total: int = 3,
    dataset_ready: bool = True,
    db_ready: bool = True,
    show_technical_pills: bool = True,
    context_label: Optional[str] = None,
) -> None:
    """Render an accessible, XSS-escaped institutional portal header banner."""
    safe_title = html.escape(str(title))
    safe_sub = html.escape(str(subtitle))

    pills = [status_chip(str(role), variant="brand")]
    if user_name:
        pills.append(status_chip(str(user_name), variant="info"))
    if context_label:
        pills.append(status_chip(str(context_label), variant="success"))
    if show_technical_pills and student_count is not None:
        pills.append(status_chip(f"{int(student_count)} Records", variant="info"))
    if show_technical_pills and models_loaded is not None:
        pills.append(status_chip(f"{int(models_loaded)}/{int(models_total)} Models", variant="success"))

    _render_html(
        f"""
        <div class="edu-card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
            <div>
                <h2 style="margin:0;font-size:1.35rem;font-weight:800;">{safe_title}</h2>
                <p style="margin:4px 0 0 0;color:var(--edu-text-muted);font-size:0.9rem;">{safe_sub}</p>
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">{"".join(pills)}</div>
        </div>
        """
    )


def render_section_header(title: str, subtitle: str = "") -> None:
    """Render a section header using the central design system."""
    section_header(title, subtitle or None)


def render_risk_badge(risk_label: str) -> str:
    """Return escaped risk pill HTML preserving `risk-high`/`risk-medium`/`risk-low` classes."""
    clean = str(risk_label or "Low Risk").strip()
    low = clean.lower()
    cls = "risk-high" if "high" in low else ("risk-medium" if ("medium" in low or "moderate" in low) else "risk-low")
    return f'<span class="{cls}">{risk_badge(clean)}</span>'


def render_top_kpi_row(
    df_students: pd.DataFrame,
    predict_batch_fn: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
) -> None:
    """Render a 4-card cohort KPI row using shared `kpi_card` components."""
    total = int(len(df_students)) if df_students is not None else 0
    avg_att = float(df_students["attendance_pct"].mean()) if total and "attendance_pct" in df_students.columns else 0.0
    avg_score = (
        float(df_students["final_exam_score"].mean())
        if total and "final_exam_score" in df_students.columns
        else (float(df_students["assignment_avg"].mean()) if total and "assignment_avg" in df_students.columns else 0.0)
    )
    at_risk_pct = 0.0
    if total and predict_batch_fn is not None:
        try:
            preds = predict_batch_fn(df_students)
            if preds is not None and not preds.empty and "risk_tier" in preds.columns:
                high_cnt = int((preds["risk_tier"] == "High Risk").sum())
                at_risk_pct = (high_cnt / total) * 100.0
        except Exception:
            at_risk_pct = 0.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Students", f"{total:,}", "Active cohort", icon="👥", trend="neutral")
    with c2:
        kpi_card("Avg Attendance", f"{avg_att:.1f}%", "Benchmark ≥ 75%", icon="📅", trend="up" if avg_att >= 75 else "warning")
    with c3:
        kpi_card("Avg Performance", f"{avg_score:.1f}%", "Cohort mean", icon="📊", trend="up" if avg_score >= 65 else "neutral")
    with c4:
        kpi_card("High-Risk Share", f"{at_risk_pct:.1f}%", "Priority support", icon="⚠️", trend="down" if at_risk_pct > 20 else "neutral")


def render_capabilities_trust_grid() -> None:
    """Kept for backward compatibility with existing landing helpers."""
    return None


def render_platform_modules_section() -> None:
    return None


def render_about_section() -> None:
    return None


def render_outcome_overview_section() -> None:
    return None


def render_ecosystems_and_modules_section() -> None:
    return None
