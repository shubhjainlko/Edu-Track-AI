"""
ui/components/primitives.py - Reusable Design System UI Components for Edu Track AI.

All dynamic strings injected into HTML are strictly escaped with `html.escape`.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Optional, Union

import streamlit as st

try:
    from ui.theme import get_tokens
except ImportError:
    from theme import get_tokens


def _render_html(markup: str) -> None:
    clean = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def kpi_card(
    title: str,
    value: str,
    delta: Optional[str] = None,
    icon: str = "",
    trend: str = "neutral",
    accent: Optional[str] = None,
) -> None:
    """Render an accessible KPI metric card with optional icon and directional delta."""
    t = get_tokens()
    delta_colors = {
        "up": t["success"],
        "down": t["danger"],
        "warning": t["warning"],
        "neutral": t["text_muted"],
    }
    d_color = delta_colors.get(trend, t["text_muted"])
    icon_html = f"<span>{html.escape(icon)}</span> " if icon else ""
    delta_html = f'<div class="edu-kpi-delta" style="color:{d_color};">{html.escape(str(delta))}</div>' if delta else ""
    _render_html(
        f"""
        <div class="edu-kpi-card">
            <div class="edu-kpi-label">{icon_html}{html.escape(str(title))}</div>
            <div class="edu-kpi-val">{html.escape(str(value))}</div>
            {delta_html}
        </div>
        """
    )


def section_header(
    title: str,
    subtitle: Optional[str] = None,
    badge: Optional[str] = None,
) -> None:
    """Render a consistent section header with left brand accent bar and optional subtitle/badge."""
    badge_html = (
        f' <span class="edu-badge" style="background:var(--edu-brand-soft);color:var(--edu-brand);">{html.escape(badge)}</span>'
        if badge
        else ""
    )
    sub_html = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    _render_html(
        f"""
        <div class="edu-section-hdr">
            <h3>{html.escape(str(title))}{badge_html}</h3>
            {sub_html}
        </div>
        """
    )


def risk_badge(level: str) -> str:
    """Return HTML badge for `Low Risk`, `Medium Risk`, or `High Risk` with icon + text."""
    t = get_tokens()
    clean = str(level or "Low Risk").strip()
    low = clean.lower()
    if "high" in low:
        icon, bg, fg = "▲", t["danger_soft"], t["danger"]
    elif "medium" in low or "moderate" in low:
        icon, bg, fg = "◆", t["warning_soft"], t["warning"]
    else:
        icon, bg, fg = "●", t["success_soft"], t["success"]
    return (
        f'<span class="edu-badge" style="background:{bg};color:{fg};border-color:{fg}33;">'
        f'<span aria-hidden="true">{icon}</span> {html.escape(clean)}</span>'
    )


def status_chip(label: str, variant: str = "info", tone: Optional[str] = None) -> str:
    """Return a semantic status chip HTML span (`brand`, `success`, `warning`, `danger`, `info`) with icon + text."""
    t = get_tokens()
    resolved_variant = str(tone or variant or "info")
    palette = {
        "brand": ("◆", t["brand_soft"], t["brand"]),
        "success": ("✓", t["success_soft"], t["success"]),
        "warning": ("⚠", t["warning_soft"], t["warning"]),
        "danger": ("✕", t["danger_soft"], t["danger"]),
        "info": ("ℹ", t["info_soft"], t["info"]),
    }
    icon, bg, fg = palette.get(resolved_variant, ("ℹ", t["info_soft"], t["info"]))
    clean = str(label)
    return (
        f'<span class="edu-badge" style="background:{bg};color:{fg};border-color:{fg}33;">'
        f'<span aria-hidden="true">{icon}</span> {html.escape(clean)}</span>'
    )


def format_status_badge(status_label: str) -> str:
    """
    Format any academic, attendance, intervention, or health status into an
    Icon + Text accessible HTML badge (never color alone).
    """
    clean = str(status_label or "Unknown").strip()
    low = clean.lower()
    if any(k in low for k in ("high risk", "absent", "failed", "degraded", "error", "critical")):
        icon, variant = "▲", "danger"
    elif any(k in low for k in ("medium", "moderate", "late", "in progress", "warning", "pending", "failover")):
        icon, variant = "◆", "warning"
    elif any(k in low for k in ("low risk", "present", "completed", "resolved", "healthy", "achieved", "ok")):
        icon, variant = "✓", "success"
    else:
        icon, variant = "ℹ", "info"

    t = get_tokens()
    bg, fg = {
        "success": (t["success_soft"], t["success"]),
        "warning": (t["warning_soft"], t["warning"]),
        "danger": (t["danger_soft"], t["danger"]),
        "info": (t["info_soft"], t["info"]),
    }[variant]
    return (
        f'<span class="edu-badge" style="background:{bg};color:{fg};border-color:{fg}33;">'
        f'<span aria-hidden="true">{icon}</span> {html.escape(clean)}</span>'
    )


def empty_state(
    icon: str,
    message: str,
    cta_label: Optional[str] = None,
    cta_key: Optional[str] = None,
) -> bool:
    """Render a calm empty-state card and optional CTA button; returns True if CTA clicked."""
    _render_html(
        f"""
        <div class="edu-empty-state">
            <div style="font-size:1.8rem;margin-bottom:8px;" aria-hidden="true">{html.escape(icon)}</div>
            <div style="color:var(--edu-text);font-weight:600;margin-bottom:4px;">Nothing to show yet</div>
            <div style="color:var(--edu-text-muted);font-size:0.9rem;">{html.escape(message)}</div>
        </div>
        """
    )
    if cta_label:
        _, mid, _ = st.columns([1.2, 1.0, 1.2])
        with mid:
            return st.button(cta_label, key=cta_key or f"empty_cta_{abs(hash(message))}", use_container_width=True)
    return False


def info_callout(kind: str, text: str, tone: Optional[str] = None) -> None:
    """Render a calm semantic callout (`info`, `success`, `warning`, `danger`)."""
    t = get_tokens()
    mapping = {
        "info": ("ℹ️", t["info_soft"], t["info"]),
        "success": ("✅", t["success_soft"], t["success"]),
        "warning": ("⚠️", t["warning_soft"], t["warning"]),
        "danger": ("🚨", t["danger_soft"], t["danger"]),
    }
    if tone is not None and kind not in mapping:
        resolved_kind = str(tone)
        resolved_text = f"{kind} — {text}" if text else str(kind)
    else:
        resolved_kind = kind
        resolved_text = str(text)
    icon, bg, border = mapping.get(resolved_kind, mapping["info"])
    _render_html(
        f"""
        <div class="edu-callout" style="background:{bg};border-left-color:{border};color:var(--edu-text);">
            <span aria-hidden="true">{icon}</span> {html.escape(resolved_text)}
        </div>
        """
    )


def student_profile_header(
    name: str,
    student_id: str,
    department: str,
    semester: object,
    section: Optional[str] = None,
    risk_level: Optional[str] = None,
) -> None:
    """Render a clean student profile header banner with role-safe metadata and risk badge."""
    sec_chip = status_chip(f"Section {section}", variant="info") if section else ""
    risk_html = risk_badge(risk_level) if risk_level else ""
    _render_html(
        f"""
        <div class="edu-card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
            <div>
                <div style="font-size:0.78rem;font-weight:600;color:var(--edu-text-muted);text-transform:uppercase;letter-spacing:0.05em;">
                    Student Profile · {html.escape(str(student_id))}
                </div>
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.35rem;font-weight:800;color:var(--edu-text);margin:2px 0;">
                    {html.escape(str(name))}
                </div>
                <div style="font-size:0.88rem;color:var(--edu-text-muted);">
                    {html.escape(str(department))} · Semester {html.escape(str(semester))}
                </div>
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                {sec_chip}
                {risk_html}
            </div>
        </div>
        """
    )


def progress_ring(pct: float, label: str = "Attendance", size: int = 92) -> None:
    """Render an accessible SVG circular progress ring."""
    t = get_tokens()
    clamped = max(0.0, min(100.0, float(pct or 0.0)))
    radius = 36
    circ = 2 * 3.14159 * radius
    offset = circ * (1.0 - clamped / 100.0)
    stroke_color = t["success"] if clamped >= 75.0 else (t["warning"] if clamped >= 65.0 else t["danger"])
    _render_html(
        f"""
        <div style="display:flex;flex-direction:column;align-items:center;gap:6px;">
            <svg width="{int(size)}" height="{int(size)}" viewBox="0 0 90 90" role="img" aria-label="{html.escape(label)} {clamped:.1f}%">
                <circle cx="45" cy="45" r="{radius}" fill="none" stroke="{t['border']}" stroke-width="8"/>
                <circle cx="45" cy="45" r="{radius}" fill="none" stroke="{stroke_color}" stroke-width="8"
                    stroke-linecap="round" stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}"
                    transform="rotate(-90 45 45)"/>
                <text x="45" y="49" text-anchor="middle" font-family="Plus Jakarta Sans,sans-serif"
                    font-size="15" font-weight="700" fill="{t['text']}">{clamped:.0f}%</text>
            </svg>
            <div style="font-size:0.8rem;font-weight:600;color:var(--edu-text-muted);">{html.escape(label)}</div>
        </div>
        """
    )


def progress_bar(pct: float, label: str = "", variant: str = "brand") -> None:
    """Render a clean horizontal progress bar with percentage caption."""
    t = get_tokens()
    clamped = max(0.0, min(100.0, float(pct or 0.0)))
    bar_color = t.get(variant, t["brand"])
    lbl_html = (
        f'<div style="display:flex;justify-content:space-between;font-size:0.82rem;margin-bottom:4px;">'
        f'<span style="color:var(--edu-text);font-weight:600;">{html.escape(label)}</span>'
        f'<span style="color:var(--edu-text-muted);font-weight:600;">{clamped:.1f}%</span></div>'
        if label
        else ""
    )
    _render_html(
        f"""
        <div style="margin-bottom:10px;">
            {lbl_html}
            <div style="width:100%;height:8px;background:var(--edu-surface-alt);border-radius:999px;overflow:hidden;border:1px solid var(--edu-border);">
                <div style="width:{clamped:.1f}%;height:100%;background:{bar_color};border-radius:999px;"></div>
            </div>
        </div>
        """
    )


def skeleton_loader(lines: int = 3, height_px: int = 16) -> None:
    """Render subtle placeholder skeleton bars while async/heavy sections load."""
    bars = []
    for i in range(max(1, int(lines))):
        width = "100%" if i % 2 == 0 else "78%"
        bars.append(f'<div class="edu-skeleton-line" style="height:{int(height_px)}px;width:{width};"></div>')
    _render_html(f'<div class="edu-card">{"".join(bars)}</div>')


_SECRET_URI_RE = re.compile(r"(postgres(?:ql)?|mysql|sqlite)://[^\s\"']+", re.IGNORECASE)
_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\):.*", re.DOTALL)


def format_user_error(err: Any, status_code: Optional[int] = None) -> str:
    """
    Convert an exception or error string into a calm, actionable, secret-free UI message.
    Redacts DB URIs, passwords, and stack traces; maps 400/401/403/404/422/429/500 cleanly.
    """
    raw = str(err or "").strip()
    raw = _TRACEBACK_RE.sub("", raw).strip()
    raw = _SECRET_URI_RE.sub("[redacted-connection]", raw)
    err_name = type(err).__name__ if isinstance(err, BaseException) else ""
    low = f"{err_name} {raw}".lower()

    if status_code is None:
        if "permission" in low or "unauthorized" in low or "access denied" in low or "403" in low:
            status_code = 403
        elif "401" in low or "not authenticated" in low:
            status_code = 401
        elif "404" in low or "not found" in low:
            status_code = 404
        elif "429" in low or "rate limit" in low or "quota" in low or "too many" in low:
            status_code = 429
        elif err_name in ("ValueError", "ValidationError", "TypeError") or "invalid" in low or "must be" in low:
            status_code = 422
        else:
            status_code = 500

    prefixes = {
        400: "Invalid request (400):",
        401: "Authentication required (401):",
        403: "Access denied (403):",
        404: "Not found (404):",
        422: "Validation error (422):",
        429: "Rate limit reached (429):",
        500: "Service error (500):",
    }
    prefix = prefixes.get(status_code, "Notice:")
    if status_code == 500:
        return (
            f"{prefix} Something went wrong while processing this request. "
            "Please retry or contact your administrator."
        )
    safe_detail = raw[:240] if raw else "Please check your input and try again."
    return f"{prefix} {safe_detail}"


def render_not_found_view(
    resource_label: str = "Requested page or record",
    home_label: str = "Return to Home Dashboard",
    home_nav_value: Optional[str] = None,
    actor_username: Optional[str] = None,
    actor_role: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    key_suffix: str = "404_home",
) -> bool:
    """
    Render a custom 404 Not Found card with a Return Home action and optional audit log entry.
    Returns True if the user clicked the Return Home button.
    """
    safe_res = html.escape(str(resource_label or "Requested page or record"))
    if db_path is not None and actor_username:
        try:
            from src.db import log_audit_event
            log_audit_event(
                actor_username=str(actor_username),
                actor_role=str(actor_role or "User"),
                action="404 Not Found",
                target=str(resource_label)[:120],
                db_path=db_path,
            )
        except Exception:
            pass

    _render_html(
        f"""
        <div class="edu-card" style="text-align:center;padding:34px 22px;max-width:640px;margin:16px auto;">
            <div style="font-size:2.1rem;margin-bottom:6px;" aria-hidden="true">🧭</div>
            <div style="font-size:0.78rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:var(--edu-accent);margin-bottom:4px;">
                Error 404 · Not Found
            </div>
            <h3 style="margin:0 0 8px 0;">We couldn't find that page or record</h3>
            <p style="margin:0;color:var(--edu-text-muted);font-size:0.92rem;">
                <strong>{safe_res}</strong> is unavailable, moved, or outside your current workspace scope.
            </p>
        </div>
        """
    )
    if st.button(f"🏠 {home_label}", key=f"btn_404_{key_suffix}", type="primary"):
        if home_nav_value:
            st.session_state["nav_selection"] = home_nav_value
            st.session_state["selected_nav"] = home_nav_value
        st.rerun()
        return True
    return False
