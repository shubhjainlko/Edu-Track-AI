"""
ui/theme.py - Central Design Tokens, Brand Logo SVG & Plotly Theme for Edu Track AI.

Brand Identity: "Verdant Scholar"
- Primary Brand: Deep Botanical Teal (#0F5C54 light / #2DD4BF dark)
- Editorial Accent: Warm Terracotta (#C2593F light / #FB923C dark)
- Accessible WCAG AA contrast across both Light and Dark modes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

_CSS_PATH = Path(__file__).resolve().parent / "styles.css"

LIGHT_TOKENS: Dict[str, str] = {
    "mode": "light",
    "bg": "#F7F8F6",
    "surface": "#FFFFFF",
    "surface_alt": "#F1F3EF",
    "sidebar_bg": "#EEF2EF",
    "border": "#DCE2DC",
    "border_strong": "#BFC9C1",
    "text": "#14201E",
    "text_muted": "#51615D",
    "brand": "#0F5C54",
    "brand_hover": "#0B4640",
    "brand_soft": "#E3F1EE",
    "accent": "#C2593F",
    "accent_soft": "#FCECE8",
    "success": "#116932",
    "success_soft": "#DCFCE7",
    "warning": "#92400E",
    "warning_soft": "#FEF3C7",
    "danger": "#B91C1C",
    "danger_soft": "#FEE2E2",
    "info": "#0369A1",
    "info_soft": "#E0F2FE",
    "grid": "rgba(20, 32, 30, 0.08)",
    "shadow": "0 1px 3px rgba(20, 32, 30, 0.06), 0 6px 16px -6px rgba(15, 92, 84, 0.08)",
}

DARK_TOKENS: Dict[str, str] = {
    "mode": "dark",
    "bg": "#0B1211",
    "surface": "#121C1A",
    "surface_alt": "#182623",
    "sidebar_bg": "#0E1715",
    "border": "#243632",
    "border_strong": "#344E48",
    "text": "#ECF3F1",
    "text_muted": "#9BB0AA",
    "brand": "#2DD4BF",
    "brand_hover": "#14B8A6",
    "brand_soft": "rgba(45, 212, 191, 0.14)",
    "accent": "#FB923C",
    "accent_soft": "rgba(251, 146, 60, 0.16)",
    "success": "#4ADE80",
    "success_soft": "rgba(74, 222, 128, 0.14)",
    "warning": "#FBBF24",
    "warning_soft": "rgba(251, 191, 36, 0.14)",
    "danger": "#F87171",
    "danger_soft": "rgba(248, 113, 113, 0.14)",
    "info": "#38BDF8",
    "info_soft": "rgba(56, 189, 248, 0.14)",
    "grid": "rgba(236, 243, 241, 0.10)",
    "shadow": "0 2px 6px rgba(0, 0, 0, 0.35), 0 8px 20px -8px rgba(0, 0, 0, 0.45)",
}

SPACING_SCALE: Dict[str, int] = {
    "xs": 4,
    "sm": 8,
    "md": 12,
    "base": 16,
    "lg": 24,
    "xl": 32,
}

CHART_PALETTE = ["#0F5C54", "#C2593F", "#0369A1", "#116932", "#92400E", "#475569"]
CHART_PALETTE_DARK = ["#2DD4BF", "#FB923C", "#38BDF8", "#4ADE80", "#FBBF24", "#94A3B8"]


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two `#RRGGBB` hex colors."""
    def _lum(hex_str: str) -> float:
        h = hex_str.lstrip("#")
        r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    l1, l2 = _lum(fg_hex), _lum(bg_hex)
    lighter, darker = max(l1, l2), min(l1, l2)
    return round((lighter + 0.05) / (darker + 0.05), 2)


def get_theme_mode() -> str:
    """Return active UI theme mode ('light' or 'dark') from session_state."""
    mode = str(st.session_state.get("edu_theme_mode", "light")).strip().lower()
    return "dark" if mode == "dark" else "light"


def set_theme_mode(mode: str) -> str:
    """Persist UI theme mode ('light' or 'dark') in session_state."""
    clean = "dark" if str(mode).strip().lower() == "dark" else "light"
    st.session_state["edu_theme_mode"] = clean
    return clean


def get_tokens(mode: Optional[str] = None) -> Dict[str, str]:
    """Return the active color token dictionary."""
    resolved = mode if mode in ("light", "dark") else get_theme_mode()
    return dict(DARK_TOKENS if resolved == "dark" else LIGHT_TOKENS)


def brand_logo_svg(size: int = 36, mode: Optional[str] = None) -> str:
    """
    Bespoke Edu Track AI geometric SVG emblem:
    An architectural open folio book cradling an ascending 3-node analytics trajectory.
    """
    t = get_tokens(mode)
    primary = t["brand"]
    accent = t["accent"]
    return (
        f'<svg width="{int(size)}" height="{int(size)}" viewBox="0 0 40 40" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Edu Track AI Logo">'
        f'<rect x="2" y="2" width="36" height="36" rx="10" fill="{primary}" fill-opacity="0.12" '
        f'stroke="{primary}" stroke-width="1.5"/>'
        f'<path d="M9 28.5C9 26.8 10.4 25.5 12.2 25.5H19V13.5C19 12.1 17.8 11 16.4 11H11.5C10.1 11 9 12.1 9 13.5V28.5Z" '
        f'stroke="{primary}" stroke-width="2" stroke-linejoin="round"/>'
        f'<path d="M31 28.5C31 26.8 29.6 25.5 27.8 25.5H21V13.5C21 12.1 22.2 11 23.6 11H28.5C29.9 11 31 12.1 31 13.5V28.5Z" '
        f'stroke="{primary}" stroke-width="2" stroke-linejoin="round"/>'
        f'<path d="M13 21.5L18.5 17L22.5 19.5L28 13.5" stroke="{accent}" stroke-width="2.2" '
        f'stroke-linecap="round" stroke-linejoin="round"/>'
        f'<circle cx="28" cy="13.5" r="2.2" fill="{accent}"/>'
        f'<circle cx="18.5" cy="17" r="1.7" fill="{primary}"/>'
        f'</svg>'
    )


def inject_design_system(mode: Optional[str] = None) -> None:
    """Inject central CSS variables and stylesheet for Light or Dark mode."""
    t = get_tokens(mode)
    css_vars = (
        ":root {\n"
        f"  --edu-bg: {t['bg']};\n"
        f"  --edu-surface: {t['surface']};\n"
        f"  --edu-surface-alt: {t['surface_alt']};\n"
        f"  --edu-sidebar-bg: {t['sidebar_bg']};\n"
        f"  --edu-border: {t['border']};\n"
        f"  --edu-border-strong: {t['border_strong']};\n"
        f"  --edu-text: {t['text']};\n"
        f"  --edu-text-muted: {t['text_muted']};\n"
        f"  --edu-brand: {t['brand']};\n"
        f"  --edu-brand-hover: {t['brand_hover']};\n"
        f"  --edu-brand-soft: {t['brand_soft']};\n"
        f"  --edu-accent: {t['accent']};\n"
        f"  --edu-accent-soft: {t['accent_soft']};\n"
        f"  --edu-success: {t['success']};\n"
        f"  --edu-success-soft: {t['success_soft']};\n"
        f"  --edu-warning: {t['warning']};\n"
        f"  --edu-warning-soft: {t['warning_soft']};\n"
        f"  --edu-danger: {t['danger']};\n"
        f"  --edu-danger-soft: {t['danger_soft']};\n"
        f"  --edu-info: {t['info']};\n"
        f"  --edu-info-soft: {t['info_soft']};\n"
        f"  --edu-shadow: {t['shadow']};\n"
        "}\n"
    )
    base_css = _CSS_PATH.read_text(encoding="utf-8") if _CSS_PATH.exists() else ""
    st.markdown(f"<style>\n{css_vars}\n{base_css}\n</style>", unsafe_allow_html=True)


def style_plotly_chart(
    fig: Any,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    mode: Optional[str] = None,
    height: Optional[int] = None,
) -> Any:
    """
    Apply our shared WCAG-AA Plotly chart template (adapting cleanly to Light and Dark mode)
    without modifying any `src/` business logic.
    """
    t = get_tokens(mode)
    title_cfg: Dict[str, Any] = {}
    if title:
        full_title = f"<b>{title}</b>" + (f"<br><span style='font-size:12px;color:{t['text_muted']}'>{subtitle}</span>" if subtitle else "")
        title_cfg = {"text": full_title, "x": 0.0, "xanchor": "left"}

    layout_kwargs: Dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            "color": t["text"],
            "size": 12,
        },
        "title_font": {"size": 15, "color": t["text"]},
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": t["text_muted"], "size": 11},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
        "hoverlabel": {
            "bgcolor": t["surface"],
            "bordercolor": t["border_strong"],
            "font": {"color": t["text"], "size": 12},
        },
        "margin": {"l": 28, "r": 20, "t": 56 if title else 28, "b": 32},
    }
    if title_cfg:
        layout_kwargs["title"] = title_cfg
    if height is not None:
        layout_kwargs["height"] = int(height)

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor=t["grid"],
        zerolinecolor=t["grid"],
        tickfont={"color": t["text_muted"]},
        title_font={"color": t["text"]},
        showline=False,
    )
    fig.update_yaxes(
        gridcolor=t["grid"],
        zerolinecolor=t["grid"],
        tickfont={"color": t["text_muted"]},
        title_font={"color": t["text"]},
        showline=False,
    )
    return fig
