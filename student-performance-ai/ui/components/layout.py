"""
ui/components/layout.py - Unified Navigation Shell, Sidebar & Top Bar for Edu Track AI.
"""

from __future__ import annotations

import html
from typing import Any, Callable, Dict, List, Optional, Tuple

import streamlit as st

try:
    from ui.components.primitives import status_chip
    from ui.theme import brand_logo_svg, get_theme_mode, set_theme_mode
except ImportError:
    from components.primitives import status_chip
    from theme import brand_logo_svg, get_theme_mode, set_theme_mode


def render_grouped_sidebar(
    auth_user: Dict[str, Any],
    nav_groups: List[Tuple[str, List[Tuple[str, str]]]],
    on_logout: Callable[[], None],
    context_lines: Optional[List[str]] = None,
) -> str:
    """
    Render unified grouped sidebar navigation with brand emblem, role badge,
    active-page highlight, Light/Dark mode toggle, and bottom user card + logout.
    """
    user_dict = auth_user if isinstance(auth_user, dict) else {}
    role = str(user_dict.get("role") or "Student")
    full_name = str(user_dict.get("full_name") or user_dict.get("username") or "User")
    all_pages = [page for _, items in nav_groups for page, _ in items]
    state_key = f"edu_active_nav_{role}"
    if all_pages and st.session_state.get(state_key) not in all_pages:
        st.session_state[state_key] = all_pages[0]

    active_page = st.session_state.get(state_key, all_pages[0] if all_pages else "")

    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:10px;padding:4px 0 12px 0;border-bottom:1px solid var(--edu-border);margin-bottom:12px;">
                {brand_logo_svg(size=36)}
                <div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:800;font-size:1.05rem;line-height:1.15;">Edu Track AI</div>
                    <div style="font-size:0.75rem;color:var(--edu-text-muted);">Academic Analytics</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for group_label, items in nav_groups:
            st.caption(group_label.upper())
            for page_name, icon in items:
                is_active = page_name == active_page
                if st.button(
                    f"{icon}  {page_name}",
                    key=f"nav_btn_{role}_{page_name}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state[state_key] = page_name
                    st.rerun()

        st.markdown("---")
        mode = get_theme_mode()
        next_label = "🌙 Switch to Dark Mode" if mode == "light" else "☀️ Switch to Light Mode"
        if st.button(next_label, key=f"theme_toggle_{role}", use_container_width=True):
            set_theme_mode("dark" if mode == "light" else "light")
            st.rerun()

        if context_lines:
            st.markdown("---")
            for line in context_lines:
                st.caption(line)

        st.markdown("---")
        st.markdown(
            f"""
            <div class="edu-card" style="padding:12px;margin-bottom:8px;">
                <div style="font-weight:700;font-size:0.9rem;">{html.escape(full_name)}</div>
                <div style="margin-top:4px;">{status_chip(role, variant="brand")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚪 Sign Out", key=f"logout_btn_{role}", use_container_width=True):
            on_logout()

    return str(st.session_state.get(state_key, active_page))


def render_top_bar(
    page_title: str,
    breadcrumb: str,
    role: str,
    user_name: str,
    alerts_count: int = 0,
) -> None:
    """Render consistent top bar with page title, breadcrumb, alert badge, and profile chip."""
    alert_chip = (
        status_chip(f"⚠ {int(alerts_count)} Priority Alerts", variant="warning")
        if alerts_count > 0
        else status_chip("● All Systems Normal", variant="success")
    )
    st.markdown(
        f"""
        <div class="edu-topbar">
            <div class="edu-topbar-left">
                <div>
                    <div class="edu-breadcrumb">{html.escape(breadcrumb)}</div>
                    <h1 class="edu-page-title">{html.escape(page_title)}</h1>
                </div>
            </div>
            <div class="edu-topbar-right">
                {alert_chip}
                {status_chip(role, variant="brand")}
                {status_chip(user_name, variant="info")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
