"""
ui/pages/login.py - Split-Screen Institutional Login Page for Edu Track AI.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, MutableMapping, Optional, Tuple

import streamlit as st

MAX_LOGIN_ATTEMPTS: int = 3
LOCKOUT_DURATION_SECONDS: float = 180.0
_LOCKOUT_GUARD = threading.Lock()
_USER_LOCKOUT_STORE: Dict[str, Dict[str, float]] = {}


def format_lockout_remaining(seconds: float) -> str:
    """Format remaining lockout duration as e.g. '2m 45s' or '45s'."""
    total = max(1, int(seconds) + (1 if seconds % 1 > 0 else 0))
    mins, secs = divmod(total, 60)
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def get_login_lockout_remaining(
    state: MutableMapping[str, Any],
    username: str = "",
    now_ts: Optional[float] = None,
) -> float:
    """Return remaining lockout seconds for the current session or normalized username."""
    now = time.time() if now_ts is None else float(now_ts)
    session_until = float(state.get("login_lockout_until", 0.0) or 0.0)
    norm_user = username.strip().lower()
    user_until = 0.0
    if norm_user:
        with _LOCKOUT_GUARD:
            entry = _USER_LOCKOUT_STORE.get(norm_user)
            if entry:
                user_until = float(entry.get("lock_until", 0.0) or 0.0)
                if user_until <= now:
                    _USER_LOCKOUT_STORE.pop(norm_user, None)
                    user_until = 0.0
    until = max(session_until, user_until)
    return max(0.0, until - now)


def record_failed_login_attempt(
    state: MutableMapping[str, Any],
    username: str = "",
    now_ts: Optional[float] = None,
) -> Tuple[bool, int, float]:
    """
    Record a failed login attempt for both the session and username.

    Returns (is_locked, attempts_remaining, lockout_seconds_remaining).
    Locks for LOCKOUT_DURATION_SECONDS (180s / 3 minutes) after MAX_LOGIN_ATTEMPTS (3) failures.
    """
    now = time.time() if now_ts is None else float(now_ts)
    norm_user = username.strip().lower()

    session_fails = int(state.get("login_failed_attempts", 0) or 0) + 1
    user_fails = 0
    if norm_user:
        with _LOCKOUT_GUARD:
            entry = _USER_LOCKOUT_STORE.setdefault(norm_user, {"fails": 0, "lock_until": 0.0})
            user_fails = int(entry.get("fails", 0)) + 1
            entry["fails"] = user_fails

    effective_fails = max(session_fails, user_fails)
    if effective_fails >= MAX_LOGIN_ATTEMPTS:
        lock_until = now + LOCKOUT_DURATION_SECONDS
        state["login_lockout_until"] = lock_until
        state["login_failed_attempts"] = 0
        if norm_user:
            with _LOCKOUT_GUARD:
                _USER_LOCKOUT_STORE[norm_user] = {"fails": 0, "lock_until": lock_until}
        return True, 0, LOCKOUT_DURATION_SECONDS

    state["login_failed_attempts"] = session_fails
    return False, MAX_LOGIN_ATTEMPTS - effective_fails, 0.0


def clear_login_lockout(state: MutableMapping[str, Any], username: str = "") -> None:
    """Reset failed attempt counters and lockout timestamps after a successful login."""
    state["login_failed_attempts"] = 0
    state["login_lockout_until"] = 0.0
    norm_user = username.strip().lower()
    if norm_user:
        with _LOCKOUT_GUARD:
            _USER_LOCKOUT_STORE.pop(norm_user, None)


def _audit_auth_event(
    action: str,
    actor: str,
    target: str,
    db_path: Path,
    actor_role: str = "Anonymous",
) -> None:
    """Safely record authentication/RBAC events to audit_logs without ever storing secrets."""
    try:
        from src.db import log_audit_event
        log_audit_event(
            actor_username=actor or "anonymous",
            actor_role=actor_role,
            action=action,
            target=target,
            db_path=db_path,
        )
    except Exception:
        pass

try:
    from ui.chatbot import render_role_chatbot
    from ui.components.primitives import info_callout, status_chip
    from ui.theme import brand_logo_svg, get_theme_mode, set_theme_mode
except ImportError:
    from chatbot import render_role_chatbot
    from components.primitives import info_callout, status_chip
    from theme import brand_logo_svg, get_theme_mode, set_theme_mode


_ROLE_META = {
    "Admin": {
        "heading": "Administrator Portal",
        "desc": "Institution-wide analytics, user & RBAC governance, CSV imports, and system health.",
        "allowed": ("Admin",),
        "demo_email": "admin@edutrack.local",
        "demo_pwd": "AdminPass@123",
    },
    "Staff / Faculty": {
        "heading": "Faculty & Advisor Portal",
        "desc": "Section attendance, Mid-Sem / End-Sem / CCA grading, interventions, and risk radar.",
        "allowed": ("Teacher", "Admin"),
        "demo_email": "teacher.sec@edutrack.local",
        "demo_pwd": "TeacherPass@123",
    },
    "Student": {
        "heading": "Student & Guardian Portal",
        "desc": "Personal attendance, marks forecast, projects, PDF resources & read-only guardian view.",
        "allowed": ("Student", "Parent", "Guardian"),
        "demo_email": "aarav.sharma@edutrack.local",
        "demo_pwd": "StudentPass@123",
    },
}


def render_split_login_page(
    verify_credentials_fn: Callable[[str, str, Path], Optional[Dict[str, Any]]],
    complete_login_fn: Callable[[Dict[str, Any]], None],
    db_path: Path,
) -> None:
    """Render a calm, responsive split-screen login experience with Argon2id verification."""
    st.markdown(
        "<style>section[data-testid='stSidebar'] { display: none !important; }</style>",
        unsafe_allow_html=True,
    )

    # Top bar with theme toggle
    top_l, top_r = st.columns([4, 1])
    with top_r:
        mode = get_theme_mode()
        if st.button("🌙 Dark" if mode == "light" else "☀️ Light", key="login_theme_toggle", use_container_width=True):
            set_theme_mode("dark" if mode == "light" else "light")
            st.rerun()

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.markdown(
            f"""
            <div class="edu-card" style="padding:28px;border-top:4px solid var(--edu-brand);background:linear-gradient(160deg, var(--edu-surface) 0%, var(--edu-surface-alt) 100%);">
                <div style="display:flex;align-items:center;gap:14px;margin-bottom:16px;">
                    {brand_logo_svg(size=52)}
                    <div>
                        <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.72rem;font-weight:800;line-height:1.15;letter-spacing:-0.02em;">
                            Edu Track AI
                        </div>
                        <div style="color:var(--edu-text-muted);font-size:0.9rem;font-weight:500;">
                            Institutional Academic Analytics &amp; Student Support
                        </div>
                    </div>
                </div>
                <p style="font-size:0.96rem;line-height:1.62;color:var(--edu-text-muted);margin-bottom:18px;">
                    Early-warning decision support, cohort telemetry, and personalized study guidance—built
                    with strict student-data isolation and Argon2id security.
                </p>
                <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:20px;">
                    {status_chip("Early-Warning ML", variant="brand")}
                    {status_chip("Role-Based Privacy", variant="success")}
                    {status_chip("Personal Study & PDF Hub", variant="info")}
                </div>
                <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;">
                    <div class="edu-card" style="background:var(--edu-surface);margin:0;padding:14px;">
                        <div style="font-weight:700;font-size:0.92rem;margin-bottom:4px;">🎓 Students &amp; Guardians</div>
                        <div style="font-size:0.84rem;color:var(--edu-text-muted);">
                            View marks, attendance, projects, What-If projections, target goals, and upload study PDFs.
                        </div>
                    </div>
                    <div class="edu-card" style="background:var(--edu-surface);margin:0;padding:14px;">
                        <div style="font-weight:700;font-size:0.92rem;margin-bottom:4px;">👨‍🏫 Faculty &amp; Advisors</div>
                        <div style="font-size:0.84rem;color:var(--edu-text-muted);">
                            Spot at-risk learners early, log attendance and marks, and track intervention outcomes.
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        info_callout(
            "info",
            "Human-in-the-Loop Decision Support: Predictions and risk flags assist mentoring—never punitive or final judgments.",
        )

    with right_col:
        with st.container(border=True):
            st.markdown("#### Sign in to your portal")
            st.caption("Select your role and enter your institutional credentials.")

            st.session_state.setdefault("login_role_toggle", "Admin")
            t1, t2, t3 = st.columns(3)
            for col_w, label in ((t1, "Admin"), (t2, "Staff / Faculty"), (t3, "Student")):
                with col_w:
                    if st.button(
                        label,
                        key=f"toggle_login_{label.replace(' ', '_').replace('/', '_')}",
                        type="primary" if st.session_state["login_role_toggle"] == label else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["login_role_toggle"] = label
                        st.rerun()

            active_role = st.session_state["login_role_toggle"]
            meta = _ROLE_META[active_role]
            st.markdown(f"**{meta['heading']}**")
            st.caption(meta["desc"])

            page_lock_rem = get_login_lockout_remaining(st.session_state)
            if page_lock_rem > 0:
                st.error(
                    f"🔒 Login temporarily locked after {MAX_LOGIN_ATTEMPTS} failed attempts. "
                    f"Please wait **{format_lockout_remaining(page_lock_rem)}** before trying again."
                )

            with st.form(f"login_form_{active_role}", clear_on_submit=False):
                u_input = st.text_input(
                    "Email / Username",
                    placeholder=f"e.g. {meta['demo_email']}",
                    disabled=page_lock_rem > 0,
                )
                p_input = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                    disabled=page_lock_rem > 0,
                )
                if st.form_submit_button(
                    "Sign In",
                    type="primary",
                    use_container_width=True,
                    disabled=page_lock_rem > 0,
                ):
                    now_ts = time.time()
                    rem = get_login_lockout_remaining(st.session_state, username=u_input, now_ts=now_ts)
                    if rem > 0:
                        st.error(
                            f"🔒 Too many failed attempts. Please wait **{format_lockout_remaining(rem)}** before trying again."
                        )
                    else:
                        from src.security.rate_limit import get_app_rate_limiter
                        from src.security.sanitization import validate_login_inputs

                        try:
                            clean_ident, clean_pwd = validate_login_inputs(u_input, p_input)
                        except ValueError as val_err:
                            st.warning(str(val_err))
                            clean_ident, clean_pwd = "", ""

                        if clean_ident and clean_pwd:
                            rl = get_app_rate_limiter().check(
                                f"login_burst:{clean_ident.lower()}",
                                max_calls=10,
                                window_seconds=60.0,
                                now_ts=now_ts,
                            )
                            if not rl.allowed:
                                _audit_auth_event(
                                    "Login Rate Limit (429)",
                                    actor=clean_ident.lower(),
                                    target=active_role,
                                    db_path=db_path,
                                )
                                st.error(f"⏳ {rl.message}")
                            else:
                                user = verify_credentials_fn(clean_ident, clean_pwd, db_path)
                                if not user:
                                    locked, attempts_left, lock_rem = record_failed_login_attempt(
                                        st.session_state, username=clean_ident, now_ts=now_ts
                                    )
                                    safe_actor = clean_ident.lower()
                                    _audit_auth_event(
                                        "Login Lockout Triggered" if locked else "Login Failed",
                                        actor=safe_actor,
                                        target=f"{active_role} (180s)" if locked else active_role,
                                        db_path=db_path,
                                    )
                                    if locked:
                                        st.error(
                                            f"🔒 Too many failed sign-in attempts ({MAX_LOGIN_ATTEMPTS}/{MAX_LOGIN_ATTEMPTS}). "
                                            f"Login locked for **{format_lockout_remaining(lock_rem)}**."
                                        )
                                        st.rerun()
                                    else:
                                        st.error(
                                            f"Invalid email/username or password. "
                                            f"{attempts_left} attempt(s) remaining before a 3-minute lockout."
                                        )
                                elif user["role"] not in meta["allowed"]:
                                    _audit_auth_event(
                                        "Unauthorized Role Login Attempt",
                                        actor=str(user.get("username") or "unknown"),
                                        target=f"{user['role']}->{active_role}",
                                        db_path=db_path,
                                    )
                                    st.error(f"Account role '{user['role']}' is not authorized for {active_role}.")
                                else:
                                    clear_login_lockout(st.session_state, username=clean_ident)
                                    _audit_auth_event(
                                        "Login Success",
                                        actor=str(user.get("username") or "unknown"),
                                        target=str(user.get("role") or active_role),
                                        db_path=db_path,
                                    )
                                    complete_login_fn(user)
                                    st.toast(f"Signed in as {user['full_name']}", icon="✅")
                                    st.rerun()

            with st.expander("🔑 Local Demo Credentials (Localhost Only)", expanded=False):
                st.caption(f"Email / Username: `{meta['demo_email']}` • Password: `{meta['demo_pwd']}`")
                if active_role == "Student":
                    st.caption("High-Risk Student Demo (`STU216`): `ishaan.verma@edutrack.local` / `StudentPass@123`")

    with st.expander("💬 Portal Assistant (Pre-Login Help)", expanded=False):
        render_role_chatbot(
            scope_key="login",
            title="Edu Track AI — Portal Assistant",
            subtitle="Ask about login roles, capabilities, or how decision-support predictions work.",
            system_instruction=(
                "You are the Edu Track AI Portal Assistant on the public login page. "
                "Explain role access (Admin, Staff/Faculty, Student) and human-in-the-loop principles. "
                "Never reveal private student records or internal secrets."
            ),
            context_summary="Unauthenticated split login page with Admin, Staff/Faculty, and Student tabs.",
            starter_prompts=[
                "Which role should I log in with?",
                "How does Edu Track AI use risk predictions?",
            ],
        )

    with st.expander("🔒 Privacy Policy & Institutional Data Governance", expanded=False):
        try:
            from ui.pages.onboarding_and_privacy import render_privacy_policy_view
        except ImportError:
            from pages.onboarding_and_privacy import render_privacy_policy_view
        render_privacy_policy_view(embedded=True)


def render_personal_entry_page(
    verify_credentials_fn: Callable[[str, str, Path], Optional[Dict[str, Any]]],
    complete_login_fn: Callable[[Dict[str, Any]], None],
    db_path: Path,
) -> None:
    """
    Render the Personal Study Workspace entry screen:
    - Instant one-click 'Continue to My Study Workspace' local profile mode
    - Optional personal account sign-in (Argon2id verified)
    """
    st.markdown(
        "<style>section[data-testid='stSidebar'] { display: none !important; }</style>",
        unsafe_allow_html=True,
    )

    _, top_r = st.columns([4, 1])
    with top_r:
        mode = get_theme_mode()
        if st.button("🌙 Dark" if mode == "light" else "☀️ Light", key="personal_entry_theme_toggle", use_container_width=True):
            set_theme_mode("dark" if mode == "light" else "light")
            st.rerun()

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.markdown(
            f"""
            <div style="padding:12px 4px 16px 4px;">
                <div style="display:flex;align-items:center;gap:12px;margin-bottom:14px;">
                    {brand_logo_svg(size=44)}
                    <div>
                        <div style="font-size:1.45rem;font-weight:800;letter-spacing:-0.02em;color:var(--edu-text);">Edu Track AI</div>
                        <div style="font-size:0.84rem;color:var(--edu-muted);font-weight:500;">Personalized AI Study Planning Agent</div>
                    </div>
                </div>
                <h1 style="font-size:2.05rem;line-height:1.18;margin:0 0 12px 0;color:var(--edu-text);">
                    Your focused, AI-guided study workspace.
                </h1>
                <p style="font-size:1rem;line-height:1.6;color:var(--edu-muted);margin:0 0 18px 0;">
                    Plan every study session around your target exam, daily hour budget, weak topics,
                    adaptive weekly timetable, practice lab, and 1-on-1 Gemini study coach.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        info_callout(
            "What's inside your Personal Study Workspace",
            "Today's Study Plan & focus checklist, Subject Mastery & ML readiness forecast, "
            "Smart Timetable & What-If simulator, Practice & Code Lab, and your 1-on-1 Gemini Study Coach.",
            tone="info",
        )

    with right_col:
        with st.container(border=True):
            st.markdown("### 🚀 Personal Study Workspace")
            st.caption("Jump straight into your personalized study planner with local SQLite / PostgreSQL persistence.")

            local_name = st.text_input(
                "Your Name (optional)",
                value=st.session_state.get("preferred_local_name", "Self-Directed Learner"),
                key="instant_workspace_name",
                placeholder="e.g., Shubham",
            )
            if st.button(
                "Continue to My Study Workspace →",
                type="primary",
                use_container_width=True,
                key="btn_continue_local_workspace",
            ):
                clean_name = (local_name or "").strip() or "Self-Directed Learner"
                st.session_state["preferred_local_name"] = clean_name
                local_user = {
                    "id": 0,
                    "username": "local_learner",
                    "role": "Learner",
                    "full_name": clean_name,
                    "student_id": "LOCAL_LEARNER",
                    "is_active": True,
                    "workspace_mode": "local",
                }
                _audit_auth_event("Personal Workspace Entry", actor="local_learner", target="LocalProfile", db_path=db_path, actor_role="Learner")
                complete_login_fn(local_user)
                st.toast(f"Welcome to your study workspace, {clean_name}!", icon="🎯")
                st.rerun()

            st.divider()
            with st.expander("🔐 Sign In to Personal Account (Optional)", expanded=False):
                page_lock_rem = get_login_lockout_remaining(st.session_state)
                if page_lock_rem > 0:
                    st.error(
                        f"🔒 Login temporarily locked due to repeated failed attempts. "
                        f"Try again in **{format_lockout_remaining(page_lock_rem)}**."
                    )

                with st.form("personal_account_login_form", clear_on_submit=False):
                    u_input = st.text_input(
                        "Email / Username",
                        placeholder="e.g. aarav.sharma@edutrack.local",
                        disabled=page_lock_rem > 0,
                    )
                    p_input = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter your password",
                        disabled=page_lock_rem > 0,
                    )
                    if st.form_submit_button(
                        "Sign In with Account",
                        use_container_width=True,
                        disabled=page_lock_rem > 0,
                    ):
                        now_ts = time.time()
                        rem = get_login_lockout_remaining(st.session_state, username=u_input, now_ts=now_ts)
                        if rem > 0:
                            st.error(
                                f"🔒 Too many failed attempts. Please wait **{format_lockout_remaining(rem)}**."
                            )
                        else:
                            from src.security.rate_limit import get_app_rate_limiter
                            from src.security.sanitization import validate_login_inputs

                            try:
                                clean_ident, clean_pwd = validate_login_inputs(u_input, p_input)
                            except ValueError as val_err:
                                st.warning(str(val_err))
                                clean_ident, clean_pwd = "", ""

                            if clean_ident and clean_pwd:
                                rl = get_app_rate_limiter().check(
                                    f"login_burst:{clean_ident.lower()}",
                                    max_calls=10,
                                    window_seconds=60.0,
                                    now_ts=now_ts,
                                )
                                if not rl.allowed:
                                    st.error(f"⏳ {rl.message}")
                                else:
                                    user = verify_credentials_fn(clean_ident, clean_pwd, db_path)
                                    if not user:
                                        locked, attempts_left, lock_rem = record_failed_login_attempt(
                                            st.session_state, username=clean_ident, now_ts=now_ts
                                        )
                                        _audit_auth_event(
                                            "Login Lockout Triggered" if locked else "Login Failed",
                                            actor=clean_ident.lower(),
                                            target="PersonalAccount",
                                            db_path=db_path,
                                        )
                                        if locked:
                                            st.error(
                                                f"🔒 Too many failed attempts. Locked for **{format_lockout_remaining(lock_rem)}**."
                                            )
                                            st.rerun()
                                        else:
                                            st.error(
                                                f"Invalid email/username or password. {attempts_left} attempt(s) remaining."
                                            )
                                    else:
                                        clear_login_lockout(st.session_state, username=clean_ident)
                                        _audit_auth_event(
                                            "Login Success",
                                            actor=str(user.get("username") or "learner"),
                                            target="PersonalAccount",
                                            db_path=db_path,
                                            actor_role="Learner",
                                        )
                                        complete_login_fn(user)
                                        st.toast(f"Signed in as {user['full_name']}", icon="✅")
                                        st.rerun()
                st.caption("Local demo account: `aarav.sharma@edutrack.local` / `StudentPass@123`")
