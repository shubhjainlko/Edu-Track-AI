"""
ui/login_page.py - Split Spotlight Email Login, Sign-Up & Demo Entry Page for EduTrack AI.

Implements a calm dark-glass two-column Split Spotlight layout tailored for an
individual self-directed learner, with WCAG AA contrast and html.escape safety.
"""

from __future__ import annotations

import html
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import streamlit as st

try:
    from src.auth import (
        authenticate_email_learner,
        record_login_event,
        register_email_learner,
        seed_demo_learner_account,
        validate_email_address,
    )
    from src.learner_profile import TARGET_GOALS
    from ui.pages.login import (
        MAX_LOGIN_ATTEMPTS,
        clear_login_lockout,
        format_lockout_remaining,
        get_login_lockout_remaining,
        record_failed_login_attempt,
    )
    from ui.theme import brand_logo_svg
except ImportError:
    from auth import (
        authenticate_email_learner,
        record_login_event,
        register_email_learner,
        seed_demo_learner_account,
        validate_email_address,
    )
    from learner_profile import TARGET_GOALS
    from pages.login import (
        MAX_LOGIN_ATTEMPTS,
        clear_login_lockout,
        format_lockout_remaining,
        get_login_lockout_remaining,
        record_failed_login_attempt,
    )
    from theme import brand_logo_svg

DAILY_STUDY_QUOTES: Tuple[Tuple[str, str], ...] = (
    ("Start with just 10 minutes. You've got this.", "Small daily sprints beat last-minute cramming."),
    ("Consistency turns hard topics into muscle memory.", "Use +1/+3/+7 spaced repetition to lock in key formulas."),
    ("What gets measured gets mastered.", "Take a 5-question recall quiz right after finishing a chapter."),
    ("Small daily sprints beat last-minute cramming.", "Begin with a 25-minute Deep Work block on your #1 weak topic."),
    ("Focus on your highest-leverage gap first.", "Let your AI planner prioritize topics with the largest target gap."),
)


def get_daily_motivation_quote(ref_date: Optional[date] = None) -> Tuple[str, str]:
    """Return a deterministic rotating daily study motivation quote and micro-tip."""
    d = ref_date or date.today()
    idx = d.toordinal() % len(DAILY_STUDY_QUOTES)
    return DAILY_STUDY_QUOTES[idx]


_LOGIN_PAGE_CSS = """
<style>
section[data-testid="stSidebar"],
[data-testid="collapsedControl"],
header[data-testid="stHeader"] {
    display: none !important;
}
.stApp {
    background:
        radial-gradient(circle at 12% 14%, rgba(20, 184, 166, 0.22) 0%, transparent 40%),
        radial-gradient(circle at 86% 86%, rgba(99, 102, 241, 0.22) 0%, transparent 44%),
        linear-gradient(155deg, #060d17 0%, #09121e 52%, #0b1120 100%) !important;
    color: #f8fafc !important;
}
.block-container {
    max-width: 1140px !important;
    padding-top: 2.2rem !important;
    padding-bottom: 2rem !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp label {
    color: #f8fafc !important;
}
.stApp [data-testid="stCaptionContainer"] {
    color: #94a3b8 !important;
}
.et-brand-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 22px;
}
.et-brand-badge {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, #2dd4bf 0%, #38bdf8 48%, #6366f1 100%);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 10px 24px rgba(45, 212, 191, 0.24);
    flex-shrink: 0;
}
.et-brand-name {
    font-size: 1.24rem;
    font-weight: 800;
    color: #ffffff !important;
    letter-spacing: -0.02em;
}
.et-hero-title {
    font-size: clamp(2.15rem, 3.8vw, 3.15rem);
    font-weight: 800 !important;
    line-height: 1.08;
    letter-spacing: -0.03em;
    color: #ffffff !important;
    margin: 0 0 14px 0;
}
.et-hero-accent {
    display: inline-block;
    color: #2dd4bf;
    background: linear-gradient(90deg, #10b981 0%, #2dd4bf 55%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.et-hero-sub {
    font-size: 1.06rem;
    line-height: 1.55;
    color: #cbd5e1 !important;
    max-width: 470px;
    margin: 0 0 20px 0;
}
.et-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 18px;
}
.et-hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #f8fafc !important;
    font-size: 0.86rem;
    font-weight: 600;
}
.et-social-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 22px;
}
.et-avatar-stack {
    display: inline-flex;
    align-items: center;
}
.et-avatar {
    width: 28px;
    height: 28px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.74rem;
    font-weight: 800;
    color: #042115;
    border: 2px solid #09121e;
    margin-left: -6px;
}
.et-avatar:first-child {
    margin-left: 0;
}
.et-social-text {
    font-size: 0.88rem;
    color: #94a3b8 !important;
    font-weight: 500;
}
.et-spotlight-stage {
    position: relative;
    max-width: 500px;
    margin-top: 6px;
}
.et-spotlight-row {
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 14px;
    align-items: end;
}
.et-float-card {
    background: rgba(23, 31, 44, 0.84);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 18px;
    padding: 16px 18px;
    box-shadow: 0 18px 40px rgba(2, 6, 23, 0.45);
}
.et-float-label {
    font-size: 0.8rem;
    color: #94a3b8 !important;
    font-weight: 600;
    margin-bottom: 6px;
}
.et-float-value {
    font-size: 1.35rem;
    font-weight: 800;
    color: #ffffff !important;
    line-height: 1.2;
}
.et-progress-track {
    width: 100%;
    height: 7px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.18);
    overflow: hidden;
    margin-top: 12px;
}
.et-progress-fill {
    width: 60%;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #10b981 0%, #2dd4bf 55%, #38bdf8 100%);
}
.et-coach-card {
    background: rgba(23, 31, 44, 0.92);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 18px;
    padding: 16px 18px;
    margin: -10px auto 0 36px;
    max-width: 310px;
    box-shadow: 0 22px 45px rgba(2, 6, 23, 0.55);
}
.et-coach-quote {
    font-size: 0.98rem;
    font-weight: 700;
    line-height: 1.4;
    color: #f8fafc !important;
    margin: 0;
}
.et-coach-tip {
    font-size: 0.78rem;
    color: #94a3b8 !important;
    margin-top: 6px;
}
@media (max-width: 640px) {
    .et-spotlight-row {
        grid-template-columns: 1fr;
    }
    .et-coach-card {
        margin: 12px 0 0 0;
        max-width: 100%;
    }
}
/* Right-hand Split Spotlight auth card */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(17, 24, 39, 0.78) !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 22px !important;
    padding: 10px 12px 14px 12px !important;
    color: #f8fafc !important;
    box-shadow: 0 24px 60px rgba(2, 6, 23, 0.65) !important;
    backdrop-filter: blur(18px);
}
[data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}
/* Segmented pill st.tabs */
[data-baseweb="tab-list"] {
    background: #090e17 !important;
    border: 1px solid rgba(148, 163, 184, 0.14) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    margin-bottom: 10px !important;
}
[data-baseweb="tab"] {
    flex: 1 1 0% !important;
    justify-content: center !important;
    text-align: center !important;
    border-radius: 9px !important;
    padding: 8px 10px !important;
    background: transparent !important;
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
}
[data-baseweb="tab"] p,
[data-baseweb="tab"] span {
    color: #cbd5e1 !important;
    margin: 0 !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    background: #263141 !important;
    color: #ffffff !important;
    box-shadow: 0 2px 8px rgba(2, 6, 23, 0.35) !important;
}
[data-baseweb="tab"][aria-selected="true"] p,
[data-baseweb="tab"][aria-selected="true"] span {
    color: #ffffff !important;
    font-weight: 700 !important;
}
[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] {
    display: none !important;
}
/* Sleek dark inputs */
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="select"] > div {
    background-color: rgba(22, 31, 45, 0.92) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    color: #f8fafc !important;
    border-radius: 10px !important;
    min-height: 44px !important;
}
[data-baseweb="input"]:focus-within,
[data-baseweb="base-input"]:focus-within,
[data-baseweb="select"] > div:focus-within {
    border-color: #2dd4bf !important;
    box-shadow: 0 0 0 1px rgba(45, 212, 191, 0.35) !important;
}
[data-baseweb="input"] input,
[data-baseweb="base-input"] input {
    color: #f8fafc !important;
    -webkit-text-fill-color: #f8fafc !important;
    font-size: 0.95rem !important;
}
[data-baseweb="input"] input::placeholder {
    color: #94a3b8 !important;
    opacity: 1 !important;
}
/* Emerald primary button */
[data-testid="stFormSubmitButton"] button[kind="primary"],
.stButton button[kind="primary"] {
    background: linear-gradient(135deg, #18b777 0%, #10b981 100%) !important;
    color: #042115 !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 44px !important;
    font-weight: 800 !important;
    font-size: 0.96rem !important;
}
[data-testid="stFormSubmitButton"] button[kind="primary"] p,
.stButton button[kind="primary"] p {
    color: #042115 !important;
    font-weight: 800 !important;
}
[data-testid="stFormSubmitButton"] button[kind="primary"]:hover,
.stButton button[kind="primary"]:hover {
    filter: brightness(1.06);
}
/* Dashed Try instant demo secondary button */
.stButton button[kind="secondary"] {
    background: rgba(15, 23, 42, 0.45) !important;
    color: #38bdf8 !important;
    border: 1px dashed rgba(99, 102, 241, 0.55) !important;
    border-radius: 10px !important;
    min-height: 44px !important;
    font-weight: 700 !important;
}
.stButton button[kind="secondary"] p {
    color: #38bdf8 !important;
    font-weight: 700 !important;
}
.stButton button[kind="secondary"]:hover {
    background: rgba(56, 189, 248, 0.1) !important;
    border-color: #38bdf8 !important;
    color: #ffffff !important;
}
</style>
"""


def build_login_hero_html() -> str:
    """Return escaped flush-left HTML markup for the Split Spotlight hero column."""
    quote, tip = get_daily_motivation_quote()
    safe_quote = html.escape(quote, quote=True)
    safe_tip = html.escape(tip, quote=True)

    raw_html = f"""
<div style="padding: 6px 8px 12px 0;">
<div class="et-brand-row">
<span class="et-brand-badge">{brand_logo_svg(size=24)}</span>
<span class="et-brand-name">EduTrack AI</span>
</div>
<h1 class="et-hero-title">Study smarter.<br><span class="et-hero-accent">Stress less.</span></h1>
<p class="et-hero-sub">Your AI planner, coach and practice lab in one calm place.</p>
<div class="et-pill-row">
<span class="et-hero-pill">📅 Daily plan</span>
<span class="et-hero-pill">🎯 Weak-topic radar</span>
<span class="et-hero-pill">🤖 AI coach</span>
</div>
<div class="et-social-row">
<div class="et-avatar-stack">
<span class="et-avatar" style="background:#5eead4;">A</span>
<span class="et-avatar" style="background:#7dd3fc;">R</span>
<span class="et-avatar" style="background:#a5b4fc;">S</span>
<span class="et-avatar" style="background:#93c5fd;">+</span>
</div>
<span class="et-social-text">Made for students who want less chaos</span>
</div>
<div class="et-spotlight-stage">
<div class="et-spotlight-row">
<div class="et-float-card">
<div class="et-float-label">Today's focus</div>
<div class="et-float-value">3 / 5 done</div>
<div class="et-progress-track"><div class="et-progress-fill"></div></div>
</div>
<div class="et-float-card">
<div class="et-float-label">Streak</div>
<div class="et-float-value">🔥 12 days</div>
</div>
</div>
<div class="et-coach-card">
<div class="et-float-label">Coach says</div>
<p class="et-coach-quote">{safe_quote}</p>
<div class="et-coach-tip">{safe_tip}</div>
</div>
</div>
</div>
"""
    return "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())


def _launch_instant_demo(complete_login_fn: Callable[[Dict[str, Any]], None], db_path: Path, custom_name: str = "") -> None:
    """Seed/resolve demo learner account, log demo event, and enter workspace."""
    try:
        seeded = seed_demo_learner_account(db_path=db_path)
        demo_user = dict(seeded.get("user") or {})
        demo_user.setdefault("role", "Learner")
        demo_user.setdefault("email", demo_user.get("username", "demo@edutrack.ai"))
        if custom_name.strip():
            demo_user["full_name"] = custom_name.strip()
        demo_user["workspace_mode"] = "demo"
    except Exception:
        demo_user = {
            "id": 0,
            "username": "demo@edutrack.ai",
            "email": "demo@edutrack.ai",
            "role": "Learner",
            "full_name": custom_name.strip() or "Demo Learner",
            "student_id": None,
            "is_active": True,
            "workspace_mode": "demo",
        }
    try:
        record_login_event(
            email=str(demo_user.get("email") or "demo@edutrack.ai"),
            user_name=str(demo_user.get("full_name") or "Demo Learner"),
            status="SUCCESS",
            login_mode="demo",
            db_path=db_path,
        )
    except Exception:
        pass
    complete_login_fn(demo_user)
    st.toast(f"Launching Instant Demo Workspace for {demo_user['full_name']}!", icon="⚡")
    st.rerun()


def render_email_login_page(
    complete_login_fn: Callable[[Dict[str, Any]], None],
    db_path: Path,
    verify_credentials_fn: Optional[Callable[[str, str, Path], Optional[Dict[str, Any]]]] = None,
) -> None:
    """
    Render the Split Spotlight two-column Email Login, Sign-Up & Instant Demo page.
    Strictly gates all planner dashboards until authenticated or demo mode is launched.
    """
    st.markdown(_LOGIN_PAGE_CSS, unsafe_allow_html=True)

    left_col, right_col = st.columns([1.18, 0.92], gap="large")

    with left_col:
        st.markdown(build_login_hero_html(), unsafe_allow_html=True)

    with right_col:
        with st.container(border=True):
            st.markdown(
                "<h2 style='margin:0 0 12px 0;font-size:1.58rem;font-weight:800;color:#ffffff;'>Welcome back 👋</h2>",
                unsafe_allow_html=True,
            )

            tab_signin, tab_signup, tab_demo = st.tabs(
                ["Sign in", "Create account", "Demo"]
            )

            with tab_signin:
                lock_rem = get_login_lockout_remaining(st.session_state)
                if lock_rem > 0:
                    st.error(
                        f"🔒 Too many failed attempts. Please wait **{format_lockout_remaining(lock_rem)}** before trying again."
                    )

                with st.form("email_signin_form", clear_on_submit=False):
                    email_in = st.text_input(
                        "Email Address",
                        placeholder="you@example.com",
                        label_visibility="collapsed",
                        disabled=lock_rem > 0,
                        key="signin_email_input",
                    )
                    pwd_in = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Password",
                        label_visibility="collapsed",
                        disabled=lock_rem > 0,
                        key="signin_pwd_input",
                    )
                    submitted = st.form_submit_button(
                        "Sign in →",
                        type="primary",
                        use_container_width=True,
                        disabled=lock_rem > 0,
                    )
                    if submitted:
                        now_ts = time.time()
                        rem = get_login_lockout_remaining(st.session_state, username=email_in, now_ts=now_ts)
                        if rem > 0:
                            st.error(f"🔒 Locked for **{format_lockout_remaining(rem)}**.")
                        else:
                            try:
                                clean_email = validate_email_address(email_in)
                            except ValueError as err:
                                st.warning(str(err))
                                clean_email = ""

                            if clean_email and not pwd_in:
                                st.warning("Please enter your password.")
                            elif clean_email and pwd_in:
                                user = (
                                    verify_credentials_fn(clean_email, pwd_in, db_path)
                                    if verify_credentials_fn is not None
                                    else authenticate_email_learner(clean_email, pwd_in, db_path=db_path, log_event=False)
                                )
                                if user is None:
                                    try:
                                        record_login_event(
                                            email=clean_email,
                                            user_name="",
                                            status="FAILED",
                                            login_mode="email",
                                            db_path=db_path,
                                        )
                                    except Exception:
                                        pass
                                    locked, left, l_sec = record_failed_login_attempt(
                                        st.session_state, username=clean_email, now_ts=now_ts
                                    )
                                    if locked:
                                        st.error(
                                            f"🔒 Too many failed attempts ({MAX_LOGIN_ATTEMPTS}/{MAX_LOGIN_ATTEMPTS}). "
                                            f"Locked for **{format_lockout_remaining(l_sec)}**."
                                        )
                                        st.rerun()
                                    else:
                                        st.error(f"Invalid email or password. {left} attempt(s) remaining.")
                                else:
                                    try:
                                        record_login_event(
                                            email=clean_email,
                                            user_name=str(user.get("full_name") or ""),
                                            status="SUCCESS",
                                            login_mode="email",
                                            db_path=db_path,
                                        )
                                    except Exception:
                                        pass
                                    clear_login_lockout(st.session_state, username=clean_email)
                                    complete_login_fn({**user, "role": "Learner"})
                                    st.toast(f"Welcome back, {user['full_name']}!", icon="🎯")
                                    st.rerun()

                if st.button(
                    "⚡ Try instant demo",
                    type="secondary",
                    use_container_width=True,
                    key="btn_instant_demo_signin",
                ):
                    _launch_instant_demo(complete_login_fn, db_path)

                st.caption("Demo: demo@edutrack.ai / Demo@1234")

            with tab_signup:
                with st.form("email_signup_form", clear_on_submit=False):
                    su_name = st.text_input("Full Name", placeholder="Full name", label_visibility="collapsed", key="signup_name_input")
                    su_email = st.text_input("Email Address", placeholder="you@example.com", label_visibility="collapsed", key="signup_email_input")
                    su_goal = st.selectbox("Target Exam / Study Goal", list(TARGET_GOALS), key="signup_goal_input")
                    su_pwd = st.text_input(
                        "Create Password",
                        type="password",
                        placeholder="Create password (min 6 chars)",
                        label_visibility="collapsed",
                        key="signup_pwd_input",
                    )
                    if st.form_submit_button("Create free account →", type="primary", use_container_width=True):
                        from src.security.rate_limit import get_app_rate_limiter

                        rl = get_app_rate_limiter().check(
                            "signup_burst",
                            max_calls=5,
                            window_seconds=60.0,
                        )
                        if not rl.allowed:
                            st.error(f"⏳ {rl.message}")
                        else:
                            try:
                                new_user = register_email_learner(
                                    full_name=su_name,
                                    email=su_email,
                                    password=su_pwd,
                                    target_goal=su_goal,
                                    db_path=db_path,
                                )
                                try:
                                    record_login_event(
                                        email=str(new_user.get("email") or su_email),
                                        user_name=str(new_user.get("full_name") or su_name),
                                        status="SUCCESS",
                                        login_mode="email",
                                        db_path=db_path,
                                    )
                                except Exception:
                                    pass
                                complete_login_fn(new_user)
                                st.toast(f"Account created! Welcome, {new_user['full_name']}!", icon="🎉")
                                st.rerun()
                            except ValueError as err:
                                st.warning(str(err))

            with tab_demo:
                st.markdown(
                    "<p style='color:#cbd5e1;font-size:0.9rem;margin-bottom:10px;'>Jump right in with a pre-loaded study profile, subjects, and AI Study Coach.</p>",
                    unsafe_allow_html=True,
                )
                demo_name = st.text_input(
                    "Display Name (optional)",
                    value="Demo Learner",
                    placeholder="Display name",
                    label_visibility="collapsed",
                    key="demo_learner_name",
                )
                if st.button(
                    "🚀 Try instant demo",
                    type="primary",
                    use_container_width=True,
                    key="btn_try_demo_workspace",
                ):
                    _launch_instant_demo(complete_login_fn, db_path, custom_name=demo_name)
