"""
ui/pages/onboarding_and_privacy.py - Role-Specific Onboarding Guide & Privacy Policy View.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import streamlit as st

try:
    from src.db import get_connection, init_db, rows_to_dicts
    from ui.components.primitives import info_callout, status_chip
except ImportError:
    from db import get_connection, init_db, rows_to_dicts
    from components.primitives import info_callout, status_chip

_ONBOARDING_STEPS: Dict[str, List[Dict[str, str]]] = {
    "Admin": [
        {
            "title": "1. Verify System Health & Backups",
            "body": "Open System Overview & Health to confirm database backend status, table counts, and SQLite/PostgreSQL diagnostics.",
        },
        {
            "title": "2. Audit Accounts & Encryption",
            "body": "Visit User Management & Privacy to verify Argon2id credential protection, RBAC roles, and admin-only password resets.",
        },
        {
            "title": "3. Monitor Telemetry & Imports",
            "body": "Use the Admin Panel for usage analytics, sanitized error tracking, and validated batch CSV cohort imports.",
        },
    ],
    "Teacher": [
        {
            "title": "1. Log Attendance & Exam Marks",
            "body": "Use Academic & Attendance Management to record section attendance and Mid-Sem / End-Sem / CCA marks with bounds validation.",
        },
        {
            "title": "2. Spot At-Risk Learners Early",
            "body": "Open Early Warning Radar and Intervention Tracker to review supportive risk factors and log mentoring follow-ups.",
        },
        {
            "title": "3. Export Cohort Reports",
            "body": "Download formula-safe CSV and HTML summary reports from Reports & CSV Exports.",
        },
    ],
    "Student": [
        {
            "title": "1. Check Attendance & Risk Standing",
            "body": "Review your personal attendance ring, Mid-Sem / End-Sem / CCA breakdown, and explainable ML insights on My Academic Dashboard.",
        },
        {
            "title": "2. Simulate & Plan Study Habits",
            "body": "Try the What-If Simulator and follow your +1/+3/+7 day spaced-repetition schedule in Personalized Learning & Study Planner.",
        },
        {
            "title": "3. Practice in BMSIT Study & Exam Prep",
            "body": "Browse lecture notes, test papers, quizzes, and the code runner scoped to your learning workspace.",
        },
    ],
}


def get_onboarding_steps(role: str) -> List[Dict[str, str]]:
    """Return the ordered onboarding steps for Admin, Teacher, or Student."""
    clean = str(role or "Student").strip()
    if clean == "Faculty":
        clean = "Teacher"
    return _ONBOARDING_STEPS.get(clean, _ONBOARDING_STEPS["Student"])


def get_onboarding_state(
    username: str,
    role: str = "Student",
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Fetch persisted onboarding state for `username` (defaulting to pending step 0)."""
    uname = str(username or "").strip().lower()
    if not uname:
        return {"username": "", "role": role, "status": "pending", "current_step": 0}
    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT username, role, status, current_step FROM user_onboarding WHERE username = ?",
                (uname,),
            )
            rows = rows_to_dicts(cur)
        if rows:
            return rows[0]
    except Exception:
        pass
    return {"username": uname, "role": role, "status": "pending", "current_step": 0}


def save_onboarding_state(
    username: str,
    role: str,
    status: str,
    current_step: int = 0,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Persist onboarding state (`pending`, `completed`, `skipped`) across SQLite and PostgreSQL."""
    uname = str(username or "").strip().lower()
    if status not in ("pending", "completed", "skipped"):
        raise ValueError(f"Invalid onboarding status '{status}'.")
    step_idx = max(0, int(current_step))
    if not uname:
        return {"username": "", "role": role, "status": status, "current_step": step_idx}

    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT id FROM user_onboarding WHERE username = ?", (uname,))
        existing = rows_to_dicts(cur)
        if existing:
            conn.execute(
                """
                UPDATE user_onboarding
                SET role = ?, status = ?, current_step = ?, updated_at = CURRENT_TIMESTAMP
                WHERE username = ?
                """,
                (str(role), status, step_idx, uname),
            )
        else:
            conn.execute(
                """
                INSERT INTO user_onboarding (username, role, status, current_step)
                VALUES (?, ?, ?, ?)
                """,
                (uname, str(role), status, step_idx),
            )
    return {"username": uname, "role": role, "status": status, "current_step": step_idx}


def render_onboarding_guide(
    username: str,
    role: str,
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """Render a dismissible role-specific onboarding banner for first-time users."""
    sess_key = f"onboarding_state_{username}_{role}"
    if sess_key not in st.session_state:
        st.session_state[sess_key] = get_onboarding_state(username, role=role, db_path=db_path)

    state = st.session_state.get(sess_key)
    if not isinstance(state, dict):
        state = {"username": username, "role": role, "status": "pending", "current_step": 0}
        st.session_state[sess_key] = state
    if state.get("status") in ("completed", "skipped"):
        return

    steps = get_onboarding_steps(role)
    idx = min(max(0, int(state.get("current_step", 0) or 0)), len(steps) - 1)
    step = steps[idx] if steps else {"title": "Welcome", "body": ""}

    with st.container(border=True):
        h_col, b_col = st.columns([3, 1])
        with h_col:
            st.markdown(
                f"#### 👋 Welcome to Edu Track AI — {html.escape(role)} Quick-Start "
                f"(Step {idx + 1}/{len(steps)})"
            )
        with b_col:
            st.markdown(status_chip("First-Time Guide", variant="brand"), unsafe_allow_html=True)

        st.markdown(f"**{step.get('title', '')}**")
        st.caption(step.get("body", ""))

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            if idx > 0 and st.button("← Previous", key=f"onb_prev_{username}", use_container_width=True):
                st.session_state[sess_key] = save_onboarding_state(
                    username, role, "pending", idx - 1, db_path=db_path
                )
                st.rerun()
        with c2:
            if idx < len(steps) - 1 and st.button("Next →", key=f"onb_next_{username}", use_container_width=True):
                st.session_state[sess_key] = save_onboarding_state(
                    username, role, "pending", idx + 1, db_path=db_path
                )
                st.rerun()
        with c3:
            if st.button("✅ Mark Complete", key=f"onb_done_{username}", type="primary", use_container_width=True):
                st.session_state[sess_key] = save_onboarding_state(
                    username, role, "completed", len(steps) - 1, db_path=db_path
                )
                st.toast("Onboarding completed!", icon="✅")
                st.rerun()
        with c4:
            if st.button("Skip Guide", key=f"onb_skip_{username}", use_container_width=True):
                st.session_state[sess_key] = save_onboarding_state(
                    username, role, "skipped", idx, db_path=db_path
                )
                st.rerun()


def render_privacy_policy_view(embedded: bool = False) -> None:
    """Render the public/authenticated Privacy Policy & Data Governance page (zero private records)."""
    if not embedded:
        st.subheader("🔒 Privacy Policy & Institutional Data Governance")
    info_callout(
        "info",
        "Edu Track AI is a human-in-the-loop academic decision-support platform. Predictions never serve as punitive or automated final judgments.",
    )
    st.markdown(
        """
**1. Data Stored**
- **Academic & Attendance Records:** Student ID, department, semester, section, assessment marks (Mid-Sem, End-Sem, CCA), attendance logs, and study check-ins.
- **Account Metadata:** Username, display name, assigned role (`Admin`, `Teacher`, or `Student`), and linked `student_id` (for Student accounts).
- **Operational Telemetry:** Non-PII feature navigation counts and sanitized error summaries (never storing passwords, API keys, or raw connection strings).

**2. Access Control & Row-Level Isolation**
- **Students** can view only their own `student_id` records, study plans, and personal analytics.
- **Faculty / Teachers** access academic and mentoring views scoped to cohort teaching workflows.
- **Administrators** govern user accounts, credential security audits, CSV imports, and system health diagnostics.

**3. Password Encryption & Session Security**
- Passwords are stored exclusively as salted one-way **Argon2id** hashes (zero plaintext storage).
- Failed sign-in attempts are rate-limited and locked for **3 minutes after 3 failed attempts**.
- Sessions expire automatically and are revoked cleanly on sign-out.

**4. Exports & AI Assistant Privacy**
- CSV exports neutralize spreadsheet formula prefixes (`=`, `+`, `-`, `@`, `\\t`, `\\r`).
- HTML reports escape all dynamic fields, and AI assistant prompts are strictly scoped to the signed-in role.
        """
    )
