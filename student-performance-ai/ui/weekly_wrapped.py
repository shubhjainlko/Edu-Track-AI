"""
ui/weekly_wrapped.py - Motivation, XP Progress & Weekly Study Wrapped UI Card.

Built with WCAG AA contrast, mobile-first responsive CSS grid/flex, and strict `html.escape` XSS safety.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import streamlit as st

try:
    from src.gamification import build_weekly_study_wrapped, get_learner_xp_profile
except ImportError:
    from gamification import build_weekly_study_wrapped, get_learner_xp_profile


def build_weekly_wrapped_html(
    wrapped: Dict[str, Any],
    xp_profile: Dict[str, Any],
) -> str:
    """Build escaped, mobile-first, WCAG AA compliant HTML for the Weekly Study Wrapped card."""
    level = int(xp_profile.get("level", 1))
    total_xp = int(xp_profile.get("total_xp", 0))
    xp_into = int(xp_profile.get("xp_into_level", 0))
    xp_next = int(xp_profile.get("xp_for_next_level", 150))

    hrs = float(wrapped.get("total_hours_focused", 0.0))
    top_subj = html.escape(str(wrapped.get("most_improved_subject", "General")), quote=True)
    streak = int(wrapped.get("longest_streak_days", 0))
    trend = html.escape(str(wrapped.get("quiz_accuracy_trend", "No quizzes yet")), quote=True)
    takeaway = html.escape(str(wrapped.get("takeaway", "")), quote=True)

    badges_html = ""
    for b in xp_profile.get("badges", []):
        icon = html.escape(str(b.get("icon", "🏅")), quote=True)
        title = html.escape(str(b.get("title", "Badge")), quote=True)
        badges_html += (
            f"<span style='display:inline-flex;align-items:center;gap:4px;padding:4px 10px;"
            f"border-radius:999px;background:#0f766e;color:#ffffff;font-size:0.78rem;font-weight:700;'>"
            f"{icon} {title}</span>"
        )
    if not badges_html:
        badges_html = "<span style='color:#cbd5e1;font-size:0.82rem;'>Complete a study block or Pomodoro to unlock your first badge!</span>"

    return f"""
    <div style="background:linear-gradient(135deg,#0f172a 0%,#134e4a 100%);color:#f8fafc;border-radius:16px;padding:18px;border:1px solid #2dd4bf55;margin-top:14px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
            <div>
                <div style="font-size:0.78rem;font-weight:700;color:#99f6e4;text-transform:uppercase;letter-spacing:0.06em;">
                    Weekly Study Wrapped &amp; XP
                </div>
                <div style="font-size:1.25rem;font-weight:800;color:#ffffff;">
                    Level {level} • {total_xp} XP
                </div>
            </div>
            <div style="font-size:0.84rem;color:#e2e8f0;font-weight:600;">
                {xp_into} / {xp_next} XP to Level {level + 1}
            </div>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:10px;margin-bottom:12px;">
            <div style="background:rgba(15,23,42,0.65);border-radius:10px;padding:10px;border:1px solid rgba(148,163,184,0.25);">
                <div style="font-size:0.76rem;color:#cbd5e1;">Hours Focused</div>
                <div style="font-size:1.1rem;font-weight:800;color:#ffffff;">{hrs:.1f} hrs</div>
            </div>
            <div style="background:rgba(15,23,42,0.65);border-radius:10px;padding:10px;border:1px solid rgba(148,163,184,0.25);">
                <div style="font-size:0.76rem;color:#cbd5e1;">Most Improved</div>
                <div style="font-size:1.0rem;font-weight:700;color:#99f6e4;">{top_subj}</div>
            </div>
            <div style="background:rgba(15,23,42,0.65);border-radius:10px;padding:10px;border:1px solid rgba(148,163,184,0.25);">
                <div style="font-size:0.76rem;color:#cbd5e1;">Longest Streak</div>
                <div style="font-size:1.1rem;font-weight:800;color:#ffffff;">🔥 {streak} day(s)</div>
            </div>
            <div style="background:rgba(15,23,42,0.65);border-radius:10px;padding:10px;border:1px solid rgba(148,163,184,0.25);">
                <div style="font-size:0.76rem;color:#cbd5e1;">Quiz Trend</div>
                <div style="font-size:0.95rem;font-weight:700;color:#ffffff;">{trend}</div>
            </div>
        </div>
        <div style="background:rgba(15,23,42,0.55);border-left:4px solid #2dd4bf;border-radius:8px;padding:10px 12px;margin-bottom:10px;font-size:0.9rem;line-height:1.45;color:#f1f5f9;">
            ✨ {takeaway}
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
            {badges_html}
        </div>
    </div>
    """


def render_xp_and_weekly_wrapped_card(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    habit_summary: Dict[str, Any],
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """Render the XP progress bar and Weekly Study Wrapped summary card."""
    profile_key = str(profile.get("profile_key") or "local_learner").strip().lower()
    xp_profile = get_learner_xp_profile(profile_key, db_path=db_path)

    quiz_attempts: List[Dict[str, Any]] = []
    if db_path is not None:
        try:
            from src.exam_prep import list_quiz_attempts
            quiz_attempts = list_quiz_attempts(student_id=profile_key.upper(), limit=6, db_path=db_path)
        except Exception:
            pass

    wrapped = build_weekly_study_wrapped(
        profile=profile,
        subjects=subjects,
        habit_summary=habit_summary,
        quiz_attempts=quiz_attempts,
        xp_profile=xp_profile,
    )

    st.progress(
        min(1.0, float(xp_profile.get("level_progress_pct", 0.0)) / 100.0),
        text=f"⚡ Level {xp_profile['level']} Progress: {xp_profile['xp_into_level']} / {xp_profile['xp_for_next_level']} XP",
    )
    st.markdown(build_weekly_wrapped_html(wrapped, xp_profile), unsafe_allow_html=True)
