"""
ui/daily_checkin.py - Compact Daily Morning Briefing & Evening Check-In Card.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import streamlit as st

try:
    from src.daily_reflection import (
        get_daily_reflection,
        save_evening_checkin,
        save_morning_briefing,
    )
    from src.learner_profile import days_until_deadline
except ImportError:
    from daily_reflection import (
        get_daily_reflection,
        save_evening_checkin,
        save_morning_briefing,
    )
    from learner_profile import days_until_deadline


def render_daily_reflection_card(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """Render the compact two-mode Morning Briefing & Evening Check-In card on Today's Study Plan."""
    user_email = str(profile.get("profile_key") or "local_learner").strip().lower()
    existing = get_daily_reflection(user_email, db_path=db_path) or {}
    days_left = days_until_deadline(profile.get("target_deadline"))

    ranked = sorted(
        subjects,
        key=lambda s: (-int(s.get("priority_weight", 3)), float(s.get("baseline_score", 65.0))),
    )
    top3_default = ", ".join(str(s.get("subject_name")) for s in ranked[:3]) if ranked else "Core Study Focus"

    with st.container(border=True):
        tab_morning, tab_evening = st.tabs(["☀️ Morning Briefing", "🌙 Evening Check-In"])

        with tab_morning:
            countdown_str = (
                f"{days_left} day(s) until {html.escape(str(profile.get('target_goal', 'Goal')))}"
                if days_left is not None and days_left >= 0
                else "Flexible study timeline"
            )
            st.caption(f"⏳ **Exam Countdown:** {countdown_str} • **Top 3 Priorities:** {html.escape(top3_default)}")
            with st.form("morning_briefing_form"):
                top3_val = st.text_input(
                    "Today's Top 3 Priority Topics",
                    value=str(existing.get("morning_top3") or top3_default),
                )
                energy_val = st.slider(
                    "Morning Energy & Focus Level (1 = Low, 5 = Peak)",
                    min_value=1,
                    max_value=5,
                    value=int(existing.get("energy_level") or 3),
                    key="morning_energy_slider",
                )
                if energy_val <= 2:
                    st.info("🌿 Low energy detected — today's study block durations will scale down automatically to prevent burnout.")
                if st.form_submit_button("Save Morning Briefing & Adjust Plan", type="primary", use_container_width=True):
                    res = save_morning_briefing(
                        user_email=user_email,
                        morning_top3=top3_val,
                        energy_level=energy_val,
                        scale_blocks=True,
                        db_path=db_path,
                    )
                    st.toast(
                        f"Morning briefing saved (Energy {energy_val}/5, adjusted {res.get('scaled_blocks_count', 0)} block(s)).",
                        icon="☀️",
                    )
                    st.rerun()

        with tab_evening:
            with st.form("evening_checkin_form"):
                wins_val = st.text_input(
                    "Today's Wins",
                    value=str(existing.get("evening_wins") or ""),
                    placeholder="e.g., Finished 2 Graph DP problems + 1 Pomodoro",
                )
                blockers_val = st.text_input(
                    "Blockers / Struggled Topics (feeds tomorrow's priority queue & AI Coach)",
                    value=str(existing.get("evening_blockers") or ""),
                    placeholder="e.g., Struggled with Dijkstra edge cases in Algorithms",
                )
                hit_val = st.checkbox(
                    "I hit my study target today ✅",
                    value=bool(int(existing.get("target_hit") or 0)),
                )
                if st.form_submit_button("Save Evening Check-In", type="primary", use_container_width=True):
                    res = save_evening_checkin(
                        user_email=user_email,
                        evening_wins=wins_val,
                        evening_blockers=blockers_val,
                        target_hit=hit_val,
                        db_path=db_path,
                    )
                    boosted = res.get("boosted_subjects", [])
                    msg = "Evening check-in saved!"
                    if boosted:
                        msg += f" Boosted priority for tomorrow: {', '.join(boosted)}."
                    st.toast(msg, icon="🌙")
                    st.rerun()
