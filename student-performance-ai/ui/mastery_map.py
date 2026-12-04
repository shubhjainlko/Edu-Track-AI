"""
ui/mastery_map.py - Interactive Topic Mastery & Prerequisite Roadmap.

Provides:
- `subject_topics` CRUD (`Not Started`, `In Progress`, `Needs Revision`, `Mastered`)
- Interactive Plotly visual mastery breakdown with WCAG AA contrast
- Chapter progression board with 1-click status toggles
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import plotly.graph_objects as go
import streamlit as st

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict, rows_to_dicts
    from ui.components.primitives import status_chip
    from ui.theme import get_theme_mode, style_plotly_chart
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict, rows_to_dicts
    from components.primitives import status_chip
    from theme import get_theme_mode, style_plotly_chart

TOPIC_STATUSES: Tuple[str, ...] = ("Not Started", "In Progress", "Needs Revision", "Mastered")

_STATUS_COLOR_MAP: Dict[str, str] = {
    "Mastered": "#0F766E",       # Deep WCAG AA teal
    "In Progress": "#1D4ED8",    # Deep WCAG AA blue
    "Needs Revision": "#B45309", # Deep WCAG AA amber
    "Not Started": "#475569",    # Slate gray
}


def _norm_email(user_email: Optional[str]) -> str:
    return str(user_email or "local_learner").strip().lower() or "local_learner"


def upsert_subject_topic(
    user_email: str,
    subject_name: str,
    topic_name: str,
    order_index: int = 1,
    status: str = "Not Started",
    mastery_score: float = 50.0,
    est_hours_remaining: float = 2.0,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Create or update an ordered subtopic/chapter under `subject_name`."""
    email = _norm_email(user_email)
    subj = str(subject_name or "").strip()
    topic = str(topic_name or "").strip()
    if not subj or not topic:
        raise ValueError("subject_name and topic_name are required.")

    st_clean = str(status or "Not Started").strip()
    if st_clean not in TOPIC_STATUSES:
        raise ValueError(f"Invalid topic status '{st_clean}'. Allowed: {TOPIC_STATUSES}")

    score_val = float(mastery_score)
    if not (0.0 <= score_val <= 100.0):
        raise ValueError("mastery_score must be between 0 and 100.")
    hrs_val = max(0.0, float(est_hours_remaining))
    ord_val = max(1, int(order_index))

    init_db(db_path)
    sql = """
    INSERT INTO subject_topics (
        user_email, subject_name, topic_name, order_index, status, mastery_score, est_hours_remaining
    ) VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(user_email, subject_name, topic_name) DO UPDATE SET
        order_index = excluded.order_index,
        status = excluded.status,
        mastery_score = excluded.mastery_score,
        est_hours_remaining = excluded.est_hours_remaining,
        updated_at = CURRENT_TIMESTAMP;
    """
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, (email, subj, topic, ord_val, st_clean, round(score_val, 1), round(hrs_val, 1)))
        cur.execute(
            "SELECT * FROM subject_topics WHERE user_email = ? AND subject_name = ? AND topic_name = ? LIMIT 1;",
            (email, subj, topic),
        )
        return row_to_dict(cur.fetchone(), cursor=cur)


def list_subject_topics(
    user_email: str,
    subject_name: Optional[str] = None,
    topic_focus_hint: str = "",
    auto_seed: bool = False,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """List ordered subtopics/chapters for `user_email`, optionally seeding starter chapters."""
    email = _norm_email(user_email)
    init_db(db_path)

    with get_connection(db_path) as conn:
        cur = conn.cursor()
        if subject_name and str(subject_name).strip():
            cur.execute(
                """
                SELECT * FROM subject_topics
                WHERE user_email = ? AND subject_name = ?
                ORDER BY order_index ASC, id ASC;
                """,
                (email, str(subject_name).strip()),
            )
        else:
            cur.execute(
                """
                SELECT * FROM subject_topics
                WHERE user_email = ?
                ORDER BY subject_name ASC, order_index ASC, id ASC;
                """,
                (email,),
            )
        rows = rows_to_dicts(cur.fetchall(), cursor=cur)

    if not rows and auto_seed and subject_name and str(subject_name).strip():
        parts = [p.strip() for p in str(topic_focus_hint or "").replace("&", ",").split(",") if p.strip()]
        if not parts:
            parts = ["Foundations", "Core Problem Solving", "Timed Mixed Practice"]
        for idx, part in enumerate(parts[:4], 1):
            upsert_subject_topic(
                user_email=email,
                subject_name=str(subject_name).strip(),
                topic_name=part[:80],
                order_index=idx,
                status="In Progress" if idx == 1 else "Not Started",
                mastery_score=65.0 if idx == 1 else 40.0,
                est_hours_remaining=2.5,
                db_path=db_path,
            )
        return list_subject_topics(email, subject_name=subject_name, auto_seed=False, db_path=db_path)

    return rows


def update_subject_topic_status(
    topic_id: int,
    user_email: str,
    new_status: str,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """1-click status update for a subtopic owned by `user_email`."""
    email = _norm_email(user_email)
    st_clean = str(new_status or "").strip()
    if st_clean not in TOPIC_STATUSES:
        raise ValueError(f"Invalid topic status '{st_clean}'.")

    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM subject_topics WHERE id = ? AND user_email = ? LIMIT 1;",
            (int(topic_id), email),
        )
        row = cur.fetchone()
        if row is None:
            raise ValueError(f"Topic #{topic_id} not found.")
        item = row_to_dict(row, cursor=cur)

        cur_score = float(item.get("mastery_score", 50.0))
        cur_hrs = float(item.get("est_hours_remaining", 2.0))
        if st_clean == "Mastered":
            new_score = max(cur_score, 90.0)
            new_hrs = 0.0
        elif st_clean == "Needs Revision":
            new_score = min(cur_score, 60.0)
            new_hrs = max(cur_hrs, 1.5)
        elif st_clean == "In Progress":
            new_score = max(cur_score, 55.0)
            new_hrs = cur_hrs
        else:
            new_score = cur_score
            new_hrs = max(cur_hrs, 2.0)

        cur.execute(
            """
            UPDATE subject_topics
            SET status = ?, mastery_score = ?, est_hours_remaining = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ? AND user_email = ?;
            """,
            (st_clean, round(new_score, 1), round(new_hrs, 1), int(topic_id), email),
        )
        cur.execute("SELECT * FROM subject_topics WHERE id = ? LIMIT 1;", (int(topic_id),))
        return row_to_dict(cur.fetchone(), cursor=cur)


def build_mastery_roadmap_chart(topics: List[Dict[str, Any]], subject_name: str = "") -> go.Figure:
    """Build a WCAG AA contrast horizontal Plotly mastery breakdown chart."""
    ordered = sorted(topics, key=lambda t: (int(t.get("order_index", 1)), int(t.get("id", 0))))
    names = [f"{t.get('order_index', 1)}. {t.get('topic_name', '')}" for t in ordered]
    scores = [float(t.get("mastery_score", 0.0)) for t in ordered]
    colors = [_STATUS_COLOR_MAP.get(str(t.get("status", "Not Started")), "#475569") for t in ordered]
    hover = [
        f"{t.get('topic_name', '')} | {t.get('status', '')} | {float(t.get('mastery_score', 0)):.0f}% | "
        f"{float(t.get('est_hours_remaining', 0)):.1f}h left"
        for t in ordered
    ]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{s:.0f}%" for s in scores],
            textposition="auto",
            hovertext=hover,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title=f"Prerequisite Mastery Roadmap{f' — {subject_name}' if subject_name else ''}",
        xaxis=dict(title="Mastery (%)", range=[0, 105]),
        yaxis=dict(autorange="reversed"),
        height=max(240, 65 * max(1, len(ordered))),
    )
    style_plotly_chart(fig)
    return fig


def render_topic_mastery_roadmap_view(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> None:
    """Render the interactive Topic Mastery & Prerequisite Roadmap inside My Subjects & Weak Areas."""
    if not subjects:
        return

    user_email = _norm_email(profile.get("profile_key"))
    st.markdown("##### 🗺️ Topic Mastery & Prerequisite Roadmap")
    subj_map = {str(s["subject_name"]): str(s.get("topic_focus") or "") for s in subjects}
    sel_subj = st.selectbox("Select Subject Roadmap", list(subj_map.keys()), key="roadmap_subj_select")

    topics = list_subject_topics(
        user_email=user_email,
        subject_name=sel_subj,
        topic_focus_hint=subj_map[sel_subj],
        auto_seed=True,
        db_path=db_path,
    )

    if topics:
        fig = build_mastery_roadmap_chart(topics, subject_name=sel_subj)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("###### Chapter Progression Board (1-Click Status Updates)")
        for t in topics:
            tid = int(t["id"])
            st_val = str(t.get("status", "Not Started"))
            tone = "success" if st_val == "Mastered" else ("warning" if st_val == "Needs Revision" else "info")
            with st.container(border=True):
                c1, c2, c3 = st.columns([2.6, 1.2, 2.2])
                with c1:
                    st.markdown(f"**{t['order_index']}. {html.escape(str(t['topic_name']))}**")
                    st.caption(f"Mastery: {t['mastery_score']:.0f}% • Est. Remaining: {t['est_hours_remaining']:.1f}h")
                with c2:
                    st.markdown(status_chip(st_val, variant=tone), unsafe_allow_html=True)
                with c3:
                    b1, b2, b3 = st.columns(3)
                    with b1:
                        if st.button("In Progress", key=f"tp_prog_{tid}", use_container_width=True):
                            update_subject_topic_status(tid, user_email, "In Progress", db_path=db_path)
                            st.rerun()
                    with b2:
                        if st.button("Revise", key=f"tp_rev_{tid}", use_container_width=True):
                            update_subject_topic_status(tid, user_email, "Needs Revision", db_path=db_path)
                            st.rerun()
                    with b3:
                        if st.button("Mastered ✅", key=f"tp_mast_{tid}", use_container_width=True):
                            update_subject_topic_status(tid, user_email, "Mastered", db_path=db_path)
                            st.rerun()

    with st.expander(f"➕ Add Subtopic / Chapter to {sel_subj}", expanded=False):
        with st.form(f"add_subtopic_form_{sel_subj}", clear_on_submit=True):
            a1, a2 = st.columns(2)
            with a1:
                new_t_name = st.text_input("Chapter / Subtopic Name", placeholder="e.g., Dijkstra & Bellman-Ford")
                new_t_ord = st.number_input("Prerequisite Order", min_value=1, max_value=50, value=len(topics) + 1)
            with a2:
                new_t_score = st.slider("Current Mastery (%)", 0, 100, 45)
                new_t_hrs = st.number_input("Estimated Hours Remaining", min_value=0.0, max_value=40.0, value=2.5, step=0.5)
            if st.form_submit_button("Add Chapter", type="primary", use_container_width=True):
                try:
                    upsert_subject_topic(
                        user_email=user_email,
                        subject_name=sel_subj,
                        topic_name=new_t_name,
                        order_index=int(new_t_ord),
                        status="Not Started",
                        mastery_score=float(new_t_score),
                        est_hours_remaining=float(new_t_hrs),
                        db_path=db_path,
                    )
                    st.toast("Added chapter to roadmap!", icon="🗺️")
                    st.rerun()
                except ValueError as err:
                    st.warning(str(err))
