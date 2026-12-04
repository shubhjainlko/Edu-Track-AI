"""
ui/mock_exam.py - Timed Mock Exam & Self-Assessment Simulator UI.
"""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import streamlit as st

try:
    from src.learner_profile import list_personal_subjects
    from src.mock_exam import (
        MOCK_DURATIONS,
        generate_mock_exam_questions,
        grade_and_record_mock_exam,
        list_mock_exam_results,
    )
except ImportError:
    from learner_profile import list_personal_subjects
    from mock_exam import (
        MOCK_DURATIONS,
        generate_mock_exam_questions,
        grade_and_record_mock_exam,
        list_mock_exam_results,
    )


def render_mock_exam_simulator_view(
    profile: Dict[str, Any],
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """Render the Timed Mock Exam & Self-Assessment Simulator inside Practice & Code Lab."""
    user_email = str(profile.get("profile_key") or "local_learner").strip().lower()
    subjs = list_personal_subjects(profile_key=user_email, db_path=db_path)
    subj_options = [str(s["subject_name"]) for s in subjs] or ["Data Structures & Algorithms", "Database Management Systems"]

    st.markdown("##### ⏱️ Timed Mock Exam & Self-Assessment Simulator")
    st.caption("Pick one or more subjects, choose exam duration, and track section accuracy + time per question.")

    exam_state = st.session_state.get("active_mock_exam")

    if exam_state is None:
        c1, c2 = st.columns([1.4, 1.0])
        with c1:
            sel_subjs = st.multiselect(
                "Select Personal Subjects",
                subj_options,
                default=subj_options[: min(2, len(subj_options))],
                key="mock_exam_subjects",
            )
        with c2:
            dur_label = st.radio("Exam Duration", list(MOCK_DURATIONS.keys()), key="mock_exam_duration")

        if st.button("🚀 Start Timed Mock Exam", type="primary", use_container_width=True, disabled=(len(sel_subjs) == 0)):
            dur_secs, q_count = MOCK_DURATIONS[dur_label]
            gen = generate_mock_exam_questions(sel_subjs, total_questions=q_count)
            st.session_state["active_mock_exam"] = {
                "questions": gen["questions"],
                "source": gen["source"],
                "duration_label": dur_label,
                "duration_seconds": dur_secs,
                "started_at": time.time(),
            }
            st.session_state.pop("last_mock_exam_result", None)
            st.rerun()
    else:
        dur_secs = int(exam_state["duration_seconds"])
        started_at = float(exam_state["started_at"])
        questions = exam_state["questions"]

        @st.fragment(run_every=1)
        def _mock_countdown_bar() -> None:
            elapsed = int(time.time() - started_at)
            remaining = max(0, dur_secs - elapsed)
            mins, secs = divmod(remaining, 60)
            st.info(f"⏳ **Time Remaining:** `{mins:02d}:{secs:02d}` ({exam_state['duration_label']}) • Source: `{exam_state['source']}`")
            if remaining == 0:
                auto_ans = {
                    int(q["id"]): str(st.session_state.get(f"me_ans_{q['id']}", ""))
                    for q in questions
                }
                res = grade_and_record_mock_exam(
                    user_email=user_email,
                    questions=questions,
                    answers=auto_ans,
                    duration_label=exam_state["duration_label"],
                    elapsed_seconds=dur_secs,
                    auto_submitted=True,
                    db_path=db_path,
                )
                st.session_state["last_mock_exam_result"] = res
                st.session_state["active_mock_exam"] = None
                st.rerun()

        _mock_countdown_bar()

        with st.form("active_mock_exam_form"):
            answers: Dict[int, str] = {}
            for q in questions:
                qid = int(q["id"])
                st.markdown(f"**Q{qid}. [{html.escape(str(q['subject']))}]** {html.escape(str(q['prompt']))}")
                answers[qid] = st.radio(
                    f"Answer Q{qid}",
                    q["options"],
                    index=None,
                    key=f"me_ans_{qid}",
                    label_visibility="collapsed",
                ) or ""

            c_sub, c_cancel = st.columns(2)
            with c_sub:
                submitted = st.form_submit_button("✅ Submit Mock Exam", type="primary", use_container_width=True)
            with c_cancel:
                cancelled = st.form_submit_button("Cancel Exam", use_container_width=True)

            if cancelled:
                st.session_state["active_mock_exam"] = None
                st.rerun()
            elif submitted:
                elapsed = max(1, int(time.time() - started_at))
                res = grade_and_record_mock_exam(
                    user_email=user_email,
                    questions=questions,
                    answers=answers,
                    duration_label=exam_state["duration_label"],
                    elapsed_seconds=elapsed,
                    auto_submitted=False,
                    db_path=db_path,
                )
                st.session_state["last_mock_exam_result"] = res
                st.session_state["active_mock_exam"] = None
                st.rerun()

    last_res = st.session_state.get("last_mock_exam_result")
    if last_res:
        st.success(
            f"Mock Exam Complete{' (Auto-Submitted on Expiry)' if last_res.get('auto_submitted') else ''}: "
            f"**{last_res['correct_count']}/{last_res['total_questions']} ({last_res['overall_pct']:.1f}%)** "
            f"• Avg Speed: **{last_res['sec_per_question']} sec/question**"
        )
        sec_rows = [
            {"Subject": k, "Correct": v["correct"], "Total": v["total"], "Accuracy (%)": v["pct"]}
            for k, v in last_res.get("section_breakdown", {}).items()
        ]
        if sec_rows:
            st.dataframe(pd.DataFrame(sec_rows), use_container_width=True, hide_index=True)

    history = list_mock_exam_results(user_email=user_email, limit=5, db_path=db_path)
    if history:
        with st.expander("📊 Past Mock Exam Attempts", expanded=False):
            hist_df = pd.DataFrame(history)[["duration_label", "correct_count", "total_questions", "overall_pct", "sec_per_question", "created_at"]].rename(
                columns={
                    "duration_label": "Mode",
                    "correct_count": "Correct",
                    "total_questions": "Total",
                    "overall_pct": "Score (%)",
                    "sec_per_question": "Sec / Q",
                    "created_at": "Date",
                }
            )
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
