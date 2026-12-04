"""
ui/break_alarm.py - Opt-In Break Alarm & Non-Dismissible 5-MCQ Wake-Up Gate.
"""

from __future__ import annotations

import html
import time
from typing import Any, Dict, List, MutableMapping, Optional

import streamlit as st
import streamlit.components.v1 as components

try:
    from src.break_quiz import evaluate_break_unlock, generate_break_mcqs
except ImportError:
    from break_quiz import evaluate_break_unlock, generate_break_mcqs


def init_break_session_state(state: MutableMapping[str, Any]) -> None:
    """Initialize persistent break timer & alarm keys in session state."""
    state.setdefault("break_enabled", False)
    state.setdefault("break_active", False)
    state.setdefault("break_end_ts", None)
    state.setdefault("alarm_ringing", False)
    state.setdefault("break_mcqs", [])
    state.setdefault("break_answers", {})
    state.setdefault("break_recap", None)


def start_break_timer(
    state: MutableMapping[str, Any],
    duration_minutes: float,
    subjects: Optional[List[Dict[str, Any]]] = None,
    now_ts: Optional[float] = None,
) -> None:
    """Explicitly start an opt-in break countdown and pre-load 5 wake-up MCQs."""
    init_break_session_state(state)
    now = time.time() if now_ts is None else float(now_ts)
    secs = max(5.0, float(duration_minutes) * 60.0)
    state["break_enabled"] = True
    state["break_active"] = True
    state["break_end_ts"] = now + secs
    state["alarm_ringing"] = False
    state["break_mcqs"] = generate_break_mcqs(subjects=subjects, count=5)
    state["break_answers"] = {}
    state["break_recap"] = None


def cancel_break_timer(state: MutableMapping[str, Any]) -> bool:
    """Cancel an active break countdown before it expires (no-op once alarm is ringing)."""
    init_break_session_state(state)
    if state.get("alarm_ringing"):
        return False
    state["break_active"] = False
    state["break_end_ts"] = None
    return True


def check_break_alarm_state(
    state: MutableMapping[str, Any],
    subjects: Optional[List[Dict[str, Any]]] = None,
    now_ts: Optional[float] = None,
) -> bool:
    """
    Evaluate whether an explicitly started break has expired.
    Stays False unless `break_active` was started by the user or `alarm_ringing` is already True.
    """
    init_break_session_state(state)
    if state.get("alarm_ringing"):
        if len(state.get("break_mcqs") or []) < 5:
            state["break_mcqs"] = generate_break_mcqs(subjects=subjects, count=5)
        return True

    if not state.get("break_active") or state.get("break_end_ts") is None:
        return False

    now = time.time() if now_ts is None else float(now_ts)
    if now >= float(state["break_end_ts"]):
        state["alarm_ringing"] = True
        state["break_active"] = False
        if len(state.get("break_mcqs") or []) < 5:
            state["break_mcqs"] = generate_break_mcqs(subjects=subjects, count=5)
        return True

    return False


def trigger_test_alarm(
    state: MutableMapping[str, Any],
    subjects: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Immediately trigger the alarm + 5-MCQ wake-up gate for previewing."""
    init_break_session_state(state)
    state["break_enabled"] = True
    state["break_active"] = False
    state["break_end_ts"] = None
    state["alarm_ringing"] = True
    state["break_mcqs"] = generate_break_mcqs(subjects=subjects, count=5)
    state["break_answers"] = {}
    state["break_recap"] = None


def attempt_unlock_break_gate(
    state: MutableMapping[str, Any],
    answers: Dict[int, str],
) -> Dict[str, Any]:
    """
    Attempt to silence the alarm and unlock the workspace.
    Requires all 5 MCQs to be answered; accuracy does not block unlocking.
    """
    init_break_session_state(state)
    questions = list(state.get("break_mcqs") or [])
    state["break_answers"] = dict(answers)
    res = evaluate_break_unlock(questions, answers)
    if res["unlocked"]:
        state["alarm_ringing"] = False
        state["break_active"] = False
        state["break_end_ts"] = None
        state["break_recap"] = res
        state["break_answers"] = {}
    return res


def _render_alarm_audio_component() -> None:
    """Play a repeating pleasant Web Audio API chime every 2 seconds while alarm_ringing is True."""
    audio_html = """
    <script>
    (function() {
        try {
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            if (!AudioCtx) return;
            const ctx = new AudioCtx();
            function playChime() {
                if (ctx.state === 'suspended') {
                    ctx.resume().catch(() => {});
                }
                const now = ctx.currentTime;
                [523.25, 659.25].forEach((freq, idx) => {
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = 'sine';
                    osc.frequency.setValueAtTime(freq, now + idx * 0.18);
                    gain.gain.setValueAtTime(0.001, now + idx * 0.18);
                    gain.gain.exponentialRampToValueAtTime(0.18, now + idx * 0.18 + 0.04);
                    gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.18 + 0.35);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start(now + idx * 0.18);
                    osc.stop(now + idx * 0.18 + 0.36);
                });
            }
            playChime();
            if (window.__edutrackAlarmInterval) {
                clearInterval(window.__edutrackAlarmInterval);
            }
            window.__edutrackAlarmInterval = setInterval(playChime, 2000);
        } catch (e) {}
    })();
    </script>
    """
    components.html(audio_html, height=0)


def render_break_alarm_gate_if_ringing(
    state: MutableMapping[str, Any],
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
) -> bool:
    """
    If the break timer expired (or Test Alarm was clicked), render the non-dismissible
    5-MCQ Wake-Up Gate and return True so the caller locks the main workspace.
    """
    if not check_break_alarm_state(state, subjects=subjects):
        return False

    _render_alarm_audio_component()

    st.error("⏰ **Break Over — Answer 5 Quick MCQs to Silence Alarm & Resume Studying**")
    st.info(
        "🔊 Audio chime is active. If your browser blocked autoplay, click anywhere on the page "
        "or answer the 5 quick questions below to silence the alarm and resume your study plan."
    )

    questions = list(state.get("break_mcqs") or [])
    saved_ans = dict(state.get("break_answers") or {})

    with st.form("break_wakeup_gate_form"):
        answers: Dict[int, str] = {}
        for q in questions:
            qid = int(q["id"])
            opts = list(q.get("options") or [])
            prev_val = saved_ans.get(qid)
            prev_idx = opts.index(prev_val) if prev_val in opts else None
            st.markdown(f"**Q{qid}. [{html.escape(str(q.get('subject', 'Study')))}]** {html.escape(str(q.get('prompt', '')))}")
            selected = st.radio(
                f"Break Gate Question {qid}",
                opts,
                index=prev_idx,
                key=f"bg_mcq_{qid}",
                label_visibility="collapsed",
            )
            answers[qid] = str(selected or "")

        if st.form_submit_button("🔓 Unlock & Resume Study", type="primary", use_container_width=True):
            res = attempt_unlock_break_gate(state, answers)
            if res["unlocked"]:
                st.toast(res["message"], icon="🔓")
                st.rerun()
            else:
                st.warning(res["message"])

    return True


def render_break_alarm_controls(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
) -> None:
    """Render opt-in Break Alarm controls inside Today's Study Plan."""
    init_break_session_state(st.session_state)

    recap = st.session_state.get("break_recap")
    if recap and recap.get("unlocked"):
        with st.expander(f"🎉 Break Complete Recap ({recap['correct_count']}/{recap['required_count']} correct)", expanded=True):
            st.success(recap["message"])
            for d in recap.get("details", []):
                icon = "✅" if d["is_correct"] else "💡"
                st.caption(
                    f"{icon} **Q{d['id']}:** Your answer: `{d['given']}` | "
                    f"Best answer: `{d['expected']}` — {d.get('explanation', '')}"
                )
            if st.button("Dismiss Recap", key="btn_dismiss_break_recap"):
                st.session_state["break_recap"] = None
                st.rerun()

    st.divider()
    enabled = st.toggle(
        "⏰ Enable Break Alarm (5-MCQ Wake-Up Gate)",
        value=bool(st.session_state.get("break_enabled", False)),
        key="opt_in_break_alarm_toggle",
    )
    st.session_state["break_enabled"] = enabled
    if not enabled:
        return

    if st.session_state.get("break_active") and st.session_state.get("break_end_ts"):
        @st.fragment(run_every=1)
        def _break_countdown() -> None:
            if check_break_alarm_state(st.session_state, subjects=subjects):
                st.rerun()
            rem = max(0, int(round(float(st.session_state["break_end_ts"]) - time.time())))
            mins, secs = divmod(rem, 60)
            st.info(f"☕ Break in progress — **{mins:02d}:{secs:02d}** remaining before 5-MCQ wake-up alarm.")

        _break_countdown()
        if st.button("⏹ Cancel / Stop Break", use_container_width=True, key="btn_cancel_break"):
            cancel_break_timer(st.session_state)
            st.rerun()
        return

    preset = st.radio(
        "Break Duration",
        ["5 min", "10 min", "15 min", "Custom"],
        horizontal=True,
        key="break_duration_preset",
    )
    if preset == "Custom":
        dur_mins = float(st.number_input("Custom Minutes", min_value=1, max_value=60, value=7, key="break_custom_mins"))
    else:
        dur_mins = float(preset.split()[0])

    c1, c2 = st.columns(2)
    with c1:
        if st.button("☕ Start Break", type="primary", use_container_width=True, key="btn_start_break"):
            start_break_timer(st.session_state, duration_minutes=dur_mins, subjects=subjects)
            st.rerun()
    with c2:
        if st.button("🔔 Test Alarm Now", use_container_width=True, key="btn_test_break_alarm"):
            trigger_test_alarm(st.session_state, subjects=subjects)
            st.rerun()
