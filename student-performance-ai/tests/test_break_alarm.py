"""
tests/test_break_alarm.py - Opt-In Break Alarm & 5-MCQ Wake-Up Gate Tests.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from ui.break_alarm import (
    attempt_unlock_break_gate,
    cancel_break_timer,
    check_break_alarm_state,
    init_break_session_state,
    start_break_timer,
)


def test_alarm_stays_off_unless_explicitly_started() -> None:
    state: Dict[str, Any] = {}
    init_break_session_state(state)

    assert state["break_enabled"] is False
    assert state["break_active"] is False
    assert state["alarm_ringing"] is False
    assert check_break_alarm_state(state, now_ts=10_000.0) is False
    assert state["alarm_ringing"] is False


def test_alarm_triggers_when_break_end_ts_expires_and_cancel_works_before_expiry() -> None:
    state: Dict[str, Any] = {}
    subjects = [{"subject_name": "Data Structures & Algorithms", "status": "Active"}]

    start_break_timer(state, duration_minutes=5, subjects=subjects, now_ts=1000.0)
    assert state["break_active"] is True
    assert state["alarm_ringing"] is False
    assert len(state["break_mcqs"]) == 5

    # Still running before expiry -> alarm off, cancel works
    assert check_break_alarm_state(state, subjects=subjects, now_ts=1100.0) is False
    assert cancel_break_timer(state) is True
    assert state["break_active"] is False

    # Re-start and let timer expire -> alarm triggers and cannot be cancelled
    start_break_timer(state, duration_minutes=5, subjects=subjects, now_ts=2000.0)
    assert check_break_alarm_state(state, subjects=subjects, now_ts=2300.0) is True
    assert state["alarm_ringing"] is True
    assert state["break_active"] is False
    assert cancel_break_timer(state) is False


def test_unlock_fails_with_fewer_than_5_answered_and_succeeds_even_with_0_correct() -> None:
    state: Dict[str, Any] = {}
    subjects = [{"subject_name": "Operating Systems", "status": "Active"}]
    start_break_timer(state, duration_minutes=5, subjects=subjects, now_ts=100.0)
    assert check_break_alarm_state(state, subjects=subjects, now_ts=500.0) is True

    questions = state["break_mcqs"]
    assert len(questions) == 5

    # 0 answered -> locked
    r0 = attempt_unlock_break_gate(state, {})
    assert r0["unlocked"] is False
    assert r0["answered_count"] == 0
    assert state["alarm_ringing"] is True

    # 4 answered -> still locked
    partial_ans = {int(q["id"]): q["options"][0] for q in questions[:4]}
    r4 = attempt_unlock_break_gate(state, partial_ans)
    assert r4["unlocked"] is False
    assert r4["answered_count"] == 4
    assert state["alarm_ringing"] is True

    # 5 answered with ALL WRONG answers (0/5 correct) -> STILL UNLOCKS!
    wrong_ans = {}
    for q in questions:
        wrong_opt = next(opt for opt in q["options"] if opt != q["answer"])
        wrong_ans[int(q["id"])] = wrong_opt

    r5 = attempt_unlock_break_gate(state, wrong_ans)
    assert r5["unlocked"] is True
    assert r5["answered_count"] == 5
    assert r5["correct_count"] == 0
    assert state["alarm_ringing"] is False
