"""
tests/test_calendar_export.py - RFC-5545 (.ics), Printable HTML & Sanitized CSV Export Tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.calendar_export import (
    build_weekly_printable_html,
    build_weekly_schedule_csv,
    escape_ics_text,
    generate_study_schedule_ics,
)


def test_escape_ics_text_handles_special_characters() -> None:
    raw = "Algorithms; Trees, Graphs\nLine 2\\Path"
    escaped = escape_ics_text(raw)
    assert escaped == "Algorithms\\; Trees\\, Graphs\\nLine 2\\\\Path"


def test_generate_study_schedule_ics_rfc5545_structure_and_timestamps() -> None:
    profile = {
        "full_name": "Shubham",
        "target_goal": "GATE, 2026; CS",
        "target_deadline": "2026-12-20",
        "preferred_window": "Morning",
    }
    todays_blocks = [
        {
            "scheduled_date": "2026-12-03",
            "subject_name": "Algorithms",
            "topic_focus": "DP, Graphs; Trees",
            "block_type": "Deep Work",
            "duration_mins": 60,
            "status": "Pending",
        }
    ]
    roadmap = [
        {
            "date": "2026-12-04",
            "day": "Fri",
            "primary_subject": "DBMS",
            "secondary_subject": "SQL",
            "planned_hours": 3.0,
            "focus_mode": "Active Recall",
        }
    ]

    ics = generate_study_schedule_ics(profile, weekly_roadmap=roadmap, todays_blocks=todays_blocks)
    assert ics.startswith("BEGIN:VCALENDAR\r\n")
    assert "VERSION:2.0\r\n" in ics
    assert ics.endswith("END:VCALENDAR\r\n")

    # Morning window starts at 07:00 -> 070000 to 080000 for 60 mins
    assert "DTSTART:20261203T070000\r\n" in ics
    assert "DTEND:20261203T080000\r\n" in ics

    # 15-minute reminder alarm
    assert "BEGIN:VALARM\r\nTRIGGER:-PT15M\r\nACTION:DISPLAY\r\n" in ics

    # Special characters escaped in SUMMARY / DESCRIPTION
    assert "DP\\, Graphs\\; Trees" in ics
    assert "Target Deadline: GATE\\, 2026\\; CS" in ics


def test_printable_html_and_csv_sanitization() -> None:
    profile = {
        "full_name": "<script>alert(1)</script>",
        "target_goal": "GATE",
        "target_deadline": "2026-12-20",
    }
    subjects = [
        {
            "subject_name": "=CMD|'/C calc'!A0",
            "topic_focus": "+SUM(A1:A2)",
            "baseline_score": 70.0,
            "target_score": 90.0,
            "priority_weight": 5,
        }
    ]
    roadmap = [
        {
            "date": "2026-12-04",
            "day": "Fri",
            "primary_subject": "=HYPERLINK(\"http://evil\")",
            "secondary_subject": "OS",
            "planned_hours": 3.0,
            "focus_mode": "Deep Work",
        }
    ]

    html_out = build_weekly_printable_html(profile, weekly_roadmap=roadmap)
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out

    csv_out = build_weekly_schedule_csv(profile, subjects, weekly_roadmap=roadmap)
    assert "'=CMD" in csv_out
    assert "'+SUM" in csv_out
    assert "'=HYPERLINK" in csv_out
