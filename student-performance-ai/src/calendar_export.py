"""
src/calendar_export.py - RFC-5545 (.ics), Printable HTML & Sanitized CSV Schedule Export.

Exports an individual learner's daily/weekly study blocks and exam deadlines into:
- Valid RFC-5545 `.ics` calendar events with 15-minute reminder alarms (`TRIGGER:-PT15M`)
- Escaped printable HTML weekly schedule (`html.escape`)
- Formula-injection-safe CSV schedule (`sanitize_csv_cell`)
"""

from __future__ import annotations

import csv
import html
import io
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

_WINDOW_START_HOUR: Dict[str, int] = {
    "Morning": 7,
    "Afternoon": 14,
    "Evening": 18,
    "Night": 21,
}


def escape_ics_text(value: Any) -> str:
    """Escape RFC-5545 special characters (backslash, semicolon, comma, newline)."""
    txt = str(value if value is not None else "")
    txt = txt.replace("\\", "\\\\")
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = txt.replace("\n", "\\n")
    txt = txt.replace(";", "\\;")
    txt = txt.replace(",", "\\,")
    return txt


def _fmt_ics_dt(dt: datetime) -> str:
    return dt.strftime("%Y%m%dT%H%M%S")


def _sanitize_csv_cell(value: Any) -> str:
    try:
        from src.security.sanitization import sanitize_csv_cell
        return sanitize_csv_cell(value)
    except Exception:
        text = "" if value is None else str(value)
        return "'" + text if text and text[0] in ("=", "+", "-", "@", "\t", "\r") else text


def generate_study_schedule_ics(
    profile: Dict[str, Any],
    weekly_roadmap: Optional[List[Dict[str, Any]]] = None,
    todays_blocks: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Generate a valid RFC-5545 `.ics` calendar string from the learner's study blocks,
    weekly roadmap, and target exam deadline, including 15-minute reminder alarms.
    """
    window = str(profile.get("preferred_window", "Evening"))
    start_hour = _WINDOW_START_HOUR.get(window, 18)
    dtstamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    lines: List[str] = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//EduTrack AI//Personal Study Agent//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
    ]

    def _append_event(summary: str, description: str, start_dt: datetime, end_dt: datetime) -> None:
        uid = f"{uuid.uuid4()}@edutrack.ai"
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{uid}",
                f"DTSTAMP:{dtstamp}",
                f"DTSTART:{_fmt_ics_dt(start_dt)}",
                f"DTEND:{_fmt_ics_dt(end_dt)}",
                f"SUMMARY:{escape_ics_text(summary)}",
                f"DESCRIPTION:{escape_ics_text(description)}",
                "BEGIN:VALARM",
                "TRIGGER:-PT15M",
                "ACTION:DISPLAY",
                f"DESCRIPTION:{escape_ics_text('Reminder: ' + summary)}",
                "END:VALARM",
                "END:VEVENT",
            ]
        )

    # 1. Today's granular time-blocked sessions
    if todays_blocks:
        cursor = datetime.combine(date.today(), datetime.min.time()).replace(hour=start_hour, minute=0)
        for blk in todays_blocks:
            dur = max(15, int(blk.get("duration_mins", 45) or 45))
            sched_str = str(blk.get("scheduled_date") or date.today().isoformat())[:10]
            try:
                base_d = date.fromisoformat(sched_str)
            except ValueError:
                base_d = date.today()
            start_dt = datetime.combine(base_d, cursor.time())
            end_dt = start_dt + timedelta(minutes=dur)
            summary = f"{blk.get('subject_name', 'Study')} [{blk.get('block_type', 'Focus')}]"
            desc = f"Topic Focus: {blk.get('topic_focus') or 'Core Concepts'} | Status: {blk.get('status', 'Pending')}"
            _append_event(summary, desc, start_dt, end_dt)
            cursor = end_dt + timedelta(minutes=10)

    # 2. Weekly adaptive roadmap sessions
    for day_item in (weekly_roadmap or []):
        d_str = str(day_item.get("date") or "")[:10]
        try:
            d_obj = date.fromisoformat(d_str)
        except ValueError:
            continue
        hrs = max(0.5, float(day_item.get("planned_hours", 2.0) or 2.0))
        start_dt = datetime.combine(d_obj, datetime.min.time()).replace(hour=start_hour, minute=0)
        end_dt = start_dt + timedelta(minutes=int(round(hrs * 60)))
        prim = str(day_item.get("primary_subject") or "Study Session")
        sec = str(day_item.get("secondary_subject") or "")
        mode = str(day_item.get("focus_mode") or "Study")
        summary = f"Study Plan: {prim}" + (f" + {sec}" if sec else "")
        desc = f"Mode: {mode} | Planned: {hrs:.1f}h"
        _append_event(summary, desc, start_dt, end_dt)

    # 3. Target exam / goal deadline event
    dl_str = str(profile.get("target_deadline") or "").strip()[:10]
    if dl_str:
        try:
            dl_date = date.fromisoformat(dl_str)
            start_dt = datetime.combine(dl_date, datetime.min.time()).replace(hour=9, minute=0)
            end_dt = start_dt + timedelta(hours=2)
            goal = str(profile.get("target_goal") or "Target Exam")
            _append_event(
                f"Target Deadline: {goal}",
                f"Goal milestone for {profile.get('full_name', 'Learner')}",
                start_dt,
                end_dt,
            )
        except ValueError:
            pass

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def build_weekly_printable_html(
    profile: Dict[str, Any],
    weekly_roadmap: Optional[List[Dict[str, Any]]] = None,
    todays_blocks: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Generate a clean, XSS-escaped printable HTML weekly study schedule."""
    safe_name = html.escape(str(profile.get("full_name") or "Learner"), quote=True)
    safe_goal = html.escape(str(profile.get("target_goal") or "Self-Study"), quote=True)
    safe_dl = html.escape(str(profile.get("target_deadline") or "Flexible"), quote=True)

    rows_html = ""
    for d in (weekly_roadmap or []):
        rows_html += (
            "<tr>"
            f"<td>{html.escape(str(d.get('day', '')), quote=True)} ({html.escape(str(d.get('date', '')), quote=True)})</td>"
            f"<td>{html.escape(str(d.get('primary_subject', '')), quote=True)}</td>"
            f"<td>{html.escape(str(d.get('secondary_subject', '')), quote=True)}</td>"
            f"<td>{float(d.get('planned_hours', 0.0)):.1f} hrs</td>"
            f"<td>{html.escape(str(d.get('focus_mode', '')), quote=True)}</td>"
            "</tr>"
        )

    today_html = ""
    for b in (todays_blocks or []):
        today_html += (
            f"<li><strong>{html.escape(str(b.get('time_range', '')), quote=True)}</strong> — "
            f"{html.escape(str(b.get('subject_name', '')), quote=True)} "
            f"({int(b.get('duration_mins', 0))} mins • {html.escape(str(b.get('block_type', '')), quote=True)})</li>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>EduTrack AI — Weekly Study Schedule</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; color: #0f172a; max-width: 860px; margin: 24px auto; padding: 0 16px; }}
  h1 {{ color: #0f5c54; margin-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 14px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; font-size: 0.92rem; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <h1>EduTrack AI — Weekly Study Schedule</h1>
  <p><strong>Learner:</strong> {safe_name} &nbsp;|&nbsp; <strong>Goal:</strong> {safe_goal} &nbsp;|&nbsp; <strong>Deadline:</strong> {safe_dl}</p>
  <h2>Today's Study Blocks</h2>
  <ul>{today_html or '<li>No blocks scheduled today.</li>'}</ul>
  <h2>7-Day Adaptive Roadmap</h2>
  <table>
    <thead><tr><th>Day</th><th>Primary Focus</th><th>Secondary Focus</th><th>Hours</th><th>Mode</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</body>
</html>"""


def build_weekly_schedule_csv(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    weekly_roadmap: Optional[List[Dict[str, Any]]] = None,
    todays_blocks: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build a formula-injection-safe CSV combining weekly roadmap, today's blocks, and subjects."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Type", "Date / Time", "Primary Subject", "Secondary / Topic", "Duration / Hours", "Mode / Status"])

    for d in (weekly_roadmap or []):
        writer.writerow(
            [
                _sanitize_csv_cell("Weekly Roadmap"),
                _sanitize_csv_cell(f"{d.get('day', '')} {d.get('date', '')}"),
                _sanitize_csv_cell(d.get("primary_subject", "")),
                _sanitize_csv_cell(d.get("secondary_subject", "")),
                _sanitize_csv_cell(f"{float(d.get('planned_hours', 0.0)):.1f}h"),
                _sanitize_csv_cell(d.get("focus_mode", "")),
            ]
        )

    for b in (todays_blocks or []):
        writer.writerow(
            [
                _sanitize_csv_cell("Today Block"),
                _sanitize_csv_cell(f"{b.get('scheduled_date', '')} {b.get('time_range', '')}"),
                _sanitize_csv_cell(b.get("subject_name", "")),
                _sanitize_csv_cell(b.get("topic_focus", "")),
                _sanitize_csv_cell(f"{int(b.get('duration_mins', 0))}m"),
                _sanitize_csv_cell(b.get("status", "Pending")),
            ]
        )

    for s in subjects:
        writer.writerow(
            [
                _sanitize_csv_cell("Subject"),
                _sanitize_csv_cell(profile.get("target_deadline", "")),
                _sanitize_csv_cell(s.get("subject_name", "")),
                _sanitize_csv_cell(s.get("topic_focus", "")),
                _sanitize_csv_cell(f"{float(s.get('baseline_score', 0.0)):.0f}% -> {float(s.get('target_score', 85.0)):.0f}%"),
                _sanitize_csv_cell(f"Priority {s.get('priority_weight', 3)}/5"),
            ]
        )

    return buf.getvalue()
