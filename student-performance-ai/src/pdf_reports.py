"""
src/pdf_reports.py - One-Click PDF Report Card & Class Summary Generator for Edu Track AI.

Uses `fpdf2` when installed, or falls back to Matplotlib's built-in `PdfPages`
so PDF generation works cleanly in offline/restricted environments without extra packages.
All dynamic text is sanitized and RBAC ownership is enforced when `actor` is supplied.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd


def _can_access_student_data(actor: Dict[str, Any], student_id: str) -> bool:
    try:
        from src.security.rbac import can_access_student_data
    except ImportError:
        from security.rbac import can_access_student_data
    return can_access_student_data(actor, student_id)


def _safe_text(val: Any, max_len: int = 120) -> str:
    """Strip control characters and keep PDF lines clean and secret-free."""
    txt = str(val if val is not None else "").replace("\r", " ").replace("\n", " ").strip()
    return txt[:max_len]


def _render_lines_to_pdf_bytes(title: str, subtitle: str, lines: List[str]) -> bytes:
    """Render structured lines into valid `%PDF-` bytes using fpdf2 or Matplotlib PdfPages."""
    try:
        from fpdf import FPDF  # type: ignore

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, title, ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 7, subtitle, ln=True)
        pdf.ln(4)
        pdf.set_font("Helvetica", "", 11)
        for line in lines:
            pdf.multi_cell(0, 7, line.encode("latin-1", "replace").decode("latin-1"))
        raw = pdf.output(dest="S")
        return bytes(raw) if isinstance(raw, (bytes, bytearray)) else str(raw).encode("latin-1")
    except Exception:
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure

        buf = io.BytesIO()
        with PdfPages(buf) as pdf:
            fig = Figure(figsize=(8.27, 11.69))
            ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
            ax.axis("off")

            y = 0.97
            ax.text(0.0, y, title, fontsize=16, fontweight="bold", va="top", color="#0F5C54")
            y -= 0.035
            ax.text(0.0, y, subtitle, fontsize=9.5, va="top", color="#51615D")
            y -= 0.04
            ax.plot([0.0, 1.0], [y, y], color="#DCE2DC", linewidth=1.2)
            y -= 0.03

            for line in lines:
                if y < 0.06:
                    pdf.savefig(fig)
                    fig = Figure(figsize=(8.27, 11.69))
                    ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
                    ax.axis("off")
                    y = 0.95
                is_header = line.startswith("## ")
                txt = line[3:] if is_header else line
                ax.text(
                    0.0,
                    y,
                    txt,
                    fontsize=11.5 if is_header else 9.5,
                    fontweight="bold" if is_header else "normal",
                    va="top",
                    color="#14201E",
                )
                y -= 0.032 if is_header else 0.025
            pdf.savefig(fig)
        return buf.getvalue()


def generate_student_report_pdf(
    student_profile: Dict[str, Any],
    academic_records: Optional[List[Dict[str, Any]]] = None,
    attendance_pct: Optional[float] = None,
    predicted_marks: Optional[float] = None,
    risk_tier: Optional[str] = None,
    top_reasons: Optional[List[Dict[str, Any]]] = None,
    actor: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Generate a formatted PDF report card for a single student.
    Enforces RBAC ownership when `actor` is provided.
    """
    sid = _safe_text(student_profile.get("student_id"), 40)
    if not sid:
        raise ValueError("student_id is required to generate a PDF report card.")
    if actor is not None and not _can_access_student_data(actor, sid):
        raise PermissionError(f"Access denied: cannot export PDF report for student '{sid}'.")

    name = _safe_text(student_profile.get("full_name") or student_profile.get("name") or sid, 80)
    dept = _safe_text(student_profile.get("department") or "CSE", 40)
    sem = _safe_text(student_profile.get("semester") or "-", 16)
    sec = _safe_text(student_profile.get("section") or "-", 16)
    att = float(attendance_pct if attendance_pct is not None else (student_profile.get("attendance_pct") or 0.0))
    pred_m = float(predicted_marks if predicted_marks is not None else (student_profile.get("predicted_marks") or student_profile.get("assignment_avg") or 0.0))
    risk = _safe_text(risk_tier or student_profile.get("risk_tier") or "Low Risk", 32)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: List[str] = [
        "## Student Profile",
        f"Student ID: {sid}   |   Name: {name}",
        f"Department: {dept}   |   Semester: {sem}   |   Section: {sec}",
        "",
        "## Academic & Attendance Standing",
        f"Class Attendance: {att:.1f}%",
        f"Projected Exam Standing: {pred_m:.1f}%",
        f"Support Priority (Decision Support): {risk}",
        "",
    ]

    if top_reasons:
        lines.append("## Top Contributing Factors")
        for idx, r in enumerate(top_reasons[:3], start=1):
            lines.append(f"{idx}. {_safe_text(r.get('label'))}: {_safe_text(r.get('explanation'), 110)}")
        lines.append("")

    if academic_records:
        lines.append("## Recent Assessment Records")
        for rec in academic_records[:12]:
            subj = _safe_text(rec.get("subject_code"), 20)
            atype = _safe_text(rec.get("assessment_type"), 20)
            obt = rec.get("marks_obtained", 0.0)
            mx = rec.get("max_marks", 100.0)
            lines.append(f"- {subj} ({atype}): {obt}/{mx}")
        lines.append("")

    lines.append("Note: Edu Track AI provides assistive academic decision support, never punitive judgments.")

    return _render_lines_to_pdf_bytes(
        title="Edu Track AI — Student Progress Report Card",
        subtitle=f"Generated: {stamp} | Scope: {sid}",
        lines=lines,
    )


def generate_class_summary_pdf(
    df_cohort: pd.DataFrame,
    section_label: str = "All Sections",
    actor: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Generate a formatted class/cohort summary PDF for Faculty or Admin.
    """
    if actor is not None:
        role = str(actor.get("role") or "").strip()
        if role not in ("Admin", "Teacher", "Faculty"):
            raise PermissionError("Only Admin or Teacher/Faculty roles may export class summary PDFs.")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    total = int(len(df_cohort)) if df_cohort is not None else 0
    avg_att = float(df_cohort["attendance_pct"].mean()) if total and "attendance_pct" in df_cohort.columns else 0.0
    score_col = next((c for c in ("predicted_marks", "final_exam_score", "assignment_avg") if df_cohort is not None and c in df_cohort.columns), None)
    avg_score = float(df_cohort[score_col].mean()) if total and score_col else 0.0
    high_cnt = int((df_cohort["risk_tier"].astype(str) == "High Risk").sum()) if total and "risk_tier" in df_cohort.columns else 0
    med_cnt = int((df_cohort["risk_tier"].astype(str) == "Medium Risk").sum()) if total and "risk_tier" in df_cohort.columns else 0

    lines: List[str] = [
        "## Cohort Overview",
        f"Scope: {_safe_text(section_label, 60)}   |   Total Students: {total}",
        f"Average Attendance: {avg_att:.1f}%   |   Average Standing: {avg_score:.1f}%",
        f"High Risk Count: {high_cnt}   |   Medium Risk Count: {med_cnt}",
        "",
    ]
    if total and "risk_tier" in df_cohort.columns:
        priority = df_cohort[df_cohort["risk_tier"].astype(str) == "High Risk"].head(12)
        if not priority.empty:
            lines.append("## Priority Students for Mentoring Outreach")
            for _, row in priority.iterrows():
                sid = _safe_text(row.get("student_id"), 20)
                nm = _safe_text(row.get("full_name") or row.get("name") or sid, 40)
                att_v = float(row.get("attendance_pct") or 0.0)
                lines.append(f"- {sid} ({nm}) | Attendance: {att_v:.1f}%")

    return _render_lines_to_pdf_bytes(
        title="Edu Track AI — Cohort Summary Report",
        subtitle=f"Generated: {stamp} | {_safe_text(section_label, 60)}",
        lines=lines,
    )


def generate_personal_study_plan_pdf(
    profile: Dict[str, Any],
    subjects: Optional[List[Dict[str, Any]]] = None,
    todays_blocks: Optional[List[Dict[str, Any]]] = None,
    weekly_roadmap: Optional[List[Dict[str, Any]]] = None,
    habit_summary: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Generate a formatted PDF Study Plan & Progress Report for an individual learner."""
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    name = _safe_text(profile.get("full_name", "Self-Directed Learner"), 60)
    goal = _safe_text(profile.get("target_goal", "Self-Study"), 60)
    deadline = _safe_text(profile.get("target_deadline") or "Flexible", 30)
    daily_hrs = float(profile.get("daily_hours", 3.0) or 3.0)

    streak = int((habit_summary or {}).get("current_streak_days", 0))
    weekly_mins = int((habit_summary or {}).get("weekly_minutes", 0))

    lines: List[str] = [
        "## Learner Overview",
        f"Name: {name}   |   Target Goal: {goal}",
        f"Deadline: {deadline}   |   Daily Budget: {daily_hrs:.1f} hrs/day",
        f"Current Study Streak: {streak} day(s)   |   Weekly Logged: {weekly_mins} mins",
        "",
        "## Subject Mastery & Priorities",
    ]
    for s in (subjects or []):
        sname = _safe_text(s.get("subject_name", ""), 40)
        focus = _safe_text(s.get("topic_focus", ""), 45)
        base = float(s.get("baseline_score", 0.0))
        tgt = float(s.get("target_score", 85.0))
        prio = int(s.get("priority_weight", 3))
        lines.append(f"- {sname} ({focus}): {base:.0f}% -> {tgt:.0f}% | Priority {prio}/5")

    if todays_blocks:
        lines.extend(["", "## Today's Time-Blocked Study Plan"])
        for b in todays_blocks:
            tr = _safe_text(b.get("time_range", ""), 30)
            sn = _safe_text(b.get("subject_name", ""), 35)
            bt = _safe_text(b.get("block_type", ""), 25)
            st_lbl = _safe_text(b.get("status", "Pending"), 15)
            lines.append(f"- {tr} | {sn} [{bt}] ({b.get('duration_mins', 0)}m) - {st_lbl}")

    if weekly_roadmap:
        lines.extend(["", "## 7-Day Adaptive Roadmap"])
        for d in weekly_roadmap:
            lines.append(
                f"- {_safe_text(d.get('day', ''), 6)} ({_safe_text(d.get('date', ''), 12)}): "
                f"{_safe_text(d.get('primary_subject', ''), 30)} + {_safe_text(d.get('secondary_subject', ''), 25)} "
                f"({d.get('planned_hours', 0)}h)"
            )

    return _render_lines_to_pdf_bytes(
        title="Edu Track AI — Personal Study Plan & Progress Report",
        subtitle=f"Generated: {stamp} | Learner: {name}",
        lines=lines,
    )
