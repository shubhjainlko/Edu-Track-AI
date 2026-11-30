"""
reports.py - Comprehensive Academic & Attendance Reporting Engine for Edu Track AI.

Generates individual student diagnostic reports (with topic strengths/weaknesses),
class-wide cohort analytics (students needing attention), semester roll-ups,
and robust CSV exports.
"""

import sys
import os
import csv
import html
from datetime import datetime
from pathlib import Path
from typing import Optional, Union, Dict, Any, List

# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

try:
    from src.db import get_connection, init_db, get_student_by_id, rows_to_dicts
    from src.academic_manager import (
        calculate_attendance_summary,
        calculate_marks_summary,
        StudentNotFoundError,
        ValidationError
    )
except ImportError:
    from db import get_connection, init_db, get_student_by_id, rows_to_dicts
    from academic_manager import (
        calculate_attendance_summary,
        calculate_marks_summary,
        StudentNotFoundError,
        ValidationError
    )


def generate_student_report(
    student_id: str,
    db_path: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Generate a 360-degree academic & attendance diagnostic report for a single student.
    Identifies overall performance, attendance compliance, and strongest/weakest subjects and topics.

    Args:
        student_id: Unique student identifier (e.g., 'STU1001').
        db_path: Optional custom path to SQLite database.

    Returns:
        Dict[str, Any]: Structured student diagnostic report.

    Raises:
        StudentNotFoundError: If the student does not exist.
        ValidationError: If student_id is empty.
    """
    if not student_id or not str(student_id).strip():
        raise ValidationError("Field 'student_id' cannot be blank.")
    sid_clean = str(student_id).strip()

    init_db(db_path)
    student = get_student_by_id(sid_clean, db_path=db_path)
    if not student:
        raise StudentNotFoundError(f"Student '{sid_clean}' does not exist in the database.")

    # 1. Attendance Summary
    att_summary = calculate_attendance_summary(student_id=sid_clean, db_path=db_path)
    total_classes = att_summary["total_classes"]
    attended_count = att_summary["attended_count"]
    overall_att_pct = att_summary["attendance_percentage"]
    is_low_att = att_summary["is_low_attendance"]

    # 2. Marks Summary & Breakdowns
    marks_summary = calculate_marks_summary(student_id=sid_clean, db_path=db_path)
    overall_marks_pct = marks_summary["average_percentage"]
    assessment_breakdown = marks_summary["assessment_breakdown"]
    topic_breakdown = marks_summary["topic_breakdown"]

    # 3. Per-Subject Analytics
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        # Query distinct subjects student has records in
        subj_sql = """
        SELECT DISTINCT s.subject_code, s.subject_name
        FROM subjects s
        LEFT JOIN academic_records ar ON s.subject_code = ar.subject_code AND ar.student_id = ?
        LEFT JOIN attendance_records atr ON s.subject_code = atr.subject_code AND atr.student_id = ?
        WHERE ar.id IS NOT NULL OR atr.id IS NOT NULL;
        """
        cursor.execute(subj_sql, (sid_clean, sid_clean))
        subjects_active = rows_to_dicts(cursor)

    subjects_summary: Dict[str, Dict[str, Any]] = {}
    for row in subjects_active:
        s_code = row["subject_code"]
        s_name = row["subject_name"]
        s_att = calculate_attendance_summary(student_id=sid_clean, subject_code=s_code, db_path=db_path)
        s_marks = calculate_marks_summary(student_id=sid_clean, subject_code=s_code, db_path=db_path)
        subjects_summary[s_code] = {
            "subject_name": s_name,
            "attendance_percentage": s_att["attendance_percentage"],
            "marks_percentage": s_marks["average_percentage"],
            "total_marks_obtained": s_marks["total_marks_obtained"],
            "total_max_marks": s_marks["total_max_marks"],
            "is_low_attendance": s_att["is_low_attendance"]
        }

    # 4. Identify Strongest & Weakest Subjects
    sorted_subjects = sorted(
        [(code, data["marks_percentage"]) for code, data in subjects_summary.items() if data["total_max_marks"] > 0],
        key=lambda x: x[1]
    )
    weakest_subject = sorted_subjects[0] if sorted_subjects else (None, 0.0)
    strongest_subject = sorted_subjects[-1] if sorted_subjects else (None, 0.0)

    # 5. Identify Strongest & Weakest Topics
    sorted_topics = sorted(
        [(top, data["percentage"]) for top, data in topic_breakdown.items() if data["max_marks"] > 0],
        key=lambda x: x[1]
    )
    weakest_topics = [t for t in sorted_topics if t[1] < 60.0] or (sorted_topics[:2] if sorted_topics else [])
    strongest_topics = [t for t in sorted_topics if t[1] >= 80.0] or (sorted_topics[-2:] if sorted_topics else [])

    # Early Warning Status
    needs_attention = is_low_att or (overall_marks_pct < 50.0 and marks_summary["total_max_marks"] > 0)
    attention_reasons = []
    if is_low_att:
        attention_reasons.append(f"Low Attendance ({overall_att_pct}%)")
    if overall_marks_pct < 50.0 and marks_summary["total_max_marks"] > 0:
        attention_reasons.append(f"Low Academic Performance ({overall_marks_pct}%)")

    return {
        "student_id": sid_clean,
        "full_name": student["full_name"],
        "department": student["department"],
        "semester": student["semester"],
        "email": student["email"],
        "status": student["status"],
        "overall_attendance_pct": overall_att_pct,
        "total_classes": total_classes,
        "attended_classes": attended_count,
        "is_low_attendance": is_low_att,
        "overall_marks_pct": overall_marks_pct,
        "total_marks_obtained": marks_summary["total_marks_obtained"],
        "total_max_marks": marks_summary["total_max_marks"],
        "assessment_breakdown": assessment_breakdown,
        "topic_breakdown": topic_breakdown,
        "subjects_summary": subjects_summary,
        "strongest_subject": {"subject_code": strongest_subject[0], "percentage": strongest_subject[1]} if strongest_subject[0] else None,
        "weakest_subject": {"subject_code": weakest_subject[0], "percentage": weakest_subject[1]} if weakest_subject[0] else None,
        "strongest_topics": [{"topic": t[0], "percentage": t[1]} for t in strongest_topics],
        "weakest_topics": [{"topic": t[0], "percentage": t[1]} for t in weakest_topics],
        "needs_attention": needs_attention,
        "attention_reasons": attention_reasons
    }


def generate_class_report(
    department: str,
    semester: int,
    db_path: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Generate class-wide cohort analytics for a specific department & semester.
    Computes cohort averages, attendance compliance, and lists students needing immediate intervention.

    Args:
        department: Academic department (e.g., 'Computer Science').
        semester: Academic semester (1-12).
        db_path: Optional custom path to SQLite database.

    Returns:
        Dict[str, Any]: Class cohort analytics and student roster.
    """
    if not department or not str(department).strip():
        raise ValidationError("Field 'department' cannot be blank.")
    dept_clean = str(department).strip()

    try:
        sem_int = int(semester)
    except (TypeError, ValueError):
        raise ValidationError(f"Field 'semester' must be an integer. Got: {semester}")

    init_db(db_path)

    # 1. Fetch all students in this cohort
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT student_id, full_name, email, status
            FROM students
            WHERE department = ? AND semester = ?
            ORDER BY student_id ASC;
            """,
            (dept_clean, sem_int)
        )
        students = rows_to_dicts(cursor)

    if not students:
        return {
            "department": dept_clean,
            "semester": sem_int,
            "total_students": 0,
            "class_average_marks_pct": 0.0,
            "class_average_attendance_pct": 0.0,
            "students_needing_attention": [],
            "student_roster": []
        }

    student_roster: List[Dict[str, Any]] = []
    students_needing_attention: List[Dict[str, Any]] = []

    total_marks_pct_sum = 0.0
    total_att_pct_sum = 0.0
    students_with_marks = 0
    students_with_att = 0

    for s in students:
        sid = s["student_id"]
        # Individual summaries
        att = calculate_attendance_summary(student_id=sid, db_path=db_path)
        marks = calculate_marks_summary(student_id=sid, db_path=db_path)

        att_pct = att["attendance_percentage"]
        marks_pct = marks["average_percentage"]

        if att["total_classes"] > 0:
            total_att_pct_sum += att_pct
            students_with_att += 1

        if marks["total_max_marks"] > 0:
            total_marks_pct_sum += marks_pct
            students_with_marks += 1

        is_low_att = att["is_low_attendance"]
        is_low_marks = (marks_pct < 50.0 and marks["total_max_marks"] > 0)
        flagged = is_low_att or is_low_marks

        reasons = []
        if is_low_att:
            reasons.append(f"Low Attendance ({att_pct}%)")
        if is_low_marks:
            reasons.append(f"Low Performance ({marks_pct}%)")

        entry = {
            "student_id": sid,
            "full_name": s["full_name"],
            "email": s["email"],
            "status": s["status"],
            "attendance_percentage": att_pct,
            "total_classes": att["total_classes"],
            "marks_percentage": marks_pct,
            "total_marks_obtained": marks["total_marks_obtained"],
            "needs_attention": flagged,
            "attention_reasons": reasons
        }
        student_roster.append(entry)

        if flagged:
            students_needing_attention.append(entry)

    avg_marks = round(total_marks_pct_sum / students_with_marks, 1) if students_with_marks > 0 else 0.0
    avg_att = round(total_att_pct_sum / students_with_att, 1) if students_with_att > 0 else 0.0

    return {
        "department": dept_clean,
        "semester": sem_int,
        "total_students": len(students),
        "students_with_attendance_records": students_with_att,
        "students_with_assessment_records": students_with_marks,
        "class_average_marks_pct": avg_marks,
        "class_average_attendance_pct": avg_att,
        "at_risk_count": len(students_needing_attention),
        "students_needing_attention": students_needing_attention,
        "student_roster": student_roster
    }


def generate_semester_report(
    semester: int,
    db_path: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Generate an institution-level roll-up report for an entire academic semester
    aggregated across departments and curriculum subjects.

    Args:
        semester: Academic semester (1-12).
        db_path: Optional custom path to SQLite database.

    Returns:
        Dict[str, Any]: Semester roll-up analytics with department and subject breakdowns.
    """
    try:
        sem_int = int(semester)
    except (TypeError, ValueError):
        raise ValidationError(f"Field 'semester' must be an integer. Got: {semester}")

    init_db(db_path)

    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        # 1. Distinct departments for this semester
        cursor.execute(
            """
            SELECT DISTINCT department
            FROM students
            WHERE semester = ?
            ORDER BY department ASC;
            """,
            (sem_int,)
        )
        departments = [row["department"] for row in rows_to_dicts(cursor)]

        # 2. Distinct subjects for this semester
        cursor.execute(
            """
            SELECT subject_code, subject_name, department, credits
            FROM subjects
            WHERE semester = ?
            ORDER BY subject_code ASC;
            """,
            (sem_int,)
        )
        subjects = rows_to_dicts(cursor)

    department_breakdown: List[Dict[str, Any]] = []
    total_students_cohort = 0
    total_at_risk_cohort = 0
    weighted_marks_sum = 0.0
    weighted_att_sum = 0.0

    for dept in departments:
        cls_rep = generate_class_report(dept, sem_int, db_path=db_path)
        total_students_cohort += cls_rep["total_students"]
        total_at_risk_cohort += cls_rep["at_risk_count"]
        weighted_marks_sum += (cls_rep["class_average_marks_pct"] * cls_rep["total_students"])
        weighted_att_sum += (cls_rep["class_average_attendance_pct"] * cls_rep["total_students"])

        department_breakdown.append({
            "department": dept,
            "student_count": cls_rep["total_students"],
            "average_marks_pct": cls_rep["class_average_marks_pct"],
            "average_attendance_pct": cls_rep["class_average_attendance_pct"],
            "at_risk_count": cls_rep["at_risk_count"]
        })

    # Subject performance roll-up
    subject_breakdown: List[Dict[str, Any]] = []
    for subj in subjects:
        s_code = subj["subject_code"]
        s_marks = calculate_marks_summary(subject_code=s_code, db_path=db_path)
        s_att = calculate_attendance_summary(subject_code=s_code, db_path=db_path)

        subject_breakdown.append({
            "subject_code": s_code,
            "subject_name": subj["subject_name"],
            "department": subj["department"],
            "credits": subj["credits"],
            "average_marks_pct": s_marks["average_percentage"] if isinstance(s_marks, dict) else 0.0,
            "total_marks_assessed": s_marks["total_marks_obtained"] if isinstance(s_marks, dict) else 0.0
        })

    overall_avg_marks = round(weighted_marks_sum / total_students_cohort, 1) if total_students_cohort > 0 else 0.0
    overall_avg_att = round(weighted_att_sum / total_students_cohort, 1) if total_students_cohort > 0 else 0.0

    return {
        "semester": sem_int,
        "total_departments": len(departments),
        "total_subjects": len(subjects),
        "total_enrolled_students": total_students_cohort,
        "total_at_risk_students": total_at_risk_cohort,
        "overall_average_marks_pct": overall_avg_marks,
        "overall_average_attendance_pct": overall_avg_att,
        "departments_summary": department_breakdown,
        "subjects_summary": subject_breakdown
    }


def export_report_to_csv(
    report_data: Union[Any, List[Dict[str, Any]], Dict[str, Any]],
    output_path: Union[str, Path]
) -> str:
    """
    Save report data (Pandas DataFrame, list of dicts, or dictionary) cleanly to a CSV file.
    Ensures parent directories are created automatically.

    Args:
        report_data: Pandas DataFrame, list of dictionaries, or single summary dictionary.
        output_path: Target destination path for the exported CSV file.

    Returns:
        str: Absolute file path of the successfully exported CSV.
    """
    dest_path = Path(output_path).expanduser().resolve()
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Check if report_data has a DataFrame to_csv method
    if hasattr(report_data, "to_csv"):
        try:
            from src.security.sanitization import sanitize_dataframe_for_csv
            sanitize_dataframe_for_csv(report_data).to_csv(str(dest_path), index=False)
        except Exception:
            report_data.to_csv(str(dest_path), index=False)
        return str(dest_path)

    # 2. Try using pandas if available
    try:
        import pandas as pd
        from src.security.sanitization import sanitize_dataframe_for_csv
        if isinstance(report_data, list):
            df = pd.DataFrame(report_data)
        elif isinstance(report_data, dict):
            # Check if dict has a list of rows like 'student_roster' or 'departments_summary'
            if "student_roster" in report_data:
                df = pd.DataFrame(report_data["student_roster"])
            elif "departments_summary" in report_data:
                df = pd.DataFrame(report_data["departments_summary"])
            else:
                df = pd.DataFrame([report_data])
        else:
            df = pd.DataFrame(report_data)
        sanitize_dataframe_for_csv(df).to_csv(str(dest_path), index=False)
        return str(dest_path)
    except (ImportError, Exception):
        pass

    # 3. Fallback: Python standard library csv module
    rows: List[Dict[str, Any]] = []
    if isinstance(report_data, list):
        rows = [r for r in report_data if isinstance(r, dict)]
    elif isinstance(report_data, dict):
        if "student_roster" in report_data and isinstance(report_data["student_roster"], list):
            rows = report_data["student_roster"]
        elif "departments_summary" in report_data and isinstance(report_data["departments_summary"], list):
            rows = report_data["departments_summary"]
        else:
            rows = [report_data]

    if not rows:
        with open(dest_path, "w", newline="", encoding="utf-8") as f:
            f.write("")
        return str(dest_path)

    fieldnames = list(rows[0].keys())
    with open(dest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    return str(dest_path)


def _esc(val: Any, default: str = "—") -> str:
    """Safely HTML-escape any value with quote escaping enabled."""
    if val is None or (isinstance(val, str) and not val.strip()):
        return html.escape(default, quote=True)
    return html.escape(str(val), quote=True)


def build_sanitized_summary_csv(records: List[Dict[str, Any]]) -> bytes:
    """
    Serialize summary records into UTF-8 CSV bytes with spreadsheet formula-injection
    prefixes (=, +, -, @, \\t, \\r) neutralized.
    """
    import pandas as pd
    from src.security.sanitization import sanitize_dataframe_for_csv

    if not records:
        return b""
    df = pd.DataFrame(records)
    safe_df = sanitize_dataframe_for_csv(df)
    return safe_df.to_csv(index=False).encode("utf-8")


def build_escaped_html_summary_report(
    title: str,
    subtitle: str,
    rows: List[Dict[str, Any]],
) -> str:
    """
    Build a self-contained, XSS-safe HTML summary report escaping all dynamic
    titles, column headers, and cell values via html.escape().
    """
    safe_title = _esc(title, "Edu Track AI Summary Report")
    safe_subtitle = _esc(subtitle, "")

    if not rows:
        table_html = "<p>No records available for this summary.</p>"
    else:
        headers = list(rows[0].keys())
        th_cells = "".join(f"<th>{_esc(h)}</th>" for h in headers)
        body_rows = []
        for r in rows:
            tds = "".join(f"<td>{_esc(r.get(h))}</td>" for h in headers)
            body_rows.append(f"<tr>{tds}</tr>")
        table_html = (
            f"<table><thead><tr>{th_cells}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody></table>"
        )

    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        f"<title>{safe_title}</title>"
        "<style>body{font-family:Inter,Arial,sans-serif;background:#F3F4F6;color:#1F2937;padding:24px;}"
        ".card{background:#FFFFFF;border:1px solid #E5E7EB;padding:20px;max-width:1100px;margin:auto;}"
        "h1{color:#0B3B60;margin:0 0 6px 0;}p.sub{color:#4B5563;margin:0 0 16px 0;}"
        "table{width:100%;border-collapse:collapse;font-size:13px;}"
        "th,td{border:1px solid #E5E7EB;padding:8px 10px;text-align:left;}"
        "th{background:#0B3B60;color:#FFFFFF;}"
        ".notice{margin-top:16px;padding:10px 12px;background:#EEF2FF;border-left:4px solid #6366F1;font-size:12px;}"
        "</style></head><body><div class='card'>"
        f"<h1>{safe_title}</h1><p class='sub'>{safe_subtitle}</p>"
        f"{table_html}"
        "<div class='notice'><strong>Decision-Support Notice:</strong> "
        "Predictions and risk indicators are assistive signals to support advising and study planning, never punitive judgments.</div>"
        "</div></body></html>"
    )


def render_student_summary_html(
    student_report: Dict[str, Any],
    prediction_summary: Optional[Dict[str, Any]] = None,
    recommendation_plan: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Render a clean, self-contained, print-ready HTML summary report for a student.
    All user- and student-provided strings are strictly HTML-escaped to prevent XSS.

    Args:
        student_report: Output dictionary from `generate_student_report`.
        prediction_summary: Optional output dictionary from `predict_student_profile`.
        recommendation_plan: Optional output dictionary from `build_recommendation_plan`.

    Returns:
        str: Complete HTML5 document string ready for browser preview or download.

    Raises:
        ValidationError: If `student_report` is not a non-empty dictionary.
    """
    if not isinstance(student_report, dict) or not student_report:
        raise ValidationError("`student_report` must be a non-empty dictionary.")

    sid = _esc(student_report.get("student_id"), "Unknown")
    full_name = _esc(student_report.get("full_name"), "Student")
    dept = _esc(student_report.get("department"), "General")
    sem = _esc(student_report.get("semester"), "—")
    email = _esc(student_report.get("email"), "N/A")
    status = _esc(student_report.get("status"), "Active")

    att_pct = float(student_report.get("overall_attendance_pct", 0.0) or 0.0)
    marks_pct = float(student_report.get("overall_marks_pct", 0.0) or 0.0)
    attended = int(student_report.get("attended_classes", 0) or 0)
    total_cls = int(student_report.get("total_classes", 0) or 0)
    needs_att = bool(student_report.get("needs_attention", False))
    reasons = student_report.get("attention_reasons") or []

    status_badge_class = "badge-warn" if needs_att else "badge-ok"
    status_badge_text = "Needs Attention" if needs_att else "On Track"

    # Subject rows
    subj_summary = student_report.get("subjects_summary") or {}
    subject_rows_html = ""
    if subj_summary:
        for code, sdata in subj_summary.items():
            low_flag = "Yes" if sdata.get("is_low_attendance") else "No"
            subject_rows_html += (
                "<tr>"
                f"<td><code>{_esc(code)}</code></td>"
                f"<td>{_esc(sdata.get('subject_name'), code)}</td>"
                f"<td>{float(sdata.get('marks_percentage', 0.0) or 0.0):.1f}%</td>"
                f"<td>{float(sdata.get('total_marks_obtained', 0.0) or 0.0):.1f} / "
                f"{float(sdata.get('total_max_marks', 0.0) or 0.0):.1f}</td>"
                f"<td>{float(sdata.get('attendance_percentage', 0.0) or 0.0):.1f}%</td>"
                f"<td>{_esc(low_flag)}</td>"
                "</tr>"
            )
    else:
        subject_rows_html = (
            '<tr><td colspan="6" class="muted">No subject assessment records found.</td></tr>'
        )

    # Topic lists
    strong_topics = student_report.get("strongest_topics") or []
    weak_topics = student_report.get("weakest_topics") or []

    strong_items = "".join(
        f"<li><strong>{_esc(t.get('topic'))}</strong>: {float(t.get('percentage', 0.0) or 0.0):.1f}%</li>"
        for t in strong_topics
    ) or '<li class="muted">No topic records yet.</li>'

    weak_items = "".join(
        f"<li><strong>{_esc(t.get('topic'))}</strong>: {float(t.get('percentage', 0.0) or 0.0):.1f}%</li>"
        for t in weak_topics
    ) or '<li class="muted">No weak topics flagged.</li>'

    reasons_html = ""
    if reasons:
        escaped_reasons = ", ".join(_esc(r) for r in reasons)
        reasons_html = (
            f'<div class="callout-warn"><strong>Attention Signals:</strong> {escaped_reasons}</div>'
        )

    # Optional AI Prediction Summary Section
    pred_section_html = ""
    if isinstance(prediction_summary, dict) and prediction_summary:
        pred_marks = prediction_summary.get("predicted_marks")
        pred_marks_str = f"{float(pred_marks):.1f}%" if pred_marks is not None else "N/A"
        risk_tier = _esc(prediction_summary.get("risk_tier"), "Unknown")
        archetype = _esc(prediction_summary.get("archetype_name"), "Standard")
        pred_note = _esc(
            prediction_summary.get("decision_support_note")
            or "Advisory signal to support mentoring; not a final judgment."
        )
        pred_section_html = f"""
        <section class="card">
            <h2>AI Diagnostic Forecast (Decision-Support Signal)</h2>
            <div class="kpi-grid">
                <div class="kpi"><span class="kpi-label">Predicted Marks</span><span class="kpi-val">{pred_marks_str}</span></div>
                <div class="kpi"><span class="kpi-label">Risk Tier</span><span class="kpi-val">{risk_tier}</span></div>
                <div class="kpi"><span class="kpi-label">Cohort Archetype</span><span class="kpi-val">{archetype}</span></div>
            </div>
            <p class="muted">{pred_note}</p>
        </section>
        """

    # Optional Recommendation Plan Section
    rec_section_html = ""
    if isinstance(recommendation_plan, dict) and recommendation_plan:
        exec_sum = _esc(recommendation_plan.get("executive_summary"), "")
        rec_weak = recommendation_plan.get("weak_topics") or []
        rec_targets = recommendation_plan.get("weekly_targets") or []

        rec_weak_html = "".join(
            f"<li><strong>{_esc(w.get('subject'))} — {_esc(w.get('topic'))}</strong> "
            f"[{_esc(w.get('priority'), 'Medium')}]: {_esc(w.get('reason'), '')}</li>"
            for w in rec_weak
        ) or '<li class="muted">No specific intervention topics flagged.</li>'

        rec_tgt_html = "".join(
            f"<li><strong>{_esc(t.get('week_label'), 'Week Target')}</strong>: "
            f"{_esc(t.get('goal'), '')} (Target: {float(t.get('target_score_pct', 0.0) or 0.0):.1f}%)</li>"
            for t in rec_targets
        )

        rec_section_html = f"""
        <section class="card">
            <h2>Personalized Learning &amp; Intervention Plan</h2>
            {f'<p>{exec_sum}</p>' if exec_sum else ''}
            <h3>Focus Topics</h3>
            <ul>{rec_weak_html}</ul>
            {f'<h3>Weekly Targets</h3><ul>{rec_tgt_html}</ul>' if rec_tgt_html else ''}
        </section>
        """

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Edu Track AI — Student Summary Report ({sid})</title>
<style>
  :root {{
    --ink: #111827;
    --muted: #6b7280;
    --border: #e5e7eb;
    --bg: #f9fafb;
    --accent: #2563eb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: var(--ink);
    background: var(--bg);
    margin: 0;
    padding: 24px;
    line-height: 1.5;
  }}
  .container {{ max-width: 900px; margin: 0 auto; }}
  header {{
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 24px;
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 12px;
  }}
  h1 {{ margin: 0 0 6px 0; font-size: 1.45rem; }}
  h2 {{ margin: 0 0 12px 0; font-size: 1.1rem; color: var(--accent); }}
  h3 {{ margin: 12px 0 6px 0; font-size: 0.98rem; }}
  .meta {{ color: var(--muted); font-size: 0.9rem; }}
  .badge-ok, .badge-warn {{
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
  }}
  .badge-ok {{ background: #d1fae5; color: #065f46; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .card {{
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 22px;
    margin-bottom: 16px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 12px;
    margin-bottom: 10px;
  }}
  .kpi {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
  }}
  .kpi-label {{ display: block; font-size: 0.78rem; color: var(--muted); }}
  .kpi-val {{ display: block; font-size: 1.25rem; font-weight: 700; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ background: var(--bg); font-weight: 600; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .callout-warn {{
    background: #fffbeb;
    border-left: 4px solid #f59e0b;
    padding: 10px 14px;
    border-radius: 6px;
    margin-top: 10px;
    font-size: 0.9rem;
  }}
  .muted {{ color: var(--muted); font-size: 0.88rem; }}
  footer {{
    text-align: center;
    color: var(--muted);
    font-size: 0.8rem;
    margin-top: 20px;
  }}
  @media print {{
    body {{ background: #ffffff; padding: 0; }}
    .card, header {{ break-inside: avoid; box-shadow: none; }}
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Edu Track AI — Student Diagnostic Summary</h1>
      <div class="meta">
        <strong>{full_name}</strong> (<code>{sid}</code>) &bull;
        Department: {dept} &bull; Semester: {sem} &bull;
        Email: {email} &bull; Status: {status}
      </div>
    </div>
    <span class="{status_badge_class}">{status_badge_text}</span>
  </header>

  <section class="card">
    <h2>Academic &amp; Attendance Snapshot</h2>
    <div class="kpi-grid">
      <div class="kpi"><span class="kpi-label">Overall Marks</span><span class="kpi-val">{marks_pct:.1f}%</span></div>
      <div class="kpi"><span class="kpi-label">Attendance Rate</span><span class="kpi-val">{att_pct:.1f}%</span></div>
      <div class="kpi"><span class="kpi-label">Sessions Attended</span><span class="kpi-val">{attended} / {total_cls}</span></div>
    </div>
    {reasons_html}
  </section>

  <section class="card">
    <h2>Subject-Level Performance &amp; Attendance</h2>
    <table>
      <thead>
        <tr>
          <th>Code</th><th>Subject</th><th>Marks (%)</th><th>Total</th><th>Attendance</th><th>Low Att.</th>
        </tr>
      </thead>
      <tbody>{subject_rows_html}</tbody>
    </table>
  </section>

  <section class="card two-col">
    <div>
      <h3>Strongest Topics</h3>
      <ul>{strong_items}</ul>
    </div>
    <div>
      <h3>Topics Needing Focus</h3>
      <ul>{weak_items}</ul>
    </div>
  </section>

  {pred_section_html}
  {rec_section_html}

  <footer>
    Generated by Edu Track AI on {generated_at} &bull;
    Assistive Decision-Support Report (not a punitive or final academic judgment).
  </footer>
</div>
</body>
</html>
"""
