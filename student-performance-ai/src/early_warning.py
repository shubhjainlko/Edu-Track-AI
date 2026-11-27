"""
early_warning.py - Formative Academic & Attendance Early-Warning Radar for Edu Track AI.

Inspects chronological assessment trends and attendance session velocity per student
relative to earlier baseline records. Identifies emerging risks (e.g., >12% recent score drops,
overall attendance <75%, or >15% recent session attendance declines) to empower educators
with timely, constructive decision-support signals—never punitive or final judgments.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import sqlite3

# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

try:
    from src.db import get_connection, get_db_path, init_db
    from src.academic_manager import compute_attendance_percentage, compute_score_percentage
except ImportError:
    from db import get_connection, get_db_path, init_db
    from academic_manager import compute_attendance_percentage, compute_score_percentage


def detect_early_warnings(
    student_id: str,
    db_path: Union[str, Path] = "dataset/edutrack.db",
    score_drop_threshold: float = 12.0,
    attendance_low_threshold: float = 75.0,
    attendance_drop_threshold: float = 15.0,
    recent_assessments_count: int = 3,
    recent_sessions_count: int = 5
) -> Dict[str, Any]:
    """
    Inspect a student's recent assessment scores and attendance sessions against baseline records.

    Flag constructive early-warning signals (e.g. >12% recent score drop, attendance < 75%,
    or >15% recent attendance drop) with actionable context for educators and advisors.
    Adheres strictly to the Human-in-the-Loop decision-support principle—alerts are formative
    interventions, not final evaluations.

    Args:
        student_id: Target student identifier (e.g., 'STU1001').
        db_path: Path to SQLite database (default: 'dataset/edutrack.db').
        score_drop_threshold: Percentage point drop in recent vs. baseline scores to trigger alert (default: 12.0%).
        attendance_low_threshold: Overall attendance percentage statutory warning threshold (default: 75.0%).
        attendance_drop_threshold: Percentage point drop in recent sessions vs. earlier sessions (default: 15.0%).
        recent_assessments_count: Number of most recent assessments considered 'recent' (default: 3).
        recent_sessions_count: Number of most recent attendance sessions considered 'recent' (default: 5).

    Returns:
        Dict[str, Any]: Structured warning analysis containing:
            - 'student_id': str
            - 'student_name': str
            - 'has_warnings': bool
            - 'warning_count': int
            - 'warning_level': 'Green' | 'Yellow' | 'Red'
            - 'signals': List[Dict[str, Any]] (detailed signal descriptions)
            - 'assessment_analysis': Dict[str, Any] (recent_avg, baseline_avg, drop_pct, total_count)
            - 'attendance_analysis': Dict[str, Any] (overall_pct, recent_pct, baseline_pct, total_sessions)
            - 'recommendations': List[str] (supportive intervention steps for teachers)
            - 'decision_support_note': str (ethical framing disclaimer)
    """
    if not student_id or not str(student_id).strip():
        raise ValueError("student_id must be a non-empty string.")

    sid = str(student_id).strip()
    resolved_db = get_db_path(db_path)
    init_db(resolved_db)

    signals: List[Dict[str, Any]] = []
    support_recommendations: List[str] = []

    # 1. Fetch student info
    with get_connection(resolved_db) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT full_name, department, semester FROM students WHERE student_id = ? LIMIT 1;", (sid,))
        student_row = cursor.fetchone()
        student_name = student_row["full_name"] if student_row else sid

        # 2. Fetch chronological assessments (ordered oldest to newest by date and id)
        cursor.execute(
            """
            SELECT id, subject_code, assessment_type, marks_obtained, max_marks, recorded_date
            FROM academic_records
            WHERE student_id = ?
            ORDER BY recorded_date ASC, id ASC;
            """,
            (sid,)
        )
        assessments = [dict(r) for r in cursor.fetchall()]

        # 3. Fetch chronological attendance sessions
        cursor.execute(
            """
            SELECT id, subject_code, session_date, status
            FROM attendance_records
            WHERE student_id = ?
            ORDER BY session_date ASC, id ASC;
            """,
            (sid,)
        )
        attendance_records = [dict(r) for r in cursor.fetchall()]

    # -------------------------------------------------------------
    # ASSESSMENT TREND ANALYSIS
    # -------------------------------------------------------------
    total_assessments = len(assessments)
    assessment_analysis: Dict[str, Any] = {
        "total_assessments": total_assessments,
        "recent_count": 0,
        "baseline_count": 0,
        "recent_avg_pct": 0.0,
        "baseline_avg_pct": 0.0,
        "overall_avg_pct": 0.0,
        "score_drop_pct": 0.0,
        "trend": "Insufficient Data"
    }

    if total_assessments > 0:
        # Calculate percentage per assessment
        percentages = []
        for a in assessments:
            max_m = float(a["max_marks"]) if float(a["max_marks"]) > 0 else 100.0
            obtained = float(a["marks_obtained"])
            pct = compute_score_percentage(obtained, max_m)
            percentages.append(pct)

        overall_avg = round(sum(percentages) / len(percentages), 2)
        assessment_analysis["overall_avg_pct"] = overall_avg

        if total_assessments <= recent_assessments_count:
            # All records are within the recent window; compare against pass benchmark or report stable
            recent_avg = overall_avg
            assessment_analysis["recent_avg_pct"] = recent_avg
            assessment_analysis["recent_count"] = total_assessments
            assessment_analysis["baseline_count"] = 0
            assessment_analysis["trend"] = "Initial Baseline Established"

            if recent_avg < 50.0:
                signals.append({
                    "category": "Academic Performance",
                    "severity": "High" if recent_avg < 40.0 else "Medium",
                    "code": "LOW_INITIAL_SCORES",
                    "title": "Low Early Assessment Average",
                    "description": f"Early assessment average is {recent_avg:.1f}%, below target standard (50%).",
                    "suggested_action": "Conduct a formative diagnostic review to identify baseline topic gaps."
                })
                support_recommendations.append(
                    f"Schedule a 1-on-1 check-in to review early coursework concepts in recent assessments."
                )
        else:
            recent_slice = percentages[-recent_assessments_count:]
            baseline_slice = percentages[:-recent_assessments_count]

            recent_avg = round(sum(recent_slice) / len(recent_slice), 2)
            baseline_avg = round(sum(baseline_slice) / len(baseline_slice), 2)
            score_diff = round(baseline_avg - recent_avg, 2)  # Positive means recent dropped

            assessment_analysis["recent_count"] = len(recent_slice)
            assessment_analysis["baseline_count"] = len(baseline_slice)
            assessment_analysis["recent_avg_pct"] = recent_avg
            assessment_analysis["baseline_avg_pct"] = baseline_avg
            assessment_analysis["score_drop_pct"] = max(0.0, score_diff)

            if score_diff >= score_drop_threshold:
                assessment_analysis["trend"] = "Declining"
                signals.append({
                    "category": "Academic Performance",
                    "severity": "High" if score_diff >= 20.0 else "Medium",
                    "code": "SCORE_DROP_ALERT",
                    "title": f"Recent Score Drop ({score_diff:+.1f}%)",
                    "description": (
                        f"Recent average ({recent_avg:.1f}%) dropped by {score_diff:.1f}% compared "
                        f"to prior baseline ({baseline_avg:.1f}%)."
                    ),
                    "suggested_action": (
                        "Review recent assessment rubrics and offer micro-tutoring or formative retake options."
                    )
                })
                support_recommendations.append(
                    f"Offer targeted topic revision or scaffolded practice before the next major examination."
                )
            elif score_diff <= -5.0:
                assessment_analysis["trend"] = "Improving"
            else:
                assessment_analysis["trend"] = "Stable"

    # -------------------------------------------------------------
    # ATTENDANCE TREND ANALYSIS
    # -------------------------------------------------------------
    total_sessions = len(attendance_records)
    attendance_analysis: Dict[str, Any] = {
        "total_sessions": total_sessions,
        "recent_count": 0,
        "baseline_count": 0,
        "overall_attendance_pct": 0.0,
        "recent_attendance_pct": 0.0,
        "baseline_attendance_pct": 0.0,
        "attendance_drop_pct": 0.0,
        "trend": "Insufficient Data"
    }

    if total_sessions > 0:
        def _calc_att_pct(recs: List[Dict[str, Any]]) -> float:
            if not recs:
                return 0.0
            present = sum(1 for r in recs if r["status"] == "Present")
            late = sum(1 for r in recs if r["status"] == "Late")
            return compute_attendance_percentage(present, late, len(recs))

        overall_att = _calc_att_pct(attendance_records)
        attendance_analysis["overall_attendance_pct"] = overall_att

        # Overall statutory check (< 75%)
        if overall_att < attendance_low_threshold:
            severity = "High" if overall_att < 65.0 else "Medium"
            signals.append({
                "category": "Attendance Compliance",
                "severity": severity,
                "code": "ATTENDANCE_STATUTORY_DEFICIT",
                "title": f"Attendance Below Statutory Threshold ({overall_att:.1f}%)",
                "description": (
                    f"Overall cumulative attendance is {overall_att:.1f}%, which is below the "
                    f"{attendance_low_threshold:.0f}% statutory compliance benchmark."
                ),
                "suggested_action": "Check in with student regarding commute, health, or schedule constraints."
            })
            support_recommendations.append(
                f"Initiate supportive attendance coaching; discuss flexible makeup or lecture capture options."
            )

        if total_sessions <= recent_sessions_count:
            attendance_analysis["recent_count"] = total_sessions
            attendance_analysis["recent_attendance_pct"] = overall_att
            attendance_analysis["trend"] = "Initial Window"
        else:
            recent_recs = attendance_records[-recent_sessions_count:]
            baseline_recs = attendance_records[:-recent_sessions_count]

            recent_att = _calc_att_pct(recent_recs)
            baseline_att = _calc_att_pct(baseline_recs)
            att_drop = round(baseline_att - recent_att, 2)

            attendance_analysis["recent_count"] = len(recent_recs)
            attendance_analysis["baseline_count"] = len(baseline_recs)
            attendance_analysis["recent_attendance_pct"] = recent_att
            attendance_analysis["baseline_attendance_pct"] = baseline_att
            attendance_analysis["attendance_drop_pct"] = max(0.0, att_drop)

            if att_drop >= attendance_drop_threshold:
                attendance_analysis["trend"] = "Declining"
                signals.append({
                    "category": "Attendance Velocity",
                    "severity": "High" if att_drop >= 25.0 else "Medium",
                    "code": "RECENT_ATTENDANCE_DROP",
                    "title": f"Sharp Recent Attendance Decline (-{att_drop:.1f}%)",
                    "description": (
                        f"Attendance in the last {len(recent_recs)} sessions fell to {recent_att:.1f}% "
                        f"(baseline was {baseline_att:.1f}%)."
                    ),
                    "suggested_action": "Reach out proactively to ensure no external barriers have arisen."
                })
                support_recommendations.append(
                    "Send an empathetic reminder and explore potential scheduling or personal blockers."
                )
            elif att_drop <= -5.0:
                attendance_analysis["trend"] = "Improving"
            else:
                attendance_analysis["trend"] = "Stable"

    # -------------------------------------------------------------
    # OVERALL WARNING LEVEL & SUMMARY
    # -------------------------------------------------------------
    warning_count = len(signals)
    has_warnings = warning_count > 0

    if not has_warnings:
        warning_level = "Green"
        support_recommendations.append("Student demonstrates consistent engagement; maintain standard reinforcement.")
    elif any(s["severity"] == "High" for s in signals):
        warning_level = "Red"
    else:
        warning_level = "Yellow"

    decision_support_note = (
        "Early warning flags represent assistive, decision-support indicators meant to foster "
        "timely academic guidance and supportive mentorship. They do not constitute punitive evaluations."
    )

    return {
        "student_id": sid,
        "student_name": student_name,
        "has_warnings": has_warnings,
        "warning_count": warning_count,
        "warning_level": warning_level,
        "signals": signals,
        "assessment_analysis": assessment_analysis,
        "attendance_analysis": attendance_analysis,
        "recommendations": support_recommendations,
        "decision_support_note": decision_support_note
    }


def scan_cohort_early_warnings(
    db_path: Union[str, Path] = "dataset/edutrack.db",
    department: Optional[str] = None,
    semester: Optional[Union[int, str]] = None
) -> List[Dict[str, Any]]:
    """
    Scan all registered active students across the cohort to aggregate early-warning alerts.
    Useful for populating the educator early-warning radar table.
    """
    resolved_db = get_db_path(db_path)
    init_db(resolved_db)

    conditions = ["status = 'Active'"]
    params: List[Any] = []

    if department and str(department).strip():
        conditions.append("department = ?")
        params.append(str(department).strip())

    if semester is not None and str(semester).strip():
        conditions.append("semester = ?")
        params.append(int(semester))

    where_clause = f"WHERE {' AND '.join(conditions)}"

    with get_connection(resolved_db) as conn:
        cursor = conn.cursor()
        cursor.execute(f"SELECT student_id FROM students {where_clause} ORDER BY student_id ASC;", params)
        students = [r["student_id"] for r in cursor.fetchall()]

    results: List[Dict[str, Any]] = []
    for sid in students:
        warn = detect_early_warnings(student_id=sid, db_path=resolved_db)
        results.append(warn)

    # Sort so Red/Yellow warnings float to the top
    priority_map = {"Red": 0, "Yellow": 1, "Green": 2}
    results.sort(key=lambda x: (priority_map.get(x["warning_level"], 3), -x["warning_count"]))
    return results
