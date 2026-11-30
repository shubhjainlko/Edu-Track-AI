"""
src/alerts.py - Early-Warning Alert Evaluation & Delivery (In-App + Optional SMTP Email).

Evaluates student attendance/marks/risk thresholds, persists alerts to `alerts_log`,
and optionally dispatches email notifications when SMTP environment variables are configured
(gracefully falling back to in-app/logged delivery when SMTP is absent).
"""

from __future__ import annotations

import logging
import os
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts

logger = logging.getLogger(__name__)


def evaluate_student_alerts(
    student_profile: Dict[str, Any],
    attendance_threshold: float = 75.0,
    score_threshold: float = 50.0,
) -> List[Dict[str, Any]]:
    """Evaluate a student profile against risk, attendance, and score thresholds."""
    sid = str(student_profile.get("student_id") or "").strip()
    if not sid:
        return []

    alerts: List[Dict[str, Any]] = []
    att = student_profile.get("attendance_pct")
    if att is not None:
        try:
            att_val = float(att)
            if att_val < 65.0:
                alerts.append(
                    {
                        "student_id": sid,
                        "severity": "high",
                        "alert_type": "critical_attendance_drop",
                        "message": f"Attendance is {att_val:.1f}% (below 65% critical threshold). Schedule advisor outreach.",
                    }
                )
            elif att_val < attendance_threshold:
                alerts.append(
                    {
                        "student_id": sid,
                        "severity": "warning",
                        "alert_type": "low_attendance",
                        "message": f"Attendance is {att_val:.1f}% (below {attendance_threshold:.0f}% target).",
                    }
                )
        except (TypeError, ValueError):
            pass

    score = student_profile.get("assignment_avg", student_profile.get("final_exam_score"))
    if score is not None:
        try:
            sc_val = float(score)
            if sc_val < score_threshold:
                alerts.append(
                    {
                        "student_id": sid,
                        "severity": "high",
                        "alert_type": "low_score_warning",
                        "message": f"Recent assessment average is {sc_val:.1f}% (below {score_threshold:.0f}% benchmark).",
                    }
                )
        except (TypeError, ValueError):
            pass

    risk_label = str(student_profile.get("risk_tier") or student_profile.get("risk_label") or "").strip()
    if "high" in risk_label.lower():
        alerts.append(
            {
                "student_id": sid,
                "severity": "high",
                "alert_type": "high_risk_flag",
                "message": "ML decision-support flagged High Risk. Review top contributing factors and support plan.",
            }
        )

    return alerts


def send_email_alert(
    to_email: str,
    subject: str,
    body: str,
    smtp_sender: Optional[Callable[[str, str, str], None]] = None,
) -> Dict[str, Any]:
    """
    Send an alert email via SMTP when configured, or fall back cleanly to logged status.
    """
    recipient = str(to_email or "").strip()
    if not recipient or "@" not in recipient:
        return {"sent": False, "channel": "in_app", "delivery_status": "logged_no_recipient"}

    if smtp_sender is not None:
        try:
            smtp_sender(recipient, subject, body)
            return {"sent": True, "channel": "email", "delivery_status": "sent"}
        except Exception as exc:
            logger.warning("Injected SMTP sender failed safely: %s", type(exc).__name__)
            return {"sent": False, "channel": "in_app", "delivery_status": "email_failed_fallback"}

    host = os.getenv("SMTP_HOST", "").strip()
    port = int(os.getenv("SMTP_PORT", "587") or 587)
    user = os.getenv("SMTP_USER", "").strip()
    pwd = os.getenv("SMTP_PASSWORD", "").strip()
    sender = os.getenv("ALERT_EMAIL_FROM", user or "noreply@edutrack.local").strip()

    if not host:
        return {"sent": False, "channel": "in_app", "delivery_status": "logged_smtp_unconfigured"}

    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = recipient
        msg.set_content(body)
        with smtplib.SMTP(host, port, timeout=8) as server:
            server.starttls()
            if user and pwd:
                server.login(user, pwd)
            server.send_message(msg)
        return {"sent": True, "channel": "email", "delivery_status": "sent"}
    except Exception as exc:
        logger.warning("SMTP dispatch failed safely: %s", type(exc).__name__)
        return {"sent": False, "channel": "in_app", "delivery_status": "email_failed_fallback"}


def trigger_and_log_alert(
    student_id: str,
    severity: str,
    alert_type: str,
    message: str,
    recipient_role: str = "Teacher",
    recipient_email: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    smtp_sender: Optional[Callable[[str, str, str], None]] = None,
) -> Dict[str, Any]:
    """Persist an early-warning alert in `alerts_log` and attempt optional email delivery."""
    init_db(db_path)
    email_res = (
        send_email_alert(
            recipient_email,
            subject=f"[Edu Track AI] Early-Warning Alert ({severity.upper()}) — {student_id}",
            body=message,
            smtp_sender=smtp_sender,
        )
        if recipient_email
        else {"sent": False, "channel": "in_app", "delivery_status": "logged"}
    )

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO alerts_log (student_id, severity, alert_type, message, recipient_role, channel, delivery_status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(student_id).strip(),
                str(severity or "warning").strip(),
                str(alert_type or "risk_alert").strip(),
                str(message).strip()[:400],
                str(recipient_role or "Teacher").strip(),
                email_res["channel"],
                email_res["delivery_status"],
            ),
        )

    return {
        "ok": True,
        "student_id": str(student_id).strip(),
        "severity": severity,
        "alert_type": alert_type,
        "channel": email_res["channel"],
        "delivery_status": email_res["delivery_status"],
    }


def list_alerts_for_actor(
    actor: Optional[Dict[str, Any]],
    limit: int = 50,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Return alerts strictly scoped to the actor's role and linked student_id(s)."""
    if not isinstance(actor, dict):
        return []
    role = str(actor.get("role") or "").strip()
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        if role in ("Admin", "Teacher", "Faculty"):
            cur.execute(
                "SELECT * FROM alerts_log ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            )
            return rows_to_dicts(cur)

        if role in ("Student", "Parent", "Guardian"):
            linked_ids: List[str] = []
            if actor.get("student_id"):
                linked_ids.append(str(actor["student_id"]).strip())
            for sid in (actor.get("linked_student_ids") or []):
                if str(sid).strip():
                    linked_ids.append(str(sid).strip())
            linked_ids = sorted(set(linked_ids))
            if not linked_ids:
                return []
            placeholders = ", ".join(["?"] * len(linked_ids))
            cur.execute(
                f"SELECT * FROM alerts_log WHERE student_id IN ({placeholders}) ORDER BY id DESC LIMIT ?",
                (*linked_ids, max(1, int(limit))),
            )
            return rows_to_dicts(cur)

    return []
