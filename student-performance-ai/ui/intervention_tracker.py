"""
intervention_tracker.py - Intervention Tracker UI Panel for Edu Track AI.

Renders a full CRUD interface for educator intervention records.
Status update controls use @st.fragment so they respond instantly
without re-running the entire page.
"""

from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import pandas as pd
import streamlit as st

from src.interventions import (
    log_intervention,
    filter_interventions,
    update_intervention,
    delete_intervention,
    get_intervention_summary,
    ALLOWED_STATUSES,
    ALLOWED_HELPED_STATUSES,
    InterventionValidationError,
    InterventionNotFoundError,
)
from src.resilience import safe_dict, safe_get, tab_error_boundary
from src.student_manager import get_all_students

_STATUS_EMOJI = {
    "Open": "🔵",
    "In Progress": "🟡",
    "Completed": "✅",
    "Resolved": "🟢",
    "Cancelled": "⚫",
}


@st.fragment
def _render_status_update_card(record: Dict[str, Any], db_path: Optional[Union[str, Path]]) -> None:
    """
    Fragment: renders a single intervention card with an instant status-change selector.
    """
    with tab_error_boundary("Intervention Status Card", context="ui.interventions.card"):
        _render_status_update_card_inner(record, db_path)


def _render_status_update_card_inner(record: Dict[str, Any], db_path: Optional[Union[str, Path]]) -> None:
    emoji = _STATUS_EMOJI.get(record["status"], "⚪")
    with st.container(border=True):
        hdr_col, badge_col = st.columns([6, 2])
        with hdr_col:
            st.markdown(
                f"**#{record['id']} — {record['action_taken']}**  \n"
                f"👤 `{record['student_id']}` "
                + (f"| 📘 `{record['subject_code']}`" if record.get("subject_code") else "")
                + (f"| 🏷️ _{record['topic']}_" if record.get("topic") else "")
            )
        with badge_col:
            st.markdown(f"**{emoji} {record['status']}**")

        if record.get("notes"):
            st.caption(f"📝 {record['notes']}")
        if record.get("due_date"):
            st.caption(f"📅 Due: `{record['due_date']}`")

        st.caption(f"Created: {record.get('created_at', '')[:10]}  •  Updated: {record.get('updated_at', '')[:10]}")

        # Instant status & effectiveness update — only this fragment reruns on submit
        helped_opts = ["Pending", "Helped", "Partially Helped", "Did Not Help"]
        cur_helped = str(record.get("helped_status") or "Pending")
        u1, u2 = st.columns(2)
        with u1:
            new_status = st.selectbox(
                "Update Status",
                list(ALLOWED_STATUSES),
                index=list(ALLOWED_STATUSES).index(record["status"])
                if record["status"] in ALLOWED_STATUSES else 0,
                key=f"status_sel_{record['id']}",
            )
        with u2:
            new_helped = st.selectbox(
                "Did This Intervention Help?",
                helped_opts,
                index=helped_opts.index(cur_helped) if cur_helped in helped_opts else 0,
                key=f"helped_sel_{record['id']}",
            )
        follow_notes = st.text_input(
            "Follow-up / Effectiveness Notes",
            value=str(record.get("follow_up_notes") or ""),
            key=f"follow_notes_{record['id']}",
        )
        upd_col, del_col = st.columns([3, 1])
        with upd_col:
            if st.button("💾 Save Status & Outcome", key=f"upd_{record['id']}", use_container_width=True):
                try:
                    update_intervention(
                        record["id"],
                        db_path=db_path,
                        status=new_status,
                        helped_status=new_helped,
                        follow_up_notes=follow_notes,
                    )
                    st.success(f"Updated → **{new_status}** | Outcome: **{new_helped}**", icon="✅")
                    st.rerun(scope="fragment")
                except (InterventionNotFoundError, InterventionValidationError) as e:
                    st.error(str(e))
        with del_col:
            if st.button("🗑️ Delete", key=f"del_{record['id']}", use_container_width=True, type="secondary"):
                delete_intervention(record["id"], db_path=db_path)
                st.warning("Intervention deleted.", icon="🗑️")
                st.rerun(scope="fragment")


def render_intervention_tracker_view(
    db_path: Optional[Union[str, Path]] = None,
    user_role: str = "Teacher",
) -> None:
    """
    Render the full Intervention Tracker panel.
    Accessible to Admin and Teacher roles only.
    """
    from src.security.rbac import PERM_MANAGE_INTERVENTIONS, has_permission

    if not has_permission(user_role, PERM_MANAGE_INTERVENTIONS):
        st.error("Access denied: Intervention Tracker is restricted to Admin and Faculty/Teacher roles.")
        return

    st.subheader("🛠️ Intervention Tracker — Educator Action Log")
    st.caption(
        "💡 **Decision-Support Guidance:** Log structured academic interventions to track "
        "follow-up actions, support milestones, and outcome resolutions. Interventions are "
        "formative educator tools—never punitive records."
    )

    summary = get_intervention_summary(db_path=db_path)
    s = summary["by_status"]
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Logged", summary["total"])
    k2.metric("🔵 Open", s.get("Open", 0))
    k3.metric("🟡 In Progress", s.get("In Progress", 0))
    k4.metric("✅ Completed", s.get("Completed", 0))
    k5.metric("🟢 Resolved", s.get("Resolved", 0))
    k6.metric("⚫ Cancelled", s.get("Cancelled", 0))

    st.markdown("---")

    tab_log, tab_browse = st.tabs(["➕ Log New Intervention", "📋 Browse & Manage"])

    # -----------------------------------------------------------
    # TAB 1: Log a new intervention
    # -----------------------------------------------------------
    with tab_log:
      with tab_error_boundary("Log New Intervention", context="ui.interventions.log"):
        st.markdown("#### Log a New Intervention")

        # Fetch student IDs for the selector
        all_students = get_all_students(db_path=db_path)
        student_opts = [f"{s['student_id']} — {s['full_name']}" for s in all_students] if all_students else []

        with st.form("log_intervention_form", clear_on_submit=True):
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                if student_opts:
                    sel_opt = st.selectbox("Student *", student_opts)
                    f_student_id = sel_opt.split(" — ")[0].strip()
                else:
                    f_student_id_raw = st.text_input("Student ID *", placeholder="e.g. STU1001")
                    f_student_id = f_student_id_raw.strip()
                f_action = st.text_input(
                    "Action Taken *",
                    placeholder="e.g. Scheduled 1-on-1 tutoring session for Algebra review",
                )
                f_subject = st.text_input("Subject Code (optional)", placeholder="e.g. MATH201")
                f_topic = st.text_input("Topic (optional)", placeholder="e.g. Quadratic Equations")
            with f_col2:
                f_status = st.selectbox("Initial Status", list(ALLOWED_STATUSES))
                f_due = st.date_input("Due Date (optional)", value=None)
                f_notes = st.text_area(
                    "Notes / Context",
                    placeholder="Provide supportive context, agreed next steps, and expected outcome.",
                    height=120,
                )

            submitted = st.form_submit_button("📌 Log Intervention", type="primary", use_container_width=True)
            if submitted:
                if not f_student_id or not f_action:
                    st.error("Student ID and Action Taken are required fields.")
                else:
                    try:
                        new_id = log_intervention(
                            student_id=f_student_id,
                            action_taken=f_action,
                            subject_code=f_subject if f_subject else None,
                            topic=f_topic if f_topic else None,
                            notes=f_notes if f_notes else None,
                            status=f_status,
                            due_date=str(f_due) if f_due else None,
                            db_path=db_path,
                        )
                        st.success(f"✅ Intervention #{new_id} logged for `{f_student_id}`.")
                        st.rerun()
                    except InterventionValidationError as e:
                        st.error(f"Validation error: {e}")

    # -----------------------------------------------------------
    # TAB 2: Browse & Manage existing interventions
    # -----------------------------------------------------------
    with tab_browse:
      with tab_error_boundary("Browse & Manage Interventions", context="ui.interventions.browse"):
        st.markdown("#### Filter Interventions")
        fc1, fc2, fc3 = st.columns([2, 2, 2])
        with fc1:
            filter_sid = st.text_input("By Student ID", placeholder="e.g. STU1001")
        with fc2:
            filter_status = st.selectbox("By Status", ["All"] + sorted(ALLOWED_STATUSES))
        with fc3:
            filter_subj = st.text_input("By Subject Code", placeholder="e.g. CS101")

        records = filter_interventions(
            student_id=filter_sid.strip() if filter_sid.strip() else None,
            subject_code=filter_subj.strip() if filter_subj.strip() else None,
            status=filter_status if filter_status != "All" else None,
            db_path=db_path,
        )

        if not records:
            st.info("No interventions match the current filter. Log one using the tab above.")
        else:
            st.markdown(f"**{len(records)} intervention(s) found.**")

            # Export button (formula-injection neutralized)
            from src.security.sanitization import sanitize_dataframe_for_csv
            df_export = sanitize_dataframe_for_csv(pd.DataFrame(records))
            st.download_button(
                "⬇️ Download as CSV",
                data=df_export.to_csv(index=False),
                file_name="interventions_export.csv",
                mime="text/csv",
            )

            st.markdown("---")
            for rec in records:
                _render_status_update_card(rec, db_path)
