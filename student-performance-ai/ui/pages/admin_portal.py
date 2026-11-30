"""
ui/pages/admin_portal.py - Admin Institutional Analytics, Paginated Tables & Confirmation Dialogs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from src.db import log_audit_event
    from src.reports import build_sanitized_summary_csv
    from ui.components.primitives import empty_state, kpi_card, section_header
    from ui.theme import CHART_PALETTE, CHART_PALETTE_DARK, get_theme_mode, style_plotly_chart
except ImportError:
    from db import log_audit_event
    from reports import build_sanitized_summary_csv
    from components.primitives import empty_state, kpi_card, section_header
    from theme import CHART_PALETTE, CHART_PALETTE_DARK, get_theme_mode, style_plotly_chart


def render_admin_institutional_overview(
    df_students: pd.DataFrame,
    users_list: List[Dict[str, Any]],
    predict_batch_fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    """Render 5-card institutional KPIs, department/risk/cluster charts, and paginated student table."""
    total_stu = int(len(df_students)) if df_students is not None else 0
    teacher_cnt = sum(1 for u in users_list if str(u.get("role", "")).strip() == "Teacher")
    avg_att = float(df_students["attendance_pct"].mean()) if total_stu and "attendance_pct" in df_students.columns else 0.0

    df_pred = predict_batch_fn(df_students) if total_stu else pd.DataFrame()
    avg_marks = (
        float(df_pred["predicted_marks"].mean())
        if not df_pred.empty and "predicted_marks" in df_pred.columns
        else (float(df_students["final_exam_score"].mean()) if total_stu and "final_exam_score" in df_students.columns else 0.0)
    )
    at_risk_pct = (
        float((df_pred["risk_tier"] == "High Risk").sum()) / total_stu * 100.0
        if total_stu and not df_pred.empty and "risk_tier" in df_pred.columns
        else 0.0
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        kpi_card("Total Students", f"{total_stu:,}", "Enrolled cohort", icon="🎓")
    with k2:
        kpi_card("Faculty Accounts", f"{teacher_cnt}", "Active teachers", icon="👨‍🏫")
    with k3:
        kpi_card("Avg Attendance", f"{avg_att:.1f}%", "Target ≥ 75%", icon="📅", trend="up" if avg_att >= 75 else "warning")
    with k4:
        kpi_card("Avg Marks", f"{avg_marks:.1f}%", "Projected cohort", icon="📈")
    with k5:
        kpi_card("High-Risk %", f"{at_risk_pct:.1f}%", "Early-warning tier", icon="⚠️", trend="down" if at_risk_pct > 20 else "neutral")

    if df_pred.empty:
        empty_state("📊", "No student records available for institutional charts yet.")
        return

    palette = CHART_PALETTE_DARK if get_theme_mode() == "dark" else CHART_PALETTE
    c1, c2, c3 = st.columns(3)

    with c1:
        if "department" in df_pred.columns and "predicted_marks" in df_pred.columns:
            dept_df = df_pred.groupby("department", as_index=False)["predicted_marks"].mean().sort_values("predicted_marks", ascending=False)
            fig_dept = px.bar(dept_df, x="department", y="predicted_marks", color_discrete_sequence=[palette[0]])
            style_plotly_chart(fig_dept, title="Department Avg Marks", subtitle="Projected mean by department", height=290)
            st.plotly_chart(fig_dept, use_container_width=True)
        else:
            empty_state("🏛️", "Department breakdown unavailable.")

    with c2:
        if "risk_tier" in df_pred.columns:
            risk_df = df_pred["risk_tier"].value_counts().reset_index()
            risk_df.columns = ["risk_tier", "count"]
            fig_risk = px.pie(
                risk_df,
                names="risk_tier",
                values="count",
                hole=0.52,
                color="risk_tier",
                color_discrete_map={"Low Risk": "#15803D", "Medium Risk": "#B45309", "High Risk": "#B91C1C"},
            )
            style_plotly_chart(fig_risk, title="Risk Distribution", subtitle="Share across risk tiers", height=290)
            st.plotly_chart(fig_risk, use_container_width=True)
        else:
            empty_state("🛡️", "Risk distribution unavailable.")

    with c3:
        cluster_col = "archetype_name" if "archetype_name" in df_pred.columns else ("cluster_label" if "cluster_label" in df_pred.columns else None)
        if cluster_col:
            cl_df = df_pred[cluster_col].value_counts().reset_index()
            cl_df.columns = ["cluster", "count"]
            fig_cl = px.bar(cl_df, x="count", y="cluster", orientation="h", color_discrete_sequence=[palette[1]])
            style_plotly_chart(fig_cl, title="Cluster Archetypes", subtitle="Cohort distribution by cluster", height=290)
            st.plotly_chart(fig_cl, use_container_width=True)
        else:
            empty_state("🧭", "Cluster overview unavailable.")

    # Searchable, Sortable, Paginated Cohort Table + CSV Export
    section_header("Institution Cohort Directory", "Search, sort, paginate, and export sanitized cohort records.")
    sc1, sc2, sc3 = st.columns([2.0, 1.2, 1.0])
    with sc1:
        q = st.text_input("Search by Student ID, Name, or Department", key="adm_dir_search").strip().lower()
    with sc2:
        sort_opts = [c for c in ("student_id", "full_name", "department", "attendance_pct", "predicted_marks") if c in df_pred.columns]
        sort_col = st.selectbox("Sort By", sort_opts or ["student_id"], key="adm_dir_sort")
    with sc3:
        asc = st.selectbox("Order", ["Ascending", "Descending"], key="adm_dir_ord") == "Ascending"

    view_df = df_pred.copy()
    if q:
        mask = pd.Series(False, index=view_df.index)
        for col in ("student_id", "full_name", "name", "department"):
            if col in view_df.columns:
                mask = mask | view_df[col].astype(str).str.lower().str.contains(q, na=False)
        view_df = view_df[mask]

    if sort_col in view_df.columns:
        view_df = view_df.sort_values(sort_col, ascending=asc)

    page_size = 20
    total_pages = max(1, math.ceil(len(view_df) / page_size))
    p_col1, p_col2 = st.columns([1.2, 3.0])
    with p_col1:
        page_num = int(st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1, key="adm_dir_page"))
    with p_col2:
        st.caption(f"Showing page {page_num} of {total_pages} ({len(view_df):,} matching students)")

    start_idx = (page_num - 1) * page_size
    cols_show = [c for c in ("student_id", "full_name", "name", "department", "semester", "section", "attendance_pct", "predicted_marks", "risk_tier") if c in view_df.columns]
    st.dataframe(view_df[cols_show].iloc[start_idx:start_idx + page_size], use_container_width=True, hide_index=True)

    export_rows = view_df[cols_show].head(500).to_dict(orient="records")
    st.download_button(
        "📥 Export Filtered Cohort CSV",
        data=build_sanitized_summary_csv(export_rows),
        file_name="edutrack_admin_filtered_cohort.csv",
        mime="text/csv",
        key="adm_dir_export_csv",
    )


def trigger_delete_user_dialog(
    target_username: str,
    db_path: Path,
    actor_username: str,
    delete_user_fn: Callable[..., bool],
) -> None:
    """Open a confirmation `st.dialog` before deleting a platform user."""

    @st.dialog("Confirm Account Removal")
    def _confirm_dialog() -> None:
        st.warning(f"Are you sure you want to permanently remove user `{target_username}`? This cannot be undone.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Confirm Delete", type="primary", use_container_width=True, key="dlg_confirm_del_user"):
                if delete_user_fn(target_username, db_path=db_path):
                    log_audit_event(
                        actor_username=actor_username,
                        actor_role="Admin",
                        action="Delete User",
                        target=target_username,
                        details="Confirmed via st.dialog in Admin Panel",
                        db_path=db_path,
                    )
                    st.toast(f"Deleted user '{target_username}'", icon="🗑️")
                    st.cache_data.clear()
                    st.rerun()
        with c2:
            if st.button("Cancel", use_container_width=True, key="dlg_cancel_del_user"):
                st.rerun()

    _confirm_dialog()
