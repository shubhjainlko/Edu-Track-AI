"""
early_warning_view.py - Early Warning Radar UI Panel for Edu Track AI.

Provides a proactive, supportive diagnostic view for Teachers and Administrators.
Monitors recent assessment drops and attendance deficits to prioritize formative academic guidance.
Never frames signals as punitive or final evaluations.
"""

from pathlib import Path
from typing import Optional, Union, Dict, Any, List
import pandas as pd
import streamlit as st

from src.early_warning import detect_early_warnings, scan_cohort_early_warnings
from src.resilience import safe_dict, safe_get, tab_error_boundary
from src.student_manager import get_all_students


def render_early_warning_radar_view(
    db_path: Optional[Union[str, Path]] = None,
    user_role: str = "Teacher"
) -> None:
    """
    Render the Early Warning Radar panel for Teachers and Admins.
    """
    st.subheader("📡 Early Warning Radar & Academic Velocity Monitor")
    st.caption(
        "💡 **Assistive Decision-Support Guidance:** This radar scans chronological assessment trends and attendance "
        "velocity relative to prior baselines. Early-warning alerts flag emerging learning gaps or disengagement "
        "to facilitate timely, supportive guidance—never punitive or final judgments."
    )

    # Threshold configuration expander for Educators/Advisors
    with st.expander("⚙️ Radar Sensitivity & Trigger Thresholds", expanded=False):
        t_col1, t_col2, t_col3 = st.columns(3)
        with t_col1:
            score_drop_thresh = st.slider("Score Drop Threshold (%)", min_value=5.0, max_value=30.0, value=12.0, step=1.0)
        with t_col2:
            att_statutory_thresh = st.slider("Statutory Attendance (%)", min_value=50.0, max_value=85.0, value=75.0, step=1.0)
        with t_col3:
            att_drop_thresh = st.slider("Recent Attendance Drop (%)", min_value=5.0, max_value=30.0, value=15.0, step=1.0)

    # Cohort Scan
    with st.spinner("Scanning cohort for early-warning indicators..."):
        cohort_alerts = scan_cohort_early_warnings(db_path=db_path)

    if not cohort_alerts:
        st.info("No active student records available in the database to analyze.")
        return

    # High-level Radar Telemetry KPIs
    total_scanned = len(cohort_alerts)
    red_alerts = sum(1 for a in cohort_alerts if a["warning_level"] == "Red")
    yellow_alerts = sum(1 for a in cohort_alerts if a["warning_level"] == "Yellow")
    green_stable = sum(1 for a in cohort_alerts if a["warning_level"] == "Green")

    k_col1, k_col2, k_col3, k_col4 = st.columns(4)
    k_col1.metric("Scanned Students", str(total_scanned))
    k_col2.metric("High Alert (Red)", str(red_alerts), delta=f"{red_alerts} high alerts" if red_alerts else "Clean", delta_color="inverse")
    k_col3.metric("Moderate Warning (Yellow)", str(yellow_alerts), delta=f"{yellow_alerts} warnings" if yellow_alerts else "Clean", delta_color="inverse")
    k_col4.metric("Stable Engagement (Green)", str(green_stable), delta="Normal")

    st.markdown("---")

    # Radar Tabs: 1. Cohort Radar Table, 2. Deep-Dive Student Diagnostic
    tab_overview, tab_deepdive = st.tabs(["📊 Cohort Early-Warning Radar", "🔍 Student Velocity Deep-Dive"])

    with tab_overview:
      with tab_error_boundary("Cohort Early-Warning Radar", context="ui.early_warning.overview"):
        filter_col1, filter_col2 = st.columns([1, 2])
        with filter_col1:
            level_filter = st.selectbox("Filter Alert Level", ["All Alerts", "Red (High Alert)", "Yellow (Warning)", "Green (Stable)"])
        with filter_col2:
            search_kw = st.text_input("Filter by Student ID or Name", placeholder="e.g. STU1001 or Alex")

        # Build overview dataframe
        rows = []
        for a in cohort_alerts:
            # Filter checks
            if level_filter.startswith("Red") and a["warning_level"] != "Red":
                continue
            if level_filter.startswith("Yellow") and a["warning_level"] != "Yellow":
                continue
            if level_filter.startswith("Green") and a["warning_level"] != "Green":
                continue
            if search_kw:
                kw = search_kw.strip().lower()
                if kw not in a["student_id"].lower() and kw not in a["student_name"].lower():
                    continue

            signal_summary = "; ".join([s["title"] for s in a["signals"]]) if a["signals"] else "Stable progress"

            rows.append({
                "Alert Level": "🔴 Red" if a["warning_level"] == "Red" else ("🟡 Yellow" if a["warning_level"] == "Yellow" else "🟢 Green"),
                "Student ID": a["student_id"],
                "Student Name": a["student_name"],
                "Active Signals": a["warning_count"],
                "Key Signal Summary": signal_summary,
                "Score Drop (%)": f"{a['assessment_analysis']['score_drop_pct']:.1f}%",
                "Overall Attendance": f"{a['attendance_analysis']['overall_attendance_pct']:.1f}%",
                "Recent Attendance Drop": f"{a['attendance_analysis']['attendance_drop_pct']:.1f}%",
                "Assessment Trend": a["assessment_analysis"]["trend"],
                "Attendance Trend": a["attendance_analysis"]["trend"]
            })

        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.success("No students match the current filter criteria.")

    with tab_deepdive:
      with tab_error_boundary("Student Velocity Deep-Dive", context="ui.early_warning.deepdive"):
        st.markdown("#### Individual Student Telemetry & Formative Recommendations")
        stu_options = [f"{a['student_id']} - {a['student_name']} ({a['warning_level']})" for a in cohort_alerts]
        selected_option = st.selectbox("Select Student for Detailed Early-Warning Telemetry", stu_options)

        if selected_option:
            sel_sid = selected_option.split(" ")[0].strip()
            detail = detect_early_warnings(
                student_id=sel_sid,
                db_path=db_path,
                score_drop_threshold=score_drop_thresh,
                attendance_low_threshold=att_statutory_thresh,
                attendance_drop_threshold=att_drop_thresh
            )

            d_col1, d_col2 = st.columns([1, 1], gap="medium")

            with d_col1:
                st.markdown(f"### Student: **{detail['student_name']}** (`{detail['student_id']}`)")
                lvl = detail["warning_level"]
                if lvl == "Red":
                    st.error(f"🔴 **Warning Status: High Alert ({detail['warning_count']} signals)**")
                elif lvl == "Yellow":
                    st.warning(f"🟡 **Warning Status: Moderate Warning ({detail['warning_count']} signals)**")
                else:
                    st.success("🟢 **Warning Status: Stable / Good Progress**")

                st.markdown("##### 🚨 Active Diagnostic Signals:")
                if detail["signals"]:
                    for s in detail["signals"]:
                        st.markdown(
                            f"- **[{s['category']} • {s['severity']}] {s['title']}**: {s['description']}\n"
                            f"  *Action:* _{s['suggested_action']}_"
                        )
                else:
                    st.info("No active early-warning signals detected. Performance and attendance remain stable.")

                st.markdown("##### 🤝 Recommended Supportive Actions for Educators:")
                for rec in detail["recommendations"]:
                    st.markdown(f"• {rec}")

                st.caption(f"ℹ️ {detail['decision_support_note']}")

            with d_col2:
                st.markdown("### 📈 Velocity Breakdown")

                # Assessment Box
                st.markdown("#### Academic Assessment Velocity")
                ass = detail["assessment_analysis"]
                m_sub1, m_sub2, m_sub3 = st.columns(3)
                m_sub1.metric("Recent Avg", f"{ass['recent_avg_pct']:.1f}%")
                m_sub2.metric("Baseline Avg", f"{ass['baseline_avg_pct']:.1f}%")
                m_sub3.metric("Recent Drop", f"{ass['score_drop_pct']:.1f}%", delta=f"-{ass['score_drop_pct']:.1f}%" if ass['score_drop_pct'] > 0 else "0.0%", delta_color="inverse")
                st.write(f"• **Trend:** `{ass['trend']}` (Evaluated across {ass['total_assessments']} total assessments)")

                st.markdown("---")

                # Attendance Box
                st.markdown("#### Attendance Velocity")
                att = detail["attendance_analysis"]
                a_sub1, a_sub2, a_sub3 = st.columns(3)
                a_sub1.metric("Overall Att.", f"{att['overall_attendance_pct']:.1f}%")
                a_sub2.metric("Recent Att.", f"{att['recent_attendance_pct']:.1f}%")
                a_sub3.metric("Recent Drop", f"{att['attendance_drop_pct']:.1f}%", delta=f"-{att['attendance_drop_pct']:.1f}%" if att['attendance_drop_pct'] > 0 else "0.0%", delta_color="inverse")
                st.write(f"• **Trend:** `{att['trend']}` (Evaluated across {att['total_sessions']} total sessions)")
