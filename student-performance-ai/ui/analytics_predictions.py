"""
ui/analytics_predictions.py - Analytics & AI Predictions View for Edu Track AI.

Provides dual-engine visualizations (interactive Plotly & static Matplotlib),
exploratory data analysis (EDA) cohort summaries, and predictive ML inference
(predicted marks, academic risk classification, and K-Means clustering archetype).
Includes explicit decision-support guidance clarifying that predictions serve as
assistive diagnostic signals rather than punitive or definitive determinations.
"""

import html
from pathlib import Path
from typing import Optional, Dict, Any, List
import pandas as pd
import numpy as np
import streamlit as st

from src.db import get_connection, get_db_path
from src.resilience import safe_dict, safe_float, safe_get, tab_error_boundary
from src.student_manager import get_all_students
from src.academic_manager import calculate_marks_summary
from src.visualizations import (
    plot_subject_scores,
    plot_attendance_vs_marks,
    plot_performance_trend,
    plot_assessment_gap_heatmap,
    RISK_COLOR_MAP,
    PASSING_BENCHMARK,
    ATTENDANCE_BENCHMARK
)
from src.prediction import (
    predict_student_profile,
    predict_batch,
    load_all_models
)

# Decision-support notice required by AGENTS.md and user guidelines
DECISION_SUPPORT_NOTICE = """
> **📌 Decision-Support Notice:**
> Machine learning forecasts (predicted final marks, multi-tier risk status, and cohort cluster archetypes)
> are designed strictly as **early-warning decision-support signals** for educators, academic advisors,
> and students. They **must never be used as final automated judgments, punitive actions, or grading determinations**.
> All flags should be paired with constructive human mentorship, contextual investigation, and tailored learning interventions.
"""


@st.cache_data(ttl=60, show_spinner=False)
def _cached_analytics_cohort_df(db_path_str: str) -> pd.DataFrame:
    """Cached loader for analytics cohort DataFrame."""
    students = get_all_students(db_path=Path(db_path_str))
    if students:
        return pd.DataFrame(students)
    csv_file = Path(__file__).resolve().parent.parent / "dataset" / "students.csv"
    if csv_file.exists():
        return pd.read_csv(csv_file)
    return pd.DataFrame()


@st.cache_resource(show_spinner=False)
def _get_cached_all_models() -> Dict[str, Any]:
    """Load ML model artifacts once per process."""
    return load_all_models()


@st.cache_data(ttl=120, show_spinner=False)
def _cached_predict_batch(df_cohort: pd.DataFrame) -> pd.DataFrame:
    """Cached cohort-wide ML batch inference."""
    return predict_batch(df_cohort)


def _load_analytics_cohort_data(db_path: Optional[Path] = None) -> pd.DataFrame:
    """Load cohort DataFrame from SQLite database with fallback to dataset/students.csv."""
    resolved_db = Path(db_path) if db_path else get_db_path()
    df = _cached_analytics_cohort_df(str(resolved_db)).copy()

    # Synchronize column naming conventions if needed
    if not df.empty:
        if "risk_label" not in df.columns and "risk_tier" in df.columns:
            df["risk_label"] = df["risk_tier"]
        elif "risk_label" in df.columns and "risk_tier" not in df.columns:
            df["risk_tier"] = df["risk_label"]
    return df


def render_analytics_and_predictions_view(
    db_path: Optional[Path] = None,
    user_role: str = "Admin",
    active_student_id: Optional[str] = None
) -> None:
    """
    Render the comprehensive Analytics & AI Predictions view.

    Includes:
    1. Prominent Assistive Decision-Support Callout
    2. Sub-tab 1: Cohort EDA & Diagnostic Visualizations (Plotly / Matplotlib toggle)
    3. Sub-tab 2: Student AI Diagnostic & Inference Engine (Marks, Risk, Cluster Archetype)
    4. Sub-tab 3: Cohort Risk Stratification & Batch ML Forecasting (Educators & Admins)
    """
    st.subheader("📈 Academic Analytics & AI Diagnostic Engine")
    st.markdown(
        "Interactive cohort statistical distributions, longitudinal trajectories, "
        "and machine learning forecasts powered by trained regression, classification, and clustering models."
    )

    # Render assistive decision-support notice prominently
    st.markdown(DECISION_SUPPORT_NOTICE)

    df_cohort = _load_analytics_cohort_data(db_path=db_path)

    if df_cohort.empty:
        st.warning("⚠️ No student records found. Please seed the database via the Admin view.")
        return

    tab_eda, tab_student_ai, tab_cohort_batch = st.tabs([
        "📊 Cohort Visual Analytics & EDA",
        "🔮 Student AI Predictor & Diagnostic",
        "⚡ Cohort ML Predictions & Risk Matrix"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: Cohort Visual Analytics & EDA
    # -------------------------------------------------------------------------
    with tab_eda:
      with tab_error_boundary("Cohort Visual Analytics & EDA", context="ui.analytics.eda"):
        st.markdown("### 📊 Exploratory Data Analysis & Visualizations")

        # Top-level EDA KPI Summary
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        total_students = len(df_cohort)
        avg_score = float(df_cohort["final_exam_score"].mean()) if "final_exam_score" in df_cohort.columns else 0.0
        avg_att = float(df_cohort["attendance_pct"].mean()) if "attendance_pct" in df_cohort.columns else 0.0
        avg_study = float(df_cohort["study_hours_per_week"].mean()) if "study_hours_per_week" in df_cohort.columns else 0.0

        kpi1.metric("Enrolled Cohort", f"{total_students} Students")
        kpi2.metric("Mean Final Score", f"{avg_score:.1f}%")
        kpi3.metric("Mean Attendance", f"{avg_att:.1f}%")
        kpi4.metric("Avg Study Hours/Wk", f"{avg_study:.1f} hrs")

        st.markdown("---")

        # Visual Analytics Engine Configuration
        cfg_col1, cfg_col2 = st.columns([1, 1])
        with cfg_col1:
            chart_engine = st.radio(
                "Select Visualization Engine:",
                ["Interactive (Plotly)", "Static Publication-Ready (Matplotlib)"],
                horizontal=True,
                help="Switch between interactive Plotly charts (hover, zoom, pan) and static Matplotlib figures."
            )
        with cfg_col2:
            score_chart_type = st.radio(
                "Subject Score Chart Style:",
                ["Box Plot (Distributions & Outliers)", "Bar Chart (Subject Averages)"],
                horizontal=True
            )

        is_interactive = "Plotly" in chart_engine
        chart_style = "box" if "Box" in score_chart_type else "bar"

        # Chart 1: Subject Score Distribution
        with st.container(border=True):
            st.markdown("#### 1. Cross-Subject Academic Score Distribution")
            st.caption(
                f"Comparison of student scores across enrolled subjects. Includes passing benchmark line at {PASSING_BENCHMARK:.0f}%."
            )
            fig_subject = plot_subject_scores(df_cohort, interactive=is_interactive, chart_type=chart_style)
            if is_interactive:
                st.plotly_chart(fig_subject, use_container_width=True)
            else:
                st.pyplot(fig_subject)

        # Chart 2: Attendance vs. Marks Scatter Analysis
        with st.container(border=True):
            st.markdown("#### 2. Attendance Rate vs. Final Academic Performance")
            st.caption(
                f"Correlation between attendance and score outcomes stratified by risk tier. "
                f"Statutory attendance threshold ({ATTENDANCE_BENCHMARK:.0f}%) and passing line ({PASSING_BENCHMARK:.0f}%) highlighted."
            )
            fig_att = plot_attendance_vs_marks(df_cohort, interactive=is_interactive)
            if is_interactive:
                st.plotly_chart(fig_att, use_container_width=True)
            else:
                st.pyplot(fig_att)

        # Chart 3: Longitudinal Cohort Performance Progression
        with st.container(border=True):
            st.markdown("#### 3. Longitudinal Performance Progression Across Semesters")
            st.caption("Aggregated cohort trajectory tracing mean scores and variance across academic semesters.")
            fig_trend = plot_performance_trend(df_cohort, interactive=is_interactive)
            if is_interactive:
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.pyplot(fig_trend)

        with st.expander("📋 View Descriptive Statistical Summary"):
            st.dataframe(df_cohort.describe().round(2), use_container_width=True)

        st.markdown("---")

        # Chart 4: Assessment Gap Heatmap
        st.markdown("#### 4. Assessment Gap Heatmap — Subject × Assessment Type")
        st.caption(
            "Mean score percentage per subject and assessment type. "
            "⚠️ cells flag a learning gap: high assignment/completion scores paired with "
            "low quiz/exam scores (>15 pp difference) — signalling passive completion "
            "without deep comprehension. Useful for targeting active-recall interventions."
        )

        gap_col1, gap_col2 = st.columns([2, 1])
        with gap_col1:
            gap_student_opts = ["All Students"]
            if "student_id" in df_cohort.columns:
                for _, r in df_cohort.iterrows():
                    name_str = r.get("full_name") or r.get("name") or ""
                    gap_student_opts.append(f"{r['student_id']} — {name_str}")
            gap_student_filter = st.selectbox(
                "Filter heatmap to student (optional)",
                gap_student_opts,
                key="gap_heatmap_student_sel",
            )
        with gap_col2:
            gap_threshold_val = st.slider(
                "Gap threshold (pp)", min_value=5.0, max_value=30.0, value=15.0, step=1.0,
                key="gap_heatmap_threshold",
            )

        gap_sid = None if gap_student_filter == "All Students" else gap_student_filter.split(" — ")[0].strip()

        fig_gap = plot_assessment_gap_heatmap(
            df_cohort,
            student_id=gap_sid,
            interactive=is_interactive,
            gap_threshold=gap_threshold_val,
        )
        if is_interactive:
            st.plotly_chart(fig_gap, use_container_width=True)
        else:
            st.pyplot(fig_gap)
            import matplotlib.pyplot as _plt
            _plt.close("all")

    # -------------------------------------------------------------------------
    # TAB 2: Student AI Diagnostic & Inference Engine
    # -------------------------------------------------------------------------
    with tab_student_ai:
      with tab_error_boundary("Student AI Predictor & Diagnostic", context="ui.analytics.student_ai"):
        st.markdown("### 🔮 Individual Student AI Diagnostic & Multi-Model Inference")
        st.markdown(
            "Select an enrolled student or customize input features to forecast final exam marks, "
            "classify academic risk tier, and assign learning cohort archetypes."
        )

        # Enforce student-data privacy on individual student selector
        is_student_user = (user_role == "Student")
        student_list = []
        if is_student_user and active_student_id:
            matches = df_cohort[df_cohort["student_id"] == active_student_id]
            if not matches.empty:
                r0 = matches.iloc[0]
                name_str = r0.get("name") or r0.get("full_name") or "Student"
                student_list = [f"{active_student_id} — {name_str}"]
            else:
                student_list = [f"{active_student_id} — Student"]
            st.info(f"🔒 **Student Privacy Active:** Diagnostic simulations are locked to your student profile (`{active_student_id}`).")
        elif "student_id" in df_cohort.columns:
            for _, r in df_cohort.iterrows():
                name_str = r.get("name") or r.get("full_name") or "Unknown"
                student_list.append(f"{r['student_id']} — {name_str}")

        sel_student = st.selectbox("Select Student Profile:", student_list)
        selected_id = sel_student.split(" — ")[0] if sel_student else None

        if selected_id:
            student_raw = df_cohort[df_cohort["student_id"] == selected_id].iloc[0].to_dict()

            with st.expander("⚙️ Adjust Student Diagnostic Parameters for Simulation", expanded=False):
                sim_col1, sim_col2, sim_col3 = st.columns(3)
                with sim_col1:
                    sim_att = st.slider("Attendance Rate (%)", 0.0, 100.0, max(0.0, min(100.0, safe_float(safe_get(student_raw, "attendance_pct", 75.0), 75.0))), step=0.5)
                    sim_study = st.slider("Weekly Study Hours", 0.0, 40.0, max(0.0, min(40.0, safe_float(safe_get(student_raw, "study_hours_per_week", 10.0), 10.0))), step=0.5)
                with sim_col2:
                    sim_quiz = st.slider("Quiz Average (%)", 0.0, 100.0, max(0.0, min(100.0, safe_float(safe_get(student_raw, "quiz_avg", 65.0), 65.0))), step=0.5)
                    sim_assign = st.slider("Assignment Average (%)", 0.0, 100.0, max(0.0, min(100.0, safe_float(safe_get(student_raw, "assignment_avg", 65.0), 65.0))), step=0.5)
                with sim_col3:
                    sim_hist = st.slider("Historical Score (%)", 0.0, 100.0, max(0.0, min(100.0, safe_float(safe_get(student_raw, "historical_score", 65.0), 65.0))), step=0.5)
                    sim_subj = st.selectbox(
                        "Subject",
                        ["Data Structures", "Algorithms", "Database Systems", "Operating Systems", "Computer Networks"],
                        index=0
                    )

            # Build profile for model inference
            inference_profile = dict(student_raw)
            inference_profile.update({
                "attendance_pct": sim_att,
                "study_hours_per_week": sim_study,
                "quiz_avg": sim_quiz,
                "assignment_avg": sim_assign,
                "historical_score": sim_hist,
                "subject": sim_subj
            })

            # Execute real-time multi-model inference
            with st.spinner("Executing AI inference models..."):
                pred_result = safe_dict(predict_student_profile(inference_profile))

            # Display Predicted AI Outcomes
            st.markdown(f"#### Diagnostic Results for `{selected_id}` ({safe_get(student_raw, 'name') or safe_get(student_raw, 'full_name') or 'Student'})")

            res_c1, res_c2, res_c3 = st.columns(3)
            with res_c1:
                st.metric(
                    "Marks Regression",
                    f"{safe_float(safe_get(pred_result, 'predicted_marks', 0.0), 0.0):.1f}%",
                    help="Predicted final exam marks computed via trained RandomForestRegressor."
                )
                m_info = safe_dict(safe_get(pred_result, "marks_result", {}))
                st.caption(f"Model: `{safe_get(m_info, 'model_name', 'Regressor')}` | {safe_get(m_info, 'message', '')}")

            with res_c2:
                risk_tier = str(safe_get(pred_result, "risk_tier", "Low Risk") or "Low Risk")
                safe_risk = html.escape(risk_tier, quote=True)
                color_hex = RISK_COLOR_MAP.get(risk_tier, "#3B82F6")
                st.markdown(
                    f"<div style='background-color: {color_hex}20; border-left: 4px solid {color_hex}; padding: 10px; border-radius: 6px;'>"
                    f"<strong style='color: {color_hex}; font-size: 1.1rem;'>Academic Risk: {safe_risk}</strong>"
                    f"</div>",
                    unsafe_allow_html=True
                )
                r_info = safe_dict(safe_get(pred_result, "risk_result", {}))
                st.caption(f"Model: `{safe_get(r_info, 'model_name', 'Classifier')}` | {safe_get(r_info, 'message', '')}")

            with res_c3:
                archetype = str(safe_get(pred_result, "archetype_name", "Steady Core") or "Steady Core")
                cluster_id = safe_get(pred_result, "cluster_id", 0)
                st.metric(
                    f"Cohort Archetype (Cluster {cluster_id})",
                    archetype,
                    help="Behavioral grouping assigned via trained K-Means (k=3) clustering."
                )
                c_info = safe_dict(safe_get(pred_result, "cluster_result", {}))
                st.caption(f"Silhouette: `0.5478` | {safe_get(c_info, 'message', '')}")

            # Risk Probability Distribution Breakdown
            st.markdown("##### 🎯 Multi-Tier Risk Confidence Distribution")
            probs = pred_result.get("risk_probabilities", {})
            if probs:
                prob_df = pd.DataFrame([
                    {"Risk Tier": tier, "Confidence Probability (%)": round(prob * 100, 2)}
                    for tier, prob in probs.items()
                ])
                st.dataframe(prob_df, use_container_width=True)

            # Longitudinal Student Assessment History
            st.markdown("##### 📈 Individual Student Assessment Trajectory")
            resolved_db = Path(db_path) if db_path else get_db_path()
            marks_summary = calculate_marks_summary(selected_id, db_path=resolved_db)
            student_records = marks_summary.get("records", [])
            if student_records:
                df_student_recs = pd.DataFrame(student_records)
                fig_stud_trend = plot_performance_trend(df_student_recs, student_id=selected_id, interactive=is_interactive)
                if is_interactive:
                    st.plotly_chart(fig_stud_trend, use_container_width=True)
                else:
                    st.pyplot(fig_stud_trend)
            else:
                # Fallback to cohort semester records for this student if available
                stud_history_df = df_cohort[df_cohort["student_id"] == selected_id]
                fig_stud_trend = plot_performance_trend(stud_history_df, student_id=selected_id, interactive=is_interactive)
                if is_interactive:
                    st.plotly_chart(fig_stud_trend, use_container_width=True)
                else:
                    st.pyplot(fig_stud_trend)

    # -------------------------------------------------------------------------
    # TAB 3: Cohort Risk Stratification & Batch ML Forecasting
    # -------------------------------------------------------------------------
    with tab_cohort_batch:
      with tab_error_boundary("Cohort ML Predictions & Risk Matrix", context="ui.analytics.cohort_batch"):
        st.markdown("### ⚡ Cohort ML Predictions & Risk Matrix")
        if user_role == "Student":
            st.info(
                "🔒 **Access Restricted:** Full cohort risk classification and classmate roster are restricted "
                "to educators and administrators to maintain student data privacy."
            )
        else:
            st.markdown(
                "Batch execution of the multi-model inference pipeline across all cohort records. "
                "Enables educators to filter by predicted marks, risk severity, and learner cluster archetypes."
            )

            if st.button("🚀 Run Full Cohort Batch AI Inference", type="primary"):
                with st.spinner("Executing marks regression, risk classifier, and K-Means clustering across all students..."):
                    df_batch_res = _cached_predict_batch(df_cohort)
                    st.session_state["cohort_predictions"] = df_batch_res
                    st.success(f"Successfully generated AI predictions for {len(df_batch_res)} students!")

            df_display = st.session_state.get("cohort_predictions", df_cohort)

            # Filters
            b_col1, b_col2, b_col3 = st.columns(3)
            with b_col1:
                risk_filter_options = ["All"]
                if "risk_tier" in df_display.columns:
                    risk_filter_options += sorted(df_display["risk_tier"].dropna().unique().tolist())
                elif "risk_label" in df_display.columns:
                    risk_filter_options += sorted(df_display["risk_label"].dropna().unique().tolist())
                selected_risk_filter = st.selectbox("Filter Risk Tier:", risk_filter_options)

            with b_col2:
                arch_filter_options = ["All"]
                if "archetype_name" in df_display.columns:
                    arch_filter_options += sorted(df_display["archetype_name"].dropna().unique().tolist())
                selected_arch_filter = st.selectbox("Filter Cohort Archetype:", arch_filter_options)

            with b_col3:
                dept_filter_options = ["All"]
                if "department" in df_display.columns:
                    dept_filter_options += sorted(df_display["department"].dropna().unique().tolist())
                selected_dept_filter = st.selectbox("Filter Department:", dept_filter_options)

            filtered_batch = df_display.copy()
            if selected_risk_filter != "All":
                r_col = "risk_tier" if "risk_tier" in filtered_batch.columns else "risk_label"
                if r_col in filtered_batch.columns:
                    filtered_batch = filtered_batch[filtered_batch[r_col] == selected_risk_filter]

            if selected_arch_filter != "All" and "archetype_name" in filtered_batch.columns:
                filtered_batch = filtered_batch[filtered_batch["archetype_name"] == selected_arch_filter]

            if selected_dept_filter != "All" and "department" in filtered_batch.columns:
                filtered_batch = filtered_batch[filtered_batch["department"] == selected_dept_filter]

            st.markdown(f"**Displaying {len(filtered_batch)} of {len(df_display)} records:**")

            primary_cols = [c for c in [
                "student_id", "name", "full_name", "department", "semester",
                "attendance_pct", "study_hours_per_week", "assignment_avg", "quiz_avg",
                "predicted_marks", "risk_tier", "archetype_name"
            ] if c in filtered_batch.columns]

            st.dataframe(filtered_batch[primary_cols], use_container_width=True)

            # Download batch predictions CSV (formula-injection neutralized)
            from src.security.sanitization import sanitize_dataframe_for_csv
            csv_export = sanitize_dataframe_for_csv(filtered_batch).to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download AI Predictions CSV",
                data=csv_export,
                file_name="edu_track_ai_predictions.csv",
                mime="text/csv"
            )

        # Model Validation & Evaluation Metrics Expander
        st.markdown("---")
        with st.expander("🔬 Model Validation Metrics & Confusion Matrix", expanded=False):
            st.markdown("#### Offline Evaluation & Validation Transparency")
            st.caption(
                "In alignment with human-in-the-loop decision-support guidelines, all models are evaluated "
                "with an emphasis on Recall (minimizing false negatives to catch vulnerable students early) "
                "and Confusion Matrix analysis."
            )

            all_artifacts = safe_dict(_get_cached_all_models())
            r_art = safe_dict(safe_get(all_artifacts, "risk_model"))
            m_art = safe_dict(safe_get(all_artifacts, "marks_model"))

            if r_art and "metrics" in r_art:
                st.markdown("##### 🎯 Academic Risk Classification Model")
                st.write(
                    f"**Trained Architecture:** `{safe_get(r_art, 'model_name', 'Classifier')}` | "
                    f"**Training Timestamp:** `{safe_get(r_art, 'trained_at', 'N/A')}`"
                )

                rm = safe_dict(safe_get(r_art, "metrics", {}))
                m_c1, m_c2, m_c3, m_c4 = st.columns(4)
                m_c1.metric("Overall Accuracy", f"{rm.get('accuracy', 0.0) * 100:.1f}%")
                m_c2.metric("Weighted Recall", f"{rm.get('recall_weighted', 0.0) * 100:.1f}%")
                m_c3.metric("High-Risk Recall", f"{rm.get('high_risk_recall', 0.0) * 100:.1f}%")
                m_c4.metric("Missed High-Risk", f"{rm.get('missed_high_risk', 0)}")

                # Confusion Matrix Display
                cm_data = r_art.get("confusion_matrix")
                classes = r_art.get("classes", ["High Risk", "Low Risk", "Medium Risk"])
                if cm_data and len(classes) == len(cm_data):
                    st.markdown("**Confusion Matrix (Rows: Actual, Columns: Predicted):**")
                    cm_df = pd.DataFrame(
                        cm_data,
                        index=[f"Actual {c}" for c in classes],
                        columns=[f"Pred {c}" for c in classes]
                    )
                    st.dataframe(cm_df, use_container_width=True)

                # Classification Report
                cr = r_art.get("classification_report")
                if cr:
                    with st.expander("Detailed Classification Report (Precision, Recall, F1)", expanded=False):
                        st.code(cr, language="text")
            else:
                st.info("ℹ️ Risk classification model artifact has not been trained yet. Using diagnostic heuristic rules.")

            if m_art and "metrics" in m_art:
                st.markdown("##### 📈 Marks Regression Model")
                st.write(
                    f"**Trained Architecture:** `{m_art.get('model_name', 'Regressor')}` | "
                    f"**Training Timestamp:** `{m_art.get('trained_at', 'N/A')}`"
                )

                mm = safe_dict(safe_get(m_art, "metrics", {}))
                reg_c1, reg_c2, reg_c3 = st.columns(3)
                reg_c1.metric("Test RMSE", f"{mm.get('test_rmse', 0.0):.2f}")
                reg_c2.metric("Test MAE", f"{mm.get('test_mae', 0.0):.2f}")
                reg_c3.metric("Test R² Score", f"{mm.get('test_r2', 0.0):.3f}")
            else:
                st.info("ℹ️ Marks regression model artifact has not been trained yet. Using weighted academic baseline.")
