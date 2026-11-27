"""
app.py - Starter Streamlit Entry Point for Edu Track AI (Project Root).

Provides a clean, lightweight starter dashboard with sidebar navigation,
filesystem status checks for `dataset/` and `models/`, and structured
placeholder sections for Student Management, Analytics & ML Predictions,
and Learning Recommendations.
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import streamlit as st


st.set_page_config(
    page_title="Edu Track AI — Starter Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_resource_dir(dirname: str) -> Tuple[Path, bool]:
    """
    Check for a resource directory (`dataset/` or `models/`) in the project root,
    falling back to `student-performance-ai/<dirname>` if present.
    """
    direct = PROJECT_ROOT / dirname
    if direct.exists() and direct.is_dir():
        return direct, True

    nested = PROJECT_ROOT / "student-performance-ai" / dirname
    if nested.exists() and nested.is_dir():
        return nested, True

    return direct, False


def check_system_status() -> Dict[str, Any]:
    """Inspect availability and contents of `dataset/` and `models/` directories."""
    dataset_dir, dataset_exists = _resolve_resource_dir("dataset")
    models_dir, models_exists = _resolve_resource_dir("models")

    dataset_files = sorted(p.name for p in dataset_dir.iterdir() if p.is_file()) if dataset_exists else []
    model_files = sorted(p.name for p in models_dir.iterdir() if p.is_file()) if models_exists else []

    return {
        "dataset_dir": dataset_dir,
        "dataset_exists": dataset_exists,
        "dataset_files": dataset_files,
        "models_dir": models_dir,
        "models_exists": models_exists,
        "model_files": model_files,
    }


status = check_system_status()

# ---------------------------------------------------------------------------
# Sidebar Navigation & Status Check
# ---------------------------------------------------------------------------
st.sidebar.title("🎓 Edu Track AI")
st.sidebar.caption("Student Management, Analytics & Personalized Learning")

nav_section = st.sidebar.radio(
    "Navigation",
    [
        "Overview & System Status",
        "Student Management",
        "Analytics & ML Predictions",
        "Learning Recommendations",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Environment Status")

if status["dataset_exists"]:
    st.sidebar.success(f"`dataset/` ready ({len(status['dataset_files'])} files)")
else:
    st.sidebar.warning("`dataset/` not found")

if status["models_exists"]:
    st.sidebar.success(f"`models/` ready ({len(status['model_files'])} files)")
else:
    st.sidebar.warning("`models/` not found")

st.sidebar.caption("Decision-Support Tool • Assistive Guidance Only")


# ---------------------------------------------------------------------------
# Main Content Views
# ---------------------------------------------------------------------------
st.title("🎓 Edu Track AI")
st.markdown(
    "Intelligent Student Management, Performance Analytics & Personalized Learning Recommendation System."
)

if nav_section == "Overview & System Status":
    st.subheader("System Readiness & Directory Status")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📁 Dataset Directory (`dataset/`)")
        if status["dataset_exists"]:
            st.success(f"Found at `{status['dataset_dir']}`")
            if status["dataset_files"]:
                for fname in status["dataset_files"]:
                    st.write(f"- `{fname}`")
            else:
                st.info("Directory is empty.")
        else:
            st.warning(f"Missing `{status['dataset_dir']}`. Run data generation or seeding to populate.")

    with col2:
        st.markdown("#### 🧠 Models Directory (`models/`)")
        if status["models_exists"]:
            st.success(f"Found at `{status['models_dir']}`")
            if status["model_files"]:
                for fname in status["model_files"]:
                    st.write(f"- `{fname}`")
            else:
                st.info("Directory is empty. Train ML models to populate artifacts.")
        else:
            st.warning(f"Missing `{status['models_dir']}`. Train ML models to generate artifacts.")

    st.info(
        "Use the sidebar navigation to preview **Student Management**, **Analytics & ML Predictions**, "
        "and **Learning Recommendations**."
    )

elif nav_section == "Student Management":
    st.subheader("👥 Student Management")
    st.info(
        "**Placeholder Section:** Manage student profiles, enrollment metadata, course registrations, "
        "and session-level attendance records."
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Roster Status", "Ready to Connect")
    m2.metric("Dataset Source", "Connected" if status["dataset_exists"] else "Pending")
    m3.metric("Supported Operations", "Create / Search / Update")

elif nav_section == "Analytics & ML Predictions":
    st.subheader("📊 Analytics & ML Predictions")
    st.caption(
        "Assistive Decision-Support Notice: Predictions and risk flags support educators and students "
        "with early interventions—never as punitive or final judgments."
    )
    st.info(
        "**Placeholder Section:** Exploratory cohort analytics, predicted final exam marks, "
        "multi-tier academic risk classification (`Low Risk`, `Medium Risk`, `High Risk`), and cohort clustering."
    )
    a1, a2, a3 = st.columns(3)
    a1.metric("Marks Forecasting", "Ready" if status["models_exists"] else "Awaiting Model")
    a2.metric("Risk Stratification", "Ready" if status["models_exists"] else "Awaiting Model")
    a3.metric("Cohort Clustering", "Ready" if status["models_exists"] else "Awaiting Model")

elif nav_section == "Learning Recommendations":
    st.subheader("🎯 Personalized Learning Recommendations")
    st.info(
        "**Placeholder Section:** Topic weakness diagnostics, customized daily study timetables, "
        "curated practice problems, video lecture suggestions, and weekly milestone targets."
    )
    r1, r2, r3 = st.columns(3)
    r1.metric("Weak-Topic Detection", "Configured")
    r2.metric("Study Timetable", "6-Day Adaptive Plan")
    r3.metric("Milestone Horizon", "2 Weeks")
