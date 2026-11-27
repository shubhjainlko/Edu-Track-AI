"""
config.py - Centralized Configuration & Path Resolution for Edu Track AI.

Provides cross-platform path resolution helpers and directory anchors
to ensure consistent file access across CLI scripts, tests, and Streamlit.
"""

from pathlib import Path
import os


def get_project_root() -> Path:
    """
    Return the absolute Path to the root of the project package (student-performance-ai).
    """
    return Path(__file__).resolve().parent.parent


# Standard Project Path Anchors
PROJECT_ROOT = get_project_root()
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
SRC_DIR = PROJECT_ROOT / "src"
UI_DIR = PROJECT_ROOT / "ui"
TESTS_DIR = PROJECT_ROOT / "tests"

# Core Data Artifacts
DEFAULT_CSV_PATH = DATASET_DIR / "students.csv"
DEFAULT_DB_PATH = DATASET_DIR / "edutrack.db"

# Trained ML Artifact Paths
MARKS_MODEL_PATH = MODELS_DIR / "marks_model.joblib"
RISK_MODEL_PATH = MODELS_DIR / "result_model.joblib"
CLUSTER_MODEL_PATH = MODELS_DIR / "cluster_model.joblib"
