"""
test_config.py - Unit tests for centralized path resolution and configuration.
"""

import sys
from pathlib import Path
import pytest

# Ensure student-performance-ai is in sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.config import (
    get_project_root,
    PROJECT_ROOT,
    DATASET_DIR,
    MODELS_DIR,
    SRC_DIR,
    UI_DIR,
    TESTS_DIR,
    DEFAULT_CSV_PATH,
    DEFAULT_DB_PATH
)
from src import get_project_root as init_get_project_root


def test_get_project_root_resolves_accurately():
    """Verify get_project_root returns an existing Path containing expected project directories."""
    root = get_project_root()
    assert isinstance(root, Path)
    assert root.exists()
    assert root.is_dir()

    # Must contain core package components
    assert (root / "src").is_dir()
    assert (root / "dataset").is_dir()
    assert (root / "models").is_dir()
    assert (root / "tests").is_dir()
    assert (root / "app.py").is_file()


def test_init_exported_get_project_root():
    """Verify src.get_project_root matches config.get_project_root."""
    assert init_get_project_root() == get_project_root()


def test_standard_path_constants():
    """Verify standard directory and artifact path anchors."""
    root = get_project_root()
    assert PROJECT_ROOT == root
    assert DATASET_DIR == root / "dataset"
    assert MODELS_DIR == root / "models"
    assert SRC_DIR == root / "src"
    assert UI_DIR == root / "ui"
    assert TESTS_DIR == root / "tests"

    assert DEFAULT_CSV_PATH == root / "dataset" / "students.csv"
    assert DEFAULT_DB_PATH == root / "dataset" / "edutrack.db"
    assert DEFAULT_CSV_PATH.exists()
