"""
Edu Track AI - Core Source Package
"""

from pathlib import Path


def get_project_root() -> Path:
    """
    Return the absolute Path to the root of the project package (student-performance-ai).
    """
    return Path(__file__).resolve().parent.parent


__all__ = ["get_project_root"]
