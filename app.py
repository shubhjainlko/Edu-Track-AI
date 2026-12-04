"""
app.py - Root Entry Point delegating cleanly to student-performance-ai/app.py.

Ensures running `streamlit run app.py` from either the repository root or
`student-performance-ai/` launches the EduTrack AI Email Login & Study Agent
without exposing raw directory or model-file listings.
"""

import runpy
from pathlib import Path

_TARGET_APP = Path(__file__).resolve().parent / "student-performance-ai" / "app.py"
runpy.run_path(str(_TARGET_APP), run_name="__main__")
