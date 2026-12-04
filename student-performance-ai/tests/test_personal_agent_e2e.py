"""
tests/test_personal_agent_e2e.py - End-to-End Tests for Personalized AI Study Planning Agent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.integrations.gemini_client import generate_assistant_reply
from src.learner_profile import (
    get_or_create_learner_profile,
    list_personal_subjects,
    upsert_personal_subject,
)
from src.pdf_reports import generate_personal_study_plan_pdf
from src.study_materials import (
    StudyMaterialValidationError,
    add_study_material,
    delete_study_material,
    list_study_materials,
    read_material_file_bytes,
)
from src.study_planner import (
    build_personal_study_plan_csv,
    build_todays_study_blocks,
    generate_weekly_adaptive_roadmap,
    record_quiz_feedback_to_subjects,
)
from ui.chatbot import PERSONAL_COACH_QUICK_ACTIONS, build_personal_coach_context


def test_personal_ai_coach_context_and_offline_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db_file = tmp_path / "coach.db"
    profile = get_or_create_learner_profile("coach_u1", full_name="Shubham", db_path=db_file)
    subjects = list_personal_subjects("coach_u1", db_path=db_file)
    blocks = build_todays_study_blocks(profile, subjects, db_path=db_file)

    assert len(PERSONAL_COACH_QUICK_ACTIONS) == 4
    assert "Build/adjust my study plan for today" in PERSONAL_COACH_QUICK_ACTIONS
    assert "I fell behind schedule—replan my week" in PERSONAL_COACH_QUICK_ACTIONS

    ctx = build_personal_coach_context(
        profile=profile,
        subjects=subjects,
        todays_blocks=blocks,
        recent_quiz_attempts=[{"topic": "Algorithms", "pct": 48.0, "mode": "Practice"}],
        days_remaining=14,
    )
    assert "Shubham" in ctx
    assert "Algorithms" in ctx
    assert "14 days remaining" in ctx

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    reply = generate_assistant_reply(
        prompt=PERSONAL_COACH_QUICK_ACTIONS[0],
        system_instruction="You are a personal study coach.",
        context_summary=ctx,
    )
    assert isinstance(reply.get("text"), str) and len(reply["text"]) > 0


def test_personal_study_vault_upload_tag_download_and_delete(tmp_path: Path) -> None:
    db_file = tmp_path / "vault.db"
    upload_dir = tmp_path / "vault_uploads"

    mat_id = add_study_material(
        title="DP Cheat Sheet",
        semester=1,
        subject="Data Structures & Algorithms",
        module_name="Personal Vault",
        material_type="Formula Sheets",
        tags="DP, Graphs",
        uploaded_by="local_learner",
        file_name="dp_notes.pdf",
        mime_type="application/pdf",
        file_bytes=b"%PDF-1.4\n%Personal study notes",
        upload_dir=upload_dir,
        db_path=db_file,
        actor_role="Learner",
        write_audit=False,
    )
    assert mat_id > 0

    mats = list_study_materials(db_path=db_file)
    assert len(mats) == 1
    assert mats[0]["subject"] == "Data Structures & Algorithms"
    assert read_material_file_bytes(mats[0], upload_dir=upload_dir) == b"%PDF-1.4\n%Personal study notes"

    with pytest.raises(StudyMaterialValidationError):
        add_study_material(
            title="Bad Path",
            semester=1,
            subject="General",
            module_name="Personal Vault",
            material_type="Formula Sheets",
            uploaded_by="local_learner",
            file_name="../../evil.pdf",
            mime_type="application/pdf",
            file_bytes=b"%PDF-1.4\ntest",
            upload_dir=upload_dir,
            db_path=db_file,
            actor_role="Learner",
            write_audit=False,
        )

    assert delete_study_material(mat_id, db_path=db_file, actor_role="Admin") is True
    assert list_study_materials(db_path=db_file) == []


def test_quiz_feedback_flags_weak_topic_and_exports_pdf_csv(tmp_path: Path) -> None:
    db_file = tmp_path / "e2e.db"
    profile = get_or_create_learner_profile("e2e_u1", full_name="=CMD|'/C calc'!A0", db_path=db_file, seed_starter_subjects=False)
    upsert_personal_subject(
        "e2e_u1",
        "Algorithms",
        "Dynamic Programming",
        baseline_score=72.0,
        target_score=90.0,
        priority_weight=3,
        db_path=db_file,
    )

    fb = record_quiz_feedback_to_subjects(
        profile_key="e2e_u1",
        topic="Dynamic Programming",
        score_pct=40.0,
        db_path=db_file,
    )
    assert fb is not None
    assert fb["flagged_weak"] is True
    assert int(fb["subject"]["priority_weight"]) == 4
    assert float(fb["subject"]["baseline_score"]) < 72.0

    subjects = list_personal_subjects("e2e_u1", db_path=db_file)
    blocks = build_todays_study_blocks(profile, subjects, db_path=db_file)
    roadmap = generate_weekly_adaptive_roadmap(profile, subjects, db_path=db_file)

    pdf_bytes = generate_personal_study_plan_pdf(
        profile=profile,
        subjects=subjects,
        todays_blocks=blocks,
        weekly_roadmap=roadmap,
        habit_summary={"current_streak_days": 3, "weekly_minutes": 180},
    )
    assert pdf_bytes.startswith(b"%PDF-")

    # Inject formula prefix into a subject to verify CSV neutralization
    subjects[0]["subject_name"] = "=SUM(A1:A2)"
    csv_out = build_personal_study_plan_csv(profile, subjects, blocks)
    assert "'=SUM(A1:A2)" in csv_out
