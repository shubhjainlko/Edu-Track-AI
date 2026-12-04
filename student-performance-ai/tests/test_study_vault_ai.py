"""
tests/test_study_vault_ai.py - Study Vault Text Extraction, Mocked Gemini Topic Plan & Flashcards Tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.integrations.gemini_client import (
    clear_gemini_cache,
    extract_text_from_document_bytes,
)
from src.learner_profile import get_or_create_learner_profile, list_personal_subjects
from src.study_materials import add_study_material, list_study_materials
from ui.study_vault import (
    auto_generate_topic_plan_for_material,
    generate_flashcards_for_material,
    list_flashcards,
    toggle_flashcard_mastered,
)


def _mock_gemini_client_factory(payload_json: object):
    """Build a lightweight mock `google.genai.Client` returning structured JSON."""
    serialized = json.dumps(payload_json)

    class _FakeModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text=f"```json\n{serialized}\n```")

    return lambda _api_key: SimpleNamespace(models=_FakeModels())


def test_document_text_extraction_and_size_validation() -> None:
    md_text = extract_text_from_document_bytes("syllabus.md", b"# Module 1\nGraphs & Trees\nDynamic Programming")
    assert "Graphs & Trees" in md_text

    # PDF fallback extraction without requiring pypdf/pdfplumber
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<< /Length 44 >>\nstream\nBT (Operating Systems Deadlocks) Tj ET\nendstream"
    pdf_text = extract_text_from_document_bytes("os_notes.pdf", pdf_bytes)
    assert "Operating Systems Deadlocks" in pdf_text

    with pytest.raises(ValueError, match="empty"):
        extract_text_from_document_bytes("empty.txt", b"")

    with pytest.raises(ValueError, match="maximum size"):
        extract_text_from_document_bytes("huge.txt", b"a" * 2048, max_bytes=1024)

    with pytest.raises(ValueError, match="Unsupported"):
        extract_text_from_document_bytes("binary.exe", b"MZ...")


def test_auto_generate_topic_plan_mocked_gemini_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    clear_gemini_cache()
    db_file = tmp_path / "vault_plan.db"
    upload_dir = tmp_path / "uploads"
    get_or_create_learner_profile("vault_u1", db_path=db_file, seed_starter_subjects=False)

    mat_id = add_study_material(
        title="OS Syllabus",
        semester=1,
        subject="Operating Systems",
        module_name="Personal Vault",
        material_type="Lecture Notes",
        uploaded_by="vault_u1",
        file_name="os_syllabus.txt",
        mime_type="text/plain",
        file_bytes=b"1. CPU Scheduling\n2. Deadlocks & Banker's Algorithm\n3. Virtual Memory & Paging",
        upload_dir=upload_dir,
        db_path=db_file,
        actor_role="Learner",
        write_audit=False,
    )
    mat = [m for m in list_study_materials(db_path=db_file) if m["id"] == mat_id][0]

    # 1. Mocked Gemini response
    monkeypatch.setenv("GEMINI_API_KEY", "test-mock-key")
    mock_topics = [
        {"subject_name": "CPU Scheduling", "topic_focus": "SJF, Round Robin", "estimated_hours": 4.0, "priority_weight": 5},
        {"subject_name": "Deadlocks", "topic_focus": "Banker's Algorithm", "estimated_hours": 3.5, "priority_weight": 4},
    ]
    res = auto_generate_topic_plan_for_material(
        mat,
        profile_key="vault_u1",
        upload_dir=upload_dir,
        db_path=db_file,
        client_factory=_mock_gemini_client_factory(mock_topics),
    )
    assert res["source"] == "gemini"
    assert res["added_count"] == 2
    subjs = {s["subject_name"]: s for s in list_personal_subjects("vault_u1", db_path=db_file)}
    assert "CPU Scheduling" in subjs
    assert int(subjs["CPU Scheduling"]["priority_weight"]) == 5

    # 2. Offline fallback when GEMINI_API_KEY is absent
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    fb = auto_generate_topic_plan_for_material(mat, profile_key="vault_u2", upload_dir=upload_dir, db_path=db_file)
    assert fb["source"] == "fallback"
    assert fb["added_count"] >= 3


def test_generate_active_recall_flashcards_mocked_gemini_and_mastery_toggle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    clear_gemini_cache()
    db_file = tmp_path / "vault_cards.db"
    upload_dir = tmp_path / "uploads"

    mat_id = add_study_material(
        title="DBMS Lecture 3",
        semester=1,
        subject="DBMS",
        module_name="Personal Vault",
        material_type="Lecture Notes",
        uploaded_by="cards_u1",
        file_name="dbms.md",
        mime_type="text/markdown",
        file_bytes=b"ACID properties ensure reliable transactions. B+ Trees accelerate range queries. Normalization reduces redundancy.",
        upload_dir=upload_dir,
        db_path=db_file,
        actor_role="Learner",
        write_audit=False,
    )
    mat = [m for m in list_study_materials(db_path=db_file) if m["id"] == mat_id][0]

    monkeypatch.setenv("GEMINI_API_KEY", "test-mock-key")
    mock_cards = [
        {"question": f"DBMS Question {i}?", "answer": f"DBMS Answer {i}."}
        for i in range(1, 10)
    ]
    res = generate_flashcards_for_material(
        mat,
        profile_key="cards_u1",
        count=9,
        upload_dir=upload_dir,
        db_path=db_file,
        client_factory=_mock_gemini_client_factory(mock_cards),
    )
    assert res["source"] == "gemini"
    assert res["saved_count"] == 9

    saved = list_flashcards("cards_u1", db_path=db_file)
    assert len(saved) == 9
    assert int(saved[0]["mastered"]) == 0

    assert toggle_flashcard_mastered(saved[0]["id"], "cards_u1", True, db_path=db_file) is True
    updated = list_flashcards("cards_u1", db_path=db_file)
    assert sum(int(c["mastered"]) for c in updated) == 1

    # Offline fallback produces 8-12 cards cleanly
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    fb = generate_flashcards_for_material(mat, profile_key="cards_u2", count=8, upload_dir=upload_dir, db_path=db_file)
    assert fb["source"] == "fallback"
    assert 8 <= fb["saved_count"] <= 12
