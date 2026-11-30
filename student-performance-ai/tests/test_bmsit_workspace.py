"""
tests/test_bmsit_workspace.py - Tests for BMSIT Study & Exam-Prep Workspace & Admin Uploader.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_study_material_validation_and_path_safety(tmp_path: Path) -> None:
    from src.study_materials import (
        StudyMaterialValidationError,
        resolve_safe_upload_path,
        sanitize_filename,
        validate_external_url,
        validate_upload_payload,
    )

    with pytest.raises(StudyMaterialValidationError):
        sanitize_filename("../../etc/passwd.pdf")
    with pytest.raises(StudyMaterialValidationError):
        sanitize_filename("malware.exe")
    assert sanitize_filename("DSA Module 1 (Final).pdf") == "DSA_Module_1_Final.pdf"

    safe_dest = resolve_safe_upload_path("notes.pdf", upload_dir=tmp_path)
    assert safe_dest.parent == tmp_path.resolve()

    with pytest.raises(StudyMaterialValidationError):
        validate_upload_payload("bad.pdf", "application/pdf", b"not-a-pdf-header")
    with pytest.raises(StudyMaterialValidationError):
        validate_upload_payload("huge.pdf", "application/pdf", b"%PDF-" + b"x" * 2048, max_bytes=1024)

    fname, mime = validate_upload_payload("unit1.pdf", "application/pdf", b"%PDF-1.4\nhello")
    assert fname == "unit1.pdf"
    assert mime == "application/pdf"

    with pytest.raises(StudyMaterialValidationError):
        validate_external_url("javascript:alert(1)")
    assert validate_external_url("https://drive.google.com/drive/folders/abc") == "https://drive.google.com/drive/folders/abc"


def test_study_material_crud_seeding_and_audit(tmp_path: Path) -> None:
    from src.db import list_audit_logs
    from src.study_materials import (
        add_study_material,
        delete_study_material,
        list_study_materials,
        read_material_file_bytes,
        seed_default_bmsit_materials,
    )

    db_file = tmp_path / "bmsit_mats.db"
    upload_dir = tmp_path / "uploads"

    seeded = seed_default_bmsit_materials(db_path=db_file)
    assert seeded >= 5
    assert seed_default_bmsit_materials(db_path=db_file) == 0

    pdf_id = add_study_material(
        title="CIE-2 Practice Paper",
        semester=4,
        subject="Operating Systems",
        module_name="Module 3",
        material_type="CIE/SEE Test Papers",
        uploaded_by="admin@edutrack.local",
        tags="cie, os, deadlock",
        file_name="os_cie2.pdf",
        mime_type="application/pdf",
        file_bytes=b"%PDF-1.7\nsample os paper",
        upload_dir=upload_dir,
        db_path=db_file,
    )
    assert pdf_id > 0

    filtered = list_study_materials(
        semester=4,
        subject="Operating Systems",
        material_type="CIE/SEE Test Papers",
        tag_query="deadlock",
        db_path=db_file,
    )
    assert len(filtered) == 1
    assert read_material_file_bytes(filtered[0], upload_dir=upload_dir).startswith(b"%PDF-1.7")

    raghav_items = list_study_materials(material_type="Raghav Bhaiya's Drive", db_path=db_file)
    assert len(raghav_items) >= 1

    assert delete_study_material(pdf_id, actor_username="admin@edutrack.local", upload_dir=upload_dir, db_path=db_file) is True
    assert list_study_materials(semester=4, subject="Operating Systems", material_type="CIE/SEE Test Papers", db_path=db_file) == []

    logs = list_audit_logs(limit=10, db_path=db_file)
    actions = [entry["action"] for entry in logs]
    assert "Upload Study Material" in actions
    assert "Delete Study Material" in actions


def test_quiz_gate_lab_filters_grading_and_scoping(tmp_path: Path) -> None:
    from src.exam_prep import (
        get_quiz_progress_summary,
        grade_quiz_submission,
        list_questions,
        list_quiz_attempts,
        record_quiz_attempt,
    )

    db_file = tmp_path / "bmsit_quiz.db"

    gate_qs = list_questions(mode="GATE Engineering Math")
    lab_qs = list_questions(mode="Lab Exams")
    assert len(gate_qs) >= 6
    assert len(lab_qs) >= 4
    assert any(q["question_type"] == "numerical" for q in gate_qs)
    assert any(q["question_type"] == "output_trace" for q in lab_qs)

    answers = {q["id"]: q["correct_answer"] for q in gate_qs}
    # Test numerical tolerance acceptance (1/6 ≈ 0.1667, answer "0.17" within 0.01)
    if "GATE_PROB_01" in answers:
        answers["GATE_PROB_01"] = "0.17"

    graded = grade_quiz_submission(gate_qs, answers)
    assert graded["accuracy_pct"] == 100.0

    record_quiz_attempt("STU201", "GATE Engineering Math", "All", graded["score"], graded["max_score"], graded["accuracy_pct"], 45.0, db_path=db_file)
    record_quiz_attempt("STU202", "Lab Exams", "All", 2.0, 5.0, 40.0, 30.0, db_path=db_file)

    stu201_attempts = list_quiz_attempts(student_id="STU201", db_path=db_file)
    assert len(stu201_attempts) == 1
    assert stu201_attempts[0]["student_id"] == "STU201"
    summary = get_quiz_progress_summary(student_id="STU201", db_path=db_file)
    assert summary["gate_avg_pct"] == 100.0
    assert summary["lab_avg_pct"] == 0.0


def test_code_runner_and_snippet_ownership(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.code_runner import (
        STARTER_TEMPLATES,
        delete_code_snippet,
        execute_code,
        list_code_snippets,
        run_sample_test_cases,
        save_code_snippet,
    )

    db_file = tmp_path / "bmsit_code.db"

    py_res = execute_code("python", STARTER_TEMPLATES["python"]["code"], stdin_text=STARTER_TEMPLATES["python"]["stdin"])
    assert py_res["ok"] is True
    assert py_res["stdout"].strip() == "3"

    tc_res = run_sample_test_cases("python", STARTER_TEMPLATES["python"]["code"], STARTER_TEMPLATES["python"]["test_cases"])
    assert all(t["passed"] for t in tc_res)

    sql_res = execute_code("sql", STARTER_TEMPLATES["sql"]["code"])
    assert sql_res["ok"] is True
    assert "CSE | 90.0 | 2" in sql_res["stdout"]

    html_res = execute_code("html_js", "<h1>Hello</h1>")
    assert html_res["ok"] is True
    assert html_res["status"] == "preview_ready"

    monkeypatch.delenv("PISTON_API_URL", raising=False)
    with patch("src.code_runner.shutil.which", return_value=None):
        c_res = execute_code("c", STARTER_TEMPLATES["c"]["code"])
        assert c_res["ok"] is False
        assert c_res["status"] == "compiler_unavailable"

    snip_id = save_code_snippet(
        title="Binary Search Lab",
        language="python",
        code_text="print(1)",
        user_id=10,
        student_id="STU201",
        module_or_lab="DSA Lab",
        last_output="1",
        db_path=db_file,
    )
    assert len(list_code_snippets(student_id="STU201", db_path=db_file)) == 1
    assert list_code_snippets(student_id="STU999", db_path=db_file) == []

    with pytest.raises(PermissionError):
        delete_code_snippet(snip_id, student_id="STU999", user_id=99, is_admin_or_teacher=False, db_path=db_file)

    assert delete_code_snippet(snip_id, student_id="STU201", user_id=10, is_admin_or_teacher=False, db_path=db_file) is True


def test_bmsit_ui_imports_and_rbac_guards() -> None:
    from src.security.rbac import PERM_MANAGE_ACADEMICS, PERM_SYSTEM_ADMIN, ROLE_ADMIN, ROLE_STUDENT, ROLE_TEACHER, has_permission
    from ui.bmsit_workspace import render_admin_materials_manager, render_bmsit_study_workspace
    from ui.code_editor import render_code_editor_view

    assert callable(render_admin_materials_manager)
    assert callable(render_bmsit_study_workspace)
    assert callable(render_code_editor_view)
    assert has_permission(ROLE_ADMIN, PERM_SYSTEM_ADMIN) is True
    assert has_permission(ROLE_TEACHER, PERM_MANAGE_ACADEMICS) is True
    assert has_permission(ROLE_STUDENT, PERM_SYSTEM_ADMIN) is False
    assert has_permission(ROLE_STUDENT, PERM_MANAGE_ACADEMICS) is False
