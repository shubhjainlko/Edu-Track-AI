"""
tests/test_subject_modules.py - Unit Tests for Phase 1 Personal 5-Subject Study & Coding Hub.

Covers:
1. Explicit 5-subject catalog, slug resolution, resource types, and extension allowlist.
2. Module upload validation (subject, resource type, module number, title, extensions, size bounds).
3. Filename sanitization & path-traversal protection across write, read, and delete paths.
4. Per-subject, per-user, resource-type, module-number, and search filtering + deletion/audit logs.
5. Cross-dialect SQL compatibility (SQLite & PostgreSQL DDL / INSERT RETURNING translation) and UI render smoke.
"""

from __future__ import annotations

import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_five_subject_catalog_and_extension_rules() -> None:
    from src.subject_modules import (
        ALLOWED_EXTENSIONS,
        CORE_SUBJECTS,
        RESOURCE_TYPES,
        SubjectModuleValidationError,
        get_subject_slug,
    )

    assert CORE_SUBJECTS == (
        "Mathematics",
        "Operating Systems",
        "Database Management Systems",
        "DSA",
        "Object-Oriented Programming",
    )
    assert RESOURCE_TYPES == (
        "Lecture Notes",
        "Formula Sheet",
        "Lab Manual",
        "Past Paper",
        "Reference PDF",
    )
    assert ALLOWED_EXTENSIONS == (".pdf", ".txt", ".md", ".png", ".jpg")

    assert get_subject_slug("Mathematics") == "mathematics"
    assert get_subject_slug("Operating Systems") == "operating_systems"
    assert get_subject_slug("Database Management Systems") == "database_management_systems"
    assert get_subject_slug("DSA") == "dsa"
    assert get_subject_slug("Object-Oriented Programming") == "object_oriented_programming"

    with pytest.raises(SubjectModuleValidationError):
        get_subject_slug("Quantum Astrology")


def test_module_upload_validation_and_sanitization(tmp_path: Path) -> None:
    from src.subject_modules import (
        MAX_UPLOAD_BYTES,
        SubjectModuleValidationError,
        add_subject_module,
        sanitize_module_filename,
        validate_upload_payload,
    )

    db_file = tmp_path / "validation.db"
    upload_root = tmp_path / "modules"

    # Filename sanitization for valid allowed extensions
    assert sanitize_module_filename("Eigenvalues & Matrices (Mod 1).pdf") == "Eigenvalues_Matrices_Mod_1.pdf"
    assert sanitize_module_filename("CON.txt") == "mod_CON.txt"

    for ext in (".pdf", ".txt", ".md", ".png", ".jpg"):
        safe_name, _mime = validate_upload_payload(f"study_note{ext}", b"sample-content")
        assert safe_name.endswith(ext)

    # Disallowed extensions & empty / oversized files
    for bad_name in ("script.py", "payload.exe", "page.html", "photo.jpeg", "noext"):
        with pytest.raises(SubjectModuleValidationError):
            sanitize_module_filename(bad_name)

    with pytest.raises(SubjectModuleValidationError):
        validate_upload_payload("empty.txt", b"")

    with pytest.raises(SubjectModuleValidationError):
        validate_upload_payload("too_big.pdf", b"a" * 2048, max_bytes=1024)

    # Metadata validation on add_subject_module
    base_kwargs = {
        "user_email": "aarav.sharma@edutrack.local",
        "subject": "DSA",
        "module_number": 2,
        "module_title": "Trees & Traversals",
        "resource_type": "Lecture Notes",
        "file_name": "trees.pdf",
        "file_bytes": b"%PDF-1.4\ntrees",
        "upload_root": upload_root,
        "db_path": db_file,
    }

    with pytest.raises(SubjectModuleValidationError):
        add_subject_module(**{**base_kwargs, "subject": "Unknown Course"})

    with pytest.raises(SubjectModuleValidationError):
        add_subject_module(**{**base_kwargs, "resource_type": "Video Clip"})

    with pytest.raises(SubjectModuleValidationError):
        add_subject_module(**{**base_kwargs, "module_number": 0})

    with pytest.raises(SubjectModuleValidationError):
        add_subject_module(**{**base_kwargs, "module_title": "   "})

    with pytest.raises(SubjectModuleValidationError):
        add_subject_module(**{**base_kwargs, "file_name": "shell.sh", "file_bytes": b"echo hi"})

    # Oversized limit enforced
    with patch("src.subject_modules.MAX_UPLOAD_BYTES", 10):
        with pytest.raises(SubjectModuleValidationError):
            validate_upload_payload("note.md", b"0123456789ABCDEF", max_bytes=10)
    assert MAX_UPLOAD_BYTES == 15 * 1024 * 1024


def test_path_traversal_protection_across_storage_boundaries(tmp_path: Path) -> None:
    from src.subject_modules import (
        SubjectModuleValidationError,
        add_subject_module,
        delete_subject_module,
        read_module_file_bytes,
        resolve_safe_module_path,
        sanitize_module_filename,
        validate_stored_module_path,
    )

    upload_root = tmp_path / "uploads" / "modules"
    outside_secret = tmp_path / "secret.txt"
    outside_secret.write_text("TOP_SECRET", encoding="utf-8")

    # Filename traversal attacks rejected before touching disk
    traversal_names = (
        "../../secret.txt",
        "..\\..\\secret.txt",
        "/etc/passwd.txt",
        "nested/dir/notes.md",
        "C:\\Windows\\win.ini.txt",
        "evil\x00.pdf",
        "../dsa/notes.pdf",
    )
    for bad in traversal_names:
        with pytest.raises(SubjectModuleValidationError):
            sanitize_module_filename(bad)
        with pytest.raises(SubjectModuleValidationError):
            resolve_safe_module_path("Mathematics", bad, upload_root=upload_root)

    # Subject traversal rejected
    with pytest.raises(SubjectModuleValidationError):
        resolve_safe_module_path("../outside", "notes.txt", upload_root=upload_root)

    # Stored DB file_path escaping upload_root blocked on read and delete
    for bad_stored in (str(outside_secret), "../../secret.txt", str(tmp_path / "modules" / ".." / "secret.txt")):
        with pytest.raises(SubjectModuleValidationError):
            validate_stored_module_path(bad_stored, upload_root=upload_root)
        assert read_module_file_bytes({"file_path": bad_stored}, upload_root=upload_root, raise_on_traversal=False) is None
        with pytest.raises(SubjectModuleValidationError):
            read_module_file_bytes({"file_path": bad_stored}, upload_root=upload_root, raise_on_traversal=True)

    # Tampered DB record cannot trick delete_subject_module into deleting outside files
    db_file = tmp_path / "traversal.db"
    rec = add_subject_module(
        user_email="aarav@edutrack.local",
        subject="Operating Systems",
        module_number=1,
        module_title="CPU Scheduling",
        resource_type="Lab Manual",
        file_name="sched.md",
        file_bytes=b"# FCFS and Round Robin",
        upload_root=upload_root,
        db_path=db_file,
    )
    with sqlite3.connect(db_file) as conn:
        conn.execute("UPDATE subject_modules SET file_path = ? WHERE id = ?", (str(outside_secret), rec["id"]))

    assert delete_subject_module(rec["id"], user_email="aarav@edutrack.local", upload_root=upload_root, db_path=db_file) is True
    assert outside_secret.exists()  # Outside file must remain untouched!


def test_per_subject_filtering_storage_layout_and_delete(tmp_path: Path) -> None:
    from src.db import list_audit_logs
    from src.subject_modules import (
        CORE_SUBJECTS,
        add_subject_module,
        delete_subject_module,
        get_subject_module_counts,
        get_subject_slug,
        list_subject_modules,
        read_module_file_bytes,
    )

    db_file = tmp_path / "hub.db"
    upload_root = tmp_path / "dataset" / "uploads" / "modules"
    owner = "aarav.sharma@edutrack.local"
    other_user = "ishaan.verma@edutrack.local"

    m_math = add_subject_module(
        user_email=owner,
        subject="Mathematics",
        module_number=1,
        module_title="Eigenvalues & SVD Formulas",
        resource_type="Formula Sheet",
        file_name="math_mod1.pdf",
        file_bytes=b"%PDF-1.4 math formulas",
        notes_summary="Characteristic polynomial and spectral theorem",
        upload_root=upload_root,
        db_path=db_file,
    )
    m_os = add_subject_module(
        user_email=owner,
        subject="Operating Systems",
        module_number=3,
        module_title="Banker's Algorithm & Deadlocks",
        resource_type="Lab Manual",
        file_name="deadlocks_diagram.png",
        file_bytes=b"\x89PNG\r\n\x1a\nos",
        notes_summary="Resource allocation graph examples",
        upload_root=upload_root,
        db_path=db_file,
    )
    m_dbms = add_subject_module(
        user_email=owner,
        subject="Database Management Systems",
        module_number=2,
        module_title="BCNF & 3NF Decomposition",
        resource_type="Lecture Notes",
        file_name="dbms_norm.md",
        file_bytes=b"# Normalization\nLossless join proof",
        notes_summary="Functional dependencies",
        upload_root=upload_root,
        db_path=db_file,
    )
    m_dsa_dup1 = add_subject_module(
        user_email=owner,
        subject="DSA",
        module_number=4,
        module_title="Dynamic Programming Past Paper",
        resource_type="Past Paper",
        file_name="dp_notes.txt",
        file_bytes=b"Knapsack and LIS problems",
        notes_summary="2025 SEE paper",
        upload_root=upload_root,
        db_path=db_file,
    )
    m_dsa_dup2 = add_subject_module(
        user_email=owner,
        subject="DSA",
        module_number=5,
        module_title="Graph Shortest Paths",
        resource_type="Reference PDF",
        file_name="dp_notes.txt",
        file_bytes=b"Dijkstra and Bellman-Ford",
        notes_summary="Priority queue optimization",
        upload_root=upload_root,
        db_path=db_file,
    )
    # Different owner module in Mathematics should stay isolated when filtering by owner
    add_subject_module(
        user_email=other_user,
        subject="Mathematics",
        module_number=1,
        module_title="Probability Refresher",
        resource_type="Lecture Notes",
        file_name="prob.jpg",
        file_bytes=b"\xff\xd8\xff\xe0jpg",
        upload_root=upload_root,
        db_path=db_file,
    )

    # Verify subdirectory layout `<upload_root>/<subject_slug>/<file_name>` and non-clobbering collision handling
    assert Path(m_math["file_path"]).parent == (upload_root / get_subject_slug("Mathematics")).resolve()
    assert Path(m_os["file_path"]).parent == (upload_root / get_subject_slug("Operating Systems")).resolve()
    assert Path(m_dbms["file_path"]).parent == (upload_root / get_subject_slug("Database Management Systems")).resolve()
    assert Path(m_dsa_dup1["file_path"]).parent == (upload_root / get_subject_slug("DSA")).resolve()
    assert m_dsa_dup1["file_name"] == "dp_notes.txt"
    assert m_dsa_dup2["file_name"] == "dp_notes_1.txt"

    # Counts per core subject scoped by user
    counts = get_subject_module_counts(user_email=owner, db_path=db_file)
    assert set(counts.keys()) == set(CORE_SUBJECTS)
    assert counts["Mathematics"] == 1
    assert counts["Operating Systems"] == 1
    assert counts["Database Management Systems"] == 1
    assert counts["DSA"] == 2
    assert counts["Object-Oriented Programming"] == 0

    # Filtering by subject, resource type, module number, and search query
    dsa_past = list_subject_modules(subject="DSA", user_email=owner, resource_type="Past Paper", db_path=db_file)
    assert [m["id"] for m in dsa_past] == [m_dsa_dup1["id"]]

    dbms_search = list_subject_modules(
        subject="Database Management Systems",
        user_email=owner,
        module_number=2,
        search_query="functional",
        db_path=db_file,
    )
    assert len(dbms_search) == 1
    assert read_module_file_bytes(dbms_search[0], upload_root=upload_root) == b"# Normalization\nLossless join proof"

    # SQL injection search string remains safe and returns empty without touching table
    sqli = list_subject_modules(subject="DSA", user_email=owner, search_query="'; DROP TABLE subject_modules; --", db_path=db_file)
    assert sqli == []
    assert len(list_subject_modules(subject="DSA", user_email=owner, db_path=db_file)) == 2

    # Non-owner student cannot delete owner's module
    with pytest.raises(PermissionError):
        delete_subject_module(m_os["id"], user_email=other_user, actor_role="Student", upload_root=upload_root, db_path=db_file)

    # Owner delete removes DB row, local file, and records audit trail
    os_file_path = Path(m_os["file_path"])
    assert os_file_path.exists()
    assert delete_subject_module(m_os["id"], user_email=owner, actor_role="Student", upload_root=upload_root, db_path=db_file) is True
    assert not os_file_path.exists()
    assert list_subject_modules(subject="Operating Systems", user_email=owner, db_path=db_file) == []

    audit_actions = [row["action"] for row in list_audit_logs(limit=10, db_path=db_file)]
    assert "Upload Subject Module" in audit_actions
    assert "Delete Subject Module" in audit_actions


def test_cross_dialect_postgresql_translation_and_ui_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.db as db_mod
    from src.subject_modules import add_subject_module, list_subject_modules

    # 1. Verify PostgreSQL SQL translation appends RETURNING id for subject_modules
    t_sql, bound = db_mod._translate_sql_for_sa(
        "INSERT INTO subject_modules (user_email, subject, module_number, module_title, resource_type, file_name, file_path, notes_summary) VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
        ("u@x.com", "OOP", 1, "Classes", "Lecture Notes", "oop.pdf", "p", ""),
        dialect="postgresql",
        add_returning_id=True,
    )
    assert "RETURNING id" in t_sql
    assert bound["p_0"] == "u@x.com"

    # 2. Simulate mocked PostgreSQL execution for add & list
    pg_shadow = tmp_path / "pg_subject_modules.db"
    upload_root = tmp_path / "pg_uploads"
    db_mod.init_db(pg_shadow)
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:Secret99@localhost:5432/edutrack")

    @contextmanager
    def _mock_pg_conn(_db_path=None):
        conn = sqlite3.connect(pg_shadow)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    with (
        patch.object(db_mod, "get_connection", side_effect=_mock_pg_conn),
        patch.object(db_mod, "init_db", return_value=None),
    ):
        created = add_subject_module(
            user_email="oop.learner@edutrack.local",
            subject="Object-Oriented Programming",
            module_number=1,
            module_title="SOLID Principles & Interfaces",
            resource_type="Reference PDF",
            file_name="solid.pdf",
            file_bytes=b"%PDF-1.4 solid",
            notes_summary="SRP and DIP examples",
            upload_root=upload_root,
        )
        assert created["id"] > 0
        rows = list_subject_modules(subject="Object-Oriented Programming", user_email="oop.learner@edutrack.local")
        assert len(rows) == 1
        assert rows[0]["module_title"] == "SOLID Principles & Interfaces"

    # 3. Verify UI module renders cleanly under mocked Streamlit
    monkeypatch.setenv("DATABASE_URL", "")
    from ui.subject_hub import render_my_five_subjects_view

    class _FakeExpander:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    mock_st = MagicMock()
    mock_st.session_state = {}
    mock_st.columns.side_effect = lambda spec: [_FakeExpander() for _ in range(spec if isinstance(spec, int) else len(spec))]
    mock_st.expander.return_value = _FakeExpander()
    mock_st.form.return_value = _FakeExpander()
    mock_st.container.return_value = _FakeExpander()
    mock_st.radio.return_value = "DSA"
    mock_st.selectbox.return_value = "All"
    mock_st.text_input.return_value = ""
    mock_st.number_input.return_value = 1
    mock_st.file_uploader.return_value = None
    mock_st.form_submit_button.return_value = False
    mock_st.button.return_value = False

    sqlite_ui_db = tmp_path / "ui_hub.db"
    add_subject_module(
        user_email="ui@edutrack.local",
        subject="DSA",
        module_number=1,
        module_title="Binary Trees Cheatsheet",
        resource_type="Formula Sheet",
        file_name="trees.md",
        file_bytes=b"# Traversals",
        upload_root=upload_root,
        db_path=sqlite_ui_db,
    )

    with patch("ui.subject_hub.st", mock_st):
        mock_st.cache_data = lambda **kw: (lambda fn: fn)
        render_my_five_subjects_view(
            user_email="ui@edutrack.local",
            user_role="Student",
            db_path=sqlite_ui_db,
            upload_root=upload_root,
            key_prefix="test_ui",
        )
    assert mock_st.radio.called
    assert mock_st.download_button.called
