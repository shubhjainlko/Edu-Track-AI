"""
tests/test_cpp_code_workspace.py - Unit & UI Tests for Phase 3 C/C++/SQL Subject Coding Workspace.

Covers:
1. Subject language defaults (`cpp` -> `c`, plus `sql` for DBMS) and subject starter templates
   across DSA, Object-Oriented Programming, and Database Management Systems.
2. C (`gcc`), C++ (`g++ -std=c++17`), and SQLite sandbox execution: temp dir execution,
   `compiler_stderr` vs `program_stdout`, `execution_time_ms`, 5s timeout handling,
   compiler-missing graceful fallback, and real compiler test (auto-skipped if gcc/g++ absent).
3. Cross-dialect `practice_snippets` CRUD (create, reload/revise, filter, ownership, delete, PG translation).
4. Embedded UI rendering & HTML XSS escaping across DSA, OOP, and DBMS views.
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_subject_languages_templates_and_formatter() -> None:
    from src.code_runner import (
        format_code_snippet,
        get_subject_languages,
        get_subject_templates,
    )

    # Language ordering defaults to C++ then C (with SQL option in DBMS)
    assert get_subject_languages("DSA") == ["cpp", "c"]
    assert get_subject_languages("Object-Oriented Programming") == ["cpp", "c"]
    assert get_subject_languages("Database Management Systems") == ["cpp", "c", "sql"]

    # DSA templates (C++ & C): Linked List, Binary Search, Stack/Queue, DP
    dsa_titles = " ".join(t["title"].lower() for t in get_subject_templates("DSA"))
    assert "linked list" in dsa_titles
    assert "binary search" in dsa_titles
    assert "stack" in dsa_titles and "queue" in dsa_titles
    assert "dynamic programming" in dsa_titles

    # OOP templates (C++): Class/Constructor, Inheritance/Virtual, Operator Overloading, Templates
    oop_titles = " ".join(t["title"].lower() for t in get_subject_templates("Object-Oriented Programming", "cpp"))
    assert "constructor" in oop_titles
    assert "virtual" in oop_titles
    assert "operator overloading" in oop_titles
    assert "templates" in oop_titles

    # DBMS templates: B-Tree / File indexing + SQL joins
    dbms_cpp_c = " ".join(
        t["title"].lower()
        for lang in ("cpp", "c")
        for t in get_subject_templates("Database Management Systems", lang)
    )
    assert "b-tree" in dbms_cpp_c or "index" in dbms_cpp_c
    dbms_sql = get_subject_templates("Database Management Systems", "sql")
    assert len(dbms_sql) >= 1 and "join" in dbms_sql[0]["title"].lower()

    # Brace formatter test
    ugly_cpp = "#include <iostream>\nint main() {\nint x = 1;\nif (x > 0) {\nstd::cout << x;\n}\nreturn 0;\n}"
    formatted = format_code_snippet("cpp", ugly_cpp)
    assert "    int x = 1;" in formatted
    assert "        std::cout << x;" in formatted


def test_cpp_c_runner_mocked_compile_timeout_and_missing_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.code_runner import execute_code, is_compiler_available

    monkeypatch.delenv("PISTON_API_URL", raising=False)

    # 1. Compiler absent -> graceful non-crashing fallback
    with patch("src.code_runner.shutil.which", return_value=None):
        status = is_compiler_available("cpp")
        assert status["available"] is False
        res = execute_code("cpp", "int main() { return 0; }")
        assert res["ok"] is False
        assert res["status"] == "compiler_unavailable"
        assert res["compiler_available"] is False
        assert res["program_stdout"] == ""
        assert "save" in res["stderr"].lower()

    # 2. Mocked G++ -std=c++17 compile + run with warnings, custom stdin, and execution_time_ms
    calls = []

    def _fake_subprocess_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if "-std=c++17" in cmd:
            return MagicMock(returncode=0, stdout="", stderr="warning: unused variable\n")
        assert kwargs.get("input") == "42\n"
        assert kwargs.get("timeout") == 5
        return MagicMock(returncode=0, stdout="Answer=42\n", stderr="")

    with (
        patch("src.code_runner.shutil.which", return_value="g++"),
        patch("src.code_runner.subprocess.run", side_effect=_fake_subprocess_run),
    ):
        ok_res = execute_code("cpp", "#include <iostream>\nint main(){}", stdin_text="42\n", timeout_sec=5)
        assert ok_res["ok"] is True
        assert ok_res["status"] == "completed"
        assert ok_res["program_stdout"] == "Answer=42\n"
        assert ok_res["stdout"] == "Answer=42\n"
        assert "unused variable" in ok_res["compiler_stderr"]
        assert ok_res["execution_time_ms"] >= 0.0
        assert any("-std=c++17" in c[0] for c in calls)

    # 3. Compile error populates compiler_stderr cleanly
    with (
        patch("src.code_runner.shutil.which", return_value="gcc"),
        patch(
            "src.code_runner.subprocess.run",
            return_value=MagicMock(returncode=1, stdout="", stderr="main.c:2:5: error: expected ';'"),
        ),
    ):
        comp_err = execute_code("c", "int main() { return 0 }")
        assert comp_err["ok"] is False
        assert comp_err["status"] == "compile_error"
        assert "expected ';'" in comp_err["compiler_stderr"]
        assert comp_err["program_stdout"] == ""

    # 4. Timeout returns clean timeout status
    def _timeout_on_exec(cmd, **kwargs):
        if "-o" in cmd:
            return MagicMock(returncode=0, stdout="", stderr="")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)

    with (
        patch("src.code_runner.shutil.which", return_value="g++"),
        patch("src.code_runner.subprocess.run", side_effect=_timeout_on_exec),
    ):
        to_res = execute_code("cpp", "int main(){while(1){}}", timeout_sec=5)
        assert to_res["ok"] is False
        assert to_res["status"] == "timeout"
        assert "timed out after 5s" in to_res["stderr"].lower()


def test_real_gcc_gpp_execution_if_installed() -> None:
    from src.code_runner import execute_code, get_subject_templates

    if not (shutil.which("gcc") and shutil.which("g++")):
        pytest.skip("Local gcc/g++ compilers are not installed in this host environment.")

    bsearch_cpp = [t for t in get_subject_templates("DSA", "cpp") if t["id"] == "dsa_bsearch_cpp"][0]
    cpp_res = execute_code("cpp", bsearch_cpp["code"], stdin_text=bsearch_cpp["stdin"], timeout_sec=5)
    assert cpp_res["ok"] is True
    assert "Index: 3" in cpp_res["program_stdout"]

    bsearch_c = [t for t in get_subject_templates("DSA", "c") if t["id"] == "dsa_bsearch_c"][0]
    c_res = execute_code("c", bsearch_c["code"], stdin_text=bsearch_c["stdin"], timeout_sec=5)
    assert c_res["ok"] is True
    assert "Index: 3" in c_res["program_stdout"]


def test_sql_sandbox_execution_and_attach_blocking() -> None:
    from src.code_runner import execute_code, get_subject_templates

    sql_tpl = get_subject_templates("Database Management Systems", "sql")[0]
    res = execute_code("sql", sql_tpl["code"])
    assert res["ok"] is True
    assert res["status"] == "completed"
    assert "CSE | CS401 | 4" in res["program_stdout"]
    assert res["execution_time_ms"] >= 0.0

    # Authorizer must block attaching host files on disk
    blocked = execute_code("sql", "ATTACH DATABASE 'evil.db' AS evil; SELECT 1;")
    assert blocked["ok"] is False
    assert blocked["status"] == "sql_error"


def test_practice_snippets_crud_postgresql_and_subject_hub_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.db as db_mod
    from src.code_runner import (
        delete_practice_snippet,
        list_practice_snippets,
        save_practice_snippet,
    )

    db_file = tmp_path / "practice.db"
    user_a = "aarav.sharma@edutrack.local"
    user_b = "ishaan.verma@edutrack.local"

    # 1. Create snippet in DSA C++
    created = save_practice_snippet(
        user_email=user_a,
        subject="DSA",
        module_name="Module 1: Linked Lists",
        title="Singly Linked List v1",
        language="cpp",
        code_text="int main() { return 0; }",
        stdin_text="3\n1 2 3\n",
        last_output="1 -> 2 -> 3 -> NULL",
        db_path=db_file,
    )
    assert created["id"] > 0
    assert created["subject"] == "DSA"
    assert created["language"] == "cpp"

    # Revise loaded snippet in place
    revised = save_practice_snippet(
        user_email=user_a,
        subject="DSA",
        module_name="Module 1: Linked Lists",
        title="Singly Linked List Revised",
        language="cpp",
        code_text="#include <iostream>\nint main() { std::cout << 1; return 0; }",
        stdin_text="",
        last_output="1",
        snippet_id=created["id"],
        db_path=db_file,
    )
    assert revised["id"] == created["id"]
    assert revised["title"] == "Singly Linked List Revised"

    # Save OOP snippet with XSS payload in title for later UI test
    oop_snip = save_practice_snippet(
        user_email=user_a,
        subject="Object-Oriented Programming",
        module_name="Module 2: Virtual Functions",
        title='<script>alert("xss")</script>Polymorphism Demo',
        language="cpp",
        code_text="class Base { public: virtual ~Base() = default; };",
        db_path=db_file,
    )

    # Scoped filtering & ownership enforcement
    dsa_rows = list_practice_snippets(user_email=user_a, subject="DSA", db_path=db_file)
    assert [r["id"] for r in dsa_rows] == [created["id"]]
    assert list_practice_snippets(user_email=user_b, subject="DSA", db_path=db_file) == []

    # SQL injection query stays safe
    assert list_practice_snippets(user_email=user_a, search_query="'; DROP TABLE practice_snippets; --", db_path=db_file) == []
    assert len(list_practice_snippets(user_email=user_a, db_path=db_file)) == 2

    with pytest.raises(PermissionError):
        save_practice_snippet(
            user_email=user_b,
            subject="DSA",
            module_name="Mod 1",
            title="Hijack",
            language="cpp",
            code_text="int main(){}",
            snippet_id=created["id"],
            actor_role="Student",
            db_path=db_file,
        )
    with pytest.raises(PermissionError):
        delete_practice_snippet(created["id"], user_email=user_b, actor_role="Student", db_path=db_file)

    assert delete_practice_snippet(created["id"], user_email=user_a, db_path=db_file) is True

    # 2. PostgreSQL RETURNING translation & mocked PG insert/list
    t_sql, _ = db_mod._translate_sql_for_sa(
        "INSERT INTO practice_snippets (user_email, subject, module_name, title, language, code_text, stdin_text, last_output) VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
        ("u@x.com", "DSA", "Mod 1", "Title", "cpp", "code", "", ""),
        dialect="postgresql",
        add_returning_id=True,
    )
    assert "RETURNING id" in t_sql

    pg_shadow = tmp_path / "pg_practice.db"
    db_mod.init_db(pg_shadow)
    monkeypatch.setenv("DATABASE_URL", "postgresql://pg:Secret99@localhost:5432/edutrack")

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
        pg_snip = save_practice_snippet(
            user_email="pg@edutrack.local",
            subject="Database Management Systems",
            module_name="Module 2",
            title="PG SQL Join",
            language="sql",
            code_text="SELECT 1 AS ok;",
        )
        assert pg_snip["id"] > 0
        assert len(list_practice_snippets(user_email="pg@edutrack.local", subject="Database Management Systems")) == 1

    # 3. Embedded UI rendering across DSA, OOP, and DBMS + HTML XSS check
    monkeypatch.setenv("DATABASE_URL", "")
    from ui.subject_hub import render_my_five_subjects_view

    def _make_ctx() -> MagicMock:
        ctx = MagicMock()
        ctx.__enter__ = lambda _s=None: ctx
        ctx.__exit__ = lambda *_a: False
        return ctx

    for subj in ("DSA", "Object-Oriented Programming", "Database Management Systems"):
        captured_html: list[str] = []
        mock_st = MagicMock()
        mock_st.session_state = {}
        mock_st.columns.side_effect = lambda sp, **kw: [_make_ctx() for _ in range(sp if isinstance(sp, int) else len(sp))]
        mock_st.expander.side_effect = lambda *a, **kw: _make_ctx()
        mock_st.form.side_effect = lambda *a, **kw: _make_ctx()
        mock_st.container.side_effect = lambda *a, **kw: _make_ctx()
        mock_st.radio.return_value = subj
        mock_st.selectbox.side_effect = lambda label, opts, **kw: (
            "All" if "All" in opts else opts[0]
        )
        mock_st.text_input.return_value = ""
        mock_st.text_area.return_value = ""
        mock_st.number_input.return_value = 1
        mock_st.file_uploader.return_value = None
        mock_st.form_submit_button.return_value = False
        mock_st.button.return_value = False
        mock_st.markdown.side_effect = lambda body, **kw: captured_html.append(str(body))

        with (
            patch("ui.subject_hub.st", mock_st),
            patch("ui.code_editor.st", mock_st),
        ):
            render_my_five_subjects_view(
                user_email=user_a,
                user_role="Student",
                db_path=db_file,
                upload_root=tmp_path / "uploads",
                key_prefix=f"test_ce_{subj[:3]}",
            )
        assert mock_st.text_area.called
        if subj == "Object-Oriented Programming":
            joined = "\n".join(captured_html)
            assert "<script>" not in joined
            assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in joined

    assert oop_snip["id"] > 0
