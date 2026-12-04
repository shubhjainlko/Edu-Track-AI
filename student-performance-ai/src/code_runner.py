"""
src/code_runner.py - Multi-Language Lab Runner & Code Snippet Persistence.

Supports:
- Safe local execution for Python (`sys.executable -I` in TemporaryDirectory, timeout capped)
- Safe in-memory SQL execution (`sqlite3 :memory:` with preloaded BMSIT lab schema)
- Local compiler execution (`gcc` / `g++` / `javac`+`java`) or configurable `PISTON_API_URL`
  for C, C++, and Java, returning clear `compiler_unavailable` status when unconfigured
- HTML/JS preview payload preparation
- Cross-dialect `code_snippets` CRUD scoped by `user_id` / `student_id`
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import requests

try:
    from src import db as _db
except ImportError:
    import db as _db

SUPPORTED_LANGUAGES: Dict[str, str] = {
    "python": "Python 3",
    "c": "C (GCC)",
    "cpp": "C++ (G++)",
    "java": "Java",
    "sql": "SQL (SQLite Sandbox)",
    "html_js": "HTML / JS Preview",
}

STARTER_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "python": {
        "title": "Python Lab: Binary Search",
        "module_or_lab": "Data Structures / Algorithms Lab",
        "stdin": "5\n2 4 6 8 10\n8\n",
        "code": (
            "def binary_search(arr, target):\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        if arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n\n"
            "n = int(input().strip())\n"
            "nums = list(map(int, input().split()))\n"
            "target = int(input().strip())\n"
            "print(binary_search(nums, target))\n"
        ),
        "test_cases": [
            {"name": "Found at index 3", "stdin": "5\n2 4 6 8 10\n8\n", "expected": "3"},
            {"name": "Missing target", "stdin": "4\n1 3 5 7\n6\n", "expected": "-1"},
        ],
    },
    "c": {
        "title": "C Lab: Sum of Array Elements",
        "module_or_lab": "C Programming / OS Lab",
        "stdin": "4\n10 20 30 40\n",
        "code": (
            "#include <stdio.h>\n"
            "int main() {\n"
            "    int n, x, sum = 0;\n"
            "    if (scanf(\"%d\", &n) != 1) return 0;\n"
            "    for (int i = 0; i < n; i++) {\n"
            "        scanf(\"%d\", &x);\n"
            "        sum += x;\n"
            "    }\n"
            "    printf(\"%d\\n\", sum);\n"
            "    return 0;\n"
            "}\n"
        ),
        "test_cases": [
            {"name": "4 elements sum", "stdin": "4\n10 20 30 40\n", "expected": "100"},
        ],
    },
    "cpp": {
        "title": "C++ Lab: Reverse Vector",
        "module_or_lab": "DSA C++ Practice",
        "stdin": "3\n1 2 3\n",
        "code": (
            "#include <iostream>\n"
            "#include <vector>\n"
            "using namespace std;\n"
            "int main() {\n"
            "    int n; cin >> n;\n"
            "    vector<int> a(n);\n"
            "    for (int i = 0; i < n; i++) cin >> a[i];\n"
            "    for (int i = n - 1; i >= 0; i--) cout << a[i] << (i ? \" \" : \"\\n\");\n"
            "    return 0;\n"
            "}\n"
        ),
        "test_cases": [
            {"name": "Reverse 3 ints", "stdin": "3\n1 2 3\n", "expected": "3 2 1"},
        ],
    },
    "java": {
        "title": "Java Lab: Factorial",
        "module_or_lab": "OOP with Java Lab",
        "stdin": "5\n",
        "code": (
            "import java.util.Scanner;\n"
            "public class Main {\n"
            "    public static void main(String[] args) {\n"
            "        Scanner sc = new Scanner(System.in);\n"
            "        int n = sc.hasNextInt() ? sc.nextInt() : 5;\n"
            "        long f = 1;\n"
            "        for (int i = 2; i <= n; i++) f *= i;\n"
            "        System.out.println(f);\n"
            "    }\n"
            "}\n"
        ),
        "test_cases": [
            {"name": "5!", "stdin": "5\n", "expected": "120"},
        ],
    },
    "sql": {
        "title": "DBMS Lab: Department Average Marks",
        "module_or_lab": "DBMS Lab — GROUP BY & HAVING",
        "stdin": "",
        "code": (
            "CREATE TABLE lab_scores (student_id TEXT, dept TEXT, marks INTEGER);\n"
            "INSERT INTO lab_scores VALUES ('STU1', 'CSE', 88), ('STU2', 'CSE', 92), ('STU3', 'ECE', 76);\n"
            "SELECT dept, ROUND(AVG(marks), 1) AS avg_marks, COUNT(*) AS cnt\n"
            "FROM lab_scores\n"
            "GROUP BY dept\n"
            "ORDER BY avg_marks DESC;\n"
        ),
        "test_cases": [
            {"name": "CSE average 90.0", "stdin": "", "expected": "CSE | 90.0 | 2"},
        ],
    },
    "html_js": {
        "title": "Web Lab: Interactive Counter Widget",
        "module_or_lab": "Web Technology Lab",
        "stdin": "",
        "code": (
            "<div style='font-family:sans-serif;padding:12px;border:1px solid #cbd5e1;border-radius:8px;'>\n"
            "  <h4 style='margin:0 0 8px 0;'>BMSIT Study Timer Counter</h4>\n"
            "  <button onclick=\"document.getElementById('cnt').innerText = Number(document.getElementById('cnt').innerText) + 1\">+1 Topic</button>\n"
            "  <span style='margin-left:10px;'>Completed: <strong id='cnt'>0</strong></span>\n"
            "</div>\n"
        ),
        "test_cases": [],
    },
}


def _make_exec_result(
    *,
    ok: bool,
    status: str,
    stdout: str = "",
    stderr: str = "",
    compiler_stderr: str = "",
    execution_time_ms: float = 0.0,
    backend: str = "none",
    compiler_available: bool = True,
) -> Dict[str, Any]:
    """Build normalized execution response preserving backwards-compatible keys."""
    return {
        "ok": bool(ok),
        "status": str(status),
        "stdout": stdout,
        "program_stdout": stdout,
        "stderr": stderr,
        "compiler_stderr": compiler_stderr,
        "execution_time_ms": round(max(0.0, float(execution_time_ms)), 2),
        "backend": str(backend),
        "compiler_available": bool(compiler_available),
    }


def is_compiler_available(language: str) -> Dict[str, Any]:
    """Check whether a local compiler or configured remote runner is available for `language`."""
    lang = str(language or "").strip().lower()
    compiler_map = {"c": "gcc", "cpp": "g++", "java": "javac"}
    if lang in ("python", "sql", "html_js"):
        return {
            "available": True,
            "binary": lang,
            "compiler_label": SUPPORTED_LANGUAGES.get(lang, lang),
            "message": f"{SUPPORTED_LANGUAGES.get(lang, lang)} sandbox runner is ready.",
        }
    binary_name = compiler_map.get(lang, "")
    binary_path = shutil.which(binary_name) if binary_name else None
    if binary_path and (lang != "java" or shutil.which("java")):
        label = "g++ -std=c++17" if lang == "cpp" else binary_name
        return {
            "available": True,
            "binary": binary_path,
            "compiler_label": label,
            "message": f"Local compiler active ({label}).",
        }
    piston_url = os.getenv("PISTON_API_URL", "").strip()
    if piston_url:
        return {
            "available": True,
            "binary": "piston-api",
            "compiler_label": "Piston Runner",
            "message": "Remote execution configured via PISTON_API_URL.",
        }
    return {
        "available": False,
        "binary": None,
        "compiler_label": binary_name or lang,
        "message": (
            f"Local `{binary_name or lang}` compiler is not installed in this environment "
            "(for example, minimal cloud containers). You can still edit, format, and save your code snippets."
        ),
    }


def _split_sql_statements(sql_script: str) -> List[str]:
    """Split SQL statements cleanly on semicolons outside string literals or line comments."""
    statements: List[str] = []
    buf: List[str] = []
    in_single = False
    in_line_comment = False
    i = 0
    n = len(sql_script)
    while i < n:
        ch = sql_script[i]
        nxt = sql_script[i + 1] if i + 1 < n else ""
        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
        elif not in_single and ch == "-" and nxt == "-":
            in_line_comment = True
            buf.append(ch)
        elif ch == "'":
            buf.append(ch)
            if in_single and nxt == "'":
                buf.append(nxt)
                i += 2
                continue
            in_single = not in_single
        elif ch == ";" and not in_single:
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def _run_python_code(code: str, stdin_text: str, timeout_sec: int = 5) -> Dict[str, Any]:
    """Execute Python code in an isolated temp directory with `-I` and bounded output."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "main.py"
        script_path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=tmpdir,
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            return _make_exec_result(
                ok=(proc.returncode == 0),
                status="completed" if proc.returncode == 0 else "runtime_error",
                stdout=proc.stdout[:8000],
                stderr=proc.stderr[:4000],
                execution_time_ms=elapsed,
                backend="python-local-isolated",
            )
        except subprocess.TimeoutExpired:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return _make_exec_result(
                ok=False,
                status="timeout",
                stderr=f"Execution timed out after {timeout_sec}s.",
                execution_time_ms=elapsed,
                backend="python-local-isolated",
            )


def _sqlite_sandbox_authorizer(
    action: int,
    arg1: Optional[str],
    arg2: Optional[str],
    db_name: Optional[str],
    trigger_name: Optional[str],
) -> int:
    """Block disk file attachment or system PRAGMA tampering inside `:memory:` SQL sandbox."""
    _ = (arg1, arg2, db_name, trigger_name)
    blocked = {sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA}
    if action in blocked:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _run_sql_sandbox(code: str) -> Dict[str, Any]:
    """Execute SQL statements in an isolated, authorizer-guarded in-memory SQLite sandbox."""
    t0 = time.perf_counter()
    conn = sqlite3.connect(":memory:")
    conn.set_authorizer(_sqlite_sandbox_authorizer)
    try:
        statements = _split_sql_statements(code)
        output_lines: List[str] = []
        for stmt in statements:
            cur = conn.execute(stmt)
            if cur.description:
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
                output_lines.append(" | ".join(cols))
                output_lines.append("-" * max(len(output_lines[-1]), 12))
                for r in rows[:100]:
                    output_lines.append(" | ".join("NULL" if v is None else str(v) for v in r))
                output_lines.append("")
        conn.commit()
        elapsed = (time.perf_counter() - t0) * 1000.0
        rendered = "\n".join(output_lines).strip()
        return _make_exec_result(
            ok=True,
            status="completed",
            stdout=rendered if rendered else "SQL executed successfully (0 result rows).",
            execution_time_ms=elapsed,
            backend="sqlite-memory-sandbox",
        )
    except sqlite3.Error as err:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return _make_exec_result(
            ok=False,
            status="sql_error",
            stderr=str(err),
            execution_time_ms=elapsed,
            backend="sqlite-memory-sandbox",
        )
    finally:
        conn.close()


def _run_compiled_local(language: str, code: str, stdin_text: str, timeout_sec: int = 5) -> Optional[Dict[str, Any]]:
    """Compile and execute C (`gcc`), C++ (`g++ -std=c++17`), or Java locally inside a TemporaryDirectory."""
    compiler_map = {"c": "gcc", "cpp": "g++", "java": "javac"}
    compiler = shutil.which(compiler_map.get(language, ""))
    if not compiler:
        return None
    if language == "java" and not shutil.which("java"):
        return None

    backend_label = "g++ -std=c++17" if language == "cpp" else ("gcc" if language == "c" else compiler)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        comp_stderr = ""
        t0 = time.perf_counter()
        try:
            if language in ("c", "cpp"):
                src = tmp_path / ("main.c" if language == "c" else "main.cpp")
                exe = tmp_path / ("main.exe" if os.name == "nt" else "main.out")
                src.write_text(code, encoding="utf-8")
                compile_cmd = (
                    [compiler, "-std=c++17", str(src), "-o", str(exe)]
                    if language == "cpp"
                    else [compiler, str(src), "-o", str(exe)]
                )
                comp = subprocess.run(
                    compile_cmd,
                    capture_output=True,
                    text=True,
                    timeout=max(int(timeout_sec), 10),
                    cwd=tmpdir,
                )
                comp_stderr = (comp.stderr or "")[:4000]
                if comp.returncode != 0:
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    return _make_exec_result(
                        ok=False,
                        status="compile_error",
                        stderr=comp_stderr or "Compilation failed.",
                        compiler_stderr=comp_stderr or "Compilation failed.",
                        execution_time_ms=elapsed,
                        backend=backend_label,
                    )
                run_cmd = [str(exe)]
            else:
                src = tmp_path / "Main.java"
                src.write_text(code, encoding="utf-8")
                comp = subprocess.run(
                    [compiler, str(src)],
                    capture_output=True,
                    text=True,
                    timeout=max(int(timeout_sec), 10),
                    cwd=tmpdir,
                )
                comp_stderr = (comp.stderr or "")[:4000]
                if comp.returncode != 0:
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    return _make_exec_result(
                        ok=False,
                        status="compile_error",
                        stderr=comp_stderr or "Compilation failed.",
                        compiler_stderr=comp_stderr or "Compilation failed.",
                        execution_time_ms=elapsed,
                        backend=backend_label,
                    )
                run_cmd = ["java", "-cp", tmpdir, "Main"]

            run_t0 = time.perf_counter()
            proc = subprocess.run(
                run_cmd,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=tmpdir,
            )
            run_elapsed = (time.perf_counter() - run_t0) * 1000.0
            run_err = (proc.stderr or "")[:4000]
            return _make_exec_result(
                ok=(proc.returncode == 0),
                status="completed" if proc.returncode == 0 else "runtime_error",
                stdout=(proc.stdout or "")[:8000],
                stderr=run_err or ("" if proc.returncode == 0 else f"Process exited with code {proc.returncode}."),
                compiler_stderr=comp_stderr,
                execution_time_ms=run_elapsed,
                backend=backend_label,
            )
        except subprocess.TimeoutExpired:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return _make_exec_result(
                ok=False,
                status="timeout",
                stderr=f"Execution timed out after {timeout_sec}s.",
                compiler_stderr=comp_stderr,
                execution_time_ms=elapsed,
                backend=backend_label,
            )
        except OSError as err:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return _make_exec_result(
                ok=False,
                status="runtime_error",
                stderr=f"Failed to launch local runner: {err}",
                compiler_stderr=comp_stderr,
                execution_time_ms=elapsed,
                backend=backend_label,
            )


def _run_via_piston_if_configured(language: str, code: str, stdin_text: str) -> Optional[Dict[str, Any]]:
    """Use optional PISTON_API_URL if explicitly configured in environment."""
    piston_url = os.getenv("PISTON_API_URL", "").strip()
    if not piston_url:
        return None
    lang_map = {"c": ("c", "10.2.0"), "cpp": ("c++", "10.2.0"), "java": ("java", "15.0.2"), "python": ("python", "3.10.0")}
    lang_name, version = lang_map.get(language, (language, "*"))
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            piston_url.rstrip("/") + "/execute",
            json={"language": lang_name, "version": version, "files": [{"content": code}], "stdin": stdin_text},
            timeout=10,
        )
        resp.raise_for_status()
        payload = resp.json()
        comp_data = payload.get("compile", {})
        data = payload.get("run", {})
        comp_err = str(comp_data.get("stderr", ""))[:4000]
        elapsed = (time.perf_counter() - t0) * 1000.0
        return _make_exec_result(
            ok=int(data.get("code", 1)) == 0,
            status="completed" if int(data.get("code", 1)) == 0 else "runtime_error",
            stdout=str(data.get("stdout", ""))[:8000],
            stderr=str(data.get("stderr", ""))[:4000],
            compiler_stderr=comp_err,
            execution_time_ms=elapsed,
            backend="piston-api",
        )
    except Exception as err:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return _make_exec_result(
            ok=False,
            status="api_error",
            stderr=f"External runner error: {err}",
            execution_time_ms=elapsed,
            backend="piston-api",
        )


def execute_code(language: str, code: str, stdin_text: str = "", timeout_sec: int = 5) -> Dict[str, Any]:
    """Execute code in `language` safely or return structured fallback status."""
    lang = str(language or "python").strip().lower()
    src = str(code or "")
    safe_timeout = max(1, min(int(timeout_sec or 5), 15))
    if not src.strip():
        return _make_exec_result(
            ok=False,
            status="empty",
            stderr="Code editor is empty.",
            backend="none",
        )

    if lang == "python":
        return _run_python_code(src, stdin_text, timeout_sec=safe_timeout)
    if lang == "sql":
        return _run_sql_sandbox(src)
    if lang == "html_js":
        return _make_exec_result(
            ok=True,
            status="preview_ready",
            stdout=src,
            backend="html-sandbox-preview",
        )
    if lang in ("c", "cpp", "java"):
        local_res = _run_compiled_local(lang, src, stdin_text, timeout_sec=safe_timeout)
        if local_res is not None:
            return local_res
        piston_res = _run_via_piston_if_configured(lang, src, stdin_text)
        if piston_res is not None:
            return piston_res
        return _make_exec_result(
            ok=False,
            status="compiler_unavailable",
            stderr=(
                f"Local {SUPPORTED_LANGUAGES.get(lang, lang)} compilation is unavailable because `gcc`/`g++` "
                "is not installed in this host environment (such as cloud containers) and `PISTON_API_URL` is not configured. "
                "You can still write, format, and save your code snippets."
            ),
            compiler_stderr="",
            execution_time_ms=0.0,
            backend="unavailable",
            compiler_available=False,
        )

    return _make_exec_result(
        ok=False,
        status="unsupported",
        stderr=f"Unsupported language '{lang}'.",
        backend="none",
    )


def format_code_snippet(language: str, code: str) -> str:
    """Cleanly format source code (brace indentation for C/C++/Java, whitespace normalization otherwise)."""
    lang = str(language or "").strip().lower()
    raw = str(code or "").replace("\r\n", "\n").replace("\t", "    ")
    lines = [ln.rstrip() for ln in raw.splitlines()]
    if lang not in ("c", "cpp", "java"):
        return "\n".join(lines).strip() + ("\n" if raw.strip() else "")

    formatted: List[str] = []
    indent = 0
    in_block_comment = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if formatted and formatted[-1] != "":
                formatted.append("")
            continue
        if in_block_comment:
            formatted.append(f"{'    ' * indent}{stripped}")
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*") and "*/" not in stripped:
            formatted.append(f"{'    ' * indent}{stripped}")
            in_block_comment = True
            continue
        if stripped.startswith("#"):
            formatted.append(stripped)
            continue

        lead_close = stripped.startswith("}")
        effective_indent = max(0, indent - 1) if lead_close else indent
        if re.match(r"^(public|private|protected)\s*:\s*$", stripped):
            effective_indent = max(0, effective_indent - 1)
        formatted.append(f"{'    ' * effective_indent}{stripped}")

        # Track net brace change outside quotes and line comments
        clean_code = re.sub(r"//.*", "", stripped)
        clean_code = re.sub(r'"(?:\\.|[^"\\])*"', "", clean_code)
        clean_code = re.sub(r"'(?:\\.|[^'\\])*'", "", clean_code)
        opens = clean_code.count("{")
        closes = clean_code.count("}")
        indent = max(0, indent + opens - closes)

    while formatted and formatted[-1] == "":
        formatted.pop()
    return "\n".join(formatted) + ("\n" if formatted else "")


def run_sample_test_cases(language: str, code: str, test_cases: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Run code against a list of `{name, stdin, expected}` test cases."""
    results: List[Dict[str, Any]] = []
    for tc in test_cases:
        res = execute_code(language, code, stdin_text=tc.get("stdin", ""))
        actual = str(res.get("stdout", "")).strip()
        expected = str(tc.get("expected", "")).strip()
        passed = bool(res.get("ok")) and (expected in actual if language == "sql" else actual == expected)
        results.append(
            {
                "name": tc.get("name", "Test Case"),
                "passed": passed,
                "status": res.get("status"),
                "expected": expected,
                "actual": actual,
                "stderr": res.get("stderr", ""),
            }
        )
    return results


def save_code_snippet(
    title: str,
    language: str,
    code_text: str,
    user_id: Optional[int] = None,
    student_id: Optional[str] = None,
    module_or_lab: str = "",
    stdin_text: str = "",
    last_output: str = "",
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """Save a lab/practice code snippet to `code_snippets`."""
    title_clean = str(title or "").strip()
    if not title_clean:
        raise ValueError("Snippet title cannot be blank.")
    lang_clean = str(language or "python").strip().lower()
    if lang_clean not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language '{lang_clean}'.")

    _db.init_db(db_path)
    sql = """
    INSERT INTO code_snippets (
        user_id, student_id, title, language, module_or_lab, code_text, stdin_text, last_output
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
    """
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            sql,
            (
                int(user_id) if user_id is not None else None,
                str(student_id).strip() if student_id and str(student_id).strip() else None,
                title_clean,
                lang_clean,
                str(module_or_lab or "").strip(),
                str(code_text or ""),
                str(stdin_text or ""),
                str(last_output or "")[:4000],
            ),
        )
        return int(cur.lastrowid or 0)


def list_code_snippets(
    user_id: Optional[int] = None,
    student_id: Optional[str] = None,
    language: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """List saved code snippets scoped by `student_id` or `user_id`."""
    _db.init_db(db_path)
    conditions: List[str] = []
    params: List[Any] = []

    if student_id and str(student_id).strip():
        conditions.append("student_id = ?")
        params.append(str(student_id).strip())
    elif user_id is not None:
        conditions.append("user_id = ?")
        params.append(int(user_id))

    if language and str(language).strip() and str(language).strip() != "All":
        conditions.append("language = ?")
        params.append(str(language).strip().lower())

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
    SELECT id, user_id, student_id, title, language, module_or_lab, code_text, stdin_text, last_output, updated_at
    FROM code_snippets
    {where_clause}
    ORDER BY id DESC;
    """
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        return _db.rows_to_dicts(cur)


def delete_code_snippet(
    snippet_id: int,
    student_id: Optional[str] = None,
    user_id: Optional[int] = None,
    is_admin_or_teacher: bool = False,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Delete a saved code snippet with ownership verification."""
    _db.init_db(db_path)
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT id, user_id, student_id FROM code_snippets WHERE id = ? LIMIT 1;", (int(snippet_id),))
        row = cur.fetchone()
        if not row:
            return False
        rec = _db.row_to_dict(row, cur)
        if not is_admin_or_teacher:
            owns_student = student_id and rec.get("student_id") == str(student_id).strip()
            owns_user = user_id is not None and rec.get("user_id") == int(user_id)
            if not (owns_student or owns_user):
                raise PermissionError("Access denied: cannot delete another user's code snippet.")
        cur.execute("DELETE FROM code_snippets WHERE id = ?;", (int(snippet_id),))
        return cur.rowcount > 0


# ---------------------------------------------------------
# Phase 3: Subject-Tailored C / C++ / SQL Coding Templates & `practice_snippets` CRUD
# ---------------------------------------------------------

SUBJECT_CODING_CONFIG: Dict[str, Dict[str, Any]] = {
    "DSA": {
        "languages": ["cpp", "c"],
        "default_language": "cpp",
        "templates": [
            {
                "id": "dsa_ll_cpp",
                "title": "Linked List Insertion & Traversal (C++)",
                "language": "cpp",
                "module_name": "Module 1: Linked Lists",
                "stdin": "4\n10 20 30 40\n",
                "code": (
                    "#include <iostream>\n"
                    "using namespace std;\n\n"
                    "struct Node {\n"
                    "    int data;\n"
                    "    Node* next;\n"
                    "    explicit Node(int val) : data(val), next(nullptr) {}\n"
                    "};\n\n"
                    "Node* appendNode(Node* head, int val) {\n"
                    "    Node* node = new Node(val);\n"
                    "    if (!head) return node;\n"
                    "    Node* cur = head;\n"
                    "    while (cur->next) cur = cur->next;\n"
                    "    cur->next = node;\n"
                    "    return head;\n"
                    "}\n\n"
                    "int main() {\n"
                    "    int n, x;\n"
                    "    if (!(cin >> n)) return 0;\n"
                    "    Node* head = nullptr;\n"
                    "    for (int i = 0; i < n; ++i) {\n"
                    "        cin >> x;\n"
                    "        head = appendNode(head, x);\n"
                    "    }\n"
                    "    for (Node* cur = head; cur; cur = cur->next) {\n"
                    "        cout << cur->data << (cur->next ? \" -> \" : \" -> NULL\\n\");\n"
                    "    }\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "dsa_bsearch_cpp",
                "title": "Binary Search on Sorted Vector (C++)",
                "language": "cpp",
                "module_name": "Module 2: Searching & Sorting",
                "stdin": "5\n2 4 6 8 10\n8\n",
                "code": (
                    "#include <iostream>\n"
                    "#include <vector>\n"
                    "using namespace std;\n\n"
                    "int binarySearch(const vector<int>& arr, int target) {\n"
                    "    int lo = 0, hi = static_cast<int>(arr.size()) - 1;\n"
                    "    while (lo <= hi) {\n"
                    "        int mid = lo + (hi - lo) / 2;\n"
                    "        if (arr[mid] == target) return mid;\n"
                    "        if (arr[mid] < target) lo = mid + 1;\n"
                    "        else hi = mid - 1;\n"
                    "    }\n"
                    "    return -1;\n"
                    "}\n\n"
                    "int main() {\n"
                    "    int n, target;\n"
                    "    if (!(cin >> n)) return 0;\n"
                    "    vector<int> nums(n);\n"
                    "    for (int i = 0; i < n; ++i) cin >> nums[i];\n"
                    "    cin >> target;\n"
                    "    cout << \"Index: \" << binarySearch(nums, target) << \"\\n\";\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "dsa_stack_queue_cpp",
                "title": "Stack & Queue Balanced Check / BFS Queue (C++)",
                "language": "cpp",
                "module_name": "Module 3: Stacks & Queues",
                "stdin": "3\n10 20 30\n",
                "code": (
                    "#include <iostream>\n"
                    "#include <queue>\n"
                    "#include <stack>\n"
                    "using namespace std;\n\n"
                    "int main() {\n"
                    "    int n, x;\n"
                    "    if (!(cin >> n)) return 0;\n"
                    "    stack<int> st;\n"
                    "    queue<int> q;\n"
                    "    for (int i = 0; i < n; ++i) {\n"
                    "        cin >> x;\n"
                    "        st.push(x);\n"
                    "        q.push(x);\n"
                    "    }\n"
                    "    cout << \"Stack Top (LIFO): \" << st.top() << \" | Queue Front (FIFO): \" << q.front() << \"\\n\";\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "dsa_dp_cpp",
                "title": "Dynamic Programming: 0/1 Knapsack Boilerplate (C++)",
                "language": "cpp",
                "module_name": "Module 4: Dynamic Programming",
                "stdin": "3 50\n10 20 30\n60 100 120\n",
                "code": (
                    "#include <algorithm>\n"
                    "#include <iostream>\n"
                    "#include <vector>\n"
                    "using namespace std;\n\n"
                    "int knapsack01(int cap, const vector<int>& wt, const vector<int>& val) {\n"
                    "    vector<int> dp(cap + 1, 0);\n"
                    "    for (size_t i = 0; i < wt.size(); ++i) {\n"
                    "        for (int w = cap; w >= wt[i]; --w) {\n"
                    "            dp[w] = max(dp[w], dp[w - wt[i]] + val[i]);\n"
                    "        }\n"
                    "    }\n"
                    "    return dp[cap];\n"
                    "}\n\n"
                    "int main() {\n"
                    "    int n, W;\n"
                    "    if (!(cin >> n >> W)) return 0;\n"
                    "    vector<int> wt(n), val(n);\n"
                    "    for (int i = 0; i < n; ++i) cin >> wt[i];\n"
                    "    for (int i = 0; i < n; ++i) cin >> val[i];\n"
                    "    cout << \"Max Value: \" << knapsack01(W, wt, val) << \"\\n\";\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "dsa_ll_c",
                "title": "Linked List Insertion & Traversal (C)",
                "language": "c",
                "module_name": "Module 1: Linked Lists",
                "stdin": "4\n10 20 30 40\n",
                "code": (
                    "#include <stdio.h>\n"
                    "#include <stdlib.h>\n\n"
                    "struct Node {\n"
                    "    int data;\n"
                    "    struct Node* next;\n"
                    "};\n\n"
                    "struct Node* insertTail(struct Node* head, int val) {\n"
                    "    struct Node* node = (struct Node*)malloc(sizeof(struct Node));\n"
                    "    node->data = val;\n"
                    "    node->next = NULL;\n"
                    "    if (!head) return node;\n"
                    "    struct Node* cur = head;\n"
                    "    while (cur->next) cur = cur->next;\n"
                    "    cur->next = node;\n"
                    "    return head;\n"
                    "}\n\n"
                    "int main(void) {\n"
                    "    int n, x;\n"
                    "    if (scanf(\"%d\", &n) != 1) return 0;\n"
                    "    struct Node* head = NULL;\n"
                    "    for (int i = 0; i < n; ++i) {\n"
                    "        scanf(\"%d\", &x);\n"
                    "        head = insertTail(head, x);\n"
                    "    }\n"
                    "    for (struct Node* cur = head; cur; cur = cur->next) {\n"
                    "        printf(\"%d%s\", cur->data, cur->next ? \" -> \" : \" -> NULL\\n\");\n"
                    "    }\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "dsa_bsearch_c",
                "title": "Binary Search (C)",
                "language": "c",
                "module_name": "Module 2: Searching & Sorting",
                "stdin": "5\n1 3 5 7 9\n7\n",
                "code": (
                    "#include <stdio.h>\n\n"
                    "int binarySearch(const int a[], int n, int target) {\n"
                    "    int lo = 0, hi = n - 1;\n"
                    "    while (lo <= hi) {\n"
                    "        int mid = lo + (hi - lo) / 2;\n"
                    "        if (a[mid] == target) return mid;\n"
                    "        if (a[mid] < target) lo = mid + 1;\n"
                    "        else hi = mid - 1;\n"
                    "    }\n"
                    "    return -1;\n"
                    "}\n\n"
                    "int main(void) {\n"
                    "    int n, target, arr[128];\n"
                    "    if (scanf(\"%d\", &n) != 1) return 0;\n"
                    "    for (int i = 0; i < n && i < 128; ++i) scanf(\"%d\", &arr[i]);\n"
                    "    scanf(\"%d\", &target);\n"
                    "    printf(\"Index: %d\\n\", binarySearch(arr, n, target));\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "dsa_stack_queue_c",
                "title": "Array Stack & Queue Boilerplate (C)",
                "language": "c",
                "module_name": "Module 3: Stacks & Queues",
                "stdin": "3\n5 15 25\n",
                "code": (
                    "#include <stdio.h>\n"
                    "#define MAXN 64\n\n"
                    "int main(void) {\n"
                    "    int stack[MAXN], top = -1;\n"
                    "    int queue[MAXN], front = 0, rear = 0;\n"
                    "    int n, val;\n"
                    "    if (scanf(\"%d\", &n) != 1) return 0;\n"
                    "    for (int i = 0; i < n && i < MAXN; ++i) {\n"
                    "        scanf(\"%d\", &val);\n"
                    "        stack[++top] = val;\n"
                    "        queue[rear++] = val;\n"
                    "    }\n"
                    "    if (top >= 0 && front < rear) {\n"
                    "        printf(\"Stack Pop=%d Queue Dequeue=%d\\n\", stack[top], queue[front]);\n"
                    "    }\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "dsa_dp_c",
                "title": "Dynamic Programming: Bottom-Up Climbing Stairs (C)",
                "language": "c",
                "module_name": "Module 4: Dynamic Programming",
                "stdin": "6\n",
                "code": (
                    "#include <stdio.h>\n\n"
                    "int main(void) {\n"
                    "    int n, dp[101] = {0};\n"
                    "    if (scanf(\"%d\", &n) != 1 || n < 0 || n > 100) return 0;\n"
                    "    dp[0] = 1; dp[1] = 1;\n"
                    "    for (int i = 2; i <= n; ++i) dp[i] = dp[i - 1] + dp[i - 2];\n"
                    "    printf(\"Ways(%d) = %d\\n\", n, dp[n]);\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
        ],
    },
    "Object-Oriented Programming": {
        "languages": ["cpp", "c"],
        "default_language": "cpp",
        "templates": [
            {
                "id": "oop_class_ctor_cpp",
                "title": "Class & Constructor (Encapsulation in C++)",
                "language": "cpp",
                "module_name": "Module 1: Classes & Constructors",
                "stdin": "",
                "code": (
                    "#include <iostream>\n"
                    "#include <string>\n"
                    "using namespace std;\n\n"
                    "class StudentProfile {\n"
                    "private:\n"
                    "    string name_;\n"
                    "    double cgpa_;\n"
                    "public:\n"
                    "    StudentProfile(string name, double cgpa) : name_(move(name)), cgpa_(cgpa) {}\n"
                    "    void display() const {\n"
                    "        cout << \"Student: \" << name_ << \" | CGPA: \" << cgpa_ << \"\\n\";\n"
                    "    }\n"
                    "};\n\n"
                    "int main() {\n"
                    "    StudentProfile s(\"Aarav Sharma\", 9.15);\n"
                    "    s.display();\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "oop_inherit_virtual_cpp",
                "title": "Inheritance & Virtual Functions (C++)",
                "language": "cpp",
                "module_name": "Module 2: Inheritance & Polymorphism",
                "stdin": "",
                "code": (
                    "#include <iostream>\n"
                    "#include <memory>\n"
                    "using namespace std;\n\n"
                    "class Shape {\n"
                    "public:\n"
                    "    virtual ~Shape() = default;\n"
                    "    virtual double area() const = 0;\n"
                    "};\n\n"
                    "class Rectangle : public Shape {\n"
                    "    double w_, h_;\n"
                    "public:\n"
                    "    Rectangle(double w, double h) : w_(w), h_(h) {}\n"
                    "    double area() const override { return w_ * h_; }\n"
                    "};\n\n"
                    "int main() {\n"
                    "    unique_ptr<Shape> shape = make_unique<Rectangle>(4.0, 5.5);\n"
                    "    cout << \"Polymorphic Area: \" << shape->area() << \"\\n\";\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "oop_operator_overload_cpp",
                "title": "Operator Overloading (Complex Arithmetic in C++)",
                "language": "cpp",
                "module_name": "Module 3: Operator Overloading",
                "stdin": "",
                "code": (
                    "#include <iostream>\n"
                    "using namespace std;\n\n"
                    "class Complex {\n"
                    "    double re_, im_;\n"
                    "public:\n"
                    "    Complex(double re = 0.0, double im = 0.0) : re_(re), im_(im) {}\n"
                    "    Complex operator+(const Complex& rhs) const {\n"
                    "        return Complex(re_ + rhs.re_, im_ + rhs.im_);\n"
                    "    }\n"
                    "    friend ostream& operator<<(ostream& os, const Complex& c) {\n"
                    "        return os << c.re_ << \" + \" << c.im_ << \"i\";\n"
                    "    }\n"
                    "};\n\n"
                    "int main() {\n"
                    "    Complex a(2.0, 3.0), b(1.5, 4.5);\n"
                    "    cout << (a + b) << \"\\n\";\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "oop_templates_cpp",
                "title": "Templates: Generic Max & Box Class (C++)",
                "language": "cpp",
                "module_name": "Module 4: Generic Templates",
                "stdin": "",
                "code": (
                    "#include <iostream>\n"
                    "#include <string>\n"
                    "using namespace std;\n\n"
                    "template <typename T>\n"
                    "class Box {\n"
                    "    T value_;\n"
                    "public:\n"
                    "    explicit Box(T v) : value_(move(v)) {}\n"
                    "    const T& get() const { return value_; }\n"
                    "};\n\n"
                    "template <typename T>\n"
                    "T maxOf(T a, T b) { return (a > b) ? a : b; }\n\n"
                    "int main() {\n"
                    "    Box<string> label(\"Generic OOP\");\n"
                    "    cout << label.get() << \" | max(12, 27) = \" << maxOf(12, 27) << \"\\n\";\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "oop_struct_dispatch_c",
                "title": "Struct + Function Pointer Encapsulation (C)",
                "language": "c",
                "module_name": "Module 1: Modular Data Types in C",
                "stdin": "",
                "code": (
                    "#include <stdio.h>\n\n"
                    "typedef struct {\n"
                    "    int id;\n"
                    "    double score;\n"
                    "    void (*print)(int, double);\n"
                    "} Record;\n\n"
                    "void printRecord(int id, double score) {\n"
                    "    printf(\"Record #%d -> %.1f\\n\", id, score);\n"
                    "}\n\n"
                    "int main(void) {\n"
                    "    Record rec = {101, 89.5, printRecord};\n"
                    "    rec.print(rec.id, rec.score);\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
        ],
    },
    "Database Management Systems": {
        "languages": ["cpp", "c", "sql"],
        "default_language": "cpp",
        "templates": [
            {
                "id": "dbms_btree_node_cpp",
                "title": "B-Tree Node Struct & Sorted Key Search (C++)",
                "language": "cpp",
                "module_name": "Module 3: File Indexing & B-Trees",
                "stdin": "",
                "code": (
                    "#include <iostream>\n"
                    "#include <vector>\n"
                    "using namespace std;\n\n"
                    "struct BTreeNode {\n"
                    "    vector<int> keys;\n"
                    "    vector<BTreeNode*> children;\n"
                    "    bool leaf;\n"
                    "    explicit BTreeNode(bool is_leaf = true) : leaf(is_leaf) {}\n\n"
                    "    int findKeyIndex(int k) const {\n"
                    "        int idx = 0;\n"
                    "        while (idx < static_cast<int>(keys.size()) && keys[idx] < k) ++idx;\n"
                    "        return idx;\n"
                    "    }\n"
                    "};\n\n"
                    "int main() {\n"
                    "    BTreeNode root(true);\n"
                    "    root.keys = {10, 20, 35, 50};\n"
                    "    int idx = root.findKeyIndex(35);\n"
                    "    cout << \"Key 35 slot index: \" << idx << \"\\n\";\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "dbms_index_file_c",
                "title": "Dense Index Record Lookup Simulation (C)",
                "language": "c",
                "module_name": "Module 3: File Indexing & Hashing",
                "stdin": "",
                "code": (
                    "#include <stdio.h>\n\n"
                    "typedef struct {\n"
                    "    int key;\n"
                    "    long disk_offset;\n"
                    "} IndexEntry;\n\n"
                    "long lookupOffset(const IndexEntry idx[], int n, int key) {\n"
                    "    int lo = 0, hi = n - 1;\n"
                    "    while (lo <= hi) {\n"
                    "        int mid = lo + (hi - lo) / 2;\n"
                    "        if (idx[mid].key == key) return idx[mid].disk_offset;\n"
                    "        if (idx[mid].key < key) lo = mid + 1;\n"
                    "        else hi = mid - 1;\n"
                    "    }\n"
                    "    return -1;\n"
                    "}\n\n"
                    "int main(void) {\n"
                    "    IndexEntry index[] = {{101, 0}, {104, 128}, {109, 256}, {115, 384}};\n"
                    "    printf(\"Disk offset for key 109 = %ld bytes\\n\", lookupOffset(index, 4, 109));\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            {
                "id": "dbms_sql_joins",
                "title": "SQL Multi-Table JOIN & Aggregation Practice",
                "language": "sql",
                "module_name": "Module 2: Relational Algebra & SQL Joins",
                "stdin": "",
                "code": (
                    "CREATE TABLE departments (dept_id INTEGER PRIMARY KEY, dept_name TEXT);\n"
                    "CREATE TABLE courses (course_code TEXT PRIMARY KEY, dept_id INTEGER, credits INTEGER);\n"
                    "INSERT INTO departments VALUES (1, 'CSE'), (2, 'ECE');\n"
                    "INSERT INTO courses VALUES ('CS401', 1, 4), ('CS402', 1, 3), ('EC301', 2, 4);\n"
                    "SELECT d.dept_name, c.course_code, c.credits\n"
                    "FROM courses c\n"
                    "INNER JOIN departments d ON d.dept_id = c.dept_id\n"
                    "ORDER BY c.credits DESC, c.course_code ASC;\n"
                ),
            },
        ],
    },
}


def get_subject_languages(subject: str) -> List[str]:
    """Return ordered practice language keys for `subject` (defaulting to C++ / C / SQL where applicable)."""
    cfg = SUBJECT_CODING_CONFIG.get(str(subject or "").strip(), {})
    langs = cfg.get("languages")
    if isinstance(langs, list) and langs:
        return list(langs)
    return ["cpp", "c"]


def get_subject_templates(subject: str, language: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return subject-specific starter templates optionally filtered by `language`."""
    cfg = SUBJECT_CODING_CONFIG.get(str(subject or "").strip(), {})
    templates = list(cfg.get("templates", []))
    if language and str(language).strip().lower() != "all":
        lang_key = str(language).strip().lower()
        filtered = [t for t in templates if str(t.get("language", "")).lower() == lang_key]
        if filtered:
            return filtered
    return templates


def save_practice_snippet(
    user_email: str,
    subject: str,
    module_name: str,
    title: str,
    language: str,
    code_text: str,
    stdin_text: str = "",
    last_output: str = "",
    snippet_id: Optional[int] = None,
    actor_role: str = "Student",
    db_path: Optional[Union[str, Path]] = None,
    write_audit: bool = True,
) -> Dict[str, Any]:
    """
    Create or revise a personal practice code snippet in `practice_snippets`
    scoped by `user_email`, `subject`, and `module_name`.
    """
    owner = str(user_email or "").strip().lower()
    if not owner:
        raise ValueError("User email is required to save a practice snippet.")
    subj_clean = str(subject or "").strip()
    if not subj_clean:
        raise ValueError("Subject is required.")
    title_clean = str(title or "").strip()
    if not title_clean:
        raise ValueError("Snippet title cannot be blank.")
    lang_clean = str(language or "cpp").strip().lower()
    if lang_clean not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language '{lang_clean}'.")
    code_clean = str(code_text or "")
    if not code_clean.strip():
        raise ValueError("Source code cannot be empty.")

    mod_clean = str(module_name or "").strip()[:200]
    stdin_clean = str(stdin_text or "")[:4000]
    out_clean = str(last_output or "")[:4000]

    _db.init_db(db_path)
    if snippet_id is not None:
        existing = get_practice_snippet(int(snippet_id), db_path=db_path)
        existing_owner = str(existing.get("user_email") or "").strip().lower()
        if actor_role != "Admin" and existing_owner != owner:
            raise PermissionError("Access denied: cannot modify another user's practice snippet.")
        with _db.get_connection(db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                UPDATE practice_snippets
                SET subject = ?, module_name = ?, title = ?, language = ?,
                    code_text = ?, stdin_text = ?, last_output = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?;
                """,
                (subj_clean, mod_clean, title_clean, lang_clean, code_clean, stdin_clean, out_clean, int(snippet_id)),
            )
        target_id = int(snippet_id)
    else:
        with _db.get_connection(db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO practice_snippets (
                    user_email, subject, module_name, title, language,
                    code_text, stdin_text, last_output
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (owner, subj_clean, mod_clean, title_clean, lang_clean, code_clean, stdin_clean, out_clean),
            )
            target_id = int(cur.lastrowid or 0)

    if write_audit:
        _db.log_audit_event(
            actor_username=owner,
            actor_role=actor_role,
            action="Save Practice Snippet",
            target=f"{subj_clean} | {title_clean}",
            details=f"lang={lang_clean} | module={mod_clean or 'General'}",
            db_path=db_path,
        )

    return get_practice_snippet(target_id, db_path=db_path)


def get_practice_snippet(
    snippet_id: int,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Fetch a single `practice_snippets` row by ID."""
    _db.init_db(db_path)
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, user_email, subject, module_name, title, language,
                   code_text, stdin_text, last_output, updated_at
            FROM practice_snippets
            WHERE id = ?
            LIMIT 1;
            """,
            (int(snippet_id),),
        )
        row = cur.fetchone()
    if not row:
        raise LookupError(f"Practice snippet id={snippet_id} not found.")
    return _db.row_to_dict(row, cur)


def list_practice_snippets(
    user_email: Optional[str] = None,
    subject: Optional[str] = None,
    module_name: Optional[str] = None,
    language: Optional[str] = None,
    search_query: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Query `practice_snippets` filtered by user, subject, module, language, and search text."""
    _db.init_db(db_path)
    conditions: List[str] = []
    params: List[Any] = []

    if user_email is not None and str(user_email).strip():
        conditions.append("LOWER(user_email) = LOWER(?)")
        params.append(str(user_email).strip())
    if subject is not None and str(subject).strip() and str(subject).strip() != "All":
        conditions.append("LOWER(subject) = LOWER(?)")
        params.append(str(subject).strip())
    if module_name is not None and str(module_name).strip() and str(module_name).strip() != "All":
        conditions.append("LOWER(module_name) = LOWER(?)")
        params.append(str(module_name).strip())
    if language is not None and str(language).strip() and str(language).strip() != "All":
        conditions.append("LOWER(language) = LOWER(?)")
        params.append(str(language).strip())
    if search_query and str(search_query).strip():
        like = f"%{str(search_query).strip().lower()}%"
        conditions.append("(LOWER(title) LIKE ? OR LOWER(COALESCE(module_name, '')) LIKE ? OR LOWER(code_text) LIKE ?)")
        params.extend([like, like, like])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
    SELECT id, user_email, subject, module_name, title, language,
           code_text, stdin_text, last_output, updated_at
    FROM practice_snippets
    {where_clause}
    ORDER BY updated_at DESC, id DESC;
    """
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        return _db.rows_to_dicts(cur)


def delete_practice_snippet(
    snippet_id: int,
    user_email: Optional[str] = None,
    actor_role: str = "Student",
    db_path: Optional[Union[str, Path]] = None,
    write_audit: bool = True,
) -> bool:
    """Delete a saved practice snippet after verifying ownership."""
    existing = get_practice_snippet(int(snippet_id), db_path=db_path)
    owner = str(existing.get("user_email") or "").strip().lower()
    if user_email is not None and str(user_email).strip():
        actor_clean = str(user_email).strip().lower()
        if actor_role != "Admin" and owner != actor_clean:
            raise PermissionError("Access denied: cannot delete another user's practice snippet.")

    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM practice_snippets WHERE id = ?;", (int(snippet_id),))
        deleted = cur.rowcount > 0

    if deleted and write_audit:
        _db.log_audit_event(
            actor_username=str(user_email or owner or "user").strip(),
            actor_role=actor_role,
            action="Delete Practice Snippet",
            target=f"{existing.get('subject')} | {existing.get('title')}",
            details=f"Removed practice snippet id={snippet_id}",
            db_path=db_path,
        )
    return deleted
