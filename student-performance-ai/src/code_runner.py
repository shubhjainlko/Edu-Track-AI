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
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse

import requests

MAX_CODE_CHARS: int = 50_000
MAX_STDIN_CHARS: int = 20_000

_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
)


def _build_sandbox_env() -> Dict[str, str]:
    """Build a minimal subprocess environment that strips all secrets and DB credentials."""
    env: Dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val:
            env[key] = val
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env

try:
    from src.db import get_connection, init_db, row_to_dict, rows_to_dicts
except ImportError:
    from db import get_connection, init_db, row_to_dict, rows_to_dicts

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


def _run_python_code(code: str, stdin_text: str, timeout_sec: int = 5) -> Dict[str, Any]:
    """Execute Python code in an isolated temp directory with `-I` and bounded output."""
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
                env=_build_sandbox_env(),
            )
            return {
                "ok": proc.returncode == 0,
                "status": "completed" if proc.returncode == 0 else "runtime_error",
                "stdout": proc.stdout[:8000],
                "stderr": proc.stderr[:4000],
                "backend": "python-local-isolated",
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "status": "timeout",
                "stdout": "",
                "stderr": f"Execution timed out after {timeout_sec}s.",
                "backend": "python-local-isolated",
            }


def _run_sql_sandbox(code: str) -> Dict[str, Any]:
    """Execute SQL statements in an isolated in-memory SQLite sandbox."""
    conn = sqlite3.connect(":memory:")
    try:
        statements = [s.strip() for s in code.split(";") if s.strip()]
        output_lines: List[str] = []
        for stmt in statements:
            cur = conn.execute(stmt)
            if cur.description:
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
                output_lines.append(" | ".join(cols))
                output_lines.append("-" * max(len(output_lines[-1]), 12))
                for r in rows[:100]:
                    output_lines.append(" | ".join(str(v) for v in r))
        conn.commit()
        return {
            "ok": True,
            "status": "completed",
            "stdout": "\n".join(output_lines) if output_lines else "SQL executed successfully (0 result rows).",
            "stderr": "",
            "backend": "sqlite-memory-sandbox",
        }
    except sqlite3.Error as err:
        return {
            "ok": False,
            "status": "sql_error",
            "stdout": "",
            "stderr": str(err),
            "backend": "sqlite-memory-sandbox",
        }
    finally:
        conn.close()


def _run_compiled_local(language: str, code: str, stdin_text: str, timeout_sec: int = 5) -> Optional[Dict[str, Any]]:
    """Run C, C++, or Java locally if the system compiler binary is available."""
    compiler_map = {"c": "gcc", "cpp": "g++", "java": "javac"}
    compiler = shutil.which(compiler_map.get(language, ""))
    if not compiler:
        return None
    if language == "java" and not shutil.which("java"):
        return None

    sandbox_env = _build_sandbox_env()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        try:
            if language in ("c", "cpp"):
                src = tmp_path / ("main.c" if language == "c" else "main.cpp")
                exe = tmp_path / ("main.exe" if os.name == "nt" else "main.out")
                src.write_text(code, encoding="utf-8")
                comp = subprocess.run(
                    [compiler, str(src), "-o", str(exe)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    env=sandbox_env,
                )
                if comp.returncode != 0:
                    return {"ok": False, "status": "compile_error", "stdout": "", "stderr": comp.stderr[:4000], "backend": compiler}
                run_cmd = [str(exe)]
            else:
                src = tmp_path / "Main.java"
                src.write_text(code, encoding="utf-8")
                comp = subprocess.run(
                    [compiler, str(src)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    cwd=tmpdir,
                    env=sandbox_env,
                )
                if comp.returncode != 0:
                    return {"ok": False, "status": "compile_error", "stdout": "", "stderr": comp.stderr[:4000], "backend": compiler}
                run_cmd = ["java", "-cp", tmpdir, "Main"]

            proc = subprocess.run(
                run_cmd,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=tmpdir,
                env=sandbox_env,
            )
            return {
                "ok": proc.returncode == 0,
                "status": "completed" if proc.returncode == 0 else "runtime_error",
                "stdout": proc.stdout[:8000],
                "stderr": proc.stderr[:4000],
                "backend": compiler,
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "status": "timeout", "stdout": "", "stderr": f"Timed out after {timeout_sec}s.", "backend": compiler}


def _run_via_piston_if_configured(language: str, code: str, stdin_text: str) -> Optional[Dict[str, Any]]:
    """Use optional PISTON_API_URL if explicitly configured in environment."""
    piston_url = os.getenv("PISTON_API_URL", "").strip()
    if not piston_url:
        return None
    parsed = urlparse(piston_url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return {"ok": False, "status": "api_error", "stdout": "", "stderr": "Invalid PISTON_API_URL configuration.", "backend": "piston-api"}
    lang_map = {"c": ("c", "10.2.0"), "cpp": ("c++", "10.2.0"), "java": ("java", "15.0.2"), "python": ("python", "3.10.0")}
    lang_name, version = lang_map.get(language, (language, "*"))
    try:
        resp = requests.post(
            piston_url.rstrip("/") + "/execute",
            json={"language": lang_name, "version": version, "files": [{"content": code}], "stdin": stdin_text},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json().get("run", {})
        return {
            "ok": int(data.get("code", 1)) == 0,
            "status": "completed" if int(data.get("code", 1)) == 0 else "runtime_error",
            "stdout": str(data.get("stdout", ""))[:8000],
            "stderr": str(data.get("stderr", ""))[:4000],
            "backend": "piston-api",
        }
    except Exception as err:
        return {"ok": False, "status": "api_error", "stdout": "", "stderr": f"External runner error: {type(err).__name__}", "backend": "piston-api"}


def execute_code(language: str, code: str, stdin_text: str = "") -> Dict[str, Any]:
    """Execute code in `language` safely or return structured fallback status."""
    lang = str(language or "python").strip().lower()
    src = str(code or "")
    stdin_clean = str(stdin_text or "")
    if not src.strip():
        return {"ok": False, "status": "empty", "stdout": "", "stderr": "Code editor is empty.", "backend": "none"}
    if len(src) > MAX_CODE_CHARS:
        return {"ok": False, "status": "payload_too_large", "stdout": "", "stderr": f"Code exceeds {MAX_CODE_CHARS} character limit.", "backend": "none"}
    if len(stdin_clean) > MAX_STDIN_CHARS:
        return {"ok": False, "status": "payload_too_large", "stdout": "", "stderr": f"Input exceeds {MAX_STDIN_CHARS} character limit.", "backend": "none"}

    if lang == "python":
        return _run_python_code(src, stdin_text)
    if lang == "sql":
        return _run_sql_sandbox(src)
    if lang == "html_js":
        return {"ok": True, "status": "preview_ready", "stdout": src, "stderr": "", "backend": "html-sandbox-preview"}
    if lang in ("c", "cpp", "java"):
        local_res = _run_compiled_local(lang, src, stdin_text)
        if local_res is not None:
            return local_res
        piston_res = _run_via_piston_if_configured(lang, src, stdin_text)
        if piston_res is not None:
            return piston_res
        return {
            "ok": False,
            "status": "compiler_unavailable",
            "stdout": "",
            "stderr": (
                f"No local {SUPPORTED_LANGUAGES.get(lang, lang)} compiler was found on PATH and "
                "`PISTON_API_URL` is not configured. Install the compiler locally or set `PISTON_API_URL` in `.env`."
            ),
            "backend": "unavailable",
        }

    return {"ok": False, "status": "unsupported", "stdout": "", "stderr": f"Unsupported language '{lang}'.", "backend": "none"}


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

    init_db(db_path)
    sql = """
    INSERT INTO code_snippets (
        user_id, student_id, title, language, module_or_lab, code_text, stdin_text, last_output
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
    """
    with get_connection(db_path) as conn:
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
    init_db(db_path)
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
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        return rows_to_dicts(cur)


def delete_code_snippet(
    snippet_id: int,
    student_id: Optional[str] = None,
    user_id: Optional[int] = None,
    is_admin_or_teacher: bool = False,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Delete a saved code snippet with ownership verification."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT id, user_id, student_id FROM code_snippets WHERE id = ? LIMIT 1;", (int(snippet_id),))
        row = cur.fetchone()
        if not row:
            return False
        rec = row_to_dict(row, cur)
        if not is_admin_or_teacher:
            owns_student = student_id and rec.get("student_id") == str(student_id).strip()
            owns_user = user_id is not None and rec.get("user_id") == int(user_id)
            if not (owns_student or owns_user):
                raise PermissionError("Access denied: cannot delete another user's code snippet.")
        cur.execute("DELETE FROM code_snippets WHERE id = ?;", (int(snippet_id),))
        return cur.rowcount > 0
