"""
ui/code_editor.py - VS Code-style Multi-Language Code Workspace for Edu Track AI.

Provides theme selection, starter BMSIT lab presets, custom stdin, safe Python/SQL
execution, optional C/C++/Java compiler or Piston runner integration, sample test
case checking, HTML/JS sandboxed preview, and DB snippet persistence.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Optional, Union

import streamlit as st
import streamlit.components.v1 as components

try:
    from src.resilience import safe_dict, safe_get
    from src.code_runner import (
        STARTER_TEMPLATES,
        SUPPORTED_LANGUAGES,
        delete_code_snippet,
        execute_code,
        list_code_snippets,
        run_sample_test_cases,
        save_code_snippet,
    )
except ImportError:
    from resilience import safe_dict, safe_get
    from code_runner import (
        STARTER_TEMPLATES,
        SUPPORTED_LANGUAGES,
        delete_code_snippet,
        execute_code,
        list_code_snippets,
        run_sample_test_cases,
        save_code_snippet,
    )

_THEMES = {
    "VS Dark": {"bg": "#1E1E1E", "fg": "#D4D4D4", "border": "#334155"},
    "Monokai Night": {"bg": "#272822", "fg": "#F8F8F2", "border": "#49483E"},
    "Light Studio": {"bg": "#FFFFFF", "fg": "#0F172A", "border": "#CBD5E1"},
}


def render_code_editor_view(
    db_path: Optional[Union[str, Path]] = None,
    user_id: Optional[int] = None,
    student_id: Optional[str] = None,
    user_role: str = "Student",
) -> None:
    """Render the VS Code-style multi-language code workspace."""
    st.markdown("### 💻 Built-in Code Editor & Multi-Language Lab Runner")
    st.caption(
        "Practice C, C++, Java, Python, SQL, and HTML/JS lab programs. "
        "Python & SQL execute locally in isolated sandboxes; C/C++/Java use local compilers or `PISTON_API_URL` if configured."
    )

    c_top1, c_top2, c_top3 = st.columns([1.4, 1.2, 1.4])
    with c_top1:
        lang_keys = list(SUPPORTED_LANGUAGES.keys())
        sel_lang = st.selectbox(
            "Language",
            lang_keys,
            format_func=lambda k: SUPPORTED_LANGUAGES[k],
            key="ce_language",
        )
    with c_top2:
        sel_theme = st.selectbox("Editor Theme", list(_THEMES.keys()), key="ce_theme")
    with c_top3:
        starter = safe_dict(STARTER_TEMPLATES.get(sel_lang, {}))
        if st.button("Load Lab Starter Preset", use_container_width=True, key="ce_load_starter"):
            st.session_state["ce_code_input"] = safe_get(starter, "code", "")
            st.session_state["ce_stdin_input"] = safe_get(starter, "stdin", "")
            st.session_state["ce_title_input"] = safe_get(starter, "title", "")
            st.session_state["ce_module_input"] = safe_get(starter, "module_or_lab", "")
            st.rerun()

    if "ce_code_input" not in st.session_state or st.session_state.get("ce_last_lang") != sel_lang:
        st.session_state["ce_code_input"] = safe_get(starter, "code", "")
        st.session_state["ce_stdin_input"] = safe_get(starter, "stdin", "")
        st.session_state["ce_title_input"] = safe_get(starter, "title", "")
        st.session_state["ce_module_input"] = safe_get(starter, "module_or_lab", "")
        st.session_state["ce_last_lang"] = sel_lang

    theme_cfg = safe_dict(_THEMES.get(sel_theme, _THEMES["VS Dark"]))
    st.markdown(
        f"""
        <style>
        div[data-testid="stTextArea"] textarea {{
            font-family: 'Cascadia Code', 'Fira Code', Consolas, monospace !important;
            font-size: 0.9rem !important;
            background-color: {theme_cfg['bg']} !important;
            color: {theme_cfg['fg']} !important;
            border: 1px solid {theme_cfg['border']} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    col_ed, col_io = st.columns([1.8, 1.0], gap="medium")
    with col_ed:
        code_text = st.text_area("Source Code", height=310, key="ce_code_input")
        line_count = len((code_text or "").splitlines())
        st.caption(f"Lines: {line_count} | Language: `{SUPPORTED_LANGUAGES[sel_lang]}`")

    with col_io:
        stdin_text = st.text_area("Custom Stdin", height=120, key="ce_stdin_input")
        title_val = st.text_input("Snippet Title", key="ce_title_input")
        module_val = st.text_input("Linked Module / Lab", key="ce_module_input")

        b_run, b_tests = st.columns(2)
        with b_run:
            run_clicked = st.button("▶ Run Code", type="primary", use_container_width=True, key="ce_run_btn")
        with b_tests:
            test_cases = starter.get("test_cases", [])
            tests_clicked = st.button(
                "🧪 Run Sample Tests",
                use_container_width=True,
                disabled=(len(test_cases) == 0),
                key="ce_tests_btn",
            )
        save_clicked = st.button("💾 Save Lab Solution", use_container_width=True, key="ce_save_btn")

    if run_clicked:
        res = execute_code(sel_lang, code_text, stdin_text=stdin_text)
        st.session_state["ce_last_result"] = res

    if tests_clicked and starter.get("test_cases"):
        tc_results = run_sample_test_cases(sel_lang, code_text, starter["test_cases"])
        st.session_state["ce_last_tests"] = tc_results

    last_res = st.session_state.get("ce_last_result")
    if isinstance(last_res, dict) and last_res:
        st.markdown("#### Console Output")
        if safe_get(last_res, "status") == "preview_ready":
            components.html(safe_get(last_res, "stdout", "") or "", height=180, scrolling=True)
        elif safe_get(last_res, "ok"):
            st.success(f"Completed (`{safe_get(last_res, 'backend', 'local')}`)")
            st.code(safe_get(last_res, "stdout") or "(no output)", language="text")
        elif safe_get(last_res, "status") == "compiler_unavailable":
            st.warning(safe_get(last_res, "stderr", "Compiler unavailable.") or "Compiler unavailable.")
        else:
            st.error(f"Status: {safe_get(last_res, 'status', 'error')} (`{safe_get(last_res, 'backend', 'local')}`)")
            if safe_get(last_res, "stderr"):
                st.code(safe_get(last_res, "stderr", ""), language="text")
            if safe_get(last_res, "stdout"):
                st.code(safe_get(last_res, "stdout", ""), language="text")

    last_tests = st.session_state.get("ce_last_tests")
    if last_tests:
        st.markdown("#### Sample Test Case Results")
        for raw_tc in last_tests:
            tc = safe_dict(raw_tc)
            icon = "✅" if safe_get(tc, "passed", False) else "❌"
            st.write(
                f"{icon} **{html.escape(str(safe_get(tc, 'name', 'Test')))}** — Expected: `{safe_get(tc, 'expected', '')}` | Actual: `{safe_get(tc, 'actual', '')}`"
            )

    if save_clicked:
        try:
            out_preview = ""
            if last_res:
                out_preview = str(last_res.get("stdout") or last_res.get("stderr") or "")
            new_id = save_code_snippet(
                title=title_val,
                language=sel_lang,
                code_text=code_text,
                user_id=user_id,
                student_id=student_id,
                module_or_lab=module_val,
                stdin_text=stdin_text,
                last_output=out_preview,
                db_path=db_path,
            )
            st.success(f"Saved snippet (ID #{new_id})!")
            st.cache_data.clear()
        except Exception as exc:
            st.error(f"Could not save snippet: {exc}")

    with st.expander("📂 Saved Lab Code Snippets", expanded=False):
        scoped_sid = student_id if user_role == "Student" else None
        scoped_uid = None if user_role in ("Admin", "Teacher") else user_id
        snippets = list_code_snippets(user_id=scoped_uid, student_id=scoped_sid, db_path=db_path)
        if not snippets:
            st.info("No saved snippets yet.")
        else:
            for snip in snippets[:20]:
                sc1, sc2, sc3 = st.columns([3.0, 1.0, 1.0])
                with sc1:
                    st.write(
                        f"**{html.escape(str(snip['title']))}** · `{snip['language']}` · {html.escape(str(snip.get('module_or_lab') or 'Lab'))}"
                    )
                with sc2:
                    if st.button("Load", key=f"ce_load_{snip['id']}"):
                        st.session_state["ce_last_lang"] = snip["language"]
                        st.session_state["ce_code_input"] = snip["code_text"]
                        st.session_state["ce_stdin_input"] = snip.get("stdin_text") or ""
                        st.session_state["ce_title_input"] = snip["title"]
                        st.session_state["ce_module_input"] = snip.get("module_or_lab") or ""
                        st.rerun()
                with sc3:
                    if st.button("Delete", key=f"ce_del_{snip['id']}"):
                        delete_code_snippet(
                            snip["id"],
                            student_id=student_id,
                            user_id=user_id,
                            is_admin_or_teacher=(user_role in ("Admin", "Teacher")),
                            db_path=db_path,
                        )
                        st.cache_data.clear()
                        st.rerun()
