"""
ui/code_editor.py - VS Code-style Multi-Language Code Workspace for Edu Track AI.

Provides theme selection, starter BMSIT lab presets, custom stdin, safe Python/SQL
execution, optional C/C++/Java compiler or Piston runner integration, sample test
case checking, HTML/JS sandboxed preview, and DB snippet persistence.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import streamlit as st
import streamlit.components.v1 as components

try:
    from src.db import resolve_database_config
    from src.resilience import safe_dict, safe_float, safe_get, safe_int
    from src.code_runner import (
        STARTER_TEMPLATES,
        SUPPORTED_LANGUAGES,
        delete_code_snippet,
        delete_practice_snippet,
        execute_code,
        format_code_snippet,
        get_subject_languages,
        get_subject_templates,
        is_compiler_available,
        list_code_snippets,
        list_practice_snippets,
        run_sample_test_cases,
        save_code_snippet,
        save_practice_snippet,
    )
    from ui.components.primitives import empty_state, status_chip
except ImportError:
    from db import resolve_database_config
    from resilience import safe_dict, safe_float, safe_get, safe_int
    from code_runner import (
        STARTER_TEMPLATES,
        SUPPORTED_LANGUAGES,
        delete_code_snippet,
        delete_practice_snippet,
        execute_code,
        format_code_snippet,
        get_subject_languages,
        get_subject_templates,
        is_compiler_available,
        list_code_snippets,
        list_practice_snippets,
        run_sample_test_cases,
        save_code_snippet,
        save_practice_snippet,
    )
    from components.primitives import empty_state, status_chip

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

    pending_ce = st.session_state.pop("ce_pending_hydration", None)
    if isinstance(pending_ce, dict):
        for k_name, v_val in pending_ce.items():
            st.session_state[k_name] = v_val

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
        exec_ms = safe_float(safe_get(last_res, "execution_time_ms", 0.0), 0.0)
        comp_stderr = str(safe_get(last_res, "compiler_stderr", "") or "")
        prog_stdout = str(safe_get(last_res, "program_stdout", safe_get(last_res, "stdout", "")) or "")
        if safe_get(last_res, "status") == "preview_ready":
            components.html(prog_stdout, height=180, scrolling=True)
        elif safe_get(last_res, "ok"):
            st.success(f"Completed (`{safe_get(last_res, 'backend', 'local')}` · {exec_ms:.1f} ms)")
            if comp_stderr:
                st.caption("Compiler Warnings / Diagnostics:")
                st.code(comp_stderr, language="text")
            st.code(prog_stdout or "(no output)", language="text")
        elif safe_get(last_res, "status") == "compiler_unavailable":
            st.warning(safe_get(last_res, "stderr", "Compiler unavailable.") or "Compiler unavailable.")
        else:
            st.error(f"Status: {safe_get(last_res, 'status', 'error')} (`{safe_get(last_res, 'backend', 'local')}` · {exec_ms:.1f} ms)")
            if comp_stderr:
                st.caption("Compiler Diagnostics (`compiler_stderr`):")
                st.code(comp_stderr, language="text")
            if safe_get(last_res, "stderr") and safe_get(last_res, "stderr") != comp_stderr:
                st.code(safe_get(last_res, "stderr", ""), language="text")
            if prog_stdout:
                st.code(prog_stdout, language="text")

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
                        st.session_state["ce_pending_hydration"] = {
                            "ce_last_lang": snip["language"],
                            "ce_language": snip["language"],
                            "ce_code_input": snip["code_text"],
                            "ce_stdin_input": snip.get("stdin_text") or "",
                            "ce_title_input": snip["title"],
                            "ce_module_input": snip.get("module_or_lab") or "",
                        }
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


def _resolve_practice_cache_key(db_path: Optional[Union[str, Path]]) -> str:
    """Build collision-free cache key for active SQLite or PostgreSQL target."""
    try:
        cfg = resolve_database_config(custom_path=db_path)
        return f"{safe_get(cfg, 'backend', 'sqlite')}:{safe_get(cfg, 'masked_url', '')}:{safe_get(cfg, 'sqlite_path', '')}"
    except Exception:
        return str(db_path or "")


@st.cache_data(ttl=60, show_spinner=False)
def _cached_list_practice_snippets(
    cache_key: str,
    user_email: str,
    subject: str,
    language: str,
    search_query: str,
    db_path_str: str,
) -> List[Dict[str, Any]]:
    _ = cache_key
    db_arg = Path(db_path_str) if db_path_str else None
    return list_practice_snippets(
        user_email=user_email,
        subject=subject,
        language=language,
        search_query=search_query,
        db_path=db_arg,
    )


def _clear_practice_snippet_caches() -> None:
    try:
        _cached_list_practice_snippets.clear()
    except Exception:
        pass


def render_subject_coding_workspace(
    subject: str,
    user_email: str,
    user_role: str = "Student",
    uploaded_modules: Optional[List[Dict[str, Any]]] = None,
    db_path: Optional[Union[str, Path]] = None,
    key_prefix: str = "subj_ce",
) -> None:
    """
    Render the Phase 3 C, C++ (and SQL for DBMS) Coding Practice Workspace embedded inside
    **DSA**, **Object-Oriented Programming**, and **Database Management Systems**.
    """
    owner_email = str(user_email or "").strip().lower()
    if not owner_email:
        st.warning("Sign in with an active account to use the C / C++ coding workspace.")
        return

    slug = re.sub(r"[^a-z0-9]+", "_", str(subject or "").lower()).strip("_") or "subject"
    prefix = f"{key_prefix}_{slug}"
    cache_key = _resolve_practice_cache_key(db_path)
    db_path_str = str(Path(db_path).resolve()) if db_path is not None else ""

    lang_key = f"{prefix}_lang"
    theme_key = f"{prefix}_theme"
    code_key = f"{prefix}_code"
    stdin_key = f"{prefix}_stdin"
    title_key = f"{prefix}_title"
    mod_key = f"{prefix}_mod"
    active_id_key = f"{prefix}_active_snippet_id"
    loaded_lang_key = f"{prefix}_loaded_lang"
    res_key = f"{prefix}_exec_result"
    flash_key = f"{prefix}_flash"
    confirm_del_key = f"{prefix}_confirm_del_id"
    pending_key = f"{prefix}_pending_editor"

    pending_payload = st.session_state.pop(pending_key, None)
    if isinstance(pending_payload, dict):
        for p_k, p_v in pending_payload.items():
            st.session_state[p_k] = p_v

    languages = get_subject_languages(subject)
    st.markdown(f"### 💻 {html.escape(subject)} — C & C++ Coding Practice Workspace")

    flash_msg = safe_get(st.session_state, flash_key)
    if flash_msg:
        st.success(str(flash_msg))
        st.session_state.pop(flash_key, None)

    c_lang, c_tpl, c_tpl_btn, c_theme = st.columns([1.2, 1.9, 1.0, 1.0])
    with c_lang:
        sel_lang = st.selectbox(
            "Language",
            languages,
            index=0,
            format_func=lambda k: SUPPORTED_LANGUAGES.get(k, str(k)),
            key=lang_key,
        )

    templates = get_subject_templates(subject, language=sel_lang)
    tpl_titles = [str(safe_get(t, "title", "Starter Template")) for t in templates] or ["Starter Template"]
    with c_tpl:
        sel_tpl_title = st.selectbox(
            "Starter Template",
            tpl_titles,
            key=f"{prefix}_tpl_sel_{sel_lang}",
        )
    selected_tpl = next(
        (t for t in templates if str(safe_get(t, "title", "")) == sel_tpl_title),
        templates[0] if templates else {},
    )
    with c_tpl_btn:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        load_starter_clicked = st.button("📋 Load Template", use_container_width=True, key=f"{prefix}_load_tpl_btn")
    with c_theme:
        sel_theme = st.selectbox("Editor Theme", list(_THEMES.keys()), key=theme_key)

    comp_status = is_compiler_available(sel_lang)
    comp_variant = "success" if safe_get(comp_status, "available", False) else "warning"
    st.markdown(
        status_chip(str(safe_get(comp_status, "message", "")), variant=comp_variant),
        unsafe_allow_html=True,
    )

    if load_starter_clicked or (code_key not in st.session_state) or (safe_get(st.session_state, loaded_lang_key) != sel_lang):
        st.session_state[code_key] = str(safe_get(selected_tpl, "code", "") or "")
        st.session_state[stdin_key] = str(safe_get(selected_tpl, "stdin", "") or "")
        st.session_state[title_key] = str(safe_get(selected_tpl, "title", "") or f"{subject} Practice")
        st.session_state[mod_key] = str(safe_get(selected_tpl, "module_name", "") or "Module 1")
        st.session_state[active_id_key] = None
        st.session_state[loaded_lang_key] = sel_lang
        if load_starter_clicked:
            st.rerun()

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

    uploaded_mod_labels: List[str] = []
    for m in (uploaded_modules or []):
        m_num = safe_int(safe_get(m, "module_number", 0), default=0)
        m_title = str(safe_get(m, "module_title", "") or "").strip()
        if m_title:
            lbl = f"Module {m_num}: {m_title}" if m_num >= 1 else m_title
            if lbl not in uploaded_mod_labels:
                uploaded_mod_labels.append(lbl)

    col_ed, col_io = st.columns([1.75, 1.05], gap="medium")
    with col_ed:
        code_text = st.text_area("Source Code", height=320, key=code_key)
        ed_meta, ed_fmt = st.columns([2.2, 1.0])
        with ed_meta:
            line_count = len((code_text or "").splitlines())
            active_id = safe_get(st.session_state, active_id_key)
            rev_note = f" | Revising saved snippet #{active_id}" if active_id else ""
            st.caption(f"Lines: {line_count} | Language: `{SUPPORTED_LANGUAGES.get(sel_lang, sel_lang)}`{rev_note}")
        with ed_fmt:
            if st.button("🪄 Format Code", use_container_width=True, key=f"{prefix}_fmt_btn"):
                st.session_state[pending_key] = {
                    code_key: format_code_snippet(sel_lang, code_text),
                }
                st.rerun()

    with col_io:
        stdin_text = st.text_area("Custom Stdin", height=110, key=stdin_key)
        title_val = st.text_input("Snippet Title *", key=title_key)
        module_val = st.text_input("Module / Lab Name", key=mod_key)
        picked_uploaded_mod = "(Keep Module Above)"
        if uploaded_mod_labels:
            picked_uploaded_mod = st.selectbox(
                "Or Link Uploaded Module",
                ["(Keep Module Above)"] + uploaded_mod_labels,
                key=f"{prefix}_up_mod_pick",
            )
        effective_module = (
            picked_uploaded_mod
            if picked_uploaded_mod != "(Keep Module Above)"
            else module_val
        )

        run_clicked = st.button("▶ Run Code", type="primary", use_container_width=True, key=f"{prefix}_run_btn")
        active_id = safe_get(st.session_state, active_id_key)
        if active_id:
            sb1, sb2 = st.columns(2)
            with sb1:
                update_clicked = st.button("💾 Update Saved", use_container_width=True, key=f"{prefix}_upd_btn")
            with sb2:
                save_new_clicked = st.button("➕ Save as New", use_container_width=True, key=f"{prefix}_save_new_btn")
        else:
            update_clicked = False
            save_new_clicked = st.button("💾 Save Practice Snippet", use_container_width=True, key=f"{prefix}_save_btn")

    if run_clicked:
        exec_res = execute_code(sel_lang, code_text, stdin_text=stdin_text, timeout_sec=5)
        st.session_state[res_key] = exec_res

    last_res = safe_get(st.session_state, res_key)
    if isinstance(last_res, dict) and last_res:
        st.markdown("#### Execution & Compiler Output")
        status_val = str(safe_get(last_res, "status", "unknown"))
        backend_val = str(safe_get(last_res, "backend", "none"))
        exec_ms = safe_float(safe_get(last_res, "execution_time_ms", 0.0), 0.0)
        comp_stderr = str(safe_get(last_res, "compiler_stderr", "") or "")
        prog_stdout = str(safe_get(last_res, "program_stdout", safe_get(last_res, "stdout", "")) or "")
        run_stderr = str(safe_get(last_res, "stderr", "") or "")

        if status_val == "compiler_unavailable":
            st.warning(run_stderr or "Local C/C++ compiler unavailable.")
        elif safe_get(last_res, "ok", False):
            st.success(f"Completed (`{backend_val}` · {exec_ms:.2f} ms)")
        else:
            st.error(f"Status: `{status_val}` (`{backend_val}` · {exec_ms:.2f} ms)")

        if comp_stderr:
            st.caption("Compiler Stderr (`compiler_stderr`):")
            st.code(comp_stderr, language="text")
        if run_stderr and run_stderr != comp_stderr and status_val != "compiler_unavailable":
            st.caption("Runtime / Error Output:")
            st.code(run_stderr, language="text")
        if status_val != "compiler_unavailable":
            st.caption("Program Stdout (`program_stdout`):")
            st.code(prog_stdout or "(no output)", language="text")

    if update_clicked or save_new_clicked:
        try:
            out_preview = ""
            if isinstance(last_res, dict) and last_res:
                out_preview = str(
                    safe_get(last_res, "program_stdout")
                    or safe_get(last_res, "compiler_stderr")
                    or safe_get(last_res, "stderr")
                    or ""
                )
            saved = save_practice_snippet(
                user_email=owner_email,
                subject=subject,
                module_name=effective_module,
                title=title_val,
                language=sel_lang,
                code_text=code_text,
                stdin_text=stdin_text,
                last_output=out_preview,
                snippet_id=int(active_id) if (update_clicked and active_id) else None,
                actor_role=user_role,
                db_path=db_path,
            )
            _clear_practice_snippet_caches()
            st.session_state[active_id_key] = safe_int(safe_get(saved, "id", 0), default=0) or None
            st.session_state[flash_key] = (
                f"Saved '{safe_get(saved, 'title', title_val)}' ({SUPPORTED_LANGUAGES.get(sel_lang, sel_lang)})."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save practice snippet: {exc}")

    with st.expander(f"📂 Saved {subject} Practice Snippets", expanded=False):
        sf1, sf2 = st.columns([1.1, 2.0])
        with sf1:
            filter_lang = st.selectbox(
                "Filter Language",
                ["All"] + languages,
                format_func=lambda k: "All" if k == "All" else SUPPORTED_LANGUAGES.get(k, k),
                key=f"{prefix}_filter_lang",
            )
        with sf2:
            filter_search = st.text_input(
                "Search Saved Snippets",
                placeholder="Search title, module, or code...",
                key=f"{prefix}_filter_search",
            )

        snippets = _cached_list_practice_snippets(
            cache_key,
            owner_email,
            subject,
            filter_lang,
            filter_search,
            db_path_str,
        )
        if not snippets:
            empty_state(
                "💻",
                f"No saved {subject} practice snippets yet. Edit code above and click Save Practice Snippet.",
            )
            return

        pending_del = safe_get(st.session_state, confirm_del_key)
        for snip in snippets:
            sid = safe_int(safe_get(snip, "id", 0), default=0)
            s_title = str(safe_get(snip, "title", "Untitled") or "Untitled")
            s_lang = str(safe_get(snip, "language", "cpp") or "cpp")
            s_mod = str(safe_get(snip, "module_name", "") or "General")
            s_upd = str(safe_get(snip, "updated_at", "") or "")

            with st.container(border=True):
                sc1, sc2, sc3 = st.columns([3.0, 1.0, 1.0])
                with sc1:
                    card_html = (
                        f"<strong>{html.escape(s_title)}</strong> &nbsp;"
                        f"{status_chip(SUPPORTED_LANGUAGES.get(s_lang, s_lang), variant='brand')} "
                        f"{status_chip(s_mod, variant='info')}"
                        f"<div style='font-size:0.78rem;color:var(--edu-text-muted);margin-top:4px;'>"
                        f"Updated: {html.escape(s_upd)}</div>"
                    )
                    st.markdown(card_html, unsafe_allow_html=True)
                with sc2:
                    if st.button("📂 Load", key=f"{prefix}_load_{sid}", use_container_width=True):
                        st.session_state[pending_key] = {
                            loaded_lang_key: s_lang,
                            lang_key: s_lang,
                            code_key: str(safe_get(snip, "code_text", "") or ""),
                            stdin_key: str(safe_get(snip, "stdin_text", "") or ""),
                            title_key: s_title,
                            mod_key: str(safe_get(snip, "module_name", "") or ""),
                            active_id_key: sid,
                        }
                        st.rerun()
                with sc3:
                    if pending_del == sid:
                        d1, d2 = st.columns(2)
                        with d1:
                            if st.button("✅", key=f"{prefix}_del_yes_{sid}", type="primary", use_container_width=True):
                                delete_practice_snippet(
                                    sid,
                                    user_email=owner_email,
                                    actor_role=user_role,
                                    db_path=db_path,
                                )
                                st.session_state.pop(confirm_del_key, None)
                                if safe_get(st.session_state, active_id_key) == sid:
                                    st.session_state[active_id_key] = None
                                _clear_practice_snippet_caches()
                                st.session_state[flash_key] = f"Deleted snippet '{s_title}'."
                                st.rerun()
                        with d2:
                            if st.button("✖", key=f"{prefix}_del_no_{sid}", use_container_width=True):
                                st.session_state.pop(confirm_del_key, None)
                                st.rerun()
                    else:
                        if st.button("🗑 Delete", key=f"{prefix}_del_req_{sid}", use_container_width=True):
                            st.session_state[confirm_del_key] = sid
                            st.rerun()
