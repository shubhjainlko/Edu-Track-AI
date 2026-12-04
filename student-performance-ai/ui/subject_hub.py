"""
ui/subject_hub.py - Phase 1 Personal 5-Subject Study & Coding Hub UI.

Renders the **My 5 Subjects** workspace view with:
- Top subject selector (`Mathematics`, `Operating Systems`, `Database Management Systems`, `DSA`, `Object-Oriented Programming`)
- Per-subject **Upload Course Module** card/expander (Module Number, Title, Resource Type, File Upload, Quick Notes)
- Filterable module library with file download buttons and two-step delete confirmation
- `@st.cache_data` caching keyed cleanly by active database backend/target
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import streamlit as st

try:
    from src.db import resolve_database_config
    from src.math_hub import (
        MATH_CORE_MODULES,
        MathHubValidationError,
        add_math_formula,
        delete_math_formula,
        list_math_formulas,
        seed_default_math_formulas,
        toggle_formula_important,
    )
    from src.resilience import safe_dict, safe_get, safe_int, tab_error_boundary
    from src.subject_modules import (
        ALLOWED_EXTENSIONS,
        CORE_SUBJECTS,
        EXTENSION_MIME_MAP,
        MODULES_UPLOADS_DIR,
        RESOURCE_TYPES,
        SUBJECT_METADATA,
        SubjectModuleValidationError,
        add_subject_module,
        delete_subject_module,
        get_subject_module_counts,
        get_subject_slug,
        list_subject_modules,
        read_module_file_bytes,
    )
    from ui.code_editor import render_subject_coding_workspace
    from ui.components.primitives import empty_state, section_header, status_chip
    from ui.styles import format_user_error
except ImportError:
    from code_editor import render_subject_coding_workspace
    from db import resolve_database_config
    from math_hub import (
        MATH_CORE_MODULES,
        MathHubValidationError,
        add_math_formula,
        delete_math_formula,
        list_math_formulas,
        seed_default_math_formulas,
        toggle_formula_important,
    )
    from resilience import safe_dict, safe_get, safe_int, tab_error_boundary
    from subject_modules import (
        ALLOWED_EXTENSIONS,
        CORE_SUBJECTS,
        EXTENSION_MIME_MAP,
        MODULES_UPLOADS_DIR,
        RESOURCE_TYPES,
        SUBJECT_METADATA,
        SubjectModuleValidationError,
        add_subject_module,
        delete_subject_module,
        get_subject_module_counts,
        get_subject_slug,
        list_subject_modules,
        read_module_file_bytes,
    )
    from components.primitives import empty_state, section_header, status_chip
    from styles import format_user_error


def _resolve_cache_key(db_path: Optional[Union[str, Path]]) -> str:
    """Build a collision-free cache key representing the active SQLite/PostgreSQL target."""
    try:
        cfg = resolve_database_config(custom_path=db_path)
        return f"{safe_get(cfg, 'backend', 'sqlite')}:{safe_get(cfg, 'masked_url', '')}:{safe_get(cfg, 'sqlite_path', '')}"
    except Exception:
        return str(db_path or "")


@st.cache_data(ttl=60, show_spinner=False)
def _cached_subject_counts(
    cache_key: str,
    user_email: str,
    db_path_str: str,
) -> Dict[str, int]:
    _ = cache_key
    db_arg = Path(db_path_str) if db_path_str else None
    return get_subject_module_counts(user_email=user_email, db_path=db_arg)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_list_subject_modules(
    cache_key: str,
    user_email: str,
    subject: str,
    resource_type: str,
    module_number: Optional[int],
    search_query: str,
    db_path_str: str,
) -> List[Dict[str, Any]]:
    _ = cache_key
    db_arg = Path(db_path_str) if db_path_str else None
    return list_subject_modules(
        subject=subject,
        user_email=user_email,
        resource_type=resource_type,
        module_number=module_number,
        search_query=search_query,
        db_path=db_arg,
    )


def _clear_subject_hub_caches() -> None:
    """Clear only subject-hub caches after upload or delete mutations."""
    try:
        _cached_subject_counts.clear()
        _cached_list_subject_modules.clear()
    except Exception:
        pass


@st.cache_data(ttl=60, show_spinner=False)
def _cached_list_math_formulas(
    cache_key: str,
    user_email: str,
    module_name: str,
    topic: str,
    important_only: bool,
    search_query: str,
    db_path_str: str,
) -> List[Dict[str, Any]]:
    _ = cache_key
    db_arg = Path(db_path_str) if db_path_str else None
    return list_math_formulas(
        user_email=user_email,
        module_name=module_name,
        topic=topic,
        important_only=important_only,
        search_query=search_query,
        db_path=db_arg,
    )


def _clear_math_hub_caches() -> None:
    """Clear cached Mathematics formulas after inserts, updates, or deletes."""
    try:
        _cached_list_math_formulas.clear()
    except Exception:
        pass


def render_mathematics_formula_hub(
    user_email: str,
    user_role: str = "Student",
    db_path: Optional[Union[str, Path]] = None,
    uploaded_math_modules: Optional[List[Dict[str, Any]]] = None,
    key_prefix: str = "math_hub",
) -> None:
    """Render the interactive Mathematics Topic & Formula Hub with LaTeX cards and filters."""
    owner_email = str(user_email or "").strip().lower()
    if not owner_email:
        return

    cache_key = _resolve_cache_key(db_path)
    db_path_str = str(Path(db_path).resolve()) if db_path is not None else ""

    seed_flag_key = f"{key_prefix}_seeded_{owner_email}_{cache_key}"
    if not safe_get(st.session_state, seed_flag_key, False):
        if seed_default_math_formulas(user_email=owner_email, db_path=db_path) > 0:
            _clear_math_hub_caches()
        st.session_state[seed_flag_key] = True

    section_header(
        "Mathematics Topic & Formula Hub",
        "Search theorems, filter by syllabus module or topic, toggle key exam formulas, and add LaTeX cards from your uploaded modules.",
        badge="Phase 2",
    )

    flash_key = f"{key_prefix}_math_flash_msg"
    flash_msg = safe_get(st.session_state, flash_key)
    if flash_msg:
        st.success(str(flash_msg))
        st.session_state.pop(flash_key, None)

    all_formulas = _cached_list_math_formulas(cache_key, owner_email, "All", "All", False, "", db_path_str)
    distinct_modules = sorted({str(safe_get(f, "module_name", "")) for f in all_formulas if safe_get(f, "module_name")})
    distinct_topics = sorted({str(safe_get(f, "topic", "")) for f in all_formulas if safe_get(f, "topic")})
    imp_total = sum(1 for f in all_formulas if bool(safe_get(f, "is_important", False)))

    mk1, mk2, mk3 = st.columns(3)
    mk1.metric("Formulas Indexed", len(all_formulas))
    mk2.metric("⭐ Important Starred", imp_total)
    mk3.metric("Modules Covered", len(distinct_modules))

    linked_options: List[str] = []
    for mod in (uploaded_math_modules or []):
        m_num = safe_int(safe_get(mod, "module_number", 0), default=0)
        m_title = str(safe_get(mod, "module_title", "") or "").strip()
        if m_title:
            label = f"Module {m_num}: {m_title}" if m_num >= 1 else m_title
            if label not in linked_options:
                linked_options.append(label)
    for base_mod in MATH_CORE_MODULES:
        if base_mod not in linked_options:
            linked_options.append(base_mod)
    for stored_mod in distinct_modules:
        if stored_mod not in linked_options:
            linked_options.append(stored_mod)

    with st.expander("➕ Add Custom Formula / Theorem from Module", expanded=False):
        with tab_error_boundary("Add Custom Math Formula", context="ui.subject_hub.math_add"):
            with st.form(f"{key_prefix}_add_math_formula_form", clear_on_submit=True):
                mc1, mc2 = st.columns(2)
                with mc1:
                    picked_module = st.selectbox(
                        "Linked Course Module *",
                        linked_options or list(MATH_CORE_MODULES),
                        key=f"{key_prefix}_math_mod_pick",
                    )
                    custom_module = st.text_input(
                        "Or Custom Module Name (optional)",
                        placeholder="Overrides dropdown if entered (e.g. Module 4: Vector Calculus)",
                        key=f"{key_prefix}_math_mod_custom",
                    )
                with mc2:
                    topic_in = st.text_input(
                        "Topic *",
                        placeholder="e.g. Eigenvalues & Determinants, Taylor Series, Bayes' Theorem",
                        key=f"{key_prefix}_math_topic_in",
                    )
                    title_in = st.text_input(
                        "Formula / Theorem Title *",
                        placeholder="e.g. Cayley-Hamilton Theorem",
                        key=f"{key_prefix}_math_title_in",
                    )

                latex_in = st.text_area(
                    "LaTeX Expression *",
                    placeholder=r"e.g. p(\lambda) = \det(\lambda I - A) = 0 \implies p(A) = 0",
                    height=85,
                    key=f"{key_prefix}_math_latex_in",
                )
                expl_in = st.text_area(
                    "Plain-English Intuition",
                    placeholder="Concise intuition: when to apply it, geometric meaning, and exam tips...",
                    height=85,
                    key=f"{key_prefix}_math_expl_in",
                )
                imp_in = st.checkbox(
                    "⭐ Mark as Important Formula",
                    value=False,
                    key=f"{key_prefix}_math_imp_in",
                )

                if st.form_submit_button("Save Formula to Math Hub", type="primary", use_container_width=True):
                    target_module = str(custom_module or "").strip() or str(picked_module or "").strip()
                    try:
                        created_f = add_math_formula(
                            user_email=owner_email,
                            module_name=target_module,
                            topic=topic_in,
                            formula_title=title_in,
                            latex_expression=latex_in,
                            plain_explanation=expl_in,
                            is_important=bool(imp_in),
                            db_path=db_path,
                            actor_role=user_role,
                        )
                        _clear_math_hub_caches()
                        st.session_state[flash_key] = (
                            f"Saved formula '{safe_get(created_f, 'formula_title', title_in)}' under '{target_module}'."
                        )
                        st.rerun()
                    except MathHubValidationError as val_err:
                        st.error(str(val_err))
                    except Exception as exc:
                        st.error(format_user_error(exc))

    fc1, fc2, fc3, fc4 = st.columns([1.3, 1.3, 1.8, 1.2])
    with fc1:
        selected_mod = st.selectbox(
            "Filter by Module",
            ["All"] + distinct_modules,
            key=f"{key_prefix}_math_filter_mod",
        )
    with fc2:
        topic_candidates = sorted(
            {
                str(safe_get(f, "topic", ""))
                for f in all_formulas
                if safe_get(f, "topic")
                and (selected_mod == "All" or str(safe_get(f, "module_name", "")) == selected_mod)
            }
        ) or distinct_topics
        selected_topic = st.selectbox(
            "Filter by Topic",
            ["All"] + topic_candidates,
            key=f"{key_prefix}_math_filter_topic",
        )
    with fc3:
        math_search = st.text_input(
            "Search Formulas, LaTeX or Intuition",
            placeholder="e.g. bayes, eigenvalue, taylor, integrating factor...",
            key=f"{key_prefix}_math_search",
        )
    with fc4:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        important_only = bool(
            st.toggle(
                "⭐ Important Formulas Only",
                value=False,
                key=f"{key_prefix}_math_imp_only",
            )
        )

    filtered_formulas = _cached_list_math_formulas(
        cache_key,
        owner_email,
        selected_mod,
        selected_topic,
        important_only,
        math_search,
        db_path_str,
    )

    if not filtered_formulas:
        empty_state(
            "📐",
            "No mathematics formulas match your active filters. Try clearing search/filters or add a custom formula above.",
        )
        return

    for item in filtered_formulas:
        f_id = safe_int(safe_get(item, "id", 0), default=0)
        f_mod = str(safe_get(item, "module_name", "General Math") or "General Math")
        f_topic = str(safe_get(item, "topic", "Core Concept") or "Core Concept")
        f_title = str(safe_get(item, "formula_title", "Formula") or "Formula")
        f_latex = str(safe_get(item, "latex_expression", "") or "")
        f_expl = str(safe_get(item, "plain_explanation", "") or "").strip()
        f_imp = bool(safe_get(item, "is_important", False))

        with st.container(border=True):
            imp_chip = status_chip("Important", variant="warning") if f_imp else ""
            header_html = (
                '<div style="display:flex;justify-content:space-between;align-items:center;'
                'flex-wrap:wrap;gap:8px;margin-bottom:6px;">'
                f'<div style="font-weight:700;font-size:1.0rem;">{html.escape(f_title)}</div>'
                f'<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">'
                f'{imp_chip}'
                f'{status_chip(f_mod, variant="brand")}'
                f'{status_chip(f_topic, variant="info")}'
                '</div></div>'
            )
            st.markdown(header_html, unsafe_allow_html=True)
            if f_latex:
                st.latex(f_latex)
            if f_expl:
                st.markdown(
                    '<div style="font-size:0.9rem;color:var(--edu-text-muted);margin:4px 0 8px 0;">'
                    f'<strong>Intuition:</strong> {html.escape(f_expl)}</div>',
                    unsafe_allow_html=True,
                )

            ac1, ac2, _ = st.columns([1.4, 1.0, 2.6])
            with ac1:
                star_label = "★ Unstar Important" if f_imp else "⭐ Mark Important"
                if st.button(
                    star_label,
                    key=f"{key_prefix}_math_star_{f_id}",
                    use_container_width=True,
                ):
                    toggle_formula_important(
                        f_id,
                        user_email=owner_email,
                        actor_role=user_role,
                        db_path=db_path,
                    )
                    _clear_math_hub_caches()
                    st.rerun()
            with ac2:
                if st.button(
                    "🗑 Remove",
                    key=f"{key_prefix}_math_del_{f_id}",
                    use_container_width=True,
                ):
                    delete_math_formula(
                        f_id,
                        user_email=owner_email,
                        actor_role=user_role,
                        db_path=db_path,
                    )
                    _clear_math_hub_caches()
                    st.session_state[flash_key] = f"Removed formula '{f_title}'."
                    st.rerun()


def render_my_five_subjects_view(
    user_email: str,
    user_role: str = "Student",
    db_path: Optional[Union[str, Path]] = None,
    upload_root: Union[str, Path] = MODULES_UPLOADS_DIR,
    key_prefix: str = "subject_hub",
) -> None:
    """Render the **My 5 Subjects** workspace view for organizing and filtering course modules."""
    owner_email = str(user_email or "").strip().lower()
    if not owner_email:
        st.warning("Sign in with an active user account to access your Personal 5-Subject Hub.")
        return

    cache_key = _resolve_cache_key(db_path)
    db_path_str = str(Path(db_path).resolve()) if db_path is not None else ""

    section_header(
        "My 5 Subjects — Study & Course Module Hub",
        "Upload syllabus modules, formula sheets, lab manuals, and quick notes cleanly per core subject.",
        badge="Phase 1",
    )

    flash_key = f"{key_prefix}_flash_msg"
    flash_msg = safe_get(st.session_state, flash_key)
    if flash_msg:
        st.success(str(flash_msg))
        st.session_state.pop(flash_key, None)

    counts = safe_dict(_cached_subject_counts(cache_key, owner_email, db_path_str))
    metric_cols = st.columns(len(CORE_SUBJECTS))
    for col, subj in zip(metric_cols, CORE_SUBJECTS):
        meta = safe_dict(safe_get(SUBJECT_METADATA, subj, {}))
        subj_cnt = safe_int(safe_get(counts, subj, 0), default=0)
        with col:
            st.metric(
                f"{safe_get(meta, 'icon', '📘')} {safe_get(meta, 'short_code', subj)}",
                f"{subj_cnt} module{'s' if subj_cnt != 1 else ''}",
            )

    selected_subject = st.radio(
        "Select Core Subject",
        list(CORE_SUBJECTS),
        horizontal=True,
        key=f"{key_prefix}_subject_selector",
    )
    subj_meta = safe_dict(safe_get(SUBJECT_METADATA, selected_subject, {}))
    subj_slug = get_subject_slug(selected_subject)
    subj_count = safe_int(safe_get(counts, selected_subject, 0), default=0)

    st.markdown(
        f"""
        <div class="edu-card" style="padding:14px 16px;margin:8px 0 14px 0;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                <div>
                    <div style="font-weight:700;font-size:1.05rem;">
                        {html.escape(str(safe_get(subj_meta, 'icon', '📚')))} {html.escape(str(safe_get(subj_meta, 'display_name', selected_subject)))}
                    </div>
                    <div style="font-size:0.85rem;color:var(--edu-text-muted);margin-top:2px;">
                        {html.escape(str(safe_get(subj_meta, 'description', '')))}
                    </div>
                </div>
                <div>{status_chip(f"dataset/uploads/modules/{subj_slug}/", variant="brand")}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Upload Course Module", expanded=(subj_count == 0)):
        with tab_error_boundary("Upload Course Module", context="ui.subject_hub.upload"):
            with st.form(f"{key_prefix}_upload_form_{subj_slug}", clear_on_submit=True):
                c1, c2, c3 = st.columns([0.9, 2.0, 1.4])
                with c1:
                    mod_num = st.number_input(
                        "Module Number *",
                        min_value=1,
                        max_value=50,
                        value=min(50, max(1, subj_count + 1)),
                        step=1,
                        key=f"{key_prefix}_mod_num_{subj_slug}",
                    )
                with c2:
                    mod_title = st.text_input(
                        "Module Title *",
                        placeholder=f"e.g. Module 1 Foundations for {safe_get(subj_meta, 'short_code', selected_subject)}",
                        key=f"{key_prefix}_mod_title_{subj_slug}",
                    )
                with c3:
                    res_type = st.selectbox(
                        "Resource Type *",
                        list(RESOURCE_TYPES),
                        key=f"{key_prefix}_res_type_{subj_slug}",
                    )

                allowed_types = [ext.lstrip(".") for ext in ALLOWED_EXTENSIONS]
                uploaded_file = st.file_uploader(
                    "Module File (.pdf, .txt, .md, .png, .jpg) *",
                    type=allowed_types,
                    key=f"{key_prefix}_file_{subj_slug}",
                )
                notes_summary = st.text_area(
                    "Quick Notes",
                    placeholder="Key formulas, problem patterns, exam weightage, or quick revision bullets...",
                    height=90,
                    key=f"{key_prefix}_notes_{subj_slug}",
                )

                submitted = st.form_submit_button(
                    f"Save to {selected_subject}",
                    type="primary",
                    use_container_width=True,
                )
                if submitted:
                    if uploaded_file is None:
                        st.error("Please upload a valid module file (.pdf, .txt, .md, .png, .jpg).")
                    else:
                        try:
                            created = add_subject_module(
                                user_email=owner_email,
                                subject=selected_subject,
                                module_number=int(mod_num),
                                module_title=mod_title,
                                resource_type=res_type,
                                file_name=uploaded_file.name,
                                file_bytes=uploaded_file.getvalue(),
                                notes_summary=notes_summary,
                                upload_root=upload_root,
                                db_path=db_path,
                                actor_role=user_role,
                            )
                            _clear_subject_hub_caches()
                            st.session_state[flash_key] = (
                                f"Saved Module {safe_get(created, 'module_number', mod_num)}: "
                                f"'{safe_get(created, 'module_title', mod_title)}' ({selected_subject})."
                            )
                            st.rerun()
                        except SubjectModuleValidationError as val_err:
                            st.error(str(val_err))
                        except Exception as exc:
                            st.error(format_user_error(exc))

    with tab_error_boundary(f"{selected_subject} Library", context="ui.subject_hub.library"):
        all_for_subject = _cached_list_subject_modules(
            cache_key,
            owner_email,
            selected_subject,
            "All",
            None,
            "",
            db_path_str,
        )
        available_mod_nums = sorted(
            {
                safe_int(safe_get(m, "module_number", 0), default=0)
                for m in all_for_subject
                if safe_int(safe_get(m, "module_number", 0), default=0) >= 1
            }
        )

        f1, f2, f3 = st.columns([1.4, 1.1, 1.8])
        with f1:
            filter_type = st.selectbox(
                "Filter by Resource Type",
                ["All"] + list(RESOURCE_TYPES),
                key=f"{key_prefix}_filter_type_{subj_slug}",
            )
        with f2:
            mod_options = ["All"] + [f"Module {n}" for n in available_mod_nums]
            filter_mod_label = st.selectbox(
                "Filter by Module",
                mod_options,
                key=f"{key_prefix}_filter_mod_{subj_slug}",
            )
            filter_mod_num = (
                int(filter_mod_label.replace("Module ", ""))
                if filter_mod_label != "All"
                else None
            )
        with f3:
            search_q = st.text_input(
                "Search Module Title, File or Notes",
                placeholder="e.g. eigenvalues, normalization, deadlock...",
                key=f"{key_prefix}_filter_search_{subj_slug}",
            )

        filtered_modules = _cached_list_subject_modules(
            cache_key,
            owner_email,
            selected_subject,
            filter_type,
            filter_mod_num,
            search_q,
            db_path_str,
        )

        if not filtered_modules:
            empty_state(
                str(safe_get(subj_meta, "icon", "📚")),
                f"No uploaded modules found for {selected_subject}. Use 'Upload Course Module' above to add notes, formula sheets, or lab manuals.",
            )
        else:
            confirm_state_key = f"{key_prefix}_confirm_delete_id"
            pending_delete_id = safe_get(st.session_state, confirm_state_key)

            for mod in filtered_modules:
                mod_id = safe_int(safe_get(mod, "id", 0), default=0)
                m_num = safe_int(safe_get(mod, "module_number", 1), default=1)
                m_title = str(safe_get(mod, "module_title", "Untitled Module") or "Untitled Module")
                m_type = str(safe_get(mod, "resource_type", "Lecture Notes") or "Lecture Notes")
                m_fname = str(safe_get(mod, "file_name", "") or "")
                m_notes = str(safe_get(mod, "notes_summary", "") or "").strip()
                m_created = str(safe_get(mod, "created_at", "") or "")

                with st.container(border=True):
                    c_info, c_dl, c_del = st.columns([3.0, 1.0, 1.1])
                    with c_info:
                        st.markdown(
                            f"**Module {m_num}: {html.escape(m_title)}**  \n"
                            f"`{html.escape(m_type)}` · `{html.escape(m_fname)}` · Added `{html.escape(m_created)}`"
                        )
                        if m_notes:
                            st.caption(f"Notes: {m_notes}")

                    with c_dl:
                        raw_bytes = read_module_file_bytes(mod, upload_root=upload_root)
                        ext = Path(m_fname).suffix.lower() if m_fname else ""
                        if raw_bytes is not None and m_fname:
                            st.download_button(
                                "⬇ Download",
                                data=raw_bytes,
                                file_name=m_fname,
                                mime=EXTENSION_MIME_MAP.get(ext, "application/octet-stream"),
                                key=f"{key_prefix}_dl_{mod_id}",
                                use_container_width=True,
                            )
                        else:
                            st.caption("⚠️ File unavailable on disk")

                    with c_del:
                        if pending_delete_id == mod_id:
                            st.warning("Confirm delete?")
                            dc1, dc2 = st.columns(2)
                            with dc1:
                                if st.button(
                                    "✅ Yes",
                                    key=f"{key_prefix}_confirm_yes_{mod_id}",
                                    type="primary",
                                    use_container_width=True,
                                ):
                                    delete_subject_module(
                                        mod_id,
                                        user_email=owner_email,
                                        actor_role=user_role,
                                        upload_root=upload_root,
                                        db_path=db_path,
                                    )
                                    st.session_state.pop(confirm_state_key, None)
                                    _clear_subject_hub_caches()
                                    st.session_state[flash_key] = f"Deleted Module {m_num}: '{m_title}'."
                                    st.rerun()
                            with dc2:
                                if st.button(
                                    "✖ No",
                                    key=f"{key_prefix}_confirm_no_{mod_id}",
                                    use_container_width=True,
                                ):
                                    st.session_state.pop(confirm_state_key, None)
                                    st.rerun()
                        else:
                            if st.button(
                                "🗑 Delete",
                                key=f"{key_prefix}_del_req_{mod_id}",
                                use_container_width=True,
                            ):
                                st.session_state[confirm_state_key] = mod_id
                                st.rerun()

    if selected_subject == "Mathematics":
        st.markdown("---")
        with tab_error_boundary("Mathematics Topic & Formula Hub", context="ui.subject_hub.math_hub"):
            render_mathematics_formula_hub(
                user_email=owner_email,
                user_role=user_role,
                db_path=db_path,
                uploaded_math_modules=all_for_subject,
                key_prefix=f"{key_prefix}_math",
            )
    elif selected_subject in ("DSA", "Object-Oriented Programming", "Database Management Systems"):
        st.markdown("---")
        with tab_error_boundary(f"{selected_subject} Coding Workspace", context=f"ui.subject_hub.code_{subj_slug}"):
            render_subject_coding_workspace(
                subject=selected_subject,
                user_email=owner_email,
                user_role=user_role,
                uploaded_modules=all_for_subject,
                db_path=db_path,
                key_prefix=f"{key_prefix}_code",
            )
