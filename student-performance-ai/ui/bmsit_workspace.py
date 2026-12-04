"""
ui/bmsit_workspace.py - BMSIT Study & Exam-Prep Workspace and Admin Material Uploader.

Combines:
1. Admin/Faculty PDF & Study Material Uploader (with RBAC, validation, download, delete)
2. Student/Faculty Study Material Repository (highlighting Raghav Bhaiya's Drive, CIE/SEE Papers, Lab Manuals)
3. Lab Exam & GATE Engineering Mathematics Practice Quizzes (MCQ, Numerical, Code Output Trace, Timed Mode)
4. Built-in Code Editor & Multi-Language Runner (`ui/code_editor.py`)
5. Study & Exam-Prep Progress Dashboard
"""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import streamlit as st

try:
    from src.code_runner import SUPPORTED_LANGUAGES, list_code_snippets
    from src.exam_prep import (
        QUIZ_MODES,
        get_quiz_progress_summary,
        grade_quiz_submission,
        list_questions,
        list_quiz_attempts,
        list_topics,
        record_quiz_attempt,
    )
    from src.resilience import safe_dict, safe_float, safe_get, tab_error_boundary
    from src.security.rbac import PERM_MANAGE_ACADEMICS, PERM_SYSTEM_ADMIN, has_permission
    from src.study_materials import (
        ALLOWED_MATERIAL_TYPES,
        add_study_material,
        delete_study_material,
        list_study_materials,
        read_material_file_bytes,
    )
    from ui.code_editor import render_code_editor_view
except ImportError:
    from code_runner import SUPPORTED_LANGUAGES, list_code_snippets
    from exam_prep import (
        QUIZ_MODES,
        get_quiz_progress_summary,
        grade_quiz_submission,
        list_questions,
        list_quiz_attempts,
        list_topics,
        record_quiz_attempt,
    )
    from resilience import safe_dict, safe_float, safe_get, tab_error_boundary
    from security.rbac import PERM_MANAGE_ACADEMICS, PERM_SYSTEM_ADMIN, has_permission
    from study_materials import (
        ALLOWED_MATERIAL_TYPES,
        add_study_material,
        delete_study_material,
        list_study_materials,
        read_material_file_bytes,
    )
    from code_editor import render_code_editor_view


@st.cache_data(ttl=60, show_spinner=False)
def _cached_materials(
    db_path_str: str,
    semester: Optional[int],
    subject: str,
    module_name: str,
    material_type: str,
    tag_query: str,
    search_query: str,
) -> List[Dict[str, Any]]:
    return list_study_materials(
        semester=semester,
        subject=subject,
        module_name=module_name,
        material_type=material_type,
        tag_query=tag_query,
        search_query=search_query,
        db_path=Path(db_path_str),
    )


def render_admin_materials_manager(
    db_path: Optional[Union[str, Path]] = None,
    actor_username: str = "admin",
    actor_role: str = "Admin",
) -> None:
    """Admin/Faculty BMSIT PDF & Study Material Uploader + Inventory Manager."""
    st.markdown("#### 📚 BMSIT Study Materials & PDF Uploader")
    st.caption(
        "Upload PDFs, lecture notes, lab manuals, CIE/SEE test papers, or add Raghav Bhaiya's Drive links. "
        "All uploads validate extension/MIME types, enforce size limits (10 MB), sanitize filenames, and log to `audit_logs`."
    )

    if not (has_permission(actor_role, PERM_SYSTEM_ADMIN) or has_permission(actor_role, PERM_MANAGE_ACADEMICS)):
        st.error("Access denied: Admin or Faculty permission required to manage study materials.")
        return

    with st.form("bmsit_upload_material_form", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            title_in = st.text_input("Material Title *", placeholder="e.g. DSA Module 2 Trees Notes")
            sem_in = st.selectbox("Semester *", list(range(1, 9)), index=2)
        with c2:
            subj_in = st.text_input("Subject *", placeholder="e.g. Data Structures")
            mod_in = st.text_input("Module / Unit *", value="Module 1")
        with c3:
            mtype_in = st.selectbox("Material Type *", list(ALLOWED_MATERIAL_TYPES))
            tags_in = st.text_input("Tags (comma-separated)", placeholder="bmsit, cie, trees, raghav-bhaiya")

        up_col, url_col = st.columns(2)
        with up_col:
            uploaded_file = st.file_uploader(
                "Upload PDF / Study File (optional if URL provided)",
                type=["pdf", "txt", "md", "csv", "py", "c", "cpp", "java", "sql", "docx", "pptx"],
            )
        with url_col:
            ext_url_in = st.text_input(
                "Raghav Bhaiya's Drive / Reference URL (optional)",
                placeholder="https://drive.google.com/...",
            )

        if st.form_submit_button("Save Study Material", type="primary", use_container_width=True):
            try:
                raw_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
                fname = uploaded_file.name if uploaded_file is not None else None
                mime = uploaded_file.type if uploaded_file is not None else None
                new_id = add_study_material(
                    title=title_in,
                    semester=sem_in,
                    subject=subj_in,
                    module_name=mod_in,
                    material_type=mtype_in,
                    uploaded_by=actor_username,
                    tags=tags_in,
                    file_name=fname,
                    mime_type=mime,
                    file_bytes=raw_bytes,
                    external_url=ext_url_in or None,
                    db_path=db_path,
                    actor_role=actor_role,
                )
                st.success(f"Saved material #{new_id}: '{title_in}'")
                st.cache_data.clear()
                st.rerun()
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

    st.markdown("##### Uploaded & Seeded Study Materials")
    f1, f2 = st.columns(2)
    with f1:
        admin_type_filter = st.selectbox("Filter by Type", ["All"] + list(ALLOWED_MATERIAL_TYPES), key="adm_mat_type")
    with f2:
        admin_search = st.text_input("Search Title / Subject / Tags", key="adm_mat_search")

    materials = _cached_materials(
        str(Path(db_path).resolve()) if db_path else "",
        None,
        "All",
        "All",
        admin_type_filter,
        "",
        admin_search,
    )
    if not materials:
        st.info("No study materials match the current filter.")
        return

    for mat in materials:
        with st.container(border=True):
            mc1, mc2, mc3 = st.columns([3.0, 1.0, 0.8])
            with mc1:
                st.markdown(
                    f"**{html.escape(str(mat['title']))}**  \n"
                    f"Sem {mat['semester']} · `{html.escape(str(mat['subject']))}` · "
                    f"{html.escape(str(mat['module_name']))} · **{html.escape(str(mat['material_type']))}**"
                )
                if mat.get("tags"):
                    st.caption(f"Tags: {html.escape(str(mat['tags']))}")
            with mc2:
                fbytes = read_material_file_bytes(mat)
                if fbytes is not None and mat.get("file_name"):
                    st.download_button(
                        "⬇ Download",
                        data=fbytes,
                        file_name=str(mat["file_name"]),
                        mime=str(mat.get("mime_type") or "application/octet-stream"),
                        key=f"adm_dl_{mat['id']}",
                        use_container_width=True,
                    )
                elif mat.get("external_url"):
                    st.link_button("🔗 Open Link", str(mat["external_url"]), use_container_width=True)
            with mc3:
                if st.button("🗑 Delete", key=f"adm_del_mat_{mat['id']}", use_container_width=True):
                    delete_study_material(
                        mat["id"],
                        actor_username=actor_username,
                        actor_role=actor_role,
                        db_path=db_path,
                    )
                    st.cache_data.clear()
                    st.rerun()


def _render_material_repository_tab(db_path: Optional[Union[str, Path]]) -> None:
    st.markdown("### 📚 BMSIT Module & Study Material Repository")
    st.caption(
        "Browse curated **Raghav Bhaiya's Drive** folders, **CIE/SEE Test Papers**, **Lab Manuals**, "
        "and uploaded PDFs filtered by semester, subject, module, and tags."
    )

    all_mats = _cached_materials(str(Path(db_path).resolve()) if db_path else "", None, "All", "All", "All", "", "")
    subjects = ["All"] + sorted({str(m["subject"]) for m in all_mats})
    modules = ["All"] + sorted({str(m["module_name"]) for m in all_mats})

    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        sem_sel = st.selectbox("Semester", ["All"] + list(range(1, 9)), key="repo_sem")
    with fc2:
        subj_sel = st.selectbox("Subject", subjects, key="repo_subj")
    with fc3:
        mod_sel = st.selectbox("Module", modules, key="repo_mod")
    with fc4:
        type_sel = st.selectbox("Material Type", ["All"] + list(ALLOWED_MATERIAL_TYPES), key="repo_type")

    sc1, sc2 = st.columns(2)
    with sc1:
        search_q = st.text_input("Search Title / Subject", key="repo_search")
    with sc2:
        tag_q = st.text_input("Filter by Tag", placeholder="e.g. raghav-bhaiya, cie, gate", key="repo_tag")

    filtered = _cached_materials(
        str(Path(db_path).resolve()) if db_path else "",
        None if sem_sel == "All" else int(sem_sel),
        subj_sel,
        mod_sel,
        type_sel,
        tag_q,
        search_q,
    )

    # Highlight key BMSIT quick collections
    raghav_count = sum(1 for m in all_mats if m["material_type"] == "Raghav Bhaiya's Drive")
    cie_count = sum(1 for m in all_mats if m["material_type"] == "CIE/SEE Test Papers")
    lab_count = sum(1 for m in all_mats if m["material_type"] == "Lab Manuals")
    hc1, hc2, hc3 = st.columns(3)
    hc1.metric("Raghav Bhaiya's Drive", raghav_count)
    hc2.metric("CIE / SEE Test Papers", cie_count)
    hc3.metric("Lab Manuals", lab_count)

    if not filtered:
        st.info("No materials match your filters.")
        return

    for mat in filtered:
        with st.container(border=True):
            c_info, c_act = st.columns([3.2, 1.0])
            with c_info:
                badge = mat["material_type"]
                st.markdown(
                    f"**{html.escape(str(mat['title']))}**  \n"
                    f"Semester {mat['semester']} · `{html.escape(str(mat['subject']))}` · "
                    f"{html.escape(str(mat['module_name']))} · **{html.escape(str(badge))}**"
                )
                if mat.get("tags"):
                    st.caption(f"Tags: {html.escape(str(mat['tags']))}")
            with c_act:
                fbytes = read_material_file_bytes(mat)
                if fbytes is not None and mat.get("file_name"):
                    st.download_button(
                        "⬇ Download PDF/File",
                        data=fbytes,
                        file_name=str(mat["file_name"]),
                        mime=str(mat.get("mime_type") or "application/octet-stream"),
                        key=f"repo_dl_{mat['id']}",
                        use_container_width=True,
                    )
                if mat.get("external_url"):
                    st.link_button("🔗 Open Resource", str(mat["external_url"]), use_container_width=True)


def _render_quiz_practice_tab(
    db_path: Optional[Union[str, Path]],
    student_id: Optional[str],
) -> None:
    st.markdown("### 📝 Practice & Assessment Quizzes (Lab Exams & GATE Engineering Math)")
    st.caption(
        "Practice MCQ, Numerical / Fill-in-the-Blank, and Code Output Trace questions with instant step-by-step solutions."
    )

    qc1, qc2, qc3, qc4 = st.columns([1.3, 1.3, 1.1, 1.0])
    with qc1:
        mode_sel = st.selectbox("Practice Mode", list(QUIZ_MODES), key="quiz_mode_sel")
    with qc2:
        topics = ["All"] + list_topics(mode=mode_sel)
        topic_sel = st.selectbox("Topic", topics, key="quiz_topic_sel")
    with qc3:
        qtype_sel = st.selectbox("Question Type", ["All", "mcq", "numerical", "output_trace"], key="quiz_qtype_sel")
    with qc4:
        timed_mode = st.checkbox("⏱ Timed Practice", value=(mode_sel == "GATE Engineering Math"), key="quiz_timed")

    questions = list_questions(mode=mode_sel, topic=topic_sel, question_type=qtype_sel)
    if not questions:
        st.info("No questions match the selected mode/topic/type.")
        return

    timer_key = f"quiz_start_{mode_sel}_{topic_sel}_{qtype_sel}"
    if timed_mode and timer_key not in st.session_state:
        st.session_state[timer_key] = time.time()

    with st.form("bmsit_quiz_form"):
        answers: Dict[str, Any] = {}
        for idx, q in enumerate(questions, 1):
            st.markdown(f"**Q{idx}. [{q['topic']} · {q['question_type'].upper()}]** {q['prompt']}")
            if q.get("code_snippet"):
                st.code(q["code_snippet"], language="text")
            if q["question_type"] == "mcq":
                answers[q["id"]] = st.radio(
                    f"Select answer for Q{idx}",
                    q["options"],
                    index=None,
                    key=f"ans_{q['id']}",
                    label_visibility="collapsed",
                )
            else:
                answers[q["id"]] = st.text_input(
                    f"Enter answer for Q{idx}",
                    key=f"ans_{q['id']}",
                    placeholder="Enter numerical value or exact stdout...",
                    label_visibility="collapsed",
                )

        submitted = st.form_submit_button("Submit & Grade Quiz", type="primary", use_container_width=True)

    if submitted:
        elapsed = 0.0
        start_ts = st.session_state.get(timer_key)
        if timed_mode and start_ts is not None:
            elapsed = round(max(0.0, time.time() - safe_float(start_ts, time.time())), 1)
            st.session_state[timer_key] = time.time()

        graded = safe_dict(grade_quiz_submission(questions, answers))
        g_score = safe_float(safe_get(graded, "score", 0.0), 0.0)
        g_max = safe_float(safe_get(graded, "max_score", 0.0), 0.0)
        g_acc = safe_float(safe_get(graded, "accuracy_pct", 0.0), 0.0)
        record_quiz_attempt(
            student_id=student_id,
            mode=mode_sel,
            topic=topic_sel,
            score=g_score,
            max_score=g_max,
            accuracy_pct=g_acc,
            duration_sec=elapsed,
            db_path=db_path,
        )
        st.cache_data.clear()

        m1, m2, m3 = st.columns(3)
        m1.metric("Score", f"{g_score:.0f} / {g_max:.0f}")
        m2.metric("Accuracy", f"{g_acc:.1f}%")
        m3.metric("Elapsed Time", f"{elapsed:.1f}s" if timed_mode else "Untimed")

        for raw_item in (safe_get(graded, "breakdown", []) or []):
            item = safe_dict(raw_item)
            is_ok = bool(safe_get(item, "is_correct", False))
            icon = "✅" if is_ok else "❌"
            with st.expander(f"{icon} {safe_get(item, 'topic', 'Topic')} — Your Answer: `{safe_get(item, 'user_answer') or 'Blank'}`", expanded=not is_ok):
                st.write(f"**Correct Answer:** `{safe_get(item, 'correct_answer', '')}`")
                st.info(f"**Step-by-Step Solution:** {safe_get(item, 'explanation', '')}")


def _render_progress_dashboard_tab(
    db_path: Optional[Union[str, Path]],
    student_id: Optional[str],
    user_id: Optional[int],
    user_role: str,
) -> None:
    st.markdown("### 📈 BMSIT Study & Exam-Prep Progress Dashboard")
    scoped_sid = student_id if user_role == "Student" else None
    scoped_uid = None if user_role in ("Admin", "Teacher") else user_id

    materials = list_study_materials(db_path=db_path)
    quiz_summary = safe_dict(get_quiz_progress_summary(student_id=scoped_sid, db_path=db_path))
    attempts = list_quiz_attempts(student_id=scoped_sid, limit=50, db_path=db_path)
    snippets = list_code_snippets(user_id=scoped_uid, student_id=scoped_sid, db_path=db_path)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Study Materials Available", len(materials))
    k2.metric("Quiz Attempts", safe_get(quiz_summary, "total_attempts", 0))
    k3.metric("GATE Math Avg", f"{safe_float(safe_get(quiz_summary, 'gate_avg_pct', 0.0), 0.0):.1f}%")
    k4.metric("Saved Lab Snippets", len(snippets))

    if attempts:
        st.markdown("#### Recent Quiz & GATE Attempts")
        st.dataframe(pd.DataFrame(attempts), use_container_width=True, hide_index=True)
    else:
        st.info("Complete a Lab Exam or GATE Engineering Math quiz to track accuracy and speed over time.")

    if snippets:
        st.markdown("#### Saved Lab Code Snippets")
        snip_filter = st.selectbox(
            "Filter Snippets by Language",
            ["All"] + sorted({str(s["language"]) for s in snippets}),
            key=f"prog_snip_lang_{user_role}",
        )
        shown_snips = snippets if snip_filter == "All" else [s for s in snippets if s["language"] == snip_filter]
        df_snip = pd.DataFrame(shown_snips)[["title", "language", "module_or_lab", "updated_at"]]
        st.dataframe(df_snip, use_container_width=True, hide_index=True)

    if scoped_sid:
        from src.study_habits import get_study_checkins

        notes_rows = [r for r in get_study_checkins(student_id=scoped_sid, db_path=db_path) if r.get("notes")]
        with st.expander(f"🗒️ Personal Study Notes & Quick-Access ({len(notes_rows)} notes)", expanded=False):
            note_q = st.text_input("Filter notes by topic or keyword", key=f"prog_note_q_{scoped_sid}").strip().lower()
            filtered_notes = [
                n for n in notes_rows
                if not note_q or note_q in str(n.get("topic", "")).lower() or note_q in str(n.get("notes", "")).lower()
            ]
            if filtered_notes:
                st.dataframe(
                    pd.DataFrame(filtered_notes)[["checkin_date", "topic", "minutes_studied", "notes"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No matching study notes yet. Add notes in your daily study check-in!")


def render_student_personal_materials_uploader(
    actor_username: str,
    actor_role: str = "Student",
    db_path: Optional[Union[str, Path]] = None,
    key_prefix: str = "stu_mat",
) -> None:
    """Allow any logged-in student (or educator) to upload required PDFs, notes, project files, and URLs."""
    with st.form(f"{key_prefix}_upload_form", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            title_in = st.text_input("Title *", placeholder="e.g. OS Unit 3 Notes / Project Report", key=f"{key_prefix}_title")
            sem_in = st.selectbox("Semester *", list(range(1, 9)), index=3, key=f"{key_prefix}_sem")
        with c2:
            subj_in = st.text_input("Subject / Course *", placeholder="e.g. Operating Systems / Project", key=f"{key_prefix}_subj")
            mod_in = st.text_input("Module / Topic *", value="Module 1", key=f"{key_prefix}_mod")
        with c3:
            mtype_in = st.selectbox("Resource Type *", list(ALLOWED_MATERIAL_TYPES), key=f"{key_prefix}_type")
            tags_in = st.text_input("Tags (comma-separated)", placeholder="notes, project, exam-prep", key=f"{key_prefix}_tags")

        up_col, url_col = st.columns(2)
        with up_col:
            uploaded_file = st.file_uploader(
                "Upload PDF / Project / Study File (optional if URL provided)",
                type=["pdf", "txt", "md", "csv", "py", "c", "cpp", "java", "sql", "docx", "pptx"],
                key=f"{key_prefix}_file",
            )
        with url_col:
            ext_url_in = st.text_input(
                "Reference Drive / Resource URL (optional)",
                placeholder="https://drive.google.com/...",
                key=f"{key_prefix}_url",
            )

        if st.form_submit_button("📤 Save to My Study Resources", type="primary", use_container_width=True):
            try:
                raw_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
                fname = uploaded_file.name if uploaded_file is not None else None
                mime = uploaded_file.type if uploaded_file is not None else None
                new_id = add_study_material(
                    title=title_in,
                    semester=sem_in,
                    subject=subj_in,
                    module_name=mod_in,
                    material_type=mtype_in,
                    uploaded_by=actor_username,
                    tags=tags_in,
                    file_name=fname,
                    mime_type=mime,
                    file_bytes=raw_bytes,
                    external_url=ext_url_in or None,
                    db_path=db_path,
                    actor_role=actor_role,
                )
                st.success(f"Saved resource #{new_id}: '{title_in}'")
                st.cache_data.clear()
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save resource: {exc}")


def render_bmsit_study_workspace(
    db_path: Optional[Union[str, Path]] = None,
    user_role: str = "Student",
    user_id: Optional[int] = None,
    student_id: Optional[str] = None,
    actor_username: str = "user",
) -> None:
    """Main unified Study, PDF & Exam-Prep Workspace for Student, Faculty, and Admin."""
    st.subheader("🎓 Study, PDF & Exam-Prep Workspace")
    st.caption(
        "Upload your required PDFs, project files, and notes, or practice with quizzes and the built-in code runner."
    )
    with st.expander("📤 Feed / Upload My Required PDFs, Notes & Links", expanded=False):
        render_student_personal_materials_uploader(
            actor_username=actor_username,
            actor_role=user_role,
            db_path=db_path,
            key_prefix="ws_personal_mat",
        )

    tab_repo, tab_quiz, tab_code, tab_prog = st.tabs([
        "📚 Study Materials",
        "📝 Lab & GATE Quizzes",
        "💻 Code Editor & Runner",
        "📈 Study Progress",
    ])

    with tab_repo:
        with tab_error_boundary("Study Materials", context="ui.bmsit.materials"):
            _render_material_repository_tab(db_path=db_path)

    with tab_quiz:
        with tab_error_boundary("Lab & GATE Quizzes", context="ui.bmsit.quizzes"):
            _render_quiz_practice_tab(db_path=db_path, student_id=student_id)

    with tab_code:
        with tab_error_boundary("Practice & Code Lab", context="ui.bmsit.code_lab"):
            render_code_editor_view(
                db_path=db_path,
                user_id=user_id,
                student_id=student_id,
                user_role=user_role,
            )

    with tab_prog:
        with tab_error_boundary("Study Progress", context="ui.bmsit.progress"):
            _render_progress_dashboard_tab(
                db_path=db_path,
                student_id=student_id,
                user_id=user_id,
                user_role=user_role,
            )
