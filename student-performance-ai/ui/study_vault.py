"""
ui/study_vault.py - AI-Powered Personal Study Vault & Active-Recall Flashcard Deck.

Converts uploaded `.pdf` / `.txt` / `.md` lecture notes and syllabi directly into:
1. Auto-Generated Topic Plans added to `personal_subjects` and the study planner
2. 8-12 Active-Recall Flashcards persisted in `flashcards` for interactive review
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import streamlit as st

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
    from src.integrations.gemini_client import (
        extract_text_from_document_bytes,
        extract_topic_plan_from_text,
        generate_flashcards_from_text,
    )
    from src.learner_profile import list_personal_subjects, upsert_personal_subject
    from src.study_materials import (
        ALLOWED_MATERIAL_TYPES,
        add_study_material,
        delete_study_material,
        list_study_materials,
        read_material_file_bytes,
    )
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
    from integrations.gemini_client import (
        extract_text_from_document_bytes,
        extract_topic_plan_from_text,
        generate_flashcards_from_text,
    )
    from learner_profile import list_personal_subjects, upsert_personal_subject
    from study_materials import (
        ALLOWED_MATERIAL_TYPES,
        add_study_material,
        delete_study_material,
        list_study_materials,
        read_material_file_bytes,
    )


def save_flashcards(
    profile_key: str,
    cards: List[Dict[str, str]],
    material_id: Optional[int] = None,
    subject_name: str = "General",
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> int:
    """Persist generated Q&A flashcards into the `flashcards` table."""
    key = str(profile_key or "local_learner").strip().lower()
    init_db(db_path)
    inserted = 0
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        for c in cards:
            q = str(c.get("question") or "").strip()
            a = str(c.get("answer") or "").strip()
            if not q or not a:
                continue
            subj = str(c.get("subject_name") or subject_name or "General").strip()
            cur.execute(
                """
                INSERT INTO flashcards (profile_key, material_id, subject_name, question, answer, mastered)
                VALUES (?, ?, ?, ?, ?, 0);
                """,
                (key, material_id, subj, q, a),
            )
            inserted += 1
    return inserted


def list_flashcards(
    profile_key: str = "local_learner",
    subject_name: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Retrieve saved flashcards scoped strictly to `profile_key`."""
    key = str(profile_key or "local_learner").strip().lower()
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        if subject_name and subject_name != "All":
            cur.execute(
                "SELECT * FROM flashcards WHERE profile_key = ? AND subject_name = ? ORDER BY id DESC;",
                (key, subject_name),
            )
        else:
            cur.execute(
                "SELECT * FROM flashcards WHERE profile_key = ? ORDER BY id DESC;",
                (key,),
            )
        return rows_to_dicts(cur.fetchall(), cursor=cur)


def toggle_flashcard_mastered(
    card_id: int,
    profile_key: str,
    mastered: bool,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> bool:
    """Update mastered flag on a flashcard owned by `profile_key`."""
    key = str(profile_key or "local_learner").strip().lower()
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE flashcards SET mastered = ? WHERE id = ? AND profile_key = ?;",
            (1 if mastered else 0, int(card_id), key),
        )
        return (cur.rowcount or 0) > 0


def auto_generate_topic_plan_for_material(
    material: Dict[str, Any],
    profile_key: str,
    upload_dir: Optional[Union[str, Path]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    client_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """
    Extract text from `material`, generate topic plan (via Gemini or fallback),
    and insert extracted topics into `personal_subjects`.
    """
    raw_bytes = (
        read_material_file_bytes(material, upload_dir=upload_dir)
        if upload_dir is not None
        else read_material_file_bytes(material)
    )
    if raw_bytes:
        text = extract_text_from_document_bytes(str(material.get("file_name") or "notes.txt"), raw_bytes)
    else:
        text = f"{material.get('title', '')}\n{material.get('tags', '')}".strip()

    subj_hint = str(material.get("subject") or "General").strip()
    extracted = extract_topic_plan_from_text(text, subject_hint=subj_hint, client_factory=client_factory)
    added_subjects: List[Dict[str, Any]] = []
    for item in extracted.get("topics", []):
        saved = upsert_personal_subject(
            profile_key=profile_key,
            subject_name=item["subject_name"],
            topic_focus=f"{item['topic_focus']} (~{item['estimated_hours']}h)",
            baseline_score=60.0,
            target_score=85.0,
            priority_weight=int(item["priority_weight"]),
            db_path=db_path,
        )
        added_subjects.append(saved)

    return {
        "source": extracted.get("source", "fallback"),
        "added_count": len(added_subjects),
        "subjects": added_subjects,
    }


def generate_flashcards_for_material(
    material: Dict[str, Any],
    profile_key: str,
    count: int = 10,
    upload_dir: Optional[Union[str, Path]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    client_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """
    Extract text from `material`, generate 8-12 active-recall flashcards,
    and persist them in `flashcards`.
    """
    raw_bytes = (
        read_material_file_bytes(material, upload_dir=upload_dir)
        if upload_dir is not None
        else read_material_file_bytes(material)
    )
    if raw_bytes:
        text = extract_text_from_document_bytes(str(material.get("file_name") or "notes.txt"), raw_bytes)
    else:
        text = f"{material.get('title', '')}\n{material.get('tags', '')}".strip()

    subj_hint = str(material.get("subject") or "General").strip()
    gen = generate_flashcards_from_text(text, subject_hint=subj_hint, count=count, client_factory=client_factory)
    saved_cnt = save_flashcards(
        profile_key=profile_key,
        cards=gen.get("flashcards", []),
        material_id=int(material["id"]) if material.get("id") is not None else None,
        subject_name=subj_hint,
        db_path=db_path,
    )
    return {
        "source": gen.get("source", "fallback"),
        "saved_count": saved_cnt,
        "flashcards": gen.get("flashcards", []),
    }


def render_study_vault_view(
    profile: Dict[str, Any],
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> None:
    """Render the interactive Study Vault (upload, 1-click AI topic plan & flashcards, and flip deck)."""
    profile_key = str(profile.get("profile_key") or "local_learner").strip().lower()
    subj_names = [str(s.get("subject_name")) for s in list_personal_subjects(profile_key=profile_key, db_path=db_path)]

    with st.form("study_vault_upload_form", clear_on_submit=True):
        v_c1, v_c2 = st.columns(2)
        with v_c1:
            u_title = st.text_input("Resource Title", placeholder="e.g., Operating Systems Syllabus / Lecture 4")
            u_subj = (
                st.selectbox("Tag Personal Subject", subj_names + ["General"], key="sv_subj_tag")
                if subj_names
                else st.text_input("Subject", value="General", key="sv_subj_txt")
            )
        with v_c2:
            u_type = st.selectbox("Material Type", list(ALLOWED_MATERIAL_TYPES), key="sv_mat_type")
            u_tags = st.text_input("Topic Tags (comma-separated)", placeholder="e.g., Deadlocks, Scheduling")
        u_file = st.file_uploader("Upload Syllabus / Lecture Notes (.pdf, .txt, .md)", type=["pdf", "txt", "md", "png", "jpg"])
        u_url = st.text_input("Or Reference Link (https://...)", placeholder="https://drive.google.com/...")

        if st.form_submit_button("Save to My Study Vault", type="primary", use_container_width=True):
            try:
                add_study_material(
                    title=u_title,
                    semester=1,
                    subject=u_subj or "General",
                    module_name="Personal Vault",
                    material_type=u_type,
                    tags=u_tags,
                    uploaded_by=profile_key,
                    file_name=u_file.name if u_file else None,
                    mime_type=u_file.type if u_file else None,
                    file_bytes=u_file.getvalue() if u_file else None,
                    external_url=u_url or None,
                    db_path=db_path,
                    actor_role="Learner",
                    write_audit=False,
                )
                st.toast("Saved to My Study Vault!", icon="🗂️")
                st.rerun()
            except Exception as err:
                st.warning(f"Could not save material: {err}")

    all_mats = list_study_materials(db_path=db_path)
    mats = [m for m in all_mats if str(m.get("uploaded_by") or "").strip().lower() == profile_key]

    if mats:
        st.markdown("##### 📚 Saved Study Vault Files & 1-Click AI Actions")
        for m in mats[:15]:
            with st.container(border=True):
                h_l, h_r = st.columns([3.5, 1.2])
                with h_l:
                    st.markdown(
                        f"**{html.escape(str(m.get('title', 'Material')))}** "
                        f"(`{html.escape(str(m.get('subject', '')))}` • {html.escape(str(m.get('material_type', '')))})"
                    )
                    if m.get("external_url"):
                        st.caption(f"Link: {html.escape(str(m['external_url']))}")
                with h_r:
                    f_bytes = read_material_file_bytes(m)
                    if f_bytes is not None:
                        st.download_button(
                            "Download",
                            data=f_bytes,
                            file_name=str(m.get("file_name") or "notes.pdf"),
                            mime=str(m.get("mime_type") or "application/pdf"),
                            key=f"sv_dl_{m['id']}",
                            use_container_width=True,
                        )

                a1, a2, a3 = st.columns([1.4, 1.4, 0.8])
                with a1:
                    if st.button("🗓️ Auto-Generate Topic Plan", key=f"sv_plan_{m['id']}", use_container_width=True):
                        plan_res = auto_generate_topic_plan_for_material(m, profile_key=profile_key, db_path=db_path)
                        st.toast(f"Added {plan_res['added_count']} topic(s) to your study planner!", icon="🗓️")
                        st.rerun()
                with a2:
                    if st.button("🃏 Generate Flashcards", key=f"sv_cards_{m['id']}", use_container_width=True):
                        fc_res = generate_flashcards_for_material(m, profile_key=profile_key, count=10, db_path=db_path)
                        st.toast(f"Generated {fc_res['saved_count']} active-recall flashcards!", icon="🃏")
                        st.rerun()
                with a3:
                    if st.button("Delete", key=f"sv_del_{m['id']}", use_container_width=True):
                        if str(m.get("uploaded_by") or "").strip().lower() == profile_key:
                            delete_study_material(int(m["id"]), db_path=db_path, actor_role="Admin")
                            st.rerun()
    else:
        st.caption("Your Study Vault is empty. Upload a `.pdf`, `.txt`, `.md`, or link above.")

    # Flip-Style Active-Recall Flashcard Review Deck
    st.divider()
    st.markdown("##### 🃏 Active-Recall Flashcard Deck")
    cards = list_flashcards(profile_key=profile_key, db_path=db_path)
    if not cards:
        st.caption("Click **Generate Flashcards** on any uploaded file above to build your deck.")
        return

    mastered_cnt = sum(1 for c in cards if int(c.get("mastered", 0)) == 1)
    st.caption(f"Deck Progress: **{mastered_cnt}/{len(cards)}** cards mastered")
    for card in cards[:12]:
        cid = int(card["id"])
        is_mastered = int(card.get("mastered", 0)) == 1
        badge = "✅ Mastered" if is_mastered else "🧠 Review"
        with st.expander(f"{badge} • {card['subject_name']}: {card['question']}", expanded=False):
            st.markdown(f"**Answer:** {html.escape(str(card['answer']))}")
            if st.button(
                "Mark as Needs Review" if is_mastered else "Mark as Mastered ✅",
                key=f"fc_toggle_{cid}",
            ):
                toggle_flashcard_mastered(cid, profile_key=profile_key, mastered=not is_mastered, db_path=db_path)
                st.rerun()
