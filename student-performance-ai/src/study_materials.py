"""
src/study_materials.py - BMSIT Study Material Repository & Safe Upload Manager.

Provides validated PDF/study-material uploads (with extension/MIME checks, size
limits, filename sanitization, and path-traversal protection), metadata CRUD
backed by SQLite/PostgreSQL (`src/db.py`), curated BMSIT starter seeding
(including Raghav Bhaiya's Drive links, CIE/SEE sample papers, and Lab Manuals),
and audit-trail integration.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse

try:
    from src.db import get_connection, init_db, log_audit_event, row_to_dict, rows_to_dicts
except ImportError:
    from db import get_connection, init_db, log_audit_event, row_to_dict, rows_to_dicts

_PKG_ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = _PKG_ROOT / "dataset" / "uploads" / "materials"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB cap

ALLOWED_MATERIAL_TYPES: Tuple[str, ...] = (
    "Lecture Notes",
    "Raghav Bhaiya's Drive",
    "CIE/SEE Test Papers",
    "Lab Manuals",
    "Formula Sheets",
    "PDF Uploads",
)

ALLOWED_EXTENSIONS: Tuple[str, ...] = (
    ".pdf",
    ".txt",
    ".md",
    ".csv",
    ".py",
    ".c",
    ".cpp",
    ".java",
    ".sql",
    ".docx",
    ".pptx",
)

ALLOWED_MIME_TYPES: Tuple[str, ...] = (
    "application/pdf",
    "text/plain",
    "text/markdown",
    "text/csv",
    "text/x-python",
    "text/x-c",
    "text/x-c++src",
    "text/x-java-source",
    "application/sql",
    "application/octet-stream",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
)


class StudyMaterialValidationError(ValueError):
    """Raised when uploaded file metadata, type, size, or URL fails validation."""


class StudyMaterialNotFoundError(LookupError):
    """Raised when a requested study material ID does not exist."""


def sanitize_filename(filename: str) -> str:
    """
    Sanitize an uploaded filename to prevent path traversal and invalid characters.
    Preserves only a safe basename with an allowed extension.
    """
    raw = str(filename or "").replace("\x00", "").strip()
    if not raw:
        raise StudyMaterialValidationError("Filename cannot be empty.")

    # Reject explicit traversal segments before taking basename
    if ".." in raw.replace("\\", "/").split("/"):
        raise StudyMaterialValidationError("Invalid filename: path traversal is not permitted.")

    base = Path(raw.replace("\\", "/")).name
    if not base or base in (".", ".."):
        raise StudyMaterialValidationError("Invalid filename.")

    stem = Path(base).stem
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise StudyMaterialValidationError(
            f"Unsupported file extension '{ext or '(none)'}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    clean_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not clean_stem:
        clean_stem = "material"
    return f"{clean_stem[:80]}{ext}"


def resolve_safe_upload_path(
    file_name: str,
    upload_dir: Union[str, Path] = UPLOADS_DIR,
) -> Path:
    """Resolve an upload path strictly inside `upload_dir` (blocking path traversal)."""
    base_dir = Path(upload_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(file_name)
    candidate = (base_dir / safe_name).resolve()
    if not candidate.is_relative_to(base_dir):
        raise StudyMaterialValidationError("Unsafe file destination outside uploads directory.")
    return candidate


def validate_external_url(url: Optional[str]) -> Optional[str]:
    """Validate optional external resource URL (only http/https permitted)."""
    if url is None or not str(url).strip():
        return None
    cleaned = str(url).strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise StudyMaterialValidationError(
            "External URL must start with http:// or https:// and include a valid host."
        )
    return cleaned


def validate_upload_payload(
    file_name: str,
    mime_type: Optional[str],
    raw_bytes: bytes,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Tuple[str, str]:
    """
    Validate uploaded file name, MIME type, byte size, and PDF magic bytes.
    Returns `(sanitized_filename, normalized_mime_type)`.
    """
    safe_name = sanitize_filename(file_name)
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise StudyMaterialValidationError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        mb_cap = round(max_bytes / (1024 * 1024), 1)
        raise StudyMaterialValidationError(f"File exceeds maximum allowed size of {mb_cap} MB.")

    ext = Path(safe_name).suffix.lower()
    mime_clean = str(mime_type or "").split(";")[0].strip().lower()
    if not mime_clean:
        mime_clean = "application/pdf" if ext == ".pdf" else "application/octet-stream"

    if mime_clean not in ALLOWED_MIME_TYPES:
        raise StudyMaterialValidationError(f"Unsupported MIME type '{mime_clean}'.")

    if ext == ".pdf" and not bytes(raw_bytes[:5]).startswith(b"%PDF-"):
        raise StudyMaterialValidationError("Invalid PDF file: missing '%PDF-' header signature.")

    return safe_name, mime_clean


def add_study_material(
    title: str,
    semester: int,
    subject: str,
    module_name: str,
    material_type: str,
    uploaded_by: str,
    tags: str = "",
    file_name: Optional[str] = None,
    mime_type: Optional[str] = None,
    file_bytes: Optional[bytes] = None,
    external_url: Optional[str] = None,
    upload_dir: Union[str, Path] = UPLOADS_DIR,
    db_path: Optional[Union[str, Path]] = None,
    actor_role: str = "Admin",
    write_audit: bool = True,
) -> int:
    """Validate and persist a study material entry (file upload and/or external Drive URL)."""
    title_clean = str(title or "").strip()
    if not title_clean:
        raise StudyMaterialValidationError("Material title is required.")

    try:
        sem_int = int(semester)
        if not (1 <= sem_int <= 8):
            raise ValueError()
    except (TypeError, ValueError) as exc:
        raise StudyMaterialValidationError(f"Semester must be between 1 and 8. Got: {semester}") from exc

    subject_clean = str(subject or "").strip()
    module_clean = str(module_name or "").strip() or "Module 1"
    if not subject_clean:
        raise StudyMaterialValidationError("Subject is required.")

    mtype_clean = str(material_type or "").strip()
    if mtype_clean not in ALLOWED_MATERIAL_TYPES:
        raise StudyMaterialValidationError(
            f"Invalid material_type '{mtype_clean}'. Allowed: {', '.join(ALLOWED_MATERIAL_TYPES)}"
        )

    url_clean = validate_external_url(external_url)

    saved_name: Optional[str] = None
    saved_mime: Optional[str] = None
    saved_path_str: Optional[str] = None

    if file_bytes is not None:
        if not file_name:
            raise StudyMaterialValidationError("file_name is required when uploading file bytes.")
        safe_name, norm_mime = validate_upload_payload(file_name, mime_type, file_bytes)
        dest = resolve_safe_upload_path(safe_name, upload_dir=upload_dir)
        # Avoid overwriting identically named files by appending a short numeric suffix if needed
        if dest.exists():
            stem = dest.stem
            ext = dest.suffix
            idx = 1
            while dest.exists():
                dest = resolve_safe_upload_path(f"{stem}_{idx}{ext}", upload_dir=upload_dir)
                idx += 1
        dest.write_bytes(file_bytes)
        saved_name = dest.name
        saved_mime = norm_mime
        saved_path_str = str(dest)
    elif file_name:
        saved_name = sanitize_filename(file_name)
        saved_mime = str(mime_type or "application/pdf").strip()

    if not saved_path_str and not url_clean:
        raise StudyMaterialValidationError("Provide either an uploaded file or an external reference URL.")

    tags_clean = ", ".join(t.strip() for t in str(tags or "").split(",") if t.strip())
    uploader_clean = str(uploaded_by or "admin").strip()

    init_db(db_path)
    sql = """
    INSERT INTO study_materials (
        title, semester, subject, module_name, material_type, tags,
        file_name, mime_type, file_path, external_url, uploaded_by
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            sql,
            (
                title_clean,
                sem_int,
                subject_clean,
                module_clean,
                mtype_clean,
                tags_clean,
                saved_name,
                saved_mime,
                saved_path_str,
                url_clean,
                uploader_clean,
            ),
        )
        new_id = int(cur.lastrowid or 0)

    if write_audit:
        log_audit_event(
            actor_username=uploader_clean,
            actor_role=actor_role,
            action="Upload Study Material",
            target=title_clean,
            details=f"Sem {sem_int} | {subject_clean} | {mtype_clean} | file={saved_name or 'URL'}",
            db_path=db_path,
        )
    return new_id


def list_study_materials(
    semester: Optional[int] = None,
    subject: Optional[str] = None,
    module_name: Optional[str] = None,
    material_type: Optional[str] = None,
    tag_query: Optional[str] = None,
    search_query: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Query study materials filtered by semester, subject, module, type, tags, and search text."""
    init_db(db_path)
    conditions: List[str] = []
    params: List[Any] = []

    if semester is not None and str(semester).strip() not in ("", "All"):
        conditions.append("semester = ?")
        params.append(int(semester))
    if subject and str(subject).strip() and str(subject).strip() != "All":
        conditions.append("LOWER(subject) = LOWER(?)")
        params.append(str(subject).strip())
    if module_name and str(module_name).strip() and str(module_name).strip() != "All":
        conditions.append("LOWER(module_name) = LOWER(?)")
        params.append(str(module_name).strip())
    if material_type and str(material_type).strip() and str(material_type).strip() != "All":
        conditions.append("material_type = ?")
        params.append(str(material_type).strip())
    if tag_query and str(tag_query).strip():
        conditions.append("LOWER(COALESCE(tags, '')) LIKE ?")
        params.append(f"%{str(tag_query).strip().lower()}%")
    if search_query and str(search_query).strip():
        like = f"%{str(search_query).strip().lower()}%"
        conditions.append(
            "(LOWER(title) LIKE ? OR LOWER(subject) LIKE ? OR LOWER(module_name) LIKE ? OR LOWER(COALESCE(tags, '')) LIKE ?)"
        )
        params.extend([like, like, like, like])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
    SELECT id, title, semester, subject, module_name, material_type, tags,
           file_name, mime_type, file_path, external_url, uploaded_by, created_at
    FROM study_materials
    {where_clause}
    ORDER BY semester ASC, subject ASC, id DESC;
    """
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        return rows_to_dicts(cur)


def get_study_material(
    material_id: int,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Fetch a single study material row by ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM study_materials WHERE id = ? LIMIT 1;", (int(material_id),))
        row = cur.fetchone()
    if not row:
        raise StudyMaterialNotFoundError(f"Study material id={material_id} not found.")
    return row_to_dict(row, cur)


def read_material_file_bytes(
    material: Dict[str, Any],
    upload_dir: Union[str, Path] = UPLOADS_DIR,
) -> Optional[bytes]:
    """Safely read stored material file bytes if `file_path` is inside `upload_dir`."""
    raw_path = material.get("file_path")
    if not raw_path:
        return None
    base_dir = Path(upload_dir).resolve()
    target = Path(str(raw_path)).resolve()
    if not target.is_relative_to(base_dir) or not target.is_file():
        return None
    return target.read_bytes()


def delete_study_material(
    material_id: int,
    actor_username: str = "admin",
    actor_role: str = "Admin",
    upload_dir: Union[str, Path] = UPLOADS_DIR,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Delete a study material record (and any local file in `upload_dir`) with audit logging."""
    existing = get_study_material(material_id, db_path=db_path)
    raw_path = existing.get("file_path")

    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM study_materials WHERE id = ?;", (int(material_id),))
        deleted = cur.rowcount > 0

    if deleted and raw_path:
        base_dir = Path(upload_dir).resolve()
        target = Path(str(raw_path)).resolve()
        if target.is_relative_to(base_dir) and target.is_file():
            try:
                target.unlink()
            except OSError:
                pass

    if deleted:
        log_audit_event(
            actor_username=actor_username,
            actor_role=actor_role,
            action="Delete Study Material",
            target=str(existing.get("title") or material_id),
            details=f"Removed ID={material_id} ({existing.get('subject')})",
            db_path=db_path,
        )
    return deleted


_STARTER_BMSIT_MATERIALS: Tuple[Dict[str, Any], ...] = (
    {
        "title": "Raghav Bhaiya's Drive — BMSIT CSE Core Notes & Question Banks",
        "semester": 3,
        "subject": "Data Structures",
        "module_name": "All Modules",
        "material_type": "Raghav Bhaiya's Drive",
        "tags": "raghav-bhaiya, bmsit, notes, drive, pyq",
        "external_url": "https://drive.google.com/drive/folders/1bmsit-raghav-bhaiya-cse-notes",
    },
    {
        "title": "Raghav Bhaiya's Drive — Engineering Mathematics I-IV Handouts",
        "semester": 4,
        "subject": "Mathematics",
        "module_name": "Linear Algebra & Calculus",
        "material_type": "Raghav Bhaiya's Drive",
        "tags": "raghav-bhaiya, math, gate, formulas",
        "external_url": "https://drive.google.com/drive/folders/1bmsit-raghav-bhaiya-math-drive",
    },
    {
        "title": "Data Structures CIE-1 & SEE Model Question Paper (BMSIT 22CS32)",
        "semester": 3,
        "subject": "Data Structures",
        "module_name": "Module 2: Stacks, Queues & Trees",
        "material_type": "CIE/SEE Test Papers",
        "tags": "cie, see, model-paper, trees, stacks",
        "external_url": "https://bmsit.ac.in/academics/question-papers/22cs32-sample",
    },
    {
        "title": "Operating Systems Lab Manual — Scheduling, Deadlocks & IPC (C)",
        "semester": 4,
        "subject": "Operating Systems",
        "module_name": "Lab Programs 1-10",
        "material_type": "Lab Manuals",
        "tags": "lab-manual, c-programs, deadlock, cpu-scheduling",
        "external_url": "https://bmsit.ac.in/academics/lab-manuals/os-lab",
    },
    {
        "title": "Database Management Systems — SQL Joins, Normalization & ACID Notes",
        "semester": 4,
        "subject": "Database Systems",
        "module_name": "Module 3: SQL & Normalization",
        "material_type": "Lecture Notes",
        "tags": "dbms, sql, normalization, acid",
        "external_url": "https://bmsit.ac.in/academics/notes/dbms-mod3",
    },
    {
        "title": "GATE Engineering Mathematics Formula Sheet (Eigenvalues, Bayes, ODEs)",
        "semester": 4,
        "subject": "Mathematics",
        "module_name": "GATE Prep Quick Reference",
        "material_type": "Formula Sheets",
        "tags": "gate, linear-algebra, probability, differential-equations",
        "external_url": "https://bmsit.ac.in/academics/gate-math-formulas",
    },
)


def seed_default_bmsit_materials(db_path: Optional[Union[str, Path]] = None) -> int:
    """Idempotently seed starter BMSIT materials if `study_materials` is currently empty."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) AS cnt FROM study_materials;")
        row = cur.fetchone()
        existing = int(row["cnt"] if row else 0)
    if existing > 0:
        return 0

    inserted = 0
    for item in _STARTER_BMSIT_MATERIALS:
        add_study_material(
            title=item["title"],
            semester=item["semester"],
            subject=item["subject"],
            module_name=item["module_name"],
            material_type=item["material_type"],
            uploaded_by="system_seed",
            tags=item["tags"],
            external_url=item["external_url"],
            db_path=db_path,
            write_audit=False,
        )
        inserted += 1
    return inserted
