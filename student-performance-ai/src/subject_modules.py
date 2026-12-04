"""
src/subject_modules.py - Personal 5-Subject Study & Coding Hub Service (Phase 1).

Configures the 5 core engineering & CS subjects:
  1. Mathematics
  2. Operating Systems
  3. Database Management Systems
  4. DSA (Data Structures & Algorithms)
  5. Object-Oriented Programming

Provides:
- Canonical subject & resource-type domain validation
- Strict filename sanitization, extension allowlist (.pdf, .txt, .md, .png, .jpg),
  and path-traversal prevention under `dataset/uploads/modules/<subject_slug>/`
- Cross-dialect parameterized CRUD backed by SQLite / PostgreSQL (`src/db.py`)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from src import db as _db
except ImportError:
    import db as _db

_PKG_ROOT = Path(__file__).resolve().parent.parent
MODULES_UPLOADS_DIR = _PKG_ROOT / "dataset" / "uploads" / "modules"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB per uploaded module file

CORE_SUBJECTS: Tuple[str, ...] = (
    "Mathematics",
    "Operating Systems",
    "Database Management Systems",
    "DSA",
    "Object-Oriented Programming",
)

SUBJECT_METADATA: Dict[str, Dict[str, str]] = {
    "Mathematics": {
        "slug": "mathematics",
        "display_name": "Mathematics",
        "short_code": "MATH",
        "icon": "📐",
        "description": "Linear Algebra, Calculus, Probability, Graph Theory & Discrete Mathematics",
    },
    "Operating Systems": {
        "slug": "operating_systems",
        "display_name": "Operating Systems",
        "short_code": "OS",
        "icon": "🖥️",
        "description": "Processes, Threads, CPU Scheduling, Synchronization, Deadlocks & Virtual Memory",
    },
    "Database Management Systems": {
        "slug": "database_management_systems",
        "display_name": "Database Management Systems",
        "short_code": "DBMS",
        "icon": "🗄️",
        "description": "ER Modeling, Relational Algebra, SQL, Normalization, Indexing & ACID Transactions",
    },
    "DSA": {
        "slug": "dsa",
        "display_name": "DSA (Data Structures & Algorithms)",
        "short_code": "DSA",
        "icon": "🌳",
        "description": "Arrays, Linked Lists, Trees, Graphs, Greedy, Recursion & Dynamic Programming",
    },
    "Object-Oriented Programming": {
        "slug": "object_oriented_programming",
        "display_name": "Object-Oriented Programming",
        "short_code": "OOP",
        "icon": "🧩",
        "description": "Encapsulation, Inheritance, Polymorphism, Abstraction, Interfaces & SOLID Patterns",
    },
}

SUBJECT_SLUGS: Dict[str, str] = {subj: meta["slug"] for subj, meta in SUBJECT_METADATA.items()}

RESOURCE_TYPES: Tuple[str, ...] = (
    "Lecture Notes",
    "Formula Sheet",
    "Lab Manual",
    "Past Paper",
    "Reference PDF",
)

ALLOWED_EXTENSIONS: Tuple[str, ...] = (".pdf", ".txt", ".md", ".png", ".jpg")

EXTENSION_MIME_MAP: Dict[str, str] = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".png": "image/png",
    ".jpg": "image/jpeg",
}

_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

_CANONICAL_SUBJECT_LOOKUP: Dict[str, str] = {s.lower(): s for s in CORE_SUBJECTS}
_CANONICAL_RESOURCE_LOOKUP: Dict[str, str] = {r.lower(): r for r in RESOURCE_TYPES}


class SubjectModuleValidationError(ValueError):
    """Raised when subject module metadata, filename, extension, or destination fails validation."""


class SubjectModuleNotFoundError(LookupError):
    """Raised when a requested subject module record does not exist."""


def validate_subject(subject: str) -> str:
    """Validate and return the canonical subject name from the 5 core subjects."""
    raw = str(subject or "").strip()
    canonical = _CANONICAL_SUBJECT_LOOKUP.get(raw.lower())
    if not canonical:
        raise SubjectModuleValidationError(
            f"Unsupported subject '{raw or '(empty)'}'. Choose one of: {', '.join(CORE_SUBJECTS)}"
        )
    return canonical


def get_subject_slug(subject: str) -> str:
    """Return the filesystem-safe `<subject_slug>` directory name for one of the 5 core subjects."""
    canonical = validate_subject(subject)
    return SUBJECT_SLUGS[canonical]


def validate_resource_type(resource_type: str) -> str:
    """Validate and return the canonical resource type from `RESOURCE_TYPES`."""
    raw = str(resource_type or "").strip()
    canonical = _CANONICAL_RESOURCE_LOOKUP.get(raw.lower())
    if not canonical:
        raise SubjectModuleValidationError(
            f"Unsupported resource_type '{raw or '(empty)'}'. Allowed: {', '.join(RESOURCE_TYPES)}"
        )
    return canonical


def validate_module_number(module_number: Any) -> int:
    """Validate module number as a positive integer between 1 and 50."""
    if isinstance(module_number, bool):
        raise SubjectModuleValidationError("Module number must be a positive integer.")
    try:
        num = int(module_number)
    except (TypeError, ValueError) as exc:
        raise SubjectModuleValidationError(f"Invalid module number '{module_number}'.") from exc
    if num < 1 or num > 50:
        raise SubjectModuleValidationError("Module number must be between 1 and 50.")
    return num


def sanitize_module_filename(filename: str) -> str:
    """
    Sanitize an uploaded module filename to block path traversal and enforce allowed extensions.

    Rejects:
    - Empty names or NUL bytes
    - Path separators (`/`, `\\`), drive prefixes (`C:`), or `..` traversal tokens
    - Extensions outside `(.pdf, .txt, .md, .png, .jpg)`
    """
    if not isinstance(filename, str):
        raise SubjectModuleValidationError("Filename must be a non-empty string.")
    if "\x00" in filename:
        raise SubjectModuleValidationError("Invalid filename: null byte is not permitted.")

    raw = filename.strip()
    if not raw:
        raise SubjectModuleValidationError("Filename cannot be empty.")

    if "/" in raw or "\\" in raw or ".." in raw or (len(raw) >= 2 and raw[1] == ":"):
        raise SubjectModuleValidationError(
            "Invalid filename: path separators and traversal sequences are not permitted."
        )

    parsed = Path(raw)
    ext = parsed.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise SubjectModuleValidationError(
            f"Unsupported file extension '{ext or '(none)'}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    clean_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", parsed.stem).strip("_-")
    if not clean_stem:
        clean_stem = "module_file"
    if clean_stem.upper() in _WINDOWS_RESERVED_NAMES:
        clean_stem = f"mod_{clean_stem}"

    return f"{clean_stem[:80]}{ext}"


def validate_upload_payload(
    file_name: str,
    file_bytes: bytes,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Tuple[str, str]:
    """Validate uploaded filename, extension, and byte payload; return `(safe_filename, mime_type)`."""
    safe_name = sanitize_module_filename(file_name)
    if not isinstance(file_bytes, (bytes, bytearray)) or len(file_bytes) == 0:
        raise SubjectModuleValidationError("Uploaded file is empty.")
    if len(file_bytes) > max_bytes:
        mb_cap = round(max_bytes / (1024 * 1024), 1)
        raise SubjectModuleValidationError(f"Uploaded file exceeds maximum allowed size of {mb_cap} MB.")

    ext = Path(safe_name).suffix.lower()
    return safe_name, EXTENSION_MIME_MAP.get(ext, "application/octet-stream")


def resolve_safe_module_path(
    subject: str,
    file_name: str,
    upload_root: Union[str, Path] = MODULES_UPLOADS_DIR,
    create_dir: bool = True,
) -> Path:
    """
    Resolve a destination path strictly inside `<upload_root>/<subject_slug>/<safe_name>`.
    Blocks path traversal at both subject and filename boundaries.
    """
    slug = get_subject_slug(subject)
    safe_name = sanitize_module_filename(file_name)

    base_root = Path(upload_root).resolve()
    subject_dir = (base_root / slug).resolve()
    if subject_dir == base_root or not subject_dir.is_relative_to(base_root):
        raise SubjectModuleValidationError("Unsafe subject directory outside modules upload root.")

    if create_dir:
        subject_dir.mkdir(parents=True, exist_ok=True)

    candidate = (subject_dir / safe_name).resolve()
    if candidate.parent != subject_dir or not candidate.is_relative_to(subject_dir):
        raise SubjectModuleValidationError("Unsafe file destination outside subject upload directory.")
    return candidate


def validate_stored_module_path(
    file_path: Union[str, Path],
    upload_root: Union[str, Path] = MODULES_UPLOADS_DIR,
) -> Path:
    """
    Validate an existing stored `file_path` and ensure it resides strictly inside `upload_root`.
    Raises `SubjectModuleValidationError` if traversal or external path escape is detected.
    """
    raw_str = str(file_path or "").strip()
    if not raw_str:
        raise SubjectModuleValidationError("Stored file path cannot be empty.")
    if "\x00" in raw_str or ".." in raw_str.replace("\\", "/").split("/"):
        raise SubjectModuleValidationError("Invalid stored file path: path traversal is not permitted.")

    base_root = Path(upload_root).resolve()
    raw_path = Path(raw_str)
    if raw_path.is_absolute():
        candidate = raw_path.resolve()
    else:
        pkg_candidate = (_PKG_ROOT / raw_path).resolve()
        candidate = pkg_candidate if pkg_candidate.is_relative_to(base_root) else (base_root / raw_path).resolve()

    if not candidate.is_relative_to(base_root) or candidate == base_root:
        raise SubjectModuleValidationError("Stored file path escapes the permitted modules upload directory.")
    return candidate


def _normalize_user_email(user_email: str) -> str:
    clean = str(user_email or "").strip().lower()
    if not clean:
        raise SubjectModuleValidationError("User email is required.")
    return clean


def _unique_destination_path(subject: str, safe_name: str, upload_root: Union[str, Path]) -> Path:
    """Return a non-colliding safe path inside `<upload_root>/<subject_slug>/`."""
    dest = resolve_safe_module_path(subject, safe_name, upload_root=upload_root, create_dir=True)
    if not dest.exists():
        return dest

    stem = dest.stem
    ext = dest.suffix
    idx = 1
    while dest.exists():
        candidate_name = f"{stem}_{idx}{ext}"
        dest = resolve_safe_module_path(subject, candidate_name, upload_root=upload_root, create_dir=True)
        idx += 1
    return dest


def add_subject_module(
    user_email: str,
    subject: str,
    module_number: int,
    module_title: str,
    resource_type: str,
    file_name: str,
    file_bytes: bytes,
    notes_summary: str = "",
    upload_root: Union[str, Path] = MODULES_UPLOADS_DIR,
    db_path: Optional[Union[str, Path]] = None,
    actor_role: str = "Student",
    write_audit: bool = True,
) -> Dict[str, Any]:
    """
    Validate, save an uploaded module file into `dataset/uploads/modules/<subject_slug>/`,
    and persist its metadata record in `subject_modules` using parameterized SQL.
    """
    email_clean = _normalize_user_email(user_email)
    subject_clean = validate_subject(subject)
    mod_num = validate_module_number(module_number)
    title_clean = str(module_title or "").strip()
    if not title_clean:
        raise SubjectModuleValidationError("Module title is required.")
    if len(title_clean) > 200:
        raise SubjectModuleValidationError("Module title cannot exceed 200 characters.")
    rtype_clean = validate_resource_type(resource_type)
    notes_clean = str(notes_summary or "").strip()[:2000]

    safe_name, _ = validate_upload_payload(file_name=file_name, file_bytes=file_bytes)
    dest = _unique_destination_path(subject_clean, safe_name, upload_root=upload_root)
    dest.write_bytes(bytes(file_bytes))

    try:
        resolved_root = Path(upload_root).resolve()
        if Path(upload_root).resolve() == MODULES_UPLOADS_DIR.resolve() and dest.is_relative_to(_PKG_ROOT):
            stored_path = dest.relative_to(_PKG_ROOT).as_posix()
        elif dest.is_relative_to(resolved_root):
            stored_path = str(dest)
        else:
            raise SubjectModuleValidationError("Resolved file path escaped modules upload root.")

        _db.init_db(db_path)
        sql = """
        INSERT INTO subject_modules (
            user_email, subject, module_number, module_title, resource_type,
            file_name, file_path, notes_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """
        with _db.get_connection(db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                sql,
                (
                    email_clean,
                    subject_clean,
                    mod_num,
                    title_clean,
                    rtype_clean,
                    dest.name,
                    stored_path,
                    notes_clean,
                ),
            )
            new_id = int(cur.lastrowid or 0)
    except Exception:
        if dest.is_file():
            try:
                dest.unlink()
            except OSError:
                pass
        raise

    if write_audit:
        _db.log_audit_event(
            actor_username=email_clean,
            actor_role=actor_role,
            action="Upload Subject Module",
            target=f"{subject_clean} | Module {mod_num}: {title_clean}",
            details=f"type={rtype_clean} | file={dest.name}",
            db_path=db_path,
        )

    return get_subject_module(new_id, db_path=db_path)


def list_subject_modules(
    subject: Optional[str] = None,
    user_email: Optional[str] = None,
    resource_type: Optional[str] = None,
    module_number: Optional[int] = None,
    search_query: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Query uploaded modules filtered by subject, owner email, resource type, module number, and search text."""
    _db.init_db(db_path)
    conditions: List[str] = []
    params: List[Any] = []

    if user_email is not None and str(user_email).strip():
        conditions.append("LOWER(user_email) = LOWER(?)")
        params.append(str(user_email).strip())

    if subject is not None and str(subject).strip() and str(subject).strip() != "All":
        canonical_subj = validate_subject(subject)
        conditions.append("subject = ?")
        params.append(canonical_subj)

    if resource_type is not None and str(resource_type).strip() and str(resource_type).strip() != "All":
        canonical_rt = validate_resource_type(resource_type)
        conditions.append("resource_type = ?")
        params.append(canonical_rt)

    if module_number is not None and str(module_number).strip() not in ("", "All"):
        conditions.append("module_number = ?")
        params.append(validate_module_number(module_number))

    if search_query and str(search_query).strip():
        like = f"%{str(search_query).strip().lower()}%"
        conditions.append(
            "(LOWER(module_title) LIKE ? OR LOWER(file_name) LIKE ? OR LOWER(COALESCE(notes_summary, '')) LIKE ?)"
        )
        params.extend([like, like, like])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
    SELECT id, user_email, subject, module_number, module_title, resource_type,
           file_name, file_path, notes_summary, created_at
    FROM subject_modules
    {where_clause}
    ORDER BY subject ASC, module_number ASC, id DESC;
    """
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        return _db.rows_to_dicts(cur)


def get_subject_module(
    module_id: int,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Fetch a single module record by ID."""
    _db.init_db(db_path)
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, user_email, subject, module_number, module_title, resource_type,
                   file_name, file_path, notes_summary, created_at
            FROM subject_modules
            WHERE id = ?
            LIMIT 1;
            """,
            (int(module_id),),
        )
        row = cur.fetchone()
    if not row:
        raise SubjectModuleNotFoundError(f"Subject module id={module_id} not found.")
    return _db.row_to_dict(row, cur)


def get_subject_module_counts(
    user_email: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, int]:
    """Return uploaded module counts keyed by each of the 5 core subjects."""
    _db.init_db(db_path)
    counts: Dict[str, int] = {subj: 0 for subj in CORE_SUBJECTS}
    conditions: List[str] = []
    params: List[Any] = []
    if user_email is not None and str(user_email).strip():
        conditions.append("LOWER(user_email) = LOWER(?)")
        params.append(str(user_email).strip())

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"SELECT subject, COUNT(*) AS cnt FROM subject_modules {where_clause} GROUP BY subject;"
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        rows = _db.rows_to_dicts(cur)

    for row in rows:
        subj = str(row.get("subject") or "")
        if subj in counts:
            counts[subj] = int(row.get("cnt") or 0)
    return counts


def read_module_file_bytes(
    module_record: Dict[str, Any],
    upload_root: Union[str, Path] = MODULES_UPLOADS_DIR,
    raise_on_traversal: bool = False,
) -> Optional[bytes]:
    """
    Safely read stored module bytes only when `file_path` resolves strictly inside `upload_root`.
    Returns `None` if the file is missing on disk or (when `raise_on_traversal=False`) unsafe.
    """
    raw_path = module_record.get("file_path")
    if not raw_path:
        return None
    try:
        target = validate_stored_module_path(str(raw_path), upload_root=upload_root)
    except SubjectModuleValidationError:
        if raise_on_traversal:
            raise
        return None
    if not target.is_file():
        return None
    return target.read_bytes()


def delete_subject_module(
    module_id: int,
    user_email: Optional[str] = None,
    actor_role: str = "Student",
    upload_root: Union[str, Path] = MODULES_UPLOADS_DIR,
    db_path: Optional[Union[str, Path]] = None,
    write_audit: bool = True,
) -> bool:
    """
    Delete a subject module database record and its safely stored file under `upload_root`.
    Enforces owner match unless `actor_role == "Admin"`.
    """
    existing = get_subject_module(module_id, db_path=db_path)
    owner = str(existing.get("user_email") or "").strip().lower()
    if user_email is not None and str(user_email).strip():
        actor_clean = str(user_email).strip().lower()
        if actor_role != "Admin" and owner != actor_clean:
            raise PermissionError("Access denied: cannot delete another user's uploaded module.")

    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM subject_modules WHERE id = ?;", (int(module_id),))
        deleted = cur.rowcount > 0

    raw_path = existing.get("file_path")
    if deleted and raw_path:
        try:
            target = validate_stored_module_path(str(raw_path), upload_root=upload_root)
            if target.is_file():
                target.unlink()
        except (SubjectModuleValidationError, OSError):
            pass

    if deleted and write_audit:
        _db.log_audit_event(
            actor_username=str(user_email or owner or "user").strip(),
            actor_role=actor_role,
            action="Delete Subject Module",
            target=f"{existing.get('subject')} | Module {existing.get('module_number')}: {existing.get('module_title')}",
            details=f"Removed module id={module_id}",
            db_path=db_path,
        )
    return deleted
