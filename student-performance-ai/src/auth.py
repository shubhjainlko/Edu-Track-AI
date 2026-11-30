"""
auth.py - Role-Based Authentication & Student-Data Privacy Module for Edu Track AI.

Provides cryptographically secure authentication using salted password hashing
(via hashlib.scrypt with hmac constant-time verification and secrets for random salt generation),
role-based authorization (Admin, Teacher, Student), and student-data privacy enforcement
to prevent unauthorized cross-student data leakage.
"""

import os
import sys
import hmac
import hashlib
import secrets
import logging
from pathlib import Path
from typing import Optional, Union, Dict, Any, List, Tuple

_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

try:
    from src.db import get_connection, get_db_path, init_db, row_to_dict, rows_to_dicts
except ImportError:
    from db import get_connection, get_db_path, init_db, row_to_dict, rows_to_dicts

try:
    from src.security.auth import (
        hash_password_argon2,
        verify_password_argon2,
        needs_rehash_argon2,
    )
except ImportError:
    from security.auth import (
        hash_password_argon2,
        verify_password_argon2,
        needs_rehash_argon2,
    )

logger = logging.getLogger(__name__)

# =============================================================================
# ROLE AND PERMISSION DEFINITIONS
# =============================================================================

ROLE_ADMIN = "Admin"
ROLE_TEACHER = "Teacher"
ROLE_STUDENT = "Student"
ROLE_PARENT = "Parent"
ROLE_GUARDIAN = "Guardian"

VALID_ROLES = (ROLE_ADMIN, ROLE_TEACHER, ROLE_STUDENT, ROLE_PARENT, ROLE_GUARDIAN)

PERM_SYSTEM_ADMIN = "system_admin"
PERM_MANAGE_USERS = "manage_users"
PERM_MANAGE_DATABASE = "manage_database"
PERM_VIEW_COHORT_ANALYTICS = "view_cohort_analytics"
PERM_MANAGE_STUDENTS = "manage_students"
PERM_MANAGE_ACADEMICS = "manage_academics"
PERM_VIEW_ALL_REPORTS = "view_all_reports"
PERM_VIEW_OWN_REPORT = "view_own_report"
PERM_VIEW_OWN_DIAGNOSTICS = "view_own_diagnostics"
PERM_RUN_BATCH_PREDICTIONS = "run_batch_predictions"

# Role-to-Permissions Mapping
ROLE_PERMISSIONS: Dict[str, set[str]] = {
    ROLE_ADMIN: {
        PERM_SYSTEM_ADMIN,
        PERM_MANAGE_USERS,
        PERM_MANAGE_DATABASE,
        PERM_VIEW_COHORT_ANALYTICS,
        PERM_MANAGE_STUDENTS,
        PERM_MANAGE_ACADEMICS,
        PERM_VIEW_ALL_REPORTS,
        PERM_VIEW_OWN_REPORT,
        PERM_VIEW_OWN_DIAGNOSTICS,
        PERM_RUN_BATCH_PREDICTIONS,
    },
    ROLE_TEACHER: {
        PERM_VIEW_COHORT_ANALYTICS,
        PERM_MANAGE_STUDENTS,
        PERM_MANAGE_ACADEMICS,
        PERM_VIEW_ALL_REPORTS,
        PERM_VIEW_OWN_REPORT,
        PERM_VIEW_OWN_DIAGNOSTICS,
        PERM_RUN_BATCH_PREDICTIONS,
    },
    ROLE_STUDENT: {
        PERM_VIEW_OWN_REPORT,
        PERM_VIEW_OWN_DIAGNOSTICS,
    },
    ROLE_PARENT: {
        PERM_VIEW_OWN_REPORT,
        PERM_VIEW_OWN_DIAGNOSTICS,
    },
    ROLE_GUARDIAN: {
        PERM_VIEW_OWN_REPORT,
        PERM_VIEW_OWN_DIAGNOSTICS,
    },
}

# Default Demo Passphrases (used for initial database seeding only when env vars are unset)
# Notice: These are never stored in plaintext in the database or disk files; they are salted and hashed immediately.
DEFAULT_ADMIN_PASSWORD = os.getenv("EDUTRACK_ADMIN_PASSWORD", "Admin@EduTrack2026")
DEFAULT_TEACHER_PASSWORD = os.getenv("EDUTRACK_TEACHER_PASSWORD", "Teacher@EduTrack2026")
DEFAULT_STUDENT_PASSWORD = os.getenv("EDUTRACK_STUDENT_PASSWORD", "Student@EduTrack2026")


# =============================================================================
# CRYPTOGRAPHIC HASHING & VERIFICATION
# =============================================================================

def generate_salt(nbytes: int = 32) -> str:
    """
    Generate a cryptographically secure random salt represented as a hex string.
    
    Args:
        nbytes: Number of random bytes (default 32 = 256 bits of entropy).
        
    Returns:
        Hex-encoded string of random salt bytes.
    """
    return secrets.token_hex(nbytes)


def hash_password(password: str, salt: Optional[str] = None) -> Tuple[str, str]:
    """
    Derive a key using hashlib.scrypt with a unique random salt.
    Falls back gracefully to PBKDF2-HMAC-SHA256 if scrypt is unavailable on the platform.
    
    Args:
        password: The plaintext password string to hash.
        salt: Optional existing hex-encoded salt string. If omitted, generates a fresh random salt.
        
    Returns:
        Tuple[str, str]: (hex-encoded password hash, hex-encoded salt)
    """
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string.")

    if salt is None:
        salt = generate_salt(32)

    salt_bytes = bytes.fromhex(salt)
    password_bytes = password.encode("utf-8")

    try:
        # Standard OWASP recommended scrypt parameters: n=16384, r=8, p=1, dklen=64
        hash_bytes = hashlib.scrypt(
            password_bytes,
            salt=salt_bytes,
            n=16384,
            r=8,
            p=1,
            maxmem=0,
            dklen=64
        )
        hash_hex = hash_bytes.hex()
    except (AttributeError, ValueError, NotImplementedError):
        # Fallback to PBKDF2-HMAC-SHA256 with 100,000 iterations
        hash_bytes = hashlib.pbkdf2_hmac(
            "sha256",
            password_bytes,
            salt_bytes,
            iterations=100_000,
            dklen=64
        )
        hash_hex = hash_bytes.hex()

    return hash_hex, salt


def verify_password(password: str, password_hash: str, salt: str) -> bool:
    """
    Verify a password candidate against a stored hash (supports Argon2id and legacy salted scrypt)
    using constant-time comparison.
    """
    if not password or not password_hash:
        return False

    if str(password_hash).startswith("$argon2id$"):
        return verify_password_argon2(password, password_hash)

    if not salt:
        return False

    try:
        candidate_hash, _ = hash_password(password, salt=salt)
        return hmac.compare_digest(candidate_hash, password_hash)
    except Exception as err:
        logger.warning(f"Password verification error: {err}")
        return False


# =============================================================================
# PERMISSION & STUDENT PRIVACY ENFORCEMENT
# =============================================================================

def has_permission(role: str, permission: str) -> bool:
    """
    Check if a specific role possesses the requested permission.
    
    Args:
        role: User role ("Admin", "Teacher", or "Student").
        permission: Permission identifier from PERM_* constants.
        
    Returns:
        bool: True if authorized, False otherwise.
    """
    perms = ROLE_PERMISSIONS.get(role, set())
    return permission in perms


def can_access_student_data(
    user_role: str,
    user_student_id: Optional[str],
    target_student_id: str
) -> bool:
    """
    Student-Data Privacy Control:
    - Admin and Teacher can access any student's records for educational and institutional evaluation.
    - Student users can ONLY access records belonging to their own student_id.
    - Any unauthorized cross-student data lookup is strictly rejected.
    
    Args:
        user_role: The role of the authenticated requester.
        user_student_id: The student_id bound to the user (if Student role).
        target_student_id: The student_id of the record being requested.
        
    Returns:
        bool: True if access is permitted, False if unauthorized.
    """
    if not target_student_id:
        return False

    if user_role in (ROLE_ADMIN, ROLE_TEACHER):
        return True

    if user_role == ROLE_STUDENT:
        if not user_student_id:
            return False
        return str(user_student_id).strip().upper() == str(target_student_id).strip().upper()

    return False


def filter_students_for_user(
    students: List[Dict[str, Any]],
    user_role: str,
    user_student_id: Optional[str]
) -> List[Dict[str, Any]]:
    """
    Filter a collection of student records based on the user's role and identity.
    - Admin/Teacher: Returns the full list of students.
    - Student: Returns only the single record matching user_student_id (or empty list if none match).
    
    Args:
        students: List of student record dictionaries.
        user_role: Requester's role.
        user_student_id: Student ID if requester is a student.
        
    Returns:
        List[Dict[str, Any]]: Filtered privacy-compliant list of student records.
    """
    if not students:
        return []

    if user_role in (ROLE_ADMIN, ROLE_TEACHER):
        return students

    if user_role == ROLE_STUDENT and user_student_id:
        target = str(user_student_id).strip().upper()
        return [
            s for s in students
            if str(s.get("student_id", "")).strip().upper() == target
        ]

    return []


# =============================================================================
# USER MANAGEMENT & PERSISTENCE
# =============================================================================

def _require_admin_actor(actor_role: Optional[str]) -> None:
    """Enforce Admin-only access when an actor_role is explicitly supplied."""
    if actor_role is not None and str(actor_role).strip() != ROLE_ADMIN:
        raise PermissionError("Access denied: only Admin can access or modify user credentials.")


def create_user(
    username: str,
    password: str,
    role: str,
    full_name: str,
    student_id: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    actor_role: Optional[str] = None,
    use_argon2: bool = False,
) -> Dict[str, Any]:
    """
    Create a new user account with salted password hashing and role assignment.
    
    Args:
        username: Unique username identifier (alphanumeric, min 3 chars).
        password: Raw password (min 6 chars, hashed with salt before storage).
        role: "Admin", "Teacher", or "Student".
        full_name: Full display name.
        student_id: Optional student_id linkage (required for Student role).
        db_path: Optional custom SQLite database path.
        actor_role: Optional caller role; when provided, must be Admin.
        use_argon2: Store an Argon2id ($argon2id$...) hash directly when True.
        
    Returns:
        Dict[str, Any]: Sanitized user summary dictionary (excluding password_hash and salt).
    """
    _require_admin_actor(actor_role)
    username_clean = username.strip().lower()
    if len(username_clean) < 3:
        raise ValueError("Username must be at least 3 characters.")

    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Must be one of {VALID_ROLES}.")

    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    if role in (ROLE_STUDENT, ROLE_PARENT, ROLE_GUARDIAN) and not student_id:
        raise ValueError(f"A {role} user account must be linked to a valid student_id.")

    resolved_path = get_db_path(db_path)
    init_db(resolved_path)

    if use_argon2:
        pwd_hash = hash_password_argon2(password)
        salt = "argon2id"
    else:
        pwd_hash, salt = hash_password(password)

    sql = """
        INSERT INTO users (username, password_hash, salt, role, full_name, student_id, is_active)
        VALUES (?, ?, ?, ?, ?, ?, 1)
    """

    with get_connection(resolved_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql,
            (
                username_clean,
                pwd_hash,
                salt,
                role,
                full_name.strip(),
                student_id.strip() if student_id else None
            )
        )
        user_id = cursor.lastrowid

    return {
        "id": user_id,
        "username": username_clean,
        "role": role,
        "full_name": full_name.strip(),
        "student_id": student_id.strip() if student_id else None,
        "is_active": True
    }


def authenticate_user(
    username: str,
    password: str,
    db_path: Optional[Union[str, Path]] = None
) -> Optional[Dict[str, Any]]:
    """
    Authenticate a user by username and password against the SQLite database.
    
    Args:
        username: Username to authenticate.
        password: Plaintext password candidate.
        db_path: Optional SQLite database path.
        
    Returns:
        Optional[Dict[str, Any]]: Sanitized user profile dict if authentication succeeds, else None.
    """
    if not username or not password:
        return None

    resolved_path = get_db_path(db_path)
    init_db(resolved_path)

    sql = """
        SELECT id, username, password_hash, salt, role, full_name, student_id, is_active
        FROM users
        WHERE username = ?
    """

    with get_connection(resolved_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, (username.strip().lower(),))
        row = cursor.fetchone()

    if row is None:
        return None

    if not row["is_active"]:
        logger.info(f"Authentication rejected for deactivated user '{username}'.")
        return None

    is_valid = verify_password(password, row["password_hash"], row["salt"])
    if not is_valid:
        return None

    # Transparently upgrade legacy scrypt or outdated Argon2id hashes to current Argon2id
    if not str(row["password_hash"]).startswith("$argon2id$") or needs_rehash_argon2(row["password_hash"]):
        try:
            upgraded_hash = hash_password_argon2(password)
            with get_connection(resolved_path) as conn:
                conn.execute(
                    "UPDATE users SET password_hash = ?, salt = 'argon2id', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (upgraded_hash, row["id"]),
                )
        except Exception as err:
            logger.debug(f"Argon2id rehash skipped: {err}")

    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "full_name": row["full_name"],
        "student_id": row["student_id"],
        "is_active": bool(row["is_active"])
    }


def get_user_by_username(
    username: str,
    db_path: Optional[Union[str, Path]] = None
) -> Optional[Dict[str, Any]]:
    """
    Retrieve a sanitized user profile by username.
    
    Args:
        username: Username string.
        db_path: Optional SQLite database path.
        
    Returns:
        Optional[Dict[str, Any]]: Sanitized user profile dict or None.
    """
    if not username:
        return None

    resolved_path = get_db_path(db_path)
    init_db(resolved_path)

    sql = """
        SELECT id, username, role, full_name, student_id, is_active, created_at
        FROM users
        WHERE username = ?
    """

    with get_connection(resolved_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, (username.strip().lower(),))
        row = cursor.fetchone()

    if row is None:
        return None

    return row_to_dict(row, cursor)


def list_users(
    role: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    actor_role: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    List registered user accounts (excluding password hashes and salts).
    
    Args:
        role: Optional role filter ("Admin", "Teacher", "Student").
        db_path: Optional SQLite database path.
        actor_role: Optional caller role; when provided, must be Admin.
        
    Returns:
        List[Dict[str, Any]]: List of sanitized user accounts.
    """
    _require_admin_actor(actor_role)
    resolved_path = get_db_path(db_path)
    init_db(resolved_path)

    if role and role in VALID_ROLES:
        sql = """
            SELECT id, username, role, full_name, student_id, is_active, created_at
            FROM users
            WHERE role = ?
            ORDER BY id ASC
        """
        params = (role,)
    else:
        sql = """
            SELECT id, username, role, full_name, student_id, is_active, created_at
            FROM users
            ORDER BY id ASC
        """
        params = ()

    with get_connection(resolved_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        return rows_to_dicts(cursor)


def get_user_credential_security_summary(
    actor_role: str,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """
    Admin-only credential protection audit (never exposes plaintext or raw hashes).
    Raises PermissionError if actor_role is not Admin.
    """
    if str(actor_role).strip() != ROLE_ADMIN:
        raise PermissionError("Access denied: only Admin can inspect credential protection status.")

    resolved_path = get_db_path(db_path)
    init_db(resolved_path)
    sql = "SELECT id, username, role, password_hash, is_active FROM users ORDER BY id ASC"
    with get_connection(resolved_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = rows_to_dicts(cursor)

    summary: List[Dict[str, Any]] = []
    for r in rows:
        p_hash = str(r.get("password_hash") or "")
        scheme = "Argon2id (Encrypted)" if p_hash.startswith("$argon2id$") else "Salted Scrypt Hash"
        summary.append(
            {
                "id": r.get("id"),
                "username": r.get("username"),
                "role": r.get("role"),
                "credential_protection": scheme,
                "plaintext_stored": False,
                "is_active": bool(r.get("is_active")),
            }
        )
    return summary


def update_user_password(
    username: str,
    new_password: str,
    db_path: Optional[Union[str, Path]] = None,
    actor_role: Optional[str] = None,
    use_argon2: bool = False,
) -> bool:
    """
    Update a user's password with a new salted hash.
    
    Args:
        username: Target username.
        new_password: New plaintext password candidate.
        db_path: Optional SQLite database path.
        actor_role: Optional caller role; when provided, must be Admin.
        use_argon2: Store an Argon2id ($argon2id$...) hash directly when True.
        
    Returns:
        bool: True if updated successfully, False if user does not exist.
    """
    _require_admin_actor(actor_role)
    if not new_password or len(new_password) < 6:
        raise ValueError("New password must be at least 6 characters.")

    resolved_path = get_db_path(db_path)
    if use_argon2:
        new_hash = hash_password_argon2(new_password)
        new_salt = "argon2id"
    else:
        new_hash, new_salt = hash_password(new_password)

    sql = """
        UPDATE users
        SET password_hash = ?, salt = ?, updated_at = CURRENT_TIMESTAMP
        WHERE username = ?
    """

    with get_connection(resolved_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, (new_hash, new_salt, username.strip().lower()))
        return cursor.rowcount > 0


def update_user_role(
    username: str,
    new_role: str,
    db_path: Optional[Union[str, Path]] = None,
    actor_role: Optional[str] = None,
    actor_username: Optional[str] = None,
) -> bool:
    """
    Update a user's assigned role (`Admin`, `Teacher`, `Student`) and record the change in `audit_logs`.
    """
    _require_admin_actor(actor_role)
    role_clean = str(new_role or "").strip()
    if role_clean not in VALID_ROLES:
        raise ValueError(f"Invalid role '{new_role}'. Must be one of {VALID_ROLES}.")

    uname = username.strip().lower()
    resolved_path = get_db_path(db_path)
    with get_connection(resolved_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT role FROM users WHERE username = ?", (uname,))
        prev = cur.fetchone()
        if not prev:
            return False
        old_role = prev["role"]
        cur.execute(
            "UPDATE users SET role = ?, updated_at = CURRENT_TIMESTAMP WHERE username = ?",
            (role_clean, uname),
        )
        conn.execute(
            """
            INSERT INTO audit_logs (actor_username, actor_role, action, target, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(actor_username or "admin"),
                str(actor_role or ROLE_ADMIN),
                "Change User Role",
                uname,
                f"{old_role} -> {role_clean}",
            ),
        )
        return cur.rowcount > 0


def delete_user(
    username: str,
    db_path: Optional[Union[str, Path]] = None,
    actor_role: Optional[str] = None,
) -> bool:
    """
    Delete a user account by username.
    
    Args:
        username: Username to delete.
        db_path: Optional SQLite database path.
        actor_role: Optional caller role; when provided, must be Admin.
        
    Returns:
        bool: True if deleted, False if user not found.
    """
    _require_admin_actor(actor_role)
    resolved_path = get_db_path(db_path)
    sql = "DELETE FROM users WHERE username = ?"

    with get_connection(resolved_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, (username.strip().lower(),))
        return cursor.rowcount > 0


def seed_default_users_if_empty(
    db_path: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Initialize standard role-based accounts (Admin, Teacher, Student) if the users table is empty.
    
    Notice: No plaintext passwords are saved to disk or database. All credentials are salted
    and hashed via hashlib.scrypt with random 256-bit salts.
    
    Args:
        db_path: Optional SQLite database path.
        
    Returns:
        Dict[str, Any]: Summary of seeding results.
    """
    resolved_path = get_db_path(db_path)
    init_db(resolved_path)

    existing = list_users(db_path=resolved_path)
    if existing:
        return {
            "status": "already_seeded",
            "message": f"Database already contains {len(existing)} users.",
            "user_count": len(existing)
        }

    # Discover an existing student_id for the student account if students table has records
    default_student_id = "STU1001"
    try:
        with get_connection(resolved_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT student_id, full_name FROM students LIMIT 1;")
            s_row = cursor.fetchone()
            if s_row:
                default_student_id = s_row["student_id"]
    except Exception:
        pass

    created_users = []

    # 1. Admin Account
    admin_u = create_user(
        username="admin",
        password=DEFAULT_ADMIN_PASSWORD,
        role=ROLE_ADMIN,
        full_name="System Administrator",
        db_path=resolved_path
    )
    created_users.append(admin_u["username"])

    # 2. Teacher Account
    teacher_u = create_user(
        username="teacher",
        password=DEFAULT_TEACHER_PASSWORD,
        role=ROLE_TEACHER,
        full_name="Prof. Sarah Jenkins",
        db_path=resolved_path
    )
    created_users.append(teacher_u["username"])

    # 3. Student Account
    student_u = create_user(
        username="student",
        password=DEFAULT_STUDENT_PASSWORD,
        role=ROLE_STUDENT,
        full_name="Kavya Sharma",
        student_id=default_student_id,
        db_path=resolved_path
    )
    created_users.append(student_u["username"])

    logger.info(f"Seeded {len(created_users)} default role accounts into SQLite.")

    return {
        "status": "seeded",
        "message": f"Successfully created initial role-based accounts: {', '.join(created_users)}.",
        "user_count": len(created_users),
        "created_users": created_users
    }
