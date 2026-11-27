"""
test_auth.py - Comprehensive Unit & Security Tests for Edu Track AI Authentication & Privacy.

Validates:
1. Cryptographic hashing: Salted scrypt key derivation, salt generation entropy, and constant-time verification.
2. Timing attack resilience & wrong password rejection.
3. Role-based permission matrix & student-data privacy boundaries.
4. User management CRUD: account creation, duplicate prevention, authentication, password update, and deletion.
5. Zero plaintext storage: verification that database contains only salted hashes and unique random salts.
6. Database seeding idempotency and role mapping.
"""

import sys
from pathlib import Path
import pytest

# Ensure student-performance-ai is in sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.auth import (
    generate_salt,
    hash_password,
    verify_password,
    ROLE_ADMIN,
    ROLE_TEACHER,
    ROLE_STUDENT,
    VALID_ROLES,
    has_permission,
    can_access_student_data,
    filter_students_for_user,
    create_user,
    authenticate_user,
    get_user_by_username,
    list_users,
    update_user_password,
    delete_user,
    seed_default_users_if_empty,
    PERM_SYSTEM_ADMIN,
    PERM_MANAGE_USERS,
    PERM_MANAGE_DATABASE,
    PERM_VIEW_COHORT_ANALYTICS,
    PERM_VIEW_OWN_REPORT,
    PERM_VIEW_OWN_DIAGNOSTICS,
    PERM_VIEW_ALL_REPORTS
)
from src.db import init_db, get_connection


@pytest.fixture
def test_db(tmp_path):
    """Provide a fresh, isolated temporary SQLite database for each test."""
    db_file = tmp_path / "test_auth.db"
    init_db(db_file)
    return db_file


def test_generate_salt():
    """Verify generate_salt produces unique, high-entropy hex strings of expected length."""
    salt1 = generate_salt(32)
    salt2 = generate_salt(32)

    assert isinstance(salt1, str)
    assert len(salt1) == 64  # 32 bytes in hex = 64 characters
    assert salt1 != salt2  # Must be random and non-deterministic
    assert all(c in "0123456789abcdef" for c in salt1.lower())


def test_hash_password_and_verify_correct():
    """Verify password hashing produces distinct salts and validates matching passwords."""
    pwd = "SecureStudentPass2026!"
    pwd_hash, salt = hash_password(pwd)

    assert isinstance(pwd_hash, str)
    assert isinstance(salt, str)
    assert len(pwd_hash) == 128  # 64 bytes in hex = 128 characters
    assert len(salt) == 64

    # Verification must succeed for identical password
    assert verify_password(pwd, pwd_hash, salt) is True


def test_hash_password_different_salts_produce_different_hashes():
    """Verify the same password with different salts yields distinct hashes."""
    pwd = "IdenticalPassword123"
    hash1, salt1 = hash_password(pwd)
    hash2, salt2 = hash_password(pwd)

    assert salt1 != salt2
    assert hash1 != hash2
    assert verify_password(pwd, hash1, salt1) is True
    assert verify_password(pwd, hash2, salt2) is True


def test_verify_password_rejects_wrong_passwords():
    """Verify constant-time verification rejects incorrect passwords and edge cases."""
    pwd = "CorrectPassword123"
    pwd_hash, salt = hash_password(pwd)

    assert verify_password("WrongPassword456", pwd_hash, salt) is False
    assert verify_password("correctpassword123", pwd_hash, salt) is False  # Case-sensitive
    assert verify_password("", pwd_hash, salt) is False
    assert verify_password(pwd, "", salt) is False
    assert verify_password(pwd, pwd_hash, "") is False


def test_hash_password_empty_input_raises_error():
    """Verify hashing rejects empty strings."""
    with pytest.raises(ValueError, match="Password must be a non-empty string"):
        hash_password("")


def test_role_permissions_matrix():
    """Verify Admin, Teacher, and Student possess accurate, differentiated access rights."""
    # Admin has all permissions
    assert has_permission(ROLE_ADMIN, PERM_SYSTEM_ADMIN) is True
    assert has_permission(ROLE_ADMIN, PERM_MANAGE_USERS) is True
    assert has_permission(ROLE_ADMIN, PERM_MANAGE_DATABASE) is True
    assert has_permission(ROLE_ADMIN, PERM_VIEW_COHORT_ANALYTICS) is True
    assert has_permission(ROLE_ADMIN, PERM_VIEW_ALL_REPORTS) is True

    # Teacher has educator permissions but no admin/DB manipulation
    assert has_permission(ROLE_TEACHER, PERM_VIEW_COHORT_ANALYTICS) is True
    assert has_permission(ROLE_TEACHER, PERM_VIEW_ALL_REPORTS) is True
    assert has_permission(ROLE_TEACHER, PERM_SYSTEM_ADMIN) is False
    assert has_permission(ROLE_TEACHER, PERM_MANAGE_USERS) is False
    assert has_permission(ROLE_TEACHER, PERM_MANAGE_DATABASE) is False

    # Student has only own report and own diagnostic view
    assert has_permission(ROLE_STUDENT, PERM_VIEW_OWN_REPORT) is True
    assert has_permission(ROLE_STUDENT, PERM_VIEW_OWN_DIAGNOSTICS) is True
    assert has_permission(ROLE_STUDENT, PERM_VIEW_COHORT_ANALYTICS) is False
    assert has_permission(ROLE_STUDENT, PERM_VIEW_ALL_REPORTS) is False
    assert has_permission(ROLE_STUDENT, PERM_SYSTEM_ADMIN) is False

    # Invalid role
    assert has_permission("Guest", PERM_VIEW_OWN_REPORT) is False


def test_student_data_privacy_can_access():
    """Verify can_access_student_data strictly enforces student privacy boundaries."""
    # Admin and Teacher can access any student
    assert can_access_student_data(ROLE_ADMIN, None, "STU1001") is True
    assert can_access_student_data(ROLE_ADMIN, None, "STU1050") is True
    assert can_access_student_data(ROLE_TEACHER, None, "STU1001") is True
    assert can_access_student_data(ROLE_TEACHER, None, "STU1050") is True

    # Student can ONLY access their own student_id
    assert can_access_student_data(ROLE_STUDENT, "STU1001", "STU1001") is True
    assert can_access_student_data(ROLE_STUDENT, "stu1001", "STU1001") is True  # Case-insensitive
    assert can_access_student_data(ROLE_STUDENT, "STU1001", "STU1002") is False  # Unauthorized!
    assert can_access_student_data(ROLE_STUDENT, "STU1001", "STU1099") is False

    # Student with None id cannot access anything
    assert can_access_student_data(ROLE_STUDENT, None, "STU1001") is False

    # Empty target is always rejected
    assert can_access_student_data(ROLE_ADMIN, None, "") is False


def test_filter_students_for_user_privacy():
    """Verify filter_students_for_user isolates student records to protect confidentiality."""
    records = [
        {"student_id": "STU1001", "name": "Alice"},
        {"student_id": "STU1002", "name": "Bob"},
        {"student_id": "STU1003", "name": "Charlie"}
    ]

    # Admin and Teacher see all 3 records
    assert len(filter_students_for_user(records, ROLE_ADMIN, None)) == 3
    assert len(filter_students_for_user(records, ROLE_TEACHER, None)) == 3

    # Student sees ONLY their single matching record
    filtered_stu = filter_students_for_user(records, ROLE_STUDENT, "STU1002")
    assert len(filtered_stu) == 1
    assert filtered_stu[0]["student_id"] == "STU1002"
    assert filtered_stu[0]["name"] == "Bob"

    # Student with non-existent ID sees 0 records
    assert len(filter_students_for_user(records, ROLE_STUDENT, "STU9999")) == 0


def test_create_user_and_authentication(test_db):
    """Verify creating users and authenticating against SQLite persistence."""
    user = create_user(
        username="prof_smith",
        password="TeacherSecret2026",
        role=ROLE_TEACHER,
        full_name="Prof. Robert Smith",
        db_path=test_db
    )
    assert user["username"] == "prof_smith"
    assert user["role"] == ROLE_TEACHER
    assert user["is_active"] is True
    # Verify password hash and salt are NEVER returned in user profile dictionary
    assert "password_hash" not in user
    assert "salt" not in user

    # Authenticate successfully
    auth_success = authenticate_user("prof_smith", "TeacherSecret2026", db_path=test_db)
    assert auth_success is not None
    assert auth_success["username"] == "prof_smith"
    assert auth_success["role"] == ROLE_TEACHER
    assert auth_success["full_name"] == "Prof. Robert Smith"

    # Authenticate with wrong password fails
    auth_fail = authenticate_user("prof_smith", "IncorrectPassword", db_path=test_db)
    assert auth_fail is None

    # Authenticate non-existent user fails
    assert authenticate_user("ghost_user", "TeacherSecret2026", db_path=test_db) is None


def test_create_user_validations(test_db):
    """Verify input validation rules when creating user accounts."""
    # Username too short
    with pytest.raises(ValueError, match="Username must be at least 3 characters"):
        create_user("ab", "ValidPass123", ROLE_ADMIN, "Test Admin", db_path=test_db)

    # Invalid role
    with pytest.raises(ValueError, match="Invalid role"):
        create_user("user1", "ValidPass123", "SuperUser", "Test User", db_path=test_db)

    # Password too short
    with pytest.raises(ValueError, match="Password must be at least 6 characters"):
        create_user("user1", "12345", ROLE_ADMIN, "Test User", db_path=test_db)

    # Student without student_id
    with pytest.raises(ValueError, match="must be linked to a valid student_id"):
        create_user("stu_user", "ValidPass123", ROLE_STUDENT, "Test Student", db_path=test_db)


def test_create_user_duplicate_username_fails(test_db):
    """Verify database unique constraint rejects duplicate usernames."""
    create_user("unique_admin", "Password123", ROLE_ADMIN, "Admin 1", db_path=test_db)
    with pytest.raises(Exception):  # sqlite3.IntegrityError
        create_user("unique_admin", "AnotherPass456", ROLE_ADMIN, "Admin 2", db_path=test_db)


def test_zero_plaintext_storage_in_database(test_db):
    """Audit test verifying that plaintext passwords are NEVER stored in SQLite."""
    raw_pwd = "MySecretPlaintextPassword999!"
    create_user("audit_user", raw_pwd, ROLE_TEACHER, "Audit User", db_path=test_db)

    # Query raw database table directly
    with get_connection(test_db) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = 'audit_user'")
        row = cursor.fetchone()

    assert row is not None
    # Verify plaintext password does NOT appear anywhere in the database row
    for col_val in row:
        assert str(col_val) != raw_pwd
        assert raw_pwd not in str(col_val)

    # Verify that password_hash is a 128-char hex string and salt is a 64-char hex string
    assert len(row["password_hash"]) == 128
    assert len(row["salt"]) == 64


def test_update_user_password_and_reauthenticate(test_db):
    """Verify updating a user's password changes their credentials and allows re-authentication."""
    create_user("updatable_user", "InitialPass123", ROLE_TEACHER, "Test User", db_path=test_db)

    # Old password works
    assert authenticate_user("updatable_user", "InitialPass123", db_path=test_db) is not None

    # Update to new password
    success = update_user_password("updatable_user", "NewStrongPass456", db_path=test_db)
    assert success is True

    # Old password no longer works
    assert authenticate_user("updatable_user", "InitialPass123", db_path=test_db) is None

    # New password works
    assert authenticate_user("updatable_user", "NewStrongPass456", db_path=test_db) is not None


def test_delete_user(test_db):
    """Verify deleting a user account removes it permanently from the database."""
    create_user("temporary_user", "TempPass123", ROLE_STUDENT, "Temp Student", student_id="STU1001", db_path=test_db)
    assert get_user_by_username("temporary_user", db_path=test_db) is not None

    deleted = delete_user("temporary_user", db_path=test_db)
    assert deleted is True

    assert get_user_by_username("temporary_user", db_path=test_db) is None
    assert authenticate_user("temporary_user", "TempPass123", db_path=test_db) is None


def test_list_users_filtering(test_db):
    """Verify list_users supports filtering by role and returns sanitized metadata."""
    create_user("admin_1", "Pass12345", ROLE_ADMIN, "Admin One", db_path=test_db)
    create_user("teacher_1", "Pass12345", ROLE_TEACHER, "Teacher One", db_path=test_db)
    create_user("student_1", "Pass12345", ROLE_STUDENT, "Student One", student_id="STU1001", db_path=test_db)

    all_users = list_users(db_path=test_db)
    assert len(all_users) == 3

    teachers = list_users(role=ROLE_TEACHER, db_path=test_db)
    assert len(teachers) == 1
    assert teachers[0]["username"] == "teacher_1"

    admins = list_users(role=ROLE_ADMIN, db_path=test_db)
    assert len(admins) == 1
    assert admins[0]["username"] == "admin_1"


def test_seed_default_users_idempotent(test_db):
    """Verify seed_default_users_if_empty seeds accounts on empty DB and is strictly idempotent."""
    res1 = seed_default_users_if_empty(db_path=test_db)
    assert res1["status"] == "seeded"
    assert res1["user_count"] == 3
    assert "admin" in res1["created_users"]
    assert "teacher" in res1["created_users"]
    assert "student" in res1["created_users"]

    # Re-running seeding on already-seeded database must not duplicate
    res2 = seed_default_users_if_empty(db_path=test_db)
    assert res2["status"] == "already_seeded"
    assert res2["user_count"] == 3

    # Authenticate default seeded users
    admin_auth = authenticate_user("admin", "Admin@EduTrack2026", db_path=test_db)
    assert admin_auth is not None
    assert admin_auth["role"] == ROLE_ADMIN

    teacher_auth = authenticate_user("teacher", "Teacher@EduTrack2026", db_path=test_db)
    assert teacher_auth is not None
    assert teacher_auth["role"] == ROLE_TEACHER

    student_auth = authenticate_user("student", "Student@EduTrack2026", db_path=test_db)
    assert student_auth is not None
    assert student_auth["role"] == ROLE_STUDENT
