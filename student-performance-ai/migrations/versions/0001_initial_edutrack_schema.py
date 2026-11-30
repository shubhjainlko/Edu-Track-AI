"""Initial cross-dialect Edu Track AI schema (SQLite & PostgreSQL).

Revision ID: 0001_initial_edutrack
Revises:
Create Date: 2026-11-30 18:25:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_edutrack"
down_revision = None
branch_labels = None
depends_on = None


def _existing_tables() -> set[str]:
    bind = op.get_bind()
    return set(sa.inspect(bind).get_table_names())


def upgrade() -> None:
    existing = _existing_tables()

    if "students" not in existing:
        op.create_table(
            "students",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("student_id", sa.Text(), nullable=False, unique=True),
            sa.Column("full_name", sa.Text(), nullable=False),
            sa.Column("department", sa.Text()),
            sa.Column("semester", sa.Integer()),
            sa.Column("section", sa.Text()),
            sa.Column("cluster_id", sa.Text()),
            sa.Column("email", sa.Text()),
            sa.Column("created_at", sa.Text(), server_default=sa.text("CURRENT_TIMESTAMP")),
        )
        op.create_index("idx_students_student_id", "students", ["student_id"], unique=False)
        op.create_index("idx_students_section", "students", ["section"], unique=False)

    if "subjects" not in existing:
        op.create_table(
            "subjects",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("subject_code", sa.Text(), nullable=False, unique=True),
            sa.Column("subject_name", sa.Text(), nullable=False),
            sa.Column("department", sa.Text()),
            sa.Column("semester", sa.Integer()),
        )

    if "academic_records" not in existing:
        op.create_table(
            "academic_records",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("student_id", sa.Text(), nullable=False),
            sa.Column("subject_code", sa.Text(), nullable=False),
            sa.Column("topic", sa.Text()),
            sa.Column("assessment_type", sa.Text(), nullable=False),
            sa.Column("marks_obtained", sa.Float(), nullable=False),
            sa.Column("max_marks", sa.Float(), nullable=False),
            sa.Column("recorded_date", sa.Text(), server_default=sa.text("CURRENT_DATE")),
        )
        op.create_index("idx_academic_student_id", "academic_records", ["student_id"], unique=False)
        op.create_index("idx_academic_subject_code", "academic_records", ["subject_code"], unique=False)

    if "attendance_records" not in existing:
        op.create_table(
            "attendance_records",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("student_id", sa.Text(), nullable=False),
            sa.Column("subject_code", sa.Text(), nullable=False),
            sa.Column("section", sa.Text()),
            sa.Column("session_date", sa.Text(), server_default=sa.text("CURRENT_DATE")),
            sa.Column("status", sa.Text(), nullable=False),
        )
        op.create_index("idx_attendance_student_id", "attendance_records", ["student_id"], unique=False)
        op.create_index("idx_attendance_session_date", "attendance_records", ["session_date"], unique=False)

    if "users" not in existing:
        op.create_table(
            "users",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("username", sa.Text(), nullable=False, unique=True),
            sa.Column("password_hash", sa.Text(), nullable=False),
            sa.Column("salt", sa.Text(), nullable=False),
            sa.Column("role", sa.Text(), nullable=False),
            sa.Column("full_name", sa.Text(), nullable=False),
            sa.Column("student_id", sa.Text()),
            sa.Column("is_active", sa.Integer(), nullable=False, server_default="1"),
            sa.Column("created_at", sa.Text(), server_default=sa.text("CURRENT_TIMESTAMP")),
            sa.Column("updated_at", sa.Text(), server_default=sa.text("CURRENT_TIMESTAMP")),
        )

    if "audit_logs" not in existing:
        op.create_table(
            "audit_logs",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("actor_username", sa.Text(), nullable=False),
            sa.Column("actor_role", sa.Text(), nullable=False),
            sa.Column("action", sa.Text(), nullable=False),
            sa.Column("target", sa.Text()),
            sa.Column("details", sa.Text()),
            sa.Column("created_at", sa.Text(), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        )
        op.create_index("idx_audit_logs_created_at", "audit_logs", ["created_at"], unique=False)


def downgrade() -> None:
    existing = _existing_tables()
    for tbl in ("audit_logs", "users", "attendance_records", "academic_records", "subjects", "students"):
        if tbl in existing:
            op.drop_table(tbl)
