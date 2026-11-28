"""
dataset/generate_large_cohort.py - 1,000-Student, 5-Cluster (20-Section) & 15-Teacher Seeder.

Idempotently seeds:
  - 1,000 students (STU1001-STU2000) across 5 clusters (Cluster-1..Cluster-5),
    with 4 sections per cluster (20 sections total, 50 students/section).
  - Attendance records and Mid-Sem, End-Sem, and CCA marks per student.
  - 15 Argon2id-hashed Faculty/Teacher accounts (`faculty_01@edutrack.local` ..
    `faculty_15@edutrack.local`) with `student_id = NULL` and `PRAGMA foreign_keys = ON`.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.academic_manager import DuplicateSubjectError, add_subject
from src.auth import ROLE_TEACHER
from src.db import get_connection, get_db_path, init_db
from src.security.auth import hash_password_argon2

CLUSTERS: List[Tuple[str, str, Tuple[float, float], Tuple[float, float]]] = [
    ("Cluster-1", "Steady Core Learners", (76.0, 88.0), (70.0, 84.0)),
    ("Cluster-2", "High-Momentum Achievers", (88.0, 98.0), (84.0, 97.0)),
    ("Cluster-3", "Attendance-Sensitive Learners", (56.0, 72.0), (62.0, 76.0)),
    ("Cluster-4", "Exam-Focused Specialists", (72.0, 85.0), (64.0, 79.0)),
    ("Cluster-5", "Intensive Support Priority", (50.0, 68.0), (42.0, 60.0)),
]

SUBJECTS_CATALOG: List[Tuple[str, str, str, int]] = [
    ("MATH401", "Mathematics", "CSE", 4),
    ("CS401", "Data Structures", "CSE", 4),
    ("CS402", "Database Systems", "CSE", 4),
    ("CS403", "Operating Systems", "CSE", 4),
    ("CS404", "Computer Networks", "CSE", 4),
]

_FIRST_NAMES = [
    "Aarav", "Diya", "Kabir", "Ananya", "Rohan", "Meera", "Vikram", "Sneha",
    "Arjun", "Pooja", "Siddharth", "Neha", "Aditya", "Kavya", "Devansh",
    "Ishaan", "Tanya", "Harshit", "Nidhi", "Pranav", "Shreya", "Vivaan",
    "Riya", "Karan", "Aditi",
]
_LAST_NAMES = [
    "Sharma", "Patel", "Verma", "Iyer", "Kulkarni", "Nair", "Singh", "Reddy",
    "Das", "Menon", "Jain", "Gupta", "Rao", "Mishra", "Tiwari", "Malhotra",
    "Joshi", "Deshmukh", "Sengupta", "Bhat",
]
_SECTION_LETTERS = ("A", "B", "C", "D")


def build_large_cohort_df(seed: int = 42) -> pd.DataFrame:
    """Build deterministic 1,000-student cohort across 5 clusters and 20 sections (50/section)."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    stu_num = 1001

    for c_idx, (cluster_id, cluster_label, att_range, score_range) in enumerate(CLUSTERS, start=1):
        for sec_letter in _SECTION_LETTERS:
            section = f"C{c_idx}-Sec-{sec_letter}"
            for i in range(50):
                sid = f"STU{stu_num}"
                fname = f"{_FIRST_NAMES[(stu_num + i) % len(_FIRST_NAMES)]} {_LAST_NAMES[(stu_num * 3 + i) % len(_LAST_NAMES)]}"
                email = f"{sid.lower()}@edutrack.local"
                subj_code, subj_name, dept, sem = SUBJECTS_CATALOG[(stu_num + i) % len(SUBJECTS_CATALOG)]

                att_pct = round(rng.uniform(*att_range), 1)
                mid_sem = round(max(0.0, min(100.0, rng.uniform(*score_range) + rng.uniform(-5, 5))), 1)
                end_sem = round(max(0.0, min(100.0, rng.uniform(*score_range) + rng.uniform(-4, 6))), 1)
                cca = round(max(0.0, min(100.0, rng.uniform(*score_range) + rng.uniform(-3, 7))), 1)

                rows.append(
                    {
                        "student_id": sid,
                        "full_name": fname,
                        "email": email,
                        "department": dept,
                        "semester": sem,
                        "section": section,
                        "cluster_id": cluster_id,
                        "cluster_label": cluster_label,
                        "subject_code": subj_code,
                        "subject": subj_name,
                        "attendance_pct": att_pct,
                        "mid_sem_marks": mid_sem,
                        "end_sem_marks": end_sem,
                        "cca_marks": cca,
                    }
                )
                stu_num += 1

    return pd.DataFrame(rows)


def seed_large_cohort(
    db_path: Optional[Union[str, Path]] = None,
    include_teachers: bool = True,
) -> Dict[str, Any]:
    """
    Idempotently seed 1,000 students (5 clusters x 4 sections = 20 sections),
    attendance records, Mid-Sem/End-Sem/CCA marks, and 15 Argon2id-hashed Faculty accounts.
    """
    resolved_db = get_db_path(db_path)
    init_db(resolved_db)

    for code, name, dept, sem in SUBJECTS_CATALOG:
        try:
            add_subject(code, name, dept, sem, db_path=resolved_db)
        except DuplicateSubjectError:
            pass

    df = build_large_cohort_df()
    students_payload = [
        (
            r["student_id"],
            r["full_name"],
            r["email"],
            r["department"],
            int(r["semester"]),
            2024,
            r["section"],
            r["cluster_id"],
            r["cluster_label"],
            "Active",
        )
        for _, r in df.iterrows()
    ]

    academic_inserted = 0
    attendance_inserted = 0
    teachers_seeded = 0

    with get_connection(resolved_db) as conn:
        conn.executemany(
            """
            INSERT INTO students (
                student_id, full_name, email, department, semester,
                enrollment_year, section, cluster_id, cluster_label, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                full_name = excluded.full_name,
                email = excluded.email,
                section = excluded.section,
                cluster_id = excluded.cluster_id,
                cluster_label = excluded.cluster_label,
                updated_at = CURRENT_TIMESTAMP;
            """,
            students_payload,
        )

        # Idempotent academic & attendance seeding for STU1001-STU2000
        existing_large_marks = conn.execute(
            "SELECT COUNT(*) FROM academic_records WHERE student_id LIKE 'STU1%' OR student_id = 'STU2000';"
        ).fetchone()[0]

        if existing_large_marks == 0:
            mark_rows: List[Tuple[str, str, str, str, float, float, str]] = []
            att_rows: List[Tuple[str, str, str, str, str]] = []
            for _, r in df.iterrows():
                sid = r["student_id"]
                scode = r["subject_code"]
                sec = r["section"]
                for atype, col in (("Mid-Sem", "mid_sem_marks"), ("End-Sem", "end_sem_marks"), ("CCA", "cca_marks")):
                    mark_rows.append((sid, scode, f"{r['subject']} Core", atype, float(r[col]), 100.0, "2026-10-20"))
                # 5 representative attendance sessions matching attendance_pct
                present_n = max(0, min(5, round(float(r["attendance_pct"]) / 100.0 * 5)))
                for d_idx in range(5):
                    status = "Present" if d_idx < present_n else "Absent"
                    att_rows.append((sid, scode, sec, f"2026-10-{d_idx + 1:02d}", status))

            conn.executemany(
                """
                INSERT INTO academic_records (
                    student_id, subject_code, topic, assessment_type,
                    marks_obtained, max_marks, recorded_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                mark_rows,
            )
            academic_inserted = len(mark_rows)

            conn.executemany(
                """
                INSERT INTO attendance_records (
                    student_id, subject_code, section, session_date, status
                ) VALUES (?, ?, ?, ?, ?);
                """,
                att_rows,
            )
            attendance_inserted = len(att_rows)

        if include_teachers:
            raw_pwd = os.getenv("EDUTRACK_TEACHER_PASSWORD", "TeacherPass@123")
            # Hash once per batch or per teacher — Argon2id is fast for 15 accounts
            shared_hash = hash_password_argon2(raw_pwd)
            for t_idx in range(1, 16):
                uname = f"faculty_{t_idx:02d}@edutrack.local"
                cluster_id = f"Cluster-{((t_idx - 1) % 5) + 1}"
                subj_name = SUBJECTS_CATALOG[(t_idx - 1) % len(SUBJECTS_CATALOG)][1]
                fname = f"Prof. Faculty {t_idx:02d} ({cluster_id} • {subj_name})"
                exists = conn.execute("SELECT 1 FROM users WHERE username = ? LIMIT 1", (uname,)).fetchone()
                if not exists:
                    conn.execute(
                        """
                        INSERT INTO users (username, password_hash, salt, role, full_name, student_id, is_active)
                        VALUES (?, ?, 'argon2id', ?, ?, NULL, 1)
                        """,
                        (uname, shared_hash, ROLE_TEACHER, fname),
                    )
                    teachers_seeded += 1

    return {
        "students_seeded": len(df),
        "clusters": 5,
        "sections": 20,
        "academic_records_added": academic_inserted,
        "attendance_records_added": attendance_inserted,
        "teachers_seeded": teachers_seeded,
        "db_path": str(resolved_db),
    }


if __name__ == "__main__":
    summary = seed_large_cohort(include_teachers=True)
    print(f"Large cohort seeded: {summary}")
