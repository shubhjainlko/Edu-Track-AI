"""
generate_cluster_cohort.py - Cluster-1 Cohort & Argon2id Local Test Account Seeder.

Generates 15 CSE Semester 4 students (5 each in Sec-A, Sec-B, Sec-C) sharing
`cluster_id="Cluster-1"` ("Steady Core Learners") across Mathematics, Data Structures,
Database Systems, Operating Systems, and Computer Networks. Also provides a local-only
helper to seed sample Admin, Teacher, and Student accounts hashed with `argon2id`.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union
import pandas as pd

_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

try:
    from src.db import get_connection, get_db_path, init_db, upsert_student
    from src.academic_manager import add_subject, DuplicateSubjectError
    from src.security.auth import hash_password_argon2
    from src.auth import ROLE_ADMIN, ROLE_TEACHER, ROLE_STUDENT
except ImportError:
    from db import get_connection, get_db_path, init_db, upsert_student
    from academic_manager import add_subject, DuplicateSubjectError
    from security.auth import hash_password_argon2
    from auth import ROLE_ADMIN, ROLE_TEACHER, ROLE_STUDENT


COHORT_SUBJECTS = [
    ("MATH401", "Mathematics", "CSE", 4),
    ("CS401", "Data Structures", "CSE", 4),
    ("CS402", "Database Systems", "CSE", 4),
    ("CS403", "Operating Systems", "CSE", 4),
    ("CS404", "Computer Networks", "CSE", 4),
]


def build_cluster_cohort_df() -> pd.DataFrame:
    """Build a 15-student cohort (5 per section across Sec-A/B/C) in Cluster-1."""
    students = [
        # Section A (5 students)
        ("STU201", "Aarav Sharma", "aarav.sharma@edutrack.local", "CSE", 4, "Sec-A", "Mathematics", "Linear Algebra", 82.0, 9.5, 76.0, 78.0, 75.0, 77.0, 82.0, "Low"),
        ("STU202", "Diya Patel", "diya.patel@edutrack.local", "CSE", 4, "Sec-A", "Data Structures", "Trees & Graphs", 84.0, 10.0, 80.0, 82.0, 79.0, 81.0, 85.0, "Low"),
        ("STU203", "Kabir Verma", "kabir.verma@edutrack.local", "CSE", 4, "Sec-A", "Database Systems", "SQL Normalization", 79.0, 8.5, 72.0, 74.0, 70.0, 73.0, 78.0, "Medium"),
        ("STU204", "Ananya Iyer", "ananya.iyer@edutrack.local", "CSE", 4, "Sec-A", "Operating Systems", "Deadlocks & Scheduling", 85.0, 10.5, 81.0, 80.0, 78.0, 80.0, 84.0, "Low"),
        ("STU205", "Rohan Kulkarni", "rohan.kulkarni@edutrack.local", "CSE", 4, "Sec-A", "Computer Networks", "TCP Congestion Control", 78.0, 8.0, 70.0, 73.0, 69.0, 71.0, 76.0, "Medium"),

        # Section B (5 students)
        ("STU206", "Meera Nair", "meera.nair@edutrack.local", "CSE", 4, "Sec-B", "Mathematics", "Probability & Bayes", 81.0, 9.0, 75.0, 77.0, 74.0, 76.0, 80.0, "Low"),
        ("STU207", "Vikram Singh", "vikram.singh@edutrack.local", "CSE", 4, "Sec-B", "Data Structures", "Dynamic Programming", 80.0, 9.0, 73.0, 75.0, 72.0, 74.0, 79.0, "Medium"),
        ("STU208", "Sneha Reddy", "sneha.reddy@edutrack.local", "CSE", 4, "Sec-B", "Database Systems", "Indexing & Transactions", 86.0, 11.0, 83.0, 84.0, 81.0, 83.0, 87.0, "Low"),
        ("STU209", "Arjun Das", "arjun.das@edutrack.local", "CSE", 4, "Sec-B", "Operating Systems", "Virtual Memory & Paging", 79.0, 8.5, 71.0, 74.0, 70.0, 72.0, 77.0, "Medium"),
        ("STU210", "Pooja Menon", "pooja.menon@edutrack.local", "CSE", 4, "Sec-B", "Computer Networks", "Subnetting & Routing", 83.0, 9.5, 78.0, 79.0, 77.0, 78.0, 82.0, "Low"),

        # Section C (5 students)
        ("STU211", "Siddharth Jain", "siddharth.jain@edutrack.local", "CSE", 4, "Sec-C", "Mathematics", "Matrices & Eigenvalues", 82.0, 9.5, 77.0, 78.0, 75.0, 77.0, 81.0, "Low"),
        ("STU212", "Neha Gupta", "neha.gupta@edutrack.local", "CSE", 4, "Sec-C", "Data Structures", "Recursion & Backtracking", 84.0, 10.0, 79.0, 81.0, 78.0, 80.0, 84.0, "Low"),
        ("STU213", "Aditya Rao", "aditya.rao@edutrack.local", "CSE", 4, "Sec-C", "Database Systems", "Joins & Query Tuning", 78.0, 8.0, 71.0, 72.0, 68.0, 70.0, 75.0, "Medium"),
        ("STU214", "Kavya Mishra", "kavya.mishra@edutrack.local", "CSE", 4, "Sec-C", "Operating Systems", "Synchronization & Semaphores", 85.0, 10.5, 82.0, 83.0, 80.0, 82.0, 86.0, "Low"),
        ("STU215", "Devansh Tiwari", "devansh.tiwari@edutrack.local", "CSE", 4, "Sec-C", "Computer Networks", "DNS, HTTP & Sockets", 80.0, 9.0, 74.0, 76.0, 73.0, 75.0, 79.0, "Medium"),
    ]

    columns = [
        "student_id", "name", "email", "department", "semester", "section",
        "subject", "weak_topic", "attendance_pct", "study_hours_per_week",
        "assignment_avg", "quiz_avg", "historical_score", "final_exam_score",
        "followup_score", "risk_label",
    ]
    df = pd.DataFrame(students, columns=columns)
    df["cluster_id"] = "Cluster-1"
    df["cluster_label"] = "Steady Core Learners"
    return df


def seed_cluster_cohort_and_users(
    db_path: Optional[Union[str, Path]] = None,
    include_demo_users: bool = True,
) -> Dict[str, Any]:
    """
    Seed the 15 Cluster-1 students, 5 core subjects, and (optionally) local-only
    Argon2id-hashed Admin, Teacher, and Student test accounts into SQLite.
    """
    resolved_db = get_db_path(db_path)
    init_db(resolved_db)

    cohort_df = build_cluster_cohort_df()
    students_seeded = 0
    for _, row in cohort_df.iterrows():
        upsert_student(
            {
                "student_id": row["student_id"],
                "full_name": row["name"],
                "email": row["email"],
                "department": row["department"],
                "semester": int(row["semester"]),
                "enrollment_year": 2024,
                "status": "Active",
            },
            db_path=resolved_db,
        )
        students_seeded += 1

    subjects_seeded = 0
    for code, name, dept, sem in COHORT_SUBJECTS:
        try:
            add_subject(code, name, dept, sem, db_path=resolved_db)
            subjects_seeded += 1
        except DuplicateSubjectError:
            pass

    users_seeded = []
    if include_demo_users:
        demo_accounts = [
            (
                "admin_local",
                os.getenv("EDUTRACK_ADMIN_PASSWORD", "Admin@EduTrack2026"),
                ROLE_ADMIN,
                "Local Admin (Test)",
                None,
            ),
            (
                "teacher_local",
                os.getenv("EDUTRACK_TEACHER_PASSWORD", "Teacher@EduTrack2026"),
                ROLE_TEACHER,
                "Local Teacher (Test)",
                None,
            ),
            (
                "student_stu201",
                os.getenv("EDUTRACK_STUDENT_PASSWORD", "Student@EduTrack2026"),
                ROLE_STUDENT,
                "Aarav Sharma",
                "STU201",
            ),
        ]
        with get_connection(resolved_db) as conn:
            for uname, raw_pwd, role, fname, sid in demo_accounts:
                existing = conn.execute(
                    "SELECT 1 FROM users WHERE username = ? LIMIT 1", (uname,)
                ).fetchone()
                if not existing:
                    effective_sid = sid
                    if effective_sid is not None:
                        sid_taken = conn.execute(
                            "SELECT 1 FROM users WHERE student_id = ? AND username != ? LIMIT 1",
                            (effective_sid, uname),
                        ).fetchone()
                        if sid_taken:
                            effective_sid = None
                    argon_hash = hash_password_argon2(raw_pwd)
                    conn.execute(
                        """
                        INSERT INTO users (username, password_hash, salt, role, full_name, student_id, is_active)
                        VALUES (?, ?, 'argon2id', ?, ?, ?, 1)
                        """,
                        (uname, argon_hash, role, fname, effective_sid),
                    )
                    users_seeded.append(uname)

    return {
        "students_seeded": students_seeded,
        "subjects_seeded": subjects_seeded,
        "users_seeded": users_seeded,
        "db_path": str(resolved_db),
    }


_SUBJECT_CODE_MAP = {name: code for code, name, _, _ in COHORT_SUBJECTS}


def build_risk_test_students_df() -> pd.DataFrame:
    """
    Build the 6 multi-risk test students (STU216-STU221, 2 per section in Sec-A/B/C)
    with Mid-Sem, End-Sem, and CCA marks for Gemini & YouTube recommendation testing.
    """
    rows = [
        ("STU216", "Ishaan Verma", "ishaan.verma@edutrack.local", "CSE", 4, "Sec-A", "Data Structures", "Dynamic Programming", 62.0, 5.0, 48.0, 46.0, 47.0, 48.0, 54.0, "High", 46.0, 48.0, 52.0),
        ("STU217", "Tanya Malhotra", "tanya.malhotra@edutrack.local", "CSE", 4, "Sec-A", "Database Systems", "Transactions & ACID", 91.0, 11.5, 90.0, 88.0, 89.0, 90.0, 92.0, "Low", 88.0, 90.0, 92.0),
        ("STU218", "Harshit Joshi", "harshit.joshi@edutrack.local", "CSE", 4, "Sec-B", "Operating Systems", "Deadlocks & Banker's Algorithm", 66.5, 5.5, 54.0, 51.0, 52.0, 54.0, 60.0, "High", 51.0, 54.0, 58.0),
        ("STU219", "Nidhi Deshmukh", "nidhi.deshmukh@edutrack.local", "CSE", 4, "Sec-B", "Computer Networks", "Subnetting & CIDR", 74.0, 7.5, 67.0, 64.0, 65.0, 67.0, 72.0, "Medium", 64.0, 67.0, 70.0),
        ("STU220", "Pranav Kulkarni", "pranav.kulkarni@edutrack.local", "CSE", 4, "Sec-C", "Mathematics", "Eigenvalues & Eigenvectors", 68.0, 6.0, 52.0, 49.0, 50.0, 52.0, 58.0, "High", 49.0, 52.0, 55.0),
        ("STU221", "Shreya Sengupta", "shreya.sengupta@edutrack.local", "CSE", 4, "Sec-C", "Data Structures", "Graph Traversal (BFS/DFS)", 89.5, 11.0, 86.0, 84.0, 85.0, 86.0, 89.0, "Low", 84.0, 86.0, 88.0),
    ]
    columns = [
        "student_id", "name", "email", "department", "semester", "section",
        "subject", "weak_topic", "attendance_pct", "study_hours_per_week",
        "assignment_avg", "quiz_avg", "historical_score", "final_exam_score",
        "followup_score", "risk_label", "mid_sem_marks", "end_sem_marks", "cca_marks",
    ]
    df = pd.DataFrame(rows, columns=columns)
    df["cluster_id"] = "Cluster-1"
    df["cluster_label"] = "Steady Core Learners"
    return df


def build_combined_cluster_cohort_df() -> pd.DataFrame:
    """Return the combined 21-student dataset (STU201-STU215 + STU216-STU221)."""
    base_df = build_cluster_cohort_df()
    extra_df = build_risk_test_students_df()[base_df.columns]
    return pd.concat([base_df, extra_df], ignore_index=True)


def seed_risk_test_students(db_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Idempotently seed STU216-STU221 into `students`, `attendance_records`,
    `academic_records` (Mid-Sem, End-Sem, CCA), and a local Student account
    for STU216 (`ishaan.verma@edutrack.local` / `StudentPass@123`, argon2id).
    """
    resolved_db = get_db_path(db_path)
    init_db(resolved_db)

    try:
        from src.academic_manager import record_attendance, upsert_faculty_exam_marks
    except ImportError:
        from academic_manager import record_attendance, upsert_faculty_exam_marks

    for code, name, dept, sem in COHORT_SUBJECTS:
        try:
            add_subject(code, name, dept, sem, db_path=resolved_db)
        except DuplicateSubjectError:
            pass

    risk_df = build_risk_test_students_df()
    students_seeded = 0
    marks_seeded = 0
    attendance_seeded = 0

    for _, row in risk_df.iterrows():
        sid = str(row["student_id"])
        section = str(row["section"])
        subj_name = str(row["subject"])
        subj_code = _SUBJECT_CODE_MAP.get(subj_name, "CS401")

        upsert_student(
            {
                "student_id": sid,
                "full_name": row["name"],
                "email": row["email"],
                "department": row["department"],
                "semester": int(row["semester"]),
                "section": section,
                "enrollment_year": 2024,
                "status": "Active",
            },
            db_path=resolved_db,
        )
        students_seeded += 1

        # Seed Mid-Sem, End-Sem, and CCA marks idempotently
        for exam_type, col_name in (
            ("Mid-Sem", "mid_sem_marks"),
            ("End-Sem", "end_sem_marks"),
            ("CCA", "cca_marks"),
        ):
            upsert_faculty_exam_marks(
                student_id=sid,
                subject_code=subj_code,
                assessment_type=exam_type,
                marks_obtained=float(row[col_name]),
                max_marks=100.0,
                topic=str(row["weak_topic"]),
                recorded_date="2026-10-15",
                db_path=resolved_db,
            )
            marks_seeded += 1

        # Seed 20 attendance sessions proportional to attendance_pct if not already seeded
        with get_connection(resolved_db) as conn:
            existing_att = conn.execute(
                "SELECT COUNT(*) FROM attendance_records WHERE student_id = ? AND subject_code = ?",
                (sid, subj_code),
            ).fetchone()[0]
            if existing_att == 0:
                total_sessions = 20
                present_sessions = max(0, min(total_sessions, round(float(row["attendance_pct"]) / 100.0 * total_sessions)))
                for idx in range(total_sessions):
                    status = "Present" if idx < present_sessions else "Absent"
                    att_date = f"2026-10-{idx + 1:02d}"
                    record_attendance(
                        student_id=sid,
                        subject_code=subj_code,
                        session_date=att_date,
                        status=status,
                        section=section,
                        db_path=resolved_db,
                    )
                    attendance_seeded += 1

    # Seed local Student login for high-risk student STU216
    with get_connection(resolved_db) as conn:
        uname = "ishaan.verma@edutrack.local"
        exists = conn.execute("SELECT 1 FROM users WHERE username = ? LIMIT 1", (uname,)).fetchone()
        if not exists:
            conn.execute(
                "UPDATE users SET student_id = NULL WHERE student_id = ? AND username != ?",
                ("STU216", uname),
            )
            argon_hash = hash_password_argon2(os.getenv("EDUTRACK_HIGH_RISK_STUDENT_PASSWORD", "StudentPass@123"))
            conn.execute(
                """
                INSERT OR IGNORE INTO users (username, password_hash, salt, role, full_name, student_id, is_active)
                VALUES (?, ?, 'argon2id', ?, ?, 'STU216', 1)
                """,
                (uname, argon_hash, ROLE_STUDENT, "Ishaan Verma"),
            )

    return {
        "students_seeded": students_seeded,
        "marks_seeded": marks_seeded,
        "attendance_seeded": attendance_seeded,
        "db_path": str(resolved_db),
    }


if __name__ == "__main__":
    output_path = Path(__file__).resolve().parent / "cluster_cohort_15.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df = build_combined_cluster_cohort_df()
    combined_df.to_csv(output_path, index=False)
    res_base = seed_cluster_cohort_and_users(include_demo_users=True)
    res_risk = seed_risk_test_students()
    print(
        f"Saved {len(combined_df)} rows to {output_path} | "
        f"Seeded base={res_base['students_seeded']}, risk_test={res_risk['students_seeded']} into {res_risk['db_path']}"
    )
