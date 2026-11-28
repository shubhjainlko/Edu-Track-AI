from pathlib import Path
import pandas as pd


def build_cluster_cohort_df() -> pd.DataFrame:
    # 5 students per section across 3 sections (15 total), all in Cluster-1 ("Steady Core Learners")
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


if __name__ == "__main__":
    output_path = Path(__file__).resolve().parent / "cluster_cohort_15.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cohort_df = build_cluster_cohort_df()
    cohort_df.to_csv(output_path, index=False)
    print(f"Saved {len(cohort_df)} rows to {output_path}")
