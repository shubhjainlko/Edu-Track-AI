import pandas as pd
from pathlib import Path


def build_feature_review_df() -> pd.DataFrame:
    rows = [
        {
            "student_id": "STU101", "name": "Ananya Rao", "department": "CSE", "semester": 4,
            "attendance_pct": 94.0, "study_hours_per_week": 14.0, "assignment_avg": 93.0,
            "quiz_avg": 91.0, "subject": "Data Structures", "weak_topic": "Dynamic Programming",
            "historical_score": 88.0, "final_exam_score": 89.0, "followup_score": 92.0,
            "risk_label": "Low"
        },
        {
            "student_id": "STU102", "name": "Rohan Verma", "department": "ECE", "semester": 4,
            "attendance_pct": 81.0, "study_hours_per_week": 9.0, "assignment_avg": 78.0,
            "quiz_avg": 74.0, "subject": "Signals & Systems", "weak_topic": "Fourier Transform",
            "historical_score": 72.0, "final_exam_score": 73.0, "followup_score": 79.0,
            "risk_label": "Medium"
        },
        {
            "student_id": "STU103", "name": "Meera Nair", "department": "CSE", "semester": 2,
            "attendance_pct": 64.0, "study_hours_per_week": 5.0, "assignment_avg": 58.0,
            "quiz_avg": 52.0, "subject": "Discrete Math", "weak_topic": "Graph Theory",
            "historical_score": 54.0, "final_exam_score": 51.0, "followup_score": 54.0,
            "risk_label": "High"
        },
        {
            "student_id": "STU104", "name": "Kabir Joshi", "department": "MECH", "semester": 6,
            "attendance_pct": 86.0, "study_hours_per_week": 13.0, "assignment_avg": 84.0,
            "quiz_avg": 56.0, "subject": "Thermodynamics", "weak_topic": "Entropy & Cycles",
            "historical_score": 66.0, "final_exam_score": 63.0, "followup_score": 71.0,
            "risk_label": "Medium"
        },
        {
            "student_id": "STU105", "name": "Priya Sharma", "department": "IT", "semester": 3,
            "attendance_pct": 76.0, "study_hours_per_week": 7.0, "assignment_avg": 70.0,
            "quiz_avg": 68.0, "subject": "DBMS", "weak_topic": "SQL Normalization",
            "historical_score": 66.0, "final_exam_score": 67.0, "followup_score": 75.0,
            "risk_label": "Medium"
        },
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "review_students.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    build_feature_review_df().to_csv(out, index=False)
    print(f"Wrote {out}")
