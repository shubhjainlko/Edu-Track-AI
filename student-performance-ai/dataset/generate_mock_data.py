"""
generate_mock_data.py
Generates a realistic, reproducible dataset of student academic metrics,
profiles, risk labels, and intentional edge cases for Edu Track AI.
"""

import os
import csv
import random
from typing import List, Dict, Any, Optional

# Reproducible random seed
RANDOM_SEED = 42

DEPARTMENTS = [
    "Computer Science",
    "Information Technology",
    "Electronics & Communication",
    "Data Science",
    "Mechanical Engineering"
]

SUBJECT_TOPIC_MAP = {
    "Data Structures": ["Binary Trees", "Dynamic Programming", "Graph Traversal", "Hash Tables", "Linked Lists"],
    "Algorithms": ["Divide & Conquer", "Greedy Algorithms", "Asymptotic Analysis", "Sorting Algorithms"],
    "Calculus": ["Integration by Parts", "Multivariable Derivatives", "Taylor Series", "Differential Equations"],
    "Database Systems": ["Normalization (BCNF)", "SQL Joins", "Indexing & B-Trees", "ACID Transactions"],
    "Operating Systems": ["Process Synchronization", "Virtual Memory & Paging", "Deadlocks", "CPU Scheduling"],
    "Linear Algebra": ["Eigenvalues & Eigenvectors", "Matrix Factorization", "Vector Spaces", "Orthogonality"]
}

FIRST_NAMES = [
    "Aarav", "Aditi", "Ananya", "Arjun", "Dev", "Diya", "Ishaan", "Kavya", 
    "Manish", "Meera", "Neha", "Nikhil", "Pooja", "Pranav", "Priya", "Rahul", 
    "Rhea", "Rohan", "Sanya", "Siddharth", "Sneha", "Tanvi", "Varun", "Vikram",
    "Alex", "Jordan", "Taylor", "Morgan", "Sam", "Chris", "Emma", "Liam"
]

LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Patel", "Reddy", "Iyer", "Nair", "Mehta", 
    "Singh", "Chopra", "Joshi", "Bose", "Rao", "Das", "Kulkarni", "Deshmukh",
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis"
]

def generate_student_records(num_records: int = 250) -> List[Dict[str, Any]]:
    """Generate 250 structured student records with realistic correlations and edge cases."""
    random.seed(RANDOM_SEED)
    records: List[Dict[str, Any]] = []

    for i in range(1, num_records + 1):
        student_id = f"STU{1000 + i}"
        first_name = random.choice(FIRST_NAMES)
        last_name = random.choice(LAST_NAMES)
        name = f"{first_name} {last_name}"
        department = random.choice(DEPARTMENTS)
        semester = random.randint(1, 8)
        
        subject = random.choice(list(SUBJECT_TOPIC_MAP.keys()))
        possible_topics = SUBJECT_TOPIC_MAP[subject]

        # Base student profile simulation archetypes
        archetype_roll = random.random()
        
        if archetype_roll < 0.12:
            # Archetype A: Severe struggle (High Risk)
            attendance_pct = round(max(32.0, min(65.0, random.gauss(52.0, 8.0))), 1)
            study_hours = round(max(1.0, min(8.0, random.gauss(4.5, 2.0))), 1)
            assignment_avg = round(max(20.0, min(55.0, random.gauss(42.0, 7.0))), 1)
            quiz_avg = round(max(18.0, min(50.0, random.gauss(38.0, 8.0))), 1)
            historical_score = round(max(25.0, min(60.0, random.gauss(45.0, 8.0))), 1)
            final_exam_score = round(max(15.0, min(52.0, random.gauss(39.0, 9.0))), 1)
            weak_topic = random.choice(possible_topics)
            risk_label = "High Risk"
            
        elif archetype_roll < 0.22:
            # Archetype B: Attendance edge case (Low attendance < 65% but decent study/quiz)
            attendance_pct = round(random.uniform(45.0, 64.0), 1)
            study_hours = round(random.uniform(10.0, 20.0), 1)
            assignment_avg = round(random.uniform(65.0, 85.0), 1)
            quiz_avg = round(random.uniform(62.0, 82.0), 1)
            historical_score = round(random.uniform(65.0, 80.0), 1)
            final_exam_score = round(random.uniform(58.0, 76.0), 1)
            weak_topic = random.choice(possible_topics)
            # Due to attendance deficit, categorized as Medium or High Risk
            risk_label = "High Risk" if attendance_pct < 55 else "Medium Risk"

        elif archetype_roll < 0.32:
            # Archetype C: Borderline academic edge case (Scores hovering around passing 40%)
            attendance_pct = round(random.uniform(70.0, 85.0), 1)
            study_hours = round(random.uniform(5.0, 10.0), 1)
            assignment_avg = round(random.uniform(38.0, 48.0), 1)
            quiz_avg = round(random.uniform(37.0, 46.0), 1)
            historical_score = round(random.uniform(39.0, 45.0), 1)
            final_exam_score = round(random.uniform(38.0, 44.0), 1)
            weak_topic = random.choice(possible_topics)
            risk_label = "High Risk" if final_exam_score < 40.0 else "Medium Risk"

        elif archetype_roll < 0.60:
            # Archetype D: Moderate / Average performer (Medium Risk)
            attendance_pct = round(max(68.0, min(88.0, random.gauss(78.0, 5.0))), 1)
            study_hours = round(max(6.0, min(18.0, random.gauss(11.0, 3.0))), 1)
            assignment_avg = round(max(55.0, min(75.0, random.gauss(65.0, 6.0))), 1)
            quiz_avg = round(max(52.0, min(74.0, random.gauss(63.0, 6.0))), 1)
            historical_score = round(max(55.0, min(76.0, random.gauss(66.0, 5.0))), 1)
            final_exam_score = round(max(50.0, min(75.0, random.gauss(64.0, 6.0))), 1)
            weak_topic = random.choice(possible_topics)
            risk_label = "Medium Risk"

        else:
            # Archetype E: High achiever / Low Risk (Safe)
            attendance_pct = round(max(85.0, min(100.0, random.gauss(93.0, 4.0))), 1)
            study_hours = round(max(12.0, min(30.0, random.gauss(18.0, 4.0))), 1)
            assignment_avg = round(max(78.0, min(100.0, random.gauss(88.0, 5.0))), 1)
            quiz_avg = round(max(75.0, min(100.0, random.gauss(86.0, 5.0))), 1)
            historical_score = round(max(78.0, min(99.0, random.gauss(89.0, 5.0))), 1)
            final_exam_score = round(max(76.0, min(100.0, random.gauss(88.0, 6.0))), 1)
            
            # High performers often have no critical weak topic
            weak_topic = "" if random.random() < 0.65 else random.choice(possible_topics)
            risk_label = "Low Risk"

        # Inject realistic edge case: Missing values for validation
        study_hours_val = study_hours
        quiz_avg_val = quiz_avg
        
        # 3% random missing values in study_hours_per_week
        if i in [15, 62, 142, 210]:
            study_hours_val = ""
        # 2% random missing values in quiz_avg
        if i in [43, 98, 185]:
            quiz_avg_val = ""

        record = {
            "student_id": student_id,
            "name": name,
            "department": department,
            "semester": semester,
            "attendance_pct": attendance_pct,
            "study_hours_per_week": study_hours_val,
            "assignment_avg": assignment_avg,
            "quiz_avg": quiz_avg_val,
            "subject": subject,
            "weak_topic": weak_topic,
            "historical_score": historical_score,
            "final_exam_score": final_exam_score,
            "risk_label": risk_label
        }
        records.append(record)

    return records

def save_to_csv(records: List[Dict[str, Any]], output_path: Optional[str] = None) -> str:
    """Save records to CSV with exact target schema."""
    if output_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        output_path = os.path.join(base_dir, "students.csv")
    
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    fieldnames = [
        "student_id",
        "name",
        "department",
        "semester",
        "attendance_pct",
        "study_hours_per_week",
        "assignment_avg",
        "quiz_avg",
        "subject",
        "weak_topic",
        "historical_score",
        "final_exam_score",
        "risk_label"
    ]

    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Successfully wrote {len(records)} student records to {output_path}")
    return output_path

if __name__ == "__main__":
    records = generate_student_records(num_records=250)
    save_to_csv(records)
