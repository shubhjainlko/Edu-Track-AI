"""
recommendations.py - Personalized Academic Recommendation Engine for Edu Track AI.

Responsible for:
1. Topic Weakness Detection: Diagnosing weak conceptual topics and computing intervention priorities
   via identify_weak_topics(student_record, academic_df, predicted_marks, risk_level) and
   compute_weakness_priority(score_pct, attendance_pct).
2. Curated Learning Resources & Tiered Practice: Mapping identified weaknesses to structured
   practice question sets (foundational -> intermediate -> exam-level) and video lessons via
   recommend_learning_resources(weak_topics) and register_learning_resources(subject, topic, data).
3. Daily & Weekly Study Timetables: Generating realistic, balanced daily study schedules across
   priority weak topics, practice sets, and quick revision via generate_daily_study_timetable and
   generate_study_timetable.
4. Milestone & Progress Targets: Structuring concrete, measurable weekly recovery goals
   (score improvement, questions completed, attendance thresholds) via generate_weekly_targets.
5. Progress & Intervention Tracking: Evaluating student trajectory (Improving, Steady, Needs Intervention)
   and metric deltas over time via compare_progress_after_recommendations(baseline_summary, follow_up_summary).
6. Integrated Recommendation Engine: Orchestrating diagnosis, tiered practice, video lessons, daily timetables,
   weekly goals, and progress tracking into a cohesive recovery plan via build_recommendation_plan.
"""

import sys
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

import numpy as np
import pandas as pd

# Configure module logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(asctime)s - %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

# Project root resolution
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


# Curated learning repository for core engineering & science subjects
RESOURCE_CATALOG: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Data Structures": {
        "Binary Trees": {
            "video_url": "https://www.youtube.com/watch?v=qH6yxkw0u78",
            "video_title": "Tree Traversals & Binary Search Trees Deep Dive",
            "practice_problems": [
                "LeetCode #104: Maximum Depth of Binary Tree",
                "LeetCode #226: Invert Binary Tree",
                "GeeksforGeeks: Lowest Common Ancestor in a BST"
            ],
            "reading_ref": "CLRS Chapter 12: Binary Search Trees"
        },
        "Dynamic Programming": {
            "video_url": "https://www.youtube.com/watch?v=oBt53YbR9Kk",
            "video_title": "Dynamic Programming: Memoization & Tabulation",
            "practice_problems": [
                "LeetCode #70: Climbing Stairs",
                "LeetCode #322: Coin Change",
                "LeetCode #300: Longest Increasing Subsequence"
            ],
            "reading_ref": "CLRS Chapter 15: Dynamic Programming"
        },
        "Graph Traversal": {
            "video_url": "https://www.youtube.com/watch?v=pcKY4hjDrxk",
            "video_title": "BFS & DFS Graph Algorithms",
            "practice_problems": [
                "LeetCode #200: Number of Islands",
                "LeetCode #133: Clone Graph",
                "HackerRank: Roads and Libraries"
            ],
            "reading_ref": "CLRS Chapter 22: Elementary Graph Algorithms"
        },
        "Hash Tables": {
            "video_url": "https://www.youtube.com/watch?v=shs0KM3wKv8",
            "video_title": "Hash Table Collisions & Open Addressing",
            "practice_problems": [
                "LeetCode #1: Two Sum",
                "LeetCode #49: Group Anagrams",
                "GeeksforGeeks: Implementation of Hash Table with Chaining"
            ],
            "reading_ref": "CLRS Chapter 11: Hash Tables"
        },
        "Linked Lists": {
            "video_url": "https://www.youtube.com/watch?v=njTh_OwMljA",
            "video_title": "Singly & Doubly Linked Lists Pointer Manipulation",
            "practice_problems": [
                "LeetCode #206: Reverse Linked List",
                "LeetCode #141: Linked List Cycle Detection",
                "LeetCode #21: Merge Two Sorted Lists"
            ],
            "reading_ref": "CLRS Chapter 10: Elementary Data Structures"
        }
    },
    "Algorithms": {
        "Divide & Conquer": {
            "video_url": "https://www.youtube.com/watch?v=2Rr2tW9zvRg",
            "video_title": "Divide and Conquer: Master Theorem & Recurrences",
            "practice_problems": [
                "LeetCode #53: Maximum Subarray (D&C approach)",
                "LeetCode #23: Merge k Sorted Lists",
                "GeeksforGeeks: Strassen's Matrix Multiplication"
            ],
            "reading_ref": "CLRS Chapter 4: Divide-and-Conquer"
        },
        "Greedy Algorithms": {
            "video_url": "https://www.youtube.com/watch?v=bC7o8P_Ste4",
            "video_title": "Greedy Choice Property & Activity Selection",
            "practice_problems": [
                "LeetCode #435: Non-overlapping Intervals",
                "LeetCode #45: Jump Game II",
                "GeeksforGeeks: Fractional Knapsack Problem"
            ],
            "reading_ref": "CLRS Chapter 16: Greedy Algorithms"
        },
        "Sorting Algorithms": {
            "video_url": "https://www.youtube.com/watch?v=kPRA0W1kECg",
            "video_title": "QuickSort, MergeSort & Comparison Lower Bounds",
            "practice_problems": [
                "LeetCode #912: Sort an Array",
                "LeetCode #75: Sort Colors (Dutch National Flag)",
                "GeeksforGeeks: Inversion Count of an Array"
            ],
            "reading_ref": "CLRS Chapters 7 & 8: QuickSort and Sorting in Linear Time"
        },
        "Asymptotic Analysis": {
            "video_url": "https://www.youtube.com/watch?v=__vX2sjlpXU",
            "video_title": "Big-O, Big-Omega, and Big-Theta Notation",
            "practice_problems": [
                "GeeksforGeeks: Practice Questions on Time Complexity Analysis",
                "HackerRank: Runtime of Algorithms",
                "MIT OCW: Asymptotic Complexity Problem Set 1"
            ],
            "reading_ref": "CLRS Chapter 3: Characterizing Running Times"
        }
    },
    "Calculus": {
        "Integration by Parts": {
            "video_url": "https://www.youtube.com/watch?v=dqaDSlYdRcs",
            "video_title": "Integration by Parts Formula & Tabular Method (3Blue1Brown)",
            "practice_problems": [
                "Paul's Online Math Notes: Integration by Parts Practice Problems 1-10",
                "Stewart Calculus: Exercise 7.1 Problems #1-25",
                "MIT OCW 18.01: Integration Techniques Workshop"
            ],
            "reading_ref": "Stewart Calculus Chapter 7.1: Integration by Parts"
        },
        "Multivariable Derivatives": {
            "video_url": "https://www.youtube.com/watch?v=TrcCbdWwCBc",
            "video_title": "Partial Derivatives, Gradients & Directional Derivatives",
            "practice_problems": [
                "Khan Academy: Practice Computing Gradient Vectors",
                "Paul's Online Math Notes: Directional Derivatives Problem Set",
                "Stewart Calculus: Exercise 14.3 & 14.5"
            ],
            "reading_ref": "Stewart Calculus Chapter 14: Partial Derivatives"
        },
        "Taylor Series": {
            "video_url": "https://www.youtube.com/watch?v=3d6DsjIBzJ4",
            "video_title": "Taylor Series & Maclaurin Polynomial Approximations",
            "practice_problems": [
                "Khan Academy: Taylor & Maclaurin Series Practice Set",
                "Stewart Calculus: Exercise 11.10 Problems #1-30",
                "MIT OCW 18.01: Series Convergence & Error Bounds"
            ],
            "reading_ref": "Stewart Calculus Chapter 11.10: Taylor and Maclaurin Series"
        },
        "Differential Equations": {
            "video_url": "https://www.youtube.com/watch?v=p_di4Zn4wz4",
            "video_title": "First-Order Separable & Linear Differential Equations",
            "practice_problems": [
                "Paul's Online Math Notes: Separation of Variables Practice",
                "Stewart Calculus: Exercise 9.3 Separable Equations",
                "MIT OCW 18.03: Differential Equations Problem Set 1"
            ],
            "reading_ref": "Stewart Calculus Chapter 9: Differential Equations"
        }
    },
    "Database Systems": {
        "Normalization (BCNF)": {
            "video_url": "https://www.youtube.com/watch?v=GFQaEYEc8_8",
            "video_title": "Functional Dependencies, 1NF, 2NF, 3NF & BCNF",
            "practice_problems": [
                "Stanford Infolab: Relational Normalization Practice Problems",
                "GeeksforGeeks: Finding Candidate Keys & Normal Forms",
                "Database Systems by Silberschatz: Chapter 8 Exercises"
            ],
            "reading_ref": "Silberschatz Chapter 8: Relational Database Design"
        },
        "SQL Joins": {
            "video_url": "https://www.youtube.com/watch?v=9yeOJ0ZMUYw",
            "video_title": "SQL Joins: Inner, Left, Right, Full & Self Joins",
            "practice_problems": [
                "LeetCode #175: Combine Two Tables",
                "HackerRank SQL: The Report (Multiple Table Joins)",
                "SQLZoo: SELECT from Nobel & JOIN Tutorial"
            ],
            "reading_ref": "Silberschatz Chapter 3: Introduction to SQL"
        },
        "Indexing & B-Trees": {
            "video_url": "https://www.youtube.com/watch?v=aZjYr87r1b8",
            "video_title": "B-Tree & B+ Tree Indexing in Relational Databases",
            "practice_problems": [
                "GeeksforGeeks: B+ Tree Insertion & Deletion Simulations",
                "Stanford CS145: Storage & Indexing Problem Set",
                "Use The Index, Luke: SQL Indexing Best Practices"
            ],
            "reading_ref": "Silberschatz Chapter 11: Indexing and Hashing"
        },
        "ACID Transactions": {
            "video_url": "https://www.youtube.com/watch?v=GAe5Z_1sFq0",
            "video_title": "Concurrency Control, Serializability & Two-Phase Locking",
            "practice_problems": [
                "GeeksforGeeks: Conflict & View Serializability Exercises",
                "Database Systems by Ramakrishnan: Chapter 16 Exercises",
                "MIT 6.824: Distributed Transactions Workshop"
            ],
            "reading_ref": "Silberschatz Chapter 14: Transactions"
        }
    },
    "Operating Systems": {
        "Process Synchronization": {
            "video_url": "https://www.youtube.com/watch?v=ph2awKa8r5Y",
            "video_title": "Semaphores, Mutex Locks & Classic Synchronization Problems",
            "practice_problems": [
                "GeeksforGeeks: Producer-Consumer & Dining Philosophers Implementation",
                "LeetCode #1114: Print in Order (Concurrency)",
                "Silberschatz OS: Chapter 5 Practice Exercises"
            ],
            "reading_ref": "Silberschatz Operating Systems Chapter 5: Process Synchronization"
        },
        "Virtual Memory & Paging": {
            "video_url": "https://www.youtube.com/watch?v=qcBIvnQt0Bw",
            "video_title": "Paging, TLB, Page Fault Handling & Replacement Algorithms",
            "practice_problems": [
                "GeeksforGeeks: Page Replacement Algorithms (LRU, FIFO, Optimal)",
                "LeetCode #146: LRU Cache Implementation",
                "MIT 6.S081: Virtual Memory Page Tables Lab"
            ],
            "reading_ref": "Silberschatz Operating Systems Chapter 9: Virtual Memory"
        },
        "Deadlocks": {
            "video_url": "https://www.youtube.com/watch?v=r_sW_DkU4y4",
            "video_title": "Banker's Algorithm & Deadlock Prevention Techniques",
            "practice_problems": [
                "GeeksforGeeks: Banker's Algorithm Safe State Determination",
                "Silberschatz OS: Chapter 7 Deadlock Exercises",
                "Sanfoundry: Deadlock Avoidance Multiple Choice & Problems"
            ],
            "reading_ref": "Silberschatz Operating Systems Chapter 7: Deadlocks"
        },
        "CPU Scheduling": {
            "video_url": "https://www.youtube.com/watch?v=EWkQlL76wpw",
            "video_title": "FCFS, SJF, Round Robin & Multi-Level Queue Scheduling",
            "practice_problems": [
                "GeeksforGeeks: Turnaround & Waiting Time Calculations for Round Robin",
                "Sanfoundry: CPU Scheduling Calculations",
                "Silberschatz OS: Chapter 4 Scheduling Exercises"
            ],
            "reading_ref": "Silberschatz Operating Systems Chapter 4: CPU Scheduling"
        }
    },
    "Linear Algebra": {
        "Eigenvalues & Eigenvectors": {
            "video_url": "https://www.youtube.com/watch?v=PFDu9oVAE-g",
            "video_title": "Essence of Linear Algebra: Eigenvectors & Eigenvalues (3Blue1Brown)",
            "practice_problems": [
                "Khan Academy: Calculating Eigenvalues and Eigenvectors",
                "Gilbert Strang Linear Algebra: Chapter 6 Exercises",
                "MIT OCW 18.06: Eigenvalues Problem Set"
            ],
            "reading_ref": "Gilbert Strang Chapter 6: Eigenvalues and Eigenvectors"
        },
        "Matrix Factorization": {
            "video_url": "https://www.youtube.com/watch?v=EokL7n64lTQ",
            "video_title": "LU Decomposition, QR Factorization & SVD Introduction",
            "practice_problems": [
                "Khan Academy: LU Decomposition Exercises",
                "Gilbert Strang: Chapter 2 & 4 Factorization Problems",
                "MIT OCW 18.06: Orthogonalization and SVD Workshop"
            ],
            "reading_ref": "Gilbert Strang Chapter 4: Orthogonality"
        },
        "Vector Spaces": {
            "video_url": "https://www.youtube.com/watch?v=k7RM-ot2NWY",
            "video_title": "Span, Linear Independence, Basis & Subspaces",
            "practice_problems": [
                "Khan Academy: Basis and Dimension of Vector Spaces",
                "Gilbert Strang: Chapter 3 Vector Spaces Exercises",
                "MIT OCW 18.06: Fundamental Subspaces Problem Set"
            ],
            "reading_ref": "Gilbert Strang Chapter 3: Vector Spaces and Subspaces"
        },
        "Orthogonality": {
            "video_url": "https://www.youtube.com/watch?v=zHbfbwkZg4I",
            "video_title": "Gram-Schmidt Process & Orthogonal Projections",
            "practice_problems": [
                "Khan Academy: Gram-Schmidt Orthogonalization Practice",
                "Gilbert Strang: Chapter 4.4 Orthogonal Bases",
                "MIT OCW 18.06: Projections onto Subspaces"
            ],
            "reading_ref": "Gilbert Strang Chapter 4: Orthogonality"
        }
    }
}


def compute_weakness_priority(score_pct: float, attendance_pct: float = 100.0) -> str:
    """
    Compute intervention priority level based on academic score and attendance compliance.

    Decision Rules:
    - High Priority:   score_pct < 50.0% OR attendance_pct < 70.0%
    - Medium Priority: score_pct < 70.0% OR attendance_pct < 75.0%
    - Low Priority:    score_pct >= 70.0% AND attendance_pct >= 75.0%

    Args:
        score_pct: Student percentage score in assessment or subject (0.0 to 100.0).
        attendance_pct: Student attendance compliance percentage (default: 100.0).

    Returns:
        str: 'High', 'Medium', or 'Low' priority tag.
    """
    if score_pct < 50.0 or attendance_pct < 70.0:
        return "High"
    if score_pct < 70.0 or attendance_pct < 75.0:
        return "Medium"
    return "Low"


def identify_weak_topics(
    student_record: Union[Dict[str, Any], Any],
    academic_df: Optional[Any] = None,
    predicted_marks: Optional[float] = None,
    risk_level: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Diagnose, prioritize, and rank academic weakness topics for a student.

    Evaluation Workflow:
    1. Granular Assessment Analysis:
       If `academic_df` is provided with assessment telemetry for this student,
       aggregates performance by (subject, topic), computing percentage mastery.
    2. Fallback Handling:
       If granular records are absent, sparse, or empty, gracefully utilizes the
       student's overall subject performance, predicted marks, and profile `weak_topic`.
    3. Attendance & Risk Escalation:
       Integrates low attendance compliance (<70% or <75%) and ML-predicted risk tier
       ('High Risk' or predicted marks < 40.0) to escalate intervention priority.
    4. Urgency Ranking:
       Ranks all identified topics strictly from most urgent to least urgent
       (High -> Medium -> Low, then ascending by current_score_pct).

    Args:
        student_record: Student profile (dict, pd.Series, or mapping) containing attributes
            such as 'student_id', 'subject', 'weak_topic', 'attendance_pct', 'final_exam_score', etc.
        academic_df: Optional DataFrame of granular assessment rows (e.g. from academic_records).
        predicted_marks: Optional ML-forecasted final exam score (float).
        risk_level: Optional ML-predicted risk classification (e.g. 'High Risk', 'Medium Risk', 'Low Risk').

    Returns:
        List[Dict[str, Any]]: Ranked list of weakness items containing:
            - subject: str
            - topic: str
            - current_score_pct: float (0.0 to 100.0)
            - score_pct: float (alias for backward compatibility)
            - attendance_pct: float
            - priority: str ('High', 'Medium', or 'Low')
            - severity: str (alias of priority)
            - reason: str (human-readable explanatory justification)
    """
    def _extract_val(rec: Any, key: str, default: Any = None) -> Any:
        if isinstance(rec, dict):
            val = rec.get(key)
            return val if val is not None else default
        elif hasattr(rec, "__getitem__"):
            try:
                val = rec[key]
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    return val
            except (KeyError, IndexError):
                pass
        return default

    # Extract student identifier
    student_id = _extract_val(student_record, "student_id", None)
    if student_id is not None:
        student_id = str(student_id).strip()

    # Extract attendance percentage
    att_val = _extract_val(student_record, "attendance_pct")
    if att_val is None:
        att_val = _extract_val(student_record, "attendance")
    if att_val is None:
        att_val = _extract_val(student_record, "attendance_rate", 100.0)
    try:
        attendance_pct = float(att_val)
        if 0.0 <= attendance_pct <= 1.0:
            attendance_pct *= 100.0
    except (TypeError, ValueError):
        attendance_pct = 100.0

    # Extract baseline subject and score
    subject_default = _extract_val(
        student_record, "subject",
        _extract_val(student_record, "subject_name", "General Coursework")
    )
    if not subject_default or str(subject_default).strip() == "" or str(subject_default).lower() == "none":
        subject_default = "General Coursework"

    score_val = _extract_val(student_record, "final_exam_score")
    if score_val is None:
        score_val = _extract_val(student_record, "assignment_avg")
    if score_val is None:
        score_val = _extract_val(student_record, "quiz_avg")
    if score_val is None:
        score_val = predicted_marks
    if score_val is None:
        score_val = 60.0
    try:
        base_score = float(score_val)
    except (TypeError, ValueError):
        base_score = 60.0

    # Determine risk escalation flags
    is_high_risk = bool(risk_level and "high" in str(risk_level).lower())
    is_critical_marks = bool(predicted_marks is not None and float(predicted_marks) < 40.0)

    def _determine_priority_and_reason(score: float, att: float, topic_name: str, assess_count: Optional[int] = None) -> tuple:
        base_priority = compute_weakness_priority(score_pct=score, attendance_pct=att)
        priority = base_priority
        escalated = False

        if (is_high_risk or is_critical_marks) and priority != "High":
            if priority == "Medium" or score < 60.0:
                priority = "High"
                escalated = True
            elif priority == "Low":
                priority = "Medium"
                escalated = True

        count_str = f" across {assess_count} assessment(s)" if assess_count and assess_count > 1 else ""

        if priority == "High":
            if score < 50.0 and att < 70.0:
                reason = f"Critical weakness ({score:.1f}%){count_str} compounded by severe attendance deficit ({att:.1f}%)."
            elif score < 50.0:
                reason = f"Concept mastery is below passing threshold ({score:.1f}% < 50.0%){count_str}. Requires immediate conceptual rebuilding."
            elif att < 70.0:
                reason = f"Severe attendance deficit ({att:.1f}% < 70.0%) impairs classroom concept retention."
            else:
                reason = f"Score ({score:.1f}%){count_str} is critical under elevated risk criteria."
        elif priority == "Medium":
            if att < 75.0:
                reason = f"Moderate weakness with attendance warning ({att:.1f}%){count_str}. Targeted problem-solving recommended."
            else:
                reason = f"Moderate mastery gap ({score:.1f}%){count_str}. Reinforcement through guided practice recommended."
        else:
            reason = f"Satisfactory comprehension ({score:.1f}%){count_str}. Maintenance via revision and periodic problem-solving."

        if escalated:
            risk_tag = risk_level if risk_level else f"predicted marks ({predicted_marks:.1f})"
            reason += f" Priority escalated to {priority} due to high academic risk forecast ({risk_tag})."

        return priority, reason

    weak_items: List[Dict[str, Any]] = []

    # 1. Check if granular academic_df is available and non-empty
    if academic_df is not None and hasattr(academic_df, "empty") and not academic_df.empty:
        df = academic_df.copy()

        # Filter by student_id if applicable
        if student_id and "student_id" in df.columns:
            df_filtered = df[df["student_id"].astype(str) == str(student_id)]
            if not df_filtered.empty:
                df = df_filtered

        # Identify topic column
        topic_col = None
        for col_candidate in ["topic", "topic_name", "concept"]:
            if col_candidate in df.columns:
                topic_col = col_candidate
                break

        # Identify subject column
        sub_col = None
        for col_candidate in ["subject", "subject_name", "subject_code"]:
            if col_candidate in df.columns:
                sub_col = col_candidate
                break

        if topic_col and df[topic_col].dropna().count() > 0:
            df_valid = df.dropna(subset=[topic_col]).copy()
            df_valid[topic_col] = df_valid[topic_col].astype(str).str.strip()
            df_valid = df_valid[~df_valid[topic_col].isin(["", "nan", "None", "null"])]

            if not df_valid.empty:
                group_cols = [sub_col, topic_col] if sub_col else [topic_col]
                for g_key, g_df in df_valid.groupby(group_cols, sort=False):
                    if sub_col:
                        subj_name = str(g_key[0]).strip() if pd.notna(g_key[0]) else str(subject_default)
                        top_name = str(g_key[1]).strip()
                    else:
                        subj_name = str(subject_default)
                        top_name = str(g_key).strip()

                    # Calculate topic score
                    if "marks_obtained" in g_df.columns and "max_marks" in g_df.columns:
                        tot_obt = float(g_df["marks_obtained"].sum())
                        tot_max = float(g_df["max_marks"].sum())
                        topic_pct = (tot_obt / tot_max * 100.0) if tot_max > 0 else 0.0
                    elif "score_pct" in g_df.columns:
                        topic_pct = float(g_df["score_pct"].mean())
                    elif "score" in g_df.columns:
                        topic_pct = float(g_df["score"].mean())
                    elif "percentage" in g_df.columns:
                        topic_pct = float(g_df["percentage"].mean())
                    else:
                        topic_pct = base_score

                    topic_pct = max(0.0, min(100.0, float(topic_pct)))
                    priority, reason = _determine_priority_and_reason(
                        score=topic_pct,
                        att=attendance_pct,
                        topic_name=top_name,
                        assess_count=len(g_df)
                    )

                    weak_items.append({
                        "subject": subj_name,
                        "topic": top_name,
                        "current_score_pct": round(topic_pct, 1),
                        "score_pct": round(topic_pct, 1),
                        "attendance_pct": round(attendance_pct, 1),
                        "priority": priority,
                        "severity": priority,
                        "reason": reason
                    })

    # 2. Fallback handling when granular records are absent, sparse, or empty
    if not weak_items:
        raw_weak_topic = _extract_val(student_record, "weak_topic")
        topics_to_process = []
        if raw_weak_topic is not None and str(raw_weak_topic).strip() not in ["", "nan", "None", "null"]:
            raw_str = str(raw_weak_topic).strip()
            for t in [x.strip() for x in raw_str.replace(";", ",").split(",") if x.strip()]:
                if t.lower() not in ["none", "null", "nan", ""]:
                    topics_to_process.append(t)

        if not topics_to_process:
            topics_to_process = ["Core Fundamentals & Problem Solving"]

        for top_name in topics_to_process:
            priority, reason = _determine_priority_and_reason(
                score=base_score,
                att=attendance_pct,
                topic_name=top_name,
                assess_count=None
            )
            weak_items.append({
                "subject": str(subject_default),
                "topic": top_name,
                "current_score_pct": round(base_score, 1),
                "score_pct": round(base_score, 1),
                "attendance_pct": round(attendance_pct, 1),
                "priority": priority,
                "severity": priority,
                "reason": reason
            })

    # 3. Urgency Ranking: High -> Medium -> Low, then ascending by current_score_pct
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    weak_items.sort(
        key=lambda x: (
            priority_order.get(x.get("priority", "Medium"), 1),
            float(x.get("current_score_pct", 100.0)),
            str(x.get("topic", ""))
        )
    )

    return weak_items


def register_learning_resources(
    subject: str,
    topic: str,
    resource_data: Dict[str, Any]
) -> None:
    """
    Register or extend learning resources for a subject and topic in the global resource catalog.

    Allows adding new subjects or topics dynamically without modifying core engine logic.

    Args:
        subject: Curriculum subject name (e.g., 'Computer Networks', 'Machine Learning').
        topic: Specific conceptual topic (e.g., 'TCP Congestion Control', 'Backpropagation').
        resource_data: Resource details containing video information, practice sets, reading references.
    """
    subj_clean = str(subject).strip()
    topic_clean = str(topic).strip()
    if not subj_clean or not topic_clean:
        raise ValueError("Subject and topic cannot be blank.")
    if subj_clean not in RESOURCE_CATALOG:
        RESOURCE_CATALOG[subj_clean] = {}
    RESOURCE_CATALOG[subj_clean][topic_clean] = dict(resource_data)


def recommend_learning_resources(
    weak_topics: Union[List[Dict[str, Any]], Dict[str, Any], List[str], str],
    default_subject: str = "General"
) -> List[Dict[str, Any]]:
    """
    Map identified weak topics to structured learning resources, progressing from
    foundational understanding to exam-level mastery.

    Workflow:
    1. Normalizes weak_topics into a standardized sequence of topic items.
    2. Infers curriculum subject from catalog if not explicitly provided.
    3. Retrieves curated resources from the extensible registry or creates a structured fallback.
    4. Categorizes practice questions into three distinct progression tiers:
       - Foundational: Core concepts, definitions, syntax, and base mechanics.
       - Intermediate: Guided problem-solving, algorithmic patterns, and standard procedures.
       - Exam-Level: Multi-concept synthesis, edge cases, timed questions, and proof-level rigor.
    5. Curates recommended video lesson topics/concepts with direct learning URLs.
    6. Attaches actionable study plans aligned with diagnostic priority.

    Args:
        weak_topics: Identified weak topics (list of dicts, single dict, list of strings, or single string).
        default_subject: Fallback subject name when not specified or inferable.

    Returns:
        List[Dict[str, Any]]: Actionable resource items linked to each weak topic.
    """
    # 1. Normalize weak_topics input
    normalized_items: List[Dict[str, Any]] = []

    if isinstance(weak_topics, str):
        if not weak_topics.strip():
            return []
        normalized_items.append({"topic": weak_topics.strip()})
    elif isinstance(weak_topics, dict):
        normalized_items.append(dict(weak_topics))
    elif isinstance(weak_topics, (list, tuple)):
        for item in weak_topics:
            if isinstance(item, dict):
                normalized_items.append(dict(item))
            elif isinstance(item, str):
                normalized_items.append({"topic": item.strip()})
            elif hasattr(item, "__getitem__"):
                try:
                    normalized_items.append(dict(item))
                except Exception:
                    pass

    if not normalized_items:
        return []

    def _infer_subject(top_name: str) -> str:
        clean_top = top_name.lower().strip()
        for subj_name, topics in RESOURCE_CATALOG.items():
            for t_key in topics.keys():
                if t_key.lower() == clean_top or clean_top in t_key.lower() or t_key.lower() in clean_top:
                    return subj_name
        return default_subject

    results: List[Dict[str, Any]] = []

    for item in normalized_items:
        topic_name = str(item.get("topic", "")).strip()
        if not topic_name or topic_name.lower() in ["none", "null", "nan"]:
            topic_name = "Core Fundamentals & Problem Solving"

        subject_name = item.get("subject")
        if not subject_name or str(subject_name).strip() in ["", "None", "General"]:
            subject_name = _infer_subject(topic_name)
        else:
            subject_name = str(subject_name).strip()

        priority = str(item.get("priority", item.get("severity", "Medium"))).capitalize()
        if priority not in ["High", "Medium", "Low"]:
            priority = "Medium"

        # Check catalog lookup
        sub_map = RESOURCE_CATALOG.get(subject_name, {})
        topic_data = sub_map.get(topic_name)
        # Case-insensitive topic search if exact match fails
        if not topic_data:
            for k, v in sub_map.items():
                if k.lower() == topic_name.lower():
                    topic_data = v
                    break

        has_curated = topic_data is not None

        if has_curated:
            raw_problems = list(topic_data.get("practice_problems", []))
            primary_video_url = topic_data.get("video_url", "")
            primary_video_title = topic_data.get("video_title", f"Video Lecture: {subject_name} - {topic_name}")
            reading_ref = topic_data.get("reading_ref", f"Standard Syllabus Reference: {subject_name}")

            # Build practice question tiers progressing from foundational to exam-level
            if "practice_tiers" in topic_data:
                practice_tiers = dict(topic_data["practice_tiers"])
            elif "practice_question_sets" in topic_data:
                practice_tiers = dict(topic_data["practice_question_sets"])
            else:
                p0 = raw_problems[0] if len(raw_problems) > 0 else f"Fundamental Drill on {topic_name}"
                p1 = raw_problems[1] if len(raw_problems) > 1 else f"Intermediate Practice on {topic_name}"
                p2 = raw_problems[2] if len(raw_problems) > 2 else f"Advanced Synthesis on {topic_name}"

                practice_tiers = {
                    "foundational": [
                        f"Conceptual Foundation: State the core definitions, theorems, and invariants for {topic_name}.",
                        f"Baseline Diagnostic: Trace hand-worked execution or solve: {p0}"
                    ],
                    "intermediate": [
                        f"Procedural Application: Implement step-by-step solutions for standard {topic_name} problems.",
                        f"Guided Practice: {p1}"
                    ],
                    "exam_level": [
                        f"Exam Challenge: {p2}",
                        f"Timed Synthesis: Solve timed examination questions testing edge cases and complexity for {topic_name}."
                    ]
                }

            # Build recommended video lesson topics/concepts
            if "video_lessons" in topic_data:
                video_lessons = list(topic_data["video_lessons"])
            else:
                video_lessons = [
                    {
                        "concept": f"Foundational Principles & Theory: {topic_name}",
                        "title": primary_video_title,
                        "url": primary_video_url
                    },
                    {
                        "concept": f"Guided Problem Solving & Exam Walkthrough: {topic_name}",
                        "title": f"{topic_name} Problem Solving Workshop",
                        "url": f"https://www.youtube.com/results?search_query={subject_name}+{topic_name}+practice+problems".replace(" ", "+")
                    }
                ]
        else:
            # Clean default synthesis for unmapped subjects/topics
            raw_problems = [
                f"Review standard tutorial exercises on {topic_name}",
                f"Solve chapter end problems in standard {subject_name} textbook",
                "Discuss challenging concepts during faculty office hours"
            ]
            primary_video_url = "https://www.youtube.com/results?search_query=" + f"{subject_name}+{topic_name}".replace(" ", "+")
            primary_video_title = f"Video Lecture Search: {subject_name} - {topic_name}"
            reading_ref = f"Standard Course Syllabus Reference: {subject_name}"

            practice_tiers = {
                "foundational": [
                    f"Conceptual Foundation: Define key terminology, notations, and core assumptions in {topic_name}.",
                    f"Starter Drill: Solve beginner diagnostic exercises from standard {subject_name} coursework on {topic_name}."
                ],
                "intermediate": [
                    f"Guided Application: Work through multi-step procedural problem sets on {topic_name}.",
                    f"Edge-Case Analysis: Identify common pitfalls, boundary conditions, and error patterns in {topic_name}."
                ],
                "exam_level": [
                    f"Exam Synthesis: Attempt past midterm/final examination problems on {topic_name}.",
                    f"Comprehensive Challenge: Solve advanced problems integrating {topic_name} with adjacent {subject_name} modules."
                ]
            }

            video_lessons = [
                {
                    "concept": f"Conceptual Introduction: {topic_name}",
                    "title": f"Lecture Series: {subject_name} - {topic_name}",
                    "url": f"https://www.youtube.com/results?search_query={subject_name}+{topic_name}+lecture".replace(" ", "+")
                },
                {
                    "concept": f"Problem Solving & Exam Walkthrough: {topic_name}",
                    "title": f"Masterclass: {topic_name} Past Exam Questions",
                    "url": f"https://www.youtube.com/results?search_query={subject_name}+{topic_name}+exam+questions".replace(" ", "+")
                }
            ]

        # Actionable study plan aligned with priority
        if priority == "High":
            action_plan = (
                f"High Priority (Urgent): Dedicate initial 60% of study time to Foundational practice questions and "
                f"video lecture review for '{topic_name}' before attempting intermediate sets."
            )
        elif priority == "Medium":
            action_plan = (
                f"Medium Priority (Reinforcement): Spend 30% reviewing foundational concepts, then allocate 70% of "
                f"study time to Intermediate guided practice on '{topic_name}'."
            )
        else:
            action_plan = (
                f"Low Priority (Mastery): Focus 80% of practice on Exam-Level synthesis questions and timed quizzes "
                f"for '{topic_name}' to maintain peak retention."
            )

        # Optionally enrich with live YouTube Data API v3 lessons when configured
        youtube_lessons = fetch_topic_youtube_lessons(subject_name, topic_name, max_results=3)

        results.append({
            "subject": subject_name,
            "topic": topic_name,
            "priority": priority,
            "has_curated_resources": has_curated,
            "practice_question_sets": practice_tiers,
            "practice_problems": raw_problems,
            "video_lessons": video_lessons,
            "youtube_lessons": youtube_lessons,
            "video_url": primary_video_url,
            "video_title": primary_video_title,
            "reading_ref": reading_ref,
            "study_action_plan": action_plan
        })

    return results


def fetch_topic_youtube_lessons(subject: str, topic: str, max_results: int = 3) -> List[Dict[str, str]]:
    """
    Fetch YouTube Data API v3 educational video lessons for a subject/topic when
    `YOUTUBE_API_KEY` is configured; returns an empty list in offline mode so
    curated offline resources remain unaffected.
    """
    try:
        from src.integrations.youtube_client import resolve_youtube_api_key, search_youtube_lessons

        if not resolve_youtube_api_key():
            return []
        res = search_youtube_lessons(query=topic, subject=subject, max_results=max_results)
        return list(res.get("items", [])) if res.get("ok") else []
    except Exception:
        return []


def get_curated_resources(subject: str, topic: str) -> Dict[str, Any]:
    """
    Retrieve curated educational resources (video lecture, practice problem set, textbook reference)
    for a given subject and topic.

    Args:
        subject: Subject name (e.g., 'Data Structures', 'Algorithms', 'Calculus').
        topic: Specific conceptual topic (e.g., 'Binary Trees', 'Integration by Parts').

    Returns:
        Dict[str, Any]: Dictionary containing video lecture, problem sets, and reading recommendations.
    """
    resources = recommend_learning_resources([{"subject": subject, "topic": topic}])
    if resources:
        return resources[0]

    return {
        "subject": subject,
        "topic": topic if topic else "General Coursework",
        "has_curated_resources": False,
        "video_url": "https://www.youtube.com/results?search_query=" + f"{subject}+{topic}".replace(" ", "+"),
        "video_title": f"Video Lecture Search: {subject} - {topic}",
        "practice_problems": [
            f"Review standard tutorial exercises on {topic}",
            f"Solve chapter end problems in standard {subject} textbook",
            "Discuss challenging concepts during faculty office hours"
        ],
        "reading_ref": f"Standard Course Syllabus Reference: {subject}"
    }


def generate_daily_study_timetable(
    weak_topics: Union[List[Dict[str, Any]], Dict[str, Any], List[str], str],
    study_hours_per_week: float = 10,
    days_per_week: int = 6
) -> List[Dict[str, Any]]:
    """
    Allocate daily study blocks across priority weak topics, practice sets, and quick revision
    without exceeding realistic daily limits.

    Daily Study Structure per Scheduled Day:
    1. Priority Weak Topic Deep Dive (50% of daily time):
       Concept rebuilding, lecture review, and fundamental property drills.
    2. Targeted Practice Set (35% of daily time):
       Guided intermediate and procedural problem-solving exercises.
    3. Quick Revision & Active Recall (15% of daily time):
       Flash recap, self-testing, and error log reviews.

    Args:
        weak_topics: Identified weak topics (list of dicts, single dict, list of strings, or single string).
        study_hours_per_week: Total weekly study budget in hours (default: 10, realistic cap: 36).
        days_per_week: Number of active study days per week (default: 6, range: 1 to 7).

    Returns:
        List[Dict[str, Any]]: Day-by-day scheduled study blocks with structured time allocations.
    """
    if not weak_topics:
        return []

    try:
        hours_budget = float(study_hours_per_week)
        days_num = int(days_per_week)
    except (TypeError, ValueError):
        return []

    if hours_budget <= 0 or days_num <= 0:
        return []

    # Realistic constraints: 1 to 7 days, maximum 5.0 hours/day to prevent burnout
    days_num = max(1, min(7, days_num))
    MAX_REALISTIC_DAILY_HOURS = 5.0
    daily_hours = round(min(hours_budget / days_num, MAX_REALISTIC_DAILY_HOURS), 1)
    if daily_hours <= 0:
        daily_hours = 0.5

    # Normalize weak_topics input
    normalized_topics: List[Dict[str, Any]] = []
    if isinstance(weak_topics, str):
        if weak_topics.strip():
            normalized_topics.append({"topic": weak_topics.strip()})
    elif isinstance(weak_topics, dict):
        normalized_topics.append(dict(weak_topics))
    elif isinstance(weak_topics, (list, tuple)):
        for item in weak_topics:
            if isinstance(item, dict):
                normalized_topics.append(dict(item))
            elif isinstance(item, str) and item.strip():
                normalized_topics.append({"topic": item.strip()})

    if not normalized_topics:
        return []

    # Infer subject if missing
    for item in normalized_topics:
        if not item.get("subject") or item.get("subject") == "General":
            top = item.get("topic", "")
            for subj_name, topics in RESOURCE_CATALOG.items():
                if any(t.lower() == top.lower() or top.lower() in t.lower() for t in topics.keys()):
                    item["subject"] = subj_name
                    break
            if not item.get("subject"):
                item["subject"] = "General Coursework"

    # Sort topics by priority order: High (1) -> Medium (2) -> Low (3)
    priority_rank = {"High": 1, "Medium": 2, "Low": 3}
    sorted_topics = sorted(
        normalized_topics,
        key=lambda x: priority_rank.get(str(x.get("priority", "Medium")).capitalize(), 2)
    )

    all_weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    scheduled_days = all_weekdays[:days_num]

    timetable: List[Dict[str, Any]] = []

    # Allocate study blocks within daily hours (50% concept, 35% practice, 15% quick revision)
    block1_hrs = round(daily_hours * 0.50, 2)
    block2_hrs = round(daily_hours * 0.35, 2)
    block3_hrs = round(max(0.1, daily_hours - block1_hrs - block2_hrs), 2)

    for idx, day in enumerate(scheduled_days):
        topic_idx = idx % len(sorted_topics)
        assigned = sorted_topics[topic_idx]
        topic_name = assigned.get("topic", "Core Fundamentals")
        subject_name = assigned.get("subject", "General Coursework")
        priority = str(assigned.get("priority", assigned.get("severity", "Medium"))).capitalize()
        if priority not in ["High", "Medium", "Low"]:
            priority = "Medium"

        # Define block activities tailored to topic and priority
        if priority == "High":
            b1_act = f"Foundational theory, video lessons & core concept rebuild: {topic_name}"
            b2_act = f"Step-by-step guided practice on foundational and starter problem sets: {topic_name}"
            b3_act = f"Flash recall, formula/invariant review, and logging misconceptions: {topic_name}"
            day_focus = "Conceptual Remediation & Starter Practice"
        elif priority == "Medium":
            b1_act = f"Theory review & algorithmic/procedural walkthrough: {topic_name}"
            b2_act = f"Targeted intermediate practice problem sets and edge cases: {topic_name}"
            b3_act = f"Timed self-quiz and error analysis on missed questions: {topic_name}"
            day_focus = "Guided Problem Solving & Analysis"
        else:
            b1_act = f"Fast concept recap and high-level synthesis: {topic_name}"
            b2_act = f"Exam-level challenge problems and timed test simulations: {topic_name}"
            b3_act = f"Comprehensive review of edge cases and performance optimization: {topic_name}"
            day_focus = "Retention, Speed & Exam-Level Mastery"

        blocks = [
            {
                "block_name": "Priority Weak Topic Deep Dive",
                "allocated_hours": block1_hrs,
                "duration_minutes": int(round(block1_hrs * 60)),
                "focus_area": "Conceptual Rebuilding",
                "activity": b1_act
            },
            {
                "block_name": "Targeted Practice Set",
                "allocated_hours": block2_hrs,
                "duration_minutes": int(round(block2_hrs * 60)),
                "focus_area": "Guided Problem Solving",
                "activity": b2_act
            },
            {
                "block_name": "Quick Revision & Active Recall",
                "allocated_hours": block3_hrs,
                "duration_minutes": int(round(block3_hrs * 60)),
                "focus_area": "Active Recall & Retention",
                "activity": b3_act
            }
        ]

        timetable.append({
            "day": day,
            "allocated_hours": daily_hours,
            "total_hours": daily_hours,
            "subject": subject_name,
            "topic": topic_name,
            "priority": priority,
            "focus_type": day_focus,
            "study_blocks": blocks,
            "blocks": blocks,
            "activity_description": f"{subject_name}: {topic_name} ({priority} Priority) - {day_focus}"
        })

    return timetable


def generate_weekly_targets(
    current_metrics: Union[Dict[str, Any], Any],
    weak_topics: Union[List[Dict[str, Any]], Dict[str, Any], List[str], str],
    target_horizon_weeks: int = 2
) -> List[Dict[str, Any]]:
    """
    Set concrete, measurable weekly recovery goals for a student across a given time horizon.

    Establishes target milestones for:
    1. Target Score Improvement (% improvement over baseline diagnostic).
    2. Practice Questions Completed (progressive volume and tier breakdown).
    3. Attendance Compliance Threshold (maintaining or restoring attendance minimums).

    Args:
        current_metrics: Current student metrics (dict, Series, or mapping) containing
            'score', 'final_exam_score', 'assignment_avg', 'attendance_pct', 'risk_level', etc.
        weak_topics: Identified weak topics to target in the weekly milestones.
        target_horizon_weeks: Number of recovery weeks to plan (default: 2).

    Returns:
        List[Dict[str, Any]]: Structured weekly milestone targets with quantitative success metrics.
    """
    def _extract(m: Any, k: str, def_val: Any = None) -> Any:
        if isinstance(m, dict):
            val = m.get(k)
            return val if val is not None else def_val
        elif hasattr(m, "__getitem__"):
            try:
                val = m[k]
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    return val
            except (KeyError, IndexError):
                pass
        return def_val

    # Extract score baseline
    score_val = _extract(current_metrics, "final_exam_score")
    if score_val is None:
        score_val = _extract(current_metrics, "score")
    if score_val is None:
        score_val = _extract(current_metrics, "current_score_pct")
    if score_val is None:
        score_val = _extract(current_metrics, "assignment_avg", 50.0)
    try:
        base_score = float(score_val)
    except (TypeError, ValueError):
        base_score = 50.0
    base_score = max(0.0, min(100.0, base_score))

    # Extract attendance baseline
    att_val = _extract(current_metrics, "attendance_pct")
    if att_val is None:
        att_val = _extract(current_metrics, "attendance", 100.0)
    try:
        base_att = float(att_val)
        if 0.0 <= base_att <= 1.0:
            base_att *= 100.0
    except (TypeError, ValueError):
        base_att = 100.0
    base_att = max(0.0, min(100.0, base_att))

    # Extract focus topics
    topic_list: List[str] = []
    if isinstance(weak_topics, str) and weak_topics.strip():
        topic_list = [weak_topics.strip()]
    elif isinstance(weak_topics, dict):
        t = weak_topics.get("topic")
        if t:
            topic_list = [str(t).strip()]
    elif isinstance(weak_topics, (list, tuple)):
        for item in weak_topics:
            if isinstance(item, dict) and item.get("topic"):
                topic_list.append(str(item["topic"]).strip())
            elif isinstance(item, str) and item.strip():
                topic_list.append(item.strip())

    if not topic_list:
        topic_list = ["Core Fundamentals & Problem Solving"]

    # Deduplicate while preserving order
    seen = set()
    unique_topics = []
    for t in topic_list:
        if t not in seen:
            seen.add(t)
            unique_topics.append(t)
    topics_summary = ", ".join(unique_topics[:3])

    # Horizon weeks validation
    try:
        horizon = int(target_horizon_weeks)
    except (TypeError, ValueError):
        horizon = 2
    horizon = max(1, min(12, horizon))

    milestones: List[Dict[str, Any]] = []

    for w in range(1, horizon + 1):
        # 1. Concrete Score Improvement Target
        if base_score < 50.0:
            improvement_pct = round(min(35.0, 7.5 * w), 1)
        elif base_score < 70.0:
            improvement_pct = round(min(25.0, 5.0 * w), 1)
        else:
            improvement_pct = round(min(15.0, 3.0 * w), 1)

        target_score = min(100.0, round(base_score + improvement_pct, 1))

        # 2. Practice Questions Target with Progression Breakdown
        base_q_count = 15 + (w - 1) * 10
        if w == 1:
            q_foundational = int(round(base_q_count * 0.55))
            q_intermediate = int(round(base_q_count * 0.35))
            q_exam = base_q_count - q_foundational - q_intermediate
        elif w == 2:
            q_foundational = int(round(base_q_count * 0.25))
            q_intermediate = int(round(base_q_count * 0.50))
            q_exam = base_q_count - q_foundational - q_intermediate
        else:
            q_foundational = int(round(base_q_count * 0.15))
            q_intermediate = int(round(base_q_count * 0.45))
            q_exam = base_q_count - q_foundational - q_intermediate

        # 3. Attendance Compliance Threshold Target
        if base_att < 70.0:
            att_target = min(85.0, round(base_att + 6.0 * w, 1))
        elif base_att < 75.0:
            att_target = min(85.0, round(base_att + 4.0 * w, 1))
        else:
            att_target = max(80.0, min(95.0, round(base_att, 1)))

        # Qualitative milestones & verification metrics
        if w == 1:
            goal_desc = (
                f"Master conceptual foundations in {topics_summary} and complete {base_q_count} practice questions "
                f"to achieve a +{improvement_pct:.1f}% score recovery (reach {target_score:.1f}%)."
            )
            success_metric = (
                f"Complete {base_q_count} questions ({q_foundational} foundational, {q_intermediate} intermediate), "
                f"score >= {target_score:.1f}% on weekly formative quiz, and maintain >= {att_target:.1f}% attendance."
            )
        elif w == 2:
            goal_desc = (
                f"Accelerate guided problem solving in {topics_summary} with {base_q_count} practice questions, "
                f"targeting {target_score:.1f}% score (+{improvement_pct:.1f}% overall gain)."
            )
            success_metric = (
                f"Complete {base_q_count} practice questions ({q_intermediate} intermediate, {q_exam} exam-level), "
                f"achieve >= {target_score:.1f}% on simulated test, and sustain >= {att_target:.1f}% attendance."
            )
        else:
            goal_desc = (
                f"Attain exam-level synthesis in {topics_summary} with {base_q_count} challenge problems, "
                f"targeting {target_score:.1f}% score under timed exam conditions."
            )
            success_metric = (
                f"Complete {base_q_count} questions ({q_exam} exam-level), score >= {target_score:.1f}% on full mock exam, "
                f"and verify >= {att_target:.1f}% attendance compliance."
            )

        action_items = [
            f"Solve {base_q_count} practice questions targeting {topics_summary} ({q_foundational} foundational, {q_intermediate} intermediate, {q_exam} exam-level).",
            f"Target formative score improvement of +{improvement_pct:.1f}% (reach baseline + target: {target_score:.1f}%).",
            f"Maintain weekly classroom attendance at or above the {att_target:.1f}% compliance threshold."
        ]

        milestones.append({
            "week": w,
            "week_label": f"Week {w}",
            "focus_topics": unique_topics,
            "baseline_score_pct": base_score,
            "target_score_pct": target_score,
            "target_score_improvement": f"+{improvement_pct:.1f}%",
            "target_score_improvement_pct": improvement_pct,
            "practice_questions_target": base_q_count,
            "practice_questions_breakdown": {
                "foundational": q_foundational,
                "intermediate": q_intermediate,
                "exam_level": q_exam
            },
            "attendance_threshold_pct": att_target,
            "goal": goal_desc,
            "success_metric": success_metric,
            "action_items": action_items
        })

    return milestones


def generate_study_timetable(
    weak_topics: List[Dict[str, Any]],
    available_hours_per_week: float = 12.0
) -> List[Dict[str, Any]]:
    """
    Generate an actionable weekly study timetable balancing student time availability
    and diagnosed topic weakness priorities.

    Allocation Strategy:
    - High Priority topics: 50% of available weekly study time
    - Medium Priority topics: 35% of available weekly study time
    - Low Priority / General Review: 15% of available weekly study time

    Args:
        weak_topics: List of weakness dictionaries with 'subject', 'topic', 'priority'.
        available_hours_per_week: Weekly study hours budget (default: 12.0 hours).

    Returns:
        List[Dict[str, Any]]: Day-by-day scheduled study blocks (Monday through Saturday).
    """
    if not weak_topics or available_hours_per_week <= 0:
        return []

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    total_days = len(days)
    hours_per_day = round(available_hours_per_week / total_days, 1)

    # Sort topics by priority order: High -> Medium -> Low
    priority_rank = {"High": 1, "Medium": 2, "Low": 3}
    sorted_topics = sorted(
        weak_topics,
        key=lambda x: priority_rank.get(x.get("priority", "Medium"), 4)
    )

    timetable: List[Dict[str, Any]] = []

    for idx, day in enumerate(days):
        topic_idx = idx % len(sorted_topics)
        assigned = sorted_topics[topic_idx]
        priority = assigned.get("priority", "Medium")

        # Define activity based on priority tier
        if priority == "High":
            activity = f"Core Concept Rebuild & Video Lecture: {assigned.get('topic')}"
            focus_type = "Conceptual Remediation"
        elif priority == "Medium":
            activity = f"Guided Practice Problems: {assigned.get('topic')}"
            focus_type = "Problem Solving"
        else:
            activity = f"Self-Assessment Quiz & Summary Notes: {assigned.get('topic')}"
            focus_type = "Retention & Review"

        timetable.append({
            "day": day,
            "allocated_hours": hours_per_day,
            "subject": assigned.get("subject", "General"),
            "topic": assigned.get("topic", "Core Fundamentals"),
            "priority": priority,
            "focus_type": focus_type,
            "activity_description": activity
        })

    return timetable


def build_recommendation_plan(
    student_record: Optional[Union[Dict[str, Any], Any]] = None,
    academic_df: Optional[Any] = None,
    predicted_marks: Optional[float] = None,
    risk_level: Optional[str] = None,
    study_hours_per_week: Optional[float] = None,
    days_per_week: int = 6,
    target_horizon_weeks: int = 2,
    previous_summary: Optional[Union[Dict[str, Any], Any]] = None
) -> Dict[str, Any]:
    """
    Build a comprehensive, unified personalized academic recommendation and recovery plan.

    Ties together:
    1. Weak topic diagnosis and ranking (identify_weak_topics).
    2. Curated practice questions progressing from foundational to exam-level, and video lessons (recommend_learning_resources).
    3. Daily study timetable structured across deep dive, practice sets, and quick revision (generate_daily_study_timetable).
    4. Actionable weekly improvement targets with score, question, and attendance metrics (generate_weekly_targets).
    5. Longitudinal progress and trajectory comparison if a baseline summary is provided (compare_progress_after_recommendations).

    Args:
        student_record: Student profile (dict, Series, or mapping) containing attributes such as
            'student_id', 'name', 'subject', 'weak_topic', 'attendance_pct', 'final_exam_score', etc.
        academic_df: Optional DataFrame of granular assessment rows.
        predicted_marks: Optional ML-forecasted exam score (float).
        risk_level: Optional ML-predicted risk classification ('High Risk', 'Medium Risk', 'Low Risk').
        study_hours_per_week: Optional weekly study hours budget (defaults to profile value or 12.0).
        days_per_week: Number of active study days per week (default: 6).
        target_horizon_weeks: Recovery time horizon in weeks (default: 2).
        previous_summary: Optional prior baseline summary for longitudinal progress comparison.

    Returns:
        Dict[str, Any]: Integrated recommendation plan containing weak topics, learning resources,
            daily timetable, weekly targets, progress comparison, and audience-tailored feedback.
    """
    def _extract(rec: Any, keys: List[str], default: Any = None) -> Any:
        if isinstance(rec, dict):
            for k in keys:
                if k in rec and rec[k] is not None:
                    return rec[k]
        elif hasattr(rec, "__getitem__"):
            for k in keys:
                try:
                    val = rec[k]
                    if val is not None and not (isinstance(val, float) and np.isnan(val)):
                        return val
                except (KeyError, IndexError):
                    pass
        return default

    # Handle None or non-dict input gracefully
    rec = student_record if student_record is not None else {}
    if not isinstance(rec, dict) and hasattr(rec, "to_dict"):
        try:
            rec = rec.to_dict()
        except Exception:
            rec = dict(rec)
    elif not isinstance(rec, dict):
        try:
            rec = dict(rec)
        except Exception:
            rec = {}

    prof = dict(rec)

    student_id = str(_extract(prof, ["student_id", "id"], "N/A")).strip()
    full_name = str(_extract(prof, ["name", "full_name", "student_name"], "Student")).strip()

    subject = _extract(prof, ["subject", "subject_name", "department"], "General Coursework")
    if not subject or str(subject).strip() in ["", "None", "nan"]:
        subject = "General Coursework"
    else:
        subject = str(subject).strip()

    # Extract score
    score_val = predicted_marks
    if score_val is None:
        score_val = _extract(prof, ["final_exam_score", "score", "current_score_pct", "assignment_avg", "quiz_avg"], 50.0)
    try:
        current_score = float(score_val)
    except (TypeError, ValueError):
        current_score = 50.0
    current_score = max(0.0, min(100.0, current_score))
    prof["final_exam_score"] = current_score

    # Extract attendance
    att_val = _extract(prof, ["attendance_pct", "attendance", "attendance_rate"], 100.0)
    try:
        attendance_pct = float(att_val)
        if 0.0 <= attendance_pct <= 1.0:
            attendance_pct *= 100.0
    except (TypeError, ValueError):
        attendance_pct = 100.0
    attendance_pct = max(0.0, min(100.0, attendance_pct))
    prof["attendance_pct"] = attendance_pct

    # Resolve risk level
    resolved_risk = risk_level
    if not resolved_risk:
        resolved_risk = _extract(prof, ["risk_level", "risk_tier", "priority_level"])
    if not resolved_risk:
        resolved_risk = "High Risk" if (current_score < 50.0 or attendance_pct < 70.0) else (
            "Medium Risk" if (current_score < 70.0 or attendance_pct < 75.0) else "Low Risk"
        )
    prof["risk_level"] = str(resolved_risk)

    # Resolve study hours
    if study_hours_per_week is None:
        raw_hours = _extract(prof, ["study_hours_per_week", "study_hours", "available_hours_per_week"], 12.0)
        try:
            study_budget = float(raw_hours)
        except (TypeError, ValueError):
            study_budget = 12.0
    else:
        study_budget = float(study_hours_per_week)
    study_budget = max(2.0, min(36.0, study_budget))

    # 1. Identify and prioritize weak topics
    weak_topics = identify_weak_topics(
        student_record=prof,
        academic_df=academic_df,
        predicted_marks=predicted_marks,
        risk_level=resolved_risk
    )
    if not weak_topics:
        top_weakness = {
            "subject": subject,
            "topic": "Core Fundamentals & Problem Solving",
            "current_score_pct": round(current_score, 1),
            "score_pct": round(current_score, 1),
            "attendance_pct": round(attendance_pct, 1),
            "priority": "Medium",
            "severity": "Medium",
            "reason": f"Baseline diagnostic score: {current_score:.1f}%"
        }
        weak_topics = [top_weakness]
    else:
        top_weakness = weak_topics[0]

    primary_priority = top_weakness["priority"]

    # 2. Recommend tiered practice questions and video lessons
    learning_resources = recommend_learning_resources(
        weak_topics=weak_topics,
        default_subject=subject
    )
    curated_resource = learning_resources[0] if learning_resources else get_curated_resources(subject, top_weakness["topic"])

    # 3. Generate daily study timetable
    daily_timetable = generate_daily_study_timetable(
        weak_topics=weak_topics,
        study_hours_per_week=study_budget,
        days_per_week=days_per_week
    )

    # 4. Generate weekly improvement targets
    weekly_targets = generate_weekly_targets(
        current_metrics=prof,
        weak_topics=weak_topics,
        target_horizon_weeks=target_horizon_weeks
    )

    # 5. Longitudinal Progress Comparison (if previous baseline summary is provided)
    progress_comparison = None
    if previous_summary is not None:
        progress_comparison = compare_progress_after_recommendations(
            baseline_summary=previous_summary,
            follow_up_summary=prof
        )

    # 6. Audience-tailored summaries & action plans
    exec_summary = (
        f"Recommendation plan compiled for {full_name} ({student_id}) under [{primary_priority} Priority] status. "
        f"Current metrics: {current_score:.1f}% academic score, {attendance_pct:.1f}% attendance, and {resolved_risk} risk status. "
        f"Primary focus topic: '{top_weakness.get('subject', subject)}: {top_weakness.get('topic')}'."
    )

    if primary_priority == "High":
        student_action_plan = (
            f"Focus on foundational concept rebuilding for '{top_weakness.get('topic')}'. "
            f"Watch the recommended video lessons, complete starter practice drills, and attend all lectures "
            f"to raise attendance above {attendance_pct:.1f}%."
        )
        teacher_recs = (
            f"High-priority intervention required for {full_name}. Student presents with critical weakness in "
            f"'{top_weakness.get('topic')}' ({current_score:.1f}% score, {attendance_pct:.1f}% attendance). "
            f"Schedule an early 1-on-1 diagnostic check and monitor weekly milestone completion."
        )
    elif primary_priority == "Medium":
        student_action_plan = (
            f"Reinforce problem-solving skills in '{top_weakness.get('topic')}'. "
            f"Work through intermediate guided practice problem sets and participate actively during class tutorials."
        )
        teacher_recs = (
            f"Student {full_name} is performing at a borderline level ({current_score:.1f}%). "
            f"Guided practice on multi-step problems and regular quiz feedback will help elevate them to mastery."
        )
    else:
        student_action_plan = (
            f"Maintain your strong momentum in '{top_weakness.get('topic')}'. "
            f"Challenge yourself with exam-level and timed practice questions to build peak speed and exam readiness."
        )
        teacher_recs = (
            f"Student {full_name} demonstrates solid conceptual comprehension ({current_score:.1f}%). "
            f"Encourage exploration of advanced challenge topics and peer-mentoring opportunities."
        )

    return {
        "student_id": student_id,
        "full_name": full_name,
        "priority_level": primary_priority,
        "subject": subject,
        "diagnosed_weakness": top_weakness,
        "weak_topics": weak_topics,
        "learning_resources": learning_resources,
        "curated_resources": curated_resource,
        "daily_study_timetable": daily_timetable,
        "study_timetable": daily_timetable,
        "weekly_targets": weekly_targets,
        "weekly_milestones": weekly_targets,
        "progress_comparison": progress_comparison,
        "executive_summary": exec_summary,
        "student_action_plan": student_action_plan,
        "teacher_recommendations": teacher_recs
    }


def generate_student_recommendations(
    student_profile: Dict[str, Any],
    score_pct: Optional[float] = None,
    attendance_pct: Optional[float] = None
) -> Dict[str, Any]:
    """
    Generate an integrated, end-to-end personalized learning intervention plan for a student.

    Combines:
    1. Weakness prioritization via identify_weak_topics & compute_weakness_priority
    2. Curated video and practice resources for identified weak topics
    3. Personalized weekly study timetable
    4. Actionable weekly milestones & target metrics

    Args:
        student_profile: Dictionary containing student attributes ('student_id', 'name', 'subject', 'weak_topic', etc.).
        score_pct: Optional explicit score percentage (defaults to profile values).
        attendance_pct: Optional explicit attendance percentage (defaults to profile value).

    Returns:
        Dict[str, Any]: Comprehensive learning recommendation report.
    """
    prof = dict(student_profile) if student_profile else {}
    if score_pct is not None:
        prof["final_exam_score"] = float(score_pct)
    if attendance_pct is not None:
        prof["attendance_pct"] = float(attendance_pct)

    return build_recommendation_plan(
        student_record=prof,
        academic_df=prof.get("academic_df", None),
        predicted_marks=prof.get("predicted_marks", score_pct),
        risk_level=prof.get("risk_level", None),
        study_hours_per_week=prof.get("study_hours_per_week", 12.0),
        days_per_week=6,
        target_horizon_weeks=3
    )


def compare_progress_after_recommendations(
    baseline_summary: Union[Dict[str, Any], Any],
    follow_up_summary: Union[Dict[str, Any], Any]
) -> Dict[str, Any]:
    """
    Compare baseline vs. follow-up academic telemetry after learning recommendations.

    Evaluates:
    1. Average academic scores and composite performance deltas.
    2. Topic-level score improvements for targeted weak conceptual areas.
    3. Attendance compliance and engagement trends.
    4. ML-forecasted exam marks and multi-tier risk level transitions.
    5. Overall learning trajectory classification ('Improving', 'Steady', 'Needs Intervention').
    6. Audience-tailored diagnostic summaries for students, instructors, and executive dashboards.

    Args:
        baseline_summary: Student metrics prior to intervention (dict, Series, or mapping).
        follow_up_summary: Student metrics following recommendation period (dict, Series, or mapping).

    Returns:
        Dict[str, Any]: Comprehensive longitudinal progress report with deltas, trajectory,
            topic breakdowns, and actionable feedback.
    """
    def _extract_metric(rec: Any, keys: List[str], default: Any = None) -> Any:
        if isinstance(rec, dict):
            for k in keys:
                if k in rec and rec[k] is not None:
                    return rec[k]
        elif hasattr(rec, "__getitem__"):
            for k in keys:
                try:
                    val = rec[k]
                    if val is not None and not (isinstance(val, float) and np.isnan(val)):
                        return val
                except (KeyError, IndexError):
                    pass
        return default

    # Student identification
    student_id = _extract_metric(follow_up_summary, ["student_id"], _extract_metric(baseline_summary, ["student_id"], "N/A"))
    student_name = _extract_metric(follow_up_summary, ["name", "full_name"], _extract_metric(baseline_summary, ["name", "full_name"], "Student"))

    # Average score
    score_keys = ["average_score", "final_exam_score", "score", "current_score_pct", "assignment_avg", "quiz_avg"]
    score_base = float(_extract_metric(baseline_summary, score_keys, 50.0))
    score_follow = float(_extract_metric(follow_up_summary, score_keys, score_base))
    score_delta = round(score_follow - score_base, 2)

    # Attendance percentage
    att_keys = ["attendance_pct", "attendance", "attendance_rate"]
    att_base = float(_extract_metric(baseline_summary, att_keys, 100.0))
    if 0.0 <= att_base <= 1.0:
        att_base *= 100.0
    att_follow = float(_extract_metric(follow_up_summary, att_keys, att_base))
    if 0.0 <= att_follow <= 1.0:
        att_follow *= 100.0
    att_delta = round(att_follow - att_base, 2)

    # Predicted marks
    pred_keys = ["predicted_marks", "marks_predicted", "forecast_marks"]
    pred_base = _extract_metric(baseline_summary, pred_keys, None)
    pred_follow = _extract_metric(follow_up_summary, pred_keys, None)
    pred_base_val = float(pred_base) if pred_base is not None else None
    pred_follow_val = float(pred_follow) if pred_follow is not None else None
    pred_delta = round(pred_follow_val - pred_base_val, 2) if (pred_base_val is not None and pred_follow_val is not None) else None

    # Risk level / tier
    risk_keys = ["risk_tier", "risk_level", "priority_level", "risk"]
    risk_base = str(_extract_metric(baseline_summary, risk_keys, "Medium Risk")).strip()
    risk_follow = str(_extract_metric(follow_up_summary, risk_keys, risk_base)).strip()

    # Risk rank mapping for transition direction
    risk_ranks = {
        "low risk": 1, "low": 1,
        "medium risk": 2, "medium": 2,
        "high risk": 3, "high": 3
    }
    r_base_rank = risk_ranks.get(risk_base.lower(), 2)
    r_follow_rank = risk_ranks.get(risk_follow.lower(), 2)
    if r_follow_rank < r_base_rank:
        risk_status = "Reduced"
    elif r_follow_rank > r_base_rank:
        risk_status = "Escalated"
    else:
        risk_status = "Unchanged"

    # Weak topic scores extraction
    def _extract_topic_dict(summary: Any) -> Dict[str, float]:
        t_dict: Dict[str, float] = {}
        for k in ["weak_topic_scores", "topic_scores", "topics"]:
            v = _extract_metric(summary, [k])
            if isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    try:
                        t_dict[str(sub_k).strip()] = float(sub_v)
                    except (TypeError, ValueError):
                        pass
                return t_dict
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        top_name = item.get("topic")
                        s = item.get("score", item.get("current_score_pct", item.get("score_pct")))
                        if top_name and s is not None:
                            try:
                                t_dict[str(top_name).strip()] = float(s)
                            except (TypeError, ValueError):
                                pass
                return t_dict

        wt_list = _extract_metric(summary, ["weak_topics"])
        if isinstance(wt_list, list):
            for item in wt_list:
                if isinstance(item, dict):
                    top_name = item.get("topic")
                    s = item.get("current_score_pct", item.get("score_pct", item.get("score")))
                    if top_name and s is not None:
                        try:
                            t_dict[str(top_name).strip()] = float(s)
                        except (TypeError, ValueError):
                            pass
            if t_dict:
                return t_dict

        single_t = _extract_metric(summary, ["weak_topic"])
        if single_t and str(single_t).strip().lower() not in ["", "none", "null"]:
            s = _extract_metric(summary, ["final_exam_score", "score", "assignment_avg"])
            if s is not None:
                try:
                    t_dict[str(single_t).strip()] = float(s)
                except (TypeError, ValueError):
                    pass
        return t_dict

    base_topics = _extract_topic_dict(baseline_summary)
    follow_topics = _extract_topic_dict(follow_up_summary)
    all_topic_names = sorted(set(list(base_topics.keys()) + list(follow_topics.keys())))

    topic_diffs: List[Dict[str, Any]] = []
    topic_deltas: List[float] = []
    for t_name in all_topic_names:
        t_b = base_topics.get(t_name)
        t_f = follow_topics.get(t_name)
        if t_b is not None and t_f is not None:
            t_d = round(t_f - t_b, 2)
            topic_deltas.append(t_d)
            status = "Improved" if t_d > 0 else ("Declined" if t_d < 0 else "Unchanged")
        elif t_f is not None:
            t_d = None
            status = "New Assessment"
        else:
            t_d = None
            status = "Resolved / Untested"

        topic_diffs.append({
            "topic": t_name,
            "baseline_score": round(t_b, 1) if t_b is not None else None,
            "follow_up_score": round(t_f, 1) if t_f is not None else None,
            "delta": t_d,
            "status": status
        })

    # Classify Trajectory
    avg_topic_delta = (sum(topic_deltas) / len(topic_deltas)) if topic_deltas else 0.0

    if score_delta <= -3.0 or att_delta <= -5.0 or risk_status == "Escalated" or (topic_deltas and avg_topic_delta <= -4.0 and score_delta <= 0):
        trajectory = "Needs Intervention"
    elif score_delta >= 3.0 or risk_status == "Reduced" or (topic_deltas and avg_topic_delta >= 5.0 and score_delta >= 0 and att_delta >= -2.0):
        trajectory = "Improving"
    else:
        trajectory = "Steady"

    is_improving = trajectory == "Improving"

    def _status_for_delta(delta: Optional[float], positive_is_good: bool = True) -> str:
        if delta is None:
            return "N/A"
        if delta > 0:
            return "Improved" if positive_is_good else "Escalated"
        elif delta < 0:
            return "Declined" if positive_is_good else "Reduced"
        return "Unchanged"

    metrics_comp = {
        "average_score": {
            "baseline": round(score_base, 1),
            "follow_up": round(score_follow, 1),
            "delta": round(score_delta, 1),
            "status": _status_for_delta(score_delta)
        },
        "attendance_pct": {
            "baseline": round(att_base, 1),
            "follow_up": round(att_follow, 1),
            "delta": round(att_delta, 1),
            "status": _status_for_delta(att_delta)
        },
        "predicted_marks": {
            "baseline": round(pred_base_val, 1) if pred_base_val is not None else None,
            "follow_up": round(pred_follow_val, 1) if pred_follow_val is not None else None,
            "delta": pred_delta,
            "status": _status_for_delta(pred_delta) if pred_delta is not None else "N/A"
        },
        "risk_tier": {
            "baseline": risk_base,
            "follow_up": risk_follow,
            "changed": risk_base != risk_follow,
            "status": risk_status
        }
    }

    if trajectory == "Improving":
        exec_summary = (
            f"Student {student_name} ({student_id}) demonstrates an [Improving] learning trajectory. "
            f"Average score changed by {score_delta:+.1f}% ({score_base:.1f}% -> {score_follow:.1f}%), "
            f"attendance shifted by {att_delta:+.1f}%, and risk tier transitioned from '{risk_base}' to '{risk_follow}'."
        )
        student_feedback = (
            f"Great job, {student_name}! Your academic metrics show clear progress ({score_delta:+.1f}% score gain). "
            f"Your targeted practice on weak topics is paying off. Continue executing your daily study blocks!"
        )
        teacher_notes = (
            f"Positive trajectory confirmed for {student_name}. Learning interventions produced measurable "
            f"gains ({score_delta:+.1f}% score delta, risk status: {risk_status}). Maintain current timetable and recommend "
            f"progressing from intermediate to exam-level practice problems."
        )
    elif trajectory == "Needs Intervention":
        exec_summary = (
            f"Student {student_name} ({student_id}) is flagged as [Needs Intervention]. "
            f"Performance shifted by {score_delta:+.1f}% score delta, attendance shifted by {att_delta:+.1f}%, "
            f"and risk status is currently '{risk_follow}' ({risk_status})."
        )
        student_feedback = (
            f"Attention needed, {student_name}: your recent scores or attendance have declined ({score_delta:+.1f}%). "
            f"We encourage attending office hours this week and focusing your study sessions on foundational concept rebuild."
        )
        teacher_notes = (
            f"High-priority academic alert for {student_name}: negative performance delta detected ({score_delta:+.1f}% score, "
            f"{att_delta:+.1f}% attendance, risk: '{risk_follow}'). Schedule an immediate 1-on-1 counseling session and review "
            f"foundational prerequisites."
        )
    else:
        exec_summary = (
            f"Student {student_name} ({student_id}) displays a [Steady] academic trajectory. "
            f"Score changed by {score_delta:+.1f}% ({score_base:.1f}% -> {score_follow:.1f}%) "
            f"with stable attendance ({att_follow:.1f}%) and '{risk_follow}' status."
        )
        student_feedback = (
            f"Good consistency, {student_name}. Your performance is stable. To take your understanding to the next level, "
            f"challenge yourself with more intermediate and exam-level practice problem sets."
        )
        teacher_notes = (
            f"Stable academic trajectory for {student_name}. Score delta is within normal threshold ({score_delta:+.1f}%). "
            f"Encourage student to increase weekly practice problem volume to catalyze accelerated score recovery."
        )

    return {
        "student_id": student_id,
        "student_name": student_name,
        "trajectory": trajectory,
        "trajectory_status": trajectory,
        "is_improving": is_improving,
        "score_delta": score_delta,
        "attendance_delta": att_delta,
        "predicted_marks_delta": pred_delta,
        "metrics_comparison": metrics_comp,
        "topic_comparisons": topic_diffs,
        "executive_summary": exec_summary,
        "student_feedback": student_feedback,
        "teacher_notes": teacher_notes
    }


def simulate_student_what_if(
    student_data: Dict[str, Any],
    target_attendance_pct: float,
    target_assessment_pct: float,
) -> Dict[str, Any]:
    """
    Estimate a student's standing and weekly study focus under hypothetical
    target attendance and upcoming assessment scores.

    Strictly an assistive decision-support estimate (never a final grade).
    All inputs and outputs are clamped to [0.0, 100.0].
    """
    curr_att = max(0.0, min(100.0, float(student_data.get("attendance_pct", 75.0) or 0.0)))
    curr_assign = max(0.0, min(100.0, float(student_data.get("assignment_avg", 65.0) or 0.0)))
    curr_hist = max(0.0, min(100.0, float(student_data.get("historical_score", curr_assign) or 0.0)))
    curr_score = max(0.0, min(100.0, float(student_data.get("final_exam_score", (curr_assign + curr_hist) / 2.0) or 0.0)))

    tgt_att = max(0.0, min(100.0, float(target_attendance_pct)))
    tgt_assess = max(0.0, min(100.0, float(target_assessment_pct)))

    # Weighted blend: 50% upcoming assessment target, 30% baseline mastery, 20% attendance engagement
    baseline_mastery = (curr_assign * 0.5) + (curr_hist * 0.5)
    est_score = max(0.0, min(100.0, round((tgt_assess * 0.50) + (baseline_mastery * 0.30) + (tgt_att * 0.20), 1)))
    score_delta = round(est_score - curr_score, 1)
    att_delta = round(tgt_att - curr_att, 1)

    if est_score < 55.0 or tgt_att < 70.0:
        est_risk = "High Risk"
        weekly_hours = 14.0
        focus_msg = (
            "Decision-Support Estimate: Prioritize attending 100% of upcoming classes and dedicate "
            "~14 hrs/week (foundational concept drills + faculty office hours) to lift standing."
        )
    elif est_score < 75.0 or tgt_att < 80.0:
        est_risk = "Medium Risk"
        weekly_hours = 10.0
        focus_msg = (
            "Decision-Support Estimate: Maintain >=80% attendance and allocate ~10 hrs/week to "
            "guided practice sets and weekly active-recall quizzes."
        )
    else:
        est_risk = "Low Risk"
        weekly_hours = 7.0
        focus_msg = (
            "Decision-Support Estimate: Strong projected standing. Sustain ~7 hrs/week on "
            "exam-level synthesis problems and timed mock papers."
        )

    return {
        "student_id": str(student_data.get("student_id") or "Unknown"),
        "target_attendance_pct": round(tgt_att, 1),
        "target_assessment_pct": round(tgt_assess, 1),
        "estimated_score_pct": est_score,
        "estimated_risk_tier": est_risk,
        "score_delta": score_delta,
        "attendance_delta": att_delta,
        "recommended_weekly_hours": weekly_hours,
        "updated_study_focus": focus_msg,
        "is_decision_support_estimate": True,
    }


def generate_spaced_repetition_plan(
    weak_topics: Optional[Union[List[Dict[str, Any]], List[str], Dict[str, Any]]],
    start_date: Optional[Union[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Generate a `+1`, `+3`, and `+7` day spaced-repetition revision queue from weak topics.

    Each topic receives three chronological checkpoints:
      - +1 day: Concept Recap & Formula Review
      - +3 days: Active Recall & Self-Quiz
      - +7 days: Timed Practice Problems
    """
    from datetime import date, datetime, timedelta

    if start_date is None:
        anchor = date.today()
    elif isinstance(start_date, datetime):
        anchor = start_date.date()
    elif isinstance(start_date, date):
        anchor = start_date
    else:
        anchor = date.fromisoformat(str(start_date).strip())

    raw_items: List[Any]
    if not weak_topics:
        raw_items = []
    elif isinstance(weak_topics, dict):
        raw_items = [weak_topics]
    else:
        raw_items = list(weak_topics)

    normalized: List[Dict[str, str]] = []
    seen: set[str] = set()
    for item in raw_items:
        if isinstance(item, dict):
            t_name = str(item.get("topic") or item.get("weak_topic") or "").strip()
            subj = str(item.get("subject") or "General Coursework").strip()
            prio = str(item.get("priority") or item.get("priority_level") or "Medium").strip()
        else:
            t_name = str(item or "").strip()
            subj = "General Coursework"
            prio = "Medium"
        if not t_name or t_name.lower() in ("none", "null") or t_name.lower() in seen:
            continue
        seen.add(t_name.lower())
        normalized.append({"topic": t_name, "subject": subj, "priority": prio})

    if not normalized:
        return {
            "start_date": anchor.isoformat(),
            "checkpoints": [],
            "total_reviews": 0,
            "total_estimated_minutes": 0,
            "topics_covered": [],
            "message": "No weak topics flagged; schedule general weekly maintenance review.",
        }

    stages = (
        (1, "+1 day", "Concept Recap & Formula Review", 20),
        (3, "+3 days", "Active Recall & Self-Quiz", 25),
        (7, "+7 days", "Timed Practice Problems", 35),
    )

    checkpoints: List[Dict[str, Any]] = []
    for entry in normalized:
        extra_mins = 5 if entry["priority"].lower() in ("high", "critical", "urgent") else 0
        for offset_days, label, action, base_mins in stages:
            review_dt = anchor + timedelta(days=offset_days)
            checkpoints.append(
                {
                    "topic": entry["topic"],
                    "subject": entry["subject"],
                    "priority": entry["priority"],
                    "offset_days": offset_days,
                    "interval_label": label,
                    "review_date": review_dt.isoformat(),
                    "focus_action": action,
                    "estimated_minutes": base_mins + extra_mins,
                }
            )

    checkpoints.sort(key=lambda c: (c["review_date"], c["offset_days"], c["topic"]))
    return {
        "start_date": anchor.isoformat(),
        "checkpoints": checkpoints,
        "total_reviews": len(checkpoints),
        "total_estimated_minutes": sum(int(c["estimated_minutes"]) for c in checkpoints),
        "topics_covered": [t["topic"] for t in normalized],
        "message": f"Generated {len(checkpoints)} spaced-repetition checkpoints across {len(normalized)} topic(s).",
    }
