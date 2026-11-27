"""
test_recommendations.py - Unit & Integration Tests for Edu Track AI Recommendation Engine.

Validates:
1. compute_weakness_priority: Decision boundary rules (High, Medium, Low) for scores & attendance.
2. get_curated_resources: Curated educational resource catalog lookups and fallback handling.
3. generate_study_timetable: Time allocation across weekly days based on priority rankings.
4. generate_student_recommendations: End-to-end student intervention plan generation.
"""

import sys
from pathlib import Path
import pytest

# Ensure student-performance-ai package is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.recommendations import (
    compute_weakness_priority,
    identify_weak_topics,
    recommend_learning_resources,
    register_learning_resources,
    get_curated_resources,
    generate_study_timetable,
    generate_daily_study_timetable,
    generate_weekly_targets,
    generate_student_recommendations,
    compare_progress_after_recommendations,
    build_recommendation_plan
)


def test_compute_weakness_priority_high():
    """Verify High priority is assigned when score < 50% or attendance < 70%."""
    # Low score, high attendance -> High priority
    assert compute_weakness_priority(score_pct=45.0, attendance_pct=95.0) == "High"

    # High score, critical attendance deficit (<70%) -> High priority
    assert compute_weakness_priority(score_pct=85.0, attendance_pct=65.0) == "High"

    # Both low score and attendance deficit -> High priority
    assert compute_weakness_priority(score_pct=35.0, attendance_pct=50.0) == "High"

    # Exact lower boundary: score 49.9 -> High
    assert compute_weakness_priority(score_pct=49.9, attendance_pct=100.0) == "High"
    # Exact lower boundary: attendance 69.9 -> High
    assert compute_weakness_priority(score_pct=90.0, attendance_pct=69.9) == "High"


def test_compute_weakness_priority_medium():
    """Verify Medium priority is assigned when 50% <= score < 70% or 70% <= attendance < 75%."""
    # Score between 50% and 70%, good attendance
    assert compute_weakness_priority(score_pct=50.0, attendance_pct=85.0) == "Medium"
    assert compute_weakness_priority(score_pct=65.0, attendance_pct=90.0) == "Medium"
    assert compute_weakness_priority(score_pct=69.9, attendance_pct=80.0) == "Medium"

    # Good score, but attendance in warning band (70% <= att < 75%)
    assert compute_weakness_priority(score_pct=80.0, attendance_pct=70.0) == "Medium"
    assert compute_weakness_priority(score_pct=85.0, attendance_pct=74.9) == "Medium"


def test_compute_weakness_priority_low():
    """Verify Low priority is assigned when score >= 70% and attendance >= 75%."""
    # Boundary: score 70.0, attendance 75.0 -> Low
    assert compute_weakness_priority(score_pct=70.0, attendance_pct=75.0) == "Low"

    # High achievers with strong attendance
    assert compute_weakness_priority(score_pct=88.0, attendance_pct=92.0) == "Low"
    assert compute_weakness_priority(score_pct=100.0, attendance_pct=100.0) == "Low"

    # Default attendance parameter (100.0)
    assert compute_weakness_priority(score_pct=75.0) == "Low"
    assert compute_weakness_priority(score_pct=40.0) == "High"


def test_get_curated_resources():
    """Verify resource catalog lookups for mapped topics and unmapped fallbacks."""
    # Mapped topic: Data Structures -> Binary Trees
    bt_res = get_curated_resources("Data Structures", "Binary Trees")
    assert bt_res["has_curated_resources"] is True
    assert "video_url" in bt_res
    assert len(bt_res["practice_problems"]) >= 3
    assert "LeetCode" in bt_res["practice_problems"][0]
    assert "CLRS" in bt_res["reading_ref"]

    # Mapped topic: Calculus -> Integration by Parts
    calc_res = get_curated_resources("Calculus", "Integration by Parts")
    assert calc_res["has_curated_resources"] is True
    assert "3Blue1Brown" in calc_res["video_title"]

    # Unmapped topic fallback
    fallback_res = get_curated_resources("Physics", "Quantum Tunneling")
    assert fallback_res["has_curated_resources"] is False
    assert "youtube.com/results" in fallback_res["video_url"]
    assert len(fallback_res["practice_problems"]) > 0


def test_generate_study_timetable():
    """Verify weekly study schedule generation and time allocation."""
    weakness_list = [
        {"subject": "Calculus", "topic": "Integration by Parts", "priority": "High"},
        {"subject": "Algorithms", "topic": "Sorting Algorithms", "priority": "Medium"}
    ]

    timetable = generate_study_timetable(weakness_list, available_hours_per_week=12.0)

    # Monday through Saturday = 6 days
    assert len(timetable) == 6
    assert timetable[0]["day"] == "Monday"
    assert timetable[-1]["day"] == "Saturday"

    # 12 hours / 6 days = 2.0 hours per day
    for block in timetable:
        assert block["allocated_hours"] == 2.0
        assert "activity_description" in block
        assert block["priority"] in ["High", "Medium"]

    # Empty inputs
    assert generate_study_timetable([], 10.0) == []
    assert generate_study_timetable(weakness_list, 0.0) == []


def test_generate_student_recommendations():
    """Verify integrated end-to-end student intervention plan."""
    profile = {
        "student_id": "STU1001",
        "name": "Kavya Sharma",
        "subject": "Data Structures",
        "weak_topic": "Binary Trees",
        "final_exam_score": 45.0,
        "attendance_pct": 65.0,
        "study_hours_per_week": 12.0
    }

    plan = generate_student_recommendations(profile)

    assert plan["student_id"] == "STU1001"
    assert plan["full_name"] == "Kavya Sharma"
    # 45% score & 65% attendance -> High Priority
    assert plan["priority_level"] == "High"
    assert plan["diagnosed_weakness"]["priority"] == "High"

    # Resources
    assert plan["curated_resources"]["has_curated_resources"] is True
    assert "video_url" in plan["curated_resources"]

    # Timetable & Milestones
    assert len(plan["study_timetable"]) == 6
    assert len(plan["weekly_milestones"]) == 3
    assert "High Priority" in plan["executive_summary"]


def test_identify_weak_topics_with_granular_df():
    """Verify topic diagnostics with granular assessment rows across multiple topics and subjects."""
    import pandas as pd
    academic_df = pd.DataFrame([
        {"student_id": "STU1001", "subject": "Data Structures", "topic": "Binary Trees", "marks_obtained": 38.0, "max_marks": 100.0},
        {"student_id": "STU1001", "subject": "Data Structures", "topic": "Dynamic Programming", "marks_obtained": 58.0, "max_marks": 100.0},
        {"student_id": "STU1001", "subject": "Data Structures", "topic": "Linked Lists", "marks_obtained": 88.0, "max_marks": 100.0},
        # Other student's record that should be filtered out
        {"student_id": "STU1002", "subject": "Data Structures", "topic": "Graph Traversal", "marks_obtained": 20.0, "max_marks": 100.0},
    ])
    student_rec = {
        "student_id": "STU1001",
        "subject": "Data Structures",
        "attendance_pct": 85.0
    }

    weaknesses = identify_weak_topics(student_rec, academic_df=academic_df)

    assert len(weaknesses) == 3
    # Check ranking: Binary Trees (38% -> High) first, Dynamic Programming (58% -> Medium) second, Linked Lists (88% -> Low) third
    assert weaknesses[0]["topic"] == "Binary Trees"
    assert weaknesses[0]["priority"] == "High"
    assert weaknesses[0]["severity"] == "High"
    assert weaknesses[0]["current_score_pct"] == 38.0
    assert "below passing threshold" in weaknesses[0]["reason"]

    assert weaknesses[1]["topic"] == "Dynamic Programming"
    assert weaknesses[1]["priority"] == "Medium"
    assert weaknesses[1]["current_score_pct"] == 58.0

    assert weaknesses[2]["topic"] == "Linked Lists"
    assert weaknesses[2]["priority"] == "Low"
    assert weaknesses[2]["current_score_pct"] == 88.0


def test_identify_weak_topics_fallback_sparse():
    """Verify graceful fallback to profile weak_topic and subject when academic_df is None or empty."""
    student_rec = {
        "student_id": "STU1003",
        "subject": "Calculus",
        "weak_topic": "Integration by Parts",
        "final_exam_score": 42.0,
        "attendance_pct": 68.0
    }

    weaknesses = identify_weak_topics(student_rec, academic_df=None)
    assert len(weaknesses) == 1
    assert weaknesses[0]["subject"] == "Calculus"
    assert weaknesses[0]["topic"] == "Integration by Parts"
    assert weaknesses[0]["priority"] == "High"
    assert weaknesses[0]["current_score_pct"] == 42.0
    assert "attendance deficit" in weaknesses[0]["reason"]


def test_identify_weak_topics_fallback_empty_topic():
    """Verify default topic assignment when student record lacks a specific weak_topic."""
    student_rec = {
        "student_id": "STU1004",
        "subject": "Linear Algebra",
        "weak_topic": "",
        "final_exam_score": 62.0,
        "attendance_pct": 90.0
    }

    weaknesses = identify_weak_topics(student_rec, academic_df=None)
    assert len(weaknesses) == 1
    assert weaknesses[0]["topic"] == "Core Fundamentals & Problem Solving"
    assert weaknesses[0]["priority"] == "Medium"


def test_identify_weak_topics_priority_escalation():
    """Verify priority escalation when risk_level is High or predicted_marks is critical (< 40)."""
    # Borderline score (65%) and high attendance (85%) would normally be Medium priority
    student_rec = {
        "student_id": "STU1005",
        "subject": "Algorithms",
        "weak_topic": "Divide & Conquer",
        "final_exam_score": 65.0,
        "attendance_pct": 85.0
    }

    # Without escalation -> Medium
    base_res = identify_weak_topics(student_rec)
    assert base_res[0]["priority"] == "Medium"

    # With High Risk escalation -> escalated to High
    escalated_res = identify_weak_topics(student_rec, risk_level="High Risk")
    assert escalated_res[0]["priority"] == "High"
    assert "Priority escalated" in escalated_res[0]["reason"]

    # With predicted_marks < 40 -> escalated to High
    marks_escalated = identify_weak_topics(student_rec, predicted_marks=35.0)
    assert marks_escalated[0]["priority"] == "High"
    assert "Priority escalated" in marks_escalated[0]["reason"]


def test_identify_weak_topics_with_series():
    """Verify identify_weak_topics works seamlessly when passed a pandas Series."""
    import pandas as pd
    series = pd.Series({
        "student_id": "STU1006",
        "subject": "Database Systems",
        "weak_topic": "Normalization (BCNF)",
        "final_exam_score": 48.0,
        "attendance_pct": 92.0
    })

    weaknesses = identify_weak_topics(series)
    assert len(weaknesses) == 1
    assert weaknesses[0]["subject"] == "Database Systems"
    assert weaknesses[0]["topic"] == "Normalization (BCNF)"
    assert weaknesses[0]["priority"] == "High"
    assert weaknesses[0]["current_score_pct"] == 48.0


def test_recommend_learning_resources_tiers():
    """Verify structured practice question sets progressing from foundational to exam-level and video lesson concepts."""
    weak_topics = [
        {"subject": "Data Structures", "topic": "Binary Trees", "priority": "High"},
        {"subject": "Calculus", "topic": "Integration by Parts", "priority": "Medium"}
    ]

    resources = recommend_learning_resources(weak_topics)
    assert len(resources) == 2

    # Verify first item (Binary Trees)
    bt = resources[0]
    assert bt["subject"] == "Data Structures"
    assert bt["topic"] == "Binary Trees"
    assert bt["priority"] == "High"
    assert bt["has_curated_resources"] is True

    # Practice question sets: foundational, intermediate, exam_level
    p_sets = bt["practice_question_sets"]
    assert "foundational" in p_sets
    assert "intermediate" in p_sets
    assert "exam_level" in p_sets
    assert len(p_sets["foundational"]) >= 2
    assert len(p_sets["intermediate"]) >= 2
    assert len(p_sets["exam_level"]) >= 2

    # Check question progression prompts
    assert any("Conceptual Foundation" in q or "Baseline Diagnostic" in q for q in p_sets["foundational"])
    assert any("Procedural Application" in q or "Guided Practice" in q for q in p_sets["intermediate"])
    assert any("Exam Challenge" in q or "Timed Synthesis" in q for q in p_sets["exam_level"])

    # Video lesson concepts
    v_lessons = bt["video_lessons"]
    assert len(v_lessons) >= 2
    assert "concept" in v_lessons[0]
    assert "url" in v_lessons[0]
    assert "youtube.com" in v_lessons[0]["url"]

    # Actionable study plan
    assert "High Priority" in bt["study_action_plan"]


def test_recommend_learning_resources_extensibility():
    """Verify new subjects and topics can be registered dynamically without modifying core engine logic."""
    register_learning_resources(
        subject="Computer Networks",
        topic="TCP Congestion Control",
        resource_data={
            "video_url": "https://www.youtube.com/watch?v=tcp_demo",
            "video_title": "TCP AIMD & Congestion Window",
            "practice_problems": [
                "Compute slow start threshold after packet loss",
                "Graph throughput vs round trip time",
                "Analyze TCP Reno vs Vegas under high latency"
            ],
            "reading_ref": "Kurose & Ross Chapter 3: Transport Layer"
        }
    )

    result = recommend_learning_resources([
        {"subject": "Computer Networks", "topic": "TCP Congestion Control", "priority": "High"}
    ])

    assert len(result) == 1
    tcp_res = result[0]
    assert tcp_res["subject"] == "Computer Networks"
    assert tcp_res["topic"] == "TCP Congestion Control"
    assert tcp_res["has_curated_resources"] is True
    assert tcp_res["video_title"] == "TCP AIMD & Congestion Window"
    assert len(tcp_res["practice_question_sets"]["foundational"]) >= 2
    assert len(tcp_res["practice_question_sets"]["exam_level"]) >= 2
    assert "Kurose & Ross" in tcp_res["reading_ref"]


def test_recommend_learning_resources_unmapped_fallback():
    """Verify clean default fallback for unmapped subjects and topics."""
    result = recommend_learning_resources([
        {"subject": "Quantum Computing", "topic": "Qubit Superposition"}
    ])

    assert len(result) == 1
    qc_res = result[0]
    assert qc_res["subject"] == "Quantum Computing"
    assert qc_res["topic"] == "Qubit Superposition"
    assert qc_res["has_curated_resources"] is False
    assert "foundational" in qc_res["practice_question_sets"]
    assert "intermediate" in qc_res["practice_question_sets"]
    assert "exam_level" in qc_res["practice_question_sets"]
    assert len(qc_res["video_lessons"]) >= 2
    assert "youtube.com/results" in qc_res["video_url"]


def test_recommend_learning_resources_input_flexibility():
    """Verify support for string, list of strings, single dict, and subject inference."""
    # Single string topic
    res_str = recommend_learning_resources("Binary Trees")
    assert len(res_str) == 1
    assert res_str[0]["topic"] == "Binary Trees"
    assert res_str[0]["subject"] == "Data Structures"  # Inferred

    # List of strings
    res_list = recommend_learning_resources(["Binary Trees", "Sorting Algorithms"])
    assert len(res_list) == 2
    assert res_list[0]["subject"] == "Data Structures"
    assert res_list[1]["subject"] == "Algorithms"

    # Empty inputs
    assert recommend_learning_resources([]) == []
    assert recommend_learning_resources("") == []


def test_generate_daily_study_timetable_blocks():
    """Verify daily study timetable allocates blocks across weak topic deep dive, practice sets, and quick revision."""
    weak_topics = [
        {"subject": "Data Structures", "topic": "Binary Trees", "priority": "High"},
        {"subject": "Algorithms", "topic": "Dynamic Programming", "priority": "Medium"}
    ]

    timetable = generate_daily_study_timetable(weak_topics, study_hours_per_week=12.0, days_per_week=6)
    assert len(timetable) == 6
    assert timetable[0]["day"] == "Monday"
    assert timetable[-1]["day"] == "Saturday"

    # Daily hours = 12 / 6 = 2.0 hrs/day
    for day_plan in timetable:
        assert day_plan["allocated_hours"] == 2.0
        assert day_plan["total_hours"] == 2.0
        assert day_plan["topic"] in ["Binary Trees", "Dynamic Programming"]

        # Check 3 structured study blocks per day
        blocks = day_plan["study_blocks"]
        assert len(blocks) == 3
        assert blocks[0]["block_name"] == "Priority Weak Topic Deep Dive"
        assert blocks[1]["block_name"] == "Targeted Practice Set"
        assert blocks[2]["block_name"] == "Quick Revision & Active Recall"

        # Check duration and focus
        assert blocks[0]["allocated_hours"] == 1.0  # 50%
        assert blocks[1]["allocated_hours"] == 0.7  # 35%
        assert blocks[2]["allocated_hours"] == 0.3  # 15%
        assert blocks[0]["duration_minutes"] == 60
        assert blocks[1]["duration_minutes"] == 42
        assert blocks[2]["duration_minutes"] == 18


def test_generate_daily_study_timetable_realistic_limits():
    """Verify daily timetable caps hours to realistic limits and handles zero/empty budgets."""
    weak_topics = [{"subject": "Calculus", "topic": "Integration by Parts", "priority": "High"}]

    # Unrealistic high budget: 60 hrs across 5 days (12 hrs/day) -> capped at MAX_REALISTIC_DAILY_HOURS (5.0 hrs/day)
    excessive_plan = generate_daily_study_timetable(weak_topics, study_hours_per_week=60.0, days_per_week=5)
    assert len(excessive_plan) == 5
    for day_plan in excessive_plan:
        assert day_plan["allocated_hours"] <= 5.0
        assert day_plan["total_hours"] <= 5.0

    # Zero or invalid hours / days
    assert generate_daily_study_timetable(weak_topics, study_hours_per_week=0, days_per_week=6) == []
    assert generate_daily_study_timetable(weak_topics, study_hours_per_week=10, days_per_week=0) == []
    assert generate_daily_study_timetable([], study_hours_per_week=10, days_per_week=6) == []


def test_generate_weekly_targets_metrics():
    """Verify concrete weekly targets for score improvement, practice questions, and attendance threshold."""
    current_metrics = {
        "final_exam_score": 42.0,
        "attendance_pct": 66.0,
        "risk_level": "High Risk"
    }
    weak_topics = [
        {"subject": "Data Structures", "topic": "Binary Trees"},
        {"subject": "Algorithms", "topic": "Dynamic Programming"}
    ]

    targets = generate_weekly_targets(current_metrics, weak_topics, target_horizon_weeks=2)
    assert len(targets) == 2

    # Week 1
    w1 = targets[0]
    assert w1["week"] == 1
    assert w1["baseline_score_pct"] == 42.0
    assert w1["target_score_pct"] > 42.0
    assert w1["target_score_improvement"] == "+7.5%"
    assert w1["practice_questions_target"] == 15
    assert "foundational" in w1["practice_questions_breakdown"]
    assert w1["practice_questions_breakdown"]["foundational"] >= 7
    # Attendance threshold should challenge the student towards reversing deficit
    assert w1["attendance_threshold_pct"] >= 72.0
    assert len(w1["action_items"]) >= 3
    assert "goal" in w1
    assert "success_metric" in w1

    # Week 2
    w2 = targets[1]
    assert w2["week"] == 2
    assert w2["target_score_pct"] > w1["target_score_pct"]
    assert w2["target_score_improvement"] == "+15.0%"
    assert w2["practice_questions_target"] == 25
    assert w2["practice_questions_breakdown"]["intermediate"] >= 10
    assert w2["attendance_threshold_pct"] >= 78.0


def test_generate_weekly_targets_horizon_flexibility():
    """Verify default horizon (2 weeks) and customizable multi-week horizons."""
    metrics = {"final_exam_score": 65.0, "attendance_pct": 88.0}
    topics = ["SQL Joins"]

    # Default horizon = 2
    default_targets = generate_weekly_targets(metrics, topics)
    assert len(default_targets) == 2
    assert default_targets[0]["week"] == 1
    assert default_targets[1]["week"] == 2

    # 4 weeks horizon
    four_week_targets = generate_weekly_targets(metrics, topics, target_horizon_weeks=4)
    assert len(four_week_targets) == 4
    assert four_week_targets[-1]["week"] == 4


def test_compare_progress_after_recommendations_improving():
    """Verify trajectory classification and delta computations for an improving student."""
    baseline = {
        "student_id": "STU2001",
        "name": "Ananya Roy",
        "final_exam_score": 45.0,
        "attendance_pct": 68.0,
        "predicted_marks": 48.0,
        "risk_tier": "High Risk",
        "weak_topic_scores": {
            "Binary Trees": 40.0,
            "Dynamic Programming": 45.0
        }
    }
    follow_up = {
        "student_id": "STU2001",
        "name": "Ananya Roy",
        "final_exam_score": 58.0,
        "attendance_pct": 78.0,
        "predicted_marks": 62.0,
        "risk_tier": "Medium Risk",
        "weak_topic_scores": {
            "Binary Trees": 60.0,
            "Dynamic Programming": 55.0
        }
    }

    progress = compare_progress_after_recommendations(baseline, follow_up)

    assert progress["student_id"] == "STU2001"
    assert progress["trajectory"] == "Improving"
    assert progress["is_improving"] is True
    assert progress["score_delta"] == 13.0
    assert progress["attendance_delta"] == 10.0
    assert progress["predicted_marks_delta"] == 14.0

    # Metrics comparison
    mc = progress["metrics_comparison"]
    assert mc["average_score"]["status"] == "Improved"
    assert mc["attendance_pct"]["status"] == "Improved"
    assert mc["predicted_marks"]["status"] == "Improved"
    assert mc["risk_tier"]["status"] == "Reduced"

    # Topic comparisons
    tc = progress["topic_comparisons"]
    assert len(tc) == 2
    bt = [t for t in tc if t["topic"] == "Binary Trees"][0]
    assert bt["delta"] == 20.0
    assert bt["status"] == "Improved"

    # Tailored summaries
    assert "Improving" in progress["executive_summary"]
    assert "Ananya" in progress["student_feedback"]
    assert "Positive trajectory confirmed" in progress["teacher_notes"]


def test_compare_progress_after_recommendations_needs_intervention():
    """Verify trajectory classification and alert signaling when student performance declines."""
    baseline = {
        "student_id": "STU2002",
        "name": "Rahul Verma",
        "final_exam_score": 62.0,
        "attendance_pct": 80.0,
        "risk_tier": "Medium Risk"
    }
    follow_up = {
        "student_id": "STU2002",
        "name": "Rahul Verma",
        "final_exam_score": 53.0,
        "attendance_pct": 68.0,
        "risk_tier": "High Risk"
    }

    progress = compare_progress_after_recommendations(baseline, follow_up)

    assert progress["trajectory"] == "Needs Intervention"
    assert progress["is_improving"] is False
    assert progress["score_delta"] == -9.0
    assert progress["attendance_delta"] == -12.0
    assert progress["metrics_comparison"]["risk_tier"]["status"] == "Escalated"
    assert "Needs Intervention" in progress["executive_summary"]
    assert "office hours" in progress["student_feedback"]
    assert "counseling" in progress["teacher_notes"]


def test_compare_progress_after_recommendations_steady():
    """Verify steady trajectory classification when metrics remain in stable band."""
    baseline = {
        "student_id": "STU2003",
        "name": "Meera Joshi",
        "final_exam_score": 72.0,
        "attendance_pct": 88.0,
        "risk_tier": "Low Risk"
    }
    follow_up = {
        "student_id": "STU2003",
        "name": "Meera Joshi",
        "final_exam_score": 73.0,
        "attendance_pct": 88.5,
        "risk_tier": "Low Risk"
    }

    progress = compare_progress_after_recommendations(baseline, follow_up)

    assert progress["trajectory"] == "Steady"
    assert progress["is_improving"] is False
    assert progress["score_delta"] == 1.0
    assert progress["attendance_delta"] == 0.5
    assert progress["metrics_comparison"]["risk_tier"]["status"] == "Unchanged"
    assert "Steady" in progress["executive_summary"]


def test_compare_progress_after_recommendations_with_series():
    """Verify compare_progress_after_recommendations functions cleanly with pandas Series."""
    import pandas as pd
    s1 = pd.Series({
        "student_id": "STU2004",
        "name": "Rohan Das",
        "final_exam_score": 50.0,
        "attendance_pct": 72.0,
        "risk_level": "Medium Risk",
        "weak_topic": "SQL Joins"
    })
    s2 = pd.Series({
        "student_id": "STU2004",
        "name": "Rohan Das",
        "final_exam_score": 60.0,
        "attendance_pct": 82.0,
        "risk_level": "Low Risk",
        "weak_topic": "SQL Joins"
    })

    progress = compare_progress_after_recommendations(s1, s2)
    assert progress["trajectory"] == "Improving"
    assert progress["score_delta"] == 10.0
    assert progress["attendance_delta"] == 10.0
    assert len(progress["topic_comparisons"]) >= 1


def test_build_recommendation_plan_normal_student():
    """Verify end-to-end plan generation for a normal student with standard academic metrics."""
    student_record = {
        "student_id": "STU3001",
        "name": "Priya Sen",
        "subject": "Algorithms",
        "weak_topic": "Sorting Algorithms",
        "final_exam_score": 72.0,
        "attendance_pct": 88.0,
        "study_hours_per_week": 12.0
    }

    plan = build_recommendation_plan(student_record=student_record, target_horizon_weeks=2)

    assert plan["student_id"] == "STU3001"
    assert plan["full_name"] == "Priya Sen"
    assert plan["subject"] == "Algorithms"
    assert plan["priority_level"] == "Low"

    # Weak topics
    assert len(plan["weak_topics"]) >= 1
    assert plan["diagnosed_weakness"]["topic"] == "Sorting Algorithms"

    # Learning resources (tiered practice & video lessons)
    assert len(plan["learning_resources"]) >= 1
    res = plan["learning_resources"][0]
    assert "foundational" in res["practice_question_sets"]
    assert "intermediate" in res["practice_question_sets"]
    assert "exam_level" in res["practice_question_sets"]
    assert len(res["video_lessons"]) >= 2

    # Daily study timetable
    timetable = plan["daily_study_timetable"]
    assert len(timetable) == 6
    assert timetable[0]["day"] == "Monday"
    assert len(timetable[0]["study_blocks"]) == 3

    # Weekly improvement targets
    targets = plan["weekly_targets"]
    assert len(targets) == 2
    assert targets[0]["week"] == 1
    assert targets[0]["target_score_pct"] > 72.0
    assert targets[0]["practice_questions_target"] == 15

    # Progress comparison should be None when no previous summary is given
    assert plan["progress_comparison"] is None

    # Audience summaries
    assert "Priya Sen" in plan["executive_summary"]
    assert len(plan["student_action_plan"]) > 0
    assert len(plan["teacher_recommendations"]) > 0


def test_build_recommendation_plan_high_risk_low_attendance():
    """Verify priority escalation, recovery targets, and intensive study blocks for high-risk edge cases."""
    high_risk_record = {
        "student_id": "STU3002",
        "name": "Vikram Malhotra",
        "subject": "Data Structures",
        "weak_topic": "Binary Trees",
        "final_exam_score": 41.0,
        "attendance_pct": 62.0,  # Critical attendance deficit (<70%)
        "predicted_marks": 38.0,
        "risk_level": "High Risk",
        "study_hours_per_week": 14.0
    }

    plan = build_recommendation_plan(student_record=high_risk_record, target_horizon_weeks=3)

    assert plan["student_id"] == "STU3002"
    assert plan["priority_level"] == "High"
    assert plan["diagnosed_weakness"]["priority"] == "High"

    # Verify action plan highlights critical remediation
    assert "High Priority" in plan["executive_summary"]
    assert "foundational" in plan["student_action_plan"].lower()
    assert "High-priority intervention" in plan["teacher_recommendations"]

    # Timetable focuses on conceptual remediation
    for day_block in plan["daily_study_timetable"]:
        assert day_block["priority"] == "High"
        assert day_block["study_blocks"][0]["allocated_hours"] > 0

    # Targets enforce attendance deficit recovery (>=74% week 1, >=80% week 2)
    assert plan["weekly_targets"][0]["attendance_threshold_pct"] >= 68.0
    assert plan["weekly_targets"][1]["attendance_threshold_pct"] >= 74.0
    assert plan["weekly_targets"][0]["target_score_improvement"] == "+7.5%"


def test_build_recommendation_plan_empty_minimal_inputs():
    """Verify robust, graceful execution when passed empty or minimal student inputs."""
    # Completely empty dictionary
    empty_plan = build_recommendation_plan({})
    assert empty_plan["student_id"] == "N/A"
    assert empty_plan["full_name"] == "Student"
    assert empty_plan["subject"] == "General Coursework"
    assert empty_plan["diagnosed_weakness"]["topic"] == "Core Fundamentals & Problem Solving"
    assert len(empty_plan["daily_study_timetable"]) == 6
    assert len(empty_plan["weekly_targets"]) == 2
    assert empty_plan["progress_comparison"] is None

    # None passed
    none_plan = build_recommendation_plan(None)
    assert none_plan["student_id"] == "N/A"
    assert len(none_plan["weak_topics"]) >= 1

    # Minimal input with only student_id
    min_plan = build_recommendation_plan({"student_id": "STU9999"})
    assert min_plan["student_id"] == "STU9999"
    assert min_plan["full_name"] == "Student"


def test_build_recommendation_plan_with_progress_comparison():
    """Verify integrated progress comparison when previous baseline telemetry is supplied."""
    baseline = {
        "student_id": "STU3003",
        "name": "Arjun Kapoor",
        "final_exam_score": 44.0,
        "attendance_pct": 65.0,
        "risk_tier": "High Risk",
        "weak_topic": "Integration by Parts"
    }
    follow_up = {
        "student_id": "STU3003",
        "name": "Arjun Kapoor",
        "subject": "Calculus",
        "final_exam_score": 58.0,
        "attendance_pct": 78.0,
        "risk_level": "Medium Risk",
        "weak_topic": "Integration by Parts"
    }

    plan = build_recommendation_plan(
        student_record=follow_up,
        previous_summary=baseline,
        target_horizon_weeks=2
    )

    # Progress comparison must be populated
    comp = plan["progress_comparison"]
    assert comp is not None
    assert comp["student_id"] == "STU3003"
    assert comp["trajectory"] == "Improving"
    assert comp["is_improving"] is True
    assert comp["score_delta"] == 14.0
    assert comp["attendance_delta"] == 13.0
    assert comp["metrics_comparison"]["risk_tier"]["status"] == "Reduced"
    assert "Improving" in comp["executive_summary"]
