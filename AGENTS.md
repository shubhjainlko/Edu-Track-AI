# Edu Track AI — Agent Guidelines & Workspace Rules
# Project: Student Management, Performance Analytics & Personalized Learning Recommendation System

## Project Overview
**Edu Track AI** is an intelligent student management, performance analytics, and personalized learning recommendation system built with Python and Streamlit. It serves as an early-warning decision-support tool for educators and students to diagnose academic challenges, forecast risk, and provide tailored, actionable intervention plans.

---

## Folder Structure & Artifact Conventions

- **`dataset/students.csv`**: Source academic and student performance dataset (profiles, continuous metrics, edge cases).
- **`dataset/generate_mock_data.py`**: Synthetic dataset generation utility with reproducible distributions.
- **`models/`**: Saved ML models and persistent artifacts:
  - `marks_model.pkl` / `marks_model.joblib`: Regression model predicting final exam marks.
  - `result_model.pkl` / `risk_model.joblib`: Classification model predicting pass/fail or multi-tier risk status (`Low Risk`, `Medium Risk`, `High Risk`).
  - Preprocessing scalers, encoders, and feature column lists.
- **`src/preprocessing.py`**: Data cleaning, validation, missing-value imputation, categorical encoding, feature scaling, and leakage-free dataset splitting.
- **`src/train_model.py`**: Model training loops, cross-validation, hyperparameter tuning, evaluation metrics calculation, and artifact serialization.
- **`src/prediction.py`**: Lightweight inference engine loading saved models for batch and single-student predictions (marks forecasting and risk scoring).
- **`src/recommendations.py`**: Personalized recommendation engine:
  - Topic weakness detection
  - Customized study timetables
  - Curated practice questions & video lecture suggestions
  - Weekly milestone targets
  - Progress tracking & intervention logging
- **`app.py`**: Interactive Streamlit application featuring role-based views (Teacher/Admin view and Student view), cohort analytics, interactive risk search, and recommendation cards.
- **`requirements.txt`**: Pinned, compatible project dependencies.
- **`README.md`**: Complete system documentation, phase statuses, and setup instructions.

---

## Engineering & Machine Learning Rules

1. **Strict Data Leakage Prevention**:
   - Never use post-outcome, end-of-term, or future-leaking columns (`final_exam_score`, post-intervention marks) as predictors when training early-warning risk models.
   - Transformers, encoders, and scalers must be fitted **strictly on the training split** (`fit_transform` on train, `transform` only on validation/test).

2. **Rigorous Student-Level Splitting**:
   - Group or split carefully so records from the same student do not leak across train and test sets (`train_test_split(..., stratify=y, random_state=42)` or `GroupKFold` by `student_id`).

3. **Balanced Evaluation Metrics**:
   - For classification and risk models, never rely on accuracy alone.
   - Prioritize **Recall (Sensitivity)** to minimize false negatives (avoiding missed at-risk students), and inspect **Precision, F1-Score, and Confusion Matrix** to mitigate alert fatigue.

4. **Human-in-the-Loop Decision Support**:
   - Treat model predictions and risk flags as assistive decision-support signals for educators and students—**never as punitive or final automated judgments**.
   - Pair every risk warning with explainable contributing factors and constructive learning interventions.

5. **Code Quality & Clean Architecture**:
   - Keep modules inside `src/` strictly decoupled from Streamlit (`app.py`).
   - Use clean, modular functions with strict type hints (`typing`) and comprehensive docstrings.
   - Implement clear error handling, deterministic random seeds (`random_state=42`), and robust cross-platform path handling using `os.path` or `pathlib.Path`.
