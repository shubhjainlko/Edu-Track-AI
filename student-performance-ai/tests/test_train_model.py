"""
test_train_model.py - Unit & Integration Tests for Edu Track AI Model Training & Preparation.

Validates:
1. prepare_datasets:
   - Data leakage prevention (dropping targets, future outcomes, and metadata)
   - GroupShuffleSplit vs. train_test_split fallback
   - Preprocessing with ColumnTransformer (imputation + scaling + one-hot encoding) fitted strictly on train
2. evaluate_risk_predictions:
   - Accuracy, weighted precision, recall, F1, confusion matrix, report
3. evaluate_marks_predictions:
   - RMSE, MAE, R^2
4. Model artifact persistence (save_model_artifacts / load_model_artifacts)
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

# Ensure student-performance-ai package is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.train_model import (
    prepare_datasets,
    train_marks_models,
    train_risk_models,
    train_student_clusters,
    run_training_pipeline,
    evaluate_risk_predictions,
    evaluate_marks_predictions,
    save_model_artifacts,
    load_model_artifacts
)






@pytest.fixture
def longitudinal_student_df() -> pd.DataFrame:
    """Fixture providing longitudinal student records (3 records per student across 4 students = 12 rows)."""
    student_ids = ["STU1001", "STU1002", "STU1003", "STU1004"]
    records = []
    subjects = ["Data Structures", "Algorithms", "Calculus"]

    for i, sid in enumerate(student_ids):
        for j, subj in enumerate(subjects):
            records.append({
                "student_id": sid,
                "name": f"Student {sid}",
                "department": "Computer Science" if i < 2 else "Data Science",
                "semester": 3 + j,
                "subject": subj,
                "attendance_pct": 50.0 + (i * 12.0) + (j * 2.0),
                "study_hours_per_week": 8.0 + (i * 3.0),
                "assignment_avg": 55.0 + (i * 10.0),
                "quiz_avg": 50.0 + (i * 10.0),
                "historical_score": 52.0 + (i * 10.0),
                "final_exam_score": 54.0 + (i * 11.0),
                "risk_label": "High Risk" if i == 0 else ("Medium Risk" if i == 1 else "Low Risk")
            })
    return pd.DataFrame(records)


def test_prepare_datasets_leakage_prevention(longitudinal_student_df: pd.DataFrame):
    """Verify that targets, post-outcome metrics, and metadata are excluded from X."""
    # 1. Classification task for risk_label
    bundle_cls = prepare_datasets(
        longitudinal_student_df,
        target_col="risk_label",
        task_type="classification",
        test_size=0.25
    )

    X_train_cls = bundle_cls["X_train"]
    X_test_cls = bundle_cls["X_test"]

    # Target and metadata must NOT be in feature columns
    for forbidden in ["risk_label", "final_exam_score", "student_id", "name", "email", "id"]:
        assert forbidden not in X_train_cls.columns
        assert forbidden not in X_test_cls.columns

    # 2. Regression task for final_exam_score
    bundle_reg = prepare_datasets(
        longitudinal_student_df,
        target_col="final_exam_score",
        task_type="regression",
        test_size=0.25
    )

    X_train_reg = bundle_reg["X_train"]
    for forbidden in ["final_exam_score", "risk_label", "student_id", "name"]:
        assert forbidden not in X_train_reg.columns


def test_prepare_datasets_group_shuffle_split(longitudinal_student_df: pd.DataFrame):
    """Verify that GroupShuffleSplit prevents the same student from appearing across train and test sets."""
    bundle = prepare_datasets(
        longitudinal_student_df,
        target_col="final_exam_score",
        task_type="regression",
        group_col="student_id",
        test_size=0.25,
        random_state=42
    )

    assert bundle["split_method"] == "GroupShuffleSplit"
    groups_train = set(bundle["groups_train"])
    groups_test = set(bundle["groups_test"])

    # Strict isolation: train and test student sets must be disjoint
    assert groups_train.isdisjoint(groups_test)
    assert len(groups_train) + len(groups_test) == 4


def test_prepare_datasets_single_record_fallback():
    """Verify clean fallback to train_test_split when each row is a unique student."""
    single_rec_df = pd.DataFrame({
        "student_id": [f"STU{i}" for i in range(1, 11)],
        "name": [f"Student {i}" for i in range(1, 11)],
        "department": ["Computer Science"] * 5 + ["Information Technology"] * 5,
        "attendance_pct": [60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 92.0, 95.0, 98.0],
        "assignment_avg": [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0],
        "quiz_avg": [48.0, 52.0, 58.0, 62.0, 68.0, 72.0, 78.0, 82.0, 88.0, 92.0],
        "final_exam_score": [52.0, 56.0, 61.0, 67.0, 71.0, 76.0, 82.0, 86.0, 91.0, 94.0],
        "risk_label": ["High Risk"] * 3 + ["Medium Risk"] * 4 + ["Low Risk"] * 3
    })

    bundle = prepare_datasets(
        single_rec_df,
        target_col="risk_label",
        task_type="classification",
        test_size=0.2,
        random_state=42
    )

    assert bundle["split_method"] == "train_test_split"
    assert len(bundle["X_train"]) + len(bundle["X_test"]) == 10


def test_prepare_datasets_column_transformer_fit(longitudinal_student_df: pd.DataFrame):
    """Verify that ColumnTransformer imputes, scales, encodes, and produces clean DataFrames with no NaNs."""
    bundle = prepare_datasets(
        longitudinal_student_df,
        target_col="final_exam_score",
        task_type="regression",
        test_size=0.25
    )

    X_train = bundle["X_train"]
    X_test = bundle["X_test"]
    preprocessor = bundle["preprocessor"]

    assert isinstance(X_train, pd.DataFrame)
    assert isinstance(X_test, pd.DataFrame)
    assert list(X_train.columns) == list(X_test.columns)
    assert X_train.isnull().sum().sum() == 0
    assert X_test.isnull().sum().sum() == 0

    # Ensure preprocessor has fitted transformers
    assert hasattr(preprocessor, "transformers_")


def test_evaluate_risk_predictions():
    """Test classification evaluation metrics calculation."""
    y_true = ["High Risk", "Medium Risk", "Low Risk", "High Risk"]
    y_pred = ["High Risk", "Medium Risk", "Low Risk", "High Risk"]
    metrics = evaluate_risk_predictions(y_true, y_pred)

    assert metrics["accuracy"] == 1.0
    assert metrics["recall_weighted"] == 1.0
    assert isinstance(metrics["confusion_matrix"], list)


def test_evaluate_marks_predictions():
    """Test regression evaluation metrics calculation."""
    y_true = [50.0, 70.0, 85.0, 90.0]
    y_pred = [52.0, 68.0, 84.0, 91.0]
    metrics = evaluate_marks_predictions(y_true, y_pred)

    assert metrics["rmse"] > 0.0
    assert metrics["mae"] == pytest.approx(1.5, abs=1e-2)
    assert metrics["r2_score"] > 0.95


def test_save_and_load_model_artifacts(tmp_path: Path, longitudinal_student_df: pd.DataFrame):
    """Test saving and loading trained model bundle with preprocessor and feature schema."""
    bundle = prepare_datasets(
        longitudinal_student_df,
        target_col="final_exam_score",
        task_type="regression",
        test_size=0.25
    )

    model = LinearRegression()
    model.fit(bundle["X_train"], bundle["y_train"])

    artifact_file = tmp_path / "test_marks_model.joblib"
    saved_path = save_model_artifacts(
        model=model,
        preprocessor=bundle["preprocessor"],
        feature_names=bundle["feature_names"],
        file_path=artifact_file
    )

    assert saved_path.exists()

    loaded_bundle = load_model_artifacts(saved_path)
    assert "model" in loaded_bundle
    assert "preprocessor" in loaded_bundle
    assert "feature_names" in loaded_bundle
    assert loaded_bundle["feature_names"] == bundle["feature_names"]

    # Verify loaded model can predict on test split
    preds = loaded_bundle["model"].predict(bundle["X_test"])
    assert len(preds) == len(bundle["X_test"])


def test_train_marks_models_pipeline(tmp_path: Path, longitudinal_student_df: pd.DataFrame):
    """Test train_marks_models pipeline comparing LinearRegression vs. RandomForestRegressor."""
    result = train_marks_models(
        longitudinal_student_df,
        target_col="final_exam_score",
        test_size=0.25,
        save_artifact=True,
        models_dir=tmp_path
    )

    # 1. Comparison DataFrame validation
    comp_df = result["comparison_df"]
    assert isinstance(comp_df, pd.DataFrame)
    assert len(comp_df) == 2
    assert set(comp_df["model_name"]) == {"LinearRegression", "RandomForestRegressor"}
    for metric_col in ["mae", "rmse", "r2_score"]:
        assert metric_col in comp_df.columns

    # 2. Selected best model validation
    assert result["best_model_name"] in ["RandomForestRegressor", "LinearRegression"]
    assert result["best_pipeline"] is not None
    assert "r2_score" in result["best_metrics"]

    # 3. Artifact serialization validation
    joblib_file = tmp_path / "marks_model.joblib"
    pkl_file = tmp_path / "marks_model.pkl"
    assert joblib_file.exists()
    assert pkl_file.exists()

    # 4. Pipeline inference on raw data
    loaded_artifact = load_model_artifacts(joblib_file)
    pipeline = loaded_artifact["pipeline"]
    raw_test_data = result["datasets"]["X_test_raw"]
    predictions = pipeline.predict(raw_test_data)
    assert len(predictions) == len(raw_test_data)
    assert np.isfinite(predictions).all()


def test_train_marks_models_on_real_dataset(tmp_path: Path):
    """Integration test training marks models on dataset/students.csv."""
    csv_file = _pkg_root / "dataset" / "students.csv"
    if not csv_file.exists():
        pytest.skip("dataset/students.csv not found.")

    df_real = pd.read_csv(csv_file)
    result = train_marks_models(
        df_real,
        target_col="final_exam_score",
        test_size=0.2,
        save_artifact=True,
        models_dir=tmp_path
    )

    assert result["best_model_name"] == "RandomForestRegressor"
    # RandomForest should exceed 0.85 R^2 on mock student dataset
    assert result["best_metrics"]["r2_score"] > 0.85
    assert result["best_metrics"]["mae"] < 8.0


def test_train_risk_models_pipeline(tmp_path: Path, longitudinal_student_df: pd.DataFrame):
    """Test train_risk_models pipeline comparing LogisticRegression vs. RandomForestClassifier."""
    result = train_risk_models(
        longitudinal_student_df,
        target_col="risk_label",
        test_size=0.25,
        save_artifact=True,
        models_dir=tmp_path
    )

    # 1. Comparison DataFrame validation
    comp_df = result["comparison_df"]
    assert isinstance(comp_df, pd.DataFrame)
    assert len(comp_df) == 2
    assert set(comp_df["model_name"]) == {"LogisticRegression", "RandomForestClassifier"}
    for metric_col in ["accuracy", "recall_weighted", "f1_weighted", "high_risk_recall", "missed_high_risk"]:
        assert metric_col in comp_df.columns

    # 2. Selected best model & diagnostics validation
    assert result["best_model_name"] in ["RandomForestClassifier", "LogisticRegression"]
    assert result["best_pipeline"] is not None
    assert "high_risk_diagnostics" in result
    assert "high_risk_recall" in result["high_risk_diagnostics"]

    # 3. Artifact serialization validation
    joblib_file = tmp_path / "result_model.joblib"
    pkl_file = tmp_path / "result_model.pkl"
    alias_file = tmp_path / "risk_model.joblib"
    assert joblib_file.exists()
    assert pkl_file.exists()
    assert alias_file.exists()

    # 4. Pipeline inference on raw data
    loaded_artifact = load_model_artifacts(joblib_file)
    pipeline = loaded_artifact["pipeline"]
    raw_test_data = result["datasets"]["X_test_raw"]
    predictions = pipeline.predict(raw_test_data)
    assert len(predictions) == len(raw_test_data)
    for p in predictions:
        assert p in ["Low Risk", "Medium Risk", "High Risk"]


def test_train_risk_models_on_real_dataset(tmp_path: Path):
    """Integration test training risk models on dataset/students.csv."""
    csv_file = _pkg_root / "dataset" / "students.csv"
    if not csv_file.exists():
        pytest.skip("dataset/students.csv not found.")

    df_real = pd.read_csv(csv_file)
    result = train_risk_models(
        df_real,
        target_col="risk_label",
        test_size=0.2,
        save_artifact=True,
        models_dir=tmp_path
    )

    assert result["best_model_name"] == "RandomForestClassifier"
    assert result["best_metrics"]["accuracy"] >= 0.85
    assert result["best_metrics"]["recall_weighted"] >= 0.85
    assert result["best_metrics"]["high_risk_recall"] >= 0.70
    assert result["high_risk_diagnostics"]["missed_high_risk"] <= 4


def test_train_student_clusters_pipeline(tmp_path: Path, longitudinal_student_df: pd.DataFrame):
    """Test train_student_clusters pipeline, profiling, silhouette score, and artifact saving."""
    result = train_student_clusters(
        longitudinal_student_df,
        n_clusters=3,
        random_state=42,
        save_artifact=True,
        models_dir=tmp_path
    )

    # 1. Output structure validation
    assert result["model"] is not None
    assert result["pipeline"] is not None
    assert len(result["cluster_labels"]) == len(longitudinal_student_df)

    # 2. Profiles validation
    prof_df = result["cluster_profiles"]
    assert isinstance(prof_df, pd.DataFrame)
    assert len(prof_df) == 3
    assert "student_count" in prof_df.columns
    assert "cohort_percentage" in prof_df.columns
    assert prof_df["student_count"].sum() == len(longitudinal_student_df)

    # 3. Silhouette score validation
    assert result["silhouette_score"] is not None
    assert -1.0 <= result["silhouette_score"] <= 1.0

    # 4. Artifact persistence validation
    joblib_file = tmp_path / "cluster_model.joblib"
    pkl_file = tmp_path / "cluster_model.pkl"
    assert joblib_file.exists()
    assert pkl_file.exists()

    # 5. Pipeline prediction on raw features
    loaded_bundle = load_model_artifacts(joblib_file)
    pipeline = loaded_bundle["pipeline"]
    preds = pipeline.predict(longitudinal_student_df[result["feature_cols"]])
    assert len(preds) == len(longitudinal_student_df)
    for p in preds:
        assert p in [0, 1, 2]


def test_train_student_clusters_on_real_dataset(tmp_path: Path):
    """Integration test training KMeans student clusters on dataset/students.csv."""
    csv_file = _pkg_root / "dataset" / "students.csv"
    if not csv_file.exists():
        pytest.skip("dataset/students.csv not found.")

    df_real = pd.read_csv(csv_file)
    result = train_student_clusters(
        df_real,
        n_clusters=3,
        random_state=42,
        save_artifact=True,
        models_dir=tmp_path
    )

    prof_df = result["cluster_profiles"]
    assert len(prof_df) == 3
    assert prof_df["student_count"].sum() == len(df_real)
    # The distinct archetypes in mock data yield silhouette score > 0.45
    assert result["silhouette_score"] > 0.45


def test_run_training_pipeline_full_workflow_in_tmp_dir(tmp_path: Path):
    """
    Test end-to-end run_training_pipeline in a temporary directory:
    - Regression metrics validation
    - Classification recall and confusion matrix validation
    - K-Means cluster assignments and profiles validation
    - Verification of all 7 artifact files saved to tmp_path
    - Raw inference verification with loaded artifacts
    """
    csv_file = _pkg_root / "dataset" / "students.csv"
    if not csv_file.exists():
        pytest.skip("dataset/students.csv not found.")

    pipeline_output = run_training_pipeline(
        csv_path=csv_file,
        models_dir=tmp_path,
        random_state=42
    )

    # 1. Regression validation
    marks_res = pipeline_output["marks_result"]
    assert marks_res["best_model_name"] in ["RandomForestRegressor", "LinearRegression"]
    assert marks_res["best_metrics"]["r2_score"] >= 0.80
    assert marks_res["best_metrics"]["rmse"] <= 10.0
    assert marks_res["best_metrics"]["mae"] <= 8.0

    # 2. Classification validation (recall & confusion matrix)
    risk_res = pipeline_output["risk_result"]
    assert risk_res["best_model_name"] in ["RandomForestClassifier", "LogisticRegression"]
    assert risk_res["best_metrics"]["accuracy"] >= 0.85
    assert risk_res["best_metrics"]["recall_weighted"] >= 0.85
    assert risk_res["best_metrics"]["high_risk_recall"] >= 0.70
    assert len(risk_res["best_metrics"]["confusion_matrix"]) == 3

    # 3. K-Means cluster assignments validation
    cluster_res = pipeline_output["cluster_result"]
    assert len(cluster_res["cluster_labels"]) == 250
    assert len(cluster_res["cluster_profiles"]) == 3
    assert cluster_res["silhouette_score"] is not None
    assert cluster_res["silhouette_score"] > 0.45

    # 4. Artifact existence in tmp_path
    expected_artifacts = [
        "marks_model.joblib",
        "marks_model.pkl",
        "result_model.joblib",
        "result_model.pkl",
        "risk_model.joblib",
        "cluster_model.joblib",
        "cluster_model.pkl"
    ]
    for artifact_name in expected_artifacts:
        art_path = tmp_path / artifact_name
        assert art_path.exists(), f"Artifact {artifact_name} was not created in tmp_path"
        assert art_path.stat().st_size > 0

    # 5. Raw inference verification using loaded artifacts
    df_raw = pd.read_csv(csv_file)
    from src.preprocessing import clean_academic_data, engineer_features
    df_proc = engineer_features(clean_academic_data(df_raw))

    loaded_marks = load_model_artifacts(tmp_path / "marks_model.joblib")
    sample_preds_marks = loaded_marks["pipeline"].predict(df_proc.head(5))
    assert len(sample_preds_marks) == 5
    assert np.isfinite(sample_preds_marks).all()

    loaded_risk = load_model_artifacts(tmp_path / "result_model.joblib")
    sample_preds_risk = loaded_risk["pipeline"].predict(df_proc.head(5))
    assert len(sample_preds_risk) == 5
    for r in sample_preds_risk:
        assert r in ["Low Risk", "Medium Risk", "High Risk"]

    loaded_cluster = load_model_artifacts(tmp_path / "cluster_model.joblib")
    sample_preds_cluster = loaded_cluster["pipeline"].predict(df_proc[loaded_cluster["feature_cols"]].head(5))
    assert len(sample_preds_cluster) == 5
    for c in sample_preds_cluster:
        assert c in [0, 1, 2]





