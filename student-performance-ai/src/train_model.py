"""
train_model.py - Model Training & Evaluation Engine for Edu Track AI.

Responsible for:
1. Leakage-safe dataset preparation and splitting (prepare_datasets)
2. Rigorous student-level grouped splitting (GroupShuffleSplit) with train_test_split fallback
3. Pipeline-safe ColumnTransformer fitting strictly on training partitions
4. Model performance evaluation for classification (risk tiers) and regression (marks forecasting)
5. Model artifact serialization and persistence into models/
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Union, Optional, List, Tuple
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    silhouette_score
)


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

try:
    from src.preprocessing import clean_academic_data, engineer_features
except ImportError:
    from preprocessing import clean_academic_data, engineer_features


DEFAULT_MODELS_DIR = _project_root / "models"


def prepare_datasets(
    df: pd.DataFrame,
    target_col: str,
    task_type: str = "regression",
    group_col: Optional[str] = "student_id",
    test_size: float = 0.2,
    random_state: int = 42,
    apply_feature_engineering: bool = True
) -> Dict[str, Any]:
    """
    Prepare leakage-safe training and testing datasets for machine learning.

    Enforces AGENTS.md Engineering Rules:
    1. Strict Data Leakage Prevention:
       - Drops non-predictive identifiers ('student_id', 'name', 'email', 'id', timestamps)
       - Enforces Target Independence: Excludes all future/post-outcome metrics ('final_exam_score', 'risk_label')
         from feature set X, regardless of which target is selected.
    2. Rigorous Student-Level Splitting:
       - Uses GroupShuffleSplit when group_col exists and contains multiple records per student,
         ensuring the same student never appears across both train and test splits.
       - Falls back cleanly to train_test_split (with optional stratification for classification) when single-record.
    3. Strict Preprocessing Fit:
       - Builds a ColumnTransformer (imputation + scaling for numerics, imputation + one-hot encoding for categoricals).
       - Fits strictly on training split (X_train) and transforms X_test to prevent distribution leakage.

    Args:
        df: Input DataFrame containing student academic records.
        target_col: Target column name ('final_exam_score' for regression, 'risk_label' for classification).
        task_type: 'regression' or 'classification'.
        group_col: Column for grouping partitions (default: 'student_id').
        test_size: Proportion of dataset allocated to test split (default: 0.2).
        random_state: Deterministic random seed (default: 42).
        apply_feature_engineering: If True and pre-exam features are missing, generates them.

    Returns:
        Dict[str, Any]: Structured dictionary with:
            - 'X_train': Transformed feature DataFrame for training
            - 'X_test': Transformed feature DataFrame for testing
            - 'y_train': Target Series for training
            - 'y_test': Target Series for testing
            - 'X_train_raw': Raw unscaled features before transformation
            - 'X_test_raw': Raw unscaled features before transformation
            - 'preprocessor': Fitted ColumnTransformer instance
            - 'feature_names': List of transformed feature names
            - 'target_col': Target column name
            - 'task_type': Task type ('regression' or 'classification')
            - 'split_method': 'GroupShuffleSplit' or 'train_test_split'
            - 'groups_train': Group labels for X_train (if group_col exists)
            - 'groups_test': Group labels for X_test (if group_col exists)
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame cannot be None or empty.")

    # 1. Feature Engineering (if raw data provided)
    df_work = df.copy()
    if apply_feature_engineering and "attendance_pct" in df_work.columns:
        if "attendance_score_ratio" not in df_work.columns:
            df_work = clean_academic_data(df_work)
            df_work = engineer_features(df_work)

    if target_col not in df_work.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    # 2. Extract Target Variable y
    y = df_work[target_col].copy()

    # 3. Strict Data Leakage Prevention (Drop target, post-outcome, and identifier columns)
    metadata_cols = ["student_id", "name", "full_name", "email", "id", "created_at", "updated_at"]
    post_outcome_cols = ["final_exam_score", "risk_label", target_col]

    cols_to_drop = set(metadata_cols + post_outcome_cols)
    feature_cols = [c for c in df_work.columns if c not in cols_to_drop]

    if not feature_cols:
        raise ValueError("No predictive features remaining after dropping metadata and outcome targets.")

    X = df_work[feature_cols].copy()

    # 4. Group-Based vs. Stratified Splitting
    split_method = "train_test_split"
    groups = df_work[group_col] if (group_col and group_col in df_work.columns) else None
    is_multi_record = (groups is not None and groups.nunique() < len(df_work))

    if is_multi_record:
        # Use GroupShuffleSplit so records from the same student never cross partitions
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        split_method = "GroupShuffleSplit"
    else:
        # Fallback to train_test_split
        stratify_y = None
        if task_type.lower() == "classification":
            class_counts = y.value_counts()
            n_samples = len(X)
            n_test = max(1, int(round(n_samples * test_size))) if isinstance(test_size, float) else test_size
            n_train = n_samples - n_test
            n_classes = len(class_counts)
            # Stratification requires at least 2 samples per class, and n_test >= n_classes, n_train >= n_classes
            if (class_counts >= 2).all() and n_classes > 1 and n_test >= n_classes and n_train >= n_classes:
                stratify_y = y

        all_indices = np.arange(len(X))
        train_idx, test_idx = train_test_split(
            all_indices,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_y
        )
        split_method = "train_test_split"

    X_train_raw = X.iloc[train_idx].reset_index(drop=True)
    X_test_raw = X.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    groups_train = groups.iloc[train_idx].reset_index(drop=True) if groups is not None else None
    groups_test = groups.iloc[test_idx].reset_index(drop=True) if groups is not None else None

    # 5. Build ColumnTransformer (Fitted strictly on X_train_raw)
    numeric_cols = list(X_train_raw.select_dtypes(include=[np.number]).columns)
    categorical_cols = list(X_train_raw.select_dtypes(include=["object", "category"]).columns)

    transformers = []
    if numeric_cols:
        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", num_pipeline, numeric_cols))

    if categorical_cols:
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        transformers.append(("cat", cat_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False
    )
    preprocessor.set_output(transform="pandas")

    # Fit transformer strictly on training data
    X_train = preprocessor.fit_transform(X_train_raw).reset_index(drop=True)
    X_test = preprocessor.transform(X_test_raw).reset_index(drop=True)
    clean_feature_names = preprocessor.get_feature_names_out().tolist()

    logger.info(
        f"Datasets prepared for '{target_col}' ({task_type}): "
        f"Train shape={X_train.shape}, Test shape={X_test.shape}, "
        f"Split Method={split_method}, Features={len(clean_feature_names)}"
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "preprocessor": preprocessor,
        "feature_names": clean_feature_names,
        "target_col": target_col,
        "task_type": task_type,
        "split_method": split_method,
        "groups_train": groups_train,
        "groups_test": groups_test
    }


def evaluate_risk_predictions(y_true, y_pred) -> Dict[str, Any]:
    """
    Evaluate multi-tier academic risk classification predictions.

    Computes balanced evaluation metrics:
    - Overall Accuracy
    - Weighted & Macro Precision, Recall, and F1-Score
    - High-Risk specific sensitivity diagnostics (recall rate and count of missed at-risk students)
    - Confusion Matrix (as serializable 2D list)
    - Full Classification Report string

    Args:
        y_true: True ground-truth labels (e.g., 'Low Risk', 'Medium Risk', 'High Risk').
        y_pred: Predicted class labels.

    Returns:
        Dict[str, Any]: Dictionary containing rounded summary metrics, confusion matrix, and report.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    acc = round(float(accuracy_score(y_true_arr, y_pred_arr)), 4)
    prec_w = round(float(precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)), 4)
    rec_w = round(float(recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)), 4)
    f1_w = round(float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)), 4)

    prec_m = round(float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4)
    rec_m = round(float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4)
    f1_m = round(float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4)

    cm = confusion_matrix(y_true_arr, y_pred_arr).tolist()
    rep = classification_report(y_true_arr, y_pred_arr, zero_division=0)

    # High-Risk sensitivity diagnostics (minimizing false negatives / missed at-risk students)
    is_high_risk = (y_true_arr == "High Risk")
    total_high_risk = int(is_high_risk.sum())
    correct_high_risk = int(((y_pred_arr == "High Risk") & is_high_risk).sum())
    missed_high_risk = total_high_risk - correct_high_risk
    high_risk_recall = round(float(correct_high_risk / total_high_risk), 4) if total_high_risk > 0 else 0.0

    return {
        "accuracy": acc,
        "precision_weighted": prec_w,
        "recall_weighted": rec_w,
        "f1_weighted": f1_w,
        "precision_macro": prec_m,
        "recall_macro": rec_m,
        "f1_macro": f1_m,
        "high_risk_recall": high_risk_recall,
        "missed_high_risk": missed_high_risk,
        "total_high_risk": total_high_risk,
        "confusion_matrix": cm,
        "report": rep,
    }



def evaluate_marks_predictions(y_true, y_pred) -> Dict[str, Any]:
    """
    Evaluate continuous marks/exam score regression predictions.

    Computes:
    - Root Mean Squared Error (RMSE)
    - Mean Absolute Error (MAE)
    - Coefficient of Determination (R^2 Score)

    Args:
        y_true: Ground-truth continuous marks.
        y_pred: Predicted marks.

    Returns:
        Dict[str, Any]: Dictionary containing rounded regression metrics.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    return {
        "rmse": round(float(np.sqrt(mse)), 4),
        "mae": round(mae, 4),
        "r2_score": round(r2, 4)
    }


def train_marks_models(
    df: pd.DataFrame,
    target_col: str = "final_exam_score",
    test_size: float = 0.2,
    random_state: int = 42,
    save_artifact: bool = True,
    models_dir: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Train and evaluate regression models predicting student final exam marks.

    Process:
    1. Prepares leakage-safe datasets via prepare_datasets() with ColumnTransformer
       and student-level GroupShuffleSplit / train_test_split.
    2. Trains a baseline LinearRegression pipeline and an ensemble RandomForestRegressor pipeline.
    3. Evaluates both models on the unseen test split using MAE, RMSE, and R^2 score.
    4. Selects the superior performing model (higher R^2 / lower RMSE).
    5. Saves the model artifact bundle to models/marks_model.joblib (and marks_model.pkl).

    Args:
        df: Input student DataFrame.
        target_col: Regression target column (default: 'final_exam_score').
        test_size: Proportion allocated to testing split (default: 0.2).
        random_state: Deterministic random seed (default: 42).
        save_artifact: Whether to persist the winning model to disk (default: True).
        models_dir: Directory path for artifact storage (default: models/).

    Returns:
        Dict[str, Any]: Structured dictionary with:
            - 'best_model_name': Name of winning model ('RandomForestRegressor' or 'LinearRegression')
            - 'best_model': Fitted estimator
            - 'best_pipeline': End-to-end callable Pipeline([('preprocessor', ...), ('regressor', ...)])
            - 'best_metrics': Evaluation metrics for best model (MAE, RMSE, R^2)
            - 'comparison_df': pd.DataFrame comparing performance of both regressors
            - 'comparison_summary': List of summary dicts
            - 'saved_path': Path to serialized artifact (if saved)
            - 'datasets': Dictionary returned from prepare_datasets()
    """
    logger.info(f"Initiating marks model training for target '{target_col}'...")

    # 1. Prepare Leakage-Safe Datasets
    bundle = prepare_datasets(
        df=df,
        target_col=target_col,
        task_type="regression",
        group_col="student_id",
        test_size=test_size,
        random_state=random_state
    )

    X_train = bundle["X_train"]
    X_test = bundle["X_test"]
    y_train = bundle["y_train"]
    y_test = bundle["y_test"]
    preprocessor = bundle["preprocessor"]
    feature_names = bundle["feature_names"]

    # 2. Train Models
    # Model A: Linear Regression Baseline
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_metrics = evaluate_marks_predictions(y_test, lr_preds)

    # Model B: Random Forest Regressor
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=4,
        random_state=random_state
    )
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_metrics = evaluate_marks_predictions(y_test, rf_preds)

    # 3. Compile Performance Comparison
    comparison_rows = [
        {"model_name": "LinearRegression", **lr_metrics},
        {"model_name": "RandomForestRegressor", **rf_metrics}
    ]
    comparison_df = pd.DataFrame(comparison_rows)

    logger.info(
        f"Evaluation Results:\n"
        f"  LinearRegression:       RMSE={lr_metrics['rmse']:.4f}, MAE={lr_metrics['mae']:.4f}, R2={lr_metrics['r2_score']:.4f}\n"
        f"  RandomForestRegressor:  RMSE={rf_metrics['rmse']:.4f}, MAE={rf_metrics['mae']:.4f}, R2={rf_metrics['r2_score']:.4f}"
    )

    # 4. Model Selection (Prioritize highest R^2 and lowest RMSE)
    if rf_metrics["r2_score"] >= lr_metrics["r2_score"]:
        best_name = "RandomForestRegressor"
        best_model = rf_model
        best_metrics = rf_metrics
    else:
        best_name = "LinearRegression"
        best_model = lr_model
        best_metrics = lr_metrics

    # Build end-to-end callable pipeline
    best_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", best_model)
    ])

    saved_path: Optional[Path] = None

    # 5. Model Serialization
    if save_artifact:
        target_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        joblib_path = target_dir / "marks_model.joblib"
        pkl_path = target_dir / "marks_model.pkl"

        artifact_payload = {
            "model": best_model,
            "pipeline": best_pipeline,
            "model_name": best_name,
            "preprocessor": preprocessor,
            "feature_names": feature_names,
            "metrics": best_metrics,
            "comparison": comparison_rows,
            "target_col": target_col,
            "task_type": "regression"
        }

        joblib.dump(artifact_payload, joblib_path)
        joblib.dump(artifact_payload, pkl_path)
        saved_path = joblib_path
        logger.info(f"Selected model '{best_name}' successfully saved to {joblib_path} and {pkl_path}")

    return {
        "best_model_name": best_name,
        "best_model": best_model,
        "best_pipeline": best_pipeline,
        "best_metrics": best_metrics,
        "comparison_df": comparison_df,
        "comparison_summary": comparison_rows,
        "saved_path": saved_path,
        "datasets": bundle
    }


def train_risk_models(
    df: pd.DataFrame,
    target_col: str = "risk_label",
    test_size: float = 0.2,
    random_state: int = 42,
    save_artifact: bool = True,
    models_dir: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Train and evaluate multi-tier risk classification models (Low Risk, Medium Risk, High Risk).

    Process:
    1. Prepares leakage-safe datasets via prepare_datasets() with ColumnTransformer
       and student-level GroupShuffleSplit / train_test_split.
    2. Trains a LogisticRegression pipeline (class_weight='balanced', max_iter=1000)
       and a RandomForestClassifier pipeline (class_weight='balanced').
    3. Evaluates both models on the test split:
       - Computes overall Accuracy, Weighted & Macro Precision, Recall, and F1-Score.
       - Generates full Confusion Matrix and Classification Report.
       - Explicitly diagnoses High-Risk sensitivity (High-Risk Recall and Missed High-Risk counts)
         to avoid alert fatigue and eliminate false-negative oversight of vulnerable students.
    4. Selects the superior performing model (prioritizing High-Risk Recall and F1-Score).
    5. Saves the risk model artifact to models/result_model.joblib and models/result_model.pkl
       (and models/risk_model.joblib alias).

    Args:
        df: Input student DataFrame.
        target_col: Target classification column (default: 'risk_label').
        test_size: Proportion allocated to testing split (default: 0.2).
        random_state: Deterministic random seed (default: 42).
        save_artifact: Whether to persist the winning model to disk (default: True).
        models_dir: Directory path for artifact storage (default: models/).

    Returns:
        Dict[str, Any]: Structured dictionary with:
            - 'best_model_name': Name of winning model ('RandomForestClassifier' or 'LogisticRegression')
            - 'best_model': Fitted estimator
            - 'best_pipeline': End-to-end callable Pipeline([('preprocessor', ...), ('classifier', ...)])
            - 'best_metrics': Evaluation metrics for best model
            - 'comparison_df': pd.DataFrame comparing performance of both classifiers
            - 'comparison_summary': List of summary dicts
            - 'high_risk_diagnostics': Sensitivity details on high-risk recall and missed cases
            - 'saved_path': Path to serialized artifact (if saved)
            - 'datasets': Dictionary returned from prepare_datasets()
    """
    logger.info(f"Initiating risk model training for target '{target_col}'...")

    # 1. Prepare Leakage-Safe Datasets
    bundle = prepare_datasets(
        df=df,
        target_col=target_col,
        task_type="classification",
        group_col="student_id",
        test_size=test_size,
        random_state=random_state
    )

    X_train = bundle["X_train"]
    X_test = bundle["X_test"]
    y_train = bundle["y_train"]
    y_test = bundle["y_test"]
    preprocessor = bundle["preprocessor"]
    feature_names = bundle["feature_names"]

    # 2. Train Models
    # Model A: Balanced Logistic Regression Baseline
    lr_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state
    )
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_metrics = evaluate_risk_predictions(y_test, lr_preds)

    # Model B: Balanced Random Forest Classifier
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=4,
        class_weight="balanced",
        random_state=random_state
    )
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_metrics = evaluate_risk_predictions(y_test, rf_preds)

    # 3. Compile Performance Comparison
    comparison_rows = [
        {
            "model_name": "LogisticRegression",
            "accuracy": lr_metrics["accuracy"],
            "precision_weighted": lr_metrics["precision_weighted"],
            "recall_weighted": lr_metrics["recall_weighted"],
            "f1_weighted": lr_metrics["f1_weighted"],
            "recall_macro": lr_metrics["recall_macro"],
            "f1_macro": lr_metrics["f1_macro"],
            "high_risk_recall": lr_metrics["high_risk_recall"],
            "missed_high_risk": lr_metrics["missed_high_risk"],
            "total_high_risk": lr_metrics["total_high_risk"]
        },
        {
            "model_name": "RandomForestClassifier",
            "accuracy": rf_metrics["accuracy"],
            "precision_weighted": rf_metrics["precision_weighted"],
            "recall_weighted": rf_metrics["recall_weighted"],
            "f1_weighted": rf_metrics["f1_weighted"],
            "recall_macro": rf_metrics["recall_macro"],
            "f1_macro": rf_metrics["f1_macro"],
            "high_risk_recall": rf_metrics["high_risk_recall"],
            "missed_high_risk": rf_metrics["missed_high_risk"],
            "total_high_risk": rf_metrics["total_high_risk"]
        }
    ]
    comparison_df = pd.DataFrame(comparison_rows)

    # Explicit logging highlighting recall & missed high-risk cases
    logger.info(
        f"Risk Model Evaluation (Human-in-the-Loop Assistive Diagnostics):\n"
        f"  LogisticRegression:\n"
        f"    Accuracy: {lr_metrics['accuracy']:.4f} | Weighted Recall: {lr_metrics['recall_weighted']:.4f} | Weighted F1: {lr_metrics['f1_weighted']:.4f}\n"
        f"    [Sensitivity Alert] High-Risk Recall: {lr_metrics['high_risk_recall']:.4f} | Missed High-Risk Cases: {lr_metrics['missed_high_risk']}/{lr_metrics['total_high_risk']}\n"
        f"  RandomForestClassifier:\n"
        f"    Accuracy: {rf_metrics['accuracy']:.4f} | Weighted Recall: {rf_metrics['recall_weighted']:.4f} | Weighted F1: {rf_metrics['f1_weighted']:.4f}\n"
        f"    [Sensitivity Alert] High-Risk Recall: {rf_metrics['high_risk_recall']:.4f} | Missed High-Risk Cases: {rf_metrics['missed_high_risk']}/{rf_metrics['total_high_risk']}"
    )

    # 4. Model Selection (Prioritizing High-Risk Recall to minimize false negatives, then F1-score)
    if rf_metrics["high_risk_recall"] > lr_metrics["high_risk_recall"]:
        best_name = "RandomForestClassifier"
        best_model = rf_model
        best_metrics = rf_metrics
    elif lr_metrics["high_risk_recall"] > rf_metrics["high_risk_recall"]:
        best_name = "LogisticRegression"
        best_model = lr_model
        best_metrics = lr_metrics
    else:
        # Tie-breaker on weighted F1
        if rf_metrics["f1_weighted"] >= lr_metrics["f1_weighted"]:
            best_name = "RandomForestClassifier"
            best_model = rf_model
            best_metrics = rf_metrics
        else:
            best_name = "LogisticRegression"
            best_model = lr_model
            best_metrics = lr_metrics

    # Build end-to-end callable pipeline
    best_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", best_model)
    ])

    saved_path: Optional[Path] = None

    # 5. Model Serialization
    if save_artifact:
        target_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        joblib_path = target_dir / "result_model.joblib"
        pkl_path = target_dir / "result_model.pkl"
        alias_path = target_dir / "risk_model.joblib"

        artifact_payload = {
            "model": best_model,
            "pipeline": best_pipeline,
            "model_name": best_name,
            "preprocessor": preprocessor,
            "feature_names": feature_names,
            "classes": best_model.classes_.tolist(),
            "metrics": best_metrics,
            "comparison": comparison_rows,
            "target_col": target_col,
            "task_type": "classification"
        }

        joblib.dump(artifact_payload, joblib_path)
        joblib.dump(artifact_payload, pkl_path)
        joblib.dump(artifact_payload, alias_path)
        saved_path = joblib_path
        logger.info(f"Selected model '{best_name}' successfully saved to {joblib_path}, {pkl_path}, and {alias_path}")

    return {
        "best_model_name": best_name,
        "best_model": best_model,
        "best_pipeline": best_pipeline,
        "best_metrics": best_metrics,
        "comparison_df": comparison_df,
        "comparison_summary": comparison_rows,
        "high_risk_diagnostics": {
            "high_risk_recall": best_metrics["high_risk_recall"],
            "missed_high_risk": best_metrics["missed_high_risk"],
            "total_high_risk": best_metrics["total_high_risk"]
        },
        "saved_path": saved_path,
        "datasets": bundle
    }


def train_student_clusters(
    df: pd.DataFrame,
    n_clusters: int = 3,
    feature_cols: Optional[List[str]] = None,
    random_state: int = 42,
    save_artifact: bool = True,
    models_dir: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Perform unsupervised clustering (K-Means) to identify latent student behavioral archetypes.

    Process:
    1. Selects numeric engagement and academic metrics (attendance, study hours, coursework, marks).
    2. Imputes missing continuous values with median and scales via StandardScaler.
    3. Fits KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).
    4. Computes cluster profiles (mean feature values and student volume/percentage per cluster).
    5. Computes silhouette score when valid (assessing cluster separation quality).
    6. Saves the clustering pipeline to models/cluster_model.joblib and models/cluster_model.pkl.

    Args:
        df: Input student DataFrame.
        n_clusters: Number of latent clusters / archetypes to identify (default: 3).
        feature_cols: Specific numeric features to cluster on (default: auto-detected academic/engagement columns).
        random_state: Deterministic random seed (default: 42).
        save_artifact: Whether to serialize the cluster model artifact (default: True).
        models_dir: Target directory for model persistence (default: models/).

    Returns:
        Dict[str, Any]: Structured dictionary with:
            - 'model': Fitted KMeans estimator
            - 'pipeline': Callable Pipeline([('preprocessor', ...), ('kmeans', ...)])
            - 'preprocessor': Fitted preprocessing pipeline
            - 'feature_cols': List of clustered feature names
            - 'cluster_labels': Array of assigned cluster IDs per student
            - 'cluster_profiles': pd.DataFrame with mean feature values and counts per cluster
            - 'cluster_summary': List of summary dicts
            - 'silhouette_score': Silhouette coefficient (float or None)
            - 'saved_path': Path to saved artifact bundle
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame cannot be None or empty.")

    if len(df) < n_clusters:
        raise ValueError(f"Dataset has {len(df)} samples, which is fewer than n_clusters={n_clusters}.")

    logger.info(f"Initiating student clustering with n_clusters={n_clusters}...")

    # 1. Feature Selection
    if feature_cols:
        missing_feats = [c for c in feature_cols if c not in df.columns]
        if missing_feats:
            raise ValueError(f"Specified feature columns not found in DataFrame: {missing_feats}")
        selected_cols = list(feature_cols)
    else:
        # Default candidate academic and engagement metrics
        candidates = [
            "attendance_pct",
            "study_hours_per_week",
            "assignment_avg",
            "quiz_avg",
            "historical_score",
            "final_exam_score"
        ]
        selected_cols = [c for c in candidates if c in df.columns]
        if not selected_cols:
            # Fallback to all continuous numeric columns excluding IDs
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            selected_cols = [c for c in num_cols if c.lower() not in ["id", "semester", "enrollment_year"]]

    if not selected_cols:
        raise ValueError("No numeric features available in dataset for clustering.")

    # 2. Build Preprocessor & Scale Features
    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    X_raw = df[selected_cols].copy()
    X_scaled = preprocessor.fit_transform(X_raw)

    # 3. Fit KMeans
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10
    )
    kmeans.fit(X_scaled)
    cluster_labels = kmeans.labels_

    # 4. Compute Silhouette Score
    unique_labels = np.unique(cluster_labels)
    if len(unique_labels) > 1 and len(df) > n_clusters:
        silhouette = round(float(silhouette_score(X_scaled, cluster_labels)), 4)
    else:
        silhouette = None

    # 5. Compute Cluster Profiles (Unscaled Feature Means + Volume Counts)
    # Perform median imputation on analysis frame so means are reliable
    imputer_calc = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer_calc.fit_transform(X_raw), columns=selected_cols, index=df.index)
    X_imp["cluster"] = cluster_labels

    profile_df = X_imp.groupby("cluster").mean().round(2)
    counts = pd.Series(cluster_labels).value_counts().sort_index()
    profile_df["student_count"] = counts.values
    profile_df["cohort_percentage"] = (profile_df["student_count"] / len(df) * 100.0).round(2)

    # Assign student archetype labels based on average composite score if score column present
    score_col = next((c for c in ["final_exam_score", "assignment_avg", "quiz_avg"] if c in selected_cols), None)
    if score_col:
        ranked_clusters = profile_df[score_col].sort_values(ascending=False).index.tolist()
        archetype_names = {}
        if n_clusters == 3:
            archetype_names[ranked_clusters[0]] = "Exemplary Achievers"
            archetype_names[ranked_clusters[1]] = "Moderate / Consistent"
            archetype_names[ranked_clusters[2]] = "At-Risk / High Vulnerability"
        else:
            for rank_idx, c_id in enumerate(ranked_clusters):
                archetype_names[c_id] = f"Cohort Tier {rank_idx + 1}"
        profile_df["archetype_name"] = profile_df.index.map(archetype_names)

    profile_df = profile_df.reset_index()

    logger.info(
        f"K-Means Clustering Completed (n_clusters={n_clusters}): "
        f"Silhouette Score={silhouette if silhouette is not None else 'N/A'}"
    )

    # Build end-to-end callable pipeline
    clustering_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("kmeans", kmeans)
    ])

    saved_path: Optional[Path] = None

    # 6. Save Artifacts
    if save_artifact:
        target_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        joblib_path = target_dir / "cluster_model.joblib"
        pkl_path = target_dir / "cluster_model.pkl"

        artifact_payload = {
            "model": kmeans,
            "pipeline": clustering_pipeline,
            "preprocessor": preprocessor,
            "feature_cols": selected_cols,
            "n_clusters": n_clusters,
            "cluster_profiles": profile_df.to_dict(orient="records"),
            "silhouette_score": silhouette
        }

        joblib.dump(artifact_payload, joblib_path)
        joblib.dump(artifact_payload, pkl_path)
        saved_path = joblib_path
        logger.info(f"Clustering artifacts successfully saved to {joblib_path} and {pkl_path}")

    return {
        "model": kmeans,
        "pipeline": clustering_pipeline,
        "preprocessor": preprocessor,
        "feature_cols": selected_cols,
        "cluster_labels": cluster_labels,
        "cluster_profiles": profile_df,
        "cluster_summary": profile_df.to_dict(orient="records"),
        "silhouette_score": silhouette,
        "saved_path": saved_path
    }





def save_model_artifacts(
    model: Any,
    preprocessor: ColumnTransformer,
    feature_names: List[str],
    file_path: Union[str, Path]
) -> Path:
    """
    Serialize and save a trained model pipeline along with its preprocessor and feature schema.

    Args:
        model: Trained scikit-learn estimator.
        preprocessor: Fitted ColumnTransformer instance.
        feature_names: Ordered list of feature names used during training.
        file_path: Destination path for saved artifact bundle.

    Returns:
        Path: Path to serialized artifact.
    """
    out_path = Path(file_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names
    }
    joblib.dump(payload, out_path)
    logger.info(f"Model artifacts successfully serialized to {out_path}")
    return out_path


def load_model_artifacts(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load a serialized model artifact bundle from disk.

    Args:
        file_path: Path to serialized artifact bundle.

    Returns:
        Dict[str, Any]: Dictionary with 'model', 'preprocessor', and 'feature_names'.
    """
    in_path = Path(file_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {in_path}")
    return joblib.load(in_path)


def run_training_pipeline(
    csv_path: Union[str, Path] = "dataset/students.csv",
    models_dir: Union[str, Path] = "models",
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Execute the end-to-end model training, evaluation, and serialization pipeline for Edu Track AI.

    Executes:
    1. Dataset ingestion & validation from csv_path.
    2. Regression Marks Model Training: LinearRegression vs. RandomForestRegressor -> models/marks_model.joblib
    3. Classification Risk Model Training: LogisticRegression vs. RandomForestClassifier -> models/result_model.joblib
    4. Unsupervised K-Means Student Clustering -> models/cluster_model.joblib
    5. Prints a concise, human-readable model comparison and sensitivity summary table.

    Args:
        csv_path: Relative or absolute path to student CSV dataset (default: dataset/students.csv).
        models_dir: Relative or absolute path to models directory (default: models).
        random_state: Deterministic random seed (default: 42).

    Returns:
        Dict[str, Any]: Pipeline execution bundle containing all model objects, metrics, and artifact paths.
    """
    # Resolve paths
    resolved_csv = Path(csv_path)
    if not resolved_csv.is_absolute():
        resolved_csv = _project_root / resolved_csv

    resolved_models = Path(models_dir)
    if not resolved_models.is_absolute():
        resolved_models = _project_root / resolved_models
    resolved_models.mkdir(parents=True, exist_ok=True)

    if not resolved_csv.exists():
        raise FileNotFoundError(f"Source student dataset not found at: {resolved_csv}")

    print("\n" + "=" * 78)
    print("           EDU TRACK AI - MODEL TRAINING & EVALUATION PIPELINE")
    print("=" * 78)
    print(f"Dataset Path:    {resolved_csv}")
    print(f"Artifacts Dir:   {resolved_models}")
    print(f"Random State:    {random_state}\n")

    # Ingest and clean
    df_raw = pd.read_csv(resolved_csv)
    df_clean = clean_academic_data(df_raw)
    print(f"[1/4] Data ingested successfully: {len(df_clean)} cleaned records.")

    # 1. Train Marks Models (Regression)
    print("\n[2/4] Training Final Exam Marks Regression Models...")
    marks_result = train_marks_models(
        df=df_clean,
        target_col="final_exam_score",
        test_size=0.2,
        random_state=random_state,
        save_artifact=True,
        models_dir=resolved_models
    )

    # 2. Train Risk Models (Classification)
    print("\n[3/4] Training Multi-Tier Risk Classification Models...")
    risk_result = train_risk_models(
        df=df_clean,
        target_col="risk_label",
        test_size=0.2,
        random_state=random_state,
        save_artifact=True,
        models_dir=resolved_models
    )

    # 3. Train Student Clusters (Unsupervised KMeans)
    print("\n[4/4] Training K-Means Student Behavioral Clustering Models...")
    cluster_result = train_student_clusters(
        df=df_clean,
        n_clusters=3,
        random_state=random_state,
        save_artifact=True,
        models_dir=resolved_models
    )

    # Print Concise Model Comparison Tables
    print("\n" + "=" * 78)
    print("                          MODEL COMPARISON SUMMARY")
    print("=" * 78)

    print("\n--- A. REGRESSION MODELS (Final Exam Marks) ---")
    marks_comp = marks_result["comparison_df"].copy()
    print(marks_comp.to_string(index=False))
    print(f">> Selected Best Regressor: {marks_result['best_model_name']} "
          f"(R^2: {marks_result['best_metrics']['r2_score']:.4f}, MAE: {marks_result['best_metrics']['mae']:.2f})")

    print("\n--- B. CLASSIFICATION MODELS (Academic Risk Tiers) ---")
    risk_comp = risk_result["comparison_df"][[
        "model_name", "accuracy", "recall_weighted", "f1_weighted", "high_risk_recall", "missed_high_risk"
    ]].copy()
    print(risk_comp.to_string(index=False))
    print(f">> Selected Best Classifier: {risk_result['best_model_name']} "
          f"(Recall: {risk_result['best_metrics']['recall_weighted']:.4f}, "
          f"High-Risk Recall: {risk_result['best_metrics']['high_risk_recall']:.4f}, "
          f"Missed High-Risk: {risk_result['best_metrics']['missed_high_risk']})")

    print("\n--- C. K-MEANS STUDENT BEHAVIORAL ARCHETYPES ---")
    cluster_comp = cluster_result["cluster_profiles"][[
        "cluster", "student_count", "cohort_percentage", "attendance_pct", "final_exam_score", "archetype_name"
    ]].copy()
    print(cluster_comp.to_string(index=False))
    print(f">> Silhouette Separation Score: {cluster_result['silhouette_score']:.4f}")

    print("\n" + "=" * 78)
    print("                    ARTIFACT SERIALIZATION STATUS")
    print("=" * 78)
    artifacts = {
        "marks_model_joblib": resolved_models / "marks_model.joblib",
        "marks_model_pkl": resolved_models / "marks_model.pkl",
        "result_model_joblib": resolved_models / "result_model.joblib",
        "result_model_pkl": resolved_models / "result_model.pkl",
        "risk_model_joblib": resolved_models / "risk_model.joblib",
        "cluster_model_joblib": resolved_models / "cluster_model.joblib",
        "cluster_model_pkl": resolved_models / "cluster_model.pkl",
    }
    for name, path in artifacts.items():
        status = "SAVED" if path.exists() else "MISSING"
        size_kb = f"({path.stat().st_size / 1024:.1f} KB)" if path.exists() else ""
        print(f"  [{status}] {path.name:<25} {size_kb}")
    print("=" * 78 + "\n")

    return {
        "marks_result": marks_result,
        "risk_result": risk_result,
        "cluster_result": cluster_result,
        "models_dir": resolved_models,
        "artifacts": artifacts
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Edu Track AI Model Training CLI Runner")
    parser.add_argument("--csv", default="dataset/students.csv", help="Path to student dataset CSV")
    parser.add_argument("--models-dir", default="models", help="Directory to save trained model artifacts")
    parser.add_argument("--seed", type=int, default=42, help="Random state seed")
    args = parser.parse_args()

    run_training_pipeline(
        csv_path=args.csv,
        models_dir=args.models_dir,
        random_state=args.seed
    )

