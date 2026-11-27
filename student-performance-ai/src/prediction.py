"""
prediction.py - Lightweight Inference Engine for Edu Track AI.

Responsible for:
1. Loading saved model artifacts (regression marks forecasting, risk classification, and student clustering).
2. Serving single-student and batch predictions with graceful fallback when models are not yet trained.
3. Feature alignment, validation, and explainable output formatting.
"""

import sys
import logging
from pathlib import Path
from typing import Any, Optional, Union, Dict, List
import numpy as np
import pandas as pd
import joblib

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


def _resolve_models_dir(models_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve models directory path relative to project root if a relative path is provided."""
    if not models_dir:
        return DEFAULT_MODELS_DIR
    target = Path(models_dir)
    if not target.is_absolute() and not target.exists():
        candidate = _project_root / target
        if candidate.exists():
            return candidate
    return target


# Standard Assistive Decision-Support Notice
DECISION_SUPPORT_NOTE = (
    "AI predictions and risk classifications are assistive early-warning decision-support signals "
    "designed to empower educators and students in diagnosing academic challenges and planning "
    "targeted interventions. They must never be interpreted as punitive or final automated evaluations."
)


def load_artifact(path: Union[str, Path]) -> Optional[Any]:
    """
    Safely load a serialized machine learning artifact or pipeline from disk.

    Args:
        path: Filepath to the serialized artifact (.joblib or .pkl).

    Returns:
        Optional[Any]: Deserialized model object/dictionary if the file exists, else None.
    """
    artifact_path = Path(path)
    if not artifact_path.exists():
        return None
    try:
        return joblib.load(artifact_path)
    except Exception as err:
        logger.warning(f"Error loading artifact from {artifact_path}: {err}")
        return None


def load_marks_model(models_dir: Optional[Union[str, Path]] = None) -> Optional[Dict[str, Any]]:
    """
    Load the trained marks regression model artifact from models/ directory.

    Args:
        models_dir: Optional custom path to models directory.

    Returns:
        Optional[Dict[str, Any]]: Deserialized marks model artifact dictionary, or None with fallback message.
    """
    target_dir = _resolve_models_dir(models_dir)
    for filename in ["marks_model.joblib", "marks_model.pkl"]:
        candidate = target_dir / filename
        artifact = load_artifact(candidate)
        if artifact is not None:
            return artifact
    logger.warning("Marks regression model artifact is not yet trained or found in models/.")
    return None


def load_risk_model(models_dir: Optional[Union[str, Path]] = None) -> Optional[Dict[str, Any]]:
    """
    Load the trained risk classification model artifact from models/ directory.

    Args:
        models_dir: Optional custom path to models directory.

    Returns:
        Optional[Dict[str, Any]]: Deserialized risk classification artifact dictionary, or None with fallback message.
    """
    target_dir = _resolve_models_dir(models_dir)
    for filename in ["result_model.joblib", "risk_model.joblib", "result_model.pkl", "risk_model.pkl"]:
        candidate = target_dir / filename
        artifact = load_artifact(candidate)
        if artifact is not None:
            return artifact
    logger.warning("Risk classification model artifact is not yet trained or found in models/.")
    return None


def load_cluster_model(models_dir: Optional[Union[str, Path]] = None) -> Optional[Dict[str, Any]]:
    """
    Load the trained student clustering (K-Means) model artifact from models/ directory.

    Args:
        models_dir: Optional custom path to models directory.

    Returns:
        Optional[Dict[str, Any]]: Deserialized clustering artifact dictionary, or None with fallback message.
    """
    target_dir = _resolve_models_dir(models_dir)
    for filename in ["cluster_model.joblib", "cluster_model.pkl"]:
        candidate = target_dir / filename
        artifact = load_artifact(candidate)
        if artifact is not None:
            return artifact
    logger.warning("Student clustering model artifact is not yet trained or found in models/.")
    return None


def load_all_models(models_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Load all available model artifacts and return a status inventory.

    Args:
        models_dir: Optional custom path to models directory.

    Returns:
        Dict[str, Any]: Dictionary containing loaded artifacts and availability status.
    """
    target_dir = _resolve_models_dir(models_dir)
    marks = load_marks_model(target_dir)
    risk = load_risk_model(target_dir)
    cluster = load_cluster_model(target_dir)

    return {
        "marks_model": marks,
        "risk_model": risk,
        "cluster_model": cluster,
        "models_dir": str(target_dir),
        "status": {
            "marks_available": marks is not None,
            "risk_available": risk is not None,
            "cluster_available": cluster is not None,
            "all_available": marks is not None and risk is not None and cluster is not None
        }
    }


def _prepare_student_df(student_profile: Union[Dict[str, Any], pd.DataFrame, pd.Series]) -> pd.DataFrame:
    """
    Normalize and enrich a student profile into a feature-engineered DataFrame.
    """
    if isinstance(student_profile, pd.DataFrame):
        df = student_profile.copy()
    elif isinstance(student_profile, pd.Series):
        df = pd.DataFrame([student_profile.to_dict()])
    elif isinstance(student_profile, dict):
        df = pd.DataFrame([student_profile])
    elif hasattr(student_profile, "__getitem__"):
        try:
            df = pd.DataFrame([dict(student_profile)])
        except Exception:
            df = pd.DataFrame([{}])
    else:
        df = pd.DataFrame([{}])

    # Ensure core fields exist with reasonable defaults
    # Note: final_exam_score is strictly omitted from defaults to prevent data leakage in pre-exam inference
    defaults = {
        "semester": 3,
        "department": "Computer Science",
        "subject": "General Coursework",
        "weak_topic": "Core Fundamentals",
        "attendance_pct": 75.0,
        "study_hours_per_week": 12.0,
        "assignment_avg": 65.0,
        "quiz_avg": 65.0,
        "historical_score": 65.0
    }
    for col, default_val in defaults.items():
        if col not in df.columns or df[col].isnull().all():
            df[col] = default_val

    # Apply data cleaning and feature engineering
    try:
        df_clean = clean_academic_data(df)
        df_eng = engineer_features(df_clean)
        return df_eng
    except Exception as err:
        logger.warning(f"Feature engineering fallback triggered: {err}")
        return df


def predict_marks(
    student_profile: Union[Dict[str, Any], pd.DataFrame, pd.Series],
    models_dir: Optional[Union[str, Path]] = None,
    marks_artifact: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Predict final exam marks for a student using the trained regression pipeline.

    Provides a graceful heuristic fallback if the artifact is missing.

    Args:
        student_profile: Student attributes (dict, DataFrame, or Series).
        models_dir: Optional custom models directory.
        marks_artifact: Optional pre-loaded marks artifact dictionary.

    Returns:
        Dict[str, Any]: Predicted marks, status, model name, and explanation message.
    """
    artifact = marks_artifact if marks_artifact else load_marks_model(models_dir)
    df_feat = _prepare_student_df(student_profile)

    if artifact is not None and "pipeline" in artifact:
        try:
            pipeline = artifact["pipeline"]
            pred = float(pipeline.predict(df_feat)[0])
            pred_bounded = round(max(0.0, min(100.0, pred)), 2)
            model_name = artifact.get("model_name", "Trained Regressor")

            return {
                "predicted_marks": pred_bounded,
                "status": "success",
                "is_fallback": False,
                "model_name": model_name,
                "message": f"Final marks forecast computed using trained {model_name}.",
                "decision_support_note": DECISION_SUPPORT_NOTE
            }
        except Exception as err:
            logger.warning(f"Error during marks model inference: {err}. Falling back to baseline heuristic.")

    # Graceful fallback: weighted baseline of available academic components
    assignment = float(df_feat["assignment_avg"].iloc[0]) if "assignment_avg" in df_feat.columns else 60.0
    quiz = float(df_feat["quiz_avg"].iloc[0]) if "quiz_avg" in df_feat.columns else 60.0
    hist = float(df_feat["historical_score"].iloc[0]) if "historical_score" in df_feat.columns else 60.0
    att = float(df_feat["attendance_pct"].iloc[0]) if "attendance_pct" in df_feat.columns else 75.0

    fallback_score = round(0.40 * assignment + 0.30 * quiz + 0.20 * hist + 0.10 * (att * 0.8), 2)
    fallback_score = max(0.0, min(100.0, fallback_score))

    return {
        "predicted_marks": fallback_score,
        "status": "fallback",
        "is_fallback": True,
        "model_name": "Weighted Academic Heuristic",
        "message": "Marks regression artifact not yet trained. Prediction generated via weighted academic heuristic.",
        "decision_support_note": DECISION_SUPPORT_NOTE
    }


def predict_risk(
    student_profile: Union[Dict[str, Any], pd.DataFrame, pd.Series],
    models_dir: Optional[Union[str, Path]] = None,
    risk_artifact: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Predict academic risk tier and class probabilities for a student profile.

    Provides a graceful heuristic fallback if the artifact is missing.

    Args:
        student_profile: Student attributes (dict, DataFrame, or Series).
        models_dir: Optional custom models directory.
        risk_artifact: Optional pre-loaded risk artifact dictionary.

    Returns:
        Dict[str, Any]: Risk tier, class probabilities, status, and explanation message.
    """
    artifact = risk_artifact if risk_artifact else load_risk_model(models_dir)
    df_feat = _prepare_student_df(student_profile)

    if artifact is not None and "pipeline" in artifact:
        try:
            pipeline = artifact["pipeline"]
            risk_tier = str(pipeline.predict(df_feat)[0])
            model_name = artifact.get("model_name", "Trained Classifier")

            # Extract prediction probabilities if available
            probabilities = {}
            if hasattr(pipeline, "predict_proba"):
                try:
                    proba_vals = pipeline.predict_proba(df_feat)[0]
                    classes = pipeline.classes_ if hasattr(pipeline, "classes_") else artifact.get("classes", [])
                    for cls_name, prob in zip(classes, proba_vals):
                        probabilities[str(cls_name)] = round(float(prob), 4)
                except Exception:
                    pass

            return {
                "risk_tier": risk_tier,
                "probabilities": probabilities,
                "status": "success",
                "is_fallback": False,
                "model_name": model_name,
                "message": f"Academic risk tier classified using trained {model_name}.",
                "decision_support_note": DECISION_SUPPORT_NOTE
            }
        except Exception as err:
            logger.warning(f"Error during risk model inference: {err}. Falling back to baseline heuristic.")

    # Graceful fallback: rule-based multi-tier risk classification
    att = float(df_feat["attendance_pct"].iloc[0]) if "attendance_pct" in df_feat.columns else 75.0
    score = float(df_feat["assignment_avg"].iloc[0]) if "assignment_avg" in df_feat.columns else 60.0

    if score < 50.0 or att < 70.0:
        tier = "High Risk"
        probs = {"High Risk": 0.85, "Medium Risk": 0.12, "Low Risk": 0.03}
    elif score < 70.0 or att < 75.0:
        tier = "Medium Risk"
        probs = {"High Risk": 0.15, "Medium Risk": 0.70, "Low Risk": 0.15}
    else:
        tier = "Low Risk"
        probs = {"High Risk": 0.05, "Medium Risk": 0.15, "Low Risk": 0.80}

    return {
        "risk_tier": tier,
        "probabilities": probs,
        "status": "fallback",
        "is_fallback": True,
        "model_name": "Diagnostic Decision Rules",
        "message": "Risk classification artifact not yet trained. Tier evaluated via diagnostic decision rules.",
        "decision_support_note": DECISION_SUPPORT_NOTE
    }


def predict_cluster(
    student_profile: Union[Dict[str, Any], pd.DataFrame, pd.Series],
    models_dir: Optional[Union[str, Path]] = None,
    cluster_artifact: Optional[Dict[str, Any]] = None,
    predicted_marks: Optional[float] = None
) -> Dict[str, Any]:
    """
    Assign a student to an academic behavioral cluster / cohort archetype using K-Means.

    Args:
        student_profile: Student attributes (dict, DataFrame, or Series).
        models_dir: Optional custom models directory.
        cluster_artifact: Optional pre-loaded clustering artifact dictionary.
        predicted_marks: Optional estimated marks if final_exam_score is not in profile.

    Returns:
        Dict[str, Any]: Cluster assignment, archetype name, profile statistics, and explanation message.
    """
    artifact = cluster_artifact if cluster_artifact else load_cluster_model(models_dir)
    df_feat = _prepare_student_df(student_profile)

    # Resolve final exam score column needed by clustering
    if "final_exam_score" not in df_feat.columns or df_feat["final_exam_score"].isnull().all():
        if predicted_marks is not None:
            df_feat["final_exam_score"] = float(predicted_marks)
        elif "assignment_avg" in df_feat.columns:
            df_feat["final_exam_score"] = df_feat["assignment_avg"]
        else:
            df_feat["final_exam_score"] = 65.0

    if artifact is not None and "pipeline" in artifact:
        try:
            pipeline = artifact["pipeline"]
            feature_cols = artifact.get("feature_cols", [
                "attendance_pct", "study_hours_per_week", "assignment_avg",
                "quiz_avg", "historical_score", "final_exam_score"
            ])
            # Ensure required cluster features are present
            for c in feature_cols:
                if c not in df_feat.columns:
                    df_feat[c] = 65.0

            df_cluster = df_feat[feature_cols].copy()
            cluster_id = int(pipeline.predict(df_cluster)[0])

            # Retrieve archetype profile metadata
            profiles = artifact.get("cluster_profiles", [])
            matched_profile = None
            archetype_name = f"Cluster {cluster_id}"
            for p in profiles:
                if p.get("cluster") == cluster_id:
                    matched_profile = p
                    archetype_name = p.get("archetype_name", archetype_name)
                    break

            return {
                "cluster_id": cluster_id,
                "archetype_name": archetype_name,
                "cluster_profile": matched_profile,
                "status": "success",
                "is_fallback": False,
                "message": f"Student assigned to Cluster {cluster_id}: {archetype_name}.",
                "decision_support_note": DECISION_SUPPORT_NOTE
            }
        except Exception as err:
            logger.warning(f"Error during cluster model inference: {err}. Falling back to rule-based archetype.")

    # Graceful fallback: archetype mapping based on score and study hours
    att = float(df_feat["attendance_pct"].iloc[0]) if "attendance_pct" in df_feat.columns else 75.0
    score = float(df_feat["final_exam_score"].iloc[0]) if "final_exam_score" in df_feat.columns else 65.0

    if score < 50.0 or att < 70.0:
        c_id = 1
        arch_name = "At-Risk / High Vulnerability"
    elif score >= 80.0 and att >= 85.0:
        c_id = 2
        arch_name = "Exemplary Achievers"
    else:
        c_id = 0
        arch_name = "Moderate / Consistent"

    return {
        "cluster_id": c_id,
        "archetype_name": arch_name,
        "cluster_profile": {
            "cluster": c_id,
            "archetype_name": arch_name,
            "note": "Estimated archetype baseline"
        },
        "status": "fallback",
        "is_fallback": True,
        "message": f"Clustering artifact not yet trained. Student assigned to estimated archetype: {arch_name}.",
        "decision_support_note": DECISION_SUPPORT_NOTE
    }


def predict_student_profile(
    student_profile: Union[Dict[str, Any], pd.DataFrame, pd.Series],
    models_dir: Optional[Union[str, Path]] = None,
    all_models: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Run end-to-end unified inference for a student: marks forecast, risk tier/probabilities,
    and cluster assignment.

    Args:
        student_profile: Student attributes (dict, DataFrame, or Series).
        models_dir: Optional custom models directory.
        all_models: Optional pre-loaded models dictionary from load_all_models().

    Returns:
        Dict[str, Any]: Complete multi-model prediction summary.
    """
    models = all_models if all_models else load_all_models(models_dir)

    # 1. Marks prediction
    marks_res = predict_marks(
        student_profile=student_profile,
        models_dir=models_dir,
        marks_artifact=models.get("marks_model")
    )
    predicted_marks = marks_res["predicted_marks"]

    # 2. Risk classification
    risk_res = predict_risk(
        student_profile=student_profile,
        models_dir=models_dir,
        risk_artifact=models.get("risk_model")
    )

    # 3. Clustering
    cluster_res = predict_cluster(
        student_profile=student_profile,
        models_dir=models_dir,
        cluster_artifact=models.get("cluster_model"),
        predicted_marks=predicted_marks
    )

    # Extract student identifier & name if present
    def _extract_val(rec: Any, keys: List[str], default: Any = None) -> Any:
        if isinstance(rec, dict):
            for k in keys:
                if k in rec:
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

    student_id = str(_extract_val(student_profile, ["student_id", "id"], "N/A"))
    name = str(_extract_val(student_profile, ["name", "full_name", "student_name"], "Student"))

    return {
        "student_id": student_id,
        "name": name,
        "predicted_marks": predicted_marks,
        "risk_tier": risk_res["risk_tier"],
        "risk_probabilities": risk_res["probabilities"],
        "cluster_id": cluster_res["cluster_id"],
        "archetype_name": cluster_res["archetype_name"],
        "marks_result": marks_res,
        "risk_result": risk_res,
        "cluster_result": cluster_res,
        "decision_support_note": DECISION_SUPPORT_NOTE
    }


def predict_batch(
    df: pd.DataFrame,
    models_dir: Optional[Union[str, Path]] = None
) -> pd.DataFrame:
    """
    Perform batch inference across an entire student DataFrame, appending
    predicted marks, risk tiers, and cluster assignments.

    Args:
        df: Input DataFrame with student records.
        models_dir: Optional custom models directory.

    Returns:
        pd.DataFrame: Augmented DataFrame with predictions added.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    models = load_all_models(models_dir)
    res_df = df.copy()

    marks_list = []
    risk_list = []
    cluster_list = []
    archetype_list = []

    for _, row in res_df.iterrows():
        pred = predict_student_profile(row.to_dict(), all_models=models)
        marks_list.append(pred["predicted_marks"])
        risk_list.append(pred["risk_tier"])
        cluster_list.append(pred["cluster_id"])
        archetype_list.append(pred["archetype_name"])

    res_df["predicted_marks"] = marks_list
    res_df["risk_tier"] = risk_list
    res_df["cluster_id"] = cluster_list
    res_df["archetype_name"] = archetype_list

    return res_df
