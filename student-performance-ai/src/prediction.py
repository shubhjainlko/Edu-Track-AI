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
from typing import Any, Optional, Union, Dict, List, Tuple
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

# Expected feature bounds derived from training distributions
DEFAULT_FEATURE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "attendance_pct": (0.0, 100.0),
    "study_hours_per_week": (0.0, 60.0),
    "assignment_avg": (0.0, 100.0),
    "quiz_avg": (0.0, 100.0),
    "historical_score": (0.0, 100.0),
    "semester": (1.0, 12.0),
}
_CORE_SIGNAL_FEATURES: Tuple[str, ...] = (
    "attendance_pct",
    "study_hours_per_week",
    "assignment_avg",
    "quiz_avg",
    "historical_score",
)


def _extract_raw_profile_dict(student_profile: Union[Dict[str, Any], pd.DataFrame, pd.Series]) -> Dict[str, Any]:
    """Extract a flat dict of raw incoming feature values before imputation/clipping."""
    if isinstance(student_profile, pd.DataFrame):
        if student_profile.empty:
            return {}
        return dict(student_profile.iloc[0].to_dict())
    if isinstance(student_profile, pd.Series):
        return dict(student_profile.to_dict())
    if isinstance(student_profile, dict):
        return dict(student_profile)
    if hasattr(student_profile, "__getitem__"):
        try:
            return dict(student_profile)
        except Exception:
            return {}
    return {}


def evaluate_feature_bounds(
    student_profile: Union[Dict[str, Any], pd.DataFrame, pd.Series],
    artifact: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compare incoming student metrics against expected training ranges (or artifact metadata)
    and detect sparse inputs so the UI can surface confidence warnings.
    """
    raw = _extract_raw_profile_dict(student_profile)
    bounds: Dict[str, Tuple[float, float]] = dict(DEFAULT_FEATURE_BOUNDS)
    if isinstance(artifact, dict):
        custom_bounds = artifact.get("feature_bounds") or artifact.get("feature_ranges")
        if isinstance(custom_bounds, dict):
            for k, v in custom_bounds.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    try:
                        bounds[str(k)] = (float(v[0]), float(v[1]))
                    except (TypeError, ValueError):
                        pass

    out_of_bounds: List[Dict[str, Any]] = []
    for feat, (lo, hi) in bounds.items():
        if feat not in raw or raw[feat] is None:
            continue
        val = raw[feat]
        if isinstance(val, float) and np.isnan(val):
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        if num < lo or num > hi:
            out_of_bounds.append(
                {
                    "feature": feat,
                    "value": num,
                    "expected_min": lo,
                    "expected_max": hi,
                    "reason": f"{feat}={num} is outside expected range [{lo}, {hi}]",
                }
            )

    missing_features = [
        feat
        for feat in _CORE_SIGNAL_FEATURES
        if feat not in raw
        or raw[feat] is None
        or (isinstance(raw[feat], float) and np.isnan(raw[feat]))
    ]

    notes: List[str] = []
    if out_of_bounds:
        flagged = ", ".join(item["feature"] for item in out_of_bounds)
        notes.append(f"Extreme/out-of-range inputs detected ({flagged}); prediction values were clipped to safe bounds.")
    if len(missing_features) >= 3:
        notes.append(f"Sparse profile ({len(missing_features)}/{len(_CORE_SIGNAL_FEATURES)} core signals missing; defaults applied).")

    if out_of_bounds and len(missing_features) >= 3:
        confidence_level = "Low"
    elif out_of_bounds or len(missing_features) >= 3:
        confidence_level = "Moderate"
    else:
        confidence_level = "High"

    confidence_note = (
        " ".join(notes)
        if notes
        else "All provided academic metrics fall within expected training bounds."
    )

    return {
        "out_of_bounds_features": out_of_bounds,
        "missing_features": missing_features,
        "confidence_level": confidence_level,
        "confidence_note": confidence_note,
    }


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
    bounds_info = evaluate_feature_bounds(student_profile, artifact=artifact)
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
                "confidence_level": bounds_info["confidence_level"],
                "confidence_note": bounds_info["confidence_note"],
                "out_of_bounds_features": bounds_info["out_of_bounds_features"],
                "missing_features": bounds_info["missing_features"],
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
        "confidence_level": bounds_info["confidence_level"],
        "confidence_note": bounds_info["confidence_note"],
        "out_of_bounds_features": bounds_info["out_of_bounds_features"],
        "missing_features": bounds_info["missing_features"],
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
    bounds_info = evaluate_feature_bounds(student_profile, artifact=artifact)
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
                "confidence_level": bounds_info["confidence_level"],
                "confidence_note": bounds_info["confidence_note"],
                "out_of_bounds_features": bounds_info["out_of_bounds_features"],
                "missing_features": bounds_info["missing_features"],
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
        "confidence_level": bounds_info["confidence_level"],
        "confidence_note": bounds_info["confidence_note"],
        "out_of_bounds_features": bounds_info["out_of_bounds_features"],
        "missing_features": bounds_info["missing_features"],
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
    bounds_info = evaluate_feature_bounds(student_profile, artifact=artifact)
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
                "confidence_level": bounds_info["confidence_level"],
                "confidence_note": bounds_info["confidence_note"],
                "out_of_bounds_features": bounds_info["out_of_bounds_features"],
                "missing_features": bounds_info["missing_features"],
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
        "confidence_level": bounds_info["confidence_level"],
        "confidence_note": bounds_info["confidence_note"],
        "out_of_bounds_features": bounds_info["out_of_bounds_features"],
        "missing_features": bounds_info["missing_features"],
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
        "confidence_level": marks_res["confidence_level"],
        "confidence_note": marks_res["confidence_note"],
        "out_of_bounds_features": marks_res["out_of_bounds_features"],
        "missing_features": marks_res["missing_features"],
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
    batch_input = res_df.reset_index(drop=True).copy()

    # Preserve exact row count across clean_academic_data deduplication and fill per-row defaults
    defaults = {
        "semester": 3,
        "department": "Computer Science",
        "subject": "General Coursework",
        "weak_topic": "Core Fundamentals",
        "attendance_pct": 75.0,
        "study_hours_per_week": 12.0,
        "assignment_avg": 65.0,
        "quiz_avg": 65.0,
        "historical_score": 65.0,
    }
    for col, default_val in defaults.items():
        if col not in batch_input.columns or batch_input[col].isnull().all():
            batch_input[col] = default_val
        else:
            missing_mask = batch_input[col].isna()
            if missing_mask.any():
                batch_input.loc[missing_mask, col] = default_val

    batch_input["__batch_row_id__"] = np.arange(len(batch_input))
    df_feat = _prepare_student_df(batch_input)
    if "__batch_row_id__" in df_feat.columns:
        df_feat = df_feat.drop(columns=["__batch_row_id__"])

    if len(df_feat) != len(res_df):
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

    # 1. Batch marks forecast
    marks_artifact = models.get("marks_model")
    marks_list: Optional[List[float]] = None
    if marks_artifact is not None and "pipeline" in marks_artifact:
        try:
            raw_marks = marks_artifact["pipeline"].predict(df_feat)
            marks_list = [round(max(0.0, min(100.0, float(v))), 2) for v in raw_marks]
        except Exception as err:
            logger.warning(f"Error during batch marks inference: {err}. Falling back to baseline heuristic.")
    if marks_list is None:
        a_col = pd.to_numeric(df_feat["assignment_avg"], errors="coerce").fillna(60.0) if "assignment_avg" in df_feat.columns else pd.Series(60.0, index=df_feat.index)
        q_col = pd.to_numeric(df_feat["quiz_avg"], errors="coerce").fillna(60.0) if "quiz_avg" in df_feat.columns else pd.Series(60.0, index=df_feat.index)
        h_col = pd.to_numeric(df_feat["historical_score"], errors="coerce").fillna(60.0) if "historical_score" in df_feat.columns else pd.Series(60.0, index=df_feat.index)
        att_col = pd.to_numeric(df_feat["attendance_pct"], errors="coerce").fillna(75.0) if "attendance_pct" in df_feat.columns else pd.Series(75.0, index=df_feat.index)
        raw_fb = 0.40 * a_col + 0.30 * q_col + 0.20 * h_col + 0.10 * (att_col * 0.8)
        marks_list = [round(max(0.0, min(100.0, float(v))), 2) for v in raw_fb]

    # 2. Batch risk tier classification
    risk_artifact = models.get("risk_model")
    risk_list: Optional[List[str]] = None
    if risk_artifact is not None and "pipeline" in risk_artifact:
        try:
            raw_risk = risk_artifact["pipeline"].predict(df_feat)
            risk_list = [str(v) for v in raw_risk]
        except Exception as err:
            logger.warning(f"Error during batch risk inference: {err}. Falling back to baseline heuristic.")
    if risk_list is None:
        att_col = pd.to_numeric(df_feat["attendance_pct"], errors="coerce").fillna(75.0) if "attendance_pct" in df_feat.columns else pd.Series(75.0, index=df_feat.index)
        score_col = pd.to_numeric(df_feat["assignment_avg"], errors="coerce").fillna(60.0) if "assignment_avg" in df_feat.columns else pd.Series(60.0, index=df_feat.index)
        risk_list = [
            "High Risk" if (s < 50.0 or a < 70.0) else ("Medium Risk" if (s < 70.0 or a < 75.0) else "Low Risk")
            for s, a in zip(score_col, att_col)
        ]

    # 3. Batch cohort clustering
    df_cluster_feat = df_feat.copy()
    if "final_exam_score" not in df_cluster_feat.columns or df_cluster_feat["final_exam_score"].isnull().all():
        df_cluster_feat["final_exam_score"] = marks_list
    else:
        missing_fe = df_cluster_feat["final_exam_score"].isna()
        if missing_fe.any():
            df_cluster_feat.loc[missing_fe, "final_exam_score"] = pd.Series(marks_list, index=df_cluster_feat.index)[missing_fe]

    cluster_artifact = models.get("cluster_model")
    cluster_list: Optional[List[int]] = None
    archetype_list: Optional[List[str]] = None
    if cluster_artifact is not None and "pipeline" in cluster_artifact:
        try:
            feature_cols = cluster_artifact.get("feature_cols", [
                "attendance_pct", "study_hours_per_week", "assignment_avg",
                "quiz_avg", "historical_score", "final_exam_score"
            ])
            for c in feature_cols:
                if c not in df_cluster_feat.columns:
                    df_cluster_feat[c] = 65.0
            raw_clusters = cluster_artifact["pipeline"].predict(df_cluster_feat[feature_cols].copy())
            profiles = cluster_artifact.get("cluster_profiles", [])
            arch_map = {
                p.get("cluster"): p.get("archetype_name", f"Cluster {p.get('cluster')}")
                for p in profiles
                if isinstance(p, dict) and p.get("cluster") is not None
            }
            cluster_list = [int(c) for c in raw_clusters]
            archetype_list = [arch_map.get(c, f"Cluster {c}") for c in cluster_list]
        except Exception as err:
            logger.warning(f"Error during batch cluster inference: {err}. Falling back to rule-based archetype.")
    if cluster_list is None or archetype_list is None:
        att_col = pd.to_numeric(df_cluster_feat["attendance_pct"], errors="coerce").fillna(75.0) if "attendance_pct" in df_cluster_feat.columns else pd.Series(75.0, index=df_cluster_feat.index)
        score_col = pd.to_numeric(df_cluster_feat["final_exam_score"], errors="coerce").fillna(65.0) if "final_exam_score" in df_cluster_feat.columns else pd.Series(65.0, index=df_cluster_feat.index)
        cluster_list = []
        archetype_list = []
        for s, a in zip(score_col, att_col):
            if s < 50.0 or a < 70.0:
                cluster_list.append(1)
                archetype_list.append("At-Risk / High Vulnerability")
            elif s >= 80.0 and a >= 85.0:
                cluster_list.append(2)
                archetype_list.append("Exemplary Achievers")
            else:
                cluster_list.append(0)
                archetype_list.append("Moderate / Consistent")

    res_df["predicted_marks"] = marks_list
    res_df["risk_tier"] = risk_list
    res_df["cluster_id"] = cluster_list
    res_df["archetype_name"] = archetype_list

    return res_df


_EXPLAIN_LABELS: Dict[str, str] = {
    "attendance_pct": "Attendance Rate",
    "assignment_avg": "Assignment Average",
    "quiz_avg": "Quiz Average",
    "historical_score": "Prior / Historical Score",
    "study_hours_per_week": "Weekly Study Hours",
    "past_failures": "Prior Course Backlogs",
}

_BASELINE_MEDIANS: Dict[str, float] = {
    "attendance_pct": 80.0,
    "assignment_avg": 70.0,
    "quiz_avg": 70.0,
    "historical_score": 70.0,
    "study_hours_per_week": 10.0,
    "past_failures": 0.0,
}


def explain_risk_prediction(
    student_profile: Union[Dict[str, Any], pd.DataFrame, pd.Series],
    model_or_pipeline: Optional[Any] = None,
    models_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Compute the Top 3 reasons driving a student's risk score using SHAP (when available
    and supported) or deterministic perturbation / feature-contribution analysis.
    """
    raw = _extract_raw_profile_dict(student_profile)
    risk_res = predict_risk(student_profile, models_dir=models_dir)
    pipeline = model_or_pipeline
    if pipeline is None:
        art = load_risk_model(models_dir)
        pipeline = art.get("pipeline") if isinstance(art, dict) else None

    df_feat = _prepare_student_df(student_profile)
    contributions: List[Dict[str, Any]] = []
    method = "perturbation"

    # Attempt SHAP if installed and pipeline exposes named_steps
    try:
        import shap  # type: ignore

        if pipeline is not None and hasattr(pipeline, "named_steps"):
            pre = pipeline.named_steps.get("preprocessor")
            clf = pipeline.named_steps.get("classifier") or pipeline.named_steps.get("model")
            if pre is not None and clf is not None:
                X_trans = pre.transform(df_feat)
                explainer = shap.TreeExplainer(clf)
                shap_vals = explainer.shap_values(X_trans)
                arr = np.asarray(shap_vals[0] if isinstance(shap_vals, list) else shap_vals).ravel()
                feat_names = list(pre.get_feature_names_out()) if hasattr(pre, "get_feature_names_out") else []
                for fname, sval in zip(feat_names, arr):
                    base_col = str(fname).split("__")[-1]
                    if base_col in _EXPLAIN_LABELS:
                        val = float(df_feat[base_col].iloc[0]) if base_col in df_feat.columns else 0.0
                        direction = "increasing_risk" if float(sval) > 0 else "decreasing_risk"
                        contributions.append(
                            {
                                "feature": base_col,
                                "label": _EXPLAIN_LABELS[base_col],
                                "value": round(val, 2),
                                "impact": round(abs(float(sval)), 4),
                                "direction": direction,
                                "explanation": (
                                    f"{_EXPLAIN_LABELS[base_col]} ({val:.1f}) is "
                                    f"{'adding upward pressure on' if direction == 'increasing_risk' else 'helping reduce'} risk."
                                ),
                            }
                        )
                if contributions:
                    method = "shap"
    except Exception:
        contributions = []

    # Perturbation / baseline-delta fallback
    if not contributions:
        for feat, label in _EXPLAIN_LABELS.items():
            if feat not in df_feat.columns:
                continue
            val = float(df_feat[feat].iloc[0])
            base = _BASELINE_MEDIANS[feat]
            if feat == "past_failures":
                signed_risk = (val - base) * 0.25
            elif feat == "attendance_pct":
                signed_risk = (base - val) / 25.0
            elif feat == "study_hours_per_week":
                signed_risk = (base - val) / 8.0
            else:
                signed_risk = (base - val) / 20.0

            direction = "increasing_risk" if signed_risk > 0.02 else "decreasing_risk"
            unit = "%" if feat in ("attendance_pct", "assignment_avg", "quiz_avg", "historical_score") else ""
            if direction == "increasing_risk":
                msg = f"{label} is {val:.1f}{unit} (below target {base:.0f}{unit}), signaling a focus area."
            else:
                msg = f"{label} is {val:.1f}{unit}, supporting stronger academic stability."
            contributions.append(
                {
                    "feature": feat,
                    "label": label,
                    "value": round(val, 2),
                    "impact": round(abs(signed_risk), 4),
                    "direction": direction,
                    "explanation": msg,
                }
            )

    contributions.sort(key=lambda x: x["impact"], reverse=True)
    return {
        "student_id": raw.get("student_id"),
        "risk_tier": risk_res.get("risk_tier", "Medium Risk"),
        "top_reasons": contributions[:3],
        "method": method,
        "decision_support_note": DECISION_SUPPORT_NOTE,
    }


def _normalize_risk_label(label: str) -> str:
    low = str(label or "").strip().lower()
    if "high" in low:
        return "High"
    if "med" in low or "mod" in low:
        return "Medium"
    if "low" in low:
        return "Low"
    raise ValueError(f"Invalid risk label '{label}'. Must be Low, Medium, or High.")


def record_risk_feedback(
    student_id: str,
    original_risk_label: str,
    reviewed_risk_label: str,
    action_type: str,
    reviewer_username: str,
    reviewer_role: str,
    reason_notes: str = "",
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Record an educator/admin confirmation or override of a student's ML risk label
    in `risk_feedback` and `audit_logs`.
    """
    role_clean = str(reviewer_role or "").strip()
    if role_clean not in ("Admin", "Teacher", "Faculty"):
        raise PermissionError("Only Admin or Teacher/Faculty roles may confirm or override risk flags.")

    sid = str(student_id or "").strip()
    if not sid:
        raise ValueError("student_id is required.")

    act = str(action_type or "").strip().lower()
    if act not in ("confirm", "override"):
        raise ValueError("action_type must be 'confirm' or 'override'.")

    orig = _normalize_risk_label(original_risk_label)
    rev = _normalize_risk_label(reviewed_risk_label)

    try:
        from src.db import get_connection, init_db, log_audit_event
    except ImportError:
        from db import get_connection, init_db, log_audit_event

    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO risk_feedback (
                student_id, original_risk_label, reviewed_risk_label,
                action_type, reviewer_username, reviewer_role, reason_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (sid, orig, rev, act, str(reviewer_username or "faculty"), role_clean, str(reason_notes or "")[:400]),
        )

    log_audit_event(
        actor_username=str(reviewer_username or "faculty"),
        actor_role=role_clean,
        action=f"Risk {act.capitalize()}",
        target=sid,
        details=f"{orig} -> {rev} | {str(reason_notes or '')[:120]}",
        db_path=db_path,
    )
    return {
        "ok": True,
        "student_id": sid,
        "original_risk_label": orig,
        "reviewed_risk_label": rev,
        "action_type": act,
        "reviewer_username": reviewer_username,
        "reviewer_role": role_clean,
    }


def list_risk_feedback(
    student_id: Optional[str] = None,
    limit: int = 100,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Return human-in-the-loop risk confirmations and overrides newest-first."""
    try:
        from src.db import get_connection, init_db, rows_to_dicts
    except ImportError:
        from db import get_connection, init_db, rows_to_dicts

    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        if student_id:
            cur.execute(
                "SELECT * FROM risk_feedback WHERE student_id = ? ORDER BY id DESC LIMIT ?",
                (str(student_id).strip(), max(1, int(limit))),
            )
        else:
            cur.execute(
                "SELECT * FROM risk_feedback ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            )
        return rows_to_dicts(cur)


def export_feedback_dataset(db_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Export confirmed/overridden risk feedback rows as a DataFrame for model retraining."""
    rows = list_risk_feedback(limit=5000, db_path=db_path)
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=[
            "id", "student_id", "original_risk_label", "reviewed_risk_label",
            "action_type", "reviewer_username", "reviewer_role", "reason_notes", "created_at",
        ]
    )
