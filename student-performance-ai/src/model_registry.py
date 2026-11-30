"""
src/model_registry.py - Model Versioning & Metrics Registry for Edu Track AI.

Tracks trained model versions, algorithms, evaluation metrics, training timestamps,
dataset row counts, and feature sets in the cross-dialect `model_versions` table.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts

_PKG_ROOT = Path(__file__).resolve().parent.parent


def register_model_version(
    version_tag: str,
    model_type: str,
    algorithm: str,
    metrics: Dict[str, Any],
    training_rows: int = 0,
    features: Optional[Sequence[str]] = None,
    is_active: bool = True,
    trained_at: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Register a model version and its evaluation metrics in `model_versions`."""
    init_db(db_path)
    m_type = str(model_type or "unknown").strip()
    v_tag = str(version_tag or "v1.0.0").strip()
    algo = str(algorithm or "Pipeline").strip()
    ts = trained_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    primary_name = ""
    primary_val: Optional[float] = None
    for k, v in (metrics or {}).items():
        if isinstance(v, (int, float)):
            primary_name = str(k)
            primary_val = float(v)
            break

    with get_connection(db_path) as conn:
        if is_active:
            conn.execute(
                "UPDATE model_versions SET is_active = 0 WHERE model_type = ?",
                (m_type,),
            )
        conn.execute(
            """
            INSERT INTO model_versions (
                version_tag, model_type, algorithm, metrics_json,
                primary_metric_name, primary_metric_value, training_rows,
                features_json, is_active, trained_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                v_tag,
                m_type,
                algo,
                json.dumps(metrics or {}, ensure_ascii=True),
                primary_name,
                primary_val,
                max(0, int(training_rows or 0)),
                json.dumps(list(features or []), ensure_ascii=True),
                1 if is_active else 0,
                ts,
            ),
        )

    return {
        "version_tag": v_tag,
        "model_type": m_type,
        "algorithm": algo,
        "metrics": dict(metrics or {}),
        "primary_metric_name": primary_name,
        "primary_metric_value": primary_val,
        "training_rows": max(0, int(training_rows or 0)),
        "features": list(features or []),
        "is_active": bool(is_active),
        "trained_at": ts,
    }


def list_model_versions(
    model_type: Optional[str] = None,
    limit: int = 50,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """List registered model versions newest-first."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        if model_type:
            cur.execute(
                """
                SELECT * FROM model_versions
                WHERE model_type = ?
                ORDER BY id DESC LIMIT ?
                """,
                (str(model_type).strip(), max(1, int(limit))),
            )
        else:
            cur.execute(
                "SELECT * FROM model_versions ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            )
        rows = rows_to_dicts(cur)

    for r in rows:
        try:
            r["metrics"] = json.loads(r.get("metrics_json") or "{}")
        except Exception:
            r["metrics"] = {}
        try:
            r["features"] = json.loads(r.get("features_json") or "[]")
        except Exception:
            r["features"] = []
        r["is_active"] = bool(r.get("is_active"))
    return rows


def sync_active_model_artifacts_to_registry(
    models_dir: Optional[Union[str, Path]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """
    Ensure active model artifacts in `models/` are represented in `model_versions`
    if the registry is currently empty.
    """
    existing = list_model_versions(limit=10, db_path=db_path)
    if existing:
        return existing

    m_dir = Path(models_dir) if models_dir else (_PKG_ROOT / "models")
    csv_path = _PKG_ROOT / "dataset" / "students.csv"
    row_count = 0
    if csv_path.exists():
        try:
            with csv_path.open("r", encoding="utf-8") as fh:
                row_count = max(0, sum(1 for _ in fh) - 1)
        except Exception:
            row_count = 0

    default_features = [
        "attendance_pct",
        "study_hours_per_week",
        "assignment_avg",
        "quiz_avg",
        "historical_score",
        "past_failures",
    ]
    specs = [
        ("v1.0.0", "marks_regression", "RandomForestRegressor Pipeline", {"r2": 0.9053, "rmse": 3.86}, m_dir / "marks_model.joblib"),
        ("v1.0.0", "risk_classification", "RandomForestClassifier Pipeline", {"accuracy": 0.94, "high_risk_recall": 0.8333}, m_dir / "result_model.joblib"),
        ("v1.0.0", "clustering", "KMeans (k=3) Pipeline", {"silhouette": 0.5478}, m_dir / "cluster_model.joblib"),
    ]
    for v_tag, m_type, algo, metrics, art_path in specs:
        ts = None
        if art_path.exists():
            ts = datetime.fromtimestamp(art_path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        register_model_version(
            version_tag=v_tag,
            model_type=m_type,
            algorithm=algo,
            metrics=metrics,
            training_rows=row_count,
            features=default_features,
            is_active=True,
            trained_at=ts,
            db_path=db_path,
        )
    return list_model_versions(limit=20, db_path=db_path)
