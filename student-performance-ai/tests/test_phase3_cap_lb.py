"""Phase 3 (CAP Theorem, Partition Tolerance & Load Balancing) pytest suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cap_policy import evaluate_partition_mode
from src.db import get_pool_config, get_sqlalchemy_engine


def test_cap_partition_policy_cp_vs_ap() -> None:
    """Verify CP rejects unsafe writes during partition while AP serves cached reads."""
    # Normal operation
    normal_write = evaluate_partition_mode("marks_write", is_partitioned=False, cache_available=False)
    assert normal_write["mode"] == "CP"
    assert normal_write["allowed"] is True
    assert normal_write["action"] == "allow"

    # Partitioned CP operations reject unsafe writes even if cache exists
    for cp_op in ("auth_login", "marks_write", "attendance_write", "audit_write"):
        res = evaluate_partition_mode(cp_op, is_partitioned=True, cache_available=True)
        assert res["mode"] == "CP"
        assert res["allowed"] is False
        assert res["stale"] is False
        assert res["action"] == "reject_503"

    # Partitioned AP operations serve cached/stale reads when cache_available=True
    ap_cached = evaluate_partition_mode("dashboard_read", is_partitioned=True, cache_available=True)
    assert ap_cached["mode"] == "AP"
    assert ap_cached["allowed"] is True
    assert ap_cached["stale"] is True
    assert ap_cached["action"] == "serve_cached"

    # Partitioned AP without cache rejects cleanly
    ap_nocache = evaluate_partition_mode("recommendations_read", is_partitioned=True, cache_available=False)
    assert ap_nocache["allowed"] is False
    assert ap_nocache["action"] == "reject_503"


def test_pool_config_and_deploy_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sqlalchemy")
    """Verify SQLAlchemy pool config, SQLite engine creation, and LB/Locust artifacts."""
    monkeypatch.setenv("DB_POOL_SIZE", "8")
    monkeypatch.setenv("DB_MAX_OVERFLOW", "16")
    cfg = get_pool_config()
    assert cfg["pool_pre_ping"] is True
    assert cfg["pool_size"] == 8
    assert cfg["max_overflow"] == 16

    sqlite_file = tmp_path / "pool_test.db"
    engine = get_sqlalchemy_engine(custom_path=sqlite_file)
    assert engine is not None

    cap_doc = ROOT_DIR / "deploy" / "CAP_AND_SCALING.md"
    nginx_conf = ROOT_DIR / "deploy" / "nginx_lb.conf"
    locust_file = ROOT_DIR / "load_tests" / "locustfile.py"
    assert cap_doc.exists() and "CP" in cap_doc.read_text(encoding="utf-8")
    assert nginx_conf.exists() and "ip_hash" in nginx_conf.read_text(encoding="utf-8")
    assert locust_file.exists() and "EduTrackUser" in locust_file.read_text(encoding="utf-8")
