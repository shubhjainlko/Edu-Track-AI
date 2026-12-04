"""
tests/test_high_concurrency_load.py - High-Concurrency (1,000-User Burst) Verification Tests.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.db import get_connection, get_pool_config, init_db
from src.learner_profile import get_or_create_learner_profile, list_personal_subjects
from src.security.rate_limit import SlidingWindowRateLimiter


def test_postgres_pool_config_supports_high_concurrency() -> None:
    cfg = get_pool_config()
    assert cfg["pool_pre_ping"] is True
    assert cfg["pool_size"] >= 20
    assert cfg["max_overflow"] >= 40


def test_1000_concurrent_db_logins_and_profile_reads(tmp_path: Path) -> None:
    db_file = tmp_path / "concurrency_1000.db"
    init_db(db_file)
    get_or_create_learner_profile("shared_learner", full_name="Load Test User", db_path=db_file)

    with get_connection(db_file) as conn:
        mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
        assert str(mode_row[0]).lower() == "wal"

    def _simulate_user_session(idx: int) -> bool:
        init_db(db_file)
        prof = get_or_create_learner_profile("shared_learner", db_path=db_file, seed_starter_subjects=False)
        subjs = list_personal_subjects("shared_learner", db_path=db_file)
        return prof["profile_key"] == "shared_learner" and len(subjs) >= 4

    with ThreadPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(_simulate_user_session, i) for i in range(1000)]
        results = [f.result() for f in as_completed(futures)]

    assert len(results) == 1000
    assert all(results)


def test_rate_limiter_prunes_stale_buckets_under_2500_unique_users() -> None:
    limiter = SlidingWindowRateLimiter()
    for i in range(2500):
        dec = limiter.check(f"user_{i}@example.com", max_calls=5, window_seconds=1.0, now_ts=100.0)
        assert dec.allowed is True

    # Advance past window so stale buckets are pruned when > 2000 buckets exist
    dec2 = limiter.check("fresh_user@example.com", max_calls=5, window_seconds=1.0, now_ts=105.0)
    assert dec2.allowed is True
    assert len(limiter._buckets) < 500


def test_concurrent_ml_model_cache_sharing(tmp_path: Path) -> None:
    from src.prediction import clear_model_cache, load_all_models

    clear_model_cache()
    with ThreadPoolExecutor(max_workers=16) as pool:
        bundles = list(pool.map(lambda _: load_all_models(), range(100)))

    assert len(bundles) == 100
    first_id = id(bundles[0])
    assert all(id(b) == first_id for b in bundles)
