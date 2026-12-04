"""
tests/test_email_login_ui.py - Email Authentication & Anti-Leak Login UI Tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.auth import (
    DEFAULT_DEMO_LEARNER_EMAIL,
    DEFAULT_DEMO_LEARNER_PASSWORD,
    authenticate_email_learner,
    register_email_learner,
    seed_demo_learner_account,
    validate_email_address,
)
from src.db import get_connection
from src.learner_profile import get_or_create_learner_profile
from ui.login_page import build_login_hero_html, get_daily_motivation_quote


def test_email_validation_accepts_valid_and_rejects_invalid() -> None:
    assert validate_email_address("  Student.One@Example.COM ") == "student.one@example.com"
    for bad in ("", "not-an-email", "user@", "@domain.com", "a@b"):
        with pytest.raises(ValueError):
            validate_email_address(bad)


def test_email_signup_login_and_wrong_password_rejection(tmp_path: Path) -> None:
    db_file = tmp_path / "email_auth.db"

    created = register_email_learner(
        full_name="Shubham Verma",
        email="Shubham@Example.com",
        password="StudyStrong#2026",
        target_goal="GATE / Competitive Exam",
        db_path=db_file,
    )
    assert created["email"] == "shubham@example.com"
    assert created["role"] == "Learner"

    # Verify Argon2id hash stored in DB (no plaintext password)
    with get_connection(db_file) as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE username = ?;", ("shubham@example.com",)).fetchone()
    assert row is not None
    assert str(row["password_hash"]).startswith(("$argon2id$", "$scrypt_fallback$"))

    # Verify personal study profile initialized with chosen goal
    prof = get_or_create_learner_profile("shubham@example.com", db_path=db_file, seed_starter_subjects=False)
    assert prof["target_goal"] == "GATE / Competitive Exam"

    # Duplicate email registration rejected cleanly
    with pytest.raises(ValueError, match="already exists"):
        register_email_learner(
            full_name="Duplicate User",
            email="shubham@example.com",
            password="AnotherPass#2026",
            db_path=db_file,
        )

    # Valid email login succeeds (case-insensitive)
    authed = authenticate_email_learner("SHUBHAM@example.com", "StudyStrong#2026", db_path=db_file)
    assert authed is not None
    assert authed["email"] == "shubham@example.com"

    # Wrong password and oversized password rejected
    assert authenticate_email_learner("shubham@example.com", "WrongPassword!", db_path=db_file) is None
    assert authenticate_email_learner("shubham@example.com", "A" * 200, db_path=db_file) is None

    with pytest.raises(ValueError, match="128"):
        register_email_learner(
            full_name="Too Long Pwd",
            email="longpwd@example.com",
            password="A" * 129,
            db_path=db_file,
        )


def test_unauthenticated_login_ui_has_zero_directory_or_model_leaks() -> None:
    hero_html = build_login_hero_html()
    quote, tip = get_daily_motivation_quote()
    assert quote and tip
    assert "EduTrack AI" in hero_html
    assert "Study smarter." in hero_html
    assert "Stress less." in hero_html
    assert "Daily plan" in hero_html
    assert "Weak-topic radar" in hero_html
    assert "AI coach" in hero_html
    assert "Today's focus" in hero_html
    assert "Streak" in hero_html
    assert "Coach says" in hero_html

    login_ui_src = (PKG_ROOT / "ui" / "login_page.py").read_text(encoding="utf-8")
    app_src = (PKG_ROOT / "app.py").read_text(encoding="utf-8")
    root_app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")

    assert 'initial_sidebar_state="collapsed"' in app_src
    assert "render_email_login_page" in app_src

    for surface in (hero_html, login_ui_src, root_app_src):
        for forbidden in ("Dataset Directory", "Models Directory", "System Readiness", ".pkl", ".joblib", "C:\\Users\\"):
            assert forbidden not in surface

    assert "Try instant demo" in login_ui_src
    assert "#38bdf8" in login_ui_src
    assert "#ffffff" in login_ui_src


def test_seed_demo_learner_account_idempotent_and_authenticates(tmp_path: Path) -> None:
    db_file = tmp_path / "demo_seed.db"

    first = seed_demo_learner_account(db_path=db_file)
    assert first["status"] == "seeded"
    assert first["email"] == DEFAULT_DEMO_LEARNER_EMAIL

    second = seed_demo_learner_account(db_path=db_file)
    assert second["status"] == "already_exists"
    assert second["email"] == DEFAULT_DEMO_LEARNER_EMAIL

    authed = authenticate_email_learner(
        DEFAULT_DEMO_LEARNER_EMAIL,
        DEFAULT_DEMO_LEARNER_PASSWORD,
        db_path=db_file,
    )
    assert authed is not None
    assert authed["email"] == "demo@edutrack.ai"
