"""
tests/test_creator_monitor.py - Creator-Only Login Activity & User Audit Monitor Tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.auth import (
    authenticate_email_learner,
    authorize_email_account,
    build_nav_groups_for_user,
    get_creator_email,
    get_login_audit_summary,
    is_creator_user,
    list_login_events,
    record_login_event,
    register_email_learner,
)


def test_login_event_logging_filters_and_summary(tmp_path: Path) -> None:
    db_file = tmp_path / "creator_audit.db"

    register_email_learner(
        full_name="Aarav Mehta",
        email="aarav@example.com",
        password="StudyPass#2026",
        target_goal="Semester Exams",
        db_path=db_file,
    )

    # Successful email sign-in logs SUCCESS
    ok_user = authenticate_email_learner("aarav@example.com", "StudyPass#2026", db_path=db_file)
    assert ok_user is not None

    # Failed email sign-in logs FAILED
    bad_user = authenticate_email_learner("aarav@example.com", "WrongPassword!", db_path=db_file)
    assert bad_user is None

    # Demo launch logs demo mode SUCCESS
    record_login_event(
        email="demo@edutrack.ai",
        user_name="Demo Learner",
        status="SUCCESS",
        login_mode="demo",
        db_path=db_file,
    )

    all_events = list_login_events(db_path=db_file)
    assert len(all_events) == 3

    failed_only = list_login_events(status_filter="FAILED", db_path=db_file)
    assert len(failed_only) == 1
    assert failed_only[0]["email"] == "aarav@example.com"
    assert failed_only[0]["login_mode"] == "email"

    demo_only = list_login_events(mode_filter="demo", db_path=db_file)
    assert len(demo_only) == 1
    assert demo_only[0]["email"] == "demo@edutrack.ai"

    searched = list_login_events(search_query="Mehta", db_path=db_file)
    assert len(searched) == 1
    assert searched[0]["status"] == "SUCCESS"

    # Ensure no plaintext passwords appear anywhere in login_events
    for ev in all_events:
        assert "StudyPass#2026" not in str(ev)
        assert "WrongPassword!" not in str(ev)

    summary = get_login_audit_summary(db_path=db_file)
    assert summary["total_registered_emails"] == 1
    assert summary["total_logins_today"] == 2
    assert summary["failed_logins_today"] == 1
    assert summary["total_events"] == 3


def test_creator_only_visibility_and_nav_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREATOR_EMAIL", "owner@edutrack.ai")
    assert get_creator_email() == "owner@edutrack.ai"

    creator = {"email": "OWNER@edutrack.ai", "username": "owner@edutrack.ai", "role": "Learner"}
    regular = {"email": "student@example.com", "username": "student@example.com", "role": "Learner"}
    demo = {"email": "owner@edutrack.ai", "username": "owner@edutrack.ai", "role": "Learner", "workspace_mode": "demo"}

    assert is_creator_user(creator) is True
    assert is_creator_user(regular) is False
    assert is_creator_user(demo) is False
    assert is_creator_user(None) is False

    creator_pages = [page for _, items in build_nav_groups_for_user(creator) for page, _ in items]
    regular_pages = [page for _, items in build_nav_groups_for_user(regular) for page, _ in items]

    assert "Creator Monitor" in creator_pages
    assert "Creator Monitor" not in regular_pages

    app_src = (PKG_ROOT / "app.py").read_text(encoding="utf-8")
    assert "Creator Monitor" in app_src
    assert "is_creator_user" in app_src


def test_authorize_email_account_creates_and_authenticates_user(tmp_path: Path) -> None:
    db_file = tmp_path / "creator_authorize.db"

    created = authorize_email_account(
        full_name="Priya Nair",
        email="Priya.Nair@Example.com",
        password="Approved#2026",
        target_goal="Placements / Coding Interviews",
        db_path=db_file,
    )
    assert created["email"] == "priya.nair@example.com"
    assert created["full_name"] == "Priya Nair"

    authed = authenticate_email_learner("priya.nair@example.com", "Approved#2026", db_path=db_file)
    assert authed is not None
    assert authed["email"] == "priya.nair@example.com"

    with pytest.raises(ValueError, match="already exists"):
        authorize_email_account(
            full_name="Priya Duplicate",
            email="priya.nair@example.com",
            password="AnotherPass#2026",
            db_path=db_file,
        )
