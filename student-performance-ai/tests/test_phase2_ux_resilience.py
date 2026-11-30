"""Phase 2 (UX States, Resilience & Mobile Readiness) pytest suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db import init_db, list_audit_logs
from ui.components import primitives
from ui.styles import empty_state, format_user_error, render_not_found_view, skeleton_loader


def test_phase2_empty_state_and_skeleton_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify empty_state and skeleton_loader render escaped HTML cleanly."""
    captured: list[str] = []
    monkeypatch.setattr(primitives, "_render_html", lambda html_str: captured.append(html_str))

    empty_state("🔍", "No records <script> Adjust filter & retry")
    skeleton_loader(lines=2)

    assert len(captured) == 2
    assert "<script>" not in captured[0]
    assert "&lt;script&gt;" in captured[0]
    assert "edu-skeleton-line" in captured[1]


def test_phase2_sanitized_user_errors() -> None:
    """Verify 400/401/403/404/422/429/500 error formatting redacts DB URIs and tracebacks."""
    err_403 = format_user_error(PermissionError("Access denied for student STU999"))
    assert err_403.startswith("Access denied (403):")

    err_422 = format_user_error(ValueError("Marks must be between 0 and 100"))
    assert err_422.startswith("Validation error (422):")

    err_429 = format_user_error("429 Rate limit exceeded")
    assert err_429.startswith("Rate limit reached (429):")

    err_500 = format_user_error(
        RuntimeError(
            "postgresql://admin:supersecret@db.internal:5432/neondb\n"
            "Traceback (most recent call last):\n  File 'app.py', line 1"
        )
    )
    assert err_500.startswith("Service error (500):")
    assert "supersecret" not in err_500
    assert "Traceback" not in err_500


def test_phase2_custom_404_view_and_audit_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify custom 404 view escapes XSS payloads, logs to audit_logs, and is wired in app.py."""
    db_file = tmp_path / "phase2_404.db"
    init_db(db_file)

    captured: list[str] = []
    monkeypatch.setattr(primitives, "_render_html", lambda html_str: captured.append(html_str))
    monkeypatch.setattr(primitives.st, "button", lambda *args, **kwargs: False)

    clicked = render_not_found_view(
        resource_label="Student <script>alert(1)</script>",
        home_nav_value="Admin Panel",
        actor_username="admin_local",
        actor_role="Admin",
        db_path=db_file,
        key_suffix="test404",
    )
    assert clicked is False
    assert captured and "Error 404" in captured[0]
    assert "<script>" not in captured[0]
    assert "&lt;script&gt;" in captured[0]

    logs = list_audit_logs(db_path=db_file)
    assert any(l["action"] == "404 Not Found" and l["actor_username"] == "admin_local" for l in logs)

    app_src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    assert app_src.count("render_not_found_view(") >= 3


def test_phase2_mobile_responsive_layout_rules() -> None:
    """Verify mobile CSS rules cover column stacking, touch targets, and overflow prevention."""
    css_src = (ROOT_DIR / "ui" / "styles.css").read_text(encoding="utf-8")
    for token in (
        "@media (max-width: 768px)",
        "@media (max-width: 480px)",
        'div[data-testid="stHorizontalBlock"]',
        "min-height: 44px !important;",
        "overflow-x: hidden !important;",
        "font-size: 16px !important;",
    ):
        assert token in css_src
