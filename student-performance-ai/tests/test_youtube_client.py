"""Tests for YouTube Data API v3 lesson search and chatbot/recommendation integration."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.integrations.youtube_client import (
    clear_youtube_cache,
    resolve_youtube_api_key,
    search_youtube_lessons,
)
from ui.chatbot import _augment_with_youtube, should_include_youtube_lessons


def test_resolve_youtube_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing YOUTUBE_API_KEY should return None safely."""
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    monkeypatch.setattr("src.integrations.youtube_client._load_dotenv_if_available", lambda: None)
    assert resolve_youtube_api_key() is None


def test_resolve_youtube_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configured YOUTUBE_API_KEY should be returned stripped."""
    monkeypatch.setenv("YOUTUBE_API_KEY", "  yt-key-999  ")
    assert resolve_youtube_api_key() == "yt-key-999"


def test_search_youtube_lessons_fallback_when_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without YOUTUBE_API_KEY, search_youtube_lessons returns a safe fallback search link."""
    clear_youtube_cache()
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    monkeypatch.setattr("src.integrations.youtube_client._load_dotenv_if_available", lambda: None)

    res = search_youtube_lessons(query="Binary Search Trees", subject="Data Structures", max_results=3)
    assert res["ok"] is False
    assert res["source"] == "fallback"
    assert len(res["items"]) == 1
    assert "youtube.com/results?search_query=" in res["items"][0]["url"]


def test_search_youtube_lessons_mocked_api_formatting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked YouTube Data API v3 payload is formatted cleanly into lesson dicts."""
    clear_youtube_cache()
    monkeypatch.setenv("YOUTUBE_API_KEY", "mock-yt-key")

    captured_params: dict[str, object] = {}

    def _fake_get(url: str, params: dict[str, object], timeout: int = 8) -> SimpleNamespace:
        assert "googleapis.com/youtube/v3/search" in url
        captured_params.update(params)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "items": [
                    {
                        "id": {"videoId": "abc123XYZ"},
                        "snippet": {
                            "title": "Binary Trees &amp; Traversals",
                            "channelTitle": "MIT OpenCourseWare",
                            "publishedAt": "2024-02-10T12:00:00Z",
                        },
                    },
                    {
                        "id": {"videoId": "def456UVW"},
                        "snippet": {
                            "title": "BST Insertion Explained",
                            "channelTitle": "CS Dojo",
                            "publishedAt": "2024-05-01T09:30:00Z",
                        },
                    },
                ]
            },
        )

    res = search_youtube_lessons(
        query="Binary Search Trees",
        subject="Data Structures",
        max_results=3,
        http_get=_fake_get,
    )
    assert res["ok"] is True
    assert res["source"] == "youtube"
    assert captured_params["part"] == "snippet"
    assert captured_params["type"] == "video"
    assert captured_params["videoEmbeddable"] == "true"
    assert len(res["items"]) == 2
    first = res["items"][0]
    assert first["title"] == "Binary Trees & Traversals"
    assert first["video_id"] == "abc123XYZ"
    assert first["url"] == "https://www.youtube.com/watch?v=abc123XYZ"
    assert first["channel_title"] == "MIT OpenCourseWare"
    assert first["published_at"] == "2024-02-10T12:00:00Z"


def test_search_youtube_lessons_network_error_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Network or quota exceptions fall back cleanly without crashing."""
    clear_youtube_cache()
    monkeypatch.setenv("YOUTUBE_API_KEY", "mock-yt-key")

    def _failing_get(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("Quota exceeded")

    res = search_youtube_lessons(
        query="Operating Systems Deadlocks",
        max_results=2,
        http_get=_failing_get,
    )
    assert res["ok"] is False
    assert res["source"] == "fallback"
    assert len(res["items"]) == 1


def test_chatbot_youtube_scoping_respects_enable_flag() -> None:
    """Login/Admin chatbots (enable_youtube_resources=False) must not trigger YouTube augmentation."""
    assert should_include_youtube_lessons("Can you share a video lecture on normalization?") is True
    assert should_include_youtube_lessons("How do I reset my password?") is False

    ctx, items = _augment_with_youtube(
        "Share a video lecture on normalization",
        "Login FAQ context",
        enable_youtube_resources=False,
    )
    assert ctx == "Login FAQ context"
    assert items == []


def test_seed_risk_test_students_stu216_to_stu221(tmp_path: Path) -> None:
    """Verify STU216-STU221, Mid-Sem/End-Sem/CCA marks, attendance, and STU216 argon2id login seed idempotently."""
    from dataset.generate_cluster_cohort import (
        build_combined_cluster_cohort_df,
        build_risk_test_students_df,
        seed_risk_test_students,
    )
    from src.db import get_connection

    risk_df = build_risk_test_students_df()
    assert len(risk_df) == 6
    assert list(risk_df["student_id"]) == ["STU216", "STU217", "STU218", "STU219", "STU220", "STU221"]
    assert len(build_combined_cluster_cohort_df()) == 21

    db_file = tmp_path / "risk_test.db"
    res1 = seed_risk_test_students(db_path=db_file)
    res2 = seed_risk_test_students(db_path=db_file)

    assert res1["students_seeded"] == 6
    assert res1["marks_seeded"] == 18
    assert res1["attendance_seeded"] == 120
    # Second run is idempotent for attendance rows
    assert res2["attendance_seeded"] == 0

    with get_connection(db_file) as conn:
        user_row = conn.execute(
            "SELECT username, role, student_id, password_hash FROM users WHERE username = ?",
            ("ishaan.verma@edutrack.local",),
        ).fetchone()
        assert user_row is not None
        assert user_row["role"] == "Student"
        assert user_row["student_id"] == "STU216"
        assert str(user_row["password_hash"]).startswith(("$argon2id$", "$scrypt_fallback$"))


def test_audit_log_recording_and_listing(tmp_path: Path) -> None:
    """Verify Admin and Faculty actions are persisted to and read from SQLite audit_logs."""
    from src.db import list_audit_logs, log_audit_event

    db_file = tmp_path / "audit_test.db"
    row_id = log_audit_event(
        actor_username="teacher.sec@edutrack.local",
        actor_role="Teacher",
        action="Save Mid-Sem Marks",
        target="STU216 / CS401",
        details="Score: 46.0/100.0",
        db_path=db_file,
    )
    assert row_id >= 1
    logs = list_audit_logs(limit=10, db_path=db_file)
    assert len(logs) == 1
    assert logs[0]["actor_username"] == "teacher.sec@edutrack.local"
    assert logs[0]["action"] == "Save Mid-Sem Marks"
    assert logs[0]["target"] == "STU216 / CS401"
