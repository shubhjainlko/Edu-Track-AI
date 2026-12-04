"""
tests/test_video_study_notes.py - YouTube Embeddable Tutorials & Video Study Notes Tests.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.integrations.youtube_client import (
    clear_youtube_cache,
    list_video_study_notes,
    search_youtube_lessons,
    upsert_video_study_note,
)


def test_youtube_search_offline_fallback_and_mocked_embeddable(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_youtube_cache()
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)

    fb = search_youtube_lessons("Dynamic Programming", subject="Algorithms", max_results=2)
    assert fb["ok"] is False
    assert fb["source"] == "fallback"
    assert len(fb["items"]) == 1
    assert "youtube.com/results" in fb["items"][0]["url"]

    monkeypatch.setenv("YOUTUBE_API_KEY", "fake-yt-key")

    def _mock_http_get(url, params=None, timeout=8):
        assert params["videoEmbeddable"] == "true"
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "items": [
                    {
                        "id": {"videoId": "abc123xyz"},
                        "snippet": {
                            "title": "DP Memoization &amp; Tabulation",
                            "channelTitle": "CS Academy",
                            "publishedAt": "2025-01-10T00:00:00Z",
                        },
                    }
                ]
            },
        )

    live = search_youtube_lessons("Dynamic Programming", subject="Algorithms", max_results=2, http_get=_mock_http_get)
    assert live["ok"] is True
    assert live["source"] == "youtube"
    assert live["items"][0]["video_id"] == "abc123xyz"
    assert live["items"][0]["embed_url"] == "https://www.youtube.com/embed/abc123xyz"
    assert live["items"][0]["title"] == "DP Memoization & Tabulation"


def test_video_study_notes_crud_and_user_isolation(tmp_path: Path) -> None:
    db_file = tmp_path / "video_notes.db"

    saved = upsert_video_study_note(
        user_email="Alice@Example.com",
        subject="Algorithms",
        topic="Dynamic Programming",
        video_id="abc123xyz",
        video_title="DP Memoization",
        watched=False,
        notes="Watch state-transition table at 08:20.",
        db_path=db_file,
    )
    assert saved["user_email"] == "alice@example.com"
    assert int(saved["watched"]) == 0

    # Upsert updates watched + notes cleanly on conflict
    updated = upsert_video_study_note(
        user_email="alice@example.com",
        subject="Algorithms",
        topic="Dynamic Programming",
        video_id="abc123xyz",
        video_title="DP Memoization",
        watched=True,
        notes="Mastered 1D -> 2D DP optimization!",
        db_path=db_file,
    )
    assert int(updated["watched"]) == 1
    assert "2D DP optimization" in updated["notes"]

    alice_notes = list_video_study_notes("alice@example.com", subject="Algorithms", db_path=db_file)
    assert len(alice_notes) == 1
    assert list_video_study_notes("bob@example.com", db_path=db_file) == []
