"""
src/integrations/youtube_client.py - YouTube Data API v3 Lesson Search for Edu Track AI.

Loads `YOUTUBE_API_KEY` safely from `.env`, environment variables, or `st.secrets`.
Never hardcodes API keys. Uses an in-memory TTL cache (3600s) and returns safe
fallback responses if the key is missing or an API/network error occurs.
"""

from __future__ import annotations

import html
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from urllib.parse import quote_plus

import requests

logger = logging.getLogger(__name__)

_YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
_CACHE_TTL_SECONDS = 3600
_YT_CACHE: Dict[Tuple[str, Optional[str], int], Tuple[float, Dict[str, Any]]] = {}


def _load_dotenv_if_available() -> None:
    """Load local .env file if python-dotenv is installed."""
    try:
        from dotenv import load_dotenv

        pkg_env = Path(__file__).resolve().parent.parent.parent / ".env"
        root_env = Path(__file__).resolve().parent.parent.parent.parent / ".env"
        if pkg_env.exists():
            load_dotenv(dotenv_path=pkg_env, override=False)
        elif root_env.exists():
            load_dotenv(dotenv_path=root_env, override=False)
        else:
            load_dotenv(override=False)
    except ImportError:
        pass


def resolve_youtube_api_key() -> Optional[str]:
    """
    Resolve `YOUTUBE_API_KEY` from `.env`, environment variables, or `st.secrets`.
    Returns None if not configured. Never logs or hardcodes the key.
    """
    _load_dotenv_if_available()
    env_key = os.getenv("YOUTUBE_API_KEY", "").strip()
    if env_key and env_key != "your_youtube_api_key_here":
        return env_key

    try:
        import streamlit as st

        sec_key = st.secrets.get("YOUTUBE_API_KEY", "")
        if isinstance(sec_key, str) and sec_key.strip() and sec_key.strip() != "your_youtube_api_key_here":
            return sec_key.strip()
    except Exception:
        pass

    return None


def clear_youtube_cache() -> None:
    """Clear the in-memory YouTube search cache."""
    _YT_CACHE.clear()


def _build_fallback_response(search_query: str, message: str) -> Dict[str, Any]:
    """Return a safe fallback payload with a direct YouTube search URL."""
    encoded = quote_plus(search_query or "computer science lecture")
    return {
        "ok": False,
        "source": "fallback",
        "message": message,
        "items": [
            {
                "title": f"Search YouTube Lessons: {search_query}",
                "video_id": "",
                "url": f"https://www.youtube.com/results?search_query={encoded}",
                "embed_url": "",
                "channel_title": "YouTube Educational Search",
                "published_at": "",
            }
        ],
    }


def search_youtube_lessons(
    query: str,
    subject: Optional[str] = None,
    max_results: int = 3,
    http_get: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Search YouTube Data API v3 for embeddable educational video lessons.

    Args:
        query: Topic or study query string.
        subject: Optional subject name to refine the educational search query.
        max_results: Maximum number of video results (clamped between 1 and 10).
        http_get: Optional HTTP GET callable (used for unit testing).

    Returns:
        Dict with keys: `ok` (bool), `source` ('youtube' | 'fallback'),
        `message` (str), and `items` (list of video dicts with `title`,
        `video_id`, `url`, `channel_title`, `published_at`).
    """
    clean_query = str(query or "").strip()
    clean_subject = str(subject).strip() if subject and str(subject).strip() else None
    bounded_max = max(1, min(int(max_results or 3), 10))

    if not clean_query:
        return _build_fallback_response(
            clean_subject or "study tutorial",
            "Enter a topic or question to search for educational video lessons.",
        )

    full_query = f"{clean_subject} {clean_query} lecture tutorial".strip() if clean_subject else f"{clean_query} tutorial"

    cache_key = (clean_query.lower(), clean_subject.lower() if clean_subject else None, bounded_max)
    now = time.time()
    cached = _YT_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _CACHE_TTL_SECONDS and http_get is None:
        return cached[1]

    api_key = resolve_youtube_api_key()
    if not api_key:
        return _build_fallback_response(
            full_query,
            "YouTube live search is in fallback mode (`YOUTUBE_API_KEY` is not configured).",
        )

    params = {
        "part": "snippet",
        "type": "video",
        "videoEmbeddable": "true",
        "q": full_query,
        "maxResults": bounded_max,
        "key": api_key,
    }

    try:
        from src.resilience import measure_latency
        getter = http_get or requests.get
        with measure_latency("api.youtube.search"):
            resp = getter(_YOUTUBE_SEARCH_URL, params=params, timeout=8)
            if hasattr(resp, "raise_for_status"):
                resp.raise_for_status()
            payload = resp.json() if hasattr(resp, "json") else {}

        raw_items = payload.get("items", []) if isinstance(payload, dict) else []
        formatted: List[Dict[str, str]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            vid_id = str((item.get("id") or {}).get("videoId", "")).strip()
            snippet = item.get("snippet") or {}
            if not vid_id:
                continue
            formatted.append(
                {
                    "title": html.unescape(str(snippet.get("title") or "Educational Video Lesson").strip()),
                    "video_id": vid_id,
                    "url": f"https://www.youtube.com/watch?v={vid_id}",
                    "embed_url": f"https://www.youtube.com/embed/{vid_id}",
                    "channel_title": html.unescape(str(snippet.get("channelTitle") or "YouTube").strip()),
                    "published_at": str(snippet.get("publishedAt") or "").strip(),
                }
            )

        if not formatted:
            return _build_fallback_response(
                full_query,
                "No embeddable YouTube lessons matched that query; showing direct search link.",
            )

        result: Dict[str, Any] = {
            "ok": True,
            "source": "youtube",
            "message": "",
            "items": formatted,
        }
        if http_get is None:
            _YT_CACHE[cache_key] = (now, result)
        return result
    except Exception as err:
        logger.warning("YouTube API search failed safely: %s", type(err).__name__)
        return _build_fallback_response(
            full_query,
            "Live YouTube search is temporarily unavailable; showing direct search link.",
        )


def upsert_video_study_note(
    user_email: str,
    subject: str,
    topic: str,
    video_id: str,
    video_title: str,
    watched: bool = False,
    notes: str = "",
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Save or update watched status and personal revision notes for a YouTube tutorial."""
    try:
        from src.db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict
    except ImportError:
        from db import DEFAULT_DB_PATH, get_connection, init_db, row_to_dict

    target_db = DEFAULT_DB_PATH if db_path is None else db_path
    email_clean = str(user_email or "local_learner").strip().lower() or "local_learner"
    vid_clean = str(video_id or "").strip()
    if not vid_clean:
        raise ValueError("video_id is required to save video study notes.")

    init_db(target_db)
    sql = """
    INSERT INTO video_study_notes (
        user_email, subject, topic, video_id, video_title, watched, notes
    ) VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(user_email, video_id) DO UPDATE SET
        subject = excluded.subject,
        topic = excluded.topic,
        video_title = excluded.video_title,
        watched = excluded.watched,
        notes = excluded.notes,
        updated_at = CURRENT_TIMESTAMP;
    """
    with get_connection(target_db) as conn:
        cur = conn.cursor()
        cur.execute(
            sql,
            (
                email_clean,
                str(subject or "General").strip() or "General",
                str(topic or "").strip(),
                vid_clean,
                str(video_title or "").strip()[:200],
                1 if watched else 0,
                str(notes or "").strip()[:2000],
            ),
        )
        cur.execute(
            "SELECT * FROM video_study_notes WHERE user_email = ? AND video_id = ? LIMIT 1;",
            (email_clean, vid_clean),
        )
        return row_to_dict(cur.fetchone(), cursor=cur)


def list_video_study_notes(
    user_email: str,
    subject: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """List saved video watched states and revision notes scoped to `user_email`."""
    try:
        from src.db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
    except ImportError:
        from db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts

    target_db = DEFAULT_DB_PATH if db_path is None else db_path
    email_clean = str(user_email or "local_learner").strip().lower() or "local_learner"
    init_db(target_db)

    with get_connection(target_db) as conn:
        cur = conn.cursor()
        if subject and str(subject).strip():
            cur.execute(
                "SELECT * FROM video_study_notes WHERE user_email = ? AND subject = ? ORDER BY updated_at DESC, id DESC;",
                (email_clean, str(subject).strip()),
            )
        else:
            cur.execute(
                "SELECT * FROM video_study_notes WHERE user_email = ? ORDER BY updated_at DESC, id DESC;",
                (email_clean,),
            )
        return rows_to_dicts(cur.fetchall(), cursor=cur)
