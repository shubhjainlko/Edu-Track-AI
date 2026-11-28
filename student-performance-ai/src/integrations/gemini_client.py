"""
src/integrations/gemini_client.py - Gemini API Client Integration for Edu Track AI.

Loads GEMINI_API_KEY safely from `.env` (via python-dotenv), environment variables,
or Streamlit secrets without ever hardcoding keys. Uses the `google-genai` SDK
and returns safe fallback guidance if the key is missing or an API error occurs.
"""

import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gemini-2.5-flash"
_CLIENT_CACHE: Dict[str, Any] = {}


def _get_cached_genai_client(api_key: str) -> Any:
    """Reuse a single google.genai.Client instance per API key."""
    cached = _CLIENT_CACHE.get(api_key)
    if cached is not None:
        return cached
    from google import genai
    client = genai.Client(api_key=api_key)
    _CLIENT_CACHE[api_key] = client
    return client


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


def resolve_gemini_api_key() -> Optional[str]:
    """
    Resolve `GEMINI_API_KEY` (with fallback to `GOOGLE_API_KEY`) from `.env`,
    environment variables, or `st.secrets`. Returns None if not configured.
    Never logs or hardcodes the key.
    """
    _load_dotenv_if_available()
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env_key = os.getenv(env_name, "").strip()
        if env_key and env_key != "your_gemini_api_key_here":
            return env_key

    try:
        import streamlit as st
        for sec_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            sec_key = st.secrets.get(sec_name, "")
            if isinstance(sec_key, str) and sec_key.strip() and sec_key.strip() != "your_gemini_api_key_here":
                return sec_key.strip()
    except Exception:
        pass

    return None


def generate_assistant_reply(
    prompt: str,
    system_instruction: str,
    history: Optional[List[Dict[str, str]]] = None,
    context_summary: Optional[str] = None,
    model_name: Optional[str] = None,
    client_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """
    Generate a role-scoped assistant reply using the `google-genai` SDK.

    Args:
        prompt: User question/message.
        system_instruction: Role-scoped system prompt enforcing privacy & decision-support framing.
        history: Optional list of prior turns (`[{"role": "user"|"assistant", "content": "..."}]`).
        context_summary: Optional non-sensitive scoped context string.
        model_name: Optional Gemini model override (defaults to GEMINI_MODEL or gemini-2.5-flash).
        client_factory: Optional callable(api_key) -> genai.Client for testing.

    Returns:
        Dict with keys: `ok` (bool), `text` (str), `source` ('gemini' | 'fallback').
    """
    user_prompt = str(prompt or "").strip()
    if not user_prompt:
        return {
            "ok": False,
            "text": "Please enter a question so I can assist you.",
            "source": "fallback",
        }

    api_key = resolve_gemini_api_key()
    if not api_key:
        return {
            "ok": False,
            "text": (
                "Gemini assistant is running in offline fallback mode (`GEMINI_API_KEY` is not configured). "
                "Add `GEMINI_API_KEY` to `.env` or `.streamlit/secrets.toml` to enable live AI responses."
            ),
            "source": "fallback",
        }

    try:
        from google.genai import types

        if client_factory is not None:
            client = client_factory(api_key)
        else:
            client = _get_cached_genai_client(api_key)

        model = model_name or os.getenv("GEMINI_MODEL", _DEFAULT_MODEL)

        # Build concise conversation prompt
        parts: List[str] = []
        if context_summary and str(context_summary).strip():
            parts.append(f"Scoped Context:\n{str(context_summary).strip()}")
        if history:
            recent_turns = history[-6:]
            transcript = "\n".join(
                f"{t.get('role', 'user').capitalize()}: {t.get('content', '')}"
                for t in recent_turns
                if t.get("content")
            )
            if transcript:
                parts.append(f"Recent Conversation:\n{transcript}")
        parts.append(f"Current User Question:\n{user_prompt}")

        full_prompt = "\n\n".join(parts)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction.strip(),
            temperature=0.4,
        )
        response = client.models.generate_content(
            model=model,
            contents=full_prompt,
            config=config,
        )
        reply_text = getattr(response, "text", None)
        if not reply_text or not str(reply_text).strip():
            return {
                "ok": False,
                "text": "The assistant returned an empty response. Please try rephrasing your question.",
                "source": "fallback",
            }
        return {"ok": True, "text": str(reply_text).strip(), "source": "gemini"}
    except Exception as err:
        logger.warning("Gemini API call failed safely: %s", type(err).__name__)
        return {
            "ok": False,
            "text": (
                "Live Gemini responses are temporarily unavailable. "
                "Please continue using the built-in analytics, study planner, and reports."
            ),
            "source": "fallback",
        }
