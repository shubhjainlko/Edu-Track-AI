"""
src/integrations/gemini_client.py - Gemini API Client Integration for Edu Track AI.

Loads GEMINI_API_KEY safely from `.env` (via python-dotenv), environment variables,
or Streamlit secrets without ever hardcoding keys. Uses the `google-genai` SDK
and returns safe fallback guidance if the key is missing or an API error occurs.
"""

import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gemini-2.5-flash"
_CLIENT_CACHE: Dict[str, Any] = {}
_GEMINI_CACHE_TTL_SECONDS = 300
_GEMINI_CACHE: Dict[Tuple[str, str, str, str], Tuple[float, Dict[str, Any]]] = {}


def clear_gemini_cache() -> None:
    """Clear the in-memory Gemini response TTL cache."""
    _GEMINI_CACHE.clear()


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
        try:
            from google.genai import types
        except ImportError:
            types = None

        if client_factory is not None:
            client = client_factory(api_key)
        else:
            client = _get_cached_genai_client(api_key)

        model = model_name or os.getenv("GEMINI_MODEL", _DEFAULT_MODEL)
        cache_key = (
            str(model),
            user_prompt,
            system_instruction.strip(),
            str(context_summary or "").strip(),
        )
        now_ts = time.time()
        if client_factory is None and not history:
            cached_entry = _GEMINI_CACHE.get(cache_key)
            if cached_entry and (now_ts - cached_entry[0]) < _GEMINI_CACHE_TTL_SECONDS:
                return dict(cached_entry[1])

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
        config = (
            types.GenerateContentConfig(
                system_instruction=system_instruction.strip(),
                temperature=0.4,
            )
            if types is not None
            else {"system_instruction": system_instruction.strip(), "temperature": 0.4}
        )
        from src.resilience import measure_latency
        with measure_latency("api.gemini.generate_content"):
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
        result = {"ok": True, "text": str(reply_text).strip(), "source": "gemini"}
        if client_factory is None and not history:
            _GEMINI_CACHE[cache_key] = (now_ts, dict(result))
        return result
    except Exception as err:
        err_str = f"{type(err).__name__}: {err}".lower()
        logger.warning("Gemini API call failed safely: %s", type(err).__name__)
        if "429" in err_str or "resourceexhausted" in err_str or "rate limit" in err_str or "quota" in err_str:
            return {
                "ok": False,
                "rate_limited": True,
                "text": (
                    "Live Gemini quota/rate limit (429) reached. "
                    "Please wait a moment and try again, or use the built-in analytics and study planner."
                ),
                "source": "fallback",
            }
        return {
            "ok": False,
            "text": (
                "Live Gemini responses are temporarily unavailable. "
                "Please continue using the built-in analytics, study planner, and reports."
            ),
            "source": "fallback",
        }


MAX_DOC_EXTRACT_BYTES: int = 15 * 1024 * 1024


def extract_text_from_document_bytes(
    file_name: str,
    raw_bytes: bytes,
    max_bytes: int = MAX_DOC_EXTRACT_BYTES,
) -> str:
    """
    Safely extract text from uploaded `.pdf`, `.txt`, or `.md` bytes with size validation
    and graceful fallback when `pypdf` / `pdfplumber` is not installed.
    """
    import io
    import re

    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"File exceeds maximum size limit ({round(max_bytes / (1024 * 1024), 1)} MB).")

    ext = Path(str(file_name or "")).suffix.lower()
    data = bytes(raw_bytes)
    if ext in (".txt", ".md", ".csv"):
        return data.decode("utf-8", errors="replace").strip()

    if ext == ".pdf":
        # 1. Try pypdf
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(io.BytesIO(data))
            pages = [p.extract_text() or "" for p in reader.pages]
            joined = "\n".join(pages).strip()
            if joined:
                return joined
        except Exception:
            pass

        # 2. Try pdfplumber
        try:
            import pdfplumber  # type: ignore

            with pdfplumber.open(io.BytesIO(data)) as pdf:
                pages = [p.extract_text() or "" for p in pdf.pages]
            joined = "\n".join(pages).strip()
            if joined:
                return joined
        except Exception:
            pass

        # 3. Graceful pure-Python fallback: extract readable text strings from PDF content
        decoded = data.decode("latin-1", errors="ignore")
        paren_chunks = re.findall(r"\(([^()]{3,200})\)", decoded)
        if paren_chunks:
            cleaned = "\n".join(c.strip() for c in paren_chunks if any(ch.isalpha() for ch in c))
            if cleaned.strip():
                return cleaned[:15000]
        plain_lines = [ln.strip() for ln in decoded.splitlines() if sum(ch.isalnum() or ch.isspace() for ch in ln) > len(ln) * 0.7]
        return "\n".join(l for l in plain_lines if l and not l.startswith("%PDF"))[:15000]

    raise ValueError(f"Unsupported document format '{ext or '(none)'}'. Expected .pdf, .txt, or .md.")


def _parse_json_array_from_reply(reply_text: str) -> Optional[List[Dict[str, Any]]]:
    """Extract a JSON array of dicts from a Gemini markdown or raw JSON reply."""
    import json
    import re

    txt = str(reply_text or "").strip()
    if not txt:
        return None
    fenced = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", txt)
    candidate = fenced.group(1) if fenced else txt
    if not candidate.startswith("["):
        bracket = re.search(r"\[[\s\S]*\]", candidate)
        if not bracket:
            return None
        candidate = bracket.group(0)
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    except Exception:
        return None
    return None


def extract_topic_plan_from_text(
    text: str,
    subject_hint: str = "General",
    client_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """
    Extract key chapters/topics with estimated hours and priority weights (1-5)
    from syllabus/lecture text using Gemini (or deterministic offline fallback).
    """
    clean_text = str(text or "").strip()[:12000]
    subj = str(subject_hint or "General").strip() or "General"
    if not clean_text:
        return {"source": "fallback", "topics": []}

    prompt = (
        f"Extract 3 to 6 key study chapters/topics for '{subj}' from the following notes/syllabus. "
        "Return ONLY a JSON array of objects with keys: "
        "'subject_name' (string), 'topic_focus' (string), 'estimated_hours' (number 1-20), 'priority_weight' (integer 1-5).\n\n"
        f"Notes:\n{clean_text[:6000]}"
    )
    res = generate_assistant_reply(
        prompt=prompt,
        system_instruction="You are a structured academic syllabus parser. Output valid JSON arrays only.",
        client_factory=client_factory,
    )
    if res.get("ok"):
        parsed = _parse_json_array_from_reply(res.get("text", ""))
        if parsed:
            topics = []
            for item in parsed[:6]:
                topics.append(
                    {
                        "subject_name": str(item.get("subject_name") or subj).strip()[:80],
                        "topic_focus": str(item.get("topic_focus") or "Core Concepts").strip()[:120],
                        "estimated_hours": max(1.0, min(40.0, float(item.get("estimated_hours") or 4.0))),
                        "priority_weight": max(1, min(5, int(item.get("priority_weight") or 4))),
                    }
                )
            return {"source": "gemini", "topics": topics}

    # Deterministic offline fallback: parse headings / bullet lines
    raw_lines = [ln.strip(" -*•#\t") for ln in clean_text.splitlines() if len(ln.strip(" -*•#\t")) >= 4]
    picked = raw_lines[:5] if raw_lines else [f"{subj} Core Foundations"]
    topics = []
    for idx, line in enumerate(picked):
        topics.append(
            {
                "subject_name": f"{subj}: {line[:42]}" if len(picked) > 1 else subj,
                "topic_focus": line[:100],
                "estimated_hours": round(3.0 + (idx % 3) * 1.5, 1),
                "priority_weight": 5 if idx == 0 else (4 if idx <= 2 else 3),
            }
        )
    return {"source": "fallback", "topics": topics}


def generate_flashcards_from_text(
    text: str,
    subject_hint: str = "General",
    count: int = 10,
    client_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """
    Generate 8-12 active-recall Q&A flashcards from study text using Gemini
    (or deterministic offline Q&A extraction fallback).
    """
    clean_text = str(text or "").strip()[:12000]
    subj = str(subject_hint or "General").strip() or "General"
    target_n = max(8, min(12, int(count)))

    prompt = (
        f"Create {target_n} concise active-recall Q&A flashcards for '{subj}' from the following notes. "
        "Return ONLY a JSON array of objects with keys 'question' and 'answer'.\n\n"
        f"Notes:\n{clean_text[:6000]}"
    )
    res = generate_assistant_reply(
        prompt=prompt,
        system_instruction="You are an active-recall flashcard generator. Output valid JSON arrays only.",
        client_factory=client_factory,
    )
    if res.get("ok"):
        parsed = _parse_json_array_from_reply(res.get("text", ""))
        if parsed:
            cards = [
                {
                    "subject_name": subj,
                    "question": str(c.get("question") or "").strip()[:240],
                    "answer": str(c.get("answer") or "").strip()[:360],
                }
                for c in parsed[:12]
                if str(c.get("question") or "").strip() and str(c.get("answer") or "").strip()
            ]
            if cards:
                return {"source": "gemini", "flashcards": cards}

    # Deterministic offline fallback: produce 8-12 Q&A cards from lines/sentences
    sentences = [s.strip(" -*•#\t") for s in clean_text.replace("\n", ". ").split(".") if len(s.strip()) >= 8]
    if not sentences:
        sentences = [f"Key principles and problem-solving patterns in {subj}"]
    cards: List[Dict[str, str]] = []
    for idx in range(target_n):
        src_line = sentences[idx % len(sentences)][:180]
        cards.append(
            {
                "subject_name": subj,
                "question": f"[{subj}] Card {idx + 1}: Explain the key idea behind '{src_line[:65]}'?",
                "answer": src_line,
            }
        )
    return {"source": "fallback", "flashcards": cards}
