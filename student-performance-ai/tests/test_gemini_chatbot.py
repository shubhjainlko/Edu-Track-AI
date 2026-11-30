"""Tests for Gemini API integration and role-scoped chatbot isolation."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.integrations.gemini_client import generate_assistant_reply, resolve_gemini_api_key
from ui.chatbot import get_chatbot_session_key, render_role_chatbot


def test_resolve_gemini_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing GEMINI_API_KEY should return None rather than raising."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    # Also ensure _load_dotenv_if_available doesn't inject a real key from local .env during test
    monkeypatch.setattr("src.integrations.gemini_client._load_dotenv_if_available", lambda: None)
    assert resolve_gemini_api_key() is None


def test_resolve_gemini_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configured GEMINI_API_KEY (or fallback GOOGLE_API_KEY) in env should be returned stripped."""
    monkeypatch.setenv("GEMINI_API_KEY", "  test-key-123  ")
    assert resolve_gemini_api_key() == "test-key-123"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("src.integrations.gemini_client._load_dotenv_if_available", lambda: None)
    monkeypatch.setenv("GOOGLE_API_KEY", "  google-fallback-456  ")
    assert resolve_gemini_api_key() == "google-fallback-456"


def test_generate_assistant_reply_fallback_when_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an API key, generate_assistant_reply returns a safe fallback response."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("src.integrations.gemini_client._load_dotenv_if_available", lambda: None)

    res = generate_assistant_reply(
        prompt="How can I improve my attendance?",
        system_instruction="Be helpful.",
        context_summary="Student ID: STU201",
    )
    assert res["ok"] is False
    assert res["source"] == "fallback"
    assert isinstance(res["text"], str) and len(res["text"]) > 10


def test_generate_assistant_reply_mocked_client_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a valid key and mocked genai client, generate_assistant_reply returns Gemini output."""
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini-key")

    class _FakeModels:
        def generate_content(self, model: str, contents: object, config: object = None) -> SimpleNamespace:
            return SimpleNamespace(text="Focus on 30 minutes of daily practice and attend labs.")

    class _FakeClient:
        def __init__(self, api_key: str) -> None:
            assert api_key == "mock-gemini-key"
            self.models = _FakeModels()

    res = generate_assistant_reply(
        prompt="Give me a study tip.",
        system_instruction="You are a supportive study coach.",
        history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
        context_summary="Student ID: STU201",
        client_factory=lambda key: _FakeClient(key),
    )
    assert res["ok"] is True
    assert res["source"] == "gemini"
    assert "30 minutes" in res["text"]


def test_generate_assistant_reply_exception_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Client exceptions must be caught and converted into a safe fallback."""
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini-key")

    def _failing_factory(_key: str) -> object:
        raise RuntimeError("Simulated API outage")

    res = generate_assistant_reply(
        prompt="Summarize cohort risk.",
        system_instruction="Be supportive.",
        client_factory=_failing_factory,
    )
    assert res["ok"] is False
    assert res["source"] == "fallback"
    assert isinstance(res["text"], str) and len(res["text"]) > 10


def test_chatbot_session_keys_isolated_per_role() -> None:
    """Each role panel and user must use a distinct session_state history key."""
    login_key = get_chatbot_session_key("login")
    stu_a = get_chatbot_session_key("student", user_id="STU201")
    stu_b = get_chatbot_session_key("student", user_id="STU202")
    fac_key = get_chatbot_session_key("faculty", user_id="2")
    adm_key = get_chatbot_session_key("admin", user_id="1")

    assert login_key == "chat_login"
    assert stu_a == "chat_student_STU201"
    assert stu_b == "chat_student_STU202"
    assert fac_key == "chat_faculty_2"
    assert adm_key == "chat_admin_1"
    assert len({login_key, stu_a, stu_b, fac_key, adm_key}) == 5
    assert callable(render_role_chatbot)


def test_app_wires_all_four_role_chatbots() -> None:
    """Verify app.py and ui/pages wire login, faculty, student, and admin chatbot scopes."""
    paths = [ROOT_DIR / "app.py", *(ROOT_DIR / "ui" / "pages").glob("*.py")]
    found_scopes: set[str] = set()
    for p in paths:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "render_role_chatbot":
                for kw in node.keywords:
                    if kw.arg == "scope_key" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        found_scopes.add(kw.value.value)

    assert {"login", "faculty", "student", "admin"}.issubset(found_scopes)
