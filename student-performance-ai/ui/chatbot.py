"""
ui/chatbot.py - Isolated Per-Screen/Role Gemini Chatbot Widget for Edu Track AI.

Maintains strictly separate st.session_state history keys per scope
('login', 'student', 'faculty', 'admin') so conversations never leak across roles.
"""

from typing import Any, Dict, List, Optional, Tuple
import streamlit as st

from src.integrations.gemini_client import generate_assistant_reply, resolve_gemini_api_key
from src.integrations.youtube_client import search_youtube_lessons
from src.resilience import tab_error_boundary

_VIDEO_KEYWORDS = (
    "video",
    "youtube",
    "lecture",
    "tutorial",
    "watch",
    "explain",
    "resource",
    "lesson",
)


def should_include_youtube_lessons(prompt: str) -> bool:
    """Return True when a user prompt asks for video lessons or study explanations."""
    low = str(prompt or "").lower()
    return any(kw in low for kw in _VIDEO_KEYWORDS)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_chat_youtube_search(query: str, max_results: int = 3) -> Dict[str, Any]:
    """Cached YouTube lesson lookup for Student and Faculty chatbots."""
    return search_youtube_lessons(query=query, max_results=max_results)


def _augment_with_youtube(
    user_prompt: str,
    context_summary: str,
    enable_youtube_resources: bool,
) -> Tuple[str, List[Dict[str, str]]]:
    """Fetch scoped YouTube lessons when enabled and relevant to the query."""
    if not enable_youtube_resources or not should_include_youtube_lessons(user_prompt):
        return context_summary, []
    yt_res = _cached_chat_youtube_search(user_prompt, max_results=3)
    items = list(yt_res.get("items", []))
    if not items:
        return context_summary, []
    yt_lines = "\n".join(
        f"- {v.get('title', 'Video')} ({v.get('channel_title', 'YouTube')}): {v.get('url', '')}"
        for v in items[:3]
    )
    enriched_ctx = f"{context_summary}\n\nRelevant YouTube Educational Videos:\n{yt_lines}".strip()
    return enriched_ctx, items[:3]


def _format_reply_with_youtube(base_text: str, yt_items: List[Dict[str, str]]) -> str:
    """Append formatted YouTube lesson links to an assistant reply."""
    if not yt_items:
        return base_text
    links = "\n".join(
        f"- [{v.get('title', 'Video Lesson')}]({v.get('url', '')}) — *{v.get('channel_title', 'YouTube')}*"
        for v in yt_items
    )
    return f"{base_text}\n\n**📺 Recommended Video Lessons:**\n{links}"


def get_chatbot_session_key(scope_key: str, user_id: Optional[str] = None) -> str:
    """
    Return the isolated st.session_state key for a given screen/role scope and user:
    `chat_login`, `chat_student_<user_id>`, `chat_faculty_<user_id>`, `chat_admin_<user_id>`.
    """
    clean_scope = str(scope_key or "default").strip().lower()
    if clean_scope == "login" or not user_id or not str(user_id).strip():
        return f"chat_{clean_scope}"
    clean_user = str(user_id).strip().replace(" ", "_")
    return f"chat_{clean_scope}_{clean_user}"


@st.fragment
def render_role_chatbot(
    scope_key: str,
    title: str,
    subtitle: str,
    system_instruction: str,
    context_summary: str = "",
    starter_prompts: Optional[List[str]] = None,
    user_id: Optional[str] = None,
    enable_youtube_resources: bool = False,
) -> None:
    """
    Render an isolated, role-scoped Gemini chatbot card using @st.fragment.
    """
    with tab_error_boundary(title or "AI Study Coach", context=f"ui.chatbot.{scope_key}"):
        _render_role_chatbot_inner(
            scope_key=scope_key,
            title=title,
            subtitle=subtitle,
            system_instruction=system_instruction,
            context_summary=context_summary,
            starter_prompts=starter_prompts,
            user_id=user_id,
            enable_youtube_resources=enable_youtube_resources,
        )


def _render_role_chatbot_inner(
    scope_key: str,
    title: str,
    subtitle: str,
    system_instruction: str,
    context_summary: str = "",
    starter_prompts: Optional[List[str]] = None,
    user_id: Optional[str] = None,
    enable_youtube_resources: bool = False,
) -> None:
    history_key = get_chatbot_session_key(scope_key, user_id=user_id)
    widget_id = history_key
    st.session_state.setdefault(history_key, [])

    with st.container(border=True):
        hdr_col, btn_col = st.columns([5, 1.3])
        with hdr_col:
            api_status = "Live Gemini" if resolve_gemini_api_key() else "Offline Fallback"
            st.markdown(f"#### 💬 {title} `{api_status}`")
            st.caption(subtitle)
        with btn_col:
            if st.button("🧹 Clear Chat", key=f"clr_{widget_id}", use_container_width=True):
                st.session_state[history_key] = []
                st.rerun(scope="fragment")

        if starter_prompts:
            p_cols = st.columns(len(starter_prompts))
            for idx, sp in enumerate(starter_prompts):
                with p_cols[idx]:
                    if st.button(sp, key=f"starter_{widget_id}_{idx}", use_container_width=True):
                        history = list(st.session_state.get(history_key) or [])
                        with st.spinner("Thinking..."):
                            eff_ctx, yt_items = _augment_with_youtube(sp, context_summary, enable_youtube_resources)
                            result = generate_assistant_reply(
                                prompt=sp,
                                system_instruction=system_instruction,
                                history=history,
                                context_summary=eff_ctx,
                            )
                        reply_text = result.get("text", "") if isinstance(result, dict) else str(result or "")
                        history.append({"role": "user", "content": sp})
                        history.append({"role": "assistant", "content": _format_reply_with_youtube(reply_text, yt_items)})
                        st.session_state[history_key] = history
                        st.rerun(scope="fragment")

        # Display conversation history
        for msg in (st.session_state.get(history_key) or []):
            if not isinstance(msg, dict):
                continue
            with st.chat_message(msg.get("role", "assistant")):
                st.markdown(msg.get("content", ""))

        user_msg = st.chat_input(
            f"Ask {title}...",
            key=f"in_{widget_id}",
        )
        if user_msg:
            history = list(st.session_state.get(history_key) or [])
            with st.spinner("Thinking..."):
                eff_ctx, yt_items = _augment_with_youtube(user_msg, context_summary, enable_youtube_resources)
                result = generate_assistant_reply(
                    prompt=user_msg,
                    system_instruction=system_instruction,
                    history=history,
                    context_summary=eff_ctx,
                )
            reply_text = result.get("text", "") if isinstance(result, dict) else str(result or "")
            history.append({"role": "user", "content": user_msg})
            history.append({"role": "assistant", "content": _format_reply_with_youtube(reply_text, yt_items)})
            st.session_state[history_key] = history
            st.rerun(scope="fragment")
