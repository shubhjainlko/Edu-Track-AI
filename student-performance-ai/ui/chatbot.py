"""
ui/chatbot.py - Isolated Per-Screen/Role Gemini Chatbot Widget for Edu Track AI.

Maintains strictly separate st.session_state history keys per scope
('login', 'student', 'faculty', 'admin') so conversations never leak across roles.
"""

from typing import Any, Dict, List, Optional, Tuple
import streamlit as st

from src.integrations.gemini_client import generate_assistant_reply, resolve_gemini_api_key
from src.integrations.youtube_client import search_youtube_lessons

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
                        history = st.session_state[history_key]
                        with st.spinner("Thinking..."):
                            eff_ctx, yt_items = _augment_with_youtube(sp, context_summary, enable_youtube_resources)
                            result = generate_assistant_reply(
                                prompt=sp,
                                system_instruction=system_instruction,
                                history=history,
                                context_summary=eff_ctx,
                            )
                        history.append({"role": "user", "content": sp})
                        history.append({"role": "assistant", "content": _format_reply_with_youtube(result["text"], yt_items)})
                        st.session_state[history_key] = history
                        st.rerun(scope="fragment")

        # Display conversation history
        for msg in st.session_state[history_key]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_msg = st.chat_input(
            f"Ask {title}...",
            key=f"in_{widget_id}",
        )
        if user_msg:
            history = st.session_state[history_key]
            with st.spinner("Thinking..."):
                eff_ctx, yt_items = _augment_with_youtube(user_msg, context_summary, enable_youtube_resources)
                result = generate_assistant_reply(
                    prompt=user_msg,
                    system_instruction=system_instruction,
                    history=history,
                    context_summary=eff_ctx,
                )
            history.append({"role": "user", "content": user_msg})
            history.append({"role": "assistant", "content": _format_reply_with_youtube(result["text"], yt_items)})
            st.session_state[history_key] = history
            st.rerun(scope="fragment")


PERSONAL_COACH_QUICK_ACTIONS: List[str] = [
    "Build/adjust my study plan for today",
    "Quiz me on my weakest topic",
    "Explain this concept step-by-step",
    "I fell behind schedule—replan my week",
]


def build_personal_coach_context(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    todays_blocks: Optional[List[Dict[str, Any]]] = None,
    recent_quiz_attempts: Optional[List[Dict[str, Any]]] = None,
    days_remaining: Optional[int] = None,
    recent_blockers: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build a structured, secret-free learner context string for the 1-on-1 AI Study Coach."""
    subj_lines = [
        f"- {s.get('subject_name')}: {float(s.get('baseline_score', 0)):.0f}% -> {float(s.get('target_score', 85)):.0f}% "
        f"(Priority {s.get('priority_weight', 3)}/5, Focus: {s.get('topic_focus') or 'Core'})"
        for s in subjects[:8]
    ]
    weakest = sorted(subjects, key=lambda x: float(x.get("baseline_score", 100.0)))[:2]
    weak_str = ", ".join(f"{w.get('subject_name')} ({w.get('topic_focus') or 'Core'})" for w in weakest) or "None"

    plan_lines = [
        f"- {b.get('time_range')}: {b.get('subject_name')} [{b.get('block_type')}] ({b.get('status')})"
        for b in (todays_blocks or [])[:5]
    ]
    quiz_lines = [
        f"- {q.get('topic')}: {float(q.get('pct', 0)):.0f}% ({q.get('mode', 'Practice')})"
        for q in (recent_quiz_attempts or [])[:5]
    ]

    parts = [
        f"Learner: {profile.get('full_name', 'Learner')} | Goal: {profile.get('target_goal', 'Self-Study')}",
        f"Deadline: {profile.get('target_deadline') or 'Flexible'} ({days_remaining} days remaining)" if days_remaining is not None else f"Deadline: {profile.get('target_deadline') or 'Flexible'}",
        f"Daily Budget: {profile.get('daily_hours', 3.0)} hrs in {profile.get('preferred_window', 'Evening')} ({profile.get('learning_pace', 'Balanced')} pace)",
        f"Weakest Topics: {weak_str}",
        "Subjects:\n" + ("\n".join(subj_lines) if subj_lines else "- None configured yet"),
    ]
    if plan_lines:
        parts.append("Today's Study Plan:\n" + "\n".join(plan_lines))
    if quiz_lines:
        parts.append("Recent Quiz Attempts:\n" + "\n".join(quiz_lines))
    if recent_blockers:
        blocker_lines = [
            f"- {b.get('log_date', '')}: {b.get('evening_blockers', '')} (Energy {b.get('energy_level', 3)}/5)"
            for b in recent_blockers[:3]
            if str(b.get("evening_blockers") or "").strip()
        ]
        if blocker_lines:
            parts.append("Recent Evening Check-In Blockers:\n" + "\n".join(blocker_lines))
    return "\n\n".join(parts)


def render_personal_ai_study_coach(
    profile: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    todays_blocks: Optional[List[Dict[str, Any]]] = None,
    recent_quiz_attempts: Optional[List[Dict[str, Any]]] = None,
    days_remaining: Optional[int] = None,
    recent_blockers: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Render the single personalized 1-on-1 Gemini AI Study Coach & Strategist."""
    ctx = build_personal_coach_context(
        profile=profile,
        subjects=subjects,
        todays_blocks=todays_blocks,
        recent_quiz_attempts=recent_quiz_attempts,
        days_remaining=days_remaining,
        recent_blockers=recent_blockers,
    )
    render_role_chatbot(
        scope_key="personal_coach",
        user_id=str(profile.get("profile_key", "local_learner")),
        title="AI Study Coach & Strategist",
        subtitle="Grounded in your subjects, weak topics, deadlines, quiz scores, and today's schedule.",
        system_instruction=(
            "You are a 1-on-1 Personal AI Study Coach & Strategist for a self-directed learner. "
            "Always ground your response in the learner's actual subjects, weak topics, upcoming deadline, "
            "recent quiz results, and today's study blocks. Be encouraging, structured, and actionable."
        ),
        context_summary=ctx,
        starter_prompts=PERSONAL_COACH_QUICK_ACTIONS,
        enable_youtube_resources=True,
    )
