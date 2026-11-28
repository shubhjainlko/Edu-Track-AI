"""
src/integrations - External Service Integrations for Edu Track AI.
"""

from src.integrations.gemini_client import (
    resolve_gemini_api_key,
    generate_assistant_reply,
)

__all__ = ["resolve_gemini_api_key", "generate_assistant_reply"]
