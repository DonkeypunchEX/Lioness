"""Anthropic Claude answer provider."""

import anthropic

from app.config import settings
from app.providers.base import SYSTEM_PROMPT, AIProvider


class ClaudeProvider(AIProvider):
    """Anthropic Claude answer provider (the default)."""
    def __init__(self) -> None:
        """Create the Anthropic client; requires ANTHROPIC_API_KEY."""
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model

    def ask(self, question: str, contexts: list[str]) -> str:
        """Answer via Claude, surfacing refusals and truncation."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=settings.max_answer_tokens,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": self.build_user_message(question, contexts),
                }
            ],
        )
        if response.stop_reason == "refusal":
            return "The model declined to answer this question."
        answer = "".join(
            block.text for block in response.content if block.type == "text"
        ).strip()
        if response.stop_reason == "max_tokens":
            answer += "\n\n[Answer truncated — raise MAX_ANSWER_TOKENS to continue.]"
        return answer
