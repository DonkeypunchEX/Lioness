"""Provider selection based on configuration."""

from app.config import settings
from app.providers.base import AIProvider


def get_ai_provider() -> AIProvider:
    """Instantiate the provider selected by AI_PROVIDER."""
    name = settings.ai_provider.lower()
    if name == "claude":
        from app.providers.claude import ClaudeProvider

        return ClaudeProvider()
    if name == "openai":
        from app.providers.openai import OpenAIProvider

        return OpenAIProvider()
    raise ValueError(f"Unsupported AI provider: {settings.ai_provider}")
