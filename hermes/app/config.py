"""Application configuration via environment variables and .env."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from the environment and .env."""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Zotero
    zotero_api_key: str
    zotero_user_id: str
    zotero_library_type: str = "user"

    # AI provider: "claude" or "openai"
    ai_provider: str = "claude"
    anthropic_api_key: str | None = None
    claude_model: str = "claude-opus-4-8"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    max_answer_tokens: int = 16000

    # Retrieval. all-MiniLM-L6-v2 truncates input at 256 tokens. Dense
    # technical text runs ~1.3-1.6 tokens per whitespace word, so 150 words
    # stays under the cap with margin. If you switch to a longer-context
    # embedding model, raise chunk_size_words accordingly.
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size_words: int = 150
    chunk_overlap_words: int = 30
    top_k: int = 5

    # Storage
    vector_db_path: str = "./chroma_db"
    pdf_storage_dir: str = "./pdfs"
    database_url: str = "sqlite:///hermes.db"


settings = Settings()
