from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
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

    # Retrieval. all-MiniLM-L6-v2 truncates input at 256 tokens, so chunks
    # must stay well under that (~200 words). If you switch to a
    # longer-context embedding model, raise chunk_size_words accordingly.
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size_words: int = 200
    chunk_overlap_words: int = 40
    top_k: int = 5

    # Storage
    vector_db_path: str = "./chroma_db"
    pdf_storage_dir: str = "./pdfs"
    database_url: str = "sqlite:///hermes.db"


settings = Settings()
