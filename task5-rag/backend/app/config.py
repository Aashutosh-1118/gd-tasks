"""Central settings. Every value can be overridden with an env var or backend/.env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # storage
    data_dir: Path = BASE_DIR / "data"
    collection_name: str = "financial_news"

    # embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # retrieval
    top_k: int = 6  # chunks sent to the LLM
    candidate_k: int = 30  # candidates pulled from each retriever before fusion
    max_chunks_per_article: int = 2
    min_similarity: float = 0.45  # cosine; below this the bot answers "I don't know"
    history_turns: int = 6  # past messages used to resolve follow-ups

    # llm
    llm_provider: Literal["groq", "openai", "anthropic"] = "groq"
    llm_model: str = "llama-3.3-70b-versatile"
    groq_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    llm_timeout: float = 45.0

    # scraper
    scraper_contact: str = "unset@example.com"

    # api
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def articles_path(self) -> Path:
        return self.data_dir / "articles.jsonl"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache
def get_settings() -> Settings:
    return Settings()
