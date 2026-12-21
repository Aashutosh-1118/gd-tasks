"""LLM factory. Provider and model are chosen by env vars; imports are lazy."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel

from .config import Settings


def build_llm(s: Settings) -> BaseChatModel:
    if s.llm_provider == "groq":
        from langchain_groq import ChatGroq

        kwargs: dict[str, Any] = {"model": s.llm_model, "temperature": 0, "timeout": s.llm_timeout, "max_retries": 2}
        if s.groq_api_key:
            kwargs["api_key"] = s.groq_api_key
        return ChatGroq(**kwargs)

    if s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs = {"model": s.llm_model, "temperature": 0, "timeout": s.llm_timeout, "max_retries": 2}
        if s.openai_api_key:
            kwargs["api_key"] = s.openai_api_key
        return ChatOpenAI(**kwargs)

    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        kwargs = {"model": s.llm_model, "temperature": 0, "timeout": s.llm_timeout, "max_retries": 2}
        if s.anthropic_api_key:
            kwargs["api_key"] = s.anthropic_api_key
        return ChatAnthropic(**kwargs)

    raise ValueError(f"Unsupported LLM provider: {s.llm_provider}")
