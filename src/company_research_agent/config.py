"""Configuration via environment variables / .env file."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM (OpenAI-compatible — DeepSeek by default)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    judge_model: str = ""  # optional separate model for LLM-as-judge (empty = llm_model)

    # Analysis
    competitors_min: int = 5  # minimum competitors to identify
    competitors_max: int = 8  # maximum competitors to identify
    max_recursion_limit: int = 24  # max agent loop steps (~11 tool rounds)

    # Storage
    database_path: str = "data/company_agent.db"
    reports_dir: str = "reports"

    # Langfuse (tracing is disabled unless both keys are present)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""  # empty = Langfuse Cloud
