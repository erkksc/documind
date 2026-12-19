"""Environment-based application settings."""

from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: Literal["development", "production", "test"] = "production"
    # LLM
    google_api_key: str = ""
    model_reasoning: str = "gemini-3.5-flash"
    model_fast: str = "gemini-3.5-flash-lite"
    model_embedding: str = "gemini-embedding-001"
    embedding_dim: int = 768

    # Data
    database_url: str = "postgresql://postgres:postgres@localhost:5432/documind"
    redis_url: str = "redis://localhost:6379/0"

    # Authentication
    jwt_secret: str = ""
    jwt_algorithm: Literal["HS256"] = "HS256"

    # Agent harness
    max_steps: int = 12
    max_retrieval_iterations: int = 2
    llm_timeout_seconds: float = 20.0
    mcp_timeout_seconds: float = 5.0

    # Rate limiting
    rate_limit_requests: int = 30
    rate_limit_window_seconds: int = 60

    # Semantic cache
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.95
    semantic_cache_ttl_seconds: int = 3600

    log_level: str = "INFO"

    @model_validator(mode="after")
    def validate_security(self):
        if self.environment != "test" and len(self.jwt_secret.encode()) < 32:
            raise ValueError("JWT_SECRET must contain at least 32 bytes")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
