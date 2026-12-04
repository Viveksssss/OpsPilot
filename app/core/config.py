from functools import lru_cache
from typing import Literal
from urllib.parse import quote

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings."""

    model_config = SettingsConfigDict(
        env_prefix="OPSPILOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "OpsPilot"
    app_env: Literal["development", "production"] = "development"
    debug: bool = False
    api_prefix: str = "/api/v1"

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", min_length=1
    )
    
    # PostgreSQL
    postgres_host: str = "127.0.0.1"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = "opspilot"
    postgres_user: str = "opspilot"
    postgres_password: str = ""
    
    # Redis
    redis_host: str = "127.0.0.1"
    redis_port: int = Field(default=6379, ge=1, le=65535)
    redis_password: str = ""
    redis_db: int = Field(default=0, ge=0)
    
    # Elasticsearch
    elasticsearch_url: str = "http://127.0.0.1:9200"
    
    # Milvus
    milvus_uri: str = "http://127.0.0.1:19530"
    
    
    # Anthropic
    anthropic_api_key: str | None = None
    anthropic_base_url: str | None = None
    anthropic_model: str = "claude-sonnet-4-5"
    
    # OpenAI-compatible
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.deepseek.com"
    openai_model: str = "deepseek-flash"
    
    # Model Gateway
    model_provider: str = "openai"
    model_timeout: float = 60.0
    model_max_retries: int = 2
    
    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def postgres_url(self) -> str:
        """Build an async PostgreSQL connection URL."""

        user = quote(self.postgres_user, safe="")
        password = quote(self.postgres_password, safe="")
        database = quote(self.postgres_db, safe="")

        return (
            f"postgresql+asyncpg://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{database}"
        )


    @property
    def redis_url(self) -> str:
        """Build a Redis connection URL."""

        password = quote(self.redis_password, safe="")

        if password:
            return (
                f"redis://:{password}@{self.redis_host}:"
                f"{self.redis_port}/{self.redis_db}"
            )

        return (
            f"redis://{self.redis_host}:"
            f"{self.redis_port}/{self.redis_db}"
        )

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
