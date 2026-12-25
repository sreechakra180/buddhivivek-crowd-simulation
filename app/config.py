from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class Settings(BaseSettings):
    # ============= GROQ API (Primary - Fast, Free Tier) =============
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_MAX_TOKENS: int = 1024
    GROQ_TEMPERATURE: float = 0.7

    # ============= NVIDIA API (Fallback) =============
    NVIDIA_API_KEY: str = ""
    NVIDIA_MODEL: str = "meta/llama-3.3-70b-instruct"
    NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    NVIDIA_MAX_TOKENS: int = 1024
    NVIDIA_TEMPERATURE: float = 0.7

    # ============= NEWS API (Optional) =============
    NEWS_API_KEY: Optional[str] = None

    # ============= DATABASE =============
    DATABASE_URL: str = "postgresql+asyncpg://user:password@localhost:5432/buddhivivek"

    # ============= REDIS =============
    REDIS_URL: str = "redis://localhost:6379/0"

    # ============= SECURITY =============
    SECRET_KEY: str = "buddhivivek_secret_key_change_in_prod"

    # ============= APP SETTINGS =============
    LOG_LEVEL: str = "INFO"
    ENVIRONMENT: str = "development"
    API_KEY: str = "buddhivivek_api_key"
    CELERY_BROKER_URL: Optional[str] = "redis://localhost:6379/1"

    # ============= LLM MODE =============
    # Options: auto | groq | nvidia | local | server
    LLM_MODE: str = "auto"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
