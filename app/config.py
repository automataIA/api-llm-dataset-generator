from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    """
    Application settings managed by Pydantic.
    Reads from environment variables and .env file.
    """
    
    # Service Configuration
    API_HOST: str = Field("0.0.0.0", description="Host to bind the API server")
    API_PORT: int = Field(8000, description="Port to bind the API server")
    LOG_LEVEL: str = Field("INFO", description="Logging level")
    
    # LLM Configuration
    OLLAMA_BASE_URL: str = Field("http://localhost:11434/v1", description="Base URL for Ollama API")
    
    # Model Selection
    SPLITTER_MODEL: str = Field("ollama:mistral-nemo", description="Model for query splitting")
    WORKER_MODEL: str = Field("ollama:functiongemma", description="Model for data extraction")
    GENERATOR_MODEL: str = Field("ollama:mistral-nemo", description="Model for template generation")
    
    # Pipeline Configuration
    MAX_CONCURRENT_TASKS: int = Field(5, description="Maximum concurrent processing tasks")
    DEFAULT_NUM_SAMPLES: int = Field(100, description="Default number of samples to generate")
    MAX_NUM_SAMPLES: int = Field(10000, description="Maximum allowed num_samples per request")

    # Security
    API_KEY: str = Field("", description="API key for auth; empty = disabled")
    CORS_ORIGINS: list[str] = Field(default=["*"], description="Allowed CORS origins")
    RATE_LIMIT: str = Field("10/minute", description="Rate limit string for slowapi")

    # Resilience Configuration
    HTTP_MAX_CONNECTIONS: int = Field(100, description="Max HTTP connections")
    HTTP_MAX_KEEPALIVE: int = Field(20, description="Max keepalive connections")
    HTTP_CONNECT_TIMEOUT: float = Field(5.0, description="Connect timeout (s)")
    HTTP_READ_TIMEOUT: float = Field(30.0, description="Read timeout (s)")
    HTTP_WRITE_TIMEOUT: float = Field(30.0, description="Write timeout (s)")
    HTTP_POOL_TIMEOUT: float = Field(5.0, description="Pool timeout (s)")

    # Retry Configuration
    RETRY_MAX_ATTEMPTS: int = Field(3, description="Max retry attempts")
    RETRY_MIN_WAIT: float = Field(1.0, description="Min wait between retries (s)")
    RETRY_MAX_WAIT: float = Field(10.0, description="Max wait between retries (s)")

    # Circuit Breaker
    CIRCUIT_FAILURE_THRESHOLD: int = Field(5, description="Failures before open")
    CIRCUIT_RECOVERY_TIMEOUT: float = Field(60.0, description="Recovery timeout (s)")

    # Observability
    ENABLE_METRICS: bool = Field(False, description="Enable Prometheus metrics")
    ENABLE_STRUCTURED_LOGGING: bool = Field(False, description="Enable structlog")

    # Paths
    DATA_DIR: str = Field("data", description="Base directory for data storage")
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True
    )

# Singleton instance
settings = Settings()

# Sync OLLAMA_BASE_URL to os.environ for PydanticAI if not already set
import os
if "OLLAMA_BASE_URL" not in os.environ:
    os.environ["OLLAMA_BASE_URL"] = settings.OLLAMA_BASE_URL
