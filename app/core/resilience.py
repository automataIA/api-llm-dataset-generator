"""
Resilience Module

Provides:
- Connection pooling for HTTP clients
- Retry logic with exponential backoff
- Circuit breaker pattern
- Timeout management
"""

import functools
from typing import Callable, Optional, Any

import httpx
from aiobreaker import CircuitBreaker
from loguru import logger
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from app.config import settings


# ============================================================================
# CONFIGURATION
# ============================================================================


class ResilienceConfig(BaseModel):
    """Configuration for resilience components."""

    # Connection pooling
    max_connections: int = Field(default=100, description="Max HTTP connections")
    max_keepalive_connections: int = Field(default=20, description="Max keepalive connections")

    # Timeouts
    connect_timeout: float = Field(default=5.0, description="Connect timeout (s)")
    read_timeout: float = Field(default=30.0, description="Read timeout (s)")
    write_timeout: float = Field(default=30.0, description="Write timeout (s)")
    pool_timeout: float = Field(default=5.0, description="Pool timeout (s)")

    # Retry
    retry_max_attempts: int = Field(default=3, description="Max retry attempts")
    retry_min_wait: float = Field(default=1.0, description="Min wait between retries (s)")
    retry_max_wait: float = Field(default=10.0, description="Max wait between retries (s)")

    # Circuit breaker
    circuit_failure_threshold: int = Field(default=5, description="Failures before open")
    circuit_recovery_timeout: float = Field(default=60.0, description="Recovery timeout (s)")

    @classmethod
    def from_settings(cls) -> "ResilienceConfig":
        """Create config from application settings."""
        return cls(
            max_connections=settings.HTTP_MAX_CONNECTIONS,
            max_keepalive_connections=settings.HTTP_MAX_KEEPALIVE,
            connect_timeout=settings.HTTP_CONNECT_TIMEOUT,
            read_timeout=settings.HTTP_READ_TIMEOUT,
            write_timeout=settings.HTTP_WRITE_TIMEOUT,
            pool_timeout=settings.HTTP_POOL_TIMEOUT,
            retry_max_attempts=settings.RETRY_MAX_ATTEMPTS,
            retry_min_wait=settings.RETRY_MIN_WAIT,
            retry_max_wait=settings.RETRY_MAX_WAIT,
            circuit_failure_threshold=settings.CIRCUIT_FAILURE_THRESHOLD,
            circuit_recovery_timeout=settings.CIRCUIT_RECOVERY_TIMEOUT,
        )


# ============================================================================
# HTTP CLIENT MANAGER (Singleton Pattern)
# ============================================================================


class HttpClientManager:
    """
    Singleton HTTP client manager with connection pooling.

    Usage:
        manager = HttpClientManager()
        client = manager.get_client(config)
        response = await client.get("https://example.com")
    """

    _instance: Optional["HttpClientManager"] = None
    _client: Optional[httpx.AsyncClient] = None
    _config: Optional[ResilienceConfig] = None

    def __new__(cls) -> "HttpClientManager":
        """Ensure singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_client(self, config: Optional[ResilienceConfig] = None) -> httpx.AsyncClient:
        """
        Get or create shared HTTP client with connection pooling.

        Args:
            config: Optional resilience configuration

        Returns:
            Configured httpx.AsyncClient
        """
        if config is None:
            config = ResilienceConfig.from_settings()

        # Create new client if config changed or client doesn't exist
        if self._client is None or self._config != config:
            if self._client is not None:
                logger.debug("Closing existing HTTP client due to config change")
                # Note: We don't await close() here as this is a sync method
                # The client will be cleaned up properly on next event loop

            self._config = config

            # Create limits for connection pooling
            limits = httpx.Limits(
                max_connections=config.max_connections,
                max_keepalive_connections=config.max_keepalive_connections,
            )

            # Create timeout configuration
            timeout = httpx.Timeout(
                connect=config.connect_timeout,
                read=config.read_timeout,
                write=config.write_timeout,
                pool=config.pool_timeout,
            )

            self._client = httpx.AsyncClient(
                limits=limits,
                timeout=timeout,
                follow_redirects=True,
            )

            logger.debug(
                f"Created HTTP client with pooling "
                f"(max_conn={config.max_connections}, "
                f"max_keepalive={config.max_keepalive_connections})"
            )

        return self._client

    async def close(self):
        """Close the shared HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
            logger.debug("Closed HTTP client")


# ============================================================================
# RETRY DECORATOR
# ============================================================================


def retry_with_backoff(
    operation_type: str = "operation",
    max_attempts: Optional[int] = None,
    min_wait: Optional[float] = None,
    max_wait: Optional[float] = None,
) -> Callable:
    """
    Decorator for retrying operations with exponential backoff.

    Args:
        operation_type: Name of operation for logging
        max_attempts: Max retry attempts (defaults to settings)
        min_wait: Min wait between retries (defaults to settings)
        max_wait: Max wait between retries (defaults to settings)

    Usage:
        @retry_with_backoff(operation_type="api_call")
        async def fetch_data():
            ...
    """
    if max_attempts is None:
        max_attempts = settings.RETRY_MAX_ATTEMPTS
    if min_wait is None:
        min_wait = settings.RETRY_MIN_WAIT
    if max_wait is None:
        max_wait = settings.RETRY_MAX_WAIT

    def decorator(func: Callable) -> Callable:
        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=min_wait, max=max_wait),
            retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
            reraise=True,
        )
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except (httpx.TimeoutException, httpx.NetworkError) as e:
                logger.warning(
                    f"Retry {operation_type}: {e.__class__.__name__}: {str(e)[:100]}"
                )
                raise

        return wrapper

    return decorator


# ============================================================================
# CIRCUIT BREAKER
# ============================================================================


# Global circuit breakers (one per name)
_circuit_breakers: dict[str, CircuitBreaker] = {}


def circuit_breaker(
    name: str,
    failure_threshold: Optional[int] = None,
    recovery_timeout: Optional[float] = None,
) -> Callable:
    """
    Decorator for circuit breaker pattern.

    Args:
        name: Unique name for this circuit breaker
        failure_threshold: Failures before opening (defaults to settings)
        recovery_timeout: Recovery timeout in seconds (defaults to settings)

    Usage:
        @circuit_breaker(name="api_service")
        async def call_api():
            ...
    """
    if failure_threshold is None:
        failure_threshold = settings.CIRCUIT_FAILURE_THRESHOLD
    if recovery_timeout is None:
        recovery_timeout = settings.CIRCUIT_RECOVERY_TIMEOUT

    # Get or create circuit breaker for this name
    if name not in _circuit_breakers:
        _circuit_breakers[name] = CircuitBreaker(
            fail_max=failure_threshold,
            timeout_duration=recovery_timeout,
        )
        logger.debug(
            f"Created circuit breaker '{name}' "
            f"(threshold={failure_threshold}, timeout={recovery_timeout}s)"
        )

    breaker = _circuit_breakers[name]

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await breaker.call(func, *args, **kwargs)
            except Exception as e:
                if breaker.current_state == "open":
                    logger.error(
                        f"Circuit breaker '{name}' OPEN - failing fast "
                        f"(failures={breaker.fail_counter}/{failure_threshold})"
                    )
                raise

        return wrapper

    return decorator


# ============================================================================
# COMBINED RESILIENCE DECORATOR
# ============================================================================


def with_resilience(
    operation_type: str,
    circuit_breaker_name: Optional[str] = None,
) -> Callable:
    """
    Combined decorator applying retry + circuit breaker.

    Args:
        operation_type: Name for logging
        circuit_breaker_name: Optional circuit breaker name (defaults to operation_type)

    Usage:
        @with_resilience(operation_type="api_discovery")
        async def discover():
            ...
    """
    if circuit_breaker_name is None:
        circuit_breaker_name = operation_type

    def decorator(func: Callable) -> Callable:
        # Apply decorators in order: circuit breaker (outer) -> retry (inner)
        decorated = retry_with_backoff(operation_type=operation_type)(func)
        decorated = circuit_breaker(name=circuit_breaker_name)(decorated)
        return decorated

    return decorator
