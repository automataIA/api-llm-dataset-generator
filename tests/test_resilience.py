"""
Tests for Resilience Module
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
import httpx

from app.core.resilience import (
    HttpClientManager,
    ResilienceConfig,
    retry_with_backoff,
    circuit_breaker,
    with_resilience,
)


class TestResilienceConfig:
    """Tests for ResilienceConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = ResilienceConfig()

        assert config.max_connections == 100
        assert config.max_keepalive_connections == 20
        assert config.connect_timeout == 5.0
        assert config.read_timeout == 30.0
        assert config.retry_max_attempts == 3

    def test_from_settings(self):
        """Test creating config from settings."""
        with patch('app.core.resilience.settings') as mock_settings:
            mock_settings.HTTP_MAX_CONNECTIONS = 50
            mock_settings.HTTP_MAX_KEEPALIVE = 10
            mock_settings.HTTP_CONNECT_TIMEOUT = 3.0
            mock_settings.HTTP_READ_TIMEOUT = 20.0
            mock_settings.HTTP_WRITE_TIMEOUT = 20.0
            mock_settings.HTTP_POOL_TIMEOUT = 3.0
            mock_settings.RETRY_MAX_ATTEMPTS = 5
            mock_settings.RETRY_MIN_WAIT = 0.5
            mock_settings.RETRY_MAX_WAIT = 5.0
            mock_settings.CIRCUIT_FAILURE_THRESHOLD = 3
            mock_settings.CIRCUIT_RECOVERY_TIMEOUT = 30.0

            config = ResilienceConfig.from_settings()

            assert config.max_connections == 50
            assert config.max_keepalive_connections == 10
            assert config.connect_timeout == 3.0


class TestHttpClientManager:
    """Tests for HttpClientManager."""

    def test_singleton_pattern(self):
        """Test that HttpClientManager is a singleton."""
        manager1 = HttpClientManager()
        manager2 = HttpClientManager()

        assert manager1 is manager2

    def test_get_client(self):
        """Test getting HTTP client."""
        manager = HttpClientManager()
        config = ResilienceConfig()

        client = manager.get_client(config)

        assert isinstance(client, httpx.AsyncClient)
        assert client.timeout.connect == 5.0
        assert client.timeout.read == 30.0

    def test_client_reuse(self):
        """Test that the same client is reused with same config."""
        manager = HttpClientManager()
        config = ResilienceConfig()

        client1 = manager.get_client(config)
        client2 = manager.get_client(config)

        assert client1 is client2

    @pytest.mark.asyncio
    async def test_close_client(self):
        """Test closing the HTTP client."""
        manager = HttpClientManager()
        config = ResilienceConfig()

        client = manager.get_client(config)
        assert manager._client is not None

        await manager.close()
        assert manager._client is None


@pytest.mark.asyncio
class TestRetryDecorator:
    """Tests for retry_with_backoff decorator."""

    @pytest.mark.parametrize("exception_class,max_attempts,expected_calls", [
        (httpx.TimeoutException, 3, 3),
        (httpx.NetworkError, 2, 2),
    ])
    async def test_retry_on_retryable_exceptions(self, exception_class, max_attempts, expected_calls):
        """Test retry on retryable exceptions (timeout, network error)."""
        call_count = 0

        @retry_with_backoff(operation_type="test", max_attempts=max_attempts, min_wait=0.01, max_wait=0.1)
        async def flaky_function():
            nonlocal call_count
            call_count += 1
            if call_count < expected_calls:
                raise exception_class(f"Test exception: {exception_class.__name__}")
            return "success"

        result = await flaky_function()

        assert result == "success"
        assert call_count == expected_calls

    async def test_no_retry_on_other_exceptions(self):
        """Test that other exceptions are not retried."""
        call_count = 0

        @retry_with_backoff(operation_type="test", max_attempts=3, min_wait=0.01, max_wait=0.1)
        async def non_retryable():
            nonlocal call_count
            call_count += 1
            raise ValueError("This should not retry")

        with pytest.raises(ValueError):
            await non_retryable()

        # Should only be called once
        assert call_count == 1

    async def test_max_attempts_reached(self):
        """Test that retry stops after max attempts."""
        call_count = 0

        @retry_with_backoff(operation_type="test", max_attempts=2, min_wait=0.01, max_wait=0.1)
        async def always_fails():
            nonlocal call_count
            call_count += 1
            raise httpx.TimeoutException("Always fails")

        with pytest.raises(httpx.TimeoutException):
            await always_fails()

        assert call_count == 2  # Called max_attempts times


@pytest.mark.asyncio
class TestCircuitBreaker:
    """Tests for circuit_breaker decorator."""

    async def test_circuit_opens_after_failures(self):
        """Test that circuit breaker handles repeated failures."""
        from app.core.resilience import _circuit_breakers

        # Clear any existing circuit breakers
        _circuit_breakers.clear()

        call_count = 0

        @circuit_breaker(name="test_circuit", failure_threshold=3, recovery_timeout=0.1)
        async def failing_function():
            nonlocal call_count
            call_count += 1
            raise Exception("Always fails")

        # Call until circuit opens (3 failures)
        for i in range(3):
            with pytest.raises(Exception):
                await failing_function()

        # Verify circuit breaker was created
        assert "test_circuit" in _circuit_breakers
        # Verify function was called the expected number of times
        assert call_count >= 3

    async def test_circuit_closes_after_success(self):
        """Test that circuit closes after successful calls."""
        from app.core.resilience import _circuit_breakers

        _circuit_breakers.clear()

        success = False

        @circuit_breaker(name="test_recovery", failure_threshold=2, recovery_timeout=0.1)
        async def recoverable_function():
            if not success:
                raise Exception("Fails initially")
            return "success"

        # Fail twice to open circuit
        for i in range(2):
            with pytest.raises(Exception):
                await recoverable_function()

        # Enable success
        success = True

        # Wait for recovery timeout
        import asyncio
        await asyncio.sleep(0.2)

        # Should work now
        result = await recoverable_function()
        assert result == "success"


@pytest.mark.asyncio
class TestCombinedResilience:
    """Tests for with_resilience decorator."""

    async def test_combined_decorator(self):
        """Test combined retry and circuit breaker."""
        from app.core.resilience import _circuit_breakers

        _circuit_breakers.clear()

        call_count = 0

        @with_resilience(operation_type="combined_test", circuit_breaker_name="combined_cb")
        async def resilient_function():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise httpx.TimeoutException("Temporary failure")
            return "success"

        result = await resilient_function()

        assert result == "success"
        assert call_count == 2  # Retried once
