"""
Tests for Metrics Module
"""

import pytest
from unittest.mock import patch, MagicMock
from prometheus_client import REGISTRY

from app.core.metrics import MetricsCollector, get_metrics_content


@pytest.fixture(autouse=True)
def clear_prometheus_registry():
    """Clear Prometheus registry before each test."""
    collectors = list(REGISTRY._collector_to_names.keys())
    for collector in collectors:
        try:
            REGISTRY.unregister(collector)
        except Exception:
            pass
    yield
    # Clear after test too
    collectors = list(REGISTRY._collector_to_names.keys())
    for collector in collectors:
        try:
            REGISTRY.unregister(collector)
        except Exception:
            pass


class TestMetricsCollector:
    """Tests for MetricsCollector."""

    @patch('app.core.metrics.settings')
    def test_initialization_disabled(self, mock_settings):
        """Test metrics collector initialization when disabled."""
        mock_settings.ENABLE_METRICS = False

        collector = MetricsCollector()

        assert collector.enabled is False

    @patch('app.core.metrics.settings')
    def test_initialization_enabled(self, mock_settings):
        """Test metrics collector initialization when enabled."""
        mock_settings.ENABLE_METRICS = True

        collector = MetricsCollector()

        assert collector.enabled is True
        assert hasattr(collector, 'http_requests_total')
        assert hasattr(collector, 'pipeline_queries_total')
        assert hasattr(collector, 'llm_tokens_total')

    @patch('app.core.metrics.settings')
    def test_record_http_request(self, mock_settings):
        """Test recording HTTP request."""
        mock_settings.ENABLE_METRICS = True

        collector = MetricsCollector()

        # Should not raise exception
        collector.record_http_request(
            method="GET",
            endpoint="/api/test",
            status=200,
            duration=0.123
        )

    @pytest.mark.parametrize("status,duration", [
        ("success", 1.5),
        ("error", None),
    ])
    @patch('app.core.metrics.settings')
    def test_record_pipeline_query(self, mock_settings, status, duration):
        """Test recording pipeline query with different statuses."""
        mock_settings.ENABLE_METRICS = True

        collector = MetricsCollector()

        kwargs = {"status": status}
        if duration is not None:
            kwargs["duration"] = duration

        collector.record_pipeline_query(**kwargs)

    @pytest.mark.parametrize("model,token_type,count", [
        ("mistral-nemo", "prompt", 100),
        ("functiongemma", "completion", 50),
    ])
    @patch('app.core.metrics.settings')
    def test_record_llm_tokens(self, mock_settings, model, token_type, count):
        """Test recording LLM token usage."""
        mock_settings.ENABLE_METRICS = True

        collector = MetricsCollector()
        collector.record_llm_tokens(model=model, token_type=token_type, count=count)

    @patch('app.core.metrics.settings')
    def test_metrics_disabled_no_error(self, mock_settings):
        """Test that recording with disabled metrics doesn't error."""
        mock_settings.ENABLE_METRICS = False

        collector = MetricsCollector()

        # Should not raise exception even when disabled
        collector.record_http_request("GET", "/test", 200)
        collector.record_pipeline_query("success")
        collector.record_llm_tokens("test-model", "prompt", 10)

    @patch('app.core.metrics.settings')
    def test_set_active_pipeline_tasks(self, mock_settings):
        """Test setting active pipeline tasks gauge."""
        mock_settings.ENABLE_METRICS = True

        collector = MetricsCollector()

        collector.set_active_pipeline_tasks(5)
        collector.set_active_pipeline_tasks(0)

    @patch('app.core.metrics.settings')
    def test_record_dataset_generation(self, mock_settings):
        """Test recording dataset generation."""
        mock_settings.ENABLE_METRICS = True

        collector = MetricsCollector()

        collector.record_dataset_generation(
            status="success",
            source="https://api.example.com",
            samples=100
        )


class TestGetMetricsContent:
    """Tests for get_metrics_content function."""

    @patch('app.core.metrics.settings')
    def test_get_metrics_disabled(self, mock_settings):
        """Test getting metrics when disabled."""
        mock_settings.ENABLE_METRICS = False

        content, content_type = get_metrics_content()

        assert content is None
        assert content_type is None

    @patch('app.core.metrics.settings')
    @patch('app.core.metrics.generate_latest')
    def test_get_metrics_enabled(self, mock_generate, mock_settings):
        """Test getting metrics when enabled."""
        mock_settings.ENABLE_METRICS = True
        mock_generate.return_value = b"# HELP test_metric\ntest_metric 1.0\n"

        content, content_type = get_metrics_content()

        assert content is not None
        assert content_type is not None
        mock_generate.assert_called_once()
