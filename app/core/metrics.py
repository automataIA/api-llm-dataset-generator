"""
Metrics Collection

Provides Prometheus metrics for monitoring and observability.
"""

from typing import Optional

from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from loguru import logger

from app.config import settings


class MetricsCollector:
    """
    Centralized metrics collector using Prometheus.

    Tracks:
    - HTTP requests (status, method, endpoint)
    - Pipeline queries (success/failure)
    - LLM token usage (by model and type)
    - Generation latency
    """

    def __init__(self):
        """Initialize metrics collectors."""
        self.enabled = settings.ENABLE_METRICS

        if not self.enabled:
            logger.debug("Metrics collection disabled")
            return

        # HTTP metrics
        self.http_requests_total = Counter(
            'http_requests_total',
            'Total HTTP requests',
            ['method', 'endpoint', 'status']
        )

        self.http_request_duration_seconds = Histogram(
            'http_request_duration_seconds',
            'HTTP request duration in seconds',
            ['method', 'endpoint']
        )

        # Pipeline metrics
        self.pipeline_queries_total = Counter(
            'pipeline_queries_total',
            'Total pipeline queries processed',
            ['status']  # success, error
        )

        self.pipeline_query_duration_seconds = Histogram(
            'pipeline_query_duration_seconds',
            'Pipeline query processing duration in seconds'
        )

        self.pipeline_active_tasks = Gauge(
            'pipeline_active_tasks',
            'Number of active pipeline tasks'
        )

        # LLM metrics
        self.llm_tokens_total = Counter(
            'llm_tokens_total',
            'Total LLM tokens consumed',
            ['model', 'type']  # type: prompt, completion
        )

        self.llm_request_duration_seconds = Histogram(
            'llm_request_duration_seconds',
            'LLM request duration in seconds',
            ['model']
        )

        self.llm_errors_total = Counter(
            'llm_errors_total',
            'Total LLM errors',
            ['model', 'error_type']
        )

        # Generation metrics
        self.dataset_generation_total = Counter(
            'dataset_generation_total',
            'Total dataset generation runs',
            ['status']
        )

        self.dataset_samples_generated = Counter(
            'dataset_samples_generated',
            'Total samples generated',
            ['source']
        )

        logger.info("Metrics collection enabled")

    def record_http_request(
        self,
        method: str,
        endpoint: str,
        status: int,
        duration: Optional[float] = None,
    ):
        """Record an HTTP request."""
        if not self.enabled:
            return

        self.http_requests_total.labels(
            method=method,
            endpoint=endpoint,
            status=str(status),
        ).inc()

        if duration is not None:
            self.http_request_duration_seconds.labels(
                method=method,
                endpoint=endpoint,
            ).observe(duration)

    def record_pipeline_query(self, status: str, duration: Optional[float] = None):
        """Record a pipeline query."""
        if not self.enabled:
            return

        self.pipeline_queries_total.labels(status=status).inc()

        if duration is not None:
            self.pipeline_query_duration_seconds.observe(duration)

    def set_active_pipeline_tasks(self, count: int):
        """Set the number of active pipeline tasks."""
        if not self.enabled:
            return

        self.pipeline_active_tasks.set(count)

    def record_llm_tokens(self, model: str, token_type: str, count: int):
        """
        Record LLM token usage.

        Args:
            model: Model name (e.g., "mistral-nemo")
            token_type: "prompt" or "completion"
            count: Number of tokens
        """
        if not self.enabled:
            return

        self.llm_tokens_total.labels(model=model, type=token_type).inc(count)

    def record_llm_request(self, model: str, duration: float):
        """Record an LLM request."""
        if not self.enabled:
            return

        self.llm_request_duration_seconds.labels(model=model).observe(duration)

    def record_llm_error(self, model: str, error_type: str):
        """Record an LLM error."""
        if not self.enabled:
            return

        self.llm_errors_total.labels(model=model, error_type=error_type).inc()

    def record_dataset_generation(self, status: str, source: str, samples: int):
        """
        Record a dataset generation run.

        Args:
            status: "success" or "error"
            source: Source URL or file
            samples: Number of samples generated
        """
        if not self.enabled:
            return

        self.dataset_generation_total.labels(status=status).inc()
        self.dataset_samples_generated.labels(source=source).inc(samples)


# Global metrics instance
metrics = MetricsCollector()


def get_metrics_content():
    """
    Get Prometheus metrics in text format.

    Returns:
        Tuple of (content, content_type)
    """
    if not settings.ENABLE_METRICS:
        return None, None

    return generate_latest(), CONTENT_TYPE_LATEST
