"""
Tests for Splitter-Worker Pipeline
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.core.pipeline import PipelineResult, process_single_query


@pytest.fixture
def mock_splitter_result():
    """Create a mock splitter result."""
    result = MagicMock()
    result.output.queries = ["Weather in Rome", "Weather in Paris"]
    return result


@pytest.fixture
def mock_worker_results():
    """Create mock worker results."""
    results = []
    for city in ["Rome", "Paris"]:
        result = MagicMock()
        result.output.model_dump.return_value = {
            "city": city,
            "country": None,
            "unit": "celsius",
        }
        results.append(result)
    return results


@pytest.mark.asyncio
class TestPipelineResult:
    """Tests for PipelineResult."""

    def test_to_dict(self):
        """Test converting PipelineResult to dictionary."""
        result = PipelineResult(
            original_query="Weather in Rome and Paris",
            split_queries=["Weather in Rome", "Weather in Paris"],
            structured_outputs=[
                {"city": "Rome", "unit": "celsius"},
                {"city": "Paris", "unit": "celsius"},
            ],
            success=True,
            processing_time_ms=150.0,
        )

        data = result.to_dict()

        assert data["original_query"] == "Weather in Rome and Paris"
        assert data["pipeline_trace"]["split_queries"] == ["Weather in Rome", "Weather in Paris"]
        assert len(data["pipeline_trace"]["structured_outputs"]) == 2
        assert data["metadata"]["success"] is True
        assert data["metadata"]["processing_time_ms"] == 150.0


@pytest.mark.asyncio
class TestProcessSingleQuery:
    """Tests for process_single_query."""

    async def test_successful_processing(
        self,
        mock_splitter_result,
        mock_worker_results,
    ):
        """Test successful query processing."""
        # Create mock agents
        splitter_agent = AsyncMock()
        splitter_agent.run.return_value = mock_splitter_result

        worker_agent = AsyncMock()
        worker_agent.run.side_effect = mock_worker_results

        # Process query
        result = await process_single_query(
            query="Weather in Rome and Paris",
            splitter_agent=splitter_agent,
            worker_agent=worker_agent,
            query_idx=0,
            total_queries=1,
        )

        # Assertions
        assert result.success is True
        assert result.original_query == "Weather in Rome and Paris"
        assert len(result.split_queries) == 2
        assert len(result.structured_outputs) == 2
        assert result.structured_outputs[0]["city"] == "Rome"
        assert result.structured_outputs[1]["city"] == "Paris"

    async def test_splitter_failure(self):
        """Test handling of splitter agent failure."""
        splitter_agent = AsyncMock()
        splitter_agent.run.side_effect = Exception("Splitter failed")

        worker_agent = AsyncMock()

        result = await process_single_query(
            query="Test query",
            splitter_agent=splitter_agent,
            worker_agent=worker_agent,
        )

        assert result.success is False
        assert "Splitter failed" in result.error

    async def test_worker_partial_failure(
        self,
        mock_splitter_result,
    ):
        """Test handling of partial worker failures."""
        splitter_agent = AsyncMock()
        splitter_agent.run.return_value = mock_splitter_result

        worker_agent = AsyncMock()
        # First succeeds, second fails
        worker_agent.run.side_effect = [
            MagicMock(output=MagicMock(model_dump=MagicMock(return_value={"city": "Rome"}))),
            Exception("Worker failed"),
        ]

        result = await process_single_query(
            query="Weather in Rome and Paris",
            splitter_agent=splitter_agent,
            worker_agent=worker_agent,
        )

        # Should still succeed with partial results
        assert result.success is True
        assert len(result.structured_outputs) == 2
        assert "error" in result.structured_outputs[1]
