"""
Tests for Pipeline CLI Integration
"""

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from pydantic import BaseModel, Field

from app.core.pipeline_cli import CLIPipelineRunner


class TestCLIPipelineRunner:
    """Tests for CLIPipelineRunner."""

    @pytest.fixture
    def splitter_output_type(self):
        """Create splitter output type."""
        class SplitQueries(BaseModel):
            queries: list[str] = Field(description="Split queries")
        return SplitQueries

    @pytest.fixture
    def worker_output_type(self):
        """Create worker output type."""
        class StructuredOutput(BaseModel):
            query: str
            operation_id: str
            parameters: dict = Field(default_factory=dict)
        return StructuredOutput

    @pytest.fixture
    def mock_pipeline_stats(self):
        """Create mock pipeline statistics."""
        return {
            "total_results": 10,
            "success_count": 9,
            "error_count": 1,
            "total_sub_queries": 15,
            "total_time_seconds": 5.5,
            "queries_per_second": 1.82
        }

    @pytest.mark.asyncio
    async def test_run_pipeline(
        self,
        tmp_path,
        splitter_output_type,
        worker_output_type,
        mock_pipeline_stats
    ):
        """Test running pipeline."""
        runner = CLIPipelineRunner()
        output_file = tmp_path / "output.jsonl"
        queries = ["Query 1", "Query 2"]

        with patch('app.core.pipeline_cli.create_splitter_agent') as mock_splitter:
            with patch('app.core.pipeline_cli.create_worker_agent') as mock_worker:
                with patch('app.core.pipeline_cli.run_parallel_pipeline') as mock_run:
                    mock_run.return_value = mock_pipeline_stats

                    stats = await runner.run(
                        queries=queries,
                        output_file=output_file,
                        splitter_output_type=splitter_output_type,
                        worker_output_type=worker_output_type,
                        max_concurrent=3
                    )

                    # Verify agents were created
                    mock_splitter.assert_called_once_with(splitter_output_type)
                    mock_worker.assert_called_once_with(worker_output_type)

                    # Verify pipeline was run
                    mock_run.assert_called_once()
                    call_kwargs = mock_run.call_args[1]
                    assert call_kwargs["queries"] == queries
                    assert call_kwargs["output_file"] == str(output_file)
                    assert call_kwargs["max_concurrent"] == 3

                    # Verify stats returned
                    assert stats == mock_pipeline_stats

    @pytest.mark.asyncio
    async def test_creates_output_directory(
        self,
        tmp_path,
        splitter_output_type,
        worker_output_type,
        mock_pipeline_stats
    ):
        """Test that output directory is created."""
        runner = CLIPipelineRunner()
        output_file = tmp_path / "nested" / "dir" / "output.jsonl"
        queries = ["Query 1"]

        with patch('app.core.pipeline_cli.create_splitter_agent'):
            with patch('app.core.pipeline_cli.create_worker_agent'):
                with patch('app.core.pipeline_cli.run_parallel_pipeline') as mock_run:
                    mock_run.return_value = mock_pipeline_stats

                    await runner.run(
                        queries=queries,
                        output_file=output_file,
                        splitter_output_type=splitter_output_type,
                        worker_output_type=worker_output_type
                    )

                    # Verify parent directory was created
                    assert output_file.parent.exists()

    @pytest.mark.asyncio
    async def test_uses_default_max_concurrent(
        self,
        tmp_path,
        splitter_output_type,
        worker_output_type,
        mock_pipeline_stats
    ):
        """Test that default max_concurrent from settings is used."""
        runner = CLIPipelineRunner()
        output_file = tmp_path / "output.jsonl"
        queries = ["Query 1"]

        with patch('app.core.pipeline_cli.settings') as mock_settings:
            mock_settings.MAX_CONCURRENT_TASKS = 7

            with patch('app.core.pipeline_cli.create_splitter_agent'):
                with patch('app.core.pipeline_cli.create_worker_agent'):
                    with patch('app.core.pipeline_cli.run_parallel_pipeline') as mock_run:
                        mock_run.return_value = mock_pipeline_stats

                        await runner.run(
                            queries=queries,
                            output_file=output_file,
                            splitter_output_type=splitter_output_type,
                            worker_output_type=worker_output_type,
                            max_concurrent=None  # Use default
                        )

                        # Verify default was used
                        call_kwargs = mock_run.call_args[1]
                        assert call_kwargs["max_concurrent"] == 7
