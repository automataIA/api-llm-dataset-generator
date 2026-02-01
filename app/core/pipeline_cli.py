"""
Pipeline CLI Wrapper

Provides CLI integration for the Splitter-Worker pipeline.
"""

from pathlib import Path
from typing import Optional

from loguru import logger
from pydantic import BaseModel

from app.config import settings
from app.core.agents import create_splitter_agent, create_worker_agent
from app.core.pipeline import run_parallel_pipeline


class CLIPipelineRunner:
    """Runs pipeline from CLI with progress reporting."""

    async def run(
        self,
        queries: list[str],
        output_file: Path,
        splitter_output_type: type[BaseModel],
        worker_output_type: type[BaseModel],
        max_concurrent: Optional[int] = None,
    ) -> dict:
        """
        Run the Splitter-Worker pipeline.

        Args:
            queries: List of queries to process
            output_file: Path to output JSONL file
            splitter_output_type: Pydantic model for splitter output
            worker_output_type: Pydantic model for worker output
            max_concurrent: Maximum concurrent tasks (defaults to settings)

        Returns:
            Dictionary with statistics
        """
        max_concurrent = max_concurrent or settings.MAX_CONCURRENT_TASKS

        logger.info(f"🚀 Starting pipeline with {len(queries)} queries")
        logger.info(f"   Max concurrent: {max_concurrent}")
        logger.info(f"   Output: {output_file}")

        # Create agents
        logger.debug("Creating splitter and worker agents...")
        splitter_agent = create_splitter_agent(splitter_output_type)
        worker_agent = create_worker_agent(worker_output_type)

        # Ensure output directory exists
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Run pipeline
        stats = await run_parallel_pipeline(
            queries=queries,
            splitter_agent=splitter_agent,
            worker_agent=worker_agent,
            output_file=str(output_file),
            max_concurrent=max_concurrent,
        )

        # Log summary
        logger.success("✅ Pipeline complete!")
        logger.info(f"   Total results: {stats['total_results']}")
        logger.info(f"   Success: {stats['success_count']}")
        logger.info(f"   Errors: {stats['error_count']}")
        logger.info(f"   Sub-queries: {stats['total_sub_queries']}")
        logger.info(f"   Time: {stats['total_time_seconds']:.2f}s")
        logger.info(f"   Rate: {stats['queries_per_second']:.2f} q/s")

        return stats
