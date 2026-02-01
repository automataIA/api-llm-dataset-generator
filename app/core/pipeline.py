"""
Pipeline Module

Refactored Splitter-Worker pipeline for processing queries.
Extracted from utility/generate_training_data.py for reusability.
"""

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic_ai import UsageLimits

from .agents import create_splitter_agent, create_worker_agent


# ============================================================================
# DEFAULT LIMITS (to prevent token overspend)
# ============================================================================

DEFAULT_SPLITTER_LIMITS = UsageLimits(
    request_limit=5,        # Max 5 retry attempts
    response_tokens_limit=500,    # Splitter output is short
)

DEFAULT_WORKER_LIMITS = UsageLimits(
    request_limit=3,        # Max 3 retry attempts
    response_tokens_limit=200,    # Worker output is very short (single JSON)
)


# ============================================================================
# PIPELINE RESULT
# ============================================================================

@dataclass
class PipelineResult:
    """Result from processing a single query through the pipeline."""

    original_query: str
    split_queries: list[str] = field(default_factory=list)
    structured_outputs: list[dict] = field(default_factory=list)
    success: bool = True
    error: str | None = None
    processing_time_ms: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary for JSONL serialization."""
        return {
            "original_query": self.original_query,
            "pipeline_trace": {
                "split_queries": self.split_queries,
                "structured_outputs": self.structured_outputs,
            },
            "metadata": {
                "success": self.success,
                "error": self.error,
                "processing_time_ms": self.processing_time_ms,
            },
        }


# ============================================================================
# PIPELINE FUNCTIONS
# ============================================================================

async def process_single_query(
    query: str,
    splitter_agent,
    worker_agent,
    semaphore: asyncio.Semaphore | None = None,
    query_idx: int = 0,
    total_queries: int = 0,
    splitter_limits: UsageLimits | None = None,
    worker_limits: UsageLimits | None = None,
) -> PipelineResult:
    """
    Process a single query through the Splitter-Worker pipeline.

    Args:
        query: The original user query
        splitter_agent: Agent for splitting complex queries
        worker_agent: Agent for extracting structured data
        semaphore: Optional semaphore to control concurrency
        query_idx: Index of this query (for logging)
        total_queries: Total number of queries (for logging)
        splitter_limits: Usage limits for splitter agent
        worker_limits: Usage limits for worker agent

    Returns:
        PipelineResult with structured outputs or error
    """
    if semaphore is None:
        semaphore = asyncio.Semaphore(1)

    if splitter_limits is None:
        splitter_limits = DEFAULT_SPLITTER_LIMITS

    if worker_limits is None:
        worker_limits = DEFAULT_WORKER_LIMITS

    async with semaphore:
        start_time = datetime.now()
        result = PipelineResult(original_query=query)

        try:
            logger.debug(f"[{query_idx + 1}/{total_queries}] Processing: '{query[:50]}...'")

            # STEP 1: Split the query
            split_result = await splitter_agent.run(query, usage_limits=splitter_limits)
            result.split_queries = split_result.output.queries
            logger.info(f"[{query_idx + 1}] Split into {len(result.split_queries)} sub-queries")

            # STEP 2: Process all sub-queries IN PARALLEL
            worker_tasks = [
                worker_agent.run(sub_q, usage_limits=worker_limits)
                for sub_q in result.split_queries
            ]
            worker_results = await asyncio.gather(*worker_tasks, return_exceptions=True)

            # Collect results, handling any individual failures
            for sub_q, worker_result in zip(result.split_queries, worker_results):
                if isinstance(worker_result, Exception):
                    logger.warning(f"[{query_idx + 1}] Worker failed for '{sub_q}': {worker_result}")
                    result.structured_outputs.append({"error": str(worker_result), "sub_query": sub_q})
                else:
                    result.structured_outputs.append(worker_result.output.model_dump())

            result.success = True
            logger.success(f"[{query_idx + 1}/{total_queries}] Completed: {len(result.structured_outputs)} results")

        except Exception as e:
            result.success = False
            result.error = str(e)
            logger.error(f"[{query_idx + 1}/{total_queries}] Failed: {e}")

            # Log validation errors in detail
            try:
                import pydantic_core
                if isinstance(e, pydantic_core.ValidationError):
                    logger.error(f"Validation details: {e.errors()}")
            except ImportError:
                pass

        finally:
            elapsed = (datetime.now() - start_time).total_seconds() * 1000
            result.processing_time_ms = elapsed

        return result


async def incremental_writer(
    output_queue: asyncio.Queue,
    output_file: str,
    total_expected: int,
) -> dict:
    """
    Background task that writes results to JSONL as they complete.

    Args:
        output_queue: Queue receiving PipelineResult objects
        output_file: Path to output JSONL file
        total_expected: Total number of results expected

    Returns:
        Summary statistics
    """
    success_count = 0
    error_count = 0
    total_results = 0
    total_sub_queries = 0

    with open(output_file, "a") as f:  # Append mode for crash-safety
        while True:
            result = await output_queue.get()

            # Sentinel value to stop
            if result is None:
                break

            # Write immediately and flush for crash safety
            f.write(json.dumps(result.to_dict()) + "\n")
            f.flush()

            # Update stats
            total_results += 1
            total_sub_queries += len(result.structured_outputs)
            if result.success:
                success_count += 1
            else:
                error_count += 1

            # Progress logging every 10 results
            if total_results % 10 == 0:
                logger.info(f"Progress: {total_results}/{total_expected} saved ({success_count} ok, {error_count} errors)")

    return {
        "total_results": total_results,
        "success_count": success_count,
        "error_count": error_count,
        "total_sub_queries": total_sub_queries,
    }


async def run_parallel_pipeline(
    queries: list[str],
    splitter_agent,
    worker_agent,
    output_file: str,
    max_concurrent: int = 5,
    splitter_limits: UsageLimits | None = None,
    worker_limits: UsageLimits | None = None,
) -> dict:
    """
    Run the Splitter-Worker pipeline in parallel with incremental saving.

    Args:
        queries: List of queries to process
        splitter_agent: Agent for splitting complex queries
        worker_agent: Agent for extracting structured data
        output_file: Path to output JSONL file
        max_concurrent: Maximum number of concurrent query processing tasks
        splitter_limits: Usage limits for splitter agent
        worker_limits: Usage limits for worker agent

    Returns:
        Summary statistics
    """
    logger.info(f"Starting parallel pipeline: {len(queries)} queries, max_concurrent={max_concurrent}")

    # Clear output file (fresh start)
    with open(output_file, "w") as f:
        pass  # Truncate file

    # Setup concurrency control
    semaphore = asyncio.Semaphore(max_concurrent)
    output_queue: asyncio.Queue = asyncio.Queue()

    # Start background writer
    writer_task = asyncio.create_task(
        incremental_writer(output_queue, output_file, len(queries))
    )

    # Create all processing tasks
    start_time = datetime.now()
    processing_tasks = [
        process_single_query(
            query,
            splitter_agent,
            worker_agent,
            semaphore,
            idx,
            len(queries),
            splitter_limits,
            worker_limits,
        )
        for idx, query in enumerate(queries)
    ]

    # Run all tasks and collect results as they complete
    for coro in asyncio.as_completed(processing_tasks):
        result = await coro
        await output_queue.put(result)

    # Signal writer to stop
    await output_queue.put(None)

    # Wait for writer to finish
    stats = await writer_task

    elapsed = (datetime.now() - start_time).total_seconds()
    stats["total_time_seconds"] = elapsed
    stats["queries_per_second"] = len(queries) / elapsed if elapsed > 0 else 0

    return stats


def create_default_agents(
    splitter_output_type: type,
    worker_output_type: type,
) -> tuple:
    """
    Create default splitter and worker agents.

    Args:
        splitter_output_type: Pydantic model for splitter output
        worker_output_type: Pydantic model for worker output

    Returns:
        Tuple of (splitter_agent, worker_agent)
    """
    splitter_agent = create_splitter_agent(splitter_output_type)
    worker_agent = create_worker_agent(worker_output_type)
    return splitter_agent, worker_agent
