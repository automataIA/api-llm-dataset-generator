"""
Core Pipeline Components

Refactored components from the original generate_training_data.py:
- Agent factory for creating LLM agents
- Pipeline for Splitter-Worker processing
- Validators for dataset quality
"""

from .agents import create_splitter_agent, create_worker_agent
from .pipeline import PipelineResult, process_single_query, run_parallel_pipeline
from .validators import DatasetValidator, ValidationResult

__all__ = [
    "create_splitter_agent",
    "create_worker_agent",
    "PipelineResult",
    "process_single_query",
    "run_parallel_pipeline",
    "DatasetValidator",
    "ValidationResult",
]
