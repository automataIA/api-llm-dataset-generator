"""
Agent Factory Module

Factory functions for creating LLM agents with different models and configurations.
"""

import os
from typing import Any

from pydantic import BaseModel
from pydantic_ai import Agent
from loguru import logger


# Default system prompts
DEFAULT_SPLITTER_PROMPT = (
    "You are an intelligent query planner. Split complex queries into distinct, "
    "FULLY STANDALONE sub-queries. CRITICAL RULES:\n"
    "1. Each sub-query MUST preserve ALL specific modifiers (units, countries, conditions) "
    "mentioned for that entity in the original query.\n"
    "2. NEVER use elliptical phrases like 'How about X?' or 'And Y?' - each query must be complete.\n"
    "3. If a modifier applies to one entity only, include it only in that sub-query.\n"
    "4. If no modifier is specified, omit it from the sub-query.\n\n"
    "Examples:\n"
    "- 'Rome in celsius and Paris in fahrenheit' → "
    "['What is the weather in Rome in celsius?', 'What is the weather in Paris in fahrenheit?']\n"
    "- 'Weather in Tokyo, London, and Sydney' → "
    "['What is the weather in Tokyo?', 'What is the weather in London?', 'What is the weather in Sydney?']\n"
    "- 'Temperature in Berlin Germany and Madrid Spain' → "
    "['What is the temperature in Berlin, Germany?', 'What is the temperature in Madrid, Spain?']"
)

DEFAULT_WORKER_PROMPT = (
    "You are an API parameter extraction specialist. "
    "Extract structured parameters from natural language queries for API calls.\n\n"
    "Your task:\n"
    "1. Identify all parameter names and values in the user's query\n"
    "2. Return ONLY valid JSON with exact parameter names matching the API spec\n"
    "3. Infer appropriate data types (string, number, boolean)\n"
    "4. If a parameter is unclear or missing, omit it from the JSON\n\n"
    "Output format: {\"param1\": \"value1\", \"param2\": 123}\n"
    "Do NOT include explanations, markdown, or extra text - ONLY the JSON object."
)


def create_splitter_agent(
    output_type: type[BaseModel],
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    retries: int = 2,
) -> Agent:
    """
    Create a Splitter agent for decomposing complex queries.

    The Splitter agent is responsible for understanding complex user queries
    and breaking them down into independent, standalone sub-queries.

    Args:
        output_type: Pydantic BaseModel for structured output
        model: Model name (default: from settings)
        system_prompt: System prompt for the agent
        temperature: Sampling temperature (0.0 = deterministic)
        retries: Number of retries on failure

    Returns:
        Configured Agent instance
    """
    from app.config import settings
    
    model = model or settings.SPLITTER_MODEL
    system_prompt = system_prompt or DEFAULT_SPLITTER_PROMPT

    logger.info(f"Creating splitter agent with model: {model}")

    return Agent(
        model,
        output_type=output_type,
        system_prompt=system_prompt,
        model_settings={"temperature": temperature},
        retries=retries,
    )


def create_worker_agent(
    output_type: type[BaseModel],
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    retries: int = 2,
) -> Agent:
    """
    Create a Worker agent for extracting structured data.

    The Worker agent is responsible for processing simple, standalone queries
    and extracting structured JSON representations.

    Args:
        output_type: Pydantic BaseModel for structured output
        model: Model name (default: from settings)
        system_prompt: System prompt for the agent
        temperature: Sampling temperature (0.0 = deterministic)
        retries: Number of retries on failure

    Returns:
        Configured Agent instance
    """
    from app.config import settings

    model = model or settings.WORKER_MODEL
    system_prompt = system_prompt or DEFAULT_WORKER_PROMPT

    logger.info(f"Creating worker agent with model: {model}")

    return Agent(
        model,
        output_type=output_type,
        system_prompt=system_prompt,
        model_settings={"temperature": temperature},
        retries=retries,
    )


def create_agent(
    agent_type: str,
    output_type: type[BaseModel],
    model: str | None = None,
    **kwargs: Any,
) -> Agent:
    """
    Generic factory for creating agents.

    Args:
        agent_type: Type of agent ("splitter" or "worker")
        output_type: Pydantic BaseModel for structured output
        model: Model name (uses default if not specified)
        **kwargs: Additional arguments passed to the specific factory

    Returns:
        Configured Agent instance

    Raises:
        ValueError: If agent_type is not recognized
    """
    if agent_type == "splitter":
        return create_splitter_agent(output_type, model, **kwargs)
    elif agent_type == "worker":
        return create_worker_agent(output_type, model, **kwargs)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}. Use 'splitter' or 'worker'.")
