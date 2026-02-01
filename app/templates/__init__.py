"""
Query Template Generation Package

Generates natural language query templates from OpenAPI specifications
using templating and LLM-powered dynamic generation.
"""

from .generator import QueryTemplateGenerator, TemplateManager

__all__ = [
    "QueryTemplateGenerator",
    "TemplateManager",
]
