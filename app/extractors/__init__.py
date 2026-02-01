"""
API Schema Extractors Package

Provides tools for extracting OpenAPI/Swagger schemas from various sources:
- Direct URL endpoints (swagger.json, openapi.yaml)
- Auto-discovery of standard endpoints
- Traffic capture via mitmproxy2swagger
- LLM-based extraction from unstructured docs
- Smart extraction with automatic fallback
"""

from .openapi_extractor import OpenAPIExtractor
from .api_crawler import HATEOASCrawler, extract_api_schema
from .smart_extractor import SmartExtractor, smart_extract

__all__ = [
    "OpenAPIExtractor",
    "HATEOASCrawler",
    "extract_api_schema",
    "SmartExtractor",
    "smart_extract",
]
