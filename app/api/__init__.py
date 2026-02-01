"""
FastAPI Endpoints Package

REST API endpoints for the dataset generation service.
"""

from .extractor import router as extractor_router
from .generator import router as datasets_router
from .jobs import router as jobs_router

__all__ = ["extractor_router", "datasets_router", "jobs_router"]
