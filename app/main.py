"""
Synthetic Dataset Generation Service - Main FastAPI Application

A service for extracting API schemas and generating training datasets
for FunctionGemma function calling.

Usage:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from loguru import logger

from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.middleware import SlowAPIMiddleware

from app.api import extractor_router, datasets_router, jobs_router
from app.config import settings


# Configuration
TITLE = "Synthetic Dataset Generation Service"
DESCRIPTION = """
## Service for generating training datasets from API specifications

### Features:
1. **Schema Extraction**: Extract OpenAPI/Swagger schemas from API URLs
2. **Dataset Generation Jobs**: Create jobs to generate synthetic training data with LLM-powered 2-phase approach
3. **Job Status Polling**: Check job progress and get download URL when ready
4. **Dataset Download**: Retrieve generated datasets via REST API

### RESTful API Pattern:
1. **POST /jobs** - Create a new dataset generation job
2. **GET /jobs/{id}** - Get job status + download URL when completed
3. **GET /datasets/{file}** - Download the generated dataset file

### Example:
```bash
# 1. Create a job
curl -X POST http://localhost:8000/jobs \\
  -H "Content-Type: application/json" \\
  -d '{
    "source": "https://api.example.com/openapi.json",
    "variations": 10,
    "template": "functiongemma",
    "llm_base_url": "http://localhost:11434/v1",
    "model": "ollama:mistral-nemo"
  }'

# Response: {"job_id": "job_20260201_123456", "status": "pending", ...}

# 2. Poll for status
curl http://localhost:8000/jobs/job_20260201_123456

# Response when running: {"status": "running", "progress": 50, ...}
# Response when completed: {"status": "completed", "download_url": "/datasets/dataset_functiongemma.jsonl", ...}

# 3. Download dataset
curl http://localhost:8000/datasets/dataset_functiongemma.jsonl -o dataset.jsonl
```
"""

VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info(f"Starting {TITLE} v{VERSION}")

    # Create necessary directories
    data_dir = Path(settings.DATA_DIR)
    (data_dir / "schemas").mkdir(parents=True, exist_ok=True)
    (data_dir / "datasets").mkdir(parents=True, exist_ok=True)
    Path("utility/schemas/extracted").mkdir(parents=True, exist_ok=True)

    logger.info(f"Directories initialized in {data_dir}")

    yield

    # Shutdown
    logger.info("Shutting down service")


# Create FastAPI application
app = FastAPI(
    title=TITLE,
    description=DESCRIPTION,
    version=VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting
limiter = Limiter(key_func=get_remote_address, default_limits=[settings.RATE_LIMIT])
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)


# API key auth middleware
@app.middleware("http")
async def api_key_auth(request, call_next):
    if settings.API_KEY and request.url.path not in ("/", "/health", "/docs", "/redoc", "/openapi.json"):
        if request.headers.get("X-API-Key") != settings.API_KEY:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})
    return await call_next(request)


# Include routers
app.include_router(extractor_router)
app.include_router(jobs_router)
app.include_router(datasets_router)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with service information."""
    return {
        "service": TITLE,
        "version": VERSION,
        "status": "running",
        "docs": "/docs",
        "endpoints": {
            "jobs": {
                "create": "POST /jobs",
                "status": "GET /jobs/{id}"
            },
            "datasets": {
                "list": "GET /datasets",
                "download": "GET /datasets/{filename}"
            },
            "extraction": "/extract"
        },
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": TITLE,
        "version": VERSION,
    }


@app.get("/status", tags=["Status"])
async def service_status():
    """Service status with statistics."""
    from pathlib import Path

    data_dir = Path(settings.DATA_DIR)
    schemas_dir = data_dir / "schemas"
    datasets_dir = data_dir / "datasets"

    schema_count = len(list(schemas_dir.glob("*.json"))) if schemas_dir.exists() else 0
    dataset_count = len(list(datasets_dir.glob("*.jsonl"))) if datasets_dir.exists() else 0

    return {
        "service": TITLE,
        "version": VERSION,
        "statistics": {
            "extracted_schemas": schema_count,
            "generated_datasets": dataset_count,
        },
        "endpoints": {
            "jobs": "POST /jobs, GET /jobs/{id}",
            "datasets": "GET /datasets, GET /datasets/{filename}",
            "extract_from_url": "/extract/from-url",
            "list_schemas": "/extract/schemas",
        },
    }


@app.get("/metrics", tags=["Observability"])
async def metrics_endpoint():
    """
    Prometheus metrics endpoint.

    Returns metrics in Prometheus text format if metrics are enabled.
    Useful for monitoring with Prometheus/Grafana.
    """
    from fastapi import Response
    from app.core.metrics import get_metrics_content

    content, content_type = get_metrics_content()

    if content is None:
        return {
            "error": "Metrics not enabled",
            "message": "Set ENABLE_METRICS=true to enable metrics collection"
        }

    return Response(content=content, media_type=content_type)


# Custom OpenAPI schema
def custom_openapi():
    """Generate custom OpenAPI schema."""
    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title=TITLE,
        version=VERSION,
        description=DESCRIPTION,
        routes=app.routes,
    )

    # Add custom tags
    openapi_schema["tags"] = [
        {
            "name": "Schema Extraction",
            "description": "Extract OpenAPI/Swagger schemas from API URLs",
        },
        {
            "name": "Dataset Generation",
            "description": "Generate training datasets from API schemas",
        },
        {
            "name": "Health",
            "description": "Health check and status endpoints",
        },
    ]

    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi


# Exception handlers
@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle ValueError exceptions."""
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": str(exc)},
    )


@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(request, exc):
    """Handle FileNotFoundError exceptions."""
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"error": str(exc)},
    )


if __name__ == "__main__":
    import uvicorn
    from app.config import settings

    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True,
        log_level=settings.LOG_LEVEL.lower(),
    )
