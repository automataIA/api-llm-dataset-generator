"""
API Schema Extractor Endpoints

FastAPI endpoints for extracting OpenAPI schemas from API URLs.
"""

import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, HttpUrl
from loguru import logger

from app.extractors import OpenAPIExtractor


# Request/Response Models
class ExtractFromUrlRequest(BaseModel):
    """Request to extract schema from API URL."""

    api_url: HttpUrl = Field(
        ...,
        description="Base URL of the API (e.g., https://api.example.com)"
    )
    discover: bool = Field(
        default=True,
        description="Whether to try auto-discovery of standard endpoints"
    )


class ExtractFromUrlResponse(BaseModel):
    """Response from schema extraction."""

    success: bool
    message: str
    spec_path: Optional[str] = None
    spec_summary: Optional[dict] = None


class ListSchemasResponse(BaseModel):
    """Response listing all extracted schemas."""

    schemas: list[dict]
    count: int


class SchemaDetailResponse(BaseModel):
    """Response with detailed schema information."""

    info: dict
    operations: list[dict]
    paths_count: int


from app.config import settings

# Router
router = APIRouter(
    prefix="/extract",
    tags=["Schema Extraction"],
)


@router.post(
    "/from-url",
    response_model=ExtractFromUrlResponse,
    summary="Extract OpenAPI schema from API URL",
    description="Attempts to discover and extract OpenAPI/Swagger specification from the given API URL.",
)
async def extract_from_url(request: ExtractFromUrlRequest) -> ExtractFromUrlResponse:
    """
    Extract OpenAPI schema from an API URL.

    This endpoint will:
    1. Try standard OpenAPI endpoints (/swagger.json, /openapi.json, etc.)
    2. Parse the schema (JSON or YAML)
    3. Save it to the data/schemas directory
    4. Return a summary of the extracted schema

    Args:
        request: Extraction request with API URL

    Returns:
        ExtractFromUrlResponse with extraction results
    """
    try:
        api_url = str(request.api_url)
        extractor = OpenAPIExtractor()

        # Extract the schema
        if request.discover:
            spec = await extractor.discover_endpoints(api_url)
        else:
            spec = await extractor.from_url(api_url)

        if spec is None:
            return ExtractFromUrlResponse(
                success=False,
                message=f"No OpenAPI spec found at {api_url}"
            )

        # Validate the spec
        if not extractor.validate_spec(spec):
            return ExtractFromUrlResponse(
                success=False,
                message="Extracted content is not a valid OpenAPI specification"
            )

        # Generate filename from API info
        info = extractor.get_api_info(spec)
        api_name = info.get("title", "api").lower().replace(" ", "_").replace("-", "_")
        version = info.get("version", "v1")
        filename = f"{api_name}_{version}.json"

        # Save the schema
        schemas_dir = Path(settings.DATA_DIR) / "schemas"
        spec_path = schemas_dir / filename
        spec_path.parent.mkdir(parents=True, exist_ok=True)

        with open(spec_path, "w") as f:
            json.dump(spec, f, indent=2)

        logger.success(f"Extracted and saved schema: {spec_path}")

        # Get summary
        operations = extractor.get_operations(spec)
        spec_summary = {
            "title": info.get("title"),
            "version": info.get("version"),
            "operations_count": len(operations),
            "paths": list(spec.get("paths", {}).keys()),
        }

        return ExtractFromUrlResponse(
            success=True,
            message=f"Successfully extracted OpenAPI spec from {api_url}",
            spec_path=str(spec_path),
            spec_summary=spec_summary,
        )

    except Exception as e:
        logger.error(f"Extraction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract schema: {str(e)}"
        )


@router.get(
    "/schemas",
    response_model=ListSchemasResponse,
    summary="List all extracted schemas",
)
async def list_schemas() -> ListSchemasResponse:
    """
    List all extracted OpenAPI schemas stored in data/schemas.

    Returns:
        ListSchemasResponse with schema information
    """
    schemas_dir = Path(settings.DATA_DIR) / "schemas"
    
    if not schemas_dir.exists():
        return ListSchemasResponse(schemas=[], count=0)

    schemas = []
    for schema_file in schemas_dir.glob("*.json"):
        try:
            with open(schema_file) as f:
                spec = json.load(f)

            extractor = OpenAPIExtractor()
            info = extractor.get_api_info(spec)
            operations = extractor.get_operations(spec)

            schemas.append({
                "filename": schema_file.name,
                "path": str(schema_file),
                "title": info.get("title"),
                "version": info.get("version"),
                "operations_count": len(operations),
                "size_bytes": schema_file.stat().st_size,
            })
        except Exception as e:
            logger.warning(f"Could not read schema {schema_file}: {e}")
            schemas.append({
                "filename": schema_file.name,
                "path": str(schema_file),
                "error": str(e),
            })

    return ListSchemasResponse(schemas=schemas, count=len(schemas))


@router.get(
    "/schemas/{schema_name}",
    response_model=SchemaDetailResponse,
    summary="Get schema details",
)
async def get_schema_details(schema_name: str) -> SchemaDetailResponse:
    """
    Get detailed information about a specific schema.

    Args:
        schema_name: Name of the schema file

    Returns:
        SchemaDetailResponse with detailed schema information
    """
    schemas_dir = Path(settings.DATA_DIR) / "schemas"
    schema_path = schemas_dir / schema_name

    if not schema_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Schema not found: {schema_name}"
        )

    try:
        with open(schema_path) as f:
            spec = json.load(f)

        extractor = OpenAPIExtractor()
        info = extractor.get_api_info(spec)
        operations = extractor.get_operations(spec)

        return SchemaDetailResponse(
            info=info,
            operations=operations,
            paths_count=len(spec.get("paths", {})),
        )
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON in schema file: {schema_name}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error reading schema: {str(e)}"
        )


@router.delete(
    "/schemas/{schema_name}",
    summary="Delete a schema",
)
async def delete_schema(schema_name: str) -> dict[str, str]:
    """
    Delete an extracted schema file.

    Args:
        schema_name: Name of the schema file to delete

    Returns:
        Success message
    """
    schemas_dir = Path(settings.DATA_DIR) / "schemas"
    schema_path = schemas_dir / schema_name

    if not schema_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Schema not found: {schema_name}"
        )

    try:
        schema_path.unlink()
        logger.info(f"Deleted schema: {schema_name}")
        return {"message": f"Schema deleted: {schema_name}"}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error deleting schema: {str(e)}"
        )
