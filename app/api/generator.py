"""
Dataset Endpoints

FastAPI endpoints for listing and downloading generated datasets.
The job creation and management is now in jobs.py
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from loguru import logger

from app.config import settings


# Response Models
class ListDatasetsResponse(BaseModel):
    """Response listing all generated datasets."""

    datasets: list[dict]
    count: int


# Router
router = APIRouter(
    prefix="/datasets",
    tags=["Datasets"],
)


# ============================================================================
# ENDPOINTS
# ============================================================================

@router.get(
    "",
    response_model=ListDatasetsResponse,
    summary="List all generated datasets",
)
async def list_datasets() -> ListDatasetsResponse:
    """
    List all generated training datasets.

    Returns:
        ListDatasetsResponse with dataset information
    """
    datasets_dir = Path(settings.DATA_DIR) / "datasets"

    if not datasets_dir.exists():
        return ListDatasetsResponse(datasets=[], count=0)

    datasets = []
    for dataset_file in datasets_dir.glob("*.jsonl"):
        try:
            # Count lines
            with open(dataset_file) as f:
                line_count = sum(1 for _ in f)

            datasets.append({
                "filename": dataset_file.name,
                "download_url": f"/datasets/{dataset_file.name}",
                "samples": line_count,
                "size_bytes": dataset_file.stat().st_size,
                "created": datetime.fromtimestamp(dataset_file.stat().st_ctime).isoformat(),
            })
        except Exception as e:
            logger.warning(f"Could not read dataset {dataset_file}: {e}")
            datasets.append({
                "filename": dataset_file.name,
                "error": str(e),
            })

    return ListDatasetsResponse(datasets=datasets, count=len(datasets))


@router.get(
    "/{dataset_name}",
    summary="Download dataset file",
)
async def download_dataset(dataset_name: str):
    """
    Download a generated dataset file.

    This is the final static resource endpoint.
    Use the download_url from GET /jobs/{id} to get this URL.

    Args:
        dataset_name: Name of the dataset file

    Returns:
        FileResponse with the dataset
    """
    from fastapi.responses import FileResponse

    datasets_dir = Path(settings.DATA_DIR) / "datasets"
    dataset_path = datasets_dir / dataset_name

    if not dataset_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset not found: {dataset_name}"
        )

    return FileResponse(
        path=dataset_path,
        media_type="application/jsonl",
        filename=dataset_name,
    )
