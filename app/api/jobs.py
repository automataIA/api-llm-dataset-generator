"""
Dataset Generation Jobs Endpoints

RESTful endpoints for managing dataset generation jobs.
Following the pattern: POST /jobs, GET /jobs/{id}, GET /datasets/{file}
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, status, BackgroundTasks
from pydantic import BaseModel, Field
from loguru import logger

from app.extractors import SmartExtractor, OpenAPIExtractor
from app.templates import QueryTemplateGenerator
from app.templates.generator import generate_samples_with_arguments
from app.templates.parameter_pool import ParameterPoolGenerator
from app.templates.template_loader import TemplateLoader
from app.templates.template_transformer import TemplateTransformer

from app.config import settings
from app.core.validators import deduplicate_samples, add_provenance, atomic_write_jsonl


# Request/Response Models
class CreateJobRequest(BaseModel):
    """Request to create a dataset generation job."""

    source: str = Field(
        description="API URL or path to schema file"
    )
    variations: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of template variations per operation"
    )
    complexity: str = Field(
        default="medium",
        description="Query complexity level"
    )
    template: str = Field(
        ...,
        description="Output format template (required): 'functiongemma' or 'sharegpt'"
    )
    llm_base_url: Optional[str] = Field(
        default=None,
        description="LLM service base URL (OpenAI-style API, default: Ollama from settings)"
    )
    model: Optional[str] = Field(
        default=None,
        description="Model name (default: mistral-nemo from settings)"
    )
    output: Optional[str] = Field(
        default=None,
        description="Output file path (default: data/datasets/dataset_{template}.jsonl)"
    )


class CreateJobResponse(BaseModel):
    """Response from job creation."""

    job_id: str
    status: str
    message: str


class JobStatus(BaseModel):
    """Status of a dataset generation job."""

    job_id: str
    status: str  # pending, running, completed, failed
    progress: int
    total: int
    message: str
    download_url: Optional[str] = None


# Router
router = APIRouter(
    prefix="/jobs",
    tags=["Jobs"],
)

# In-memory job tracking (in production, use Redis or database)
_running_jobs: dict[str, JobStatus] = {}


def _run_dataset_generation(
    job_id: str,
    source: str,
    variations: int,
    complexity: str,
    template: str,
    llm_base_url: Optional[str] = None,
    model: Optional[str] = None,
    output: Optional[str] = None,
):
    """
    Background task for dataset generation using CLI-style pipeline.

    Pipeline steps:
    1. Extract API structure with SmartExtractor
    2. Generate parameter pools with LLM
    3. Generate query templates with LLM
    4. Generate combinations (algorithmic)
    5. Deduplicate and add provenance
    6. Transform to output format
    7. Validate and save

    Args:
        job_id: Unique job identifier
        source: API URL or file path
        variations: Number of template variations per operation
        complexity: Query complexity level
        template: Output format template (functiongemma/sharegpt)
        llm_base_url: Optional LLM service URL
        model: Optional model name
        output: Optional output file path
    """

    # Set LLM URL if provided
    if llm_base_url:
        os.environ["OLLAMA_BASE_URL"] = llm_base_url

    # Use provided model or fallback to settings
    model_name = model or settings.GENERATOR_MODEL

    datasets_dir = Path(settings.DATA_DIR) / "datasets"

    try:
        _running_jobs[job_id].status = "running"
        _running_jobs[job_id].message = "Extracting API structure..."

        # ──────────────────────────────────────────────────────────────
        # STEP 1: Extract API Structure (SmartExtractor)
        # ──────────────────────────────────────────────────────────────
        source_path = Path(source)
        is_local_file = source_path.exists()
        is_direct_spec = source.endswith(('.json', '.yaml', '.yml'))

        if is_local_file:
            logger.info(f"📄 Loading from file: {source}")
            extractor = SmartExtractor(source)
            spec = _run_async(extractor.extract_with_fallback(
                openapi_path=source,
                force_manual=False
            ))
        elif is_direct_spec:
            logger.info(f"🌐 Downloading OpenAPI spec from URL")
            extractor = SmartExtractor(source)
            spec = _run_async(extractor.extract_with_fallback(
                openapi_path=source,
                force_manual=False
            ))
        else:
            logger.info(f"🔍 Attempting API discovery...")
            extractor = SmartExtractor(source)
            spec = _run_async(extractor.extract_with_fallback())

        if not spec or not spec.get("paths"):
            raise RuntimeError("Could not extract valid API specification")

        operations = OpenAPIExtractor.get_operations(spec)
        logger.success(f"✓ Found {len(operations)} operations")

        _running_jobs[job_id].progress = 20

        # ──────────────────────────────────────────────────────────────
        # STEP 2: Calculate Distribution
        # ──────────────────────────────────────────────────────────────
        num_operations = len(operations)
        templates_per_op = variations
        combinations_per_template = 1
        samples_per_op = templates_per_op * combinations_per_template
        expected_total_samples = num_operations * samples_per_op

        _running_jobs[job_id].total = expected_total_samples
        logger.info(f"📊 Operations: {num_operations}, Variations: {variations}, Expected samples: {expected_total_samples}")

        _running_jobs[job_id].progress = 30
        _running_jobs[job_id].message = "Generating parameter pools via LLM..."

        # ──────────────────────────────────────────────────────────────
        # STEP 3: Generate Parameter Pools (LLM)
        # ──────────────────────────────────────────────────────────────
        pool_gen = ParameterPoolGenerator(model_name=model_name)
        params_pool = _run_async(pool_gen.generate(spec))

        total_params = sum(len(pool) for pool in params_pool.values()) if params_pool else 0
        logger.success(f"✓ Generated pools for {len(params_pool) if params_pool else 0} operations ({total_params} values)")

        _running_jobs[job_id].progress = 50
        _running_jobs[job_id].message = "Generating query templates via LLM..."

        # ──────────────────────────────────────────────────────────────
        # STEP 4: Generate Templates (LLM)
        # ──────────────────────────────────────────────────────────────
        template_gen = QueryTemplateGenerator(params_pool=params_pool, model_name=model_name)

        try:
            templates = _run_async(template_gen.generate_from_openapi_async(
                spec,
                num_variations=templates_per_op,
                use_llm=True
            ))
            total_templates = sum(len(t) for t in templates.values()) if templates else 0
            logger.success(f"✓ Generated {total_templates} templates across {len(templates) if templates else 0} operations")
        except Exception as e:
            logger.warning(f"Template generation failed: {e}, falling back to static...")
            templates = template_gen.generate_from_openapi(spec, num_variations=templates_per_op)

        _running_jobs[job_id].progress = 70
        _running_jobs[job_id].message = "Generating combinations..."

        # ──────────────────────────────────────────────────────────────
        # STEP 5: Generate Combinations (Algorithmic)
        # ──────────────────────────────────────────────────────────────
        samples = []
        for op_id, op_templates in templates.items():
            op_samples = generate_samples_with_arguments(
                templates=op_templates,
                params_pool=params_pool,
                operation_id=op_id,
                openapi_spec=spec,
                num_samples=samples_per_op
            )
            for sample in op_samples:
                sample["complexity"] = complexity
            samples.extend(op_samples)

        logger.success(f"✓ Generated {len(samples)} total samples")

        _running_jobs[job_id].progress = 80
        _running_jobs[job_id].message = "Processing samples..."

        # ──────────────────────────────────────────────────────────────
        # STEP 6: Deduplicate and Add Provenance
        # ──────────────────────────────────────────────────────────────
        original_count = len(samples)
        samples = deduplicate_samples(samples)
        samples = add_provenance(samples, source=str(source), model=model_name)

        if len(samples) < original_count:
            logger.info(f"✓ Removed {original_count - len(samples)} duplicates")

        _running_jobs[job_id].progress = 85
        _running_jobs[job_id].message = "Transforming format..."

        # ──────────────────────────────────────────────────────────────
        # STEP 7: Transform to Output Format
        # ──────────────────────────────────────────────────────────────
        loader = TemplateLoader()
        template_def = loader.load_template(template)
        transformer = TemplateTransformer(template_def, openapi_spec=spec)

        # Load validation model if specified
        pydantic_model = None
        if template_def.validation_model:
            from app.templates import output_schemas
            pydantic_model = getattr(output_schemas, template_def.validation_model, None)

        transformed_samples = []
        failed_transforms = 0
        for sample in samples:
            try:
                transformed = transformer.transform(sample)
                transformed_samples.append(transformed)
            except Exception as e:
                failed_transforms += 1
                if failed_transforms <= 3:
                    logger.warning(f"Transform failed: {e}")

        samples = transformed_samples
        logger.success(f"✓ Transformed {len(samples)} samples to {template_def.name} format")

        _running_jobs[job_id].progress = 90
        _running_jobs[job_id].message = "Saving dataset..."

        # ──────────────────────────────────────────────────────────────
        # STEP 8: Validate and Save
        # ──────────────────────────────────────────────────────────────
        if output:
            dataset_path = Path(output)
        else:
            dataset_path = Path(f"data/datasets/dataset_{template}.jsonl")

        written = atomic_write_jsonl(dataset_path, samples, validate=True, pydantic_model=pydantic_model)

        _running_jobs[job_id].progress = 100
        _running_jobs[job_id].status = "completed"
        _running_jobs[job_id].message = f"Generated {written} samples -> {dataset_path}"
        # Add download URL
        _running_jobs[job_id].download_url = f"/datasets/{dataset_path.name}"

    except Exception as e:
        logger.error(f"Dataset generation failed: {e}")
        _running_jobs[job_id].status = "failed"
        _running_jobs[job_id].message = f"Error: {str(e)}"
        _running_jobs[job_id].download_url = None


def _run_async(coro):
    """Helper to run async function in sync context (background task)."""
    import asyncio
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(lambda: asyncio.run(coro)).result()
        else:
            return asyncio.run(coro)
    except RuntimeError:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(lambda: asyncio.run(coro)).result()


# ============================================================================
# ENDPOINTS
# ============================================================================

@router.post(
    "",
    response_model=CreateJobResponse,
    summary="Create dataset generation job",
    description="Creates a new dataset generation job and runs it in background.",
)
async def create_job(
    request: CreateJobRequest,
    background_tasks: BackgroundTasks,
) -> CreateJobResponse:
    """
    Create a dataset generation job.

    This endpoint:
    1. Creates a unique job ID
    2. Starts generation in background
    3. Returns immediately with job_id for polling

    Args:
        request: Job creation request
        background_tasks: FastAPI background tasks

    Returns:
        CreateJobResponse with job_id and status
    """
    # Create job ID
    job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:22]}"

    # Initialize job status
    _running_jobs[job_id] = JobStatus(
        job_id=job_id,
        status="pending",
        progress=0,
        total=0,
        message="Job queued",
        download_url=None,
    )

    # Run as background task
    background_tasks.add_task(
        _run_dataset_generation,
        job_id=job_id,
        source=request.source,
        variations=request.variations,
        complexity=request.complexity,
        template=request.template,
        llm_base_url=request.llm_base_url,
        model=request.model,
        output=request.output,
    )

    return CreateJobResponse(
        job_id=job_id,
        status="pending",
        message=f"Job created and queued for processing",
    )


@router.get(
    "/{job_id}",
    response_model=JobStatus,
    summary="Get job status",
)
async def get_job_status(job_id: str) -> JobStatus:
    """
    Get the status of a dataset generation job.

    When status is "completed", the response includes a download_url
    to retrieve the generated dataset.

    Args:
        job_id: Job identifier

    Returns:
        JobStatus with current progress and download URL (if completed)
    """
    if job_id not in _running_jobs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job not found: {job_id}"
        )

    return _running_jobs[job_id]
