"""
Integration Tests for API Endpoints

Tests the integration between extractors, generators, and the FastAPI service.
"""

import json
import pytest
from pathlib import Path
from httpx import AsyncClient, ASGITransport
from app.config import settings

@pytest.fixture(autouse=True)
def override_settings(tmp_path):
    """Override settings for testing."""
    original_data_dir = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path)
    
    # Re-create internal dirs as the app would
    (tmp_path / "schemas").mkdir(parents=True, exist_ok=True)
    (tmp_path / "datasets").mkdir(parents=True, exist_ok=True)
    
    yield
    
    settings.DATA_DIR = original_data_dir

from app.main import app
from app.extractors import OpenAPIExtractor



from app.templates import QueryTemplateGenerator, TemplateManager


# Sample OpenAPI spec for testing
SAMPLE_OPENAPI_SPEC = {
    "openapi": "3.0.0",
    "info": {
        "title": "Test Weather API",
        "version": "1.0.0",
        "description": "A test weather API",
    },
    "paths": {
        "/weather": {
            "get": {
                "operationId": "getWeather",
                "summary": "Get weather for a location",
                "parameters": [
                    {"name": "city", "in": "query", "required": True, "schema": {"type": "string"}},
                    {"name": "country", "in": "query", "schema": {"type": "string"}},
                    {"name": "unit", "in": "query", "schema": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                ],
                "responses": {
                    "200": {
                        "description": "Success",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "temperature": {"type": "number"},
                                        "condition": {"type": "string"},
                                    },
                                },
                            }
                        },
                    }
                },
            }
        },
    },
}


@pytest.fixture
def sample_spec_file(tmp_path):
    """Create a temporary OpenAPI spec file."""
    spec_file = tmp_path / "test_api.json"
    with open(spec_file, "w") as f:
        json.dump(SAMPLE_OPENAPI_SPEC, f)
    return spec_file


@pytest.fixture
async def client():
    """Create async HTTP client for testing."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
class TestExtractionIntegration:
    """Integration tests for schema extraction."""

    async def test_extract_from_dict_workflow(self):
        """Test the full extraction workflow from dict."""
        extractor = OpenAPIExtractor()

        # Validate spec
        assert extractor.validate_spec(SAMPLE_OPENAPI_SPEC)

        # Get API info
        info = extractor.get_api_info(SAMPLE_OPENAPI_SPEC)
        assert info["title"] == "Test Weather API"

        # Get operations
        operations = extractor.get_operations(SAMPLE_OPENAPI_SPEC)
        assert len(operations) == 1
        assert operations[0]["operation_id"] == "getWeather"


@pytest.mark.asyncio
class TestTemplateGenerationIntegration:
    """Integration tests for template generation."""

    async def test_spec_to_templates_workflow(self):
        """Test workflow from OpenAPI spec to templates."""
        template_gen = QueryTemplateGenerator()

        # Generate templates from spec
        templates = template_gen.generate_from_openapi(
            SAMPLE_OPENAPI_SPEC,
            num_variations=3,
        )

        # Verify templates were generated
        assert "getWeather" in templates
        assert len(templates["getWeather"]) > 0

        # Verify template content
        assert any("weather" in t.lower() for t in templates["getWeather"])

    async def test_templates_to_file_workflow(self, tmp_path):
        """Test saving and loading templates."""
        template_gen = QueryTemplateGenerator()
        manager = TemplateManager()

        # Generate templates
        templates = template_gen.generate_from_openapi(SAMPLE_OPENAPI_SPEC)

        # Save templates
        template_path = tmp_path / "templates.json"
        manager.save_templates(templates, template_path)
        assert template_path.exists()

        # Load templates
        loaded = manager.load_templates(template_path)
        assert loaded == templates


@pytest.mark.asyncio
class TestFastAPIIntegration:
    """Integration tests for FastAPI endpoints."""

    async def test_root_endpoint(self, client):
        """Test root endpoint returns service info."""
        response = await client.get("/")
        assert response.status_code == 200

        data = response.json()
        assert "service" in data
        assert "version" in data

    async def test_health_check(self, client):
        """Test health check endpoint."""
        response = await client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "healthy"

    async def test_service_status(self, client):
        """Test service status endpoint."""
        response = await client.get("/status")
        assert response.status_code == 200

        data = response.json()
        assert "statistics" in data
        assert "endpoints" in data

    async def test_list_schemas_empty(self, client):
        """Test listing schemas when none exist."""
        response = await client.get("/extract/schemas")
        assert response.status_code == 200

        data = response.json()
        assert data["count"] == 0
        assert data["schemas"] == []

    async def test_list_datasets_empty(self, client):
        """Test listing datasets when none exist."""
        response = await client.get("/datasets")
        assert response.status_code == 200

        data = response.json()
        assert data["count"] == 0
        assert data["datasets"] == []


@pytest.mark.asyncio
class TestFullWorkflowIntegration:
    """Integration tests for the complete workflow."""

    async def test_extractor_to_templates_workflow(self):
        """Test full workflow from spec to templates."""
        # Step 1: Extract spec info
        extractor = OpenAPIExtractor()
        info = extractor.get_api_info(SAMPLE_OPENAPI_SPEC)
        operations = extractor.get_operations(SAMPLE_OPENAPI_SPEC)

        # Step 2: Generate templates
        template_gen = QueryTemplateGenerator()
        templates = template_gen.generate_from_openapi(SAMPLE_OPENAPI_SPEC)

        # Verify workflow completed successfully
        assert len(operations) > 0
        assert len(templates) > 0
        assert operations[0]["operation_id"] in templates

    async def test_generate_queries_from_templates_workflow(self):
        """Test generating queries from templates."""
        from app.templates.generator import generate_queries_from_templates

        # Create templates
        templates = {
            "getWeather": [
                "Weather in {{ city }}",
                "Get {{ city }} weather in {{ unit }}",
            ],
        }

        # Create params pool
        params_pool = {
            "city": ["Rome", "Paris", "London"],
            "unit": ["celsius", "fahrenheit"],
        }

        # Generate queries
        queries = generate_queries_from_templates(
            templates, params_pool, num_queries=10
        )

        # Verify queries
        assert len(queries) == 10
        assert all(isinstance(q, str) for q in queries)
        assert any("Rome" in q or "Paris" in q or "London" in q for q in queries)


@pytest.mark.asyncio
class TestValidatorIntegration:
    """Integration tests for dataset validation."""

    async def test_validate_dataset_workflow(self, tmp_path):
        """Test validating a generated dataset."""
        from app.core.validators import DatasetValidator

        # Create a sample dataset
        dataset_path = tmp_path / "test_dataset.jsonl"
        samples = [
            {"query": "Weather in Rome", "operation_id": "getWeather"},
            {"query": "Get Paris weather", "operation_id": "getWeather"},
            {"query": "", "operation_id": "getWeather"},  # Invalid
        ]

        with open(dataset_path, "w") as f:
            for sample in samples:
                f.write(json.dumps(sample) + "\n")

        # Validate dataset
        validator = DatasetValidator()
        result = validator.validate_dataset(dataset_path)

        # Check results
        assert result.total_samples == 3
        # Empty query is a warning, not an error (as long as min_query_length >= 0)
        assert result.invalid_samples == 0  # No samples are truly invalid
        assert len(result.warnings) > 0  # But we have warnings about short query
        assert "too short" in result.warnings[0].lower()

    async def test_repair_dataset_workflow(self, tmp_path):
        """Test repairing a dataset by removing invalid samples."""
        from app.core.validators import DatasetValidator

        # Create dataset with invalid samples
        input_path = tmp_path / "input.jsonl"
        samples = [
            {"query": "Weather in Rome", "operation_id": "getWeather"},
            {"query": "Weather in Paris", "operation_id": "getWeather"},
            {"operation_id": "getWeather"},  # Missing query
        ]

        with open(input_path, "w") as f:
            for sample in samples:
                f.write(json.dumps(sample) + "\n")

        # Repair dataset
        validator = DatasetValidator()
        output_path = tmp_path / "repaired.jsonl"
        result = validator.repair_dataset(input_path, output_path)

        # Verify repair
        assert result.valid_samples == 2
        assert result.invalid_samples == 1
        assert output_path.exists()

        # Check repaired content
        with open(output_path) as f:
            lines = f.readlines()
        assert len(lines) == 2  # Only valid samples
