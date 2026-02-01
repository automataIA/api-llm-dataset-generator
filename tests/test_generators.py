"""
Tests for Template Generators
"""

import pytest
from pathlib import Path

from app.templates import QueryTemplateGenerator, TemplateManager
from app.templates.generator import generate_queries_from_templates


# Sample OpenAPI spec for testing
SAMPLE_OPENAPI_SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "Weather API", "version": "1.0.0"},
    "paths": {
        "/weather": {
            "get": {
                "operationId": "getWeather",
                "summary": "Get weather information",
                "parameters": [
                    {"name": "city", "in": "query", "schema": {"type": "string"}},
                    {"name": "country", "in": "query", "schema": {"type": "string"}},
                    {"name": "unit", "in": "query", "schema": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                ],
                "responses": {"200": {"description": "Success"}},
            }
        },
        "/users/{id}": {
            "get": {
                "operationId": "getUser",
                "summary": "Get user by ID",
                "parameters": [
                    {"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}},
                ],
                "responses": {"200": {"description": "Success"}},
            }
        },
        "/users": {
            "post": {
                "operationId": "createUser",
                "summary": "Create a new user",
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "email": {"type": "string"},
                                },
                            },
                        }
                    }
                },
                "responses": {"201": {"description": "Created"}},
            }
        },
    },
}


@pytest.fixture
def template_generator():
    """Create a QueryTemplateGenerator instance."""
    return QueryTemplateGenerator()


@pytest.fixture
def template_manager(tmp_path):
    """Create a TemplateManager instance with temp directory."""
    return TemplateManager(templates_dir=tmp_path)


class TestQueryTemplateGenerator:
    """Tests for QueryTemplateGenerator."""

    def test_extract_resource_name(self, template_generator):
        """Test extracting resource names from paths."""
        assert template_generator._extract_resource_name("/users") == "users"
        assert template_generator._extract_resource_name("/api/v1/users") == "users"
        assert template_generator._extract_resource_name("/weather-forecast") == "weather forecast"
        assert template_generator._extract_resource_name("/") == "resource"

    def test_generate_simple_get_templates(self, template_generator):
        """Test generating simple GET templates."""
        templates = template_generator._generate_simple_get("users", 5)

        assert len(templates) == 5
        assert any("users" in t for t in templates)

    def test_generate_get_with_params(self, template_generator):
        """Test generating GET with parameters templates."""
        parameters = [
            {"name": "city", "in": "query", "schema": {"type": "string"}},
            {"name": "country", "in": "query", "schema": {"type": "string"}},
        ]

        templates = template_generator._generate_get_with_params(
            "weather", parameters, 10
        )

        assert len(templates) > 0
        # Should have both simple and parameterized templates
        assert any("weather" in t.lower() for t in templates)

    def test_generate_from_openapi(self, template_generator):
        """Test generating templates from OpenAPI spec."""
        templates = template_generator.generate_from_openapi(
            SAMPLE_OPENAPI_SPEC,
            num_variations=3,
        )

        assert len(templates) > 0
        assert "getWeather" in templates
        assert "getUser" in templates
        assert "createUser" in templates

        # Check that we have templates for each operation
        assert len(templates["getWeather"]) > 0
        assert len(templates["getUser"]) > 0
        assert len(templates["createUser"]) > 0

    @pytest.mark.parametrize("param_schema,expected", [
        ({"schema": {"type": "string"}}, "value"),
        ({"schema": {"type": "integer"}}, 100),
        ({"schema": {"type": "string", "example": "custom"}}, "custom"),
    ])
    def test_get_example_value(self, template_generator, param_schema, expected):
        """Test getting example values for parameters."""
        value = template_generator._get_example_value(param_schema)
        assert value == expected


class TestTemplateManager:
    """Tests for TemplateManager."""

    def test_render_simple_string(self, template_manager):
        """Test rendering a simple string template."""
        template = "Get {{ resource }}"
        result = template_manager.render(template, {"resource": "users"})

        assert result == "Get users"

    def test_render_complex_template(self, template_manager):
        """Test rendering a complex template."""
        template = "Weather in {{ city }}{% if country %}, {{ country }}{% endif %}"
        result = template_manager.render(template, {"city": "Rome", "country": "Italy"})

        assert "Rome" in result
        assert "Italy" in result

    def test_save_and_load_templates(self, template_manager, tmp_path):
        """Test saving and loading templates."""
        templates = {
            "op1": ["Get users", "List users"],
            "op2": ["Create user", "Add user"],
        }

        output_path = tmp_path / "templates.json"

        # Save
        template_manager.save_templates(templates, output_path)
        assert output_path.exists()

        # Load
        loaded = TemplateManager.load_templates(output_path)
        assert loaded == templates

    def test_merge_templates(self, tmp_path):
        """Test merging new templates with existing."""
        # Create existing templates file
        existing = {
            "op1": ["Get users", "List users"],
            "op2": ["Create user"],
        }

        existing_path = tmp_path / "existing.json"
        import json
        with open(existing_path, "w") as f:
            json.dump(existing, f)

        # New templates to merge
        new_templates = {
            "op1": ["Fetch users"],  # New variation
            "op3": ["Delete user"],  # New operation
        }

        from app.templates.generator import merge_with_existing_templates

        merged = merge_with_existing_templates(new_templates, existing_path)

        # Check merging
        assert "op1" in merged
        assert "op2" in merged
        assert "op3" in merged
        assert len(merged["op1"]) == 3  # Combined from both


class TestGenerateQueriesFromTemplates:
    """Tests for generate_queries_from_templates."""

    def test_generate_queries(self):
        """Test generating queries from templates."""
        templates = {
            "getWeather": [
                "Weather in {{ city }}",
                "Get {{ city }} weather",
            ],
        }

        params_pool = {
            "city": ["Rome", "Paris", "London", "Tokyo"],
        }

        queries = generate_queries_from_templates(
            templates, params_pool, num_queries=10
        )

        assert len(queries) == 10
        assert all(isinstance(q, str) for q in queries)
        # Check that cities from the pool are used
        assert any(city in " ".join(queries) for city in params_pool["city"])
