"""
Test suite for placeholder replacement in template generation.

Essential tests covering:
- Critical placeholder replacement scenarios
- Problematic cases found in production
- Fuzzy matching and edge cases
"""

import pytest
from app.templates.generator import (
    TemplateManager,
    QueryTemplateGenerator,
    generate_samples_with_arguments,
)


class TestCriticalPlaceholderReplacement:
    """Test critical placeholder replacement scenarios."""

    @pytest.fixture
    def manager(self):
        """Fixture for TemplateManager instance."""
        return TemplateManager()

    def test_angle_bracket_placeholders_preferred(self, manager):
        """Test angle bracket placeholders (PREFERRED format)."""
        test_cases = [
            ("Get <city>", {"city": "Paris"}, "Get Paris"),
            ("Weather in <city>, <country>", {"city": "Rome", "country": "Italy"}, "Weather in Rome, Italy"),
            ("Show <resource> with <param>", {"resource": "users", "param": "id"}, "Show users with id"),
            ("<name> ordered by <field>", {"name": "products", "field": "price"}, "products ordered by price"),
        ]

        for template, context, expected in test_cases:
            result = manager.render(template, context)
            assert result == expected
            assert "<" not in result
            assert ">" not in result

    def test_all_spacing_variations(self, manager):
        """Test placeholder with all spacing variations found in production."""
        test_cases = [
            ("Cancel {{session}}", {"session": "cs_123"}, "Cancel cs_123"),
            ("Cancel {{ session }}", {"session": "cs_123"}, "Cancel cs_123"),
            ("Cancel {{  session  }}", {"session": "cs_123"}, "Cancel cs_123"),
            ("Token: { { token } }", {"token": "tok_visa"}, "Token: tok_visa"),
        ]

        for template, context, expected in test_cases:
            result = manager.render(template, context)
            assert result == expected
            assert "{{" not in result
            assert "{ {" not in result

    def test_complex_syntaxes(self, manager):
        """Test complex syntaxes: defaults, filters, dots, Handlebars."""
        test_cases = [
            ("List {{limit: 25}} items", {"limit": "15"}, "15"),
            ("Expand {{ expand | join }}", {"expand": "data"}, "data"),
            ("After {{starting.after}}", {"starting_after": "ch_123"}, "ch_123"),
            ("Get {{name}}{{#if expand}}, exp={{expand}}{{/if}}",
             {"name": "Test", "expand": "data"}, "Test"),
        ]

        for template, context, expected_substr in test_cases:
            result = manager.render(template, context)
            assert expected_substr in result
            assert "{{" not in result
            assert "{{#if" not in result
            assert "{{/if}}" not in result

    def test_multiple_placeholders_and_ordering(self, manager):
        """Test multiple placeholders and correct key ordering."""
        # Test multiple placeholders
        template = "Show {{limit}} items after {{starting_after}}"
        context = {"limit": "10", "starting_after": "inv_asd"}
        result = manager.render(template, context)
        assert result == "Show 10 items after inv_asd"

        # Test key ordering (longer keys first)
        template = "Get {{account}} and {{account_id}}"
        context = {"account": "acc_123", "account_id": "acc_id_456"}
        result = manager.render(template, context)
        assert "acc_123" in result and "acc_id_456" in result

    def test_edge_cases(self, manager):
        """Test None, empty, and special values."""
        # None value
        assert manager.render("{{key}}", {"key": None}) == ""

        # Empty context
        assert manager.render("{{key}}", {}) == "{{key}}"

        # Special characters
        assert manager.render("{{email}}", {"email": "user+test@example.com"}) == "user+test@example.com"


class TestPlaceholderExtraction:
    """Test placeholder extraction logic."""

    def test_extraction_angle_brackets_preferred(self):
        """Test extracting angle bracket placeholders (PREFERRED format)."""
        test_cases = [
            ("<city>", ["city"]),
            ("<resource> with <param>", ["resource", "param"]),
            ("Weather in <city>, <country>", ["city", "country"]),
            ("<name> ordered by <field>", ["name", "field"]),
        ]

        for template, expected in test_cases:
            result = QueryTemplateGenerator._extract_placeholders(template)
            assert result == expected

    def test_extraction_all_formats(self):
        """Test extracting placeholders from all supported formats (including legacy)."""
        test_cases = [
            ("{{session}}", ["session"]),
            ("{{ session }}", ["session"]),
            ("{ { token } }", ["token"]),
            ("{{limit: 25}}", ["limit"]),
            ("{{ expand | join }}", ["expand"]),
            ("{{starting.after}}", ["starting_after"]),
            ("{{#if expand}}, {{expand}}{{/if}}", ["expand"]),
        ]

        for template, expected in test_cases:
            result = QueryTemplateGenerator._extract_placeholders(template)
            assert result == expected

    def test_extraction_multiple_and_dedup(self):
        """Test multiple placeholders and deduplication."""
        template = "{{limit}} items after {{starting_after}}"
        placeholders = QueryTemplateGenerator._extract_placeholders(template)
        assert set(placeholders) == {"limit", "starting_after"}

        # Deduplication
        template = "{{session}} and {{session}}"
        placeholders = QueryTemplateGenerator._extract_placeholders(template)
        assert placeholders == ["session"]

    def test_extraction_skip_keywords(self):
        """Test that Handlebars keywords are skipped."""
        template = "{{#if condition}}{{else}}{{/if}}"
        placeholders = QueryTemplateGenerator._extract_placeholders(template)
        assert "if" not in placeholders
        assert "else" not in placeholders


class TestEndToEndGeneration:
    """Test end-to-end sample generation with all features."""

    @pytest.fixture
    def params_pool(self):
        """Fixture for parameter pool."""
        return {
            "session": ["cs_123"],
            "limit": ["10"],
            "starting_after": ["inv_asd"],
            "expand": ["data"],
            "account": ["acct_123"],
            "supplier": ["SUP_abc"],
        }

    def test_complete_workflow(self, params_pool):
        """Test complete generation workflow with validation."""
        templates = ["Cancel session {{session}}"]
        samples = generate_samples_with_arguments(
            templates=templates,
            params_pool=params_pool,
            operation_id="CancelSession",
            openapi_spec=None,
            num_samples=1,
        )

        assert len(samples) == 1
        sample = samples[0]

        # Structure validation
        assert "query" in sample
        assert "operation_id" in sample
        assert "arguments" in sample

        # No placeholders remain
        assert "{{" not in sample["query"]
        assert "}}" not in sample["query"]

        # Arguments populated
        assert "session" in sample["arguments"]
        assert sample["arguments"]["session"] == "cs_123"

    def test_fuzzy_matching_dotted_notation(self, params_pool):
        """Test fuzzy matching with dotted notation."""
        templates = ["After {{starting.after}} cursor"]
        samples = generate_samples_with_arguments(
            templates=templates,
            params_pool=params_pool,
            operation_id="GetItems",
            openapi_spec=None,
            num_samples=1,
        )

        sample = samples[0]
        assert "{{" not in sample["query"]
        assert "starting_after" in sample["arguments"]

    def test_complex_handlebars_template(self, params_pool):
        """Test complex template with Handlebars blocks."""
        templates = ["Get {{supplier}}{{#if expand}}, exp={{expand}}{{/if}}"]
        samples = generate_samples_with_arguments(
            templates=templates,
            params_pool=params_pool,
            operation_id="GetSupplier",
            openapi_spec=None,
            num_samples=1,
        )

        sample = samples[0]
        assert "SUP_abc" in sample["query"]
        assert "{{#if" not in sample["query"]
        assert "{{/if}}" not in sample["query"]

    def test_missing_placeholder_in_pool(self, params_pool):
        """Test placeholder not in pool is removed."""
        templates = ["Order {{cuisine}} food"]
        samples = generate_samples_with_arguments(
            templates=templates,
            params_pool=params_pool,
            operation_id="OrderFood",
            openapi_spec=None,
            num_samples=1,
        )

        sample = samples[0]
        assert "{{cuisine}}" not in sample["query"]
        assert "{{" not in sample["query"]

    @pytest.mark.parametrize("num_samples", [1, 2, 5])
    def test_complete_workflow_parametrized(self, params_pool, num_samples):
        """Test complete generation workflow with different sample counts."""
        templates = ["Cancel session {{session}}"]
        samples = generate_samples_with_arguments(
            templates=templates,
            params_pool=params_pool,
            operation_id="CancelSession",
            openapi_spec=None,
            num_samples=num_samples,
        )

        assert len(samples) == num_samples
        sample = samples[0]

        # Structure validation
        assert "query" in sample
        assert "operation_id" in sample
        assert "arguments" in sample

        # No placeholders remain
        assert "{{" not in sample["query"]
        assert "}}" not in sample["query"]

        # Arguments populated
        assert "session" in sample["arguments"]
        assert sample["arguments"]["session"] == "cs_123"
