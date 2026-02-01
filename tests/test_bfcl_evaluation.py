"""
Tests for BFCL Evaluation Module
"""

import pytest

from app.evaluation import BFCLEvaluator, BFCLMetrics


class TestBFCLMetrics:
    """Tests for BFCLMetrics dataclass."""

    def test_overall_score(self):
        """Test overall score calculation."""
        metrics = BFCLMetrics(
            ast_accuracy=1.0,
            relevance_score=0.8,
            execution_accuracy=1.0,
            parameter_accuracy=0.9
        )

        assert metrics.overall_score() == pytest.approx(0.925, abs=0.01)

    def test_to_dict(self):
        """Test conversion to dictionary."""
        metrics = BFCLMetrics(
            ast_accuracy=1.0,
            relevance_score=0.8,
            execution_accuracy=1.0,
            parameter_accuracy=0.9
        )

        data = metrics.to_dict()

        assert data["ast_accuracy"] == 1.0
        assert data["relevance_score"] == 0.8
        assert data["execution_accuracy"] == 1.0
        assert data["parameter_accuracy"] == 0.9
        assert "overall_score" in data


class TestBFCLEvaluator:
    """Tests for BFCLEvaluator."""

    @pytest.fixture
    def evaluator(self):
        """Create evaluator instance."""
        return BFCLEvaluator()

    @pytest.mark.parametrize("generated,expected", [
        ({"operation_id": "get_weather", "parameters": {"city": "Rome"}}, 1.0),  # Valid JSON
        ("this is not valid json or python", 0.0),  # Invalid syntax
        ("[broken", 0.0),  # Invalid JSON/Python
    ])
    def test_evaluate_ast_accuracy(self, evaluator, generated, expected):
        """Test AST accuracy with various inputs."""
        accuracy = evaluator.evaluate_ast_accuracy(generated)
        assert accuracy == expected

    def test_evaluate_relevance_exact_match(self, evaluator):
        """Test relevance with exact operation match."""
        query = "Get weather in Rome"
        generated = {"operation_id": "get_weather", "parameters": {"city": "Rome"}}

        relevance = evaluator.evaluate_relevance(
            query, generated, expected_operation="get_weather"
        )

        assert relevance > 0.5  # Should have good relevance

    def test_evaluate_relevance_no_match(self, evaluator):
        """Test relevance with no match."""
        query = "List users"
        generated = {"operation_id": "get_weather", "parameters": {}}

        relevance = evaluator.evaluate_relevance(query, generated)

        assert relevance < 0.5  # Should have low relevance

    @pytest.mark.parametrize("generated,expected", [
        ({"operation_id": "get_weather", "parameters": {"city": "Rome", "unit": "celsius"}}, 1.0),  # Valid
        ({"parameters": {"city": "Rome"}}, 0.0),  # Missing operation ID
        ({"operation_id": "get_weather", "parameters": {"city": "<placeholder>"}}, 0.5),  # Placeholder values
    ])
    def test_evaluate_execution_accuracy(self, evaluator, generated, expected):
        """Test execution accuracy with various inputs."""
        accuracy = evaluator.evaluate_execution_accuracy(generated)
        assert accuracy == expected

    def test_evaluate_parameter_accuracy_no_params(self, evaluator):
        """Test parameter accuracy with no parameters."""
        generated = {"operation_id": "list_users", "parameters": {}}

        accuracy = evaluator.evaluate_parameter_accuracy(generated)

        assert accuracy == 1.0  # No params is fine

    def test_evaluate_parameter_accuracy_with_expected(self, evaluator):
        """Test parameter accuracy with expected parameters."""
        generated = {"operation_id": "get_weather", "parameters": {"city": "Rome"}}
        expected = {"city": "Rome", "unit": "celsius"}

        accuracy = evaluator.evaluate_parameter_accuracy(generated, expected)

        assert 0.0 < accuracy < 1.0  # Partial match

    def test_evaluate_full(self, evaluator):
        """Test full evaluation."""
        query = "Get weather in Rome"
        generated = {
            "operation_id": "get_weather",
            "parameters": {"city": "Rome", "unit": "celsius"}
        }

        metrics = evaluator.evaluate(
            query, generated, expected_operation="get_weather"
        )

        assert isinstance(metrics, BFCLMetrics)
        assert metrics.ast_accuracy > 0
        assert metrics.relevance_score > 0
        assert metrics.execution_accuracy > 0
        assert metrics.parameter_accuracy > 0

    def test_evaluate_batch(self, evaluator):
        """Test batch evaluation."""
        queries = [
            "Get weather in Rome",
            "List all users"
        ]
        generated_calls = [
            {"operation_id": "get_weather", "parameters": {"city": "Rome"}},
            {"operation_id": "list_users", "parameters": {}}
        ]

        stats = evaluator.evaluate_batch(queries, generated_calls)

        assert stats["count"] == 2
        assert "ast_accuracy" in stats
        assert "relevance_score" in stats
        assert "overall_score" in stats
        assert 0.0 <= stats["overall_score"] <= 1.0

    def test_evaluate_batch_mismatched_length(self, evaluator):
        """Test batch evaluation with mismatched lengths."""
        queries = ["Get weather"]
        generated_calls = [{"a": 1}, {"b": 2}]

        with pytest.raises(ValueError):
            evaluator.evaluate_batch(queries, generated_calls)
