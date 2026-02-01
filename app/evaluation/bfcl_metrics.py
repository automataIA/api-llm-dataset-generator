"""
BFCL Evaluation Metrics

Provides Berkeley Function Calling Leaderboard (BFCL) style metrics
for evaluating function calling quality.

Metrics:
- AST accuracy: Syntactic correctness
- Relevance score: Semantic alignment with query
- Execution accuracy: Would the call execute correctly?
- Parameter accuracy: Are parameters correct?
"""

import ast
import json
from dataclasses import dataclass
from typing import Any, Optional

from loguru import logger


@dataclass
class BFCLMetrics:
    """BFCL evaluation metrics."""

    ast_accuracy: float
    relevance_score: float
    execution_accuracy: float
    parameter_accuracy: float

    def overall_score(self) -> float:
        """Calculate overall quality score (average of all metrics)."""
        return (
            self.ast_accuracy
            + self.relevance_score
            + self.execution_accuracy
            + self.parameter_accuracy
        ) / 4.0

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "ast_accuracy": self.ast_accuracy,
            "relevance_score": self.relevance_score,
            "execution_accuracy": self.execution_accuracy,
            "parameter_accuracy": self.parameter_accuracy,
            "overall_score": self.overall_score(),
        }


class BFCLEvaluator:
    """
    Evaluator for function calling quality using BFCL-style metrics.

    Based on the Berkeley Function Calling Leaderboard methodology.
    """

    def __init__(self):
        """Initialize evaluator."""
        pass

    def evaluate_ast_accuracy(self, generated: str | dict) -> float:
        """
        Evaluate AST (Abstract Syntax Tree) accuracy.

        Checks if the generated code is syntactically valid.

        Args:
            generated: Generated function call (string or dict)

        Returns:
            1.0 if valid, 0.0 otherwise
        """
        try:
            # If dict, convert to JSON string
            if isinstance(generated, dict):
                generated_str = json.dumps(generated)
            else:
                generated_str = str(generated)

            # Try parsing as Python AST
            ast.parse(generated_str)
            return 1.0
        except SyntaxError:
            # Not valid Python, try as JSON
            try:
                json.loads(generated_str)
                return 1.0
            except json.JSONDecodeError:
                return 0.0

    def evaluate_relevance(
        self,
        query: str,
        generated: dict,
        expected_operation: Optional[str] = None,
    ) -> float:
        """
        Evaluate semantic relevance of the function call to the query.

        Checks if the generated function call is semantically aligned
        with the original query.

        Args:
            query: Original user query
            generated: Generated function call
            expected_operation: Expected operation ID (if known)

        Returns:
            Relevance score between 0.0 and 1.0
        """
        query_lower = query.lower()
        query_tokens = set(query_lower.split())

        # Extract function name from generated call
        func_name = generated.get("operation_id", "")
        if not func_name and "name" in generated:
            func_name = generated["name"]

        if not func_name:
            # No function name found
            return 0.0

        func_tokens = set(func_name.lower().replace("_", " ").split())

        # Calculate token overlap
        overlap = len(query_tokens & func_tokens)
        max_tokens = max(len(query_tokens), len(func_tokens), 1)

        relevance = overlap / max_tokens

        # Bonus if matches expected operation
        if expected_operation and func_name == expected_operation:
            relevance = min(1.0, relevance + 0.3)

        return min(1.0, relevance)

    def evaluate_execution_accuracy(self, generated: dict) -> float:
        """
        Evaluate if the function call would execute correctly.

        Checks:
        - Has required fields (function name, parameters)
        - Parameters are valid types
        - No obvious errors

        Args:
            generated: Generated function call

        Returns:
            1.0 if likely to execute, 0.0 otherwise
        """
        # Check for required fields
        if "operation_id" not in generated and "name" not in generated:
            return 0.0

        # Check if parameters exist and are valid
        params = generated.get("parameters", {})
        if not isinstance(params, dict):
            return 0.0

        # Check for common errors
        for key, value in params.items():
            # Check for placeholder values
            if isinstance(value, str):
                if value in ["<placeholder>", "TODO", "", "null"]:
                    return 0.5  # Partial credit

        return 1.0

    def evaluate_parameter_accuracy(
        self,
        generated: dict,
        expected_params: Optional[dict] = None,
    ) -> float:
        """
        Evaluate parameter accuracy.

        Checks if parameters are correctly typed and formatted.

        Args:
            generated: Generated function call
            expected_params: Expected parameters (if known)

        Returns:
            Parameter accuracy score between 0.0 and 1.0
        """
        params = generated.get("parameters", {})
        if not isinstance(params, dict):
            return 0.0

        if not params:
            # No parameters - assume not needed
            return 1.0

        # If we have expected params, compare
        if expected_params:
            correct = 0
            total = max(len(expected_params), len(params))

            for key, expected_value in expected_params.items():
                if key in params:
                    actual_value = params[key]
                    # Check type match
                    if type(actual_value) == type(expected_value):
                        correct += 1

            return correct / total if total > 0 else 0.0

        # Otherwise, check if parameters look valid
        score = 1.0
        for key, value in params.items():
            # Penalize placeholder values
            if isinstance(value, str) and value in ["<placeholder>", "TODO", ""]:
                score -= 0.2

        return max(0.0, score)

    def evaluate(
        self,
        query: str,
        generated: dict,
        expected_operation: Optional[str] = None,
        expected_params: Optional[dict] = None,
    ) -> BFCLMetrics:
        """
        Perform full BFCL evaluation.

        Args:
            query: Original query
            generated: Generated function call
            expected_operation: Expected operation ID (optional)
            expected_params: Expected parameters (optional)

        Returns:
            BFCLMetrics with all scores
        """
        return BFCLMetrics(
            ast_accuracy=self.evaluate_ast_accuracy(generated),
            relevance_score=self.evaluate_relevance(
                query, generated, expected_operation
            ),
            execution_accuracy=self.evaluate_execution_accuracy(generated),
            parameter_accuracy=self.evaluate_parameter_accuracy(
                generated, expected_params
            ),
        )

    def evaluate_batch(
        self,
        queries: list[str],
        generated_calls: list[dict],
    ) -> dict:
        """
        Evaluate a batch of generated function calls.

        Args:
            queries: List of queries
            generated_calls: List of generated function calls

        Returns:
            Dictionary with aggregated metrics
        """
        if len(queries) != len(generated_calls):
            raise ValueError("Number of queries and generated calls must match")

        all_metrics = []
        for query, generated in zip(queries, generated_calls):
            metrics = self.evaluate(query, generated)
            all_metrics.append(metrics)

        # Aggregate
        avg_ast = sum(m.ast_accuracy for m in all_metrics) / len(all_metrics)
        avg_relevance = sum(m.relevance_score for m in all_metrics) / len(all_metrics)
        avg_execution = sum(m.execution_accuracy for m in all_metrics) / len(all_metrics)
        avg_param = sum(m.parameter_accuracy for m in all_metrics) / len(all_metrics)

        return {
            "count": len(all_metrics),
            "ast_accuracy": avg_ast,
            "relevance_score": avg_relevance,
            "execution_accuracy": avg_execution,
            "parameter_accuracy": avg_param,
            "overall_score": (avg_ast + avg_relevance + avg_execution + avg_param) / 4.0,
        }
