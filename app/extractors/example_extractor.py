"""
Dynamic Example Extractor for OpenAPI Specifications

Extracts realistic examples from OpenAPI specs to use in LLM prompts,
ensuring examples are relevant to the specific API being analyzed.

This solves the problem of generic hardcoded examples that don't match
the actual API parameters.
"""

import random
from typing import Any, Optional
from loguru import logger


class ExampleExtractor:
    """
    Extracts dynamic examples from OpenAPI specification.

    Examples are extracted from:
    1. Parameter schemas (examples, default values, enums)
    2. Request/response body schemas
    3. Path parameter examples
    4. Query parameter examples
    """

    @staticmethod
    def extract_parameter_examples(
        parameters: list[dict[str, Any]],
        max_examples: int = 3
    ) -> dict[str, list[str]]:
        """
        Extract examples for each parameter from the parameter definitions.

        Args:
            parameters: List of parameter definitions from OpenAPI
            max_examples: Maximum number of examples per parameter

        Returns:
            Dictionary mapping parameter names to example values
        """
        examples_map = {}

        for param in parameters:
            param_name = param.get("name")
            if not param_name:
                continue

            schema = param.get("schema", {})
            param_examples = []

            # 1. Check for explicit examples in parameter
            if "example" in param:
                param_examples.append(str(param["example"]))
            if "examples" in param:
                # OpenAPI 3.1 format
                for example_obj in param["examples"].values():
                    if "value" in example_obj:
                        param_examples.append(str(example_obj["value"]))

            # 2. Check for examples in schema
            if "example" in schema:
                param_examples.append(str(schema["example"]))
            if "examples" in schema and isinstance(schema["examples"], list):
                param_examples.extend([str(ex) for ex in schema["examples"]])

            # 3. Check for enum values
            if "enum" in schema and schema["enum"]:
                # Take a few enum values as examples
                enum_values = [str(v) for v in schema["enum"][:max_examples]]
                param_examples.extend(enum_values)

            # 4. Check for default value
            if "default" in schema:
                param_examples.append(str(schema["default"]))

            # 5. Generate type-based examples if none found
            if not param_examples:
                param_type = schema.get("type", "string")
                param_format = schema.get("format")

                if param_type == "string":
                    if param_format == "email":
                        param_examples = ["user@example.com", "contact@api.com"]
                    elif param_format == "date":
                        param_examples = ["2024-01-15", "2024-12-31"]
                    elif param_format == "date-time":
                        param_examples = ["2024-01-15T10:30:00Z", "2024-12-31T23:59:59Z"]
                    elif param_format == "uuid":
                        param_examples = ["550e8400-e29b-41d4-a716-446655440000"]
                    elif param_format == "uri":
                        param_examples = ["https://example.com/resource"]
                    elif "id" in param_name.lower():
                        # Generic ID examples
                        param_examples = [f"{param_name}_123", f"{param_name}_abc"]
                    elif "name" in param_name.lower():
                        param_examples = ["example_name", "test_name"]
                    elif "status" in param_name.lower():
                        param_examples = ["active", "pending", "completed"]
                    else:
                        param_examples = [f"example_{param_name}", f"test_{param_name}"]

                elif param_type == "integer":
                    # Use constraints if available
                    minimum = schema.get("minimum", 1)
                    maximum = schema.get("maximum", 100)
                    param_examples = [str(minimum), str(maximum), str((minimum + maximum) // 2)]

                elif param_type == "number":
                    minimum = schema.get("minimum", 0.0)
                    maximum = schema.get("maximum", 100.0)
                    param_examples = [str(minimum), str(maximum), str((minimum + maximum) / 2)]

                elif param_type == "boolean":
                    param_examples = ["true", "false"]

            # Deduplicate and limit
            param_examples = list(dict.fromkeys(param_examples))[:max_examples]

            if param_examples:
                examples_map[param_name] = param_examples

        return examples_map

    @staticmethod
    def build_example_prompt_context(
        operation: dict[str, Any],
        num_examples: int = 2
    ) -> str:
        """
        Build a context string with dynamic examples for LLM prompts.

        This provides the LLM with realistic, API-specific examples to use
        in generating query templates.

        Args:
            operation: OpenAPI operation definition
            num_examples: Number of example values to show per parameter

        Returns:
            Formatted string with parameter examples for LLM prompt
        """
        parameters = operation.get("parameters", [])
        if not parameters:
            return "No parameters available."

        examples_map = ExampleExtractor.extract_parameter_examples(
            parameters,
            max_examples=num_examples
        )

        if not examples_map:
            return "No parameter examples available."

        # Build formatted context
        lines = ["Parameter Examples:"]
        for param_name, example_values in examples_map.items():
            # Find parameter definition for type info
            param_def = next(
                (p for p in parameters if p.get("name") == param_name),
                None
            )

            param_type = "unknown"
            if param_def:
                schema = param_def.get("schema", {})
                param_type = schema.get("type", "unknown")

            examples_str = ", ".join(f'"{ex}"' for ex in example_values)
            lines.append(f"  - {param_name} ({param_type}): {examples_str}")

        return "\n".join(lines)

    @staticmethod
    def get_operation_context_for_llm(
        operation: dict[str, Any],
        include_examples: bool = True
    ) -> str:
        """
        Build complete operation context for LLM prompt.

        Args:
            operation: OpenAPI operation definition
            include_examples: Whether to include parameter examples

        Returns:
            Formatted context string for LLM
        """
        lines = []

        # Operation summary/description
        summary = operation.get("summary", "")
        description = operation.get("description", "")
        if summary:
            lines.append(f"Operation: {summary}")
        elif description:
            lines.append(f"Operation: {description}")

        # HTTP method and path
        method = operation.get("method", "").upper()
        path = operation.get("path", "")
        if method and path:
            lines.append(f"Endpoint: {method} {path}")

        # Operation ID
        op_id = operation.get("operation_id", "")
        if op_id:
            lines.append(f"Operation ID: {op_id}")

        # Parameters
        parameters = operation.get("parameters", [])
        if parameters:
            lines.append(f"\nParameters ({len(parameters)} total):")
            for param in parameters:
                param_name = param.get("name", "unknown")
                param_in = param.get("in", "unknown")
                required = param.get("required", False)
                schema = param.get("schema", {})
                param_type = schema.get("type", "unknown")

                req_marker = "required" if required else "optional"
                lines.append(f"  - {param_name} ({param_type}, {param_in}, {req_marker})")

            # Add examples if requested
            if include_examples:
                lines.append("")
                example_context = ExampleExtractor.build_example_prompt_context(
                    operation,
                    num_examples=2
                )
                lines.append(example_context)

        return "\n".join(lines)

    @staticmethod
    def generate_realistic_value(
        param_name: str,
        param_schema: dict[str, Any],
        examples_pool: Optional[dict[str, list[Any]]] = None
    ) -> Any:
        """
        Generate a realistic value for a parameter.

        Priority:
        1. Use value from examples_pool if available
        2. Use schema example/default
        3. Use enum value
        4. Generate type-appropriate value

        Args:
            param_name: Parameter name
            param_schema: Parameter schema from OpenAPI
            examples_pool: Optional pool of example values

        Returns:
            Generated value
        """
        # 1. Try examples pool first
        if examples_pool and param_name in examples_pool:
            pool = examples_pool[param_name]
            if pool:
                return random.choice(pool)

        # 2. Check schema for explicit example
        if "example" in param_schema:
            return param_schema["example"]

        # 3. Check for default
        if "default" in param_schema:
            return param_schema["default"]

        # 4. Check for enum
        if "enum" in param_schema and param_schema["enum"]:
            return random.choice(param_schema["enum"])

        # 5. Generate based on type
        param_type = param_schema.get("type", "string")
        param_format = param_schema.get("format")

        if param_type == "string":
            if param_format == "email":
                return "user@example.com"
            elif param_format == "date":
                return "2024-01-15"
            elif param_format == "date-time":
                return "2024-01-15T10:30:00Z"
            elif param_format == "uuid":
                return "550e8400-e29b-41d4-a716-446655440000"
            elif "id" in param_name.lower():
                return f"{param_name}_123"
            else:
                return f"example_{param_name}"

        elif param_type == "integer":
            minimum = param_schema.get("minimum", 1)
            maximum = param_schema.get("maximum", 100)
            return random.randint(int(minimum), int(maximum))

        elif param_type == "number":
            minimum = param_schema.get("minimum", 0.0)
            maximum = param_schema.get("maximum", 100.0)
            return round(random.uniform(minimum, maximum), 2)

        elif param_type == "boolean":
            return random.choice([True, False])

        elif param_type == "array":
            # Generate a simple array
            items_schema = param_schema.get("items", {})
            item_value = ExampleExtractor.generate_realistic_value(
                f"{param_name}_item",
                items_schema,
                examples_pool
            )
            return [item_value]

        return f"value_{param_name}"


def test_extractor():
    """Test the example extractor with sample OpenAPI definitions."""
    sample_operation = {
        "operation_id": "get_user_by_id",
        "method": "GET",
        "path": "/users/{user_id}",
        "summary": "Retrieve user information by ID",
        "parameters": [
            {
                "name": "user_id",
                "in": "path",
                "required": True,
                "schema": {
                    "type": "string",
                    "example": "user_12345"
                }
            },
            {
                "name": "include_metadata",
                "in": "query",
                "required": False,
                "schema": {
                    "type": "boolean",
                    "default": False
                }
            },
            {
                "name": "fields",
                "in": "query",
                "required": False,
                "schema": {
                    "type": "string",
                    "enum": ["basic", "full", "extended"],
                    "example": "full"
                }
            }
        ]
    }

    logger.info("Testing ExampleExtractor:")
    logger.info("=" * 60)

    # Test 1: Extract parameter examples
    logger.info("\n1. Extract Parameter Examples:")
    examples = ExampleExtractor.extract_parameter_examples(sample_operation["parameters"])
    for param_name, values in examples.items():
        logger.info(f"   {param_name}: {values}")

    # Test 2: Build example prompt context
    logger.info("\n2. Example Prompt Context:")
    context = ExampleExtractor.build_example_prompt_context(sample_operation)
    logger.info(context)

    # Test 3: Full operation context
    logger.info("\n3. Full Operation Context for LLM:")
    full_context = ExampleExtractor.get_operation_context_for_llm(sample_operation)
    logger.info(full_context)


if __name__ == "__main__":
    test_extractor()
