"""
Template Transformer

Transforms generated dataset samples into target format using templates.
Supports FunctionGemma, Simple, and Custom formats.
"""

import json
import re
from typing import Any

from loguru import logger

from app.templates.output_schemas import (
    OutputTemplate,
    GeneratedSample,
    FunctionGemmaSample,
    SimpleSample,
    ShareGPTSample
)


class TemplateTransformer:
    """
    Transforms generated samples into target format using output templates.
    """

    def __init__(self, template: OutputTemplate, openapi_spec: dict[str, Any] | None = None):
        """
        Initialize transformer with a template.

        Args:
            template: Output template defining transformation rules
            openapi_spec: Optional OpenAPI spec for extracting tool descriptions/parameters
        """
        self.template = template
        self.openapi_spec = openapi_spec
        logger.debug(f"TemplateTransformer initialized with template: {template.name}")

    def transform(self, sample: dict[str, Any]) -> dict[str, Any]:
        """
        Transform a single sample according to template.

        Args:
            sample: Generated sample (query, operation_id, etc.)

        Returns:
            Transformed sample in target format

        Example:
            >>> transformer = TemplateTransformer(template)
            >>> input_sample = {"query": "Add pet", "operation_id": "addPet"}
            >>> output = transformer.transform(input_sample)
        """
        if self.template.format_type == "simple":
            return self._transform_simple(sample)
        elif self.template.format_type == "conversational":
            return self._transform_conversational(sample)
        else:  # custom
            return self._transform_custom(sample)

    def _transform_simple(self, sample: dict[str, Any]) -> dict[str, Any]:
        """
        Transform to simple flat format using field mappings.

        Example output:
            {
                "user_content": "Create a new pet",
                "tool_name": "addPet",
                "tool_arguments": '{"name": "Whiskers"}'
            }
        """
        if not self.template.simple_mappings:
            raise ValueError("Simple format requires simple_mappings in template")

        result = {}

        for mapping in self.template.simple_mappings:
            # Get source value
            source_value = sample.get(mapping.source, mapping.default)

            # Apply transformation if specified
            if mapping.transform:
                source_value = self._apply_transform(
                    source_value,
                    mapping.transform,
                    sample
                )

            # Set target field
            result[mapping.target] = source_value

        return result

    def _transform_conversational(self, sample: dict[str, Any]) -> dict[str, Any]:
        """
        Transform to conversational format with messages and tools.

        Supports two formats:
        1. OpenAI/FunctionGemma: {"messages": [...], "tools": [...]}
        2. ShareGPT: {"conversations": [...], "system": "...", "tools": "..."}

        Example output (FunctionGemma format):
            {
                "messages": [
                    {"role": "user", "content": "Create a new pet"},
                    {"role": "assistant", "content": "", "tool_calls": [...]}
                ],
                "tools": [...]
            }

        Example output (ShareGPT format):
            {
                "conversations": [
                    {"from": "human", "value": "Create a new pet"},
                    {"from": "function_call", "value": '{"name": "addPet", "arguments": {...}}'}
                ],
                "tools": '[...]'
            }
        """
        if not self.template.messages_template:
            raise ValueError("Conversational format requires messages_template")

        # Detect format type from first message role
        is_sharegpt = self.template.messages_template[0].role in ["human", "gpt", "function_call", "observation"]

        if is_sharegpt:
            return self._transform_sharegpt(sample)
        else:
            return self._transform_openai(sample)

    def _transform_openai(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Transform to OpenAI/FunctionGemma format."""
        result = {}

        # Build messages array
        messages = []
        for msg_template in self.template.messages_template:
            message = {"role": msg_template.role}

            # Set content
            if msg_template.content_source:
                message["content"] = sample.get(msg_template.content_source, "")
            elif msg_template.content_static is not None:
                message["content"] = msg_template.content_static
            else:
                message["content"] = ""

            # Set tool_calls if this is assistant message
            if msg_template.tool_calls_source:
                tool_calls = self._build_tool_calls(sample, msg_template.tool_calls_source)
                if tool_calls:
                    message["tool_calls"] = tool_calls

            messages.append(message)

        result["messages"] = messages

        # Build tools array if requested
        if self.template.tools_template and self.template.tools_template.include_in_output:
            tools = self._build_tools_array(sample)
            if tools:
                result["tools"] = tools

        return result

    def _transform_sharegpt(self, sample: dict[str, Any]) -> dict[str, Any]:
        """
        Transform to ShareGPT format (LLaMA-Factory compatible).

        ShareGPT uses:
        - "conversations" array with {"from": role, "value": content}
        - "system" string (optional)
        - "tools" string (optional, JSON stringified)
        """
        result = {}

        # Build conversations array
        conversations = []
        for msg_template in self.template.messages_template:
            conversation = {"from": msg_template.role}

            # Set value
            if msg_template.content_source:
                conversation["value"] = sample.get(msg_template.content_source, "")
            elif msg_template.content_static is not None:
                conversation["value"] = msg_template.content_static
            elif msg_template.tool_calls_source:
                # For function_call role, build JSON string
                tool_name = sample.get(msg_template.tool_calls_source)
                arguments = sample.get("arguments", {})
                function_call = {
                    "name": tool_name,
                    "arguments": arguments
                }
                conversation["value"] = json.dumps(function_call, ensure_ascii=False)
            else:
                conversation["value"] = ""

            conversations.append(conversation)

        result["conversations"] = conversations

        # Add optional system prompt
        # For now, use a default or extract from sample if available
        if sample.get("system_prompt"):
            result["system"] = sample["system_prompt"]

        # Build tools string if requested (JSON stringified)
        if self.template.tools_template and self.template.tools_template.include_in_output:
            tools = self._build_tools_array(sample)
            if tools:
                result["tools"] = json.dumps(tools, ensure_ascii=False)

        return result

    def _transform_custom(self, sample: dict[str, Any]) -> dict[str, Any]:
        """
        Transform to custom format using simple mappings.
        """
        # Custom format uses simple mappings if available
        if self.template.simple_mappings:
            return self._transform_simple(sample)

        # Otherwise, copy all fields except excluded ones
        result = {}
        exclude = set(self.template.exclude_fields or [])

        for key, value in sample.items():
            if key not in exclude:
                result[key] = value

        # Add included fields if specified
        if self.template.include_fields:
            for field in self.template.include_fields:
                if field in sample and field not in result:
                    result[field] = sample[field]

        return result

    def _build_tool_calls(self, sample: dict[str, Any], source_field: str) -> list[dict[str, Any]]:
        """
        Build tool_calls array for assistant message.

        Args:
            sample: Generated sample
            source_field: Field containing operation/tool name

        Returns:
            tool_calls array in FunctionGemma format
        """
        tool_name = sample.get(source_field)
        if not tool_name:
            return []

        # Get pre-calculated arguments from sample
        # These are already generated by generate_samples_with_arguments()
        # with proper keys and values from the parameter pool
        arguments = sample.get("arguments")

        # Use empty dict if arguments not present, but NEVER try to extract from query
        if arguments is None:
            logger.debug(f"No arguments found for {tool_name}, using empty dict")
            arguments = {}

        tool_call = {
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": arguments
            }
        }

        return [tool_call]

    def _build_tools_array(self, sample: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Build tools array with function definitions.

        Args:
            sample: Generated sample

        Returns:
            tools array with function schemas
        """
        if not self.template.tools_template:
            return []

        tool_name = sample.get(self.template.tools_template.name_source)
        if not tool_name:
            return []

        # Get description from OpenAPI spec or use static/default
        description = self._get_tool_description(tool_name)

        # Get parameters schema from OpenAPI spec or infer from arguments
        parameters = self._get_tool_parameters(tool_name, sample.get("arguments", {}))

        tool_def = {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": description,
                "parameters": parameters
            }
        }

        return [tool_def]

    def _get_tool_description(self, tool_name: str) -> str:
        """Get tool description from OpenAPI spec or template."""
        # Try OpenAPI spec first
        if self.openapi_spec:
            description = self._extract_description_from_spec(tool_name)
            if description:
                return description

        # Fall back to template
        if self.template.tools_template:
            if self.template.tools_template.description_static:
                return self.template.tools_template.description_static

        # Default
        return f"Execute {tool_name} operation"

    def _get_tool_parameters(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Get tool parameters schema from OpenAPI spec or infer from arguments."""
        # Try OpenAPI spec first
        if self.openapi_spec:
            params = self._extract_parameters_from_spec(tool_name)
            if params:
                return params

        # Infer from arguments
        if arguments:
            properties = {}
            for key, value in arguments.items():
                # Infer type from value
                value_type = type(value).__name__
                if value_type == "str":
                    param_type = "string"
                elif value_type in ("int", "float"):
                    param_type = "number"
                elif value_type == "bool":
                    param_type = "boolean"
                elif value_type in ("list", "tuple"):
                    param_type = "array"
                elif value_type == "dict":
                    param_type = "object"
                else:
                    param_type = "string"

                properties[key] = {
                    "type": param_type,
                    "description": f"Parameter {key}"
                }

            return {
                "type": "object",
                "properties": properties
            }

        # Default empty schema
        return {
            "type": "object",
            "properties": {}
        }

    def _extract_description_from_spec(self, operation_id: str) -> str | None:
        """Extract operation description from OpenAPI spec."""
        if not self.openapi_spec or "paths" not in self.openapi_spec:
            return None

        # Search for operation_id in all paths
        for path, methods in self.openapi_spec["paths"].items():
            for method, operation in methods.items():
                if isinstance(operation, dict) and operation.get("operationId") == operation_id:
                    return operation.get("summary") or operation.get("description")

        return None

    def _extract_parameters_from_spec(self, operation_id: str) -> dict[str, Any] | None:
        """Extract parameters schema from OpenAPI spec."""
        # This is a simplified version - full implementation would need to handle
        # requestBody, path parameters, query parameters, etc.
        # For now, return None to trigger inference
        return None

    def _extract_arguments_from_query(self, query: str, tool_name: str) -> dict[str, Any]:
        """
        Extract arguments from natural language query.

        This is a simple heuristic - could be enhanced with NLP.

        Example:
            "Create a new pet with name Whiskers" → {"name": "Whiskers"}
        """
        arguments = {}

        # Common patterns: "with <key> <value>", "setting <key> to <value>"
        patterns = [
            r'with\s+(\w+)\s+([^\s,]+)',  # "with name Whiskers"
            r'setting\s+(\w+)\s+to\s+([^\s,]+)',  # "setting status to available"
            r'(\w+)\s+is\s+([^\s,]+)',  # "status is pending"
            r'(\w+)\s+([^\s,]+)',  # "name Whiskers" (last resort)
        ]

        for pattern in patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            for key, value in matches:
                # Skip common words that aren't parameters
                if key.lower() not in ('a', 'an', 'the', 'new', 'with', 'to', 'is'):
                    arguments[key] = value

        return arguments

    def _apply_transform(self, value: Any, transform_name: str, full_sample: dict[str, Any]) -> Any:
        """
        Apply a transformation function to a value.

        Args:
            value: Value to transform
            transform_name: Name of transformation function
            full_sample: Full sample (for context-dependent transforms)

        Returns:
            Transformed value
        """
        transforms = {
            "json_stringify": lambda v: json.dumps(v) if v is not None else "{}",
            "lowercase": lambda v: str(v).lower() if v else "",
            "uppercase": lambda v: str(v).upper() if v else "",
            "strip": lambda v: str(v).strip() if v else "",
        }

        if transform_name not in transforms:
            logger.warning(f"Unknown transform: {transform_name}, returning value as-is")
            return value

        try:
            return transforms[transform_name](value)
        except Exception as e:
            logger.error(f"Transform '{transform_name}' failed: {e}")
            return value
