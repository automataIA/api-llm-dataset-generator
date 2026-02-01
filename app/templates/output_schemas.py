"""
Output Template Schemas

Defines Pydantic models for dataset output templates.
Supports multiple formats (FunctionGemma, Simple, Custom) via external YAML/JSON configs.
"""

from typing import Any, Literal
from pydantic import BaseModel, Field


class FieldMapping(BaseModel):
    """
    Maps a source field to a target field with optional transformation.

    Examples:
        Simple rename: source="query" → target="user_content"
        Nested: source="query" → target="messages[0].content"
        Transform: source="operation_id" → target="tool_name" + extract_args()
    """
    source: str = Field(..., description="Source field name from generated data")
    target: str = Field(..., description="Target field path in output (supports dot notation)")
    transform: str | None = Field(None, description="Optional transformation function name")
    default: Any | None = Field(None, description="Default value if source is missing")


class MessageTemplate(BaseModel):
    """Template for a conversational message."""
    role: str = Field(..., description="Message role: user, assistant, developer, etc.")
    content_source: str | None = Field(None, description="Source field for content (e.g., 'query')")
    content_static: str | None = Field(None, description="Static content (e.g., system prompt)")
    tool_calls_source: str | None = Field(None, description="Source for tool_calls structure")


class ToolDefinitionTemplate(BaseModel):
    """Template for tool/function definition."""
    name_source: str = Field(..., description="Source field for tool name (e.g., 'operation_id')")
    description_source: str | None = Field(None, description="Source for tool description")
    description_static: str | None = Field(None, description="Static description")
    parameters_source: str | None = Field(None, description="Source for parameters schema")
    include_in_output: bool = Field(True, description="Whether to include tools array in output")


class OutputTemplate(BaseModel):
    """
    Main output template configuration.

    Defines how to transform generated dataset into target format.
    Can be loaded from YAML/JSON files.
    """
    name: str = Field(..., description="Template name (e.g., 'functiongemma', 'simple')")
    version: str = Field("1.0", description="Template version")
    description: str = Field("", description="Template description")

    format_type: Literal["simple", "conversational", "custom"] = Field(
        ...,
        description="Output format type"
    )

    # Simple format (flat structure)
    simple_mappings: list[FieldMapping] | None = Field(
        None,
        description="Field mappings for simple format (e.g., query → user_content)"
    )

    # Conversational format (messages-based)
    messages_template: list[MessageTemplate] | None = Field(
        None,
        description="Template for messages array in conversational format"
    )

    tools_template: ToolDefinitionTemplate | None = Field(
        None,
        description="Template for tools/functions definitions"
    )

    # Custom fields to include
    include_fields: list[str] | None = Field(
        None,
        description="Additional fields to include in output (e.g., ['complexity', 'provenance'])"
    )

    exclude_fields: list[str] | None = Field(
        None,
        description="Fields to exclude from output (e.g., ['_provenance'])"
    )

    # Output configuration
    output_format: Literal["jsonl", "json", "yaml"] = Field(
        "jsonl",
        description="Output file format"
    )

    # Validation (uses Pydantic models)
    validation_model: str | None = Field(
        None,
        description="Pydantic model class name for validation (e.g., 'FunctionGemmaSample', 'SimpleSample')"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "name": "functiongemma",
                "version": "1.0",
                "description": "FunctionGemma fine-tuning format",
                "format_type": "conversational",
                "messages_template": [
                    {
                        "role": "user",
                        "content_source": "query"
                    },
                    {
                        "role": "assistant",
                        "content_static": "",
                        "tool_calls_source": "operation_id"
                    }
                ],
                "tools_template": {
                    "name_source": "operation_id",
                    "description_static": "API operation",
                    "include_in_output": True
                },
                "exclude_fields": ["_provenance", "complexity"],
                "output_format": "jsonl"
            }
        }


class GeneratedSample(BaseModel):
    """
    Input data model for a generated sample.
    This is what the generator produces.
    """
    query: str = Field(..., description="Natural language query")
    operation_id: str = Field(..., description="API operation ID")
    arguments: dict[str, Any] | None = Field(None, description="Extracted arguments from query")
    complexity: str | None = Field(None, description="Query complexity")
    provenance: dict[str, Any] | None = Field(None, description="Generation metadata", alias="_provenance")

    class Config:
        populate_by_name = True


class FunctionGemmaSample(BaseModel):
    """
    Output data model for FunctionGemma format.
    """
    messages: list[dict[str, Any]] = Field(..., description="Conversational messages")
    tools: list[dict[str, Any]] | None = Field(None, description="Tool definitions")

    class Config:
        json_schema_extra = {
            "example": {
                "messages": [
                    {
                        "role": "user",
                        "content": "Create a new pet with name Whiskers"
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "addPet",
                                    "arguments": {"name": "Whiskers"}
                                }
                            }
                        ]
                    }
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "addPet",
                            "description": "Add a new pet to the store",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "name": {
                                        "type": "string",
                                        "description": "Pet name"
                                    }
                                }
                            }
                        }
                    }
                ]
            }
        }


class SimpleSample(BaseModel):
    """
    Output data model for simple format.
    """
    user_content: str = Field(..., description="User query")
    tool_name: str = Field(..., description="Tool/function name")
    tool_arguments: str = Field(..., description="Tool arguments as JSON string")

    class Config:
        json_schema_extra = {
            "example": {
                "user_content": "Create a new pet with name Whiskers",
                "tool_name": "addPet",
                "tool_arguments": '{"name": "Whiskers"}'
            }
        }


class ShareGPTSample(BaseModel):
    """
    Output data model for ShareGPT format (LLaMA-Factory compatible).

    ShareGPT format uses 'conversations' array with roles:
    - human: user input
    - gpt: assistant response
    - function_call: tool invocation
    - observation: tool result
    - system: system prompt
    """
    conversations: list[dict[str, Any]] = Field(..., description="Conversation turns with 'from' and 'value' fields")
    system: str | None = Field(None, description="Optional system prompt")
    tools: str | None = Field(None, description="Optional tool descriptions")

    class Config:
        json_schema_extra = {
            "example": {
                "conversations": [
                    {
                        "from": "human",
                        "value": "Create a new pet with name Whiskers"
                    },
                    {
                        "from": "function_call",
                        "value": '{"name": "addPet", "arguments": {"name": "Whiskers"}}'
                    }
                ],
                "system": "You are a helpful assistant with access to tools",
                "tools": '[{"type": "function", "function": {"name": "addPet", "description": "Add a new pet"}}]'
            }
        }
