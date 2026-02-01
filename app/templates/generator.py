"""
Query Template Generator

Generates natural language query templates from OpenAPI specifications.
PHASE 2 of 2-phase approach: Uses parameter pool to generate realistic queries.
"""

import json
import random
from pathlib import Path
from typing import Any, Optional
from loguru import logger


class QueryTemplateGenerator:
    """
    Generates natural language query templates from OpenAPI specs.

    PHASE 2: Takes a parameter pool (from ParameterPoolGenerator) and
    generates diverse, realistic query variations.
    """

    # Base template patterns for different operation types
    # Using angle brackets < > for placeholders (XML-style, recommended by Anthropic/OpenAI)
    PATTERNS = {
        "simple_get": [
            "Get <resource>",
            "Show me <resource>",
            "What is the <resource>?",
            "Find <resource>",
            "List <resource>",
            "Fetch <resource>",
            "I need <resource>",
            "Can you show <resource>?",
        ],
        "filtered_get": [
            "Get <resource> where <param> is <value>",
            "Show me <resource> with <param> <value>",
            "Find <resource> by <param>",
            "List <resource> filtered by <param>",
            "<resource> with <param> equal to <value>",
        ],
        "multi_param": [
            "Get <resource> with <param1>=<value1> and <param2>=<value2>",
            "Find <resource> where <param1> is <value1> and <param2> is <value2>",
        ],
        "create": [
            "Create a new <resource> with <param> <value>",
            "Add <resource> with <param> <value>",
            "Make a new <resource> with <param> <value>",
            "Add new <resource> setting <param> to <value>",
        ],
        "update": [
            "Update <resource> with <param> <value>",
            "Change <resource> <param> to <value>",
            "Modify <resource> setting <param> to <value>",
            "Set <param> of <resource> to <value>",
        ],
        "delete": [
            "Delete <resource> with <param> <value>",
            "Remove <resource> with <param> <value>",
            "Delete <resource> where <param> is <value>",
            "Remove <resource> <param> <value>",
        ],
    }

    # Linguistic variations for diversity
    VARIATIONS = {
        "question": ["What is", "Show me", "Can you find", "Get", "Fetch"],
        "action": ["Get", "Find", "List", "Show", "Retrieve"],
        "filter": ["where", "with", "having", "filtered by"],
        "condition": ["is", "equals", "is equal to", "matches"],
    }

    def __init__(self, params_pool: Optional[dict[str, list[Any]]] = None, seed: Optional[int] = None, model_name: Optional[str] = None):
        """
        Initialize the template generator.

        Args:
            params_pool: Dictionary mapping parameter names to lists of realistic values
            seed: Random seed for reproducibility
            model_name: LLM model name for LLM-powered generation
        """
        self.params_pool = params_pool or {}
        self.model_name = model_name
        if seed is not None:
            random.seed(seed)

    async def generate_from_openapi_async(
        self,
        spec: dict[str, Any],
        num_variations: int = 5,
        use_llm: bool = False
    ) -> dict[str, list[str]]:
        """
        Generate query templates from an OpenAPI specification (Async).
        
        Args:
            spec: OpenAPI specification dictionary
            num_variations: Number of template variations per operation
            use_llm: Whether to use LLM for generation
            
        Returns:
            Dictionary mapping operation IDs to template lists
        """
        from app.extractors.openapi_extractor import OpenAPIExtractor
        
        operations = OpenAPIExtractor.get_operations(spec)
        templates = {}
        
        llm_gen = None
        if use_llm:
            try:
                llm_gen = LLMQueryTemplateGenerator(model_name=self.model_name)
            except Exception as e:
                logger.warning(f"Could not initialize LLM generator: {e}. Falling back to static.")
        
        from tqdm import tqdm
        for op in tqdm(operations, desc="🧠 Generating templates (Phase 2)", unit="op"):
            op_id = op["operation_id"]

            # If LLM is enabled, try it first
            if llm_gen:
                summary = op.get("summary", "") or op.get("description", "")
                params = op.get("parameters", [])
                try:
                    # Pass full operation for dynamic examples
                    llm_templates = await llm_gen.generate(
                        summary,
                        params,
                        num_variations,
                        operation=op  # NEW: Pass full operation for better context
                    )
                    if llm_templates:
                        templates[op_id] = llm_templates
                        continue # Success with LLM, skip static fallback
                except Exception as e:
                    logger.warning(f"LLM generation failed for {op_id}: {e}")
            
            # Static Fallback or Default
            method = op["method"]
            path = op["path"]
            resource = self._extract_resource_name(path)
            parameters = op.get("parameters", [])
            
            if method == "GET":
                if parameters:
                    templates[op_id] = self._generate_get_with_params(
                        resource, parameters, num_variations
                    )
                else:
                    templates[op_id] = self._generate_simple_get(resource, num_variations)
            elif method == "POST":
                templates[op_id] = self._generate_create(resource, parameters, num_variations)
            elif method in ["PUT", "PATCH"]:
                templates[op_id] = self._generate_update(resource, parameters, num_variations)
            elif method == "DELETE":
                templates[op_id] = self._generate_delete(resource, parameters, num_variations)

        return templates

    def generate_from_openapi(
        self,
        spec: dict[str, Any],
        num_variations: int = 5,
    ) -> dict[str, list[str]]:
        """
        Generate query templates from an OpenAPI specification.
        
        Args:
            spec: OpenAPI specification dictionary
            num_variations: Number of template variations per operation
            
        Returns:
            Dictionary mapping operation IDs to template lists
        """
        # Synchronous implementation using static template patterns.
        # For async/LLM-based generation, use generate_from_openapi_async() instead.
        from app.extractors.openapi_extractor import OpenAPIExtractor

        operations = OpenAPIExtractor.get_operations(spec)
        templates = {}

        for op in operations:
            op_id = op["operation_id"]
            method = op["method"]
            path = op["path"]

            # Extract resource name from path
            resource = self._extract_resource_name(path)
            parameters = op.get("parameters", [])

            # Generate templates based on method type
            if method == "GET":
                if parameters:
                    templates[op_id] = self._generate_get_with_params(
                        resource, parameters, num_variations
                    )
                else:
                    templates[op_id] = self._generate_simple_get(resource, num_variations)
            elif method == "POST":
                templates[op_id] = self._generate_create(resource, parameters, num_variations)
            elif method in ["PUT", "PATCH"]:
                templates[op_id] = self._generate_update(resource, parameters, num_variations)
            elif method == "DELETE":
                templates[op_id] = self._generate_delete(resource, parameters, num_variations)

        return templates

    def _extract_resource_name(self, path: str) -> str:
        """Extract a clean resource name from the API path."""
        # Remove leading/trailing slashes and path parameters
        segments = [s for s in path.split("/") if s and not s.startswith("{")]

        # Convert kebab-case to snake_case or space-separated
        if segments:
            # Use the last meaningful segment
            resource = segments[-1].replace("-", " ").replace("_", " ")
            return resource.strip()

        return "resource"

    def _generate_simple_get(self, resource: str, count: int) -> list[str]:
        """Generate templates for simple GET requests."""
        base_patterns = self.PATTERNS["simple_get"]
        templates = []

        for _ in range(count):
            pattern = random.choice(base_patterns)
            template = pattern.replace("<resource>", resource)
            templates.append(template)

        return templates

    def _generate_get_with_params(
        self,
        resource: str,
        parameters: list[dict],
        count: int,
    ) -> list[str]:
        """Generate templates for GET requests with parameterized placeholders."""
        templates = []
        templates.extend(self._generate_simple_get(resource, count // 2))

        # Add parameter-specific templates with placeholders
        if parameters:
            for _ in range(count // 2):
                # Generate various patterns, keeping {{ param }} and {{ value }} as placeholders
                pattern = random.choice(self.PATTERNS["filtered_get"])
                template = pattern.replace("<resource>", resource)
                templates.append(template)

        return templates

    def _generate_create(self, resource: str, parameters: list[dict], count: int) -> list[str]:
        """Generate templates for POST/CREATE requests with parameterized placeholders."""
        base_patterns = self.PATTERNS["create"]
        templates = []

        for _ in range(count):
            pattern = random.choice(base_patterns)
            # Only replace <resource>, keep {{ param }} and {{ value }} as placeholders
            # They will be filled later by generate_samples_with_arguments()
            template = pattern.replace("<resource>", resource)
            templates.append(template)

        return templates

    def _generate_update(
        self,
        resource: str,
        parameters: list[dict],
        count: int,
    ) -> list[str]:
        """Generate templates for PUT/PATCH requests with parameterized placeholders."""
        base_patterns = self.PATTERNS["update"]
        templates = []

        for _ in range(count):
            pattern = random.choice(base_patterns)
            # Only replace <resource>, keep {{ param }} and {{ value }} as placeholders
            template = pattern.replace("<resource>", resource)
            templates.append(template)

        return templates

    def _generate_delete(self, resource: str, parameters: list[dict], count: int) -> list[str]:
        """Generate templates for DELETE requests with parameterized placeholders."""
        base_patterns = self.PATTERNS["delete"]
        templates = []

        for _ in range(count):
            pattern = random.choice(base_patterns)
            # Only replace <resource>, keep {{ param }} and {{ value }} as placeholders
            template = pattern.replace("<resource>", resource)
            templates.append(template)

        return templates

    def _get_param_value(self, param_name: str, param: dict) -> Any:
        """
        Get a random value for a parameter from the pool.

        Args:
            param_name: Name of the parameter
            param: Parameter schema dict

        Returns:
            Random value from pool, or fallback value if not in pool
        """
        # Try to get from pool first
        if param_name in self.params_pool and self.params_pool[param_name]:
            return random.choice(self.params_pool[param_name])

        # Fallback to schema example/default
        schema = param.get("schema", {})
        if "example" in schema:
            return schema["example"]
        if "default" in schema:
            return schema["default"]
        if "enum" in schema and schema["enum"]:
            return random.choice(schema["enum"])

        # Last resort: type-based fallback
        data_type = schema.get("type", "string")
        fallbacks = {
            "string": "value",
            "integer": 100,
            "number": 100.0,
            "boolean": True,
        }
        return fallbacks.get(data_type, "value")

    def _get_example_value(self, param: dict) -> Any:
        """
        Get an example value for a parameter (legacy method).
        Kept for compatibility with _generate_get_with_params.
        """
        param_name = param.get("name", "value")
        return self._get_param_value(param_name, param)

    @staticmethod
    def _extract_placeholders(template: str) -> list[str]:
        """
        Extract and clean placeholder names from a template string.

        Handles various syntaxes:
        - Angle brackets (PREFERRED): <param>, <city>
        - Curly braces (LEGACY): {{ param }}, {{param}}, { { param } }
        - Complex legacy: {{ expand | join(, {{#if expand}}, {{limit: 25}}
        - Nested legacy: {{starting.after}}
        - Handlebars blocks: {{#if condition}}...{{/if}}

        Args:
            template: Template string containing placeholders

        Returns:
            List of cleaned parameter names
        """
        import re

        if not template:
            return []

        # Match patterns:
        # 1. PREFERRED: Angle brackets < >
        # 2. LEGACY: {{ ... }} or {{...}}
        # 3. LEGACY: With extra spaces { { ... } }
        patterns = [
            r'<(\w+)>',  # Angle brackets <param> (PREFERRED)
            r'\{\{\s*([^}]+?)\s*\}\}',  # Standard {{ ... }}
            r'\{\s+\{\s*([^}]+?)\s*\}\s+\}',  # Spaced { { ... } }
        ]

        raw_placeholders = []
        for pattern in patterns:
            raw_placeholders.extend(re.findall(pattern, template))

        placeholders = []
        seen = set()  # Deduplication

        for raw in raw_placeholders:
            try:
                # Remove leading/trailing whitespace
                cleaned = raw.strip()

                # Remove Handlebars/Jinja directives: {{#if expand}} -> expand, {{/if}} -> if
                # For closing tags like {{/if}}, skip them entirely
                if cleaned.startswith('/'):
                    continue
                cleaned = re.sub(r'^[#/]\w+\s+', '', cleaned)

                # Remove filters/pipes: {{ expand | join( -> expand
                if '|' in cleaned:
                    cleaned = cleaned.split('|')[0].strip()

                # Remove default values: {{limit: 25}} -> limit
                if ':' in cleaned:
                    cleaned = cleaned.split(':')[0].strip()

                # Convert dots to underscores: {{starting.after}} -> starting_after
                cleaned = cleaned.replace('.', '_')

                # Extract only valid identifier (word characters)
                match = re.match(r'^(\w+)', cleaned)
                if match:
                    param_name = match.group(1)
                    # Skip Handlebars keywords
                    if param_name not in ['if', 'else', 'each', 'with', 'unless'] and param_name not in seen:
                        placeholders.append(param_name)
                        seen.add(param_name)

            except (AttributeError, IndexError, TypeError):
                # Skip malformed placeholders
                continue

        return placeholders


class TemplateManager:
    """
    Manages templates for query generation using simple string replacement.

    Loads templates from files and provides rendering capabilities.
    """

    def __init__(self, templates_dir: Optional[Path | str] = None):
        """
        Initialize the template manager.

        Args:
            templates_dir: Directory containing template files
        """
        self.templates_dir = Path(templates_dir) if templates_dir else None

    def render(self, template_str: str, context: dict[str, Any]) -> str:
        """
        Render a template string with the given context using regex-based replacement.
        Handles placeholders with varying whitespace and special characters.

        Supported formats (in order of preference):
        - PREFERRED: <key> (angle brackets, XML-style)
        - LEGACY: {{key}}, {{ key }}, {{  key  }}
        - LEGACY: {{key: default}} (ignores default value)
        - LEGACY: {{key.nested}} (converts to key_nested)
        - LEGACY: {{ key | filter }} (ignores filter)

        Args:
            template_str: Template string with <placeholder> or {{ placeholder }} syntax
            context: Variables to substitute into the template

        Returns:
            Rendered string with all placeholders replaced
        """
        import re

        if not template_str or not context:
            return template_str

        result = template_str

        # Sort keys by length (descending) to handle longer keys first
        sorted_keys = sorted(context.keys(), key=len, reverse=True)

        for key in sorted_keys:
            try:
                value = str(context[key]) if context[key] is not None else ""

                # Pattern variations to match:
                # PREFERRED FORMAT: <key>
                # LEGACY FORMATS: {{ key }}, {{key: value}}, {{ key | filter }}, etc.

                patterns = [
                    # PREFERRED: Angle brackets <key>
                    r'<' + re.escape(key) + r'>',
                    # LEGACY: Standard {{ key }}
                    r'\{\{\s*' + re.escape(key) + r'\s*\}\}',
                    # LEGACY: With extra spaces { { key } }
                    r'\{\s+\{\s*' + re.escape(key) + r'\s*\}\s+\}',
                    # LEGACY: With default value {{key: value}}
                    r'\{\{\s*' + re.escape(key) + r'\s*:[^}]*\}\}',
                    # LEGACY: With pipe/filter {{ key | filter }}
                    r'\{\{\s*' + re.escape(key) + r'\s*\|[^}]*\}\}',
                    # LEGACY: Handlebars #if block start {{#if key}}
                    r'\{\{#if\s+' + re.escape(key) + r'\s*\}\}',
                ]

                # If key contains underscore, also match dotted version
                if '_' in key:
                    dotted_key = key.replace('_', '.')
                    patterns.extend([
                        r'\{\{\s*' + re.escape(dotted_key) + r'\s*\}\}',
                        r'\{\s+\{\s*' + re.escape(dotted_key) + r'\s*\}\s+\}',
                        r'\{\{\s*' + re.escape(dotted_key) + r'\s*:[^}]*\}\}',
                        r'\{\{\s*' + re.escape(dotted_key) + r'\s*\|[^}]*\}\}',
                    ])

                # Apply all patterns
                for pattern in patterns:
                    result = re.sub(pattern, value, result)

            except (TypeError, AttributeError) as e:
                logger.warning(f"Failed to replace placeholder '{key}': {e}")
                continue

        # Post-processing: Remove remaining Handlebars/Jinja syntax
        # Remove {{#if ...}}, {{/if}}, {{else}}, etc.
        result = re.sub(r'\{\{#\w+\s+[^}]*\}\}', '', result)  # {{#if condition}}
        result = re.sub(r'\{\{/\w+\}\}', '', result)  # {{/if}}
        result = re.sub(r'\{\{else\}\}', '', result)  # {{else}}

        return result

    def load_template_file(self, filename: str) -> str:
        """
        Load a template from a file.

        Args:
            filename: Name of the template file

        Returns:
            Template content as string
        """
        if not self.templates_dir:
            raise ValueError("No templates directory configured")

        template_path = self.templates_dir / filename
        if not template_path.exists():
            raise FileNotFoundError(f"Template not found: {template_path}")

        return template_path.read_text()

    def save_templates(
        self,
        templates: dict[str, list[str]],
        output_path: Path | str,
    ) -> None:
        """
        Save generated templates to a JSON file.

        Args:
            templates: Dictionary of templates
            output_path: Path to save the templates
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(templates, f, indent=2)

        logger.success(f"Saved {len(templates)} template groups to: {output_path}")

    @staticmethod
    def load_templates(input_path: Path | str) -> dict[str, list[str]]:
        """
        Load templates from a JSON file.

        Args:
            input_path: Path to the templates file

        Returns:
            Dictionary of templates
        """
        with open(input_path, "r") as f:
            return json.load(f)


# ============================================================================
# BUILT-IN TEMPLATES (as fallback)
# ============================================================================

BUILT_IN_TEMPLATES = {
    "weather_query": "Weather in {{ city }}{% if country %}, {{ country }}{% endif %}{% if unit %} in {{ unit }}{% endif %}",
    "multi_city": "Weather in {% for city in cities %}{{ city }}{% if not loop.last %} and {% endif %}{% endfor %}",
}


def generate_queries_from_templates(
    templates: dict[str, list[str]],
    params_pool: dict[str, list[Any]],
    num_queries: int = 100,
) -> list[str]:
    """
    Generate queries by substituting parameters into templates.

    Args:
        templates: Dictionary mapping template names to template strings
        params_pool: Dictionary mapping param names to possible values
        num_queries: Number of queries to generate

    Returns:
        List of generated query strings
    """
    queries = []
    manager = TemplateManager()

    all_templates = []
    for template_group in templates.values():
        all_templates.extend(template_group)

    for _ in range(num_queries):
        template = random.choice(all_templates)

        # Build context from params_pool
        context = {}
        for key in params_pool:
            if key in template:
                context[key] = random.choice(params_pool[key])

        # Render template
        query = manager.render(template, context)
        queries.append(query)

    return queries


def generate_samples_with_arguments(
    templates: list[str],
    params_pool: dict[str, list[Any]],
    operation_id: str,
    openapi_spec: dict[str, Any] | None = None,
    num_samples: int = 10,
) -> list[dict[str, Any]]:
    """
    Generate samples with both query and structured arguments.

    This function tracks which parameter values are used in each query,
    enabling proper FunctionGemma format conversion.

    Args:
        templates: List of template strings for this operation
        params_pool: Dictionary mapping param names to possible values
        operation_id: The operation ID for these samples
        openapi_spec: OpenAPI spec to look up valid parameters for the operation
        num_samples: Number of samples to generate

    Returns:
        List of samples with 'query', 'operation_id', and 'arguments' fields
    """
    import re
    from app.extractors.openapi_extractor import OpenAPIExtractor

    samples = []
    manager = TemplateManager()
    
    # 1. Identify valid parameters for this operation if spec is available
    valid_params = []
    if openapi_spec:
        operations = OpenAPIExtractor.get_operations(openapi_spec)
        op_def = next((op for op in operations if op["operation_id"] == operation_id), None)
        if op_def:
            # Extract param names from operation definition
            valid_params = [p["name"] for p in op_def.get("parameters", [])]
    
    # If no spec or no params found, fallback to using all available params in pool
    # (though this is what caused the generic 'value' issue, it's a necessary fallback if spec fails)
    pool_keys = list(params_pool.keys())
    candidate_params = [p for p in valid_params if p in params_pool]
    
    # If we found valid overlapping parameters, use ONLY those. 
    # Otherwise fallback to global pool (backward compatibility).
    use_context_aware = bool(candidate_params)
    param_source = candidate_params if use_context_aware else pool_keys

    for _ in range(num_samples):
        if not templates:
            break

        template = random.choice(templates)

        # Extract and clean placeholders from template
        placeholders = QueryTemplateGenerator._extract_placeholders(template)

        # Build context and track arguments
        context = {}
        arguments = {}

        # Track param-value pairs for meta-placeholders
        param_value_pairs = {}

        # First pass: process param placeholders and pick values
        for placeholder in placeholders:
            if placeholder in ['param', 'param1', 'param2'] and param_source:
                # Pick a random parameter and its value FROM THE VALID CONTEXT
                param_name = random.choice(param_source)
                param_value = random.choice(params_pool[param_name])
                # Store the pair for this placeholder
                param_value_pairs[placeholder] = (param_name, param_value)

        # Second pass: fill all placeholders
        for placeholder in placeholders:
            # Skip if already filled
            if placeholder in context:
                continue

            # Skip meta placeholders like 'resource' - these are template structure, not API params
            if placeholder == 'resource':
                # For resource, extract from operation_id or use default
                context[placeholder] = operation_id.replace('_', ' ')

            elif placeholder in params_pool and params_pool[placeholder]:
                # Direct placeholder match (e.g. {{ city }} in weather example)
                value = random.choice(params_pool[placeholder])
                context[placeholder] = value
                arguments[placeholder] = value

            elif placeholder in ['param', 'param1', 'param2']:
                # Use the pre-selected param name
                if placeholder in param_value_pairs:
                    param_name, _ = param_value_pairs[placeholder]
                    context[placeholder] = param_name

            elif placeholder in ['value', 'value1', 'value2']:
                # Use the corresponding param's value
                param_placeholder = placeholder.replace('value', 'param')
                if param_placeholder in param_value_pairs:
                    param_name, param_value = param_value_pairs[param_placeholder]
                    context[placeholder] = param_value
                    # Track in arguments
                    arguments[param_name] = param_value

            else:
                # Try fuzzy matching for placeholder names (e.g., account_id -> account, new_name -> name)
                # This handles LLM-generated placeholders that don't exactly match pool keys
                matched_param = None
                matched_value = None

                # Try exact match in valid_params first
                if placeholder in valid_params and placeholder in params_pool:
                    matched_param = placeholder
                    matched_value = random.choice(params_pool[placeholder])
                else:
                    # Try partial matching: look for pool keys that are substrings of placeholder
                    # e.g., "account_id" contains "account", "new_name" contains "name"
                    for pool_key in params_pool:
                        if pool_key in placeholder and params_pool[pool_key]:
                            # Prefer longer matches (more specific)
                            if matched_param is None or len(pool_key) > len(matched_param):
                                matched_param = pool_key
                                matched_value = random.choice(params_pool[pool_key])

                    # If no substring match, try reverse: placeholder is substring of pool key
                    if matched_param is None:
                        for pool_key in params_pool:
                            if placeholder in pool_key and params_pool[pool_key]:
                                matched_param = pool_key
                                matched_value = random.choice(params_pool[pool_key])
                                break

                if matched_param and matched_value is not None:
                    context[placeholder] = matched_value
                    # Track original placeholder name in arguments if it's a valid param
                    if placeholder in valid_params:
                        arguments[placeholder] = matched_value
                    else:
                        # Use the matched param name from pool
                        arguments[matched_param] = matched_value
                else:
                    # No match found - use empty string to remove the placeholder from output
                    context[placeholder] = ""

        # Render template
        query = manager.render(template, context)

        # Clean up any remaining temporary markers
        arguments = {k: v for k, v in arguments.items() if not k.startswith('__')}

        samples.append({
            "query": query,
            "operation_id": operation_id,
            "arguments": arguments if arguments else {},
        })

    return samples


def merge_with_existing_templates(
    new_templates: dict[str, list[str]],
    existing_path: Path | str,
) -> dict[str, list[str]]:
    """
    Merge new templates with existing ones.

    Args:
        new_templates: New templates to add
        existing_path: Path to existing templates file

    Returns:
        Merged templates dictionary
    """
    if Path(existing_path).exists():
        existing = TemplateManager.load_templates(existing_path)

        for key, templates in new_templates.items():
            if key in existing:
                # Deduplicate
                existing[key] = list(set(existing[key] + templates))
            else:
                existing[key] = templates

        return existing

    return new_templates



# ============================================================================
# LLM TEMPLATE GENERATOR
# ============================================================================

from pydantic import BaseModel, Field
from pydantic_ai import Agent

class TemplateList(BaseModel):
    templates: list[str] = Field(description="List of natural language query templates")

class LLMQueryTemplateGenerator:
    """
    Generates query templates using an LLM for greater diversity.
    """

    def __init__(self, model_name: Optional[str] = None):
        from app.config import settings
        self.model_name = model_name or settings.GENERATOR_MODEL
        
        self.agent = Agent(
            self.model_name,
            # NOTE: output_type parameter removed due to Ollama compatibility issues.
            # Ollama models don't support structured output via tool calling reliably.
            # Instead, we use regex-based JSON parsing (see generate() method) with 3-level fallback:
            # 1. Direct json.loads()
            # 2. Python ast.literal_eval()
            # 3. JSON with trailing comma fixes
            system_prompt=(
                "You are an expert in generating natural language query templates for API operations. "
                "Generate diverse, realistic user queries that would trigger the described API operation. "
                "Use angle brackets for placeholders, e.g., <city>. "
                "This format helps you recognize placeholders clearly without confusion with template engines. "
                "Vary the phrasing, structure, and complexity.\n\n"
                "CRITICAL: Return ONLY raw query strings, NOT dictionaries or objects.\n"
                "WRONG: {'query': 'Show details'}\n"
                "WRONG: {\"query\": \"Show details\"}\n"
                "RIGHT: \"Show details\"\n\n"
                "Return ONLY a JSON list of strings, like this: \n"
                '["Query 1 with <param>", "Query 2 with <param>"]\n'
                "If only one variation is requested, return a list with a single item: "
                '["Query 1 with <param>"]'
            ),
             retries=2
        )

    async def generate(
        self,
        operation_summary: str,
        parameters: list[dict],
        num_variations: int = 5,
        operation: Optional[dict[str, Any]] = None
    ) -> list[str]:
        """
        Generate templates using the LLM with dynamic examples.

        Args:
            operation_summary: Summary/description of the operation
            parameters: List of parameter definitions
            num_variations: Number of template variations to generate
            operation: Full operation definition (optional, for better examples)
        """
        from app.extractors.example_extractor import ExampleExtractor
        from app.parsers.llm_output_parser import LLMOutputParser

        # Build enhanced prompt with dynamic examples
        prompt_parts = [f"Operation: {operation_summary}"]

        # Add parameter context with realistic examples if operation is provided
        if operation and parameters:
            example_context = ExampleExtractor.build_example_prompt_context(
                operation,
                num_examples=2
            )
            prompt_parts.append(example_context)
        else:
            # Fallback to basic parameter list
            prompt_parts.append(f"Parameters: {parameters}")

        prompt_parts.append(
            f"\nGenerate {num_variations} distinct natural language query templates. "
            "Use the parameter examples above to create realistic queries. "
            "Use angle brackets for placeholders (e.g., <parameter_name>).\n\n"
            "IMPORTANT: Return ONLY plain query strings in the JSON list. "
            "DO NOT include 'query' keys or dictionaries. "
            "Each template must be a simple string like \"Get user with ID <user_id>\"."
        )

        prompt = "\n".join(prompt_parts)

        try:
            result = await self.agent.run(prompt)
            content = result.output

            # Use robust parser instead of manual parsing
            templates = LLMOutputParser.parse_list(content)

            # Fallback for single variation constraint issues
            if not templates and num_variations == 1 and content.strip():
                # Sometimes LLMs returns just the string without JSON structure for n=1
                cleaned = content.strip().strip('"').strip("'")
                if "{" not in cleaned and "[" not in cleaned:
                     logger.warning("Applying single-item fallback for non-JSON output")
                     templates = [cleaned]

            if templates:
                # logger.debug(f"✓ Successfully parsed {len(templates)} templates")
                return [str(t) for t in templates]

            logger.warning(f"LLM parser returned None. Raw output preview: {content[:500]}...")
            return []

        except Exception as e:
            logger.error(f"LLM generation failed with exception: {type(e).__name__}: {e}")
            return []


async def main():
    """CLI entry point for testing."""
    import sys
    import asyncio
    
    if len(sys.argv) < 3:
        logger.error("Usage: python -m app.templates.generator <openapi.json> <output.json>")
        sys.exit(1)

    spec_path = sys.argv[1]
    output_path = sys.argv[2]

    # Load spec
    with open(spec_path) as f:
        spec = json.load(f)

    # Generate templates
    generator = QueryTemplateGenerator()
    # Note: To use LLM generator, one would need to call it asynchronously.
    # For this CLI test, we stick to the synchronous static generator for now 
    # or we would need to refactor this main to be async compatible with LLM calls throughout.
    
    # For demonstration, we just use the static generator here as the LLM one 
    # would make this script run much slower and requires OLLAMA.
    templates = generator.generate_from_openapi(spec, num_variations=5)

    # Save templates
    manager = TemplateManager()
    manager.save_templates(templates, output_path)

    logger.info(f"Generated {len(templates)} template groups")


if __name__ == "__main__":
    asyncio.run(main())

