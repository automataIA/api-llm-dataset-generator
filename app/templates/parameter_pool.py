"""
Parameter Pool Generator

Generates realistic parameter values using LLM based on API context.
This is the PHASE 1 of the 2-phase approach:
- Phase 1: LLM generates pool of realistic values (this module)
- Phase 2: Template engine uses pool to generate queries (generator.py)
"""

from typing import Any
import re
import ast
import json
from loguru import logger

# IMPORTANT: Import settings BEFORE pydantic_ai to set OLLAMA_BASE_URL
from app.config import settings as _settings

from pydantic_ai import Agent


class ParameterPoolGenerator:
    """
    Generates realistic parameter value pools using LLM.

    Analyzes the OpenAPI spec context (API title, description, endpoints)
    and generates contextually appropriate values for each parameter.

    Example:
        For a "Pet Store API" with parameter "name":
        - Generated values: ["Max", "Buddy", "Luna", "Charlie", "Bella"]

        For an "E-commerce API" with parameter "category":
        - Generated values: ["electronics", "clothing", "books", "home"]
    """

    def __init__(self, model_name: str | None = None):
        """
        Initialize the parameter pool generator.

        Args:
            model_name: LLM model to use (default: from settings)
        """
        from app.config import settings

        self.model_name = model_name or settings.GENERATOR_MODEL

        self.agent = Agent(
            self.model_name,
            system_prompt=(
                "You are an expert Python programmer generating realistic test data.\n"
                "Generate Python variable assignments with lists of realistic values.\n\n"
                "Rules:\n"
                "- Generate 5-10 diverse values per parameter\n"
                "- Values must be realistic and contextually appropriate to the API domain\n"
                "- For names: use real-sounding names (avoid generic 'user1', 'test')\n"
                "- For IDs: use realistic formats with prefixes (e.g., 'usr_abc123', 'ord_456def')\n"
                "- For categories/statuses: use domain-specific terms\n"
                "- For emails: use realistic domains and usernames\n"
                "- Avoid placeholder values like 'foo', 'bar', 'baz', 'xxx'\n\n"
                "Output ONLY Python code with variable assignments, nothing else.\n"
                "Example for a Pet Store API:\n"
                'name = ["Max", "Buddy", "Luna", "Charlie", "Bella"]\n'
                'status = ["available", "pending", "sold"]\n'
                'email = ["john.doe@petshop.com", "sarah.smith@gmail.com"]\n'
            ),
            retries=1  # We have our own retry loop now
        )

    async def generate(self, spec: dict[str, Any]) -> dict[str, list[Any]]:
        """
        Generate parameter value pool from OpenAPI spec.

        Args:
            spec: OpenAPI specification dictionary

        Returns:
            Dictionary mapping parameter names to lists of realistic values

        Raises:
            RuntimeError: If LLM service is not available
        """
        # Extract API context
        api_info = spec.get("info", {})
        api_title = api_info.get("title", "API")
        api_description = api_info.get("description", "")
        paths = spec.get("paths", {})  # For domain analysis

        # Extract all unique parameters across all endpoints
        params = self._extract_all_parameters(spec)

        if not params:
            logger.warning("No parameters found in OpenAPI spec")
            return {}

        # Chunk parameters to avoid LLM context limits
        chunk_size = 20
        all_pool = {}
        
        chunks = [params[i:i + chunk_size] for i in range(0, len(params), chunk_size)]
        logger.info(f"🧠 Processing {len(params)} parameters in {len(chunks)} chunks with {self.model_name}...")

        from tqdm import tqdm
        for i, chunk in enumerate(chunks, 1):
            # Build prompt for this chunk (with domain context)
            prompt = self._build_prompt(api_title, api_description, chunk, paths=paths)
            
            # Retry loop for this chunk
            max_retries = 3
            chunk_success = False
            
            for attempt in range(1, max_retries + 1):
                try:
                    logger.debug(f"Processing chunk {i}/{len(chunks)} (attempt {attempt})...")
                    result = await self.agent.run(prompt)
                    python_code = result.output

                    # Parse output
                    chunk_pool = self._parse_python_lists(python_code)

                    if chunk_pool and len(chunk_pool) > 0:
                        all_pool.update(chunk_pool)
                        chunk_success = True
                        break # Success, move to next chunk
                    else:
                        logger.warning(f"⚠️  Chunk {i} returned empty pool on attempt {attempt}")
                        logger.debug(f"🔍 Raw LLM Output (First 500 chars):\n{python_code[:500]}...")
                        if attempt < max_retries:
                            continue
                
                except Exception as e:
                    logger.warning(f"⚠️  Chunk {i} attempt {attempt} failed: {e}")
                    if attempt < max_retries:
                        continue

            if not chunk_success:
                logger.error(f"❌ Failed to generate values for chunk {i}/{len(chunks)} after {max_retries} attempts")
                # to get at least a partial pool
        
        # REFLEXION PASS: Check for missing parameters and retry them
        generated_keys = set(all_pool.keys())
        missing_params = [p for p in params if p.get("name") not in generated_keys]
        
        if missing_params:
            logger.warning(f"⚠️  Missing {len(missing_params)} parameters (e.g., {[p.get('name') for p in missing_params[:3]]}...). Attempting reflexion pass...")
            try:
                # Build prompt for missing items (with domain context)
                prompt = self._build_prompt(api_title, api_description, missing_params, paths=paths)
                prompt += "\n\nIMPORTANT: You missed these parameters previously. Please ensure you generate values for them now."
                
                logger.debug("🧠 Running reflexion pass...")
                result = await self.agent.run(prompt)
                
                # Parse output
                reflexion_pool = self._parse_python_lists(result.output)
                if reflexion_pool:
                     all_pool.update(reflexion_pool)
                     logger.success(f"✅ Reflexion recovered {len(reflexion_pool)} parameters")
            except Exception as e:
                logger.warning(f"Reflexion pass failed: {e}")
        
        if not all_pool:
             logger.error("❌ Failed to generate any parameter values")
             raise RuntimeError(f"LLM returned empty pool after processing {len(chunks)} chunks.")

        logger.success(f"✅ Generated pool for {len(all_pool)}/{len(params)} parameters")
        return all_pool

    def _extract_all_parameters(self, spec: dict[str, Any]) -> list[dict]:
        """Extract all unique parameters from OpenAPI spec."""
        from app.extractors.openapi_extractor import OpenAPIExtractor

        operations = OpenAPIExtractor.get_operations(spec)

        # Collect unique parameters by name
        params_by_name = {}

        for op in operations:
            for param in op.get("parameters", []):
                param_name = param.get("name")
                if param_name and param_name not in params_by_name:
                    params_by_name[param_name] = param

        return list(params_by_name.values())

    def _build_prompt(
        self,
        api_title: str,
        api_description: str,
        params: list[dict],
        paths: dict = None
    ) -> str:
        """Build prompt for LLM to generate parameter values with domain context."""
        from app.templates.domain_analyzer import APIDomainAnalyzer

        # Analyze API domain for context-specific hints
        domain_context = APIDomainAnalyzer.analyze(api_title, api_description, paths)

        # Format parameters with domain-specific hints
        param_descriptions = []
        for param in params:
            name = param.get("name", "unknown")
            schema = param.get("schema", {})
            param_type = schema.get("type", "string")
            description = param.get("description", "")
            enum = schema.get("enum", [])

            param_info = f"- {name} ({param_type})"
            if description:
                param_info += f": {description}"
            if enum:
                param_info += f" [enum: {enum}]"

            # Add domain-specific hint if available
            hint = APIDomainAnalyzer.get_parameter_hint(domain_context["domain"], name)
            if hint:
                param_info += f"\n  💡 Hint: {hint}"

            param_descriptions.append(param_info)

        prompt = f"""API Context:
Title: {api_title}
Description: {api_description}
Detected Domain: {domain_context['domain']} - {domain_context['description']}

Parameters to generate values for:
{chr(10).join(param_descriptions)}

{domain_context['examples']}

{domain_context['generation_rules']}

Generate 5-10 realistic, diverse values for EACH parameter above.
Output format: JSON object with parameter names as keys and arrays of values.
"""

        return prompt

    def _clean_value_pipeline(self, raw_value: Any) -> str | None:
        """
        Clean a single value through a multi-phase pipeline.

        Pipeline phases:
        1. NORMALIZE: Convert to string, handle None
        2. STRIP_WHITESPACE: Remove leading/trailing whitespace
        3. STRIP_OUTER_ARTIFACTS: Remove outer quotes/parentheses/brackets
        4. STRIP_INNER_QUOTES: Remove any remaining quotes inside
        5. VALIDATE: Check if value is valid
        6. FINALIZE: Return clean value

        Args:
            raw_value: Raw value from parsing (any type)

        Returns:
            Clean string value, or None if invalid
        """
        # Phase 1: NORMALIZE - Convert to string
        if raw_value is None:
            return None
        value = str(raw_value)

        # Phase 2: STRIP_WHITESPACE - Remove leading/trailing whitespace
        value = value.strip()
        if not value:
            return None

        # Phase 3: STRIP_OUTER_ARTIFACTS - Remove outer delimiters iteratively
        # Keep removing from both ends until stable
        chars_to_strip = '"\'()[]'
        prev_len = len(value)
        max_iterations = 10  # Prevent infinite loop
        for _ in range(max_iterations):
            value = value.strip(chars_to_strip).strip()
            if len(value) == prev_len or not value:
                break
            prev_len = len(value)

        # Phase 4: STRIP_INNER_QUOTES - Remove ALL remaining quotes
        # This handles cases like: tag1", "tag2 -> tag1, tag2
        value = value.replace('"', '').replace("'", '')
        value = value.strip()

        # Phase 5: VALIDATE - Check if value is meaningful
        if not value:
            return None

        # Filter common placeholder/invalid values
        invalid_values = {
            'None', 'null', 'undefined', ',',
            '{}', '[]', '()',  # Empty containers
            '{x}', '{y}', '{z}',  # Common placeholders
            'x', 'y', 'z',  # Single letter placeholders
            '...', '???',  # Ellipsis/unknown markers
        }
        if value in invalid_values:
            return None

        # Filter very short values (< 2 chars) unless they're numbers
        if len(value) < 2 and not value.isdigit():
            return None

        # Filter placeholder patterns like {a}, {foo}, etc.
        # But allow valid JSON-like metadata: {size: medium}, {breed: lab}
        if value.startswith('{') and value.endswith('}'):
            content = value[1:-1].strip()
            # If content is just a single letter or empty, it's a placeholder
            if len(content) <= 1 or content in ('x', 'y', 'z', '...'):
                return None
            # Allow if it looks like key:value or key=value
            if ':' not in content and '=' not in content and ',' not in content:
                # Single word in braces, likely placeholder
                if ' ' not in content:
                    return None

        # Phase 6: FINALIZE - Return clean value
        return value

    def _extract_list_content(self, list_expr: str) -> str:
        """
        Extract content between outermost square brackets.

        Phase 1 of list parsing pipeline.

        Args:
            list_expr: String like "[content]" or "var = [content]"

        Returns:
            Content between brackets (without brackets)
        """
        # Find first [ and last ]
        start = list_expr.find('[')
        end = list_expr.rfind(']')

        if start == -1 or end == -1 or start >= end:
            return list_expr

        return list_expr[start + 1:end]

    def _smart_split_by_comma(self, content: str) -> list[str]:
        """
        Split by comma, respecting nested structures.

        Phase 2 of list parsing pipeline.
        Handles cases like: 'a, "b,c", d' -> ['a', '"b,c"', 'd']

        Args:
            content: String to split

        Returns:
            List of tokens
        """
        tokens = []
        current = []
        depth = 0
        in_quotes = False
        quote_char = None

        for char in content:
            if char in ('"', "'") and (not in_quotes or char == quote_char):
                in_quotes = not in_quotes
                quote_char = char if in_quotes else None
                current.append(char)
            elif char in ('[', '(') and not in_quotes:
                depth += 1
                current.append(char)
            elif char in (']', ')') and not in_quotes:
                depth -= 1
                current.append(char)
            elif char == ',' and depth == 0 and not in_quotes:
                # Split point
                token = ''.join(current).strip()
                if token:
                    tokens.append(token)
                current = []
            else:
                current.append(char)

        # Add last token
        token = ''.join(current).strip()
        if token:
            tokens.append(token)

        return tokens

    def _parse_python_lists(self, python_code: str) -> dict[str, list[str]]:
        """
        Parse Python variable assignments or JSON from LLM output.

        Supports both formats:
        1. Python: name = ["Max", "Buddy", "Luna"]
        2. JSON: {"name": ["Max", "Buddy", "Luna"]}

        Args:
            python_code: Python code or JSON string from LLM

        Returns:
            Dictionary mapping parameter names to lists of values
        """
        pool = {}

        # Try 1: Parse as JSON first (many LLMs prefer JSON output)
        try:
            json_data = json.loads(python_code.strip())
            if isinstance(json_data, dict):
                # Process each key-value pair using pipeline
                for var_name, values in json_data.items():
                    if values is None:
                        continue

                    # Ensure values is a list
                    if not isinstance(values, list):
                        values = [values]

                    # Clean using pipeline
                    clean_values = []
                    for item in values:
                        if isinstance(item, (list, tuple)):
                            # Flatten nested structures
                            for sub_item in item:
                                clean_value = self._clean_value_pipeline(sub_item)
                                if clean_value:
                                    clean_values.append(clean_value)
                        else:
                            clean_value = self._clean_value_pipeline(item)
                            if clean_value:
                                clean_values.append(clean_value)

                    # Remove duplicates while preserving order
                    clean_values = list(dict.fromkeys(clean_values))

                    if clean_values:
                        pool[var_name] = clean_values
                        logger.debug(f"Parsed {var_name} (JSON): {clean_values[:3]}...")

                return pool
        except (json.JSONDecodeError, TypeError):
            # Not JSON, try Python parsing
            pass

        # Try 2: Extract JSON-like key-value pairs (e.g. "key": [...])
        # This handles malformed JSON where strict parsing fails
        json_pattern = r'"(\w+)"\s*:\s*(\[.*?\])'
        matches = re.findall(json_pattern, python_code, re.MULTILINE | re.DOTALL)
        for var_name, list_expr in matches:
             try:
                # Strategy A: Try ast.literal_eval first
                parsed_list = ast.literal_eval(list_expr)
                if not isinstance(parsed_list, list): parsed_list = [parsed_list]
                
                # ... (use existing pipeline logic - refactoring to helper would be better but keeping inline for now)
                values = []
                for item in parsed_list:
                    if isinstance(item, (list, tuple)):
                        for sub_item in item:
                            clean_value = self._clean_value_pipeline(sub_item)
                            if clean_value: values.append(clean_value)
                    else:
                        clean_value = self._clean_value_pipeline(item)
                        if clean_value: values.append(clean_value)
                
                values = list(dict.fromkeys(values))
                if values:
                    pool[var_name] = values
                    logger.debug(f"Parsed {var_name} (JSON/Regex): {values[:3]}...")
             except:
                 pass

        # Try 3: Parse as Python variable assignments using SEQUENTIAL PIPELINE
        # Regex to match: variable_name = [list, of, values]
        pattern = r'(\w+)\s*=\s*(\[.*?\])'
        matches = re.findall(pattern, python_code, re.MULTILINE | re.DOTALL)

        for var_name, list_expr in matches:
            try:
                # Strategy A: Try ast.literal_eval first (safest)
                parsed_list = ast.literal_eval(list_expr)

                # Ensure we have a list
                if not isinstance(parsed_list, list):
                    parsed_list = [parsed_list]

                # Clean using pipeline
                values = []
                for item in parsed_list:
                    if isinstance(item, (list, tuple)):
                        # Flatten nested structures
                        for sub_item in item:
                            clean_value = self._clean_value_pipeline(sub_item)
                            if clean_value:
                                values.append(clean_value)
                    else:
                        clean_value = self._clean_value_pipeline(item)
                        if clean_value:
                            values.append(clean_value)

                # Remove duplicates while preserving order
                values = list(dict.fromkeys(values))

                if values:
                    pool[var_name] = values
                    logger.debug(f"Parsed {var_name} (Python/ast): {values[:3]}...")

            except (ValueError, SyntaxError) as e:
                # Strategy B: SEQUENTIAL PIPELINE FALLBACK
                logger.debug(f"ast.literal_eval failed for {var_name}: {e}. Using pipeline.")

                # Phase 1: Extract content between brackets
                content = self._extract_list_content(list_expr)

                # Phase 2: Smart split by comma (respects quotes/nesting)
                tokens = self._smart_split_by_comma(content)

                # Phase 3-5: Clean each token using pipeline
                values = []
                for token in tokens:
                    clean_value = self._clean_value_pipeline(token)
                    if clean_value:
                        values.append(clean_value)

                # Remove duplicates while preserving order
                values = list(dict.fromkeys(values))

                if values:
                    pool[var_name] = values
                    logger.debug(f"Parsed {var_name} (Python/pipeline): {values[:3]}...")

        return pool


def generate_smart_fallback_values(param: dict) -> list[Any]:
    """
    Generate intelligent fallback values when LLM is not available.

    This is a FALLBACK ONLY - not used in normal operation.
    Uses OpenAPI spec metadata (example, default, enum) or type-specific smart values.
    """
    schema = param.get("schema", {})
    param_type = schema.get("type", "string")
    param_name = param.get("name", "value")

    # Priority 1: Use enum values if available
    if "enum" in schema:
        return schema["enum"][:10]  # Max 10 values

    # Priority 2: Use example if available
    if "example" in schema:
        return [schema["example"]]

    # Priority 3: Use default if available
    if "default" in schema:
        return [schema["default"]]

    # Priority 4: Type-specific intelligent defaults
    if param_type == "string":
        # Guess based on parameter name
        name_lower = param_name.lower()

        if "email" in name_lower:
            return ["user@example.com", "admin@test.org", "contact@demo.io"]
        elif "name" in name_lower or "user" in name_lower:
            return ["Alice", "Bob", "Charlie", "Diana", "Eve"]
        elif "status" in name_lower:
            return ["active", "pending", "completed", "cancelled"]
        elif "category" in name_lower or "type" in name_lower:
            return ["alpha", "beta", "gamma", "delta"]
        elif "id" in name_lower:
            return ["abc123", "def456", "ghi789"]
        else:
            return ["value1", "value2", "value3"]

    elif param_type == "integer":
        if "id" in param_name.lower():
            return [101, 202, 303, 404, 505]
        else:
            return [1, 10, 100, 1000]

    elif param_type == "number":
        return [1.0, 10.5, 100.25, 999.99]

    elif param_type == "boolean":
        return [True, False]

    elif param_type == "array":
        return [["item1", "item2"], ["item3"]]

    else:
        return ["value1", "value2", "value3"]
