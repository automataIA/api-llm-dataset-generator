"""
Robust LLM Output Parser

Handles common LLM output formatting issues:
- Markdown code fences (```json, ```, etc.)
- Unterminated strings
- Invalid control characters
- Trailing commas
- Comments in JSON
- Mixed quotes
- Incomplete output

Based on best practices from:
- https://medium.com/@lilianli1922/leveraging-llms-for-automated-correction-of-malformed-json-e3c1f8b789a6
- https://dev.to/lovestaco/how-i-repaired-hallucinated-jsons-from-llms-while-building-liveapi-8d3
- https://docs.python.org/3/library/json.html
"""

import ast
import json
import re
from typing import Any, Optional
from loguru import logger


class LLMOutputParser:
    """
    Robust parser for LLM-generated JSON output with multiple fallback strategies.

    Parsing Strategy (in order):
    1. Extract JSON from markdown/code fences
    2. Remove comments and clean whitespace
    3. Try json.loads() with strict=False
    4. Try ast.literal_eval()
    5. Apply common JSON repairs (trailing commas, quotes)
    6. Try regex-based extraction of valid JSON
    """

    @staticmethod
    def clean_output(raw_output: str) -> str:
        """
        Clean LLM output by removing common wrapper text and formatting.

        Args:
            raw_output: Raw LLM output string

        Returns:
            Cleaned string with JSON-like content
        """
        if not raw_output:
            return raw_output

        content = raw_output.strip()

        # Step 1: Remove markdown code fences
        # Patterns: ```json\n...\n```, ```\n...\n```, ~~~json\n...\n~~~
        fence_patterns = [
            r'```(?:json|python|javascript|js)?\s*\n(.*?)\n```',  # ```json ... ```
            r'~~~(?:json|python|javascript|js)?\s*\n(.*?)\n~~~',  # ~~~json ... ~~~
            r'`([^`]+)`',  # Single backticks (for inline)
        ]

        for pattern in fence_patterns:
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                content = match.group(1).strip()
                break

        # Step 2: Remove common prefixes/suffixes from conversational LLM output
        conversational_patterns = [
            r'^(?:Here\'s?|Here is|This is|The).*?[:\n]\s*',  # "Here is the JSON:"
            r'^(?:Output|Result|Response)[:\s]+',  # "Output: "
            r'(?:That\'s|That is) (?:it|all|the (?:result|answer)).*$',  # "That's it!"
            r'Let me know.*$',  # "Let me know if..."
        ]

        for pattern in conversational_patterns:
            content = re.sub(pattern, '', content, flags=re.IGNORECASE | re.MULTILINE)

        # Step 3: Remove line comments (// and #)
        # But preserve them if they're inside strings (rough heuristic)
        lines = content.split('\n')
        cleaned_lines = []
        for line in lines:
            # Remove // comments (not inside strings)
            if '//' in line and line.count('"') % 2 == 0:
                line = re.sub(r'//.*$', '', line)
            # Remove # comments (not inside strings)
            if '#' in line and line.count('"') % 2 == 0 and not line.strip().startswith('#'):
                line = re.sub(r'#.*$', '', line)
            cleaned_lines.append(line)
        content = '\n'.join(cleaned_lines)

        # Step 4: Remove block comments /* ... */
        content = re.sub(r'/\*.*?\*/', '', content, flags=re.DOTALL)

        # Step 5: Normalize whitespace
        content = content.strip()

        return content

    @staticmethod
    def repair_json(content: str) -> str:
        """
        Apply common JSON repair strategies.

        Args:
            content: JSON-like string with potential errors

        Returns:
            Repaired JSON string
        """
        if not content:
            return content

        repaired = content

        # 1. Fix trailing commas before closing brackets
        repaired = re.sub(r',(\s*[}\]])', r'\1', repaired)

        # 2. Fix missing commas between array/object elements (heuristic)
        # Example: ["a" "b"] -> ["a", "b"]
        repaired = re.sub(r'"\s+"', '", "', repaired)
        repaired = re.sub(r'}\s+{', '}, {', repaired)
        repaired = re.sub(r'\]\s+\[', '], [', repaired)

        # 3. Fix missing commas after closing quotes (when newline follows)
        # Example: "text1"\n  "text2" -> "text1",\n  "text2"
        repaired = re.sub(r'"\s*\n\s+"', '",\n  "', repaired)

        # 4. Fix unterminated strings (IMPROVED)
        # Strategy: Find lines with odd number of quotes and try to fix them
        lines = repaired.split('\n')
        fixed_lines = []
        for i, line in enumerate(lines):
            stripped = line.strip()

            # Count quotes in this line
            quote_count = line.count('"')

            if quote_count % 2 != 0:
                # Odd number of quotes - likely unterminated string

                # Check if this is the last meaningful line
                is_last_line = i == len(lines) - 1 or all(
                    l.strip() in ['', ']', '}'] for l in lines[i+1:]
                )

                # Try to close the string intelligently
                if stripped.endswith(','):
                    # Line ends with comma but no closing quote
                    # Example: "text,  -> "text",
                    line = line.rstrip(',') + '",'
                elif is_last_line:
                    # Last line without closing quote
                    # Example: "text  -> "text"
                    line = line + '"'
                elif not stripped.endswith('"'):
                    # Middle line without closing quote
                    # Example: "text  -> "text",
                    # Check if next line starts with a quote (indicating it should end here)
                    next_line = lines[i+1].strip() if i+1 < len(lines) else ''
                    if next_line.startswith('"'):
                        line = line + '",'
                    else:
                        line = line + '"'

            fixed_lines.append(line)

        repaired = '\n'.join(fixed_lines)

        # 5. Fix unescaped quotes inside strings (rough heuristic)
        # Example: "Customer's card" should be "Customer\'s card"
        # Only try this if we still have issues
        if repaired.count('"') % 2 != 0:
            lines = repaired.split('\n')
            fixed_lines = []
            for line in lines:
                # Look for pattern: "text's more text" where 's breaks it
                if line.count('"') % 2 != 0 and "'" in line:
                    # Try to escape the problematic apostrophe
                    line = re.sub(r"([^\\])'s\s", r"\1\\'s ", line)
                fixed_lines.append(line)
            repaired = '\n'.join(fixed_lines)

        # 6. Close any unclosed brackets
        # Count opening and closing brackets
        open_brackets = repaired.count('[')
        close_brackets = repaired.count(']')
        open_braces = repaired.count('{')
        close_braces = repaired.count('}')

        # Add missing closing brackets at the end
        if open_brackets > close_brackets:
            repaired = repaired.rstrip() + '\n]' * (open_brackets - close_brackets)
        if open_braces > close_braces:
            repaired = repaired.rstrip() + '\n}' * (open_braces - close_braces)

        # 7. Handle control characters (replace with escaped versions)
        # Control chars: \x00-\x1f
        for i in range(0x00, 0x20):
            char = chr(i)
            if char in ['\n', '\r', '\t']:
                # These are typically okay in JSON if escaped
                continue
            if char in repaired:
                # Replace with escaped unicode
                repaired = repaired.replace(char, f'\\u{i:04x}')

        return repaired

    @staticmethod
    def extract_json_object(content: str) -> Optional[str]:
        """
        Extract the first valid JSON object or array from content.

        Uses regex to find JSON-like structures.

        Args:
            content: String potentially containing JSON

        Returns:
            Extracted JSON string or None
        """
        if not content:
            return None

        # Strategy: Find matching brackets for objects {} and arrays []
        # Start from first { or [, track depth, return when depth reaches 0

        for start_char, end_char in [('{', '}'), ('[', ']')]:
            start_idx = content.find(start_char)
            if start_idx == -1:
                continue

            depth = 0
            in_string = False
            escape_next = False

            for i in range(start_idx, len(content)):
                char = content[i]

                # Handle string state
                if escape_next:
                    escape_next = False
                    continue

                if char == '\\':
                    escape_next = True
                    continue

                if char == '"':
                    in_string = not in_string
                    continue

                # Only count brackets outside strings
                if not in_string:
                    if char == start_char:
                        depth += 1
                    elif char == end_char:
                        depth -= 1
                        if depth == 0:
                            # Found matching closing bracket
                            return content[start_idx:i+1]

        return None

    @classmethod
    def parse(cls, raw_output: str) -> Optional[Any]:
        """
        Parse LLM output with multiple fallback strategies.

        Args:
            raw_output: Raw LLM output string

        Returns:
            Parsed Python object (list, dict, etc.) or None if parsing failed
        """
        if not raw_output or not raw_output.strip():
            logger.warning("Empty LLM output received")
            return None

        # Track all errors for debugging
        errors = []

        # STEP 1: Clean the output
        cleaned = cls.clean_output(raw_output)
        if not cleaned:
            logger.warning("Output cleaning resulted in empty string")
            return None

        # STEP 2: Try direct JSON parsing with lenient mode
        try:
            # strict=False allows control characters in strings
            result = json.loads(cleaned, strict=False)
            # logger.debug("✓ Parsed with json.loads(strict=False)")
            return result
        except json.JSONDecodeError as e:
            errors.append(f"json.loads: {e}")

        # STEP 2.5: Try fast-json-repair (high-performance repair)
        try:
            from fast_json_repair import repair_json
            repaired = repair_json(cleaned)
            result = json.loads(repaired, strict=False)
            logger.debug("✓ Parsed with fast-json-repair")
            return result
        except ImportError:
            # fast-json-repair not available, skip
            pass
        except Exception as e:
            errors.append(f"fast-json-repair: {e}")

        # STEP 3: Try ast.literal_eval (more forgiving for Python-like syntax)
        try:
            result = ast.literal_eval(cleaned)
            if isinstance(result, (list, dict, str, int, float, bool, type(None))):
                # logger.debug("✓ Parsed with ast.literal_eval")
                return result
        except (ValueError, SyntaxError) as e:
            errors.append(f"ast.literal_eval: {e}")

        # STEP 4: Apply repairs and try again
        repaired = cls.repair_json(cleaned)
        if repaired != cleaned:
            try:
                result = json.loads(repaired, strict=False)
                # logger.debug("✓ Parsed after JSON repair")
                return result
            except json.JSONDecodeError as e:
                errors.append(f"repaired json.loads: {e}")

            try:
                result = ast.literal_eval(repaired)
                if isinstance(result, (list, dict, str, int, float, bool, type(None))):
                    # logger.debug("✓ Parsed repaired content with ast.literal_eval")
                    return result
            except (ValueError, SyntaxError) as e:
                errors.append(f"repaired ast.literal_eval: {e}")

        # STEP 5: Try to extract JSON object from content
        extracted = cls.extract_json_object(cleaned)
        if extracted:
            try:
                result = json.loads(extracted, strict=False)
                # logger.debug("✓ Parsed extracted JSON object")
                return result
            except json.JSONDecodeError as e:
                errors.append(f"extracted json.loads: {e}")

            # Try repair on extracted content
            extracted_repaired = cls.repair_json(extracted)
            if extracted_repaired != extracted:
                try:
                    result = json.loads(extracted_repaired, strict=False)
                    # logger.debug("✓ Parsed extracted+repaired JSON")
                    return result
                except json.JSONDecodeError as e:
                    errors.append(f"extracted+repaired json.loads: {e}")

        # STEP 6: All strategies failed
        logger.error(f"All parsing strategies failed. Errors: {' | '.join(errors)}")
        # logger.debug(f"Cleaned content preview (first 500 chars): {cleaned[:500]}")
        return None

    @classmethod
    def parse_list(cls, raw_output: str) -> Optional[list]:
        """
        Parse LLM output expecting a list.

        Args:
            raw_output: Raw LLM output string

        Returns:
            Parsed list or None if parsing failed or result is not a list
        """
        result = cls.parse(raw_output)

        if result is None:
            return None

        if isinstance(result, list):
            return result

        # If result is a dict with a single key that contains a list, unwrap it
        # Example: {"templates": [...]} -> [...]
        if isinstance(result, dict):
            if len(result) == 1:
                value = next(iter(result.values()))
                if isinstance(value, list):
                    logger.debug("Unwrapped list from dict wrapper")
                    return value

        # Case: LLM returned a single string instead of a list (common with n=1)
        if isinstance(result, str):
            logger.debug("Wrapped single string into list")
            return [result]

        logger.warning(f"Expected list but got {type(result).__name__}")
        return None


def test_parser():
    """Test the parser with various malformed inputs."""
    test_cases = [
        # Case 1: Markdown fence
        ('```json\n["test1", "test2"]\n```', ["test1", "test2"]),

        # Case 2: Trailing comma
        ('["test1", "test2",]', ["test1", "test2"]),

        # Case 3: Comments
        ('[\n  "test1",  // first item\n  "test2"   # second\n]', ["test1", "test2"]),

        # Case 4: Conversational wrapper
        ('Here is the JSON:\n["test1", "test2"]\nThat\'s it!', ["test1", "test2"]),

        # Case 5: Unterminated string (hard to fix, but we try)
        # This one might fail, but parser should handle gracefully
        ('["test1", "test2', None),

        # Case 6: Mixed content
        ('Some text before ```json\n{"key": "value"}\n``` and after', {"key": "value"}),
    ]

    logger.info("Testing LLMOutputParser:")
    logger.info("=" * 60)

    for i, (input_str, expected) in enumerate(test_cases, 1):
        result = LLMOutputParser.parse(input_str)
        success = result == expected
        status = "✓" if success else "✗"
        logger.info(f"{status} Test {i}: {input_str[:50]}...")
        if not success:
            logger.error(f"  Expected: {expected}")
            logger.error(f"  Got: {result}")
        logger.info("")


if __name__ == "__main__":
    test_parser()
