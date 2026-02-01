"""
Template Loader

Loads and validates output templates from YAML/JSON files.
Provides built-in templates and supports custom user templates.
"""

import json
from pathlib import Path
from typing import Any

import yaml
from loguru import logger
from pydantic import ValidationError

from app.templates.output_schemas import OutputTemplate


class TemplateLoader:
    """
    Loads output templates from YAML/JSON files with Pydantic validation.
    """

    def __init__(self, templates_dir: str | Path | None = None):
        """
        Initialize template loader.

        Args:
            templates_dir: Directory containing template files.
                          Defaults to 'templates/' in project root.
        """
        if templates_dir is None:
            # Default to templates/ directory in project root
            project_root = Path(__file__).parent.parent.parent
            templates_dir = project_root / "templates"

        self.templates_dir = Path(templates_dir)
        logger.debug(f"TemplateLoader initialized with directory: {self.templates_dir}")

        # Cache for loaded templates
        self._cache: dict[str, OutputTemplate] = {}

    def load_template(self, template_name_or_path: str) -> OutputTemplate:
        """
        Load and validate a template from file.

        Args:
            template_name_or_path: Either a template name (e.g., 'functiongemma')
                                  or a full path to a template file.

        Returns:
            Validated OutputTemplate instance

        Raises:
            FileNotFoundError: If template file doesn't exist
            ValidationError: If template doesn't match schema
            ValueError: If template format is invalid

        Examples:
            >>> loader = TemplateLoader()
            >>> template = loader.load_template('functiongemma')
            >>> template = loader.load_template('/path/to/custom.yaml')
        """
        # Check cache first
        if template_name_or_path in self._cache:
            logger.debug(f"Using cached template: {template_name_or_path}")
            return self._cache[template_name_or_path]

        # Resolve template path
        template_path = self._resolve_template_path(template_name_or_path)

        if not template_path.exists():
            raise FileNotFoundError(
                f"Template not found: {template_path}\n"
                f"Available templates: {self.list_available_templates()}"
            )

        # Load file content
        logger.info(f"Loading template from: {template_path}")
        template_data = self._load_file(template_path)

        # Validate with Pydantic
        try:
            template = OutputTemplate(**template_data)
            logger.success(f"✅ Template '{template.name}' loaded and validated")

            # Cache it
            self._cache[template_name_or_path] = template

            return template

        except ValidationError as e:
            logger.error(f"❌ Template validation failed: {template_path}")
            logger.error(f"Errors:\n{e}")
            raise

    def _resolve_template_path(self, template_name_or_path: str) -> Path:
        """
        Resolve template name to full path.

        Args:
            template_name_or_path: Template name or path

        Returns:
            Full path to template file
        """
        path = Path(template_name_or_path)

        # If it's an absolute path or relative path with extension, use as-is
        if path.is_absolute() or path.suffix in ('.yaml', '.yml', '.json'):
            return path

        # Otherwise, look in templates directory
        # Try .yaml first, then .yml, then .json
        for ext in ['.yaml', '.yml', '.json']:
            candidate = self.templates_dir / f"{template_name_or_path}{ext}"
            if candidate.exists():
                return candidate

        # If not found, return the .yaml path (will trigger FileNotFoundError later)
        return self.templates_dir / f"{template_name_or_path}.yaml"

    def _load_file(self, path: Path) -> dict[str, Any]:
        """
        Load YAML or JSON file.

        Args:
            path: Path to file

        Returns:
            Parsed file content as dict

        Raises:
            ValueError: If file format is not supported
        """
        suffix = path.suffix.lower()

        try:
            with open(path, 'r', encoding='utf-8') as f:
                if suffix in ('.yaml', '.yml'):
                    return yaml.safe_load(f)
                elif suffix == '.json':
                    return json.load(f)
                else:
                    raise ValueError(f"Unsupported template format: {suffix}")

        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in {path}: {e}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in {path}: {e}")

    def list_available_templates(self) -> list[str]:
        """
        List all available template names in the templates directory.

        Returns:
            List of template names (without extensions)
        """
        if not self.templates_dir.exists():
            return []

        templates = set()
        for ext in ['.yaml', '.yml', '.json']:
            for file in self.templates_dir.glob(f"*{ext}"):
                templates.add(file.stem)

        return sorted(templates)

    def get_builtin_templates(self) -> dict[str, str]:
        """
        Get built-in template names and descriptions.

        Returns:
            Dict mapping template name to description
        """
        builtins = {
            'functiongemma': 'Google FunctionGemma fine-tuning format',
            'simple': 'Simple flat format (user_content, tool_name, tool_arguments)',
            'custom_example': 'Example custom format template'
        }

        # Only return ones that actually exist
        available = self.list_available_templates()
        return {k: v for k, v in builtins.items() if k in available}

    def validate_template_string(self, yaml_or_json_str: str) -> OutputTemplate:
        """
        Validate a template from a YAML/JSON string (for testing/CLI).

        Args:
            yaml_or_json_str: Template as YAML or JSON string

        Returns:
            Validated OutputTemplate

        Raises:
            ValidationError: If template is invalid
        """
        # Try JSON first
        try:
            data = json.loads(yaml_or_json_str)
        except json.JSONDecodeError:
            # Try YAML
            try:
                data = yaml.safe_load(yaml_or_json_str)
            except yaml.YAMLError as e:
                raise ValueError(f"Invalid YAML/JSON: {e}")

        return OutputTemplate(**data)


# Convenience function for quick loading
def load_template(template_name_or_path: str) -> OutputTemplate:
    """
    Quick function to load a template.

    Args:
        template_name_or_path: Template name or path

    Returns:
        Validated OutputTemplate

    Example:
        >>> from app.templates.template_loader import load_template
        >>> template = load_template('functiongemma')
    """
    loader = TemplateLoader()
    return loader.load_template(template_name_or_path)
