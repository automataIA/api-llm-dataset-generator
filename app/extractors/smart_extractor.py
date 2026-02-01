"""
Smart API Schema Extractor with Fallback

Workflow:
1. Try automatic discovery (HATEOAS crawling)
2. If fails: Request OpenAPI/Swagger schema from user
3. Proceed with dataset generation
"""

import asyncio
import json
from pathlib import Path
from typing import Optional

from loguru import logger

from .api_crawler import HATEOASCrawler, extract_api_schema


class SmartExtractor:
    """
    Smart API schema extractor with automatic fallback.

    Tries multiple discovery methods before requesting user input.
    """

    def __init__(self, base_url: str, max_discovery_time: float = 30.0):
        """
        Initialize the smart extractor.

        Args:
            base_url: Base URL of the API
            max_discovery_time: Max time to spend on automatic discovery
        """
        self.base_url = base_url
        self.max_discovery_time = max_discovery_time

    async def extract_with_fallback(
        self,
        openapi_path: Optional[Path | str] = None,
        force_manual: bool = False,
    ) -> dict:
        """
        Extract API schema with intelligent fallback.

        Args:
            openapi_path: Optional path to existing OpenAPI schema
            force_manual: Skip auto-discovery and request schema immediately

        Returns:
            OpenAPI specification dictionary
        """
        # Phase 1: Check if schema already provided
        if openapi_path:
            logger.info(f"📄 Using provided schema: {openapi_path}")
            return self._load_schema(openapi_path)

        # Phase 2: Skip auto-discovery if requested
        if force_manual:
            logger.info("⏭️  Manual mode: requesting OpenAPI schema")
            return await self._request_schema_from_user()

        # Phase 3: Try automatic discovery
        logger.info(f"🔍 Attempting automatic discovery of {self.base_url}")

        try:
            # Try HATEOAS crawling
            spec = await asyncio.wait_for(
                self._try_automatic_discovery(),
                timeout=self.max_discovery_time,
            )

            if spec and len(spec.get("paths", {})) > 0:
                logger.success(f"✅ Automatic discovery successful!")
                logger.info(f"📊 Found {len(spec['paths'])} endpoints")
                return spec

        except asyncio.TimeoutError:
            logger.warning("⏱️  Discovery timed out")
        except Exception as e:
            logger.debug(f"Discovery error: {e}")

        # Phase 4: Fallback - request schema from user
        logger.warning("⚠️  Automatic discovery failed or incomplete")
        return await self._request_schema_from_user()

    async def _try_automatic_discovery(self) -> Optional[dict]:
        """
        Try to discover API schema automatically.

        Returns:
            OpenAPI spec if successful, None otherwise
        """
        try:
            # Try HATEOAS crawling
            crawler = HATEOASCrawler(self.base_url, max_depth=2, max_endpoints=50)
            await crawler.crawl()
            spec = crawler.to_openapi()

            # Validate that we found something useful
            if len(spec.get("paths", {})) >= 2:
                return spec

        except Exception as e:
            logger.debug(f"Auto-discovery failed: {e}")

        return None

    async def _request_schema_from_user(self) -> dict:
        """
        Request OpenAPI/Swagger schema from user.

        Returns:
            OpenAPI specification dictionary
        """
        logger.info("\n" + "=" * 60)
        logger.info("📋 AUTOMATIC DISCOVERY FAILED")
        logger.info("=" * 60)
        logger.info("")
        logger.info("Could not automatically discover the API schema.")
        logger.info("Please provide an OpenAPI/Swagger specification file.")
        logger.info("")
        logger.info("Accepted formats:")
        logger.info("  • OpenAPI 3.0 (.json, .yaml, .yml)")
        logger.info("  • Swagger 2.0 (.json, .yaml)")
        logger.info("")
        logger.info("Common locations for API documentation:")
        logger.info("  • https://api.example.com/swagger.json")
        logger.info("  • https://api.example.com/openapi.yaml")
        logger.info("  • https://api.example.com/api-docs")
        logger.info("  • https://api.example.com/docs/swagger")
        logger.info("")
        logger.info("=" * 60)

        while True:
            schema_path = input("\n📁 Enter path to OpenAPI/Swagger file (or 'cancel'): ").strip()

            if schema_path.lower() == 'cancel':
                raise RuntimeError("Schema generation cancelled by user")

            schema_path = Path(schema_path)

            if not schema_path.exists():
                logger.error(f"❌ File not found: {schema_path}")
                continue

            # Try to load the schema
            try:
                spec = self._load_schema(schema_path)

                # Validate it's a valid OpenAPI spec
                if self._validate_openapi(spec):
                    logger.success(f"✅ Loaded valid OpenAPI schema: {schema_path}")
                    logger.info(f"📊 Found {len(spec['paths'])} endpoints")
                    return spec
                else:
                    logger.error(f"❌ Invalid OpenAPI/Swagger format")

            except Exception as e:
                logger.error(f"❌ Error loading schema: {e}")

    def _load_schema(self, path: Path | str) -> dict:
        """
        Load OpenAPI schema from file or URL.

        Args:
            path: Path to schema file or URL

        Returns:
            OpenAPI specification dictionary
        """
        # Check if it's a URL
        if isinstance(path, str) and path.startswith(('http://', 'https://')):
            import httpx
            logger.info(f"📥 Downloading schema from URL: {path}")
            response = httpx.get(path, follow_redirects=True, timeout=30.0)
            response.raise_for_status()

            # Determine format by URL or content-type
            if path.endswith(('.yaml', '.yml')) or 'yaml' in response.headers.get('content-type', ''):
                import yaml
                return yaml.safe_load(response.text)
            else:
                return response.json()

        # Local file
        path = Path(path)
        if path.suffix in [".yaml", ".yml"]:
            import yaml
            with open(path) as f:
                return yaml.safe_load(f)
        else:  # .json
            with open(path) as f:
                return json.load(f)

    def _validate_openapi(self, spec: dict) -> bool:
        """
        Validate that a dictionary is a valid OpenAPI/Swagger spec.

        Args:
            spec: Dictionary to validate

        Returns:
            True if valid, False otherwise
        """
        # Check for OpenAPI version
        if "openapi" in spec or "swagger" in spec:
            # Must have paths
            if "paths" in spec and isinstance(spec["paths"], dict):
                return True

        return False

    @staticmethod
    def print_discovery_report(base_url: str, spec: dict):
        """
        Print a formatted report of discovered API.

        Args:
            base_url: Base URL of the API
            spec: OpenAPI specification
        """
        logger.info("\n" + "=" * 60)
        logger.info("📊 API DISCOVERY REPORT")
        logger.info("=" * 60)
        logger.info(f"API URL: {base_url}")
        logger.info("")

        # API info
        info = spec.get("info", {})
        logger.info(f"Title: {info.get('title', 'Unknown API')}")
        logger.info(f"Version: {info.get('version', 'N/A')}")
        logger.info("")

        # Endpoints
        paths = spec.get("paths", {})
        logger.info(f"Endpoints discovered: {len(paths)}")
        logger.info("")

        # Operations breakdown
        operations = {}
        for path, methods in paths.items():
            for method, details in methods.items():
                op_type = details.get("description", method)
                operations.setdefault(op_type, 0)
                operations[op_type] += 1

        if operations:
            logger.info("Operation types:")
            for op_type, count in sorted(operations.items()):
                logger.info(f"  • {op_type}: {count}")

        logger.info("=" * 60)


async def smart_extract(
    base_url: str,
    openapi_path: Optional[Path | str] = None,
    force_manual: bool = False,
    output_path: Optional[Path | str] = None,
) -> dict:
    """
    Smart extraction with fallback.

    Args:
        base_url: API base URL
        openapi_path: Optional path to existing schema
        force_manual: Skip auto-discovery
        output_path: Optional path to save discovered schema

    Returns:
        OpenAPI specification dictionary
    """
    extractor = SmartExtractor(base_url)
    spec = await extractor.extract_with_fallback(openapi_path, force_manual)

    # Print discovery report
    extractor.print_discovery_report(base_url, spec)

    # Save if requested
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.suffix in [".yaml", ".yml"]:
            import yaml
            with open(output_path, "w") as f:
                yaml.dump(spec, f, default_flow_style=False)
        else:
            with open(output_path, "w") as f:
                json.dump(spec, f, indent=2)

        logger.success(f"💾 Saved schema to: {output_path}")

    return spec


async def main():
    """CLI entry point for smart extraction."""
    import sys

    if len(sys.argv) < 2:
        logger.error("Usage: python -m app.extractors.smart_extractor <base_url> [openapi_file]")
        logger.error("Example: python -m app.extractors.smart_extractor https://api.example.com")
        sys.exit(1)

    base_url = sys.argv[1]
    openapi_path = sys.argv[2] if len(sys.argv) > 2 else None

    spec = await smart_extract(base_url, openapi_path)

    logger.success(f"✅ Extraction complete!")


if __name__ == "__main__":
    asyncio.run(main())
