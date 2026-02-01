"""
OpenAPI Schema Extractor

Extracts OpenAPI/Swagger schemas from API endpoints.
Supports direct URL access and auto-discovery of standard endpoints.
"""

import asyncio
import json
from pathlib import Path
from typing import Optional, Any
from urllib.parse import urljoin, urlparse

import httpx
import yaml
from loguru import logger

from app.core.resilience import (
    HttpClientManager,
    ResilienceConfig,
    retry_with_backoff,
    circuit_breaker,
)


class OpenAPIExtractor:
    """
    Extracts OpenAPI/Swagger schemas from various sources.

    Features:
    - Direct URL extraction (swagger.json, openapi.yaml)
    - Auto-discovery of standard endpoints
    - YAML and JSON format support
    - Schema validation and normalization
    """

    # Standard OpenAPI endpoint paths to try
    STANDARD_ENDPOINTS = [
        "/swagger.json",
        "/openapi.json",
        "/api-docs",
        "/docs/swagger.yaml",
        "/docs/swagger.json",
        "/swagger/v1/swagger.json",
        "/swagger/v2/swagger.json",
        "/api/swagger.json",
        "/api/openapi.json",
        "/swagger.yaml",
        "/openapi.yaml",
    ]

    def __init__(self, timeout: float = 10.0, user_agent: str = None):
        """
        Initialize the extractor.

        Args:
            timeout: HTTP request timeout in seconds
            user_agent: Custom user agent string
        """
        from app.config import settings

        self.config = ResilienceConfig(
            connect_timeout=settings.HTTP_CONNECT_TIMEOUT,
            read_timeout=settings.HTTP_READ_TIMEOUT,
            write_timeout=settings.HTTP_WRITE_TIMEOUT,
            pool_timeout=settings.HTTP_POOL_TIMEOUT,
            max_connections=settings.HTTP_MAX_CONNECTIONS,
            max_keepalive_connections=settings.HTTP_MAX_KEEPALIVE,
        )
        self.client_manager = HttpClientManager()
        self.headers = {
            "User-Agent": user_agent or "OpenAPIExtractor/1.0",
            "Accept": "application/json,application/x-yaml,application/yaml",
        }

    @staticmethod
    def from_file(file_path: str | Path) -> dict[str, Any]:
        """
        Load OpenAPI schema from a local file.

        Args:
            file_path: Path to the local OpenAPI spec file (.json, .yaml, .yml)

        Returns:
            Parsed OpenAPI specification as a dictionary

        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the content cannot be parsed as JSON or YAML
        """
        file_path = Path(file_path)
        logger.info(f"Loading OpenAPI spec from local file: {file_path}")

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path) as f:
            content = f.read()

        # Parse based on file extension
        if file_path.suffix == ".json":
            return json.loads(content)
        elif file_path.suffix in [".yaml", ".yml"]:
            return yaml.safe_load(content)
        else:
            # Try JSON first, then YAML
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return yaml.safe_load(content)

    async def from_url(self, url: str) -> dict[str, Any]:
        """
        Extract OpenAPI schema from a direct URL.

        Args:
            url: Direct URL to the OpenAPI spec (swagger.json, openapi.yaml, etc.)

        Returns:
            Parsed OpenAPI specification as a dictionary

        Raises:
            httpx.HTTPStatusError: If the URL returns an error status
            ValueError: If the content cannot be parsed as JSON or YAML
        """
        logger.info(f"Extracting OpenAPI spec from: {url}")

        client = self.client_manager.get_client(self.config)
        response = await client.get(url, headers=self.headers)
        response.raise_for_status()

        content_type = response.headers.get("content-type", "")
        content = response.text

        # Parse based on content type or file extension
        if "json" in content_type or url.endswith(".json"):
            return json.loads(content)
        elif "yaml" in content_type or "yml" in content_type or url.endswith((".yaml", ".yml")):
            return yaml.safe_load(content)
        else:
            # Try JSON first, then YAML
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return yaml.safe_load(content)

    @retry_with_backoff(operation_type="api_discovery")
    @circuit_breaker(name="openapi_discovery")
    async def discover_endpoints(
        self,
        base_url: str,
        max_redirects: int = 3,
    ) -> Optional[dict[str, Any]]:
        """
        Auto-discover OpenAPI spec by trying standard endpoints.

        Args:
            base_url: Base URL of the API (e.g., https://api.example.com)
            max_redirects: Maximum number of redirects to follow

        Returns:
            OpenAPI specification dictionary if found, None otherwise
        """
        logger.info(f"Auto-discovering OpenAPI spec for: {base_url}")

        # Normalize base URL
        parsed = urlparse(base_url)
        if not parsed.scheme:
            base_url = f"https://{base_url}"

        # Ensure trailing slash for proper joining
        base_url = base_url.rstrip("/") + "/"

        client = self.client_manager.get_client(self.config)

        for path in self.STANDARD_ENDPOINTS:
            url = urljoin(base_url, path)
            logger.debug(f"Trying: {url}")

            try:
                response = await client.get(url, headers=self.headers)
                if response.status_code == 200:
                    logger.success(f"Found OpenAPI spec at: {url}")

                    content_type = response.headers.get("content-type", "")
                    content = response.text

                    # Parse based on content type
                    if "json" in content_type:
                        return json.loads(content)
                    elif "yaml" in content_type or "yml" in content_type:
                        return yaml.safe_load(content)
                    else:
                        # Try both formats
                        try:
                            return json.loads(content)
                        except json.JSONDecodeError:
                            try:
                                return yaml.safe_load(content)
                            except yaml.YAMLError:
                                logger.warning(f"Could not parse response from {url}")
                                continue

            except httpx.HTTPStatusError as e:
                if e.response.status_code != 404:
                    logger.debug(f"HTTP {e.response.status_code} for {url}")
            except (httpx.RequestError, httpx.TimeoutException) as e:
                logger.debug(f"Request error for {url}: {e}")
            except Exception as e:
                logger.debug(f"Unexpected error for {url}: {e}")

        logger.warning(f"No OpenAPI spec found for {base_url}")
        return None

    async def extract_and_save(
        self,
        source: str,
        output_path: Path | str,
        discover: bool = True,
    ) -> dict[str, Any]:
        """
        Extract OpenAPI schema and save to file.

        Args:
            source: API URL or direct spec URL
            output_path: Path to save the extracted schema
            discover: Whether to try auto-discovery for API URLs

        Returns:
            The extracted OpenAPI specification

        Raises:
            RuntimeError: If extraction fails
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Try to extract the schema
        if discover:
            spec = await self.discover_endpoints(source)
        else:
            spec = await self.from_url(source)

        if spec is None:
            raise RuntimeError(f"Failed to extract OpenAPI schema from: {source}")

        # Save to file
        if output_path.suffix in [".yaml", ".yml"]:
            with open(output_path, "w") as f:
                yaml.dump(spec, f, default_flow_style=False, sort_keys=False)
        else:
            with open(output_path, "w") as f:
                json.dump(spec, f, indent=2)

        logger.success(f"Saved OpenAPI spec to: {output_path}")
        return spec

    @staticmethod
    def validate_spec(spec: dict[str, Any]) -> bool:
        """
        Validate that a dict is a valid OpenAPI specification.

        Args:
            spec: Dictionary to validate

        Returns:
            True if valid, False otherwise
        """
        # Check for OpenAPI version
        if "openapi" in spec:
            # OpenAPI 3.x
            return "paths" in spec and isinstance(spec["paths"], dict)
        elif "swagger" in spec:
            # Swagger 2.0
            return "paths" in spec and isinstance(spec["paths"], dict)
        return False

    @staticmethod
    def get_api_info(spec: dict[str, Any]) -> dict[str, Any]:
        """
        Extract API information from the spec.

        Args:
            spec: OpenAPI specification

        Returns:
            Dictionary with title, version, description, etc.
        """
        info = spec.get("info", {})
        return {
            "title": info.get("title", "Unknown API"),
            "version": info.get("version", "1.0.0"),
            "description": info.get("description", ""),
            "terms_of_service": info.get("termsOfService", ""),
            "contact": info.get("contact", {}),
            "license": info.get("license", {}),
        }

    @staticmethod
    def get_operations(spec: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Extract all operations from the OpenAPI spec.

        Args:
            spec: OpenAPI specification

        Returns:
            List of operation dictionaries with path, method, and details
        """
        operations = []
        paths = spec.get("paths", {})

        for path, path_item in paths.items():
            for method in ["get", "post", "put", "delete", "patch", "head", "options"]:
                if method in path_item:
                    operation = path_item[method]
                    operations.append({
                        "path": path,
                        "method": method.upper(),
                        "operation_id": operation.get("operationId", f"{method}_{path}"),
                        "summary": operation.get("summary", ""),
                        "description": operation.get("description", ""),
                        "parameters": operation.get("parameters", []),
                        "request_body": operation.get("requestBody", {}),
                        "responses": operation.get("responses", {}),
                        "tags": operation.get("tags", []),
                    })

        return operations


async def main():
    """CLI entry point for testing."""
    import sys

    if len(sys.argv) < 2:
        logger.error("Usage: python -m app.extractors.openapi_extractor <URL>")
        logger.error("Example: python -m app.extractors.openapi_extractor https://api.example.com")
        sys.exit(1)

    url = sys.argv[1]
    extractor = OpenAPIExtractor()

    try:
        spec = await extractor.discover_endpoints(url)
        if spec:
            logger.info(json.dumps(spec, indent=2))
        else:
            logger.error(f"No OpenAPI spec found at {url}")
            sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
