"""
HATEOAS API Crawler

Discovers API endpoints by crawling HATEOAS links.
"""

import asyncio
from typing import Any
from urllib.parse import urljoin, urlparse
import httpx

from loguru import logger


class HATEOASCrawler:
    """
    Crawls REST APIs following HATEOAS links to discover endpoints.
    """

    def __init__(
        self,
        base_url: str,
        max_depth: int = 2,
        max_endpoints: int = 50,
        timeout: float = 10.0,
    ):
        """
        Initialize the crawler.

        Args:
            base_url: Base URL of the API to crawl
            max_depth: Maximum depth to follow links
            max_endpoints: Maximum number of endpoints to discover
            timeout: HTTP request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.max_depth = max_depth
        self.max_endpoints = max_endpoints
        self.timeout = timeout

        # Track discovered endpoints and visited URLs
        self.endpoints: dict[str, Any] = {}
        self.visited: set[str] = set()
        self.to_visit: asyncio.Queue[tuple[str, int]] = asyncio.Queue()
        self.to_visit.put_nowait((self.base_url, 0))

    async def crawl(self) -> None:
        """
        Start crawling the API.

        Discovers endpoints by making HTTP requests and following links.
        """
        logger.info(f"Starting HATEOAS crawl of {self.base_url}")

        tasks = []
        while not self.to_visit.empty() and len(self.endpoints) < self.max_endpoints:
            url, depth = await self.to_visit.get()

            if url in self.visited or depth > self.max_depth:
                continue

            self.visited.add(url)
            task = asyncio.create_task(self._crawl_url(url, depth))
            tasks.append(task)

            # Limit concurrent requests
            if len(tasks) >= 5:
                await asyncio.gather(*tasks, return_exceptions=True)
                tasks = []

        # Wait for remaining tasks
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        logger.info(f"Crawl complete: discovered {len(self.endpoints)} endpoints")

    async def _crawl_url(self, url: str, depth: int) -> None:
        """Crawl a single URL and extract endpoint information."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(url)

                # Store endpoint info
                path = urlparse(url).path
                self.endpoints[path] = {
                    "method": "GET",
                    "path": path,
                    "status": response.status_code,
                }

                # Extract links from response (basic implementation)
                if response.headers.get("content-type", "").startswith("application/json"):
                    try:
                        data = response.json()
                        self._extract_links(data, url, depth)
                    except Exception:
                        pass

        except Exception as e:
            logger.debug(f"Error crawling {url}: {e}")

    def _extract_links(self, data: Any, base_url: str, depth: int) -> None:
        """Extract links from JSON response."""
        if isinstance(data, dict):
            for key, value in data.items():
                # Look for URL-like values
                if isinstance(value, str) and value.startswith(("http", "/")):
                    absolute_url = urljoin(base_url, value)
                    if absolute_url.startswith(self.base_url):
                        self.to_visit.put_nowait((absolute_url, depth + 1))
                elif isinstance(value, (dict, list)):
                    self._extract_links(value, base_url, depth)
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, (dict, list)):
                    self._extract_links(item, base_url, depth)

    def to_openapi(self) -> dict[str, Any]:
        """
        Convert discovered endpoints to OpenAPI spec format.

        Returns:
            OpenAPI specification dictionary
        """
        paths: dict[str, Any] = {}

        for path, info in self.endpoints.items():
            if path not in paths:
                paths[path] = {}

            paths[path][info["method"].lower()] = {
                "summary": f"{info['method']} {path}",
                "responses": {
                    str(info["status"]): {
                        "description": "Response"
                    }
                }
            }

        return {
            "openapi": "3.0.0",
            "info": {
                "title": "Crawled API",
                "version": "1.0.0"
            },
            "paths": paths
        }


async def extract_api_schema(api_url: str) -> dict[str, Any] | None:
    """
    Extract OpenAPI schema by crawling the API.

    Args:
        api_url: Base URL of the API

    Returns:
        OpenAPI spec dictionary or None if extraction failed
    """
    try:
        crawler = HATEOASCrawler(api_url)
        await crawler.crawl()
        return crawler.to_openapi()
    except Exception as e:
        logger.error(f"Failed to extract API schema: {e}")
        return None
