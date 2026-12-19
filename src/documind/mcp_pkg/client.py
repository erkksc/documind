"""MCP client: start docs-search over stdio, discover tools, enforce allowlist and timeouts."""

import asyncio
import json
import logging
import os
import sys
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from documind.config import get_settings

logger = logging.getLogger(__name__)
ALLOWED_TOOLS = {"search_docs", "get_document"}


class MCPClientError(Exception):
    pass


class DocsSearchClient:
    """Use as an async context manager to own the local MCP subprocess."""

    def __init__(self, timeout: float | None = None):
        self.timeout = timeout or get_settings().mcp_timeout_seconds
        self._stack = AsyncExitStack()
        self.session: ClientSession | None = None
        self.tools: list[dict] = []

    async def __aenter__(self) -> "DocsSearchClient":
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "documind.mcp_pkg.server"],
            env=dict(os.environ),  # Inherit runtime configuration for the trusted local subprocess.
        )
        try:
            read, write = await self._stack.enter_async_context(stdio_client(params))
            self.session = await self._stack.enter_async_context(ClientSession(read, write))
            await self.session.initialize()
            listed = await self.session.list_tools()
            self.tools = [
                {"name": tool.name, "description": tool.description, "parameters": tool.inputSchema}
                for tool in listed.tools
                if tool.name in ALLOWED_TOOLS
            ]
        except BaseException:
            await self._stack.aclose()
            raise
        logger.info("Discovered MCP tools: %s", [tool["name"] for tool in self.tools])
        return self

    async def __aexit__(self, *exc):
        await self._stack.__aexit__(*exc)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict:
        if name not in ALLOWED_TOOLS:
            raise MCPClientError(f"Tool is not allowed: {name}")
        if self.session is None:
            raise MCPClientError("Client has not been initialized")
        result = await asyncio.wait_for(self.session.call_tool(name, arguments), timeout=self.timeout)
        if result.isError:
            raise MCPClientError(f"MCP tool failed: {name}")
        # The server returns a JSON text payload.
        text = result.content[0].text if result.content else "{}"
        return json.loads(text)

    def as_function_declarations(self) -> list[dict]:
        """Convert MCP tool schemas into Gemini-compatible function declarations."""
        return [
            {"name": tool["name"], "description": tool["description"], "parameters": tool["parameters"]}
            for tool in self.tools
        ]
