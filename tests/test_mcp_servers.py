"""The MCP entry points must import and register their tools with the installed SDK."""

from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize("module", ["mcp_server", "mcp_grok"])
async def test_server_loads_and_lists_tools(module: str) -> None:
    server = importlib.import_module(f"ollamaq.{module}").mcp
    names = {t.name for t in await server.list_tools()}
    assert {"ollama_quick", "queue_submit", "queue_status", "queue_digest"} <= names
