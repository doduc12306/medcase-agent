from __future__ import annotations

from typing import Any, Callable


def create_fastmcp(name: str) -> Any:
    """
    Create a FastMCP server instance using the official `mcp` package.
    Falls back to a lightweight compatible wrapper if `mcp` is unavailable.
    """
    try:
        from mcp.server.fastmcp import FastMCP

        return FastMCP(name)
    except Exception:

        class _FallbackFastMCP:
            def __init__(self, server_name: str) -> None:
                self.name = server_name
                self._tools: dict[str, Callable[..., Any]] = {}

            def tool(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
                def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
                    self._tools[fn.__name__] = fn
                    return fn

                return decorator

            def list_tool_names(self) -> list[str]:
                return list(self._tools.keys())

        return _FallbackFastMCP(name)
