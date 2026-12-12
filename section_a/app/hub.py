"""Connects to the three MCP servers over stdio and runs tool calls with retry + tracing."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from app.config import ROOT, SETTINGS
from app.trace import Tracer

SERVERS = ("doc_store", "case_db", "kyc_rules")


class ToolFailure(Exception):
    """A tool call that still failed after its retry."""

    def __init__(self, tool: str, message: str):
        super().__init__(f"{tool}: {message}")
        self.tool = tool
        self.message = message


class Hub:
    def __init__(self):
        self._stack = AsyncExitStack()
        self.clients: dict[str, Client] = {}
        self.catalog: dict[str, dict] = {}  # tool name -> {server, description, params, required}

    async def __aenter__(self) -> "Hub":
        env = {
            "DATA_DB": str(SETTINGS.data_db), "DOCS_DIR": str(SETTINGS.docs_dir),
            "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        }
        for name in SERVERS:
            params = StdioServerParameters(command=sys.executable, args=["-m", f"mcp_servers.{name}"],
                                           env=env, cwd=str(ROOT))
            client = await self._stack.enter_async_context(Client(params, read_timeout_seconds=SETTINGS.tool_timeout_s))
            self.clients[name] = client
            listing = await client.list_tools()
            for t in listing.tools:
                schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {}
                self.catalog[t.name] = {
                    "server": name, "description": t.description or "",
                    "params": list((schema.get("properties") or {}).keys()),
                    "required": schema.get("required") or [],
                }
        return self

    async def __aexit__(self, *exc):
        await self._stack.aclose()

    def catalog_text(self) -> str:
        lines = []
        for name, t in self.catalog.items():
            args = ", ".join(p + ("" if p in t["required"] else "?") for p in t["params"])
            lines.append(f"- {name}({args}) [server {t['server']}]: {t['description']}")
        return "\n".join(lines)

    async def call(self, tool: str, args: dict, tracer: Tracer, agent: str, cache: dict | None = None) -> dict:
        """Call a tool. Retries once; raises ToolFailure if it still fails."""
        if tool not in self.catalog:
            tracer.log(agent, "error", tool, {"args": args, "error": "unknown tool"}, status="error")
            raise ToolFailure(tool, "unknown tool")
        key = tool + json.dumps(args, sort_keys=True, ensure_ascii=False)
        if cache is not None and key in cache:
            tracer.log(agent, "tool_call", tool, args, status="cached")
            tracer.log(agent, "tool_result", tool, {"cached": True}, status="ok")
            return cache[key]
        client = self.clients[self.catalog[tool]["server"]]
        last = "unknown error"
        for attempt in range(1 + SETTINGS.tool_retries):
            tracer.log(agent, "tool_call", tool, {**args, **({"attempt": attempt + 1} if attempt else {})})
            t0 = time.perf_counter()
            try:
                res = await asyncio.wait_for(client.call_tool(tool, args), timeout=SETTINGS.tool_timeout_s)
                ms = int((time.perf_counter() - t0) * 1000)
                text = "".join(getattr(c, "text", "") for c in (res.content or []))
                if getattr(res, "is_error", False):
                    last = text or "tool returned an error"
                    tracer.log(agent, "error", tool, {"error": last}, status="error", latency_ms=ms)
                    continue
                data = getattr(res, "structured_content", None) or json.loads(text or "{}")
                if isinstance(data, dict) and "result" in data and len(data) == 1:
                    data = data["result"]
                tracer.log(agent, "tool_result", tool, _summarise(data), status="ok", latency_ms=ms)
                if cache is not None:
                    cache[key] = data
                return data
            except Exception as e:  # noqa: BLE001 - one failure must not crash the run
                ms = int((time.perf_counter() - t0) * 1000)
                last = f"{type(e).__name__}: {e}"
                tracer.log(agent, "error", tool, {"error": last}, status="error", latency_ms=ms)
        raise ToolFailure(tool, last)


def _summarise(data) -> dict:
    """Keep traces readable: long texts are cut (and redacted by the tracer)."""
    if isinstance(data, dict):
        out = {}
        for k, v in data.items():
            out[k] = (v[:160] + "...") if isinstance(v, str) and len(v) > 160 else v
        return out
    return {"value": data}
