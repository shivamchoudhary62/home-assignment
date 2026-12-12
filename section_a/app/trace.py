"""Per-case JSONL trace: one line per step.

Fields: step, agent, event, tool, args, status, latency_ms
Events: plan, delegate, tool_call, tool_result, final, error
Everything written is passed through Aadhaar redaction first.
"""
from __future__ import annotations

import json
from pathlib import Path

from core.masking import redact

EVENTS = {"plan", "delegate", "tool_call", "tool_result", "final", "error"}


class Tracer:
    def __init__(self, case_id: str):
        self.case_id = case_id
        self.steps: list[dict] = []

    def log(self, agent: str, event: str, tool: str | None = None, args=None, status: str = "ok",
            latency_ms: int = 0) -> None:
        assert event in EVENTS, event
        self.steps.append({
            "step": len(self.steps) + 1, "agent": agent, "event": event, "tool": tool,
            "args": redact(args if args is not None else {}), "status": status, "latency_ms": int(latency_ms),
        })

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for s in self.steps:
                f.write(json.dumps(s, ensure_ascii=False, default=str) + "\n")

    # helpers used by the evaluation
    def agents_delegated(self) -> list[str]:
        return sorted({s["args"].get("to") for s in self.steps
                       if s["event"] == "delegate" and s["agent"] == "orchestrator" and s["args"].get("to")})

    def tools_called(self) -> list[str]:
        return sorted({s["tool"] for s in self.steps if s["event"] == "tool_call" and s["tool"]})
