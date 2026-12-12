"""Agent base: shared case context, JSON handoffs and the LLM tool-choosing loop."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime

from app.hub import Hub, ToolFailure
from app.llm import Budget, BudgetExceeded, LLMClient, LLMUnavailable, parse_json_object
from app.trace import Tracer
from core.masking import redact


@dataclass
class CaseContext:
    request_id: str
    text: str
    as_of: datetime
    hub: Hub
    llm: LLMClient
    tracer: Tracer
    budget: Budget
    case_id: str | None = None
    # Shared notes that every agent reads and writes.
    notes: dict = field(default_factory=lambda: {"docs": {}, "log": []})
    tool_cache: dict = field(default_factory=dict)
    tool_results: list = field(default_factory=list)  # (tool, args, result) in call order

    def note(self, agent: str, message: str) -> None:
        self.notes["log"].append({"agent": agent, "note": redact(message)})

    async def tool(self, agent: str, tool: str, args: dict) -> dict:
        result = await self.hub.call(tool, args, self.tracer, agent, cache=self.tool_cache)
        self.tool_results.append((tool, args, result))
        if tool == "doc_get_text" and isinstance(result, dict) and result.get("doc_id"):
            self.notes["docs"].setdefault(result["doc_id"], {})["text"] = result.get("text", "")
        return result

    def results_for(self, tool: str) -> list[tuple[dict, dict]]:
        return [(a, r) for t, a, r in self.tool_results if t == tool]


def handoff(sender: str, receiver: str, goal: str, inputs: dict) -> dict:
    """The JSON message agents use to pass work to each other."""
    return {"from": sender, "to": receiver, "goal": goal, "inputs": inputs}


PROTOCOL = """You can call tools. Tools available:
{catalog}

Reply with exactly ONE JSON object and nothing else, in one of these two forms:
{{"action": "call_tools", "calls": [{{"tool": "<tool name>", "args": {{...}}}}, ...]}}
{{"action": "final", "result": {result_shape}}}
You may put several calls in one reply. Use only facts from tool results or the inputs; never invent values.
If a value is not in the documents, use null."""


class Agent:
    name = "agent"
    max_llm_calls = 3
    result_shape = "{}"
    role = ""

    async def llm_loop(self, ctx: CaseContext, goal: str, inputs: dict) -> dict | None:
        """Let the LLM choose and call tools until it gives a final result.

        Returns the final `result` dict, or None if the LLM is unavailable, out of budget
        or never produced a valid answer (the caller then uses its deterministic fallback).
        """
        if not ctx.llm.available:
            return None
        system = f"You are {self.name} in a loan document checking system. {self.role}\n\n" + PROTOCOL.format(
            catalog=ctx.hub.catalog_text(), result_shape=self.result_shape)
        user = f"GOAL: {goal}\nINPUTS:\n{json.dumps(redact(inputs), ensure_ascii=False, indent=1)}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for i in range(self.max_llm_calls):
            if i == self.max_llm_calls - 1:
                messages.append({"role": "user", "content": "This is your last turn: reply with the final JSON now."})
            try:
                reply, _ms = await ctx.llm.chat(messages, ctx.budget)
            except (LLMUnavailable, BudgetExceeded) as e:
                ctx.tracer.log(self.name, "error", None, {"llm": str(e)}, status="error")
                return None
            action = parse_json_object(reply)
            messages.append({"role": "assistant", "content": reply[:4000]})
            if not action:
                messages.append({"role": "user", "content": "That was not valid JSON. Reply with one JSON object only."})
                continue
            if action.get("action") == "final" and isinstance(action.get("result"), dict):
                return action["result"]
            calls = action.get("calls") or ([action] if action.get("tool") else [])
            if not calls:
                messages.append({"role": "user", "content": "Use action 'call_tools' or 'final'."})
                continue
            outputs = []
            for c in calls[:15]:
                tool, args = c.get("tool"), c.get("args") or {}
                if not isinstance(args, dict):
                    args = {}
                try:
                    res = await ctx.tool(self.name, tool, args)
                    outputs.append({"tool": tool, "args": args, "result": _shorten(res)})
                except ToolFailure as e:
                    # Reported back to the LLM; the agent's own checks decide later whether
                    # the case can still be answered.
                    outputs.append({"tool": tool, "args": args, "error": e.message})
            messages.append({"role": "user", "content": "TOOL RESULTS:\n" + json.dumps(redact(outputs), ensure_ascii=False)})
        return None


def _shorten(res):
    if isinstance(res, dict) and isinstance(res.get("text"), str) and len(res["text"]) > 1500:
        return {**res, "text": res["text"][:1500] + "..."}
    return res
