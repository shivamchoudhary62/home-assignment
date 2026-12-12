"""Small OpenAI-compatible chat client (works with Ollama, vLLM, OpenAI, Groq, ...).

Reads LLM_BASE_URL, LLM_API_KEY and LLM_MODEL. Every call is counted against the
per-case budget (at most 10 LLM calls per case).
"""
from __future__ import annotations

import json
import re
import time

import httpx

from app.config import SETTINGS


class BudgetExceeded(Exception):
    pass


class LLMUnavailable(Exception):
    pass


class Budget:
    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0

    def take(self) -> bool:
        if self.used >= self.limit:
            return False
        self.used += 1
        return True

    @property
    def left(self) -> int:
        return self.limit - self.used


class LLMClient:
    def __init__(self):
        self.enabled = SETTINGS.llm_enabled
        self.down_reason: str | None = None if self.enabled else "LLM_BASE_URL / LLM_MODEL not set"
        self._client = httpx.AsyncClient(timeout=SETTINGS.llm_timeout_s)
        self._fail_streak = 0

    @property
    def available(self) -> bool:
        return self.enabled and self.down_reason is None

    async def chat(self, messages: list[dict], budget: Budget) -> tuple[str, int]:
        """One chat completion. Returns (text, latency_ms). One retry on failure."""
        if not self.available:
            raise LLMUnavailable(self.down_reason or "LLM disabled")
        if not budget.take():
            raise BudgetExceeded(f"LLM budget of {budget.limit} calls used up")
        url = f"{SETTINGS.llm_base_url}/chat/completions"
        body = {"model": SETTINGS.llm_model, "messages": messages, "temperature": 0, "max_tokens": 1200}
        headers = {"Authorization": f"Bearer {SETTINGS.llm_api_key}"}
        last_err = None
        for _attempt in range(2):
            t0 = time.perf_counter()
            try:
                r = await self._client.post(url, json=body, headers=headers)
                r.raise_for_status()
                text = r.json()["choices"][0]["message"].get("content") or ""
                self._fail_streak = 0
                return strip_thinking(text), int((time.perf_counter() - t0) * 1000)
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
                last_err = e
        self._fail_streak += 1
        if self._fail_streak >= 2 or isinstance(last_err, httpx.ConnectError):
            # Stop waiting on a dead endpoint for the rest of the run; agents use their fallbacks.
            self.down_reason = f"LLM endpoint failing: {type(last_err).__name__}"
        raise LLMUnavailable(f"LLM call failed after retry: {type(last_err).__name__}: {last_err}")

    async def aclose(self):
        await self._client.aclose()


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def parse_json_object(text: str) -> dict | None:
    """Return the first JSON object found in a model reply (handles ```json fences and chatter)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start: i + 1])
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None
