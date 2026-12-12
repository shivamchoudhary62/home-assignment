"""Entry point.

python -m app.run --input cases.jsonl --output out/

Writes out/results.jsonl (one line per case) and out/traces/<case_id>.jsonl.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from app.agents.base import CaseContext
from app.agents.orchestrator import Orchestrator
from app.config import SETTINGS
from app.hub import Hub
from app.llm import Budget, LLMClient
from app.trace import Tracer
from core.masking import redact
from core.textparse import IST, parse_datetime


def _safe_name(case_id: str, i: int) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", case_id or "")
    return name or f"case_{i:04d}"


def read_cases(path: Path) -> list[dict]:
    cases = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = {"case_id": f"line_{i}", "input": {"text": ""}, "_bad_line": True}
        cases.append(row)
    return cases


async def run_one(row: dict, i: int, hub: Hub, llm: LLMClient, orch: Orchestrator, out: Path) -> dict:
    case_id = str(row.get("case_id") or f"case_{i:04d}")
    inp = row.get("input") or {}
    text = str(inp.get("text") or "")
    as_of = parse_datetime(inp.get("as_of")) or datetime.now(IST)  # use the current time only if missing
    tracer = Tracer(case_id)
    ctx = CaseContext(request_id=case_id, text=text, as_of=as_of, hub=hub, llm=llm, tracer=tracer,
                      budget=Budget(SETTINGS.max_llm_calls_per_case))
    try:
        if row.get("_bad_line"):
            raise ValueError("input line is not valid JSON")
        result = await orch.handle(ctx)
    except Exception as e:  # noqa: BLE001 - one bad case never stops the run
        tracer.log("orchestrator", "error", None, {"error": f"{type(e).__name__}: {e}"}, status="error")
        result = {"case_id": case_id, "status": "abstained",
                  "final_answer": {"decision": None, "reason_codes": [], "doc_types": {},
                                   "extracted": {"name": None, "dob": None, "monthly_income_inr": None},
                                   "missing_docs": [], "officer_note": f"Abstained: internal error ({type(e).__name__}).",
                                   "abstain_reason": str(e)},
                  "citations": []}
        tracer.log("orchestrator", "final", None, {"status": "abstained"})
    tracer.write(out / "traces" / f"{_safe_name(case_id, i)}.jsonl")
    return redact(result)


async def main_async(inp: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = read_cases(inp)
    llm = LLMClient()
    if not llm.available:
        print(f"[warn] LLM not used: {llm.down_reason}. Agents will use their rule-based fallbacks.", file=sys.stderr)
    orch = Orchestrator()
    t0 = time.perf_counter()
    results = []
    async with Hub() as hub:
        for i, row in enumerate(rows, 1):
            res = await run_one(row, i, hub, llm, orch, out)
            results.append(res)
            fa = res["final_answer"]
            print(f"[{i}/{len(rows)}] {res['case_id']}: {res['status']} {fa.get('decision') or ''} "
                  f"{','.join(fa.get('reason_codes') or [])}", file=sys.stderr)
    await llm.aclose()
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"done: {len(results)} cases in {time.perf_counter() - t0:.1f}s -> {out / 'results.jsonl'}", file=sys.stderr)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Kosh Finance multi-agent loan document checker")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args(argv)
    asyncio.run(main_async(a.input, a.output))


if __name__ == "__main__":
    main()
