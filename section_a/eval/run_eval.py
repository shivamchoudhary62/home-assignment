"""Run the 20 test cases and score them.

python -m eval.run_eval [--tests data/tests/cases.jsonl] [--out out_eval/]
Writes eval/results.json with:
  answer_accuracy        status right, and for answered cases decision + reason codes right
  abstain_accuracy       share of the abstain / clarify tests answered with exactly that status
  subagent_accuracy      the expected sub-agents (and only those) were delegated to
  tool_choice_accuracy   every expected tool was called (a list in `tools` means any one of them)
  citation_accuracy      mean F1 between expected and returned citations (both empty = 1)
plus per-test details and a few extra diagnostics.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from app.run import main_async

ROOT = Path(__file__).resolve().parent.parent


def f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def score(tests: list[dict], out: Path) -> dict:
    results = {}
    for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        results[r["case_id"]] = r
    rows = []
    for t in tests:
        exp, cid = t["expected"], t["case_id"]
        got = results.get(cid, {"status": "missing", "final_answer": {}, "citations": []})
        fa = got.get("final_answer") or {}
        steps = [json.loads(s) for s in (out / "traces" / f"{cid}.jsonl").read_text(encoding="utf-8").splitlines()] \
            if (out / "traces" / f"{cid}.jsonl").exists() else []
        agents = sorted({s["args"].get("to") for s in steps if s["event"] == "delegate"
                         and s["agent"] == "orchestrator" and isinstance(s.get("args"), dict)})
        tools = {s["tool"] for s in steps if s["event"] == "tool_call" and s["tool"]}
        llm_calls = next((s["args"].get("llm_calls") for s in steps if s["event"] == "final"), None)

        status_ok = got["status"] == exp["status"]
        answer_ok = status_ok and (exp["status"] != "answered" or (
            fa.get("decision") == exp["decision"] and sorted(fa.get("reason_codes") or []) == exp["reason_codes"]))
        tool_ok = all((any(x in tools for x in need) if isinstance(need, list) else need in tools)
                      for need in exp["tools"])
        types_ok = exp["status"] != "answered" or fa.get("doc_types") == exp["doc_types"]
        ext_exp, ext_got = exp.get("extracted") or {}, fa.get("extracted") or {}
        ext_ok = exp["status"] != "answered" or all(ext_got.get(k) == v for k, v in ext_exp.items())
        rows.append({
            "case_id": cid, "expected_status": exp["status"], "status": got["status"],
            "expected_decision": exp["decision"], "decision": fa.get("decision"),
            "expected_codes": exp["reason_codes"], "codes": fa.get("reason_codes"),
            "answer_ok": answer_ok, "status_ok": status_ok,
            "subagents_ok": agents == sorted(exp["agents"]), "agents": agents,
            "tool_choice_ok": tool_ok, "tools_called": sorted(tools),
            "citation_f1": round(f1(set(got.get("citations") or []), set(exp["citations"])), 4),
            "doc_types_ok": types_ok, "extraction_ok": ext_ok, "llm_calls": llm_calls,
        })

    n = len(rows)
    abst = [r for r in rows if r["expected_status"] in ("abstained", "needs_clarification")]
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None  # noqa: E731
    calls = [r["llm_calls"] for r in rows if r["llm_calls"] is not None]
    return {
        "n_tests": n,
        "answer_accuracy": mean([r["answer_ok"] for r in rows]),
        "abstain_accuracy": mean([r["status_ok"] for r in abst]),
        "abstain_correct": f"{sum(r['status_ok'] for r in abst)}/{len(abst)}",
        "wrong_abstentions_on_answerable": sum(1 for r in rows if r["expected_status"] == "answered"
                                               and r["status"] != "answered"),
        "subagent_accuracy": mean([r["subagents_ok"] for r in rows]),
        "tool_choice_accuracy": mean([r["tool_choice_ok"] for r in rows]),
        "citation_accuracy": mean([r["citation_f1"] for r in rows]),
        "doc_type_accuracy": mean([r["doc_types_ok"] for r in rows if r["expected_status"] == "answered"]),
        "extraction_accuracy": mean([r["extraction_ok"] for r in rows if r["expected_status"] == "answered"]),
        "llm_calls_per_case_max": max(calls) if calls else 0,
        "llm_calls_per_case_mean": mean(calls) if calls else 0,
        "per_test": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", type=Path, default=ROOT / "data" / "tests" / "cases.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "out_eval")
    ap.add_argument("--results", type=Path, default=ROOT / "eval" / "results.json")
    a = ap.parse_args()
    tests = [json.loads(line) for line in a.tests.read_text(encoding="utf-8").splitlines() if line.strip()]
    a.out.mkdir(parents=True, exist_ok=True)
    inp = a.out / "eval_input.jsonl"
    with open(inp, "w", encoding="utf-8") as f:
        for t in tests:
            f.write(json.dumps({"case_id": t["case_id"], "input": t["input"]}, ensure_ascii=False) + "\n")
    asyncio.run(main_async(inp, a.out))
    report = score(tests, a.out)
    a.results.parent.mkdir(parents=True, exist_ok=True)
    a.results.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_test"}, indent=2))
    print(f"saved {a.results}")


if __name__ == "__main__":
    main()
