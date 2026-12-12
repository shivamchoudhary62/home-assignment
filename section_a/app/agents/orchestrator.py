"""Orchestrator: reads the request, plans, delegates to the sub-agents and combines their results."""
from __future__ import annotations

import json
import re

from app.agents.base import CaseContext, handoff
from app.agents.classifier import ClassifierAgent
from app.agents.extractor import ExtractorAgent
from app.agents.verifier import VerifierAgent
from app.hub import ToolFailure
from app.llm import BudgetExceeded, LLMUnavailable, parse_json_object
from core.masking import redact
from core.textparse import find_ref_ids

NAME = "orchestrator"

CODE_TEXT = {
    "K01": "required document missing", "K02": "rejected in the last 60 days",
    "K03": "address proof older than 90 days", "K04": "date of birth differs across documents",
    "K05": "income below 3 x EMI", "K06": "name match below 0.85", "K07": "unmasked Aadhaar number shown",
}

_DECISION_WORDS = re.compile(
    r"decid|decision|review|check|verify|verif|process|approv|reject|escalat|eligib|kyc|document|assess|"
    r"evaluate|jaanch|jaach|dekh|batao|देख|जांच|स्वीकृत", re.I)
_OUT_OF_SCOPE = re.compile(
    r"interest rate|rate of interest|\broi\b|tenure|processing fee|cibil|credit score|foreclos|prepay|"
    r"disburs|branch|ब्याज", re.I)

PLAN_PROMPT = """You are the orchestrator of a loan document checking system for Kosh Finance.
Read the officer's request and reply with ONE JSON object only:
{"intent": "loan_decision" | "out_of_scope", "case_ids": ["<IDs like C0042 or A0012 mentioned>"],
 "clear": true | false, "question": "<a clarifying question if not clear, else null>",
 "plan": ["short steps"]}
loan_decision = the request asks to check/verify/decide a loan case from its documents.
out_of_scope = it asks something the documents and case records cannot answer (interest rates, fees, ...).
The request is not clear if it names no case or applicant ID, or names more than one case."""


def _empty_answer(note: str) -> dict:
    return {"decision": None, "reason_codes": [], "doc_types": {},
            "extracted": {"name": None, "dob": None, "monthly_income_inr": None},
            "missing_docs": [], "officer_note": note}


def _limit_words(text: str, n: int = 100) -> str:
    words = text.split()
    return text if len(words) <= n else " ".join(words[:n - 1]) + " ..."


class Orchestrator:
    def __init__(self):
        self.classifier = ClassifierAgent()
        self.extractor = ExtractorAgent()
        self.verifier = VerifierAgent()

    # ------------------------------------------------------------ planning
    async def _llm_plan(self, ctx: CaseContext) -> dict | None:
        if not ctx.llm.available:
            return None
        try:
            reply, _ = await ctx.llm.chat([{"role": "system", "content": PLAN_PROMPT},
                                           {"role": "user", "content": ctx.text}], ctx.budget)
            return parse_json_object(reply)
        except (LLMUnavailable, BudgetExceeded) as e:
            ctx.tracer.log(NAME, "error", None, {"llm": str(e)}, status="error")
            return None

    async def _resolve_case(self, ctx: CaseContext, ids: list[str]) -> tuple[list[str], list[str]]:
        """Map the IDs in the request to case IDs. Returns (found case IDs, IDs that do not exist)."""
        found, unknown = [], []
        for ref in ids:
            case = await ctx.tool(NAME, "case_get", {"case_id": ref})
            if not case.get("found") and "-" in ref:
                ref = ref.replace("-", "")
                case = await ctx.tool(NAME, "case_get", {"case_id": ref})
            if case.get("found"):
                found.append(ref)
                continue
            app = await ctx.tool(NAME, "applicant_get", {"applicant_id": ref})
            if app.get("found"):
                hist = await ctx.tool(NAME, "case_history", {"applicant_id": ref})
                open_cases = [c["case_id"] for c in hist.get("cases", []) if c["status"] == "open"]
                found.extend(open_cases if open_cases else [f"__no_open_case__{ref}"])
                continue
            unknown.append(ref)
        return list(dict.fromkeys(found)), unknown

    # ------------------------------------------------------------ main
    async def handle(self, ctx: CaseContext) -> dict:
        plan_llm = await self._llm_plan(ctx) or {}
        ids = [i for i in find_ref_ids(ctx.text) if not re.fullmatch(r"K0\d", i)]  # K01..K07 are rule codes
        for extra in plan_llm.get("case_ids") or []:
            if isinstance(extra, str) and re.fullmatch(r"[A-Za-z]{1,4}-?\d{2,8}", extra.strip()) \
                    and extra.strip().upper() in ctx.text.upper():
                ids.append(extra.strip().upper())
        ids = list(dict.fromkeys(ids))
        out_of_scope = bool(_OUT_OF_SCOPE.search(ctx.text)) or (
            plan_llm.get("intent") == "out_of_scope" and not _DECISION_WORDS.search(ctx.text))
        plan = {
            "intent": "out_of_scope" if out_of_scope else "loan_decision",
            "ids_in_request": ids,
            "steps": ["resolve case", "classifier_agent: list + classify documents",
                      "extractor_agent: read fields", "verifier_agent: cross-check + rules", "combine"],
            "llm_plan": plan_llm or None,
        }
        ctx.tracer.log(NAME, "plan", None, plan)

        try:
            from_request_id = False
            if not ids and re.fullmatch(r"[A-Za-z]{1,4}-?\d{2,8}", ctx.request_id or ""):
                ids = [ctx.request_id.upper()]  # the request's own case_id may name the case
                from_request_id = True
            found, unknown = await self._resolve_case(ctx, ids)
            if from_request_id and not found:
                ids = []  # the request ID is not a case ID: the text names no case at all
        except ToolFailure as e:
            return self._abstain(ctx, f"could not look up the case: {e.message}")

        if out_of_scope:
            return self._abstain(ctx, "The request asks for information that is not in the case records or "
                                      "documents (for example interest rates or fees), so it cannot be answered.")
        if not ids:
            q = plan_llm.get("question") if isinstance(plan_llm.get("question"), str) else None
            return self._clarify(ctx, q or "Which loan case should I review? Please give the case ID (for example C0042).")
        if len(found) > 1:
            return self._clarify(ctx, f"The request matches more than one case ({', '.join(f for f in found if not f.startswith('__'))}). "
                                      "Which case ID should I review?")
        if not found:
            return self._abstain(ctx, f"No case or applicant with ID {', '.join(unknown)} exists in the records, "
                                      "so no decision can be made.")
        if found[0].startswith("__no_open_case__"):
            return self._abstain(ctx, "The applicant has no open loan case to review.")
        ctx.case_id = found[0]

        try:
            return await self._run_case(ctx)
        except ToolFailure as e:
            return self._abstain(ctx, f"A required tool kept failing after a retry ({e.tool}: {e.message}), "
                                      "so the case cannot be decided safely.")
        except Exception as e:  # noqa: BLE001 - never crash the run
            ctx.tracer.log(NAME, "error", None, {"error": f"{type(e).__name__}: {e}"}, status="error")
            return self._abstain(ctx, f"Internal error while processing the case ({type(e).__name__}).")

    async def _delegate(self, ctx: CaseContext, agent, goal: str, inputs: dict) -> dict:
        msg = handoff(NAME, agent.name, goal, inputs)
        ctx.tracer.log(NAME, "delegate", None, msg)
        result = await agent.run(ctx, msg)
        ctx.tracer.log(agent.name, "delegate", None, handoff(agent.name, NAME, "result", result))
        return result

    async def _run_case(self, ctx: CaseContext) -> dict:
        cid, as_of = ctx.case_id, ctx.as_of.isoformat()
        cls = await self._delegate(ctx, self.classifier,
                                   f"List all documents of case {cid} and classify each one.",
                                   {"case_id": cid})
        ext = await self._delegate(ctx, self.extractor,
                                   "Read name, dob, doc_date and monthly_income_inr from each document.",
                                   {"case_id": cid, "doc_types": cls["doc_types"]})
        ver = await self._delegate(ctx, self.verifier,
                                   f"Verify case {cid} against the applicant record and the loan rules as of {as_of}.",
                                   {"case_id": cid, "as_of": as_of, "doc_types": cls["doc_types"],
                                    "per_doc": ext["per_doc"]})
        v = ver["verdict"]
        citations = sorted(set(cls["doc_ids"]) | {f"cases:{cid}"} |
                           {c for d in v["details"].values() for c in d["citations"] if c.startswith("cases:")})
        answer = {
            "decision": v["decision"], "reason_codes": v["reason_codes"], "doc_types": cls["doc_types"],
            "extracted": ext["extracted"], "missing_docs": v["missing_docs"],
            "officer_note": self._note(cid, v, cls["doc_types"]),
        }
        return self._final(ctx, "answered", answer, citations)

    def _note(self, cid: str, v: dict, doc_types: dict) -> str:
        if v["reason_codes"]:
            reasons = " ".join(f"{c}: {v['details'][c]['why']}." for c in v["reason_codes"])
        else:
            reasons = "All checks passed (documents complete, names and dates consistent, rules K01-K07 clear)."
        docs = ", ".join(f"{d} {t}" for d, t in doc_types.items()) or "none"
        return _limit_words(redact(f"Case {cid}: {v['decision'].upper()}. {reasons} Documents: {docs}."), 100)

    # ------------------------------------------------------------ endings
    def _final(self, ctx: CaseContext, status: str, answer: dict, citations: list[str], extra=None) -> dict:
        record = redact({"case_id": ctx.request_id, "status": status, "final_answer": answer,
                         "citations": citations, **(extra or {})})
        ctx.tracer.log(NAME, "final", None, {"status": status, "decision": answer.get("decision"),
                                             "reason_codes": answer.get("reason_codes"),
                                             "llm_calls": ctx.budget.used, "notes": ctx.notes["log"]})
        return record

    def _abstain(self, ctx: CaseContext, reason: str) -> dict:
        ans = _empty_answer(_limit_words("Abstained: " + reason))
        ans["abstain_reason"] = reason
        return self._final(ctx, "abstained", ans, [])

    def _clarify(self, ctx: CaseContext, question: str) -> dict:
        ans = _empty_answer(_limit_words("Clarification needed: " + question))
        ans["question"] = question
        return self._final(ctx, "needs_clarification", ans, [])


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
