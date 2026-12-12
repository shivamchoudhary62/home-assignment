"""verifier_agent: checks documents against each other, the applicant record and the loan rules."""
from __future__ import annotations

from app.agents.base import Agent, CaseContext


class VerifierAgent(Agent):
    name = "verifier_agent"
    max_llm_calls = 3
    role = ("You verify a loan case. Gather the evidence the rules need by calling tools: the case "
            "(product, EMI, applicant), the applicant's registered name, the applicant's past cases, the "
            "documents the product requires, a name match score between the registered name and the name on "
            "each document, and an ID / Aadhaar check of each document. The final decision is computed by the "
            "rules engine from that evidence, so focus on gathering it.")
    result_shape = '{"summary": "<one or two sentences on any concern you saw>"}'

    async def run(self, ctx: CaseContext, msg: dict) -> dict:
        inp = msg["inputs"]
        case_id, doc_types, per_doc = inp["case_id"], inp["doc_types"], inp["per_doc"]
        llm = await self.llm_loop(ctx, msg["goal"], inp) or {}

        # Assemble the evidence; anything the LLM did not fetch is fetched here.
        case = await ctx.tool(self.name, "case_get", {"case_id": case_id})
        applicant = await ctx.tool(self.name, "applicant_get", {"applicant_id": case["applicant_id"]})
        history = await ctx.tool(self.name, "case_history", {"applicant_id": case["applicant_id"]})
        product = case["product_code"]
        req = next((r for a, r in ctx.results_for("required_docs") if r.get("found")
                    and (a.get("product_code") or "").upper() == product), None) or \
            next((r for a, r in ctx.results_for("product_get") if r.get("found")
                  and (a.get("product_code") or "").upper() == product), None)
        if req is None:
            req = await ctx.tool(self.name, "required_docs",
                                 {"product_code": product, "present_doc_types": sorted(set(doc_types.values()))})
        registered = applicant.get("name") if applicant.get("found") else None

        docs = []
        for did, dtype in doc_types.items():
            f = per_doc[did]
            score = None
            if f.get("name") and registered:
                score = next((r["score"] for a, r in ctx.results_for("name_match_score")
                              if {a.get("name_a"), a.get("name_b")} == {registered, f["name"]}), None)
                if score is None:
                    score = (await ctx.tool(self.name, "name_match_score",
                                            {"name_a": registered, "name_b": f["name"]}))["score"]
            idc = next((r for a, r in ctx.results_for("validate_id_format") if a.get("doc_id") == did), None)
            if idc is None:
                idc = await ctx.tool(self.name, "validate_id_format", {"doc_id": did})
            docs.append({"doc_id": did, "doc_type": dtype, **f, "name_score": score,
                         "contains_unmasked_aadhaar": bool(idc.get("contains_unmasked_aadhaar"))})

        facts = {
            "as_of": ctx.as_of.isoformat(), "case_id": case_id, "product_code": product,
            "emi_inr": case.get("emi_inr"), "required_docs": req.get("required_docs") or [],
            "history": [{"case_id": h["case_id"], "status": h["status"], "decided_at": h["decided_at"]}
                        for h in history.get("cases", [])],
            "docs": docs,
        }
        verdict = await ctx.tool(self.name, "evaluate_rules", {"facts": facts})
        if llm.get("summary"):
            ctx.note(self.name, "LLM summary: " + str(llm["summary"])[:300])
        ctx.note(self.name, f"rules -> {verdict['decision']} {verdict['reason_codes']}")
        return {"verdict": verdict, "case": case, "applicant_found": bool(applicant.get("found")),
                "used_llm": bool(llm)}
