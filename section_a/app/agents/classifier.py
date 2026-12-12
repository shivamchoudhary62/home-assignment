"""classifier_agent: finds every document of the case and its type."""
from __future__ import annotations

from app.agents.base import Agent, CaseContext
from core.textparse import DOC_TYPES, classify_text


class ClassifierAgent(Agent):
    name = "classifier_agent"
    max_llm_calls = 3
    role = ("You find the documents of a loan case and decide the type of each one: id_card (Aadhaar, PAN, "
            "voter ID, passport, driving licence), address_proof (utility bill, bank statement, rent "
            "agreement), salary_slip (payslip) or other. Texts may mix Hindi and English.")
    result_shape = '{"doc_types": {"<doc_id>": "id_card|address_proof|salary_slip|other"}}'

    async def run(self, ctx: CaseContext, msg: dict) -> dict:
        case_id = msg["inputs"]["case_id"]
        llm = await self.llm_loop(ctx, msg["goal"], msg["inputs"]) or {}
        llm_types = llm.get("doc_types") if isinstance(llm.get("doc_types"), dict) else {}

        # Checks and fallback: make sure every document was listed and read.
        listed = ctx.results_for("case_docs")
        doc_ids = next((r.get("doc_ids") for a, r in listed if a.get("case_id") == case_id), None)
        if doc_ids is None:
            doc_ids = (await ctx.tool(self.name, "case_docs", {"case_id": case_id}))["doc_ids"]
        for did in doc_ids:
            if "text" not in ctx.notes["docs"].get(did, {}):
                await ctx.tool(self.name, "doc_get_text", {"doc_id": did})  # ToolFailure -> abstain

        doc_types, disagreements = {}, []
        for did in doc_ids:
            text = ctx.notes["docs"][did]["text"]
            h_type, scores = classify_text(text)
            l_type = llm_types.get(did)
            if l_type not in DOC_TYPES:
                final = h_type
            elif l_type == h_type:
                final = l_type
            elif scores.get(h_type, 0) >= 2 and scores.get(l_type, 0) == 0:
                final = h_type  # strong keyword evidence against the LLM label
                disagreements.append(f"{did}: LLM said {l_type}, keywords say {h_type}")
            else:
                final = l_type
            doc_types[did] = final
            ctx.notes["docs"][did]["doc_type"] = final
        if disagreements:
            ctx.note(self.name, "type disagreements resolved by keywords: " + "; ".join(disagreements))
        ctx.note(self.name, f"classified {len(doc_ids)} documents" + ("" if llm_types else " (rule-based)"))
        return {"doc_ids": doc_ids, "doc_types": doc_types, "used_llm": bool(llm_types)}
