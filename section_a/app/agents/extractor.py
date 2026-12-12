"""extractor_agent: reads name, date of birth, document date and monthly income."""
from __future__ import annotations

import re

from app.agents.base import Agent, CaseContext
from core.textparse import extract_fields, find_dates, normalize_name, parse_amount, parse_date

FIELDS = ("name", "dob", "doc_date", "monthly_income_inr")


def _supported(field: str, value, text: str):
    """Keep an LLM value only if the document text supports it (no guessing)."""
    if value in (None, "", "null"):
        return None
    if field == "name":
        tokens = normalize_name(str(value)).split()
        norm_text = normalize_name(text.replace(":", " "))
        return str(value).strip() if tokens and all(t in norm_text.split() for t in tokens) else None
    if field in ("dob", "doc_date"):
        d = parse_date(value)
        return d.isoformat() if d and d in [x for _, x in find_dates(text)] else None
    if field == "monthly_income_inr":
        n = parse_amount(value)
        digits = re.sub(r"[^\d]", " ", text.replace(",", ""))
        return n if n and str(n) in digits.split() else None
    return None


class ExtractorAgent(Agent):
    name = "extractor_agent"
    max_llm_calls = 2
    role = ("You read key fields from loan documents: the person's name, date of birth (YYYY-MM-DD), the "
            "document's own date (bill/statement/pay date, YYYY-MM-DD) and, for salary slips, the monthly "
            "net pay in rupees as a number. Indian dates are day/month/year.")
    result_shape = ('{"fields": {"<doc_id>": {"name": str|null, "dob": "YYYY-MM-DD"|null, '
                    '"doc_date": "YYYY-MM-DD"|null, "monthly_income_inr": number|null}}}')

    async def run(self, ctx: CaseContext, msg: dict) -> dict:
        doc_types: dict = msg["inputs"]["doc_types"]
        inputs = {**msg["inputs"], "documents": {d: ctx.notes["docs"][d]["text"] for d in doc_types}}
        llm = await self.llm_loop(ctx, msg["goal"], inputs) or {}
        llm_fields = llm.get("fields") if isinstance(llm.get("fields"), dict) else {}

        per_doc, rejected = {}, 0
        for did, dtype in doc_types.items():
            text = ctx.notes["docs"][did]["text"]
            rule = extract_fields(text, dtype)
            got = llm_fields.get(did) if isinstance(llm_fields.get(did), dict) else {}
            fields = {}
            for f in FIELDS:
                v = _supported(f, got.get(f), text)
                if got.get(f) not in (None, "", "null") and v is None:
                    rejected += 1
                fields[f] = v if v is not None else rule.get(f)
            if dtype != "salary_slip":
                fields["monthly_income_inr"] = None
            per_doc[did] = fields
            ctx.notes["docs"][did]["fields"] = fields
        if rejected:
            ctx.note(self.name, f"{rejected} LLM values were not found in the text and were replaced or left empty")

        def pick(field, order=("id_card", "salary_slip", "address_proof", "other")):
            for t in order:
                for did, dtype in doc_types.items():
                    if dtype == t and per_doc[did].get(field):
                        return per_doc[did][field], did
            return None, None

        name, _ = pick("name")
        if name and name.isupper():
            name = name.title()  # 'ANANYA SHARMA' on a PAN card -> 'Ananya Sharma'
        dob, _ = pick("dob")
        income, _ = pick("monthly_income_inr", ("salary_slip",))
        extracted = {"name": name, "dob": dob, "monthly_income_inr": income}
        return {"per_doc": per_doc, "extracted": extracted, "used_llm": bool(llm_fields)}
