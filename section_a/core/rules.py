"""Kosh Finance KYC / loan rules (K01-K07). Pure functions, no I/O.

All time windows are counted back from `as_of`.

K01 a required document is missing
K02 the applicant was rejected in the last 60 days
K03 the address proof is older than 90 days
K04 date of birth does not match across documents
K05 personal loan: monthly income < 3 x EMI
K06 name match score below 0.85
K07 a document shows a full, unmasked 12-digit Aadhaar number

Decision: reject if any of K04-K07; else escalate if any of K01-K03; else approve.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from difflib import SequenceMatcher

from .masking import find_unmasked_aadhaar
from .textparse import normalize_name, parse_date, parse_datetime

NAME_MATCH_THRESHOLD = 0.85
REJECT_CODES = {"K04", "K05", "K06", "K07"}
ESCALATE_CODES = {"K01", "K02", "K03"}


# ------------------------------------------------------------------ name match
def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def name_match_score(name_a: str | None, name_b: str | None) -> float:
    """Similarity in [0, 1] after removing titles, case and punctuation.

    Takes the best of: plain string ratio, token-sorted ratio, and an initials-aware
    token alignment ('A. Sharma' vs 'Ananya Sharma' scores 0.9).
    """
    a, b = normalize_name(name_a), normalize_name(name_b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ta, tb = a.split(), b.split()
    best = max(_ratio(a, b), _ratio(" ".join(sorted(ta)), " ".join(sorted(tb))))
    if len(ta) == len(tb):
        scores = []
        for x, y in zip(ta, tb):
            if len(x) == 1 or len(y) == 1:
                scores.append(0.9 if x[0] == y[0] else 0.0)
            else:
                scores.append(_ratio(x, y))
        best = max(best, sum(scores) / len(scores))
    return round(best, 4)


# ------------------------------------------------------------------ ID formats
_PAN = re.compile(r"\b([A-Z]{5}\d{4}[A-Z])\b")
_EPIC = re.compile(r"\b([A-Z]{3}\d{7})\b")
_PASSPORT = re.compile(r"\b([A-Z]\d{7})\b")
_MASKED_AADHAAR = re.compile(r"\b[Xx*]{4}[ \-]?[Xx*]{4}[ \-]?(\d{4})\b")


def validate_id_format(text: str) -> dict:
    """Find ID numbers in a document and check their format.

    Returns ids found (with Aadhaar numbers masked), whether each is valid, and
    whether the text shows a full unmasked Aadhaar number (rule K07).
    """
    text = text or ""
    ids: list[dict] = []
    unmasked = find_unmasked_aadhaar(text)
    for num in unmasked:
        ids.append({"id_type": "aadhaar", "value": "XXXX XXXX " + num[-4:], "valid": True, "masked": False})
    for m in _MASKED_AADHAAR.finditer(text):
        ids.append({"id_type": "aadhaar", "value": "XXXX XXXX " + m.group(1), "valid": True, "masked": True})
    for m in _PAN.finditer(text.upper()):
        ids.append({"id_type": "pan", "value": m.group(1), "valid": True, "masked": None})
    for m in _EPIC.finditer(text.upper()):
        ids.append({"id_type": "voter_id", "value": m.group(1), "valid": True, "masked": None})
    for m in _PASSPORT.finditer(text.upper()):
        ids.append({"id_type": "passport", "value": m.group(1), "valid": True, "masked": None})
    # A labelled PAN that does not follow AAAAA9999A is invalid.
    for m in re.finditer(r"(?:\bPAN\b[^:\n]*[:：]\s*)([A-Z0-9]{6,12})", text.upper()):
        if not _PAN.fullmatch(m.group(1)):
            ids.append({"id_type": "pan", "value": m.group(1), "valid": False, "masked": None})
    return {
        "ids": ids,
        "has_valid_id": any(i["valid"] for i in ids),
        "contains_unmasked_aadhaar": bool(unmasked),
    }


# ------------------------------------------------------------------ rule engine
def _as_dt(value) -> datetime | None:
    return parse_datetime(value) if value else None


def evaluate_rules(facts: dict) -> dict:
    """Apply K01-K07 to the assembled facts of one case.

    facts = {
      as_of, product_code, emi_inr, case_id,
      required_docs: [types], history: [{case_id, status, decided_at}],
      docs: [{doc_id, doc_type, name, dob, doc_date, monthly_income_inr,
              name_score, contains_unmasked_aadhaar}]
    }
    """
    as_of = _as_dt(facts.get("as_of"))
    if as_of is None:
        raise ValueError("as_of is required")
    as_of_day = as_of.date()
    docs = facts.get("docs") or []
    codes: dict[str, dict] = {}

    def add(code: str, why: str, cites: list[str]):
        if code not in codes:
            codes[code] = {"why": why, "citations": sorted(set(cites))}

    # K01 missing documents
    present = {d.get("doc_type") for d in docs if d.get("doc_type") in ("id_card", "address_proof", "salary_slip")}
    required = [r.strip() for r in (facts.get("required_docs") or []) if r and r.strip()]
    missing = [r for r in required if r not in present]
    if missing:
        add("K01", "missing required documents: " + ", ".join(missing), [])

    # K02 rejected in the last 60 days (cases decided after as_of are ignored)
    for h in facts.get("history") or []:
        if h.get("case_id") == facts.get("case_id") or (h.get("status") or "").lower() != "rejected":
            continue
        dec = _as_dt(h.get("decided_at"))
        if dec and timedelta(0) <= as_of - dec <= timedelta(days=60):
            add("K02", f"applicant rejected on {dec.date().isoformat()} (case {h['case_id']})", [f"cases:{h['case_id']}"])

    # K03 address proof older than 90 days (the newest address proof counts).
    addr = [d for d in docs if d.get("doc_type") == "address_proof"]
    if addr:
        dated = [(parse_date(d.get("doc_date")), d) for d in addr]
        dated_ok = [(dd, d) for dd, d in dated if dd]
        if not dated_ok:
            add("K03", "address proof has no readable date, so its age cannot be confirmed",
                [d["doc_id"] for d in addr])
        else:
            newest, doc = max(dated_ok, key=lambda x: x[0])
            age = (as_of_day - newest).days
            if age > 90:
                add("K03", f"address proof dated {newest.isoformat()} is {age} days old", [doc["doc_id"]])

    # K04 DOB mismatch across documents
    dobs = {}
    for d in docs:
        dd = parse_date(d.get("dob"))
        if dd:
            dobs.setdefault(dd.isoformat(), []).append(d["doc_id"])
    if len(dobs) > 1:
        add("K04", "dates of birth differ: " + "; ".join(f"{k} in {', '.join(v)}" for k, v in sorted(dobs.items())),
            [i for v in dobs.values() for i in v])

    # K05 personal loan: income < 3 x EMI
    if (facts.get("product_code") or "").upper() == "PL":
        emi = facts.get("emi_inr")
        incomes = [(d.get("monthly_income_inr"), d["doc_id"]) for d in docs
                   if d.get("doc_type") == "salary_slip" and d.get("monthly_income_inr")]
        if emi and incomes:
            income, doc_id = max(incomes)
            if float(income) < 3 * float(emi):
                add("K05", f"monthly income {int(income)} is below 3 x EMI ({int(3 * float(emi))})", [doc_id])

    # K06 name match below threshold
    for d in docs:
        s = d.get("name_score")
        if s is not None and d.get("name") and float(s) < NAME_MATCH_THRESHOLD:
            add("K06", f"name on {d['doc_id']} matches the applicant with score {float(s):.2f} (< 0.85)", [d["doc_id"]])

    # K07 unmasked Aadhaar
    for d in docs:
        if d.get("contains_unmasked_aadhaar"):
            add("K07", f"{d['doc_id']} shows a full unmasked Aadhaar number", [d["doc_id"]])

    found = sorted(codes)
    if REJECT_CODES & set(found):
        decision = "reject"
    elif ESCALATE_CODES & set(found):
        decision = "escalate"
    else:
        decision = "approve"
    return {"decision": decision, "reason_codes": found, "missing_docs": missing, "details": codes}
