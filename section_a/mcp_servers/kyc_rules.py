"""MCP server `kyc_rules`: ID format checks, name matching, required documents
and the K01-K07 rule engine.

Run: python -m mcp_servers.kyc_rules   (stdio)
"""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from core import rules
from core.masking import redact
from mcp_servers.common import connect, docs_dir, split_csv

mcp = MCPServer("kyc_rules", log_level="CRITICAL")


@mcp.tool(description="Find ID numbers (Aadhaar, PAN, voter ID, passport) in a document and check their "
                      "format. Also reports whether it shows a full unmasked 12-digit Aadhaar number (rule K07). "
                      "Args: doc_id (reads the stored document) or text (an ID number or any text).")
def validate_id_format(doc_id: str = "", text: str = "") -> dict:
    if doc_id:
        path = docs_dir() / f"{doc_id.strip()}.txt"
        if not path.is_file():
            raise ToolError(f"text for {doc_id} not found in DOCS_DIR")
        text = path.read_text(encoding="utf-8", errors="replace")
    result = rules.validate_id_format(text)
    result["doc_id"] = doc_id or None
    return redact(result)


@mcp.tool(description="Similarity score between two person names in [0, 1], ignoring titles, case and "
                      "punctuation. Below 0.85 counts as a mismatch (rule K06). Args: name_a, name_b.")
def name_match_score(name_a: str, name_b: str) -> dict:
    score = rules.name_match_score(name_a, name_b)
    return {"name_a": name_a, "name_b": name_b, "score": score, "match": score >= rules.NAME_MATCH_THRESHOLD}


@mcp.tool(description="Document types required for a loan product, and which are missing given the types "
                      "present (rule K01). Args: product_code, present_doc_types (optional list).")
def required_docs(product_code: str, present_doc_types: list[str] | None = None) -> dict:
    code = product_code.strip().upper()
    with connect() as con:
        row = con.execute("SELECT required_docs FROM products WHERE product_code = ?", (code,)).fetchone()
    if not row:
        return {"product_code": code, "found": False}
    req = split_csv(row["required_docs"])
    present = set(present_doc_types or [])
    return {"product_code": code, "found": True, "required_docs": req,
            "missing": [r for r in req if r not in present] if present_doc_types is not None else None}


@mcp.tool(description="Apply the loan rules K01-K07 to the facts of a case and return decision "
                      "(approve/reject/escalate), every reason code that applies, missing documents and "
                      "the evidence for each code. Args: facts = {as_of, case_id, product_code, emi_inr, "
                      "required_docs, history:[{case_id,status,decided_at}], docs:[{doc_id, doc_type, name, "
                      "dob, doc_date, monthly_income_inr, name_score, contains_unmasked_aadhaar}]}.")
def evaluate_rules(facts: dict[str, Any]) -> dict:
    return redact(rules.evaluate_rules(facts))


if __name__ == "__main__":
    mcp.run("stdio")
