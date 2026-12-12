"""MCP server `case_db`: applicants, cases and an applicant's case history.

Run: python -m mcp_servers.case_db   (stdio)
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from mcp_servers.common import connect, split_csv

mcp = MCPServer("case_db", log_level="CRITICAL")


def _case(row) -> dict:
    return {
        "case_id": row["case_id"], "applicant_id": row["applicant_id"], "product_code": row["product_code"],
        "emi_inr": row["emi_inr"], "status": row["status"], "decided_at": row["decided_at"],
        "reason_codes": split_csv(row["reason_codes"]),
    }


@mcp.tool(description="Get an applicant's registered name and date of birth. Args: applicant_id (e.g. 'A0012').")
def applicant_get(applicant_id: str) -> dict:
    with connect() as con:
        row = con.execute("SELECT * FROM applicants WHERE applicant_id = ?", (applicant_id.strip(),)).fetchone()
    if not row:
        return {"applicant_id": applicant_id, "found": False}
    return {"applicant_id": row["applicant_id"], "found": True, "name": row["name"], "dob": row["dob"]}


@mcp.tool(description="Get one loan case: applicant_id, product_code, emi_inr, status, decided_at, reason_codes. "
                      "Args: case_id (e.g. 'C0042').")
def case_get(case_id: str) -> dict:
    with connect() as con:
        row = con.execute("SELECT * FROM cases WHERE case_id = ?", (case_id.strip(),)).fetchone()
    if not row:
        return {"case_id": case_id, "found": False}
    return {"found": True, **_case(row)}


@mcp.tool(description="List all loan cases of an applicant (past decisions with dates and reason codes), "
                      "newest first. Args: applicant_id.")
def case_history(applicant_id: str) -> dict:
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM cases WHERE applicant_id = ? ORDER BY COALESCE(decided_at, '9999') DESC",
            (applicant_id.strip(),),
        ).fetchall()
    return {"applicant_id": applicant_id, "cases": [_case(r) for r in rows]}


if __name__ == "__main__":
    mcp.run("stdio")
