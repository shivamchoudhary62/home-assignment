"""MCP server `doc_store`: documents of a case, document text, loan products.

Run: python -m mcp_servers.doc_store   (stdio)
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from mcp_servers.common import connect, docs_dir, split_csv

mcp = MCPServer("doc_store", log_level="CRITICAL")


@mcp.tool(description="List the document IDs uploaded for a loan case. Args: case_id (e.g. 'C0042').")
def case_docs(case_id: str) -> dict:
    with connect() as con:
        rows = con.execute("SELECT doc_id FROM documents WHERE case_id = ? ORDER BY doc_id", (case_id.strip(),)).fetchall()
    return {"case_id": case_id, "doc_ids": [r["doc_id"] for r in rows]}


@mcp.tool(description="Get the full text of one document. Args: doc_id (e.g. 'D0007').")
def doc_get_text(doc_id: str) -> dict:
    doc_id = doc_id.strip()
    path = docs_dir() / f"{doc_id}.txt"
    if not path.is_file():
        # A missing file is a tool failure: the agent must retry and then abstain.
        raise ToolError(f"text for {doc_id} not found in DOCS_DIR")
    return {"doc_id": doc_id, "text": path.read_text(encoding="utf-8", errors="replace")}


@mcp.tool(description="Get a loan product and the document types it requires. Args: product_code ('PL', 'BL' or 'GL').")
def product_get(product_code: str) -> dict:
    code = product_code.strip().upper()
    with connect() as con:
        row = con.execute("SELECT product_code, required_docs FROM products WHERE product_code = ?", (code,)).fetchone()
    if not row:
        return {"product_code": code, "found": False}
    return {"product_code": row["product_code"], "found": True, "required_docs": split_csv(row["required_docs"])}


if __name__ == "__main__":
    mcp.run("stdio")
