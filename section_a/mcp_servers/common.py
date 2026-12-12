"""Shared settings for the MCP servers: where the data lives."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def db_path() -> Path:
    return Path(os.environ.get("DATA_DB") or ROOT / "data" / "kosh.db")


def docs_dir() -> Path:
    return Path(os.environ.get("DOCS_DIR") or ROOT / "data" / "docs")


def connect() -> sqlite3.Connection:
    path = db_path()
    if not path.exists():
        raise FileNotFoundError(f"database not found: {path} (set DATA_DB)")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def split_csv(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]
