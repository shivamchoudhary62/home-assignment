"""Settings, all read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no extra dependency). Real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    data_db: str = os.environ.get("DATA_DB") or str(ROOT / "data" / "kosh.db")
    docs_dir: str = os.environ.get("DOCS_DIR") or str(ROOT / "data" / "docs")
    llm_base_url: str = os.environ.get("LLM_BASE_URL", "").rstrip("/")
    llm_api_key: str = os.environ.get("LLM_API_KEY", "") or "not-needed"
    llm_model: str = os.environ.get("LLM_MODEL", "")
    llm_timeout_s: float = float(os.environ.get("LLM_TIMEOUT_S", "180"))
    max_llm_calls_per_case: int = 10
    tool_timeout_s: float = float(os.environ.get("TOOL_TIMEOUT_S", "30"))
    tool_retries: int = 1  # one retry after the first failure

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url and self.llm_model)


SETTINGS = Settings()
