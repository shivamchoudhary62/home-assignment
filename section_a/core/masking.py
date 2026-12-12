"""Aadhaar detection and redaction.

Rule K07: a document must not show a full, unmasked 12-digit Aadhaar number,
and the number must never appear in any output (results, traces, notes).
"""
from __future__ import annotations

import re
from typing import Any

REDACTED = "[AADHAAR-REDACTED]"

# 12 digits written as 4-4-4 with a space or hyphen: the standard Aadhaar layout.
_GROUPED = re.compile(r"(?<![\dXx])(\d{4})[ \-](\d{4})[ \-](\d{4})(?!\d)")
# 12 contiguous digits: only counted as Aadhaar when an Aadhaar keyword is close by
# (so that a 12-digit bank account number on a salary slip is not flagged).
_CONTIGUOUS = re.compile(r"(?<!\d)\d{12}(?!\d)")
_KEYWORD = re.compile(r"aadh?aa?r|आधार|\buid\b|uidai", re.IGNORECASE)

# Anything that looks like 12 digits (grouped or not) is redacted from outputs,
# whatever the context: it is safer to over-redact than to leak a number.
_ANY_12 = re.compile(r"(?<!\d)\d{4}[ \-]?\d{4}[ \-]?\d{4}(?!\d)")


def find_unmasked_aadhaar(text: str) -> list[str]:
    """Return the unmasked Aadhaar-like numbers in `text` (for counting only; never print them)."""
    if not text:
        return []
    found: list[str] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        for m in _GROUPED.finditer(line):
            found.append("".join(m.groups()))
        if _CONTIGUOUS.search(line):
            # The keyword must be on the same line, or on the line above when that line is a bare
            # label such as "Aadhaar Number:" (no digits of its own).
            prev = lines[i - 1] if i > 0 else ""
            context = line + (" " + prev if prev and not re.search(r"\d", prev) else "")
            if _KEYWORD.search(context):
                found.extend(_CONTIGUOUS.findall(line))
    return found


def redact_text(text: str) -> str:
    return _ANY_12.sub(REDACTED, text) if isinstance(text, str) else text


def redact(obj: Any) -> Any:
    """Recursively redact every string inside dicts/lists/tuples."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {k: redact(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v) for v in obj]
    return obj
