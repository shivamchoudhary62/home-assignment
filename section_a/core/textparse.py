"""Deterministic text parsing: dates, amounts, names, document type and fields.

These functions are the safety net for the LLM agents: they are used to check
what an LLM returns and to take over when the LLM is unavailable or wrong.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))

DOC_TYPES = ("id_card", "address_proof", "salary_slip", "other")

_MONTHS = {
    m: i + 1
    for i, names in enumerate(
        [
            ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
            ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
            ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"), ("dec", "december"),
        ]
    )
    for m in names
}

_DATE_PATTERNS = [
    # 2026-11-05 or 2026/11/05
    (re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)"), "ymd"),
    # 05/11/2026, 05-11-2026, 05.11.2026 (Indian order: day first)
    (re.compile(r"(?<!\d)(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?!\d)"), "dmy"),
    # 5 Nov 2026, 05 November 2026, 5-Nov-2026
    (re.compile(r"(?<![A-Za-z\d])(\d{1,2})[\s\-]+([A-Za-z]{3,9})[\s\-,]+(\d{4})(?!\d)"), "dMy"),
    # Nov 5, 2026
    (re.compile(r"(?<![A-Za-z])([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})(?!\d)"), "Mdy"),
]


def _mk(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def find_dates(text: str) -> list[tuple[int, date]]:
    """All dates in `text` as (character offset, date), in order of appearance."""
    out: list[tuple[int, date]] = []
    taken: list[tuple[int, int]] = []
    for pat, kind in _DATE_PATTERNS:
        for m in pat.finditer(text or ""):
            if any(a <= m.start() < b for a, b in taken):
                continue
            g = m.groups()
            d = None
            if kind == "ymd":
                d = _mk(int(g[0]), int(g[1]), int(g[2]))
            elif kind == "dmy":
                d = _mk(int(g[2]), int(g[1]), int(g[0]))
            elif kind == "dMy":
                mon = _MONTHS.get(g[1].lower())
                d = _mk(int(g[2]), mon, int(g[0])) if mon else None
            elif kind == "Mdy":
                mon = _MONTHS.get(g[0].lower())
                d = _mk(int(g[2]), mon, int(g[1])) if mon else None
            if d:
                out.append((m.start(), d))
                taken.append((m.start(), m.end()))
    return sorted(out)


def parse_date(value) -> date | None:
    """Parse one date written in any supported format; None if not a date."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    found = find_dates(str(value))
    return found[0][1] if found else None


def parse_datetime(value: str | None) -> datetime | None:
    """Parse an ISO 8601 timestamp; a value without a timezone is taken as IST."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        d = parse_date(value)
        if not d:
            return None
        dt = datetime(d.year, d.month, d.day)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt


def parse_amount(text: str) -> int | None:
    """'₹ 1,25,000.00' -> 125000. Returns None when no number is present."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return int(round(text))
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)", str(text))
    if not m:
        return None
    try:
        return int(round(float(m.group(1).replace(",", ""))))
    except ValueError:
        return None


# ---------------------------------------------------------------- names
_HONORIFICS = {"mr", "mrs", "ms", "miss", "shri", "sri", "smt", "kumari", "km", "dr", "master", "sh"}


def normalize_name(name: str | None) -> str:
    if not name:
        return ""
    s = re.sub(r"\(.*?\)", " ", str(name))          # drop '(रोहन मेहता)' style additions
    s = re.sub(r"[^A-Za-z\s.]", " ", s).replace(".", " ")
    tokens = [t for t in s.lower().split() if t not in _HONORIFICS]
    return " ".join(tokens)


# ---------------------------------------------------------------- classification
_TYPE_KEYWORDS = {
    "id_card": [
        r"aadh?aa?r", r"आधार", r"permanent account number", r"income tax department",
        r"\bpan\b", r"election commission", r"elector", r"\bepic\b", r"voter",
        r"passport", r"driving licen[cs]e", r"identity card", r"पहचान", r"unique identification",
    ],
    "address_proof": [
        r"electricity bill", r"बिजली", r"water bill", r"gas bill", r"utility bill", r"bill date",
        r"consumer (?:name|no|number)", r"bank statement", r"statement (?:date|period)",
        r"rent agreement", r"telephone bill", r"broadband bill", r"amount due", r"उपभोक्ता",
        r"address proof", r"पता प्रमाण",
    ],
    "salary_slip": [
        r"salary slip", r"pay ?slip", r"वेतन", r"net pay", r"net salary", r"gross (?:earnings|salary|pay)",
        r"employee (?:name|id|code)", r"deductions", r"earnings", r"take home", r"कर्मचारी",
        r"basic (?:pay|salary)?", r"\bhra\b",
    ],
}


def classify_text(text: str) -> tuple[str, dict[str, int]]:
    """Keyword vote. Returns (doc_type, scores)."""
    low = (text or "").lower()
    scores = {t: sum(1 for k in kws if re.search(k, low)) for t, kws in _TYPE_KEYWORDS.items()}
    best = max(scores, key=lambda t: scores[t])
    if scores[best] == 0:
        return "other", scores
    # A bank statement or bill may mention an employer; an ID card may mention an address.
    # Ties are broken by the most specific document family.
    top = [t for t, s in scores.items() if s == scores[best]]
    for pref in ("salary_slip", "address_proof", "id_card"):
        if pref in top:
            return pref, scores
    return best, scores


# ---------------------------------------------------------------- field extraction
_NAME_LABELS = [
    r"name of (?:the )?(?:employee|customer|consumer|account holder|holder)",
    r"employee name", r"consumer name", r"customer name", r"account holder(?:'s)? name",
    r"elector'?s name", r"holder'?s name", r"applicant name", r"\bname\b",
    r"कर्मचारी का नाम", r"उपभोक्ता का नाम", r"नाम",
]
_NOT_SELF = re.compile(r"father|mother|husband|spouse|guardian|पिता|पति|company|employer|bank", re.I)

_DOB_LABEL = re.compile(r"(date of birth|\bdob\b|d\.o\.b|birth date|जन्म तिथि|जन्मतिथि|year of birth)", re.I)
_DOC_DATE_STRONG = re.compile(
    r"(bill date|issue date|date of issue|statement date|statement period|bill period|invoice date|"
    r"pay date|generated on|\bdated\b|बिल दिनांक|जारी करने की तिथि)", re.I)
_DOC_DATE_WEAK = re.compile(r"(\bdate\b|दिनांक)", re.I)
_NOT_DOC_DATE = re.compile(r"(due date|last date|pay by|valid (?:till|upto|until)|expir|अंतिम तिथि)", re.I)
_INCOME_LABELS = [
    (re.compile(r"(net pay|net salary|net amount payable|take home|net monthly (?:income|salary)|शुद्ध वेतन|कुल देय)", re.I), 3),
    (re.compile(r"(monthly income|monthly salary|मासिक आय)", re.I), 2),
    (re.compile(r"(gross (?:earnings|salary|pay)|total earnings|सकल वेतन)", re.I), 1),
]


def _label_value(line: str, label_re: str) -> str | None:
    m = re.search(label_re + r"\s*(?:/[^:：\n]*)?[:：\-]\s*(.+)$", line, re.I)
    return m.group(1).strip() if m else None


def extract_name(text: str) -> str | None:
    lines = (text or "").splitlines()
    for label in _NAME_LABELS:
        for line in lines:
            if _NOT_SELF.search(line.split(":")[0] if ":" in line else line):
                continue
            v = _label_value(line, label)
            if v:
                v = re.split(r"\s{2,}|\||,", v)[0].strip()
                if re.search(r"[A-Za-z]", v):
                    return v
    return None


def extract_dob(text: str) -> date | None:
    lines = (text or "").splitlines()
    for i, line in enumerate(lines):
        if _DOB_LABEL.search(line):
            after = line[_DOB_LABEL.search(line).end():]
            d = parse_date(after) or (parse_date(lines[i + 1]) if i + 1 < len(lines) else None)
            if d:
                return d
    return None


def extract_doc_date(text: str) -> date | None:
    """The issue/bill/statement date of a document (not a date of birth, due date or expiry)."""
    lines = [ln for ln in (text or "").splitlines() if not _DOB_LABEL.search(ln) and not _NOT_DOC_DATE.search(ln)]
    for label in (_DOC_DATE_STRONG, _DOC_DATE_WEAK):
        ds = [d for ln in lines if label.search(ln) for _, d in find_dates(ln)]
        if ds:
            return max(ds)  # 'Statement period: 01/10/2026 to 31/10/2026' -> end date
    # No labelled date: fall back to the latest date on a line that is not a DOB/due date.
    others = [d for ln in lines for _, d in find_dates(ln)]
    return max(others) if others else None


def extract_income(text: str) -> int | None:
    best: tuple[int, int] | None = None  # (priority, amount)
    for line in (text or "").splitlines():
        for label, prio in _INCOME_LABELS:
            m = label.search(line)
            if m:
                amt = parse_amount(line[m.end():])
                if amt and amt > 0 and (best is None or prio > best[0]):
                    best = (prio, amt)
    return best[1] if best else None


def extract_fields(text: str, doc_type: str) -> dict:
    """Fields for one document. Every value is None when not found (never guessed)."""
    dob = extract_dob(text)
    fields = {"name": extract_name(text), "dob": dob.isoformat() if dob else None,
              "doc_date": None, "monthly_income_inr": None}
    if doc_type in ("address_proof", "salary_slip", "other"):
        d = extract_doc_date(text)
        fields["doc_date"] = d.isoformat() if d else None
    if doc_type == "salary_slip":
        fields["monthly_income_inr"] = extract_income(text)
    return fields


def find_ref_ids(text: str) -> list[str]:
    """Candidate case/applicant/document identifiers mentioned in a request, e.g. C0042, A0007."""
    ids = re.findall(r"(?<![A-Za-z0-9])([A-Za-z]{1,4}-?\d{2,8})(?![A-Za-z0-9])", text or "")
    seen: list[str] = []
    for i in ids:
        u = i.upper()
        if u not in seen:
            seen.append(u)
    return seen
