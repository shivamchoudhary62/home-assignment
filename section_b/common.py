"""Prompt, output schema and JSON parsing shared by train.py, predict.py and evaluate.py."""
from __future__ import annotations

import json
import re

FIELDS = ["role_category", "work_mode", "company", "location", "min_experience_years", "salary_lpa_max"]
ROLE_CATEGORIES = ["software_engineering", "data_ai", "product", "design", "sales", "marketing", "operations",
                   "finance_hr"]
WORK_MODES = ["onsite", "hybrid", "remote"]

SYSTEM_PROMPT = (
    "You convert an Indian job post into JSON. Reply with one JSON object only, with exactly these keys:\n"
    f"role_category: one of {', '.join(ROLE_CATEGORIES)}\n"
    "work_mode: one of onsite, hybrid, remote\n"
    "company: company name as written, or null\n"
    "location: city of the job as written, or null\n"
    "min_experience_years: minimum years of experience as a number (0 for freshers), or null\n"
    "salary_lpa_max: the highest salary in lakhs per annum (LPA) as a number, or null\n"
    "Use null for any field that is not in the post."
)


def build_messages(post: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": post.strip()}]


def target_text(output: dict) -> str:
    """The exact assistant reply the model is trained to produce."""
    return json.dumps({k: output.get(k) for k in FIELDS}, ensure_ascii=False)


def prompt_text(tokenizer, post: str) -> str:
    """Chat-formatted prompt ending where the assistant's answer starts (thinking disabled for Qwen3)."""
    try:
        return tokenizer.apply_chat_template(build_messages(post), tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except Exception:  # templates without a system role (e.g. some Gemma versions)
        msgs = [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + post.strip()}]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def parse_output(raw: str) -> tuple[dict, bool, bool]:
    """Parse a generation. Returns (normalised output, json_valid, schema_valid).

    json_valid: the reply contains a parseable JSON object.
    schema_valid: it has exactly the six keys with allowed values/types.
    """
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    raw = re.sub(r"```(?:json)?", "", raw)
    obj = None
    start = raw.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(raw)):
            if raw[i] == "{":
                depth += 1
            elif raw[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(raw[start: i + 1])
                    except json.JSONDecodeError:
                        obj = None
                    break
    if not isinstance(obj, dict):
        return {k: None for k in FIELDS}, False, False
    out = {k: normalise_value(k, obj.get(k)) for k in FIELDS}
    schema_ok = set(obj) == set(FIELDS) and all(
        obj.get(k) is None or out[k] is not None for k in FIELDS)
    return out, True, schema_ok


def normalise_value(field: str, v):
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a", "not mentioned")):
        return None
    if field == "role_category":
        v = str(v).strip().lower().replace(" ", "_").replace("-", "_")
        return v if v in ROLE_CATEGORIES else None
    if field == "work_mode":
        v = str(v).strip().lower().replace("-", "").replace(" ", "")
        v = {"onsite": "onsite", "office": "onsite", "wfo": "onsite", "hybrid": "hybrid", "remote": "remote",
             "wfh": "remote"}.get(v, v)
        return v if v in WORK_MODES else None
    if field in ("min_experience_years", "salary_lpa_max"):
        if isinstance(v, bool):
            return None
        if isinstance(v, (int, float)):
            return int(v) if float(v).is_integer() else float(v)
        m = re.search(r"\d+(?:\.\d+)?", str(v))
        if not m:
            return None
        x = float(m.group())
        return int(x) if x.is_integer() else x
    return str(v).strip() or None


def values_equal(field: str, gold, pred) -> bool:
    if gold is None or pred is None:
        return gold is None and pred is None
    if field in ("min_experience_years", "salary_lpa_max"):
        try:
            return abs(float(gold) - float(pred)) < 1e-6
        except (TypeError, ValueError):
            return False
    return str(gold).strip().lower() == str(pred).strip().lower()
