"""Build the README results table and pick 5 wrong examples to explain.

python make_report.py [--base results/base.json] [--ft results/finetuned.json]
Prints markdown you can paste into README.md and saves it to results/report.md.
The 'likely cause' column is a hint from simple text checks; read each post and write your own explanation.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def hint(post: str, field: str, gold, pred) -> str:
    low = post.lower()
    if field == "salary_lpa_max":
        if "₹" in post and "per annum" in low and "lpa" not in low:
            return "salary written in rupees per annum, not LPA (needs conversion)"
        if re.search(r"\d+\.\d+", post):
            return "decimal salary value"
        if gold is None:
            return "salary not given; model invented a number"
        return "salary range: model took the lower bound or a different number"
    if field == "min_experience_years":
        if gold == 0:
            return "fresher wording means 0 years"
        if gold is None:
            return "experience not stated; model guessed"
        return "experience range or Hinglish wording (e.g. 'saal')"
    if field == "location":
        if "hq is in" in low:
            return "two cities mentioned (HQ vs job city)"
        if gold is None:
            return "remote job with no city; model filled one in"
        return "city spelling / alias (e.g. Bangalore vs Bengaluru)"
    if field == "company":
        if gold is None:
            return "company not named (agency / anonymous post)"
        return "company suffix (Pvt Ltd / LLP) copied differently"
    if field == "work_mode":
        return "work mode in Hinglish or indirect wording"
    if field == "role_category":
        return "role title sits between two categories"
    return ""


def fmt(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/base.json")
    ap.add_argument("--ft", default="results/finetuned.json")
    a = ap.parse_args()
    b, f = json.loads(Path(a.base).read_text()), json.loads(Path(a.ft).read_text())
    lines = ["| Model | Valid JSON | Schema valid | Field F1 | Exact match |", "|---|---|---|---|---|"]
    for name, r in (("Base (no fine-tuning)", b), ("Fine-tuned (LoRA)", f)):
        lines.append(f"| {name} | {fmt(r.get('valid_json'))} | {fmt(r.get('schema_valid'))} | "
                     f"{fmt(r['field_f1'])} | {fmt(r['exact_match'])} |")
    lines += ["", "Per-field accuracy:", "", "| Field | Base | Fine-tuned |", "|---|---|---|"]
    for k in f["per_field_accuracy"]:
        lines.append(f"| {k} | {b['per_field_accuracy'][k]:.3f} | {f['per_field_accuracy'][k]:.3f} |")
    lines += ["", "### 5 examples where the fine-tuned model was wrong", ""]
    seen_fields = set()
    picked = []
    for e in f["errors"]:  # prefer different error types
        field = next(iter(e["wrong_fields"]))
        if field not in seen_fields:
            picked.append(e)
            seen_fields.add(field)
        if len(picked) == 5:
            break
    for e in f["errors"]:
        if len(picked) >= 5:
            break
        if e not in picked:
            picked.append(e)
    for i, e in enumerate(picked, 1):
        lines.append(f"**{i}. `{e['id']}`**  ")
        flat = " ".join(e["input"].split())
        lines.append(f"> {flat[:400]}{'...' if len(flat) > 400 else ''}")
        lines.append("")
        for fld, v in e["wrong_fields"].items():
            lines.append(f"- `{fld}`: gold `{v['gold']}`, predicted `{v['pred']}`. "
                         f"Likely cause: {hint(e['input'], fld, v['gold'], v['pred'])}.")
        lines.append("- Why: `<write your own explanation after reading the post>`")
        lines.append("")
    if not f["errors"]:
        lines.append("The fine-tuned model made no errors on this test set.")
    md = "\n".join(lines)
    Path("results").mkdir(exist_ok=True)
    Path("results/report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
