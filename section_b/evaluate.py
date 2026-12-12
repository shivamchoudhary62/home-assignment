"""Score predictions against gold labels.

python evaluate.py --gold data/test.jsonl --pred preds.jsonl [--name finetuned] [--out results/finetuned.json]

Metrics
  valid_json   share of generations that contain a parseable JSON object (from <pred>.raw.jsonl)
  schema_valid share with exactly the six keys and allowed values
  field_f1     micro F1 over the six fields; a field counts as predicted when it is not null.
               TP = predicted and equal to gold; FP = predicted but wrong (or gold is null);
               FN = gold not null and prediction wrong or null
  exact_match  share of rows where all six fields equal the gold
  per_field_accuracy  per field (null == null counts as correct)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import FIELDS, values_equal


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(gold_rows, pred_rows, raw_rows=None) -> dict:
    preds = {r["id"]: r.get("output") or {} for r in pred_rows}
    tp = fp = fn = exact = 0
    per_field = {f: 0 for f in FIELDS}
    errors = []
    for g in gold_rows:
        gold, pred = g["output"], preds.get(g["id"], {})
        all_ok = True
        wrong = {}
        for f in FIELDS:
            gv, pv = gold.get(f), pred.get(f)
            ok = values_equal(f, gv, pv)
            per_field[f] += ok
            if pv is not None and ok:
                tp += 1
            if pv is not None and not ok:
                fp += 1
            if gv is not None and not ok:
                fn += 1
            if not ok:
                all_ok = False
                wrong[f] = {"gold": gv, "pred": pv}
        exact += all_ok
        if not all_ok:
            errors.append({"id": g["id"], "input": g["input"], "wrong_fields": wrong})
    n = len(gold_rows)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    res = {
        "n": n,
        "field_precision": round(prec, 4), "field_recall": round(rec, 4),
        "field_f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        "exact_match": round(exact / n, 4),
        "per_field_accuracy": {f: round(per_field[f] / n, 4) for f in FIELDS},
    }
    if raw_rows is not None:
        raw = {r["id"]: r for r in raw_rows}
        res["valid_json"] = round(sum(raw.get(g["id"], {}).get("json_valid", False) for g in gold_rows) / n, 4)
        res["schema_valid"] = round(sum(raw.get(g["id"], {}).get("schema_valid", False) for g in gold_rows) / n, 4)
    else:
        res["valid_json"] = None
    res["errors"] = errors
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--name", default="model")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    raw_path = a.pred.with_suffix(".raw.jsonl")
    res = score(load_jsonl(a.gold), load_jsonl(a.pred), load_jsonl(raw_path) if raw_path.exists() else None)
    res["name"] = a.name
    summary = {k: v for k, v in res.items() if k != "errors"}
    print(json.dumps(summary, indent=2))
    print(f"rows with at least one wrong field: {len(res['errors'])}")
    out = a.out or Path("results") / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
