"""Run a model (base or fine-tuned LoRA adapter) on job posts.

python predict.py --model-dir <folder or Hugging Face repo> --input test.jsonl --output preds.jsonl

--model-dir can be a base model (e.g. Qwen/Qwen3-1.7B), a merged model, or a LoRA adapter folder/repo
(detected by adapter_config.json; the base model named inside it is loaded automatically).
Writes one line per input row, in the same order: {"id": ..., "output": {...}}.
Also writes <output>.raw.jsonl with the raw generations and validity flags (used by evaluate.py).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import parse_output, prompt_text


def is_adapter(model_dir: str) -> tuple[bool, str | None]:
    local = Path(model_dir) / "adapter_config.json"
    if local.is_file():
        return True, json.loads(local.read_text())["base_model_name_or_path"]
    if not Path(model_dir).exists():
        try:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(model_dir, "adapter_config.json", token=os.environ.get("HF_TOKEN"))
            return True, json.loads(Path(path).read_text())["base_model_name_or_path"]
        except Exception:  # noqa: BLE001 - not an adapter repo
            pass
    return False, None


def load(model_dir: str, base_override: str | None = None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32  # T4: fp16, never bf16
    adapter, base = is_adapter(model_dir)
    base = base_override or base
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)  # adapters are saved with their tokenizer
    except Exception:  # noqa: BLE001 - adapter folder/repo without tokenizer files
        tokenizer = AutoTokenizer.from_pretrained(base)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base if adapter else model_dir, dtype=dtype).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, model_dir)
        model = model.merge_and_unload()
    model.eval()
    return model, tokenizer, device


@torch.no_grad()
def generate(model, tokenizer, device, posts: list[str], batch_size: int, max_new_tokens: int) -> list[str]:
    outs = []
    for i in range(0, len(posts), batch_size):
        prompts = [prompt_text(tokenizer, p) for p in posts[i: i + batch_size]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tokenizer.decode(row, skip_special_tokens=True))
        print(f"  generated {min(i + batch_size, len(posts))}/{len(posts)}", flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-model", default=None, help="override the base model of an adapter")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (quick checks)")
    a = ap.parse_args()

    rows = [json.loads(line) for line in Path(a.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    if a.limit:
        rows = rows[: a.limit]
    model, tokenizer, device = load(a.model_dir, a.base_model)
    raws = generate(model, tokenizer, device, [r["input"] for r in rows], a.batch_size, a.max_new_tokens)

    out_path = Path(a.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_path.with_suffix(".raw.jsonl")
    with open(out_path, "w", encoding="utf-8") as f, open(raw_path, "w", encoding="utf-8") as fr:
        for row, raw in zip(rows, raws):
            parsed, json_ok, schema_ok = parse_output(raw)
            f.write(json.dumps({"id": row["id"], "output": parsed}, ensure_ascii=False) + "\n")
            fr.write(json.dumps({"id": row["id"], "raw": raw, "json_valid": json_ok, "schema_valid": schema_ok},
                                ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} predictions to {out_path} (raw generations: {raw_path})")


if __name__ == "__main__":
    main()
