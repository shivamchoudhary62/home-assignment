"""Upload the trained LoRA adapter to the Hugging Face Hub.

Log in first (Colab: `from huggingface_hub import login; login()` with a WRITE token), then:
python upload_to_hf.py --folder outputs/qwen3-1.7b-jobpost-lora --repo <HF_USERNAME>/qwen3-1.7b-jobpost-lora
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

CARD = """---
base_model: {base}
library_name: peft
tags: [lora, json-extraction, job-posts, india, hinglish]
---
# Job-post normalisation LoRA adapter

A LoRA adapter for **{base}** that turns an Indian job post (80-200 words, some Hinglish, salaries in LPA)
into JSON with `role_category`, `work_mode`, `company`, `location`, `min_experience_years` and
`salary_lpa_max` (null when a field is not in the post).

Trained on synthetic, made-up job posts (no real companies) with LoRA r={r}, alpha={alpha} on a free T4 GPU (fp16).

## Use
```bash
python predict.py --model-dir {repo} --input test.jsonl --output preds.jsonl
```
(`predict.py` is in the project repository; it loads the base model, applies this adapter and merges it.)

## Test-set results (200 rows)
{table}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--repo", required=True, help="<HF_USERNAME>/<repo-name>")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    folder = Path(a.folder)
    cfg = json.loads((folder / "adapter_config.json").read_text())
    table = "(see the project README)"
    base_r, ft_r = Path("results/base.json"), Path("results/finetuned.json")
    if base_r.exists() and ft_r.exists():
        b, f = json.loads(base_r.read_text()), json.loads(ft_r.read_text())
        table = ("| model | valid JSON | field F1 | exact match |\n|---|---|---|---|\n"
                 f"| base | {b.get('valid_json')} | {b['field_f1']} | {b['exact_match']} |\n"
                 f"| fine-tuned | {f.get('valid_json')} | {f['field_f1']} | {f['exact_match']} |")
    (folder / "README.md").write_text(CARD.format(base=cfg["base_model_name_or_path"], r=cfg.get("r"),
                                                  alpha=cfg.get("lora_alpha"), repo=a.repo, table=table))
    api = HfApi()
    api.create_repo(a.repo, exist_ok=True, private=a.private)
    api.upload_folder(folder_path=str(folder), repo_id=a.repo, ignore_patterns=["checkpoints/*", "checkpoints"])
    print(f"uploaded: https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
