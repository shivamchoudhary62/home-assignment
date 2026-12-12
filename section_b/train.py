"""LoRA fine-tuning for job-post normalisation (free Colab/Kaggle T4, fp16).

python train.py --model Qwen/Qwen3-1.7B --out outputs/qwen3-1.7b-jobpost-lora

The loss is computed only on the assistant's JSON answer (prompt tokens are masked with -100).
Saves the LoRA adapter + tokenizer, loss_curve.png and training_log.json in --out.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from common import prompt_text, target_text


class JobPostDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_len: int):
        self.items = []
        dropped = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            p_ids = tokenizer(prompt_text(tokenizer, row["input"]), add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(target_text(row["output"]) + (tokenizer.eos_token or ""),
                              add_special_tokens=False)["input_ids"]
            if len(p_ids) + len(t_ids) > max_len:
                dropped += 1
                continue
            self.items.append({"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids})
        print(f"{path.name}: {len(self.items)} examples ({dropped} longer than {max_len} tokens dropped)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id: int):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):  # right padding for training
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
    return collate


def plot_loss(log_history: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = [(h["step"], h["loss"]) for h in log_history if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    plt.figure(figsize=(7, 4))
    if tr:
        plt.plot(*zip(*tr), label="train loss")
    if ev:
        plt.plot(*zip(*ev), marker="o", label="validation loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title("LoRA fine-tuning: job-post normalisation")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="outputs/qwen3-1.7b-jobpost-lora")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=-1, help="for quick smoke tests")
    a = ap.parse_args()

    set_seed(a.seed)
    random.seed(a.seed)
    cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if cuda else torch.float32)
    model.config.use_cache = False
    if hasattr(model, "activation_checkpointing_enable"):  # transformers >= 5.x name
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    for p in model.parameters():  # fp16 base weights, fp32 trainable adapter weights (needed for fp16 AMP)
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_ds = JobPostDataset(Path(a.train), tokenizer, a.max_len)
    val_ds = JobPostDataset(Path(a.val), tokenizer, a.max_len)
    steps_per_epoch = math.ceil(len(train_ds) / (a.batch_size * a.grad_accum))
    eval_every = max(10, steps_per_epoch // 4)
    total_steps = a.max_steps if a.max_steps > 0 else math.ceil(steps_per_epoch * a.epochs)

    args = TrainingArguments(
        output_dir=str(Path(a.out) / "checkpoints"),
        num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * total_steps)), weight_decay=0.0,
        fp16=cuda, bf16=False,  # T4 has no bf16
        logging_steps=5, eval_strategy="steps", eval_steps=eval_every,
        save_strategy="no", report_to="none", seed=a.seed,
        dataloader_num_workers=2 if cuda else 0, remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=make_collator(tokenizer.pad_token_id))
    trainer.train()
    final_eval = trainer.evaluate()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    plot_loss(trainer.state.log_history, out / "loss_curve.png")
    (out / "training_log.json").write_text(json.dumps({
        "args": vars(a), "final_eval": final_eval, "log_history": trainer.state.log_history,
        "train_examples": len(train_ds), "val_examples": len(val_ds),
    }, indent=2), encoding="utf-8")
    print(f"saved adapter, loss_curve.png and training_log.json to {out}")


if __name__ == "__main__":
    main()
