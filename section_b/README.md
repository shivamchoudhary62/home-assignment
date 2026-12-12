# Section B: fine-tuning a small model for job-post normalisation

**Input:** an Indian job post of 80-200 words, partly in Hinglish, with salaries in LPA.

**Output:** JSON with these six fields:

* `role_category`: one of 8 labels
* `work_mode`: `onsite`, `hybrid` or `remote`
* `company`
* `location` (city)
* `min_experience_years` (number)
* `salary_lpa_max` (number)

Any field that is not in the post is `null`.

* **Base model:** `Qwen/Qwen3-1.7B`, from the allowed list, with thinking mode turned off.
* **Method:** LoRA (r = 16, alpha = 32, dropout 0.05) on q, k, v, o, gate, up and down, trained in fp16 on a
  free Colab T4.
* **Fine-tuned adapter:** https://huggingface.co/shivam627/qwen3-1.7b-jobpost-lora

## Files

| File | Purpose |
|---|---|
| `data/generate_dataset.py` | makes the synthetic dataset (fixed seed, repeatable) |
| `data/train.jsonl`, `val.jsonl`, `test.jsonl` | 1,500 / 200 / 200 rows: `{"id", "input", "output"}` |
| `data/review_sample.csv` | the 100 rows checked by hand, with `ok` and `comment` columns |
| `common.py` | prompt, output schema, JSON parsing and normalisation (shared by all scripts) |
| `train.py` | LoRA fine-tuning; saves the adapter, `loss_curve.png` and `training_log.json` |
| `predict.py` | `python predict.py --model-dir <folder or HF repo> --input test.jsonl --output preds.jsonl` |
| `evaluate.py` | valid JSON share, field F1, exact match, per-field accuracy and the list of errors |
| `make_report.py` | builds the results table below and picks 5 wrong examples |
| `upload_to_hf.py` | uploads the adapter and a model card to Hugging Face |
| `colab_train.ipynb` | the whole flow on a free T4, from top to bottom |
| `scratch.py` | `apply_rope(x, positions, base=10000)` from scratch (34 lines, plain PyTorch) |
| `tests/test_scratch.py` | RoPE tests, including an exact match with Hugging Face's Llama RoPE |
| `answers.md` | answers to Q1-Q4 with the working |

## Install

Python 3.11 locally. On Colab, use the runtime's own Python and torch.

```bash
cd section_b
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests            # RoPE tests
```

On Colab, keep Colab's CUDA build of torch and install the rest:
`grep -v '^torch==' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt`.

## How the data was made

1. **Generator.** `data/generate_dataset.py` writes each post from random choices:
   * a role from 8 categories, with 6-9 job titles each
   * a work mode, a city and an invented company name (random prefix + suffix, so no real company is used)
   * experience and a salary range
   * 3-6 duties, skills, requirements, perks and an apply line

   The label is built from the same random choices, so it is correct by construction. That keeps label noise
   out of training. Of the posts, 1,900 are unique; they are split into 1,500 train, 200 validation and 200 test.
2. **Variety.** Two layouts: a paragraph, or sections with bullet points. Posts are 81-178 words, 125 on average.

   94% of posts contain at least one Hinglish sentence ("Kam se kam 4 saal ka experience chahiye", "15 se 18 lakh per annum",
   "Hafte mein 2 din office, baaki ghar se"). Salaries are written in about 10 ways, including ranges,
   "up to", `L`, decimals such as `4.5 LPA`, and rupees per annum such as `₹12,00,000 - ₹18,00,000`.

   Hard cases are included on purpose:
   * the HQ city differs from the job city
   * a remote job with or without a city
   * an anonymous company ("Our client…")
   * freshers (0 years)
   * missing experience or salary
   * extra numbers that are not labels (team size, founding year, interview rounds, notice period)

   `null` shares in train: company 10%, location 19%, experience 10%, salary 16%. Labels are balanced:
   167-209 rows per role category; work mode is about 40% onsite, 40% hybrid and 20% remote.
3. **Hand check.** I read 100 random training rows (`data/review_sample.csv`) and compared each post with its
   label. Result: `100`/100 correct. `All 100 labels matched the posts`.
4. **Limitation.** Template data is cleaner than real posts. To reduce this, the templates mix layouts,
   languages and distracting numbers, and the test set uses the same generator with a different random draw (no test post appears in train).

## How the models were tested

Both models are tested **the same way**, with the same script and the same 200 test rows:

* the same prompt (`common.SYSTEM_PROMPT` with the post)
* the chat template with thinking turned off
* greedy decoding with at most 160 new tokens

```bash
# base model, no fine-tuning
python predict.py --model-dir Qwen/Qwen3-1.7B --input data/test.jsonl --output results/base_preds.jsonl
python evaluate.py --gold data/test.jsonl --pred results/base_preds.jsonl --name base

# fine-tuned model, downloaded from Hugging Face (proves the uploaded adapter works)
python predict.py --model-dir shivam627/qwen3-1.7b-jobpost-lora --input data/test.jsonl --output results/finetuned_preds.jsonl
python evaluate.py --gold data/test.jsonl --pred results/finetuned_preds.jsonl --name finetuned
python make_report.py
```

On Hugging Face: after uploading, I cleared the local cache. `predict.py` then downloaded the adapter from the
Hub repo, read the base model name from `adapter_config.json`, loaded the base model, applied the adapter and
merged it. That run produced the fine-tuned numbers below.

**Metrics** (`evaluate.py`):

* **Valid JSON:** share of replies that contain a parseable JSON object.
* **Schema valid:** the reply also has exactly the six keys with allowed values.
* **Field F1:** micro F1 over the six fields. A non-null prediction is a true positive when it equals the
  gold value, otherwise a false positive. A gold value that was not predicted correctly is a false negative.
  Text is compared ignoring case; numbers are compared exactly.
* **Exact match:** all six fields correct.

## Results (test set, 200 rows)

| Model | Valid JSON | Schema valid | Field F1 | Exact match |
|---|---|---|---|---|
| Base `Qwen/Qwen3-1.7B` (no fine-tuning) | 0.935 | 0.265 | 0.892 | 0.575 |
| Fine-tuned (LoRA, downloaded from Hugging Face) | 1.000 | 1.000 | 1.000 | 1.000 |

Per-field accuracy:

| Field | Base | Fine-tuned |
|---|---|---|
| role_category | 0.685 | 1.000 |
| work_mode | 0.890 | 1.000 |
| company | 0.910 | 1.000 |
| location | 0.930 | 1.000 |
| min_experience_years | 0.910 | 1.000 |
| salary_lpa_max | 0.890 | 1.000 |

**How to read these numbers.** The fine-tuned model is correct on every field of all 200 test rows.
The test posts are new random draws (no test post appears in training), but they come from the same
templates as the training data. So this result shows the model learned the task and this writing style.
It is an upper bound: real job posts are messier, and accuracy on them would be lower.
The base model's weakest field is `role_category` (0.685): it does not know our 8 category names.
Its replies were usually valid JSON (0.935), but only 0.265 followed the exact schema.

Loss curve: `results/loss_curve.png`. The training log is in `results/training_log.json`.

![loss curve]( results\results\loss_curve.png )

### 5 examples where the model was wrong

`The fine-tuned model made no errors on this test set.`

## Training settings

| Setting | Value |
|---|---|
| GPU / precision | free Colab T4, fp16 (no bf16), gradient checkpointing |
| LoRA | r = 16, alpha = 32, dropout 0.05, targets q, k, v, o, gate, up, down |
| Optimiser | AdamW, learning rate 2e-4, cosine schedule, 5% warm-up |
| Batch | 8 × 2 gradient accumulation = 16; 2 epochs (about 188 steps) |
| Loss | only on the JSON answer tokens (prompt tokens masked) |
| Max length | 640 tokens (no training row is longer) |

## RoPE from scratch

`scratch.apply_rope(x, positions, base=10000)` uses the rotate-half layout: dimension i is paired with
i + head_dim/2 at frequency base^(−2i/head_dim). Positions can have shape `(seq,)` or `(batch, seq)`.

The maths runs in float32 and the result is cast back, so the output has x's shape and dtype. Tests
(`python -m pytest -q tests`) check:

* agreement with a slow per-pair reference, for both position shapes and a custom base
* position 0 leaves x unchanged
* the vector norm is preserved
* the relative-position property: q·k depends only on the distance between positions
* an exact match with Hugging Face's `LlamaRotaryEmbedding` and `apply_rotary_pos_emb`
