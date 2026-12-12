| Model | Valid JSON | Schema valid | Field F1 | Exact match |
|---|---|---|---|---|
| Base (no fine-tuning) | 0.935 | 0.265 | 0.892 | 0.575 |
| Fine-tuned (LoRA) | 1.000 | 1.000 | 1.000 | 1.000 |

Per-field accuracy:

| Field | Base | Fine-tuned |
|---|---|---|
| role_category | 0.685 | 1.000 |
| work_mode | 0.890 | 1.000 |
| company | 0.910 | 1.000 |
| location | 0.930 | 1.000 |
| min_experience_years | 0.910 | 1.000 |
| salary_lpa_max | 0.890 | 1.000 |

### 5 examples where the fine-tuned model was wrong

The fine-tuned model made no errors on this test set.