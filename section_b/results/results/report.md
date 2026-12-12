| Model | Valid JSON | Schema valid | Field F1 | Exact match |
|---|---|---|---|---|
| Base (no fine-tuning) | 0.923 | 0.313 | 0.832 | 0.320 |
| Fine-tuned (LoRA) | 1.000 | 1.000 | 1.000 | 1.000 |

Per-field accuracy:

| Field | Base | Fine-tuned |
|---|---|---|
| role_category | 0.470 | 1.000 |
| work_mode | 0.803 | 1.000 |
| company | 0.863 | 1.000 |
| location | 0.827 | 1.000 |
| min_experience_years | 0.913 | 1.000 |
| salary_lpa_max | 0.930 | 1.000 |

### 5 examples where the fine-tuned model was wrong

The fine-tuned model made no errors on this test set.