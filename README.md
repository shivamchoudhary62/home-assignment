# Digital Darwin home assignment

| Folder | Contents |
|---|---|
| [`section_a/`](section_a/README.md) | Multi-agent loan document checker: 3 MCP servers (Python `mcp` 2.x, stdio), an orchestrator with 3 sub-agents, made-up SQLite data and documents, 20 test cases, and `make eval` |
| [`section_b/`](section_b/README.md) | Job-post normalisation: synthetic dataset, LoRA fine-tuning on a T4, `predict.py`, evaluation, RoPE from scratch (`scratch.py`) and `answers.md` |

* Section C (system design) is submitted separately as a Word file.
* Fine-tuned model on Hugging Face: https://huggingface.co/shivam627/qwen3-1.7b-jobpost-lora

All companies, people and data in this repository are made up. Python 3.11. Every section has its own
`requirements.txt` with exact versions and a `.env.example` (variable names only).
