# Section A: Kosh Finance multi-agent loan document checker

A multi-agent system that reads a loan officer's request, finds the case's documents, identifies each
document, reads the key fields, checks them against each other and against the loan rules K01-K07,
and returns **approve**, **reject** or **escalate** with every reason code that applies. If the request is
unclear it asks a question (`needs_clarification`). If the answer is not available it says so and does not
guess (`abstained`).

All companies, people and data here are made up.

## Architecture

```
cases.jsonl ──> orchestrator ──plan──> resolve the case (case_db)
                    │
                    ├─delegate─> classifier_agent ─┐
                    ├─delegate─> extractor_agent  ─┼─ choose and call MCP tools (JSON actions)
                    └─delegate─> verifier_agent   ─┘
                    │                      │
                    │      ┌───────────────┼────────────────┐
                    │   doc_store        case_db         kyc_rules      (3 MCP servers, stdio)
                    │   case_docs        applicant_get   validate_id_format
                    │   doc_get_text     case_get        name_match_score
                    │   product_get      case_history    required_docs
                    │                                    evaluate_rules (K01-K07 engine)
                    ▼
        out/results.jsonl + out/traces/<case_id>.jsonl
```

| Part | What it does |
|---|---|
| `app/agents/orchestrator.py` | Reads the request and makes a plan (1 LLM call). Finds the case ID, decides whether to clarify or abstain, delegates to the 3 sub-agents with JSON handoffs `{from, to, goal, inputs}` and combines the results. |
| `app/agents/classifier.py` | `classifier_agent` lists the case documents, reads them and labels each `id_card`, `address_proof`, `salary_slip` or `other`. |
| `app/agents/extractor.py` | `extractor_agent` reads name, DOB, document date and monthly income from each document. |
| `app/agents/verifier.py` | `verifier_agent` gathers evidence (case, applicant record, history, required docs, name scores, Aadhaar check) and calls the rule engine. |
| `app/agents/base.py` | Shared case notes, the handoff format and the LLM loop. The LLM sees the full catalogue of all 10 tools and picks tools itself. No tool is wired to a case. |
| `mcp_servers/*.py` | The three MCP servers, built with the Python `mcp` package v2 (`MCPServer`, stdio). |
| `core/rules.py` | Rules K01-K07 and the decision as pure functions, used by `kyc_rules`. |
| `core/textparse.py`, `core/masking.py` | Date, amount and name parsing, keyword classification, and Aadhaar detection and redaction. |
| `app/hub.py` | Starts the 3 servers, runs tool calls with one retry and a timeout, and traces every call. |
| `app/trace.py` | Writes one JSONL line per step: `step, agent, event, tool, args, status, latency_ms`. |

### How the LLM and the rules work together

* **The LLM chooses the tools.** Each sub-agent gets all MCP tools and the goal, then replies with JSON
  actions: `{"action":"call_tools","calls":[...]}` or `{"action":"final","result":{...}}`. This JSON protocol
  works with any OpenAI-compatible model, including small local models without native tool calling.
* **Rules are code, not prompts.** K01-K07 and the decision are computed by `kyc_rules.evaluate_rules`, so the
  outcome does not depend on how strong the model is.
* **No guessing.** A value the LLM extracts is kept only if it can be found in the document text. Otherwise
  the deterministic parser's value is used, or `null`.
* **Fallback.** If the LLM is not set, unreachable, returns bad JSON or runs out of budget, each agent
  finishes the job with its deterministic logic. The run still completes and the trace records the LLM error.
* **Budget.** At most 10 LLM calls per case: orchestrator 1, classifier 3, extractor 2, verifier 3. A counter
  enforces the limit, and the number used is written in the trace's `final` step (`llm_calls`).

### Errors

Every tool call is retried once, with a timeout. If an essential tool still fails (for example a document's
text cannot be read), the case is answered `abstained` with the reason. One case failing never stops the run.

### Aadhaar (K07)

A full 12-digit Aadhaar number is detected in two cases: a 4-4-4 grouped number, or 12 contiguous digits next
to an Aadhaar keyword. A 12-digit bank account number on a salary slip is therefore not flagged. Every output,
trace line and note passes through redaction, which replaces any 12-digit sequence with `[AADHAAR-REDACTED]`.
The number never leaves the system.

## Install

Python 3.11.

```bash
cd section_a
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then fill in the values (see below)
```

`.env` (environment variables override it):

| Variable | Meaning | Default if empty |
|---|---|---|
| `DATA_DB` | path of the SQLite file | `data/kosh.db` |
| `DOCS_DIR` | folder of `<doc_id>.txt` files | `data/docs` |
| `LLM_BASE_URL` | OpenAI-compatible base URL, e.g. `http://localhost:11434/v1` for Ollama | no LLM: rule fallback |
| `LLM_API_KEY` | key (any text for Ollama) | `not-needed` |
| `LLM_MODEL` | model name, e.g. `qwen2.5:7b` | no LLM |

### Free local LLM with Ollama

```bash
ollama pull qwen2.5:7b                 # or qwen2.5:3b on a machine with < 16 GB RAM
OLLAMA_CONTEXT_LENGTH=8192 ollama serve
# .env: LLM_BASE_URL=http://localhost:11434/v1  LLM_API_KEY=ollama  LLM_MODEL=qwen2.5:7b
```

## Run

```bash
python -m app.run --input data/sample_cases.jsonl --output out/
```

This writes `out/results.jsonl` (one line per case: `case_id, status, final_answer, citations`) and
`out/traces/<case_id>.jsonl`. `as_of` from the input is used for every time window. The current time is
used only if `as_of` is missing.

`final_answer` contains `decision, reason_codes, doc_types, extracted{name, dob, monthly_income_inr},
missing_docs, officer_note` (100 words or fewer). For `needs_clarification` it also has `question`, and for
`abstained` it has `abstain_reason`. In both cases `decision` is `null`.

## Test

```bash
make test      # unit tests of the rules, parsing and masking
make eval      # runs the 20 test cases and writes eval/results.json
```

On Windows without `make`, run `python -m pytest -q tests` and `python -m eval.run_eval`.

`eval/results.json` holds these metrics, plus per-test details:

| Metric | Definition |
|---|---|
| `answer_accuracy` | status correct, and for answered cases the decision and the full set of reason codes correct |
| `abstain_accuracy` | share of the unclear and unanswerable tests that got exactly the expected status |
| `subagent_accuracy` | the expected sub-agents (and only those) were delegated to |
| `tool_choice_accuracy` | every expected tool was called (a list means any one of those tools) |
| `citation_accuracy` | mean F1 of returned citations against expected citations (both empty counts as 1) |

Extra diagnostics: `doc_type_accuracy`, `extraction_accuracy`, and the maximum and mean LLM calls per case.

### Results

| Run | answer | abstain | sub-agent | tool choice | citation |
|---|---|---|---|---|---|
| Rule fallback only (no LLM) | 1.00 | 1.00 (5/5) | 1.00 | 1.00 | 1.00 |
| With LLM `qwen2.5:7b` (Ollama, local) | `1.00` | `1.00(5/5)` | `1.00` | `1.00` | `1.00` |

With the LLM: 7.15 LLM calls per case on average, at most 9 (limts 10). Document types and extracted fields were also 100% correct ('doc_type_accuracy' and 'extraction_accuracy' = 1.0 in 'eval/results.json'). 'eval/results.json' in this repo is the LLM run.

## Data (`data/`)

Generated by `python data/generate_data.py`, which is fixed-seed and repeatable:

* `kosh.db`: SQLite with `applicants` (210), `cases` (405), `products` (3) and `documents` (162).
  That is 780 rows, using the exact required schema.
* `docs/`: 161 document texts (`<doc_id>.txt`). 23 of them mix Hindi and English: Aadhaar, voter ID,
  electricity bill and salary slip in both scripts. Formats include Aadhaar, PAN, voter ID, electricity and
  water bills, bank statements, payslips and gold valuation certificates.
* `tests/cases.jsonl`: the 20 test cases with expected answers.
* `sample_cases.jsonl`: the same requests in the exact input format.

The 20 tests cover:

* each rule alone: K01-K07
* several codes at once
* a Hinglish request
* names written differently that still match
* a rejection outside the 60-day window
* 2 unclear requests (no case ID; two cases named)
* 3 unanswerable requests (unknown case, a document file that cannot be read, a question about interest rates)

`D0039.txt` is missing on purpose (test T19).

## Assumptions

* Monthly income means the salary slip's **net pay**. Gross is used only when net pay is absent.
* K02 counts rejections decided within 60 days before `as_of`, inclusive. Decisions after `as_of` are ignored.
* K03 uses the newest address proof. An address proof whose date cannot be read also triggers K03, because
  its age cannot be confirmed.
* K04 compares the dates of birth found on the documents with each other.
* K06 compares each document's name with the applicant's registered name in `applicants`.
* An applicant ID in the request is accepted if the applicant has exactly one open case.
* `kyc_rules` has one tool beyond the three required, `evaluate_rules`, so that the whole rule set lives in the
  rules server.
* Citations: the case's document IDs, `cases:<case_id>`, and `cases:<id>` of any earlier case that triggered K02.
