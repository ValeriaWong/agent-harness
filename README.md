# agent-harness

Ensemble agent harness for the Kaggle competition **Google — Agent Harness
on Physical-Engineering's Last Exam** (Stage 1). Solo entry, Kaggle
account `ValeriaWong`.

## Design (single-model ensemble)

Stage 2 runs one harness calling one declared `google-cloud` model, so the
ensemble is **single-model**: multiple trajectories, strategies and
verifiers all call the same declared model. Cross-model ensembling is a
dev-only tool (rubric criterion 3), not part of the submitted harness.

| Piece | What it does |
|---|---|
| **E1 — multi-strategy trajectories** (N=3, `ENSEMBLE_N`) | Same task, independent trajectories, no shared reasoning. T-A direct (plan → execute → verify), T-B code-first (every number derived by code before prose), T-C constraints-first (hard constraints with margin, then optimize). Each writes to its own scratch dir. |
| **E2 — independent verifiers** | 3 checkers, each a fresh conversation seeing only the task + deliverables, never worker reasoning: C-num (recomputes every number, unit checks), C-clause (every constraint + standard clause), C-complete (deliverables exist, formats open, final message consistent). Any FAIL feeds a fix round (max 2). |
| **E3 — aggregation by task type** | `checks`: key values extracted per trajectory, ≥2 agreeing within tolerance → majority; total disagreement → referee pass. Code deliverables (`solution.py`, IFC): self-checks pick the most-passing. `rubric`: N drafts scored by an internal rubric call, best picked. `checks-judge`: hybrid. |
| **E4 — cost governor** | Early-stop: T-A and T-B agreeing on all key values skips T-C. Per-type defaults (`checks` N=3, `rubric` N=2 drafts + 3 checkers, small tasks N=1). Per-task token/time budgets; all usage logged as JSON for the score-vs-cost plot. |

## Base and grafts

* **Base: `plan-verify`** (`ple/sample_submissions/plan-verify/serve.py`,
  Apache-2.0, Google) — planner → worker → verifier loop, time budgeting,
  verify-and-fix rounds. `serve.py` keeps its loop verbatim and extends it.
* **MCP layer: `custom-openai`** (`ple/sample_submissions/custom-openai/`,
  Apache-2.0, Google) — `mcp_tools.py` carries its `MCPServer`,
  `mcp_find`/`mcp_call`, direct-vs-catalog tool exposure and tool search;
  `serve.py` carries its context compaction (`COMPACT_AT_TOKENS`,
  notes-based summary). Needed for the 12 world/MCP rubric tasks.
* **`taskbridge.py`** is copied verbatim (shared protocol implementation).

Full design, cost model, ablations and schedule: see
[`stage1-plan.md`](../stage1-plan.md) (the spec this repo implements).

## Files

| File | Purpose |
|---|---|
| `serve.py` | Harness entry: plan-verify loop + MCP dispatch + compaction + ensemble orchestration (`solve`) |
| `ensemble.py` | E1–E4 pure logic: strategies, checkers, aggregation, governor, task-type table (unit-tested, no API calls) |
| `mcp_tools.py` | Grafted MCP layer (server client, `mcp_find`/`mcp_call`, tool search) |
| `taskbridge.py` | Serve protocol (verbatim from `plan-verify`) |
| `submission.yaml` | Declared model (`google-cloud/gemini-3.8-flash` default), install/serve, env |
| `requirements.txt` | `openai`, `websockets` (pinned, as in the samples) |
| `tests/` | Unit tests (stdlib `unittest`, no model calls, no Docker) |

## Configuration

| Env | Default | Meaning |
|---|---|---|
| `ENSEMBLE_N` | `3` | Max trajectories per task (1–3) |
| `COMPACT_AT_TOKENS` | `150000` | Prompt-token threshold for compaction (use `90000` for gpt-oss-120b) |
| `MAX_OUTPUT_TOKENS` | `32000` | Max completion tokens per call |
| `REASONING_EFFORT` | `high` (`max` for Claude/GLM/GPT-6/DeepSeek-V4) | Reasoning level |

## Running

```bash
# submission.yaml only, no Docker
uv run python -m kit validate .
# full check (needs Docker) + dev-set run (needs Docker + gated dataset)
uv run python -m kit check .
uv run python eval/run.py .            # from the ple/ checkout
```

Unit tests (no API key, no Docker):

```bash
python3 -m unittest discover -s tests -v
```

## Status (2026-11-19)

* v1 scaffold: harness + ensemble + MCP graft implemented, unit-tested on
  CPU, `kit validate` passes.
* **Blocked:** Docker host (ModelScope CPU probe G-039 pending; Allen's
  desktop offered as host), gated HF dataset (Allen does it 2026-11-20),
  target `model_api` + budget decision (after the $0 pilot).
* Not yet run: pilot (1–2 tasks), ablations, cross-model comparison,
  full 29-task run, `kit check`, writeup, submission.

## License

Apache-2.0. See `LICENSE`.
