# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ensemble layer (E1-E4) for the agent-harness Stage 1 entry.

Design source: `stage1-plan.md` section 4 (the single source of truth for
this design). This module holds the pure logic -- no model calls, no
`taskbridge` session -- so it is unit-testable on CPU with no API key:

* E1 -- multi-strategy trajectories (T-A direct, T-B code-first,
  T-C constraints-first).
* E2 -- independent checkers (C-num numeric, C-clause constraint,
  C-complete completeness). Each checker sees only the task instruction
  plus the deliverables, never the worker's reasoning.
* E3 -- aggregation per task type (majority vote for `checks`, internal
  rubric scoring for `rubric`, hybrid for `checks-judge`).
* E4 -- cost governor (early-stop when T-A and T-B agree, per-type
  trajectory counts, per-task token/time budgets, usage logging for the
  score-vs-cost plot).

Stage 2 runs one harness calling one declared `google-cloud` model, so the
submitted ensemble is a single-model ensemble: every trajectory, checker
and aggregation call uses the same declared model. Cross-model comparison
is a dev-only tool (rubric criterion 3) and is not part of this module.
"""

import json
import os
import re

# Default trajectory count; `ENSEMBLE_N` in submission.yaml `env:` overrides.
ENSEMBLE_N = int(os.environ.get("ENSEMBLE_N", "3"))

# Reserve this share of the task's time for aggregation + finalization.
AGGREGATE_SHARE = 0.15
# A fix round wraps up this long before the trajectory's slice ends.
FIX_WRAP_SEC = 240
# A check or fix step starts only with this long to work before its wrap-up.
MIN_STEP_SEC = 120

# ---------------------------------------------------------------------------
# E1 -- strategies
# ---------------------------------------------------------------------------

STRATEGIES = {
    "A": {
        "name": "direct",
        "title": "T-A direct",
        "prompt": (
            "Follow the plan directly: execute each step, verify each"
            " deliverable as you go, and write the deliverables."
        ),
    },
    "B": {
        "name": "code-first",
        "title": "T-B code-first",
        "prompt": (
            "Code-first: derive EVERY number by running Python in the"
            " container before writing any prose. Build spreadsheets with"
            " code (openpyxl/pandas) and drawings/IFC models with code; do"
            " not type a number into a deliverable by hand. This is the"
            " primary path for calculation-heavy tasks."
        ),
    },
    "C": {
        "name": "constraints-first",
        "title": "T-C constraints-first",
        "prompt": (
            "Constraints-first: enumerate EVERY hard constraint and"
            " applicable standard clause from the task before designing"
            " anything, and satisfy each with margin. A hard-constraint"
            " breach caps the item at 0.4, so constraints outrank the design"
            " objective. Only after all constraints hold, optimize the"
            " design objective against the naive baseline."
        ),
    },
}

# ---------------------------------------------------------------------------
# E3 -- task types (from ple/eval/dev_set.yaml; 29 public dev tasks)
# ---------------------------------------------------------------------------
# Grading totals: checks 12 / rubric 14 / checks-judge 3. Stage 2 hidden
# tasks are not in this table; `detect_task_type` falls back to heuristics
# for them.

DEV_TASK_GRADING = {
    "data-hall-mep-routing": "checks",
    "fire-test-validation-memo": "rubric",
    "data-hall-mep-routing-offset": "checks",
    "eor-review-corrections": "checks-judge",
    "foundation-strategy": "checks-judge",
    "landscape-sheet-revision": "rubric",
    "data-center-site-model": "checks",
    "engineers-estimate-check": "rubric",
    "footing-settlement-verification": "rubric",
    "solar-supplemental-review": "rubric",
    "solar-witness-test-package": "rubric",
    "frame-extension-method": "checks",
    "fire-solve-convergence": "rubric",
    "les-mesh-resolution": "rubric",
    "mv-conveyance-study": "checks",
    "data-hall-device-takeoff": "checks",
    "division-26-specifications": "checks",
    "heat-rejection-life-cycle-cost": "checks",
    "cooling-water-flush-plan": "checks",
    "wind-diaphragm-shear": "checks",
    "seismic-diaphragm-shear": "checks",
    "roof-deck-design": "checks",
    "fill-compaction-acceptance": "rubric",
    "shoring-design-verification": "rubric",
    "emergency-spillway-check": "rubric",
    "pre-application-capacity-response": "rubric",
    "permission-to-operate-memo": "rubric",
    "backfeed-energization-reply": "rubric",
    "lv-cable-sizing": "checks-judge",
}


def detect_task_type(instruction):
  """Detects the grading type (`checks` / `rubric` / `checks-judge`).

  1. If the instruction names one of the 29 public dev tasks, the
     `dev_set.yaml` table decides.
  2. Otherwise keyword heuristics on the instruction text.
  3. Default `checks-judge`: its hybrid aggregation handles both parts.

  Args:
    instruction: Task instruction text.

  Returns:
    One of `"checks"`, `"rubric"`, `"checks-judge"`.
  """
  text = instruction or ""
  for task_id, grading in DEV_TASK_GRADING.items():
    if task_id in text:
      return grading
  low = text.lower()
  memo_words = (
      "memo", "memorandum", "report", "narrative", "letter", "response",
      "review", "assessment", "evaluation",
  )
  calc_words = (
      "calculate", "compute", "verify", "check", "sizing", "capacity",
      "load", "demand", "ampacity", "voltage drop", "settlement",
  )
  memo = sum(w in low for w in memo_words)
  calc = sum(w in low for w in calc_words)
  if memo > 0 and calc == 0:
    return "rubric"
  if calc > 0 and memo == 0:
    return "checks"
  return "checks-judge"


def trajectory_count(task_type, instruction_len=0, n=None):
  """Returns how many trajectories to run for this task (E4 defaults).

  Per-type defaults from the plan: `checks` N=3 trajectories, `rubric`
  N=2 drafts + 3 checkers, cheap/small tasks N=1. A task is treated as
  small when its instruction is very short (<1500 characters).

  Args:
    task_type: One of `"checks"`, `"rubric"`, `"checks-judge"`.
    instruction_len: Length of the task instruction in characters.
    n: Explicit override (from `ENSEMBLE_N`); clamped to 1..3.

  Returns:
    Trajectory count (1, 2 or 3).
  """
  if n is not None:
    return max(1, min(3, int(n)))
  if instruction_len and instruction_len < 1500:
    return 1
  if task_type == "rubric":
    return 2
  return 3


# ---------------------------------------------------------------------------
# E3 -- value agreement (checks tasks)
# ---------------------------------------------------------------------------

# Relative tolerance per quantity kind. Counts and identifiers are exact.
TOLERANCES = {
    "default": 0.01,
    "count": 0.0,
    "identifier": 0.0,
}


def values_agree(a, b):
  """Compares two extracted key-value lists within tolerance.

  Each value is a dict with `name`, `value` (number or string) and `unit`.
  Two lists agree when every value present in both matches: numbers within
  the relative tolerance for their kind, strings exactly, and units equal.

  Args:
    a: First list of `{name, value, unit}` dicts.
    b: Second list of `{name, value, unit}` dicts.

  Returns:
    `True` when the lists agree on all shared names (and share at least
    one name), else `False`.
  """
  by_name_a = {v["name"]: v for v in a}
  by_name_b = {v["name"]: v for v in b}
  shared = set(by_name_a) & set(by_name_b)
  if not shared:
    return False
  for name in shared:
    va, vb = by_name_a[name], by_name_b[name]
    if (va.get("unit") or "") != (vb.get("unit") or ""):
      return False
    xa, xb = va["value"], vb["value"]
    if isinstance(xa, (int, float)) and isinstance(xb, (int, float)):
      kind = va.get("kind", "default")
      tol = TOLERANCES.get(kind, TOLERANCES["default"])
      if tol == 0.0:
        if xa != xb:
          return False
      elif abs(xa - xb) > tol * max(abs(xa), abs(xb), 1e-9):
        return False
    elif str(xa) != str(xb):
      return False
  return True


def aggregate_checks(values_by_traj):
  """Aggregates `checks`-type trajectories by majority vote.

  Args:
    values_by_traj: List (one entry per trajectory) of extracted
      `{name, value, unit}` lists.

  Returns:
    `(winner_index, need_referee)`: `winner_index` is the trajectory whose
    values the majority agrees on (or `None` when no two agree);
    `need_referee` is `True` when all trajectories disagree and a referee
    pass must adjudicate.
  """
  n = len(values_by_traj)
  for i in range(n):
    for j in range(i + 1, n):
      if values_agree(values_by_traj[i], values_by_traj[j]):
        return i, False
  return None, True


def aggregate_rubric(scores):
  """Picks the best `rubric`-type draft by internal rubric score.

  Args:
    scores: List of total scores (floats), one per draft.

  Returns:
    Index of the highest-scoring draft (`-1` when the list is empty).
  """
  if not scores:
    return -1
  return max(range(len(scores)), key=lambda i: scores[i])


# ---------------------------------------------------------------------------
# E2 -- checker verdict parsing
# ---------------------------------------------------------------------------

_PASS_RE = re.compile(r"^[\*\._\s]*pass[\*\._\s]*$", re.I)


def parse_verdict(text):
  """Parses a checker reply into a verdict plus numbered issues.

  A reply of `PASS` alone (any letter case, Markdown emphasis and a full
  stop aside) or an empty reply names no gaps. Anything else is a FAIL
  whose numbered lines are the issues.

  Args:
    text: Checker reply text.

  Returns:
    `(is_pass, issues)`: `is_pass` is `True` for PASS/empty; `issues`
    is the list of numbered issue lines (empty when passing).
  """
  stripped = (text or "").strip()
  if not stripped or _PASS_RE.match(stripped):
    return True, []
  issues = [
      line.strip()
      for line in stripped.splitlines()
      if line.strip() and re.match(r"\s*\d+[\.\)]\s", line)
  ]
  return False, issues or [stripped]


# ---------------------------------------------------------------------------
# E3 -- self-checks for code deliverables
# ---------------------------------------------------------------------------

def self_check_commands(deliverable_paths):
  """Builds self-check shell commands for code deliverables.

  These are the harness's own checks (execute `solution.py`, validate an
  IFC file parses) -- never the task grader.

  Args:
    deliverable_paths: Container paths of the trajectory's deliverables.

  Returns:
    List of shell commands (each returns exit code 0 when the check
    passes) to run inside the task container.
  """
  commands = []
  for path in deliverable_paths:
    if path.endswith("solution.py"):
      directory = path.rsplit("/", 1)[0]
      commands.append(f"cd {directory} && python3 solution.py")
    elif path.endswith(".ifc"):
      commands.append(
          "python3 -c \"import sys; data=open(sys.argv[1]).read();"
          " assert 'FILE_SCHEMA' in data and 'IFC' in data;"
          " print('ifc entities:', data.count('= IFC'))\" "
          f"{path}"
      )
  return commands


# ---------------------------------------------------------------------------
# E4 -- cost governor: usage log + cost estimate
# ---------------------------------------------------------------------------

# List prices ($ per 1M tokens) from stage1-plan.md section 5.3. Estimates
# only; the score-vs-cost plot uses measured tokens, these rates convert
# them to dollars.
MODEL_PRICES = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gpt-oss-120b": (0.15, 0.60),
    "claude-opus-5-5": (4.0, 20.0),
    "gemini-3.1-pro-preview": (2.0, 12.0),
    "gemma-4-26b": (0.0, 0.0),
    "glm-5.2": (0.0, 0.0),
    "llama-4-maverick": (0.0, 0.0),
    "gemini-4-argon": (0.0, 0.0),
}


def estimate_cost_usd(model, input_tokens, output_tokens):
  """Estimates cost in dollars from list prices (0.0 when unpriced).

  Args:
    model: Model id as in `submission.yaml` (with or without the
      `google-cloud/` prefix).
    input_tokens: Input (prompt) tokens used.
    output_tokens: Output (completion) tokens used.

  Returns:
    Estimated cost in US dollars (float).
  """
  key = model.replace("google-cloud/", "")
  rate_in, rate_out = MODEL_PRICES.get(key, (0.0, 0.0))
  return input_tokens * rate_in / 1e6 + output_tokens * rate_out / 1e6


def usage_record(model, trajectories):
  """Builds the per-task ensemble usage record for the score-vs-cost plot.

  Args:
    model: Model id as in `submission.yaml`.
    trajectories: List of per-trajectory dicts with `name`,
      `input_tokens`, `output_tokens`, `cached_tokens`, `calls`.

  Returns:
    A JSON-serializable dict with per-trajectory and total usage plus a
    list-price cost estimate.
  """
  total_in = sum(t.get("input_tokens", 0) for t in trajectories)
  total_out = sum(t.get("output_tokens", 0) for t in trajectories)
  return {
      "model": model,
      "trajectories": trajectories,
      "total_input_tokens": total_in,
      "total_output_tokens": total_out,
      "total_calls": sum(t.get("calls", 0) for t in trajectories),
      "estimated_cost_usd": round(
          estimate_cost_usd(model, total_in, total_out), 4
      ),
  }


# ---------------------------------------------------------------------------
# Finalization: mirror a trajectory's scratch dir onto the final paths
# ---------------------------------------------------------------------------

def mirror_command(scratch):
  """Builds the shell command copying a scratch dir onto final paths.

  Each trajectory writes its deliverables under `scratch`, mirroring their
  final absolute container paths (final `/app/files/x` lives at
  `<scratch>/app/files/x`). This command copies every file from the
  scratch tree to its mirrored absolute path, creating parents.

  Args:
    scratch: Absolute scratch directory inside the task container.

  Returns:
    A shell command string to run inside the task container.
  """
  script = (
      "import os, shutil, sys\n"
      f"src = {scratch!r}\n"
      "copied = 0\n"
      "for root, _, files in os.walk(src):\n"
      "    for f in files:\n"
      "        s = os.path.join(root, f)\n"
      "        rel = os.path.relpath(s, src)\n"
      "        d = os.path.join('/', rel)\n"
      "        os.makedirs(os.path.dirname(d), exist_ok=True)\n"
      "        shutil.copy2(s, d)\n"
      "        copied += 1\n"
      "print(f'mirrored {copied} files from {src}')\n"
  )
  return "python3 - <<'PYEOF'\n" + script + "PYEOF"


# ---------------------------------------------------------------------------
# E2 -- checker prompts (fresh conversations; task + deliverables only)
# ---------------------------------------------------------------------------

CHECKER_NUM = """You check an engineer's deliverables on a task in a Linux container. You get the task and a list of \
the delivered files (under {scratch}); you do NOT get the engineer's reasoning. Open every deliverable with your \
tools (bash starts in {workdir}) and re-derive EVERY number in them from the source data with your own code: recompute \
each value, check units and dimensions (kN vs N, mm vs m, kVA vs kW, mm vs in), and flag any mismatch beyond the \
stated tolerance. Do not create or change any file. If every number holds, reply with the single word PASS and \
nothing else. Otherwise reply with a numbered list of the mismatches, each specific enough to fix."""

CHECKER_CLAUSE = """You check an engineer's deliverables on a task in a Linux container. You get the task and a list \
of the delivered files (under {scratch}); you do NOT get the engineer's reasoning. Open every deliverable with your \
tools (bash starts in {workdir}) and check each one against the task's stated constraints and every cited standard \
clause: list any constraint that is unmet, unaddressed, or satisfied without margin. A hard-constraint breach caps \
the item at 0.4, so be strict. Do not create or change any file. If every constraint holds, reply with the single \
word PASS and nothing else. Otherwise reply with a numbered list of the breaches, each specific enough to fix."""

CHECKER_COMPLETE = """You check an engineer's deliverables on a task in a Linux container. You get the task and a \
list of the delivered files (under {scratch}); you do NOT get the engineer's reasoning. Open every deliverable with \
your tools (bash starts in {workdir}) and check completeness: every required deliverable exists, formats open (zip \
valid, xlsx/docx parse, IFC parses), and the final message is present and consistent with the files. Do not create \
or change any file. If everything is complete and consistent, reply with the single word PASS and nothing else. \
Otherwise reply with a numbered list of the gaps, each specific enough to fix."""

CHECKERS = [
    ("C-num", CHECKER_NUM),
    ("C-clause", CHECKER_CLAUSE),
    ("C-complete", CHECKER_COMPLETE),
]

# ---------------------------------------------------------------------------
# E3 -- aggregation prompts
# ---------------------------------------------------------------------------

EXTRACTOR = """Read the delivered files listed below (under {scratch}) and extract the key answer values: every number the \
task's grader will check, as a JSON list. Reply with JSON only, no prose:
{{"values": [{{"name": "<what the number is>", "value": <number or string>, "unit": "<unit or empty>", "kind": \
"<default|count|identifier>", "source": "<file and location>"}}]}}
Files:
{files}"""

REFEREE = """Several independent trajectories produced different answers for the same task. You get the task, and each \
candidate's key values with their derivations. Adjudicate: recompute the disputed values from the source data with \
your own code, and reply with JSON only, no prose:
{{"values": [{{"name": "<what the number is>", "value": <number or string>, "unit": "<unit or empty>"}}], \
"reason": "<one line per disputed value, why this value wins>"}}
Task:
{task}
Candidates:
{candidates}"""

RUBRIC_SCORER = """Score this draft against the task's rubric dimensions: correctness of the engineering content, \
completeness against every requirement, consistency of numbers across files, and clarity of the deliverables. Reply \
with JSON only, no prose:
{{"scores": {{"correctness": <0-10>, "completeness": <0-10>, "consistency": <0-10>, "clarity": <0-10>}}, \
"total": <0-40>, "notes": "<one line>"}}
Task:
{task}
Draft files (under {scratch}):
{files}"""


def extractor_prompt(scratch, files):
  """Formats the key-value extractor prompt for one trajectory."""
  return EXTRACTOR.format(
      scratch=scratch, files="\n".join(f"- {f}" for f in files)
  )


def referee_prompt(task, candidates):
  """Formats the referee prompt from candidate values + derivations."""
  rendered = []
  for i, cand in enumerate(candidates):
    rendered.append(
        f"Trajectory {i}:\n{json.dumps(cand, indent=1, ensure_ascii=False)}"
    )
  return REFEREE.format(task=task, candidates="\n\n".join(rendered))


def rubric_scorer_prompt(task, scratch, files):
  """Formats the internal rubric scorer prompt for one draft."""
  return RUBRIC_SCORER.format(
      task=task, scratch=scratch, files="\n".join(f"- {f}" for f in files)
  )


def checker_prompt(kind, scratch, workdir):
  """Formats a checker system prompt for one checker kind."""
  for name, prompt in CHECKERS:
    if name == kind:
      return prompt.format(scratch=scratch, workdir=workdir)
  raise ValueError(f"unknown checker kind: {kind}")
