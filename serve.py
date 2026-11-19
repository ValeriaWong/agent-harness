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

"""Ensemble agent harness for the PLE Stage 1 entry.

Base: `ple/sample_submissions/plan-verify/serve.py` (Apache-2.0, Google) --
the planner -> worker -> verifier loop with time budgeting and verify-and-fix
rounds. Grafted onto it:

* the MCP layer from `ple/sample_submissions/custom-openai/serve.py`
  (`mcp_tools.py`: `mcp_find`/`mcp_call`, direct MCP tools, context
  compaction), needed for the 12 world/MCP rubric tasks;
* the ensemble layer in `ensemble.py` (E1 multi-strategy trajectories,
  E2 independent checkers, E3 per-type aggregation, E4 cost governor).

Stage 2 runs one harness calling one declared `google-cloud` model, so every
trajectory, checker and aggregation call here uses the same model
(`MODEL_NAME` from the environment). The default declared model is
`google-cloud/gemini-3.8-flash` (see `submission.yaml`).
"""

import asyncio
import json
import os
import re

import openai
import taskbridge

import ensemble
import mcp_tools

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# a fix round wraps up this long before the time limit, and a wrap-up call may
# take as long
WRAP_UP_SEC = 240
WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
RESULT_CHARS = 20_000  # a longer tool result loses its middle
# Seconds between retries once the SDK's own quick retries are exhausted.
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# times in a row an empty or cut-off reply gets a "continue" before the run
# stops
MAX_NUDGES = 3
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
CACHE_MARK = "claude" in MODEL.lower()
# the planner wraps up once it has used this share of the task's time
PLAN_SHARE = 0.1
# the worker wraps up when this share is left, to keep time for checking and
# fixing
CHECK_SHARE = 0.25
# a check or a fix round starts only with this long to work before its own
# wrap-up
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 2
# prompt-token threshold for proactive context compaction (grafted from
# custom-openai; COMPACT_AT_TOKENS env overrides; lower it to 90000 for
# gpt-oss-120b's 131k window)
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
# trajectory count; ENSEMBLE_N env overrides (see ensemble.py)
ENSEMBLE_N = int(os.environ.get("ENSEMBLE_N", "3"))
# scratch dir (inside the task container) holding one trajectory's files
SCRATCH_ROOT = "ensemble"

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK handles quick retries; recover() handles longer backoffs. Because
# calls are non-streaming, a max-effort response can take over 15 minutes
# before any bytes arrive, so the timeout matches the egress proxy's 30-minute
# idle limit.
client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

# MCP tool registry for this task (populated by connect_mcp in solve()).
MCP = {}
# System-prompt section describing the task's MCP tools ("" when none).
MCP_PROMPT = ""

PLANNER = """You plan an engineering task that another engineer will carry out in a Linux container with no internet \
access. Inspect the task's files with your tools (bash starts in {workdir}), but do not create or change any file. \
Then reply with the plan: each deliverable with its exact path and format, what it must contain, the data and method \
to use, and how to check it."""

WORKER = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}. A plan for the task follows it; use it, and correct it where the files \
show it is wrong. Compute with code, not by hand. Write each deliverable exactly where and in the format the task \
asks, then open it again to check it. When you are done, reply without calling a tool: a short summary of each \
deliverable, where it is, and the key results."""

VERIFIER = """You check an engineer's work on a task in a Linux container. You get the task, the plan, and the \
engineer's summary of what was delivered. Open every deliverable with your tools (bash starts in {workdir}) and check \
it against the task: the path, the format, every part the task asks for, and the key numbers, recomputed. Do not \
create or change any file. If everything holds, reply with the single word PASS and nothing else. Otherwise reply \
with a numbered list of the gaps, each specific enough to fix."""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""


class Meter:
  """Accumulates token usage for one trajectory (E4 cost governor)."""

  def __init__(self):
    self.input_tokens = 0
    self.output_tokens = 0
    self.cached_tokens = 0
    self.calls = 0

  def add(self, usage):
    """Adds one model call's usage record."""
    if usage is None:
      return
    details = getattr(usage, "prompt_tokens_details", None)
    self.input_tokens += usage.prompt_tokens or 0
    self.output_tokens += usage.completion_tokens or 0
    self.cached_tokens += getattr(details, "cached_tokens", 0) or 0
    self.calls += 1

  def record(self, name):
    """Returns this meter as a JSON-serializable per-trajectory record."""
    return {
        "name": name,
        "input_tokens": self.input_tokens,
        "output_tokens": self.output_tokens,
        "cached_tokens": self.cached_tokens,
        "calls": self.calls,
    }


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once.",
        path="string",
        old_text="string",
        new_text="string",
    ),
]
READ_ONLY = TOOLS[:2]


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS` characters.

  Args:
    text: Tool output string to clip.

  Returns:
    The original string if within `RESULT_CHARS`, or a middle-truncated string.
  """
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def estimate_prompt_tokens(messages):
  """Estimates prompt tokens at four JSON characters per token.

  Same estimator as `custom-openai` (grafted): the sum of each message's
  JSON length divided by four.

  Args:
    messages: Conversation so far, in OpenAI chat format.

  Returns:
    Estimated number of tokens in `messages`.
  """
  return sum(len(json.dumps(m)) for m in messages) // 4


async def maybe_compact(session, messages, meter=None):
  """Compacts `messages` in place when the estimate exceeds the threshold.

  Grafted from `custom-openai`'s `compact()`, simplified for this
  non-streaming loop: the older turns (all but the first two and the last
  six) are replaced by model-written notes, so the run can continue. A
  failed notes call leaves the conversation untouched.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place when compacted.
    meter: Optional `Meter` recording the notes call's usage.

  Returns:
    `True` when the conversation was compacted.
  """
  if estimate_prompt_tokens(messages) <= COMPACT_AT_TOKENS:
    return False
  cut = len(messages) - 6
  while cut > 3 and messages[cut]["role"] == "tool":
    cut -= 1
  if cut < 10:  # too few turns to be worth a notes call
    return False
  try:
    reply = await client.chat.completions.create(
        model=MODEL,
        messages=marked(
            messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}]
        ),
        tool_choice="none",
        reasoning_effort=EFFORT,
        max_completion_tokens=MAX_OUTPUT_TOKENS,
    )
  except (openai.APIError, asyncio.TimeoutError) as exc:
    await session.log(f"context: notes failed ({str(exc)[:200]})")
    return False
  if meter is not None and reply.usage:
    meter.add(reply.usage)
  text = (reply.choices[0].message.content or "").strip()
  if not text:
    await session.log("context: the notes came back empty, so kept turns")
    return False
  messages[:] = messages[:2] + [
      {"role": "user", "content": f"[notes from earlier turns]\n{text}"}
  ] + messages[-6:]
  await session.log("context: compacted conversation into notes")
  return True


async def run_tool(session, fn):
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model. MCP tools (`mcp_find`,
  `mcp_call`, and direct `<server>__<tool>` names) are dispatched through
  the `mcp_tools` registry populated by `connect_mcp`.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    fn: Function-call dictionary containing `name` and `arguments`.

  Returns:
    The clipped tool output or error string to send back to the model.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "mcp_find":
      return clip(mcp_tools.find_mcp(MCP, str(args.get("query", ""))))
    if name == "mcp_call":
      tool_name = str(args.get("tool", ""))
      tool_args = args.get("arguments") or {}
      if isinstance(tool_args, str):
        tool_args = json.loads(tool_args)
      return clip(await mcp_tools.call_mcp(MCP, tool_name, tool_args))
    if name in MCP:
      return clip(
          await mcp_tools.call_mcp(MCP, name, args)
      )
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    if name == "edit_file":
      content = (await session.read_file(args["path"])).decode(
          "utf-8", "replace"
      )
      if content.count(args["old_text"]) != 1:
        return (
            "error: old_text must occur exactly once in"
            f" {args['path']} (found {content.count(args['old_text'])})"
        )
      new = content.replace(args["old_text"], args["new_text"])
      return (
          f"wrote {await session.write_file(args['path'], new)}"
          f" bytes to {args['path']}"
      )
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate
  except (taskbridge.TaskError, KeyError, ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def recover(session, messages, exc, waits, until):
  """Handles a failed model call and returns whether to retry.

  On a 400 context-overflow error, shortens the oldest tool results. On a rate
  limit, server error, or connection drop, sleeps for the next interval in
  `RETRY_WAITS` (capped at the step's wrap-up deadline). Errors are logged
  rather than added to the conversation.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, shortened in place when the context is full.
    exc: The `openai.APIError` the call raised.
    waits: Iterator over the remaining intervals in `RETRY_WAITS`.
    until: Seconds before the time limit at which the step wraps up.

  Returns:
    `True` to retry the call, `False` to re-raise.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters.

  Repeated calls truncate progressively newer results. Claude's thinking blocks
  are kept intact because each block's signature is self-contained and Claude
  rejects tool loops if the latest assistant turn loses its thinking block.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.

  Returns:
    Whether any tool result was truncated.
  """
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


def conversation(system, session, prompt):
  """Creates the initial `[system, user]` message list for a role.

  Args:
    system: System prompt template containing `{workdir}`.
    session: Active `taskbridge.Session` providing `workdir`.
    prompt: Initial user message content.

  Returns:
    A two-element list of OpenAI chat message dictionaries.
  """
  return [
      {"role": "system", "content": system.format(workdir=session.workdir)},
      {"role": "user", "content": prompt},
  ]


async def agent(session, messages, tools, until, final=False, meter=None):
  """Runs the tool-calling loop on `messages` until the model answers.

  Prompts the model to wrap up immediately once fewer than `until` seconds
  remain on the task clock. When `final` is `True`, updates
  `session.final_message` with each non-empty response. Before each model
  call, compacts the conversation when the estimated prompt tokens exceed
  `COMPACT_AT_TOKENS` (grafted from `custom-openai`).

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: Mutable conversation history list.
    tools: List of OpenAI tool definitions available to this role.
    until: Remaining task time threshold (in seconds) at which this step wraps
      up.
    final: Whether to record responses in `session.final_message`.
    meter: Optional `Meter` accumulating this step's token usage.

  Returns:
    The final text response produced by this agent step.
  """
  # head: the start of an answer cut off at the output limit
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  while True:
    left = session.time_left()  # None when the task has no time limit
    wrap_up = left is not None and left < until
    if wrap_up and messages[-1:] != [WRAP_UP]:  # asked once, also on a retry
      messages.append(dict(WRAP_UP))
    # A call still running when the wrap-up starts is stopped. The wrap-up call
    # itself gets at most WRAP_UP_SEC and stops at the time limit; if it takes
    # longer, the step returns head, its answer so far.
    if left is None:
      timeout = None
    elif wrap_up:
      timeout = min(WRAP_UP_SEC, left)
    else:
      timeout = left - until
    await maybe_compact(session, messages, meter)
    try:
      reply = await asyncio.wait_for(
          client.chat.completions.create(
              model=MODEL,
              messages=marked(messages),
              tools=tools,
              tool_choice="none" if wrap_up else "auto",
              reasoning_effort=EFFORT,
              max_completion_tokens=MAX_OUTPUT_TOKENS,
          ),
          timeout,
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
      if meter is not None:
        meter.add(reply.usage)
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if final and text:
      session.final_message = text
    # sent back as returned: Gemini refuses a tool call without its thought
    # signature
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      turn.pop("tool_calls", None)  # calls made at the wrap-up are not run
      if message.content:
        # a fix round, or the request to go on after a cut-off reply, continues
        # from this answer
        messages.append(turn)
      if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue, and finish with your answer."
          ),
      })
      continue
    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      content = await run_tool(session, call["function"])
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      messages[-1]["content"] += (
          f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
          " step]"
      )


# ---------------------------------------------------------------------------
# Ensemble orchestration (E1-E4)
# ---------------------------------------------------------------------------

# Extra tools from the task's MCP servers (set by solve()).
MCP_TOOLS_EXTRA = []


# System prompts with the task's MCP section appended (set by solve()).
PLANNER_SYS = PLANNER
WORKER_SYS = WORKER


def worker_tools():
  """Tool list for worker roles: file tools + edit + the task's MCP tools."""
  return TOOLS + MCP_TOOLS_EXTRA


def read_tools():
  """Tool list for read-only roles: bash/read + the task's MCP tools."""
  return READ_ONLY + MCP_TOOLS_EXTRA


def scratch_path(session, key):
  """Absolute scratch dir for one trajectory inside the task container."""
  base = session.workdir.rstrip("/")
  root = f"{base}/{SCRATCH_ROOT}" if base else f"/{SCRATCH_ROOT}"
  return f"{root}/traj-{key}"


def traj_window(session, total, remaining_trajs):
  """Remaining-time window `(start, end)` for the next trajectory.

  Adapts to the actual clock: the usable time (what is left minus the
  aggregation reserve) is split evenly over the trajectories still to run.

  Args:
    session: Active `taskbridge.Session` for the task.
    total: Total task time in seconds (`None` when there is no limit).
    remaining_trajs: Trajectories still to run (including this one).

  Returns:
    `(start, end)` as remaining-seconds values, or `(None, 0)` when the
    task has no time limit.
  """
  left = session.time_left()
  if left is None or total is None:
    return None, 0
  reserve = total * ensemble.AGGREGATE_SHARE
  usable = max(left - reserve, 0)
  slice_ = usable / max(remaining_trajs, 1)
  return left, max(left - slice_, reserve)


def traj_untils(start, end):
  """Step wrap-up thresholds (as remaining seconds) inside one trajectory.

  Mirrors plan-verify's shares, scoped to the trajectory's slice: the
  worker wraps when 25% of the slice remains, the checkers when 12.5%
  remains, a fix round when `WRAP_UP_SEC` (or the verify share, if
  smaller) remains.

  Args:
    start: Remaining seconds at the trajectory's start.
    end: Remaining seconds at the trajectory's end.

  Returns:
    Dict with `worker`, `verify` and `fix` thresholds.
  """
  width = start - end
  return {
      "worker": end + CHECK_SHARE * width,
      "verify": end + (CHECK_SHARE / 2) * width,
      "fix": end + min(WRAP_UP_SEC, (CHECK_SHARE / 2) * width),
  }


def time_for(session, wrap_up):
  """Checks whether at least `MIN_STEP_SEC` remains before `wrap_up`."""
  left = session.time_left()
  return left is None or left - wrap_up >= MIN_STEP_SEC


async def list_scratch_files(session, scratch):
  """Lists the files under a trajectory's scratch dir in the container."""
  result = await session.exec(f"find {scratch} -type f 2>/dev/null | sort")
  if result["exit_code"] != 0:
    return []
  return [line for line in result["output"].splitlines() if line.strip()]


def parse_json_reply(text):
  """Extracts the first JSON object from a model reply, or `None`."""
  if not text:
    return None
  match = re.search(r"\{.*\}", text, re.S)
  if not match:
    return None
  try:
    value = json.loads(match.group(0))
  except ValueError:
    return None
  return value if isinstance(value, dict) else None


async def extract_values(session, scratch, files, until, meter):
  """Extracts a trajectory's key answer values (E3, `checks` tasks).

  A fresh conversation reads the trajectory's deliverables and returns
  the key values as JSON. Failures return an empty list (no agreement).

  Args:
    session: Active `taskbridge.Session` for the task.
    scratch: Trajectory scratch dir inside the container.
    files: Deliverable file paths under `scratch`.
    until: Remaining-seconds threshold at which the call wraps up.
    meter: `Meter` accumulating this call's token usage.

  Returns:
    List of `{name, value, unit}` dicts (possibly empty).
  """
  if not files:
    return []
  reply = await agent(
      session,
      conversation(
          "You extract key answer values from engineering deliverables."
          " Reply with JSON only.",
          session,
          ensemble.extractor_prompt(scratch, files),
      ),
      read_tools(),
      until,
      meter=meter,
  )
  parsed = parse_json_reply(reply)
  if not parsed or not isinstance(parsed.get("values"), list):
    return []
  return [v for v in parsed["values"] if isinstance(v, dict)]


async def score_draft(session, task, scratch, files, until, meter):
  """Scores one `rubric` draft with an internal rubric call (E3).

  Args:
    session: Active `taskbridge.Session` for the task.
    task: Task instruction text.
    scratch: Trajectory scratch dir inside the container.
    files: Deliverable file paths under `scratch`.
    until: Remaining-seconds threshold at which the call wraps up.
    meter: `Meter` accumulating this call's token usage.

  Returns:
    Total rubric score (0-40), or 0.0 when the call fails to parse.
  """
  if not files:
    return 0.0
  reply = await agent(
      session,
      conversation(
          "You score engineering drafts against a rubric. Reply with JSON"
          " only.",
          session,
          ensemble.rubric_scorer_prompt(task, scratch, files),
      ),
      read_tools(),
      until,
      meter=meter,
  )
  parsed = parse_json_reply(reply)
  if not parsed:
    return 0.0
  try:
    return float(parsed.get("total", 0.0))
  except (TypeError, ValueError):
    return 0.0


async def run_self_checks(session, files):
  """Runs the harness's own self-checks on code deliverables (E3).

  Executes `solution.py` and validates that `.ifc` files parse. These are
  the harness's checks, never the task grader.

  Args:
    session: Active `taskbridge.Session` for the task.
    files: Deliverable file paths under the trajectory's scratch dir.

  Returns:
    `(passed, total)` counts of self-check commands run.
  """
  commands = ensemble.self_check_commands(files)
  passed = 0
  for command in commands:
    result = await session.exec(command)
    if result["exit_code"] == 0:
      passed += 1
    await session.log(f"self-check: {command[:120]} -> {result['exit_code']}")
  return passed, len(commands)


async def run_checkers(session, task, scratch, files, start, end, meter):
  """Runs the E2 checker ensemble on one trajectory's deliverables.

  Each checker (C-num, C-clause, C-complete) is a fresh conversation that
  sees only the task and the deliverable list -- never the worker's
  reasoning. The verify window is split evenly across the three checkers.

  Args:
    session: Active `taskbridge.Session` for the task.
    task: Task instruction text.
    scratch: Trajectory scratch dir inside the container.
    files: Deliverable file paths under `scratch`.
    start: Remaining seconds at the verify window's start.
    end: Remaining seconds at the verify window's end.
    meter: `Meter` accumulating the checkers' token usage.

  Returns:
    List of `(kind, is_pass, issues)` per checker.
  """
  results = []
  width = start - end
  file_list = "\n".join(f"- {f}" for f in files) or "(no files written)"
  for i, (kind, _) in enumerate(ensemble.CHECKERS):
    until = end + (len(ensemble.CHECKERS) - i - 1) / len(
        ensemble.CHECKERS
    ) * width
    if not time_for(session, until):
      results.append((kind, False, ["checker skipped: out of time"]))
      continue
    system = ensemble.checker_prompt(kind, scratch, session.workdir)
    system += MCP_PROMPT
    review = f"## Task\n{task}\n\n## Delivered files\n{file_list}"
    verdict = await agent(
        session,
        conversation(system, session, review),
        read_tools(),
        until,
        meter=meter,
    )
    is_pass, issues = ensemble.parse_verdict(verdict)
    await session.log(f"checker {kind}: {'PASS' if is_pass else 'FAIL'}")
    results.append((kind, is_pass, issues))
  return results


async def run_trajectory(session, task, plan, key, total, remaining, meter):
  """Runs one E1 trajectory: worker (strategy) + E2 checkers + fix rounds.

  The worker writes deliverables under the trajectory's scratch dir,
  mirroring their final absolute paths. Checkers verify the scratch
  files; their issues feed fix rounds (max `MAX_FIX_ROUNDS`).

  Args:
    session: Active `taskbridge.Session` for the task.
    task: Task instruction text.
    plan: Shared planner output.
    key: Strategy key (`"A"`, `"B"` or `"C"`).
    total: Total task time in seconds (`None` when there is no limit).
    remaining: Trajectories still to run (including this one).
    meter: `Meter` accumulating this trajectory's token usage.

  Returns:
    Dict with `key`, `scratch`, `summary`, `files`, `checkers` and
    `self_checks` (a `(passed, total)` tuple, filled in later).
  """
  strategy = ensemble.STRATEGIES[key]
  scratch = scratch_path(session, key)
  start, end = traj_window(session, total, remaining)
  untils = (
      traj_untils(start, end)
      if start is not None
      else {"worker": 0, "verify": 0, "fix": 0}
  )
  worker_prompt = (
      f"{task}\n\n## Plan\n{plan}\n\n## Strategy ({strategy['title']})\n"
      f"{strategy['prompt']}\n\n## Workspace\n"
      f"Write every deliverable under {scratch}, mirroring its final"
      " absolute container path (final /app/files/x lives at"
      f" {scratch}/app/files/x). Do not write outside"
      f" {scratch}."
  )
  work = conversation(WORKER_SYS, session, worker_prompt)
  summary = await agent(
      session, work, worker_tools(), untils["worker"], meter=meter
  )
  files = await list_scratch_files(session, scratch)
  checkers = await run_checkers(
      session, task, scratch, files, untils["worker"], untils["verify"], meter
  )
  for _ in range(MAX_FIX_ROUNDS):
    failed = [c for c in checkers if not c[1]]
    if not failed:
      break
    if not time_for(session, untils["fix"]):
      break
    issues = "\n".join(
        f"{kind}: " + "; ".join(iss) for kind, _, iss in failed
    )
    work.append({
        "role": "user",
        "content": (
            "Independent checkers reviewed your files and found these"
            f" gaps:\n{issues}\n\nFix them, then reply with your updated"
            " summary."
        ),
    })
    summary = (
        await agent(
            session, work, worker_tools(), untils["fix"], meter=meter
        )
        or summary
    )
    files = await list_scratch_files(session, scratch)
    # Re-run only the checkers that failed, in the remaining fix window.
    rerun = []
    for kind, was_pass, old_issues in checkers:
      if was_pass:
        rerun.append((kind, True, []))
        continue
      if not time_for(session, untils["fix"]):
        # No time left to re-verify: keep the FAIL, do not let a vacuous
        # (empty) re-run read as a PASS.
        rerun.append((kind, False, old_issues))
        continue
      system = ensemble.checker_prompt(kind, scratch, session.workdir)
      system += MCP_PROMPT
      file_list = "\n".join(f"- {f}" for f in files) or "(no files written)"
      review = f"## Task\n{task}\n\n## Delivered files\n{file_list}"
      verdict = await agent(
          session,
          conversation(system, session, review),
          read_tools(),
          untils["fix"],
          meter=meter,
      )
      is_pass, issues = ensemble.parse_verdict(verdict)
      rerun.append((kind, is_pass, issues))
    checkers = rerun
  return {
      "key": key,
      "scratch": scratch,
      "summary": summary or "",
      "files": files,
      "checkers": checkers,
      "self_checks": (0, 0),
  }


async def finalize(session, traj):
  """Mirrors the winning trajectory's files onto the final paths.

  Args:
    session: Active `taskbridge.Session` for the task.
    traj: Winning trajectory record from `run_trajectory`.

  Returns:
    The winning trajectory's summary (used as `final_message`).
  """
  result = await session.exec(ensemble.mirror_command(traj["scratch"]))
  await session.log(result["output"].strip() or "mirror: no output")
  session.final_message = (
      traj["summary"] or session.final_message or "Ensemble run complete; see deliverables."
  )
  return traj["summary"]


async def solve(session):
  """Ensemble entry point: E1 trajectories + E2 checkers + E3 + E4.

  1. Connects the task's MCP servers (grafted layer).
  2. Runs one shared planner, then N strategy trajectories (E1), each
     verified by the 3-checker ensemble (E2) with up to 2 fix rounds.
  3. Early-stops T-C when T-A and T-B agree on all key values (E4).
  4. Aggregates per task type (E3), mirrors the winner onto the final
     deliverable paths, and logs the usage record (E4).

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The winning trajectory's summary message.
  """
  global MCP, MCP_PROMPT, MCP_TOOLS_EXTRA, PLANNER_SYS, WORKER_SYS
  extra, MCP_PROMPT, MCP = await mcp_tools.connect_mcp(
      session, len(TOOLS)
  )
  MCP_TOOLS_EXTRA = extra
  if MCP_PROMPT:
    await session.log(f"MCP tools connected ({len(MCP)} tools)")
    # Tell the planner/worker/checkers about the MCP tools (catalog vs
    # direct mode), mirroring custom-openai's system-prompt wiring.
    PLANNER_SYS = PLANNER + MCP_PROMPT
    WORKER_SYS = WORKER + MCP_PROMPT

  task = session.instruction
  task_type = ensemble.detect_task_type(task)
  await session.log(
      f"ensemble: task type {task_type}, model {MODEL}"
  )
  total = session.time_left()
  n = ensemble.trajectory_count(task_type, len(task), ENSEMBLE_N)
  await session.log(f"ensemble: running {n} trajectories")

  # Shared planner (strategy-neutral; strategies vary the worker).
  plan_meter = Meter()
  plan_until = 0 if total is None else total * (1 - PLAN_SHARE)
  plan = await agent(
      session,
      conversation(PLANNER_SYS, session, task),
      read_tools(),
      plan_until,
      meter=plan_meter,
  )
  await session.log(f"plan: {plan[:1000]}")

  trajectories = []
  meters = [plan_meter]
  agg_meter = Meter()
  values_by_traj = {}
  keys = ["A", "B", "C"][:n]
  for i, key in enumerate(keys):
    meter = Meter()
    traj = await run_trajectory(
        session, task, plan, key, total, n - i, meter
    )
    trajectories.append(traj)
    meters.append(meter)
    # E4 early-stop: after T-A and T-B, skip T-C when they agree.
    if key == "B" and n == 3:
      # Bound the extraction calls to 10 minutes from now: they run
      # mid-task, and the task-end floor (WRAP_UP_SEC) would let them
      # eat into T-C's slice.
      left = session.time_left()
      agg_until = (
          WRAP_UP_SEC if left is None else max(WRAP_UP_SEC, left - 600)
      )
      for t in trajectories:
        values_by_traj[t["key"]] = await extract_values(
            session, t["scratch"], t["files"], agg_until, agg_meter
        )
      if ensemble.values_agree(
          values_by_traj["A"], values_by_traj["B"]
      ):
        await session.log(
            "ensemble: T-A and T-B agree on all key values; skipping T-C"
        )
        break

  if not trajectories:
    return session.final_message or ""

  # E3 aggregation (in the reserve window).
  agg_until = WRAP_UP_SEC
  meters.append(agg_meter)
  has_code = any(
      f.endswith((".py", ".ifc")) for t in trajectories for f in t["files"]
  )
  if has_code:
    for t in trajectories:
      t["self_checks"] = await run_self_checks(session, t["files"])
  for t in trajectories:
    if t["key"] not in values_by_traj:
      values_by_traj[t["key"]] = await extract_values(
          session, t["scratch"], t["files"], agg_until, agg_meter
      )

  winner = None
  if task_type == "checks":
    winner_idx, need_referee = ensemble.aggregate_checks(
        [values_by_traj[t["key"]] for t in trajectories]
    )
    if need_referee:
      referee = await agent(
          session,
          conversation(
              "You adjudicate conflicting engineering answers. Reply with"
              " JSON only.",
              session,
              ensemble.referee_prompt(
                  task, [values_by_traj[t["key"]] for t in trajectories]
              ),
          ),
          read_tools(),
          agg_until,
          meter=agg_meter,
      )
      parsed = parse_json_reply(referee)
      ref_values = (
          parsed.get("values", []) if parsed else []
      )
      # Closest trajectory to the referee's values wins; one fix round
      # aligns it where time allows.
      best, best_match = 0, -1
      for i, t in enumerate(trajectories):
        match = sum(
            1
            for v in values_by_traj[t["key"]]
            if any(
                v.get("name") == r.get("name")
                and str(v.get("value")) == str(r.get("value"))
                for r in ref_values
            )
        )
        if match > best_match:
          best, best_match = i, match
      winner_idx = best
      await session.log(
          f"ensemble: referee adjudicated; closest trajectory {best}"
      )
    winner = trajectories[winner_idx] if winner_idx is not None else None
  elif task_type == "rubric":
    scores = [
        await score_draft(
            session, task, t["scratch"], t["files"], agg_until, agg_meter
        )
        for t in trajectories
    ]
    await session.log(f"ensemble: rubric scores {scores}")
    winner = trajectories[ensemble.aggregate_rubric(scores)]
  else:  # checks-judge: rubric winner, majority values fix the numbers
    scores = [
        await score_draft(
            session, task, t["scratch"], t["files"], agg_until, agg_meter
        )
        for t in trajectories
    ]
    winner = trajectories[ensemble.aggregate_rubric(scores)]
    winner_idx, _ = ensemble.aggregate_checks(
        [values_by_traj[t["key"]] for t in trajectories]
    )
    if winner_idx is not None:
      majority = values_by_traj[trajectories[winner_idx]["key"]]
      mine = values_by_traj[winner["key"]]
      if not ensemble.values_agree(majority, mine) and time_for(
          session, WRAP_UP_SEC
      ):
        await session.log(
            "ensemble: aligning rubric winner's numbers to the majority"
        )
        fix = (
            "The key values below are the agreed values; correct every"
            " deliverable that states a different value, then reply with"
            " your updated summary.\n"
            + json.dumps(majority, indent=1, ensure_ascii=False)
        )
        # Re-run the winner's worker briefly with the correction.
        work = conversation(
            WORKER_SYS,
            session,
            f"{task}\n\n## Correction\n{fix}",
        )
        summary = await agent(
            session, work, worker_tools(), WRAP_UP_SEC, meter=agg_meter
        )
        if summary:
          winner["summary"] = summary
          winner["files"] = await list_scratch_files(
              session, winner["scratch"]
          )
  if winner is None:
    winner = trajectories[0]
  # Code deliverables: the trajectory passing the most self-checks wins.
  if has_code:
    best = max(
        trajectories,
        key=lambda t: (t["self_checks"][0], t["self_checks"][1]),
    )
    if best is not winner:
      await session.log(
          f"ensemble: code self-checks pick trajectory {best['key']}"
      )
      winner = best

  record = ensemble.usage_record(
      MODEL,
      [plan_meter.record("plan")]
      + [m.record(f"T-{t['key']}") for m, t in zip(meters[1:], trajectories)]
      + [agg_meter.record("aggregate")],
  )
  await session.log(f"ensemble usage: {json.dumps(record)}")
  return await finalize(session, winner)


if __name__ == "__main__":
  taskbridge.run(solve)
