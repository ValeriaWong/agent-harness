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
import io
import json
import os
import re
import shlex
import zipfile
from xml.sax.saxutils import escape as xml_escape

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
RESULT_CHARS = int(os.environ.get("RESULT_CHARS", "6000"))
MAX_MODEL_CALLS = int(os.environ.get("MAX_MODEL_CALLS", "60"))  # a longer tool result loses its middle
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


class CallBudget:
  def __init__(self): self.attempts=0
  def reserve(self):
    if MAX_MODEL_CALLS>0 and self.attempts>=MAX_MODEL_CALLS: return False
    self.attempts+=1; return True

class Meter:
  """Accumulates token usage for one trajectory (E4 cost governor)."""

  def __init__(self,budget=None):
    self.budget=budget or CallBudget()
    self.input_tokens = 0
    self.output_tokens = 0
    self.cached_tokens = 0
    self.calls = 0
  
  @property
  def attempts(self): return self.budget.attempts
  @attempts.setter
  def attempts(self,v): self.budget.attempts=v
  def reserve(self): return self.budget.reserve()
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


def sanitize_tool_pairing(messages):
  """Returns `messages` with valid assistant/tool-call pairing.

  Strict OpenAI-compatible endpoints (Cohere included) reject a
  conversation where a `role="tool"` result has no preceding assistant
  `tool_calls` entry with the same id, or where an assistant tool call
  is never answered before the next non-tool turn. Compaction can
  create both shapes when its cut lands inside a tool block, so every
  sequence sent to the model goes through here first.

  Orphan tool results are kept as user text (their content may still
  matter); unanswered tool calls are stripped from their assistant
  turn, dropping the turn entirely when it has no text either.

  Args:
    messages: Conversation in OpenAI chat format.

  Returns:
    A new list with the same turns, pairing repaired.
  """
  out = []
  pending = {}  # tool_call_id -> index of its assistant turn in `out`

  def close_pending():
    """Strips tool calls that no tool result answered."""
    if not pending:
      return
    missing = {}
    for call_id, index in pending.items():
      missing.setdefault(index, set()).add(call_id)
    for index, call_ids in missing.items():
      assistant = out[index]
      calls = [
          call
          for call in assistant.get("tool_calls") or []
          if not (isinstance(call, dict) and call.get("id") in call_ids)
      ]
      if calls:
        assistant["tool_calls"] = calls
      else:
        assistant.pop("tool_calls", None)
        if not assistant.get("content"):
          out[index] = None
    pending.clear()

  for message in messages:
    role = message.get("role")
    if role == "tool":
      call_id = message.get("tool_call_id")
      if call_id in pending:
        out.append(message)
        del pending[call_id]
      else:
        content = message.get("content")
        text = (
            content
            if isinstance(content, str)
            else json.dumps(content, default=str)
        )
        out.append({
            "role": "user",
            "content": f"[tool result from earlier turns]\n{text}",
        })
      continue
    close_pending()
    if role == "assistant" and message.get("tool_calls"):
      calls = [
          call
          for call in message["tool_calls"]
          if isinstance(call, dict) and call.get("id")
      ]
      assistant = dict(message)
      if calls:
        assistant["tool_calls"] = calls
        out.append(assistant)
        for call in calls:
          pending[call["id"]] = len(out) - 1
      elif assistant.get("content"):
        assistant.pop("tool_calls", None)
        out.append(assistant)
    else:
      out.append(message)
  close_pending()
  return [message for message in out if message is not None]


async def maybe_compact(session, messages, meter=None):
  """Compacts `messages` in place when the estimate exceeds the threshold.

  Grafted from `custom-openai`'s `compact()`, simplified for this
  non-streaming loop: the older turns (all but the first two and a
  recent tail) are replaced by model-written notes, so the run can
  continue. The tail starts at an aligned cut -- never inside a tool
  block -- and both the notes call and the compacted conversation are
  passed through `sanitize_tool_pairing`, so compaction cannot orphan
  a tool result or strand an unanswered tool call. A failed notes
  call leaves the conversation untouched (apart from pairing repair).

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place when compacted.
    meter: Optional `Meter` recording the notes call's usage.

  Returns:
    `True` when the conversation was compacted.
  """
  messages[:] = sanitize_tool_pairing(messages)
  if estimate_prompt_tokens(messages) <= COMPACT_AT_TOKENS:
    return False
  cut = len(messages) - 6
  while cut > 3 and messages[cut]["role"] == "tool":
    cut -= 1
  if cut < 10:  # too few turns to be worth a notes call
    return False
  try:
      if meter is not None and not meter.reserve(): return False
      reply = await client.chat.completions.create(
        model=MODEL,
        messages=marked(sanitize_tool_pairing(
            messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}]
        )),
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
  # Tail from the aligned `cut`, not a fixed last-six slice: when the
  # cut backed up over a tool block, `messages[-6:]` would start
  # mid-block and orphan its tool results (Cohere: 400 "tool call id
  # not found").
  messages[:] = sanitize_tool_pairing(messages[:2] + [
      {"role": "user", "content": f"[notes from earlier turns]\n{text}"}
  ] + messages[cut:])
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


def _tool_signature(call):
  fn = call.get("function") or {}
  return (fn.get("name", ""), fn.get("arguments", ""))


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
  last_tool_sig, tool_streak, repeat_stop = None, 0, False
  while True:
    left = session.time_left()  # None when the task has no time limit
    calls_used = max(getattr(meter, "calls", 0), getattr(meter, "attempts", 0)) if meter else 0
    if MAX_MODEL_CALLS > 0 and calls_used >= MAX_MODEL_CALLS:
      return head  # cap reached: stop gracefully, written files stay
    wrap_up = (left is not None and left < until) or repeat_stop or (MAX_MODEL_CALLS > 0 and calls_used >= MAX_MODEL_CALLS - 1)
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
    if meter is not None:
      reserve_ok=meter.reserve()
    if meter is not None and not reserve_ok: return head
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
      sig = _tool_signature(call)
      tool_streak = tool_streak + 1 if sig == last_tool_sig else 1
      last_tool_sig = sig
      if tool_streak >= 4:
        repeat_stop = True
        content = "STOP: same tool call with identical arguments 4 times in a row; not executed. Wrapping up with current files."
      elif tool_streak == 3:
        content = "WARNING: same tool call with identical arguments 3 times in a row; not executed. Change approach or finish; a 4th identical call stops tool use."
      else:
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


# Cap on input files named in the worker prompt; beyond this the worker
# is told to list the rest itself.
MAX_INPUT_LISTING = 100
# Cap on the workdir snapshot used as the harvest baseline; a task
# with more files than this still harvests, but inputs past the cap
# are unknown to the baseline and could be mistaken for new files.
MAX_WORKDIR_SNAPSHOT = 10000
# Harvest safety caps: a runaway worker must not flood the scratch
# mirror (and the artifacts budget) with intermediate junk.
MAX_HARVEST_FILES = 100
MAX_HARVEST_FILE_BYTES = 128 * 1024 * 1024
MAX_HARVEST_TOTAL_BYTES = 256 * 1024 * 1024
# Never harvested: bytecode and OS litter. Log files are harvested
# (they can be the deliverable) but annotated in the log line.
HARVEST_SKIP_EXTS = {".pyc", ".pyo"}
HARVEST_SKIP_NAMES = {".DS_Store", "Thumbs.db"}
# Directory names that mark a likely deliverable location; harvested
# first when the caps bite.
HARVEST_PRIORITY_DIRS = {"output", "outputs", "results", "deliverables"}


async def list_workdir_files(session, limit):
  """Lists files under the workdir, excluding scratch/VCS/cache dirs.

  Returns:
    List of `(path, size_bytes)` sorted by path, at most `limit`
    entries.
  """
  workdir = (session.workdir or "/").rstrip("/") or "/"
  scratch_root = (
      f"/{SCRATCH_ROOT}" if workdir == "/" else f"{workdir}/{SCRATCH_ROOT}"
  )
  prune = " -o ".join(
      f"-path {shlex.quote(p)}" for p in (
          scratch_root, "*/.git", "*/__pycache__", "*/node_modules",
          "*/.venv", "/proc", "/sys", "/dev",
      )
  )
  command = (
      f"find {shlex.quote(workdir)} -maxdepth 8 "
      f"\\( {prune} \\) -prune -o -type f "
      f"-printf '%s\\t%p\\n' 2>/dev/null | sort -t '\t' -k 2 "
      f"| head -n {limit}"
  )
  result = await session.exec(command)
  if result["exit_code"] != 0:
    return []
  entries = []
  for line in result["output"].splitlines():
    size, sep, path = line.partition("\t")
    if sep and size.strip().isdigit() and path.strip():
      entries.append((path.strip(), int(size)))
  return entries


async def list_input_files(session):
  """Lists task input files already present in the container.

  The worker prompt previously named no inputs at all -- only the
  system prompt said bash starts in the workdir -- and a weak worker
  twice replied that the inputs/tables/standards were absent instead
  of exploring. Naming the files (path + size) up front removes that
  failure mode. The trajectories' own scratch tree and VCS/cache dirs
  are excluded.

  Returns:
    List of `(path, size_bytes)` sorted by path, at most
    `MAX_INPUT_LISTING + 1` entries (the extra entry signals "more").
  """
  return await list_workdir_files(session, MAX_INPUT_LISTING + 1)


def select_harvest_candidates(entries, baseline, scratch):
  """Picks new workdir files worth mirroring into the scratch dir.

  A candidate is a path absent from the pre-trajectory `baseline`
  snapshot (so task inputs are never recycled, even if the worker
  edited them in place), outside the scratch tree, non-empty, and
  not bytecode/OS litter. Caps bound the count and total bytes;
  files under output-like directories win when the caps bite.

  Args:
    entries: `(path, size_bytes)` list from `list_workdir_files`.
    baseline: Set of paths present before the trajectory started.
    scratch: Trajectory scratch dir the files will be mirrored into.

  Returns:
    `(selected, skipped)` lists of `(path, size_bytes)`; `skipped`
    holds candidates dropped by the caps or filters, for logging.
  """
  candidates = []
  skipped = []
  for path, size in entries:
    if path in baseline or path.startswith(scratch.rstrip("/") + "/"):
      continue
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    if (
        size <= 0
        or ext in HARVEST_SKIP_EXTS
        or name in HARVEST_SKIP_NAMES
        or "__pycache__" in path.split("/")
        or ".git" in path.split("/")
    ):
      skipped.append((path, size))
      continue
    candidates.append((path, size))

  def priority(item):
    path, _ = item
    parts = set(path.split("/"))
    return (0 if parts & HARVEST_PRIORITY_DIRS else 1, path)

  candidates.sort(key=priority)
  selected = []
  total = 0
  for path, size in candidates:
    if (
        len(selected) >= MAX_HARVEST_FILES
        or size > MAX_HARVEST_FILE_BYTES
        or total + size > MAX_HARVEST_TOTAL_BYTES
    ):
      skipped.append((path, size))
      continue
    selected.append((path, size))
    total += size
  return selected, skipped


async def harvest_deliverables(session, scratch, baseline, known):
  """Mirrors new workdir files into the scratch dir (harvest fallback).

  The fire-test rerun worker read its inputs but wrote the memo to
  `output/` in the workdir instead of the scratch mirror path;
  `mirrored 0 files`, the empty-output guard fired three times, and
  the score stayed 0. A weak worker cannot be relied on to follow
  the mirror-path instruction, so the harness recovers: any file
  created outside scratch since the trajectory baseline is copied
  to `scratch` + its absolute path, where the self-checks, checkers
  and placeholder detection then see it. Files already mirrored
  (`known` scratch paths) are not overwritten.

  Args:
    session: Active `taskbridge.Session` for the task.
    scratch: Trajectory scratch dir inside the container.
    baseline: Set of workdir paths present before the trajectory.
    known: Current scratch file list from `list_scratch_files`.

  Returns:
    List of scratch paths harvested by this call.
  """
  entries = await list_workdir_files(session, MAX_WORKDIR_SNAPSHOT)
  selected, skipped = select_harvest_candidates(
      entries, baseline, scratch
  )
  harvested = []
  for path, size in selected:
    dest = scratch.rstrip("/") + path
    if dest in known:
      continue
    command = (
        f"mkdir -p {shlex.quote(os.path.dirname(dest))} && "
        f"cp -- {shlex.quote(path)} {shlex.quote(dest)}"
    )
    result = await session.exec(command)
    if result["exit_code"] == 0:
      harvested.append(dest)
      known.append(dest)
      tag = " (log)" if path.lower().endswith(".log") else ""
      await session.log(
          f"harvested deliverable: {path} ({size} bytes){tag} "
          f"-> {dest}"
      )
    else:
      await session.log(f"harvest failed: {path} -> {dest}")
  if skipped:
    await session.log(
        f"harvest skipped {len(skipped)} file(s) "
        f"(junk or over caps): "
        + ", ".join(p for p, _ in skipped[:10])
    )
  return harvested


def format_input_inventory(entries, workdir, scratch):
  """Formats the worker prompt's task-input section.

  Args:
    entries: `(path, size_bytes)` list from `list_input_files`.
    workdir: Container working directory the inputs live under.
    scratch: Trajectory scratch dir deliverables are written to.

  Returns:
    Prompt section naming the inputs, or, when the listing came back
    empty, explicit instructions to explore before claiming anything
    is missing.
  """
  if not entries:
    return (
        "## Task input files\n"
        f"The harness could not list {workdir} for you. Before "
        "claiming any input is missing, list the working directory "
        f"yourself (e.g. `find {workdir} -type f | head -100`), read "
        "the task instructions again for the input paths, and open "
        "the inputs you find. Deliverables go under "
        f"{scratch}, mirroring their final absolute container path."
    )
  shown = entries[:MAX_INPUT_LISTING]
  lines = [f"- {path} ({size} bytes)" for path, size in shown]
  if len(entries) > MAX_INPUT_LISTING:
    lines.append(
        f"- ... and more (list {workdir} yourself for the rest)"
    )
  return (
      "## Task input files\n"
      "These files are already in the container; read the ones the "
      "task refers to before starting, and do not claim inputs, "
      "tables or standards are missing without checking this list "
      "and opening the files:\n" + "\n".join(lines)
  )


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
    `(passed, total, failures)` where `failures` is a list of dicts with
    `command`, `exit_code` and `output` (last 2000 chars) per failed
    command, so the exact error (e.g. an import `AttributeError`) can be
    fed back to the worker in a fix round instead of being discarded.
  """
  commands = ensemble.self_check_commands(files)
  passed = 0
  failures = []
  for command in commands:
    result = await session.exec(command)
    if result["exit_code"] == 0:
      passed += 1
    else:
      failures.append({
          "command": command,
          "exit_code": result["exit_code"],
          "output": (result.get("output") or "")[-2000:],
      })
    await session.log(f"self-check: {command[:120]} -> {result['exit_code']}")
  return passed, len(commands), failures


def format_self_check_failures(failures):
  """Formats self-check failures for the worker's fix-round prompt.

  Args:
    failures: Failure dicts from `run_self_checks`.

  Returns:
    Human-readable block naming each failed command, its exit code and
    the tail of its output (empty string when there are no failures).
  """
  blocks = []
  for failure in failures:
    blocks.append(
        f"Self-check command failed (exit code {failure['exit_code']}):\n"
        f"  {failure['command']}\n"
        f"Output (tail):\n{failure['output']}"
    )
  return "\n\n".join(blocks)


def empty_deliverable_issue(scratch):
  """Synthetic failure issue for a trajectory that wrote no files.

  A worker that replies e.g. "input files not found" without writing
  any deliverable produces no self-check commands and (previously)
  checker verdicts on an empty file list, so no fix round ever fired
  and the task scored 0. This issue guarantees a fix round instead.

  Args:
    scratch: Trajectory scratch dir inside the container.

  Returns:
    Issue text instructing the worker to locate inputs and write the
    required deliverables under the scratch mirror path.
  """
  return (
      "No deliverable files were written: your scratch workspace "
      f"{scratch} is empty, so there is nothing to grade. Do not just "
      "reply that files cannot be found. First list the task's input "
      "files (e.g. find the working directory and read the task "
      "instructions again to locate them), then write every required "
      f"deliverable under {scratch}, mirroring its final absolute "
      "container path (final /app/files/x lives at "
      f"{scratch}/app/files/x). A reply without files scores 0."
  )


# Magic bytes a real file of each binary extension must start with.
BINARY_MAGIC = {
    ".docx": b"PK\x03\x04",  # zip container
    ".xlsx": b"PK\x03\x04",
    ".pptx": b"PK\x03\x04",
    ".zip": b"PK\x03\x04",
    ".pdf": b"%PDF",
    ".png": b"\x89PNG",
    ".jpg": b"\xff\xd8\xff",
    ".jpeg": b"\xff\xd8\xff",
    ".gif": b"GIF8",
}
# Explicit give-up phrasing; only counted in small files, so a real
# memo discussing e.g. missing data at length is not flagged.
PLACEHOLDER_PHRASES = (
    "unable to prepare",
    "cannot prepare",
    "could not prepare",
    "unable to complete",
    "unable to produce",
    "cannot produce",
    "could not find the file",
    "input files not found",
    "required tables",
    "standards were absent",
    "files were absent",
    "not provided to me",
)
PLACEHOLDER_MAX_BYTES = 8192


def classify_placeholder(path, size, head, text):
  """Returns a placeholder issue for one deliverable, or `None`.

  Two narrow checks only, to avoid flagging legitimate small files:
  a binary extension whose content lacks the format's magic bytes
  (the M1.2 rerun wrote a 252-byte plain-text `memo.docx`), and a
  small file whose text is explicit give-up phrasing.
  """
  ext = os.path.splitext(path)[1].lower()
  magic = BINARY_MAGIC.get(ext)
  if magic and not head.startswith(magic):
    return (
        f"Placeholder deliverable: {path} ({size} bytes) has a "
        f"{ext} extension but is not a real {ext} file (wrong file "
        "signature -- it looks like plain text saying the work could "
        "not be done). Generate the real file from the task input "
        "files listed in your instructions, in the format the task "
        "asks for."
    )
  if size <= PLACEHOLDER_MAX_BYTES and text:
    lowered = text.lower()
    for phrase in PLACEHOLDER_PHRASES:
      if phrase in lowered:
        return (
            f"Placeholder deliverable: {path} ({size} bytes) says "
            f"\"{phrase}\" instead of containing the deliverable. "
            "Use the task input files listed in your instructions "
            "and write the real deliverable; a note explaining why "
            "it is missing scores 0."
        )
  return None


async def placeholder_issues(session, files):
  """Synthetic failure issues for placeholder deliverables.

  Reads each file's size, head bytes and (when small) text inside
  the container and classifies them with `classify_placeholder`, so
  a placeholder feeds a fix round exactly like an empty output did.
  """
  if not files:
    return []
  script = (
      "import json,os,sys;"
      "out=[];"
      "[out.append({'path':p,'size':os.path.getsize(p),"
      "'head':open(p,'rb').read(16).hex(),"
      "'text':open(p,'rb').read(8192).decode('utf-8','ignore')"
      " if os.path.getsize(p)<=8192 else ''})"
      " for p in sys.argv[1:] if os.path.isfile(p)];"
      "print(json.dumps(out))"
  )
  command = "python3 -c " + shlex.quote(script) + " " + " ".join(
      shlex.quote(f) for f in files
  )
  result = await session.exec(command)
  if result["exit_code"] != 0:
    return []
  try:
    records = json.loads(result["output"])
  except ValueError:
    return []
  issues = []
  for record in records:
    issue = classify_placeholder(
        record["path"],
        record["size"],
        bytes.fromhex(record["head"]),
        record.get("text", ""),
    )
    if issue:
      issues.append(issue)
  return issues


# A text .docx larger than this is left alone (placeholder detection
# still flags it); real memos are far smaller.
MAX_DOCX_TEXT_BYTES = 2_000_000


def _docx_paragraph(text, style=None):
  """One WordprocessingML paragraph; `style` is a paragraph style id."""
  text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
  text = re.sub(r"`([^`]+)`", r"\1", text)
  ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
  return (
      f"<w:p>{ppr}<w:r><w:t xml:space=\"preserve\">"
      f"{xml_escape(text)}</w:t></w:r></w:p>"
  )


def _docx_table(rows):
  """A WordprocessingML table from rows of cell strings."""
  out = [
      '<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/>'
      '<w:tblW w:w="0" w:type="auto"/></w:tblPr>'
  ]
  for row in rows:
    out.append("<w:tr>")
    for cell in row:
      out.append(f"<w:tc>{_docx_paragraph(cell.strip())}</w:tc>")
    out.append("</w:tr>")
  out.append("</w:tbl>")
  return "".join(out)


def markdown_to_docx_bytes(text):
  """Builds a minimal valid .docx from plain text / Markdown.

  Standard library only (zipfile + hand-written WordprocessingML), so
  it works in the harness process with no python-docx dependency.
  Headings (`#`..`######`), paragraphs, bullet/numbered lines and
  pipe tables are converted coarsely; inline `**bold**` and code
  ticks are stripped to their text. The result starts with the zip
  magic bytes, so placeholder detection passes it as a real .docx.

  Args:
    text: Deliverable content as plain text or Markdown.

  Returns:
    Bytes of a valid .docx (OOXML zip) document.
  """
  body = []
  lines = text.replace("\r\n", "\n").split("\n")
  i = 0
  while i < len(lines):
    line = lines[i].rstrip()
    stripped = line.strip()
    if not stripped:
      i += 1
      continue
    # Pipe table: header row, --- separator row, then body rows.
    if (
        stripped.startswith("|")
        and i + 1 < len(lines)
        and re.fullmatch(r"\|?[\s:|-]+\|?", lines[i + 1].strip())
        and "-" in lines[i + 1]
    ):
      rows = [[c for c in stripped.strip("|").split("|")]]
      i += 2
      while i < len(lines) and lines[i].strip().startswith("|"):
        rows.append([c for c in lines[i].strip().strip("|").split("|")])
        i += 1
      body.append(_docx_table(rows))
      continue
    heading = re.match(r"(#{1,6})\s+(.*)", stripped)
    if heading:
      level = min(len(heading.group(1)), 3)
      body.append(_docx_paragraph(heading.group(2), f"Heading{level}"))
    elif re.match(r"[-*+]\s+", stripped):
      body.append(_docx_paragraph("• " + stripped[2:]))
    else:
      body.append(_docx_paragraph(stripped))
    i += 1
  if not body:
    body.append(_docx_paragraph(""))
  document = (
      '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
      '<w:document xmlns:w="http://schemas.openxmlformats.org/'
      'wordprocessingml/2006/main"><w:body>'
      + "".join(body)
      + "</w:body></w:document>"
  )
  styles = (
      '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
      '<w:styles xmlns:w="http://schemas.openxmlformats.org/'
      'wordprocessingml/2006/main">'
      + "".join(
          f'<w:style w:type="paragraph" w:styleId="Heading{n}">'
          f'<w:name w:val="heading {n}"/><w:pPr><w:outlineLvl '
          f'w:val="{n - 1}"/></w:pPr><w:rPr><w:b/><w:sz '
          f'w:val="{36 - 4 * n}"/></w:rPr></w:style>'
          for n in (1, 2, 3)
      )
      + '<w:style w:type="table" w:styleId="TableGrid">'
      '<w:name w:val="Table Grid"/><w:tblPr><w:tblBorders>'
      + "".join(
          f'<w:{edge} w:val="single" w:sz="4"/>'
          for edge in ("top", "left", "bottom", "right", "insideH",
                       "insideV")
      )
      + "</w:tblBorders></w:tblPr></w:style></w:styles>"
  )
  content_types = (
      '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
      '<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
      'content-types">'
      '<Default Extension="rels" ContentType="application/vnd.'
      'openxmlformats-package.relationships+xml"/>'
      '<Default Extension="xml" ContentType="application/xml"/>'
      '<Override PartName="/word/document.xml" ContentType="application/'
      'vnd.openxmlformats-officedocument.wordprocessingml.document.'
      'main+xml"/>'
      '<Override PartName="/word/styles.xml" ContentType="application/'
      'vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
      "</Types>"
  )
  rels = (
      '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
      '<Relationships xmlns="http://schemas.openxmlformats.org/'
      'package/2006/relationships">'
      '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
      'officeDocument/2006/relationships/officeDocument" '
      'Target="word/document.xml"/></Relationships>'
  )
  doc_rels = (
      '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
      '<Relationships xmlns="http://schemas.openxmlformats.org/'
      'package/2006/relationships">'
      '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
      'officeDocument/2006/relationships/styles" '
      'Target="styles.xml"/></Relationships>'
  )
  buffer = io.BytesIO()
  with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("[Content_Types].xml", content_types)
    archive.writestr("_rels/.rels", rels)
    archive.writestr("word/document.xml", document)
    archive.writestr("word/styles.xml", styles)
    archive.writestr("word/_rels/document.xml.rels", doc_rels)
  return buffer.getvalue()


def _is_probably_text(data):
  """True when `data` decodes as mostly-printable UTF-8 text."""
  if not data or len(data) > MAX_DOCX_TEXT_BYTES:
    return False
  try:
    text = data.decode("utf-8")
  except UnicodeDecodeError:
    return False
  printable = sum(ch.isprintable() or ch in "\n\r\t" for ch in text)
  return printable >= 0.95 * len(text)


async def convert_text_docx_files(session, files):
  """Converts plain-text .docx deliverables into real .docx files.

  Three fire-test rounds scored 0 because the worker wrote memo text
  into a .docx path; placeholder detection flagged it but the model
  could not produce OOXML. Format is mechanical, so the harness does
  it: a .docx whose content is plain text/Markdown is rewritten in
  place as a valid docx (see `markdown_to_docx_bytes`) before
  placeholder detection and checkers run. A real docx (zip magic) is
  left untouched, and so is explicit give-up text -- converting
  "unable to prepare" would launder a placeholder into a valid file;
  it stays flagged and feeds a fix round instead.

  TODO(xlsx): the same fallback for plain-text/CSV .xlsx (minimal
  OOXML spreadsheet via zipfile) is not implemented yet.

  Args:
    session: Active `taskbridge.Session` for the task.
    files: Deliverable file paths under the scratch dir.

  Returns:
    List of paths converted by this call.
  """
  converted = []
  for path in files:
    if os.path.splitext(path)[1].lower() != ".docx":
      continue
    try:
      data = await session.read_file(path)
    except Exception:  # unreadable: placeholder detection will flag it
      continue
    if data.startswith(BINARY_MAGIC[".docx"]):
      continue  # already a real docx
    if not _is_probably_text(data):
      continue
    text = data.decode("utf-8", "replace")
    if len(data) <= PLACEHOLDER_MAX_BYTES and any(
        phrase in text.lower() for phrase in PLACEHOLDER_PHRASES
    ):
      continue  # give-up note, not a memo: keep it a placeholder
    docx = markdown_to_docx_bytes(text)
    try:
      await session.write_file(path, docx)
    except Exception:
      continue
    await session.log(
        f"converted text deliverable to docx: {path} "
        f"({len(data)} -> {len(docx)} bytes)"
    )
    converted.append(path)
  return converted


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
  mirroring their final absolute paths. Self-checks execute code
  deliverables and checkers verify the scratch files; both feed fix
  rounds (max `MAX_FIX_ROUNDS`), with self-check failure output quoted
  verbatim so runtime errors are visible and fixable.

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
    `self_checks` (a `(passed, total, failures)` tuple from the last
    self-check run in this trajectory).
  """
  strategy = ensemble.STRATEGIES[key]
  scratch = scratch_path(session, key)
  start, end = traj_window(session, total, remaining)
  untils = (
      traj_untils(start, end)
      if start is not None
      else {"worker": 0, "verify": 0, "fix": 0}
  )
  # Snapshot the workdir before the worker runs: it names the inputs
  # in the prompt and is the baseline the harvest fallback diffs
  # against, so inputs are never recycled as deliverables.
  snapshot = await list_workdir_files(session, MAX_WORKDIR_SNAPSHOT)
  baseline = {path for path, _ in snapshot}
  inventory = format_input_inventory(
      snapshot[:MAX_INPUT_LISTING + 1], session.workdir, scratch
  )
  harvested = []
  converted = []
  worker_prompt = (
      f"{task}\n\n## Plan\n{plan}\n\n## Strategy ({strategy['title']})\n"
      f"{strategy['prompt']}\n\n{inventory}\n\n## Workspace\n"
      f"Write every deliverable under {scratch}, mirroring its final"
      " absolute container path (final /app/files/x lives at"
      f" {scratch}/app/files/x). Do not write outside"
      f" {scratch}. For a .docx deliverable you may write plain"
      " text or Markdown content at the .docx path (or draft it as"
      " .md first); the harness converts text at a .docx path into a"
      " real Word file, so spend your effort on the content, not"
      " the file format."
  )
  work = conversation(WORKER_SYS, session, worker_prompt)
  summary = await agent(
      session, work, worker_tools(), untils["worker"], meter=meter
  )
  files = await list_scratch_files(session, scratch)
  # Harvest fallback: recover deliverables the worker wrote outside
  # the scratch mirror (e.g. workdir/output/) before judging the
  # trajectory empty or placeholder-only.
  harvested += await harvest_deliverables(
      session, scratch, baseline, files
  )
  if harvested:
    files = await list_scratch_files(session, scratch)
  # Format fallback: text written at a .docx path becomes a real
  # docx before placeholder detection judges it.
  converted += await convert_text_docx_files(session, files)
  placeholders = await placeholder_issues(session, files)
  if placeholders:
    await session.log(
        f"placeholder deliverable: {len(placeholders)} file(s) flagged"
    )
  if files:
    self_checks = await run_self_checks(session, files)
    checkers = await run_checkers(
        session, task, scratch, files, untils["worker"], untils["verify"],
        meter
    )
  else:
    # Empty-output guard: no deliverables means nothing for the
    # self-checks or checkers to review; skip both (saves checker
    # tokens) and let the synthetic empty-deliverable issue below
    # guarantee a fix round.
    await session.log("empty deliverable: worker wrote no files")
    self_checks = (0, 0, [])
    checkers = []
  for _ in range(MAX_FIX_ROUNDS):
    failed = [c for c in checkers if not c[1]]
    self_failures = self_checks[2]
    if files and not failed and not self_failures and not placeholders:
      break
    if not time_for(session, untils["fix"]):
      break
    sections = []
    if not files:
      sections.append(empty_deliverable_issue(scratch))
    if placeholders:
      sections.append("\n".join(placeholders))
    if self_failures:
      sections.append(
          "Your code deliverables failed the harness self-checks"
          " (the commands were actually executed):\n"
          + format_self_check_failures(self_failures)
      )
    if failed:
      issues = "\n".join(
          f"{kind}: " + "; ".join(iss) for kind, _, iss in failed
      )
      sections.append(
          "Independent checkers reviewed your files and found these"
          f" gaps:\n{issues}"
      )
    work.append({
        "role": "user",
        "content": (
            "\n\n".join(sections)
            + "\n\nFix them, then reply with your updated summary."
        ),
    })
    summary = (
        await agent(
            session, work, worker_tools(), untils["fix"], meter=meter
        )
        or summary
    )
    files = await list_scratch_files(session, scratch)
    # Harvest again after every fix round: a worker that wrote to
    # the wrong path once tends to do it again.
    new_harvest = await harvest_deliverables(
        session, scratch, baseline, files
    )
    if new_harvest:
      harvested += new_harvest
      files = await list_scratch_files(session, scratch)
    converted += await convert_text_docx_files(session, files)
    placeholders = await placeholder_issues(session, files)
    if placeholders:
      await session.log(
          f"placeholder deliverable: still {len(placeholders)} after fix"
      )
    if not files:
      # Still (or newly) empty: the empty-deliverable issue fires
      # again next round; skip self-checks/checkers on nothing.
      await session.log("empty deliverable: still no files after fix")
      self_checks = (0, 0, [])
      checkers = []
      continue
    if time_for(session, untils["fix"]):
      self_checks = await run_self_checks(session, files)
    # No time left to re-verify: keep the previous self-check result,
    # so a known failure stays a failure instead of a vacuous PASS.
    if not checkers:
      # Checkers were skipped on empty output; now that files exist,
      # run the full checker ensemble in the remaining fix window.
      # Out of time, run_checkers records skipped FAILs, never PASS.
      checkers = await run_checkers(
          session, task, scratch, files, untils["verify"], untils["fix"],
          meter
      )
      continue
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
  if not files and not checkers:
    # Fix rounds exhausted (or out of time) with still no deliverables:
    # record explicit checker FAILs so empty output never reads as a
    # vacuous PASS in the trajectory record.
    checkers = [
        (kind, False, [empty_deliverable_issue(scratch)])
        for kind, _ in ensemble.CHECKERS
    ]
  if placeholders:
    # Fix rounds exhausted with placeholders still in place: record an
    # explicit FAIL so a placeholder never reads as a checker PASS.
    checkers = checkers + [("placeholder", False, placeholders)]
  return {
      "key": key,
      "scratch": scratch,
      "summary": summary or "",
      "files": files,
      "checkers": checkers,
      "self_checks": self_checks,
      "placeholder_issues": placeholders,
      "harvested": harvested,
      "converted_docx": converted,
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
  budget=CallBudget(); plan_meter=Meter(budget)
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
  agg_meter=Meter(budget)
  values_by_traj = {}
  keys = ["A", "B", "C"][:n]
  for i, key in enumerate(keys):
    meter=Meter(budget)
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
    # Re-run at aggregation for a fresh verdict on the final files;
    # each record is (passed, total, failures) and selection below
    # compares (passed, total), so failures stay available for logging.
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
