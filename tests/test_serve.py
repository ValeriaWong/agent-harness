"""Smoke test for serve.py: imports cleanly and exposes the harness API.

No model calls, no Docker. Requires the `openai` and `websockets`
packages (see requirements.txt). Run:
    python3 -m unittest discover -s tests -v
"""

import asyncio
import io
import json
import os
import sys
import unittest
import zipfile
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("MODEL_NAME", "google-cloud/gemini-3.8-flash")
# Dummy key so the module-level AsyncOpenAI client can be constructed at
# import time; no call is ever made with it in these tests.
os.environ.setdefault("OPENAI_API_KEY", "test-dummy-key")

import serve


class TestServeModule(unittest.TestCase):
  def test_model_and_effort(self):
    self.assertEqual(serve.MODEL, "google-cloud/gemini-3.8-flash")
    self.assertEqual(serve.EFFORT, "high")

  def test_tools(self):
    names = {t["function"]["name"] for t in serve.TOOLS}
    self.assertEqual(
        names, {"bash", "read_file", "write_file", "edit_file"}
    )
    read_names = {t["function"]["name"] for t in serve.READ_ONLY}
    self.assertEqual(read_names, {"bash", "read_file"})

  def test_entry_points(self):
    self.assertTrue(callable(serve.solve))
    self.assertTrue(callable(serve.agent))
    self.assertTrue(callable(serve.run_tool))
    self.assertTrue(callable(serve.maybe_compact))
    self.assertTrue(callable(serve.conversation))

  def test_meter(self):
    meter = serve.Meter()
    self.assertEqual(meter.record("T-A")["calls"], 0)

    class Usage:
      prompt_tokens = 100
      completion_tokens = 20
      prompt_tokens_details = None

    meter.add(Usage())
    record = meter.record("T-A")
    self.assertEqual(record["input_tokens"], 100)
    self.assertEqual(record["output_tokens"], 20)
    self.assertEqual(record["calls"], 1)

  def test_estimate_prompt_tokens(self):
    messages = [{"role": "user", "content": "x" * 400}]
    self.assertGreater(serve.estimate_prompt_tokens(messages), 0)

  def test_scratch_path(self):
    class Session:
      workdir = "/app"

    self.assertEqual(
        serve.scratch_path(Session(), "A"), "/app/ensemble/traj-A"
    )

    class RootSession:
      workdir = "/"

    self.assertEqual(
        serve.scratch_path(RootSession(), "B"), "/ensemble/traj-B"
    )

  def test_self_check_failure_reaches_fix_round(self):
    """Regression: a crashing solution.py must feed its error to the fix.

    The Cohere pilot scored 0 because solution.py raised
    AttributeError: module 'ifcopenshell' has no attribute 'api' at
    verifier time, while the harness discarded the self-check output
    and (at N=1) never ran a fix round. The failure command, exit code
    and output tail must reach the worker's fix-round prompt.
    """
    traceback = (
        "Traceback (most recent call last):\n"
        '  File "solution.py", line 3, in <module>\n'
        "    ifcopenshell.api.run()\n"
        "AttributeError: module 'ifcopenshell' has no attribute 'api'"
    )
    solution = "/app/ensemble/traj-A/app/solution.py"

    class Session:
      workdir = "/app"

      def __init__(self):
        self.exec_calls = 0

      def time_left(self):
        return None

      async def log(self, text):
        pass

      async def exec(self, command):
        # Fail only the first solution.py self-check; other execs
        # (input listing, placeholder scan) succeed.
        if "solution.py" in command and "getsize" not in command:
          self.exec_calls += 1
          if self.exec_calls == 1:
            return {"exit_code": 1, "output": traceback}
        return {"exit_code": 0, "output": "ok"}

    # The failure record itself carries command, exit code and output.
    record_session = Session()
    passed, total, failures = asyncio.run(
        serve.run_self_checks(record_session, [solution])
    )
    self.assertEqual((passed, total), (0, 1))
    self.assertEqual(failures[0]["exit_code"], 1)
    self.assertIn("python3 solution.py", failures[0]["command"])
    self.assertIn("ifcopenshell", failures[0]["output"])
    self.assertIn("AttributeError", failures[0]["output"])

    prompts = []

    async def fake_agent(session, messages, tools, until, meter=None):
      prompts.append([dict(m) for m in messages])
      return "summary"

    async def fake_list_files(session, scratch):
      return [solution]

    async def fake_checkers(session, task, scratch, files, start, end, meter):
      return [(kind, True, []) for kind, _ in serve.ensemble.CHECKERS]

    session = Session()
    with mock.patch.object(serve, "agent", fake_agent), mock.patch.object(
        serve, "list_scratch_files", fake_list_files
    ), mock.patch.object(serve, "run_checkers", fake_checkers):
      result = asyncio.run(
          serve.run_trajectory(
              session, "task", "plan", "A", None, 1, serve.Meter()
          )
      )

    # Worker ran, then exactly one fix round triggered by the
    # self-check failure alone (all checkers passed).
    self.assertEqual(len(prompts), 2)
    fix_prompt = prompts[1][-1]["content"]
    self.assertIn("python3 solution.py", fix_prompt)
    self.assertIn("exit code 1", fix_prompt)
    self.assertIn("AttributeError", fix_prompt)
    self.assertIn("ifcopenshell", fix_prompt)
    # After the fix the self-check was re-run and now passes.
    self.assertEqual(result["self_checks"], (1, 1, []))

  def test_empty_deliverable_triggers_fix_round(self):
    """Regression: a worker writing no files must get a fix round.

    The M1.2 rubric pilot scored 0 because the worker replied that
    input files could not be found and wrote no deliverable; with no
    files there were no self-check commands and no fix round fired.
    The empty-output guard must skip checkers on the empty list
    (saving tokens), feed a synthetic issue into a fix round, and
    run the full checkers once files exist.
    """
    memo = "/app/ensemble/traj-A/app/files/memo.md"

    class Session:
      workdir = "/app"

      def time_left(self):
        return None

      async def log(self, text):
        pass

      async def exec(self, command):
        return {"exit_code": 0, "output": "ok"}

    prompts = []
    listings = [[], [memo]]

    async def fake_agent(session, messages, tools, until, meter=None):
      prompts.append([dict(m) for m in messages])
      return "summary"

    async def fake_list_files(session, scratch):
      return listings.pop(0) if listings else [memo]

    checker_calls = []

    async def fake_checkers(session, task, scratch, files, start, end, meter):
      checker_calls.append(list(files))
      return [(kind, True, []) for kind, _ in serve.ensemble.CHECKERS]

    with mock.patch.object(serve, "agent", fake_agent), mock.patch.object(
        serve, "list_scratch_files", fake_list_files
    ), mock.patch.object(serve, "run_checkers", fake_checkers):
      result = asyncio.run(
          serve.run_trajectory(
              Session(), "task", "plan", "A", None, 1, serve.Meter()
          )
      )

    # Worker ran, then exactly one fix round triggered by the empty
    # output alone; checkers ran only after files existed.
    self.assertEqual(len(prompts), 2)
    fix_prompt = prompts[1][-1]["content"]
    self.assertIn("No deliverable files were written", fix_prompt)
    self.assertIn("list the task's input files", fix_prompt)
    self.assertIn("scores 0", fix_prompt)
    self.assertEqual(checker_calls, [[memo]])
    self.assertEqual(result["files"], [memo])
    self.assertTrue(all(c[1] for c in result["checkers"]))

  def test_input_inventory_in_worker_prompt(self):
    """Regression: the worker prompt must name the task input files.

    The rubric pilot worker twice claimed inputs/tables/standards
    were absent; the prompt named no inputs, only the system prompt
    said bash starts in the workdir. The first worker prompt must
    list input paths with sizes.
    """
    memo = "/app/ensemble/traj-A/app/files/memo.md"

    class Session:
      workdir = "/app"

      def time_left(self):
        return None

      async def log(self, text):
        pass

      async def exec(self, command):
        if command.startswith("find /app -maxdepth"):
          return {
              "exit_code": 0,
              "output": (
                  "4096\t/app/files/fire_test_tables.xlsx\n"
                  "2048\t/app/files/standards.pdf\n"
              ),
          }
        return {"exit_code": 0, "output": "ok"}

    prompts = []

    async def fake_agent(session, messages, tools, until, meter=None):
      prompts.append([dict(m) for m in messages])
      return "summary"

    async def fake_list_files(session, scratch):
      return [memo]

    async def fake_checkers(session, task, scratch, files, start, end, meter):
      return [(kind, True, []) for kind, _ in serve.ensemble.CHECKERS]

    with mock.patch.object(serve, "agent", fake_agent), mock.patch.object(
        serve, "list_scratch_files", fake_list_files
    ), mock.patch.object(serve, "run_checkers", fake_checkers):
      asyncio.run(
          serve.run_trajectory(
              Session(), "task", "plan", "A", None, 1, serve.Meter()
          )
      )

    self.assertEqual(len(prompts), 1)
    first_prompt = prompts[0][-1]["content"]
    self.assertIn("## Task input files", first_prompt)
    self.assertIn("/app/files/fire_test_tables.xlsx (4096 bytes)",
                  first_prompt)
    self.assertIn("/app/files/standards.pdf (2048 bytes)", first_prompt)
    self.assertIn("do not claim inputs", first_prompt)

  def test_placeholder_docx_triggers_fix_round(self):
    """Regression: a plain-text memo.docx must feed a fix round.

    The guard rerun scored 0 because the worker wrote a 252-byte
    plain-text memo.docx saying it was unable to prepare the memo;
    the empty-output guard did not fire (a file existed) and the
    placeholder was never named as the failure. Magic-byte and
    give-up-phrase detection must trigger the fix round.
    """
    memo = "/app/ensemble/traj-A/app/files/memo.docx"
    placeholder_text = (
        "I was unable to prepare the memo; the required tables and "
        "standards were absent."
    )

    class Session:
      workdir = "/app"

      def __init__(self):
        self.placeholder_calls = 0

      def time_left(self):
        return None

      async def log(self, text):
        pass

      async def exec(self, command):
        if "placeholder" in command or "getsize" in command:
          self.placeholder_calls += 1
          if self.placeholder_calls == 1:
            record = {
                "path": memo,
                "size": len(placeholder_text),
                "head": placeholder_text[:16].encode().hex(),
                "text": placeholder_text,
            }
          else:
            record = {
                "path": memo,
                "size": 4096,
                "head": b"PK\x03\x04".hex(),
                "text": "",
            }
          return {"exit_code": 0, "output": json.dumps([record])}
        return {"exit_code": 0, "output": "ok"}

    prompts = []

    async def fake_agent(session, messages, tools, until, meter=None):
      prompts.append([dict(m) for m in messages])
      return "summary"

    async def fake_list_files(session, scratch):
      return [memo]

    async def fake_checkers(session, task, scratch, files, start, end, meter):
      return [(kind, True, []) for kind, _ in serve.ensemble.CHECKERS]

    with mock.patch.object(serve, "agent", fake_agent), mock.patch.object(
        serve, "list_scratch_files", fake_list_files
    ), mock.patch.object(serve, "run_checkers", fake_checkers):
      result = asyncio.run(
          serve.run_trajectory(
              Session(), "task", "plan", "A", None, 1, serve.Meter()
          )
      )

    # Exactly one fix round, triggered by the placeholder alone (all
    # checkers passed), naming the file and the signature problem.
    self.assertEqual(len(prompts), 2)
    fix_prompt = prompts[1][-1]["content"]
    self.assertIn("Placeholder deliverable", fix_prompt)
    self.assertIn("memo.docx", fix_prompt)
    self.assertIn("not a real .docx file", fix_prompt)
    self.assertEqual(result["placeholder_issues"], [])
    self.assertTrue(all(c[1] for c in result["checkers"]))

  def test_harvest_recovers_output_dir_deliverable(self):
    """Regression: deliverables written outside scratch are harvested.

    The fire-test rerun worker read its inputs but wrote the memo
    under workdir/output/ instead of the scratch mirror path;
    mirrored 0 files, the empty guard fired three times, score 0.
    The harvest fallback must diff the workdir against the
    pre-trajectory baseline, copy new files into the scratch mirror
    (never recycling task inputs), and let checkers see them.
    """
    dest = "/app/ensemble/traj-A/app/output/memo.md"
    inputs = (
        "4096\t/app/files/fire_test_tables.xlsx\n"
        "2048\t/app/files/standards.pdf\n"
    )

    class Session:
      workdir = "/app"

      def __init__(self):
        self.find_calls = 0
        self.cp_commands = []
        self.logs = []

      def time_left(self):
        return None

      async def log(self, text):
        self.logs.append(text)

      async def exec(self, command):
        if command.startswith("find /app -maxdepth"):
          self.find_calls += 1
          if self.find_calls == 1:
            # Baseline snapshot before the worker: inputs only.
            return {"exit_code": 0, "output": inputs}
          return {
              "exit_code": 0,
              "output": inputs
              + "1500\t/app/output/memo.md\n"
              + "900\t/app/output/__pycache__/memo.cpython-312.pyc\n",
          }
        if command.startswith("mkdir -p"):
          self.cp_commands.append(command)
          return {"exit_code": 0, "output": ""}
        if "getsize" in command:
          record = {
              "path": dest,
              "size": 1500,
              "head": b"# Validation memo".hex(),
              "text": "# Validation memo\nAll checks pass.",
          }
          return {"exit_code": 0, "output": json.dumps([record])}
        return {"exit_code": 0, "output": "ok"}

    session = Session()
    prompts = []

    async def fake_agent(session, messages, tools, until, meter=None):
      prompts.append([dict(m) for m in messages])
      return "summary"

    async def fake_list_files(session, scratch):
      # Scratch is empty until the harvest copies the memo in.
      return [dest] if session.cp_commands else []

    checker_calls = []

    async def fake_checkers(session, task, scratch, files, start, end, meter):
      checker_calls.append(list(files))
      return [(kind, True, []) for kind, _ in serve.ensemble.CHECKERS]

    with mock.patch.object(serve, "agent", fake_agent), mock.patch.object(
        serve, "list_scratch_files", fake_list_files
    ), mock.patch.object(serve, "run_checkers", fake_checkers):
      result = asyncio.run(
          serve.run_trajectory(
              session, "task", "plan", "A", None, 1, serve.Meter()
          )
      )

    # No fix round needed: the harvested memo reached the checkers.
    self.assertEqual(len(prompts), 1)
    self.assertEqual(result["files"], [dest])
    self.assertEqual(result["harvested"], [dest])
    self.assertEqual(checker_calls, [[dest]])
    self.assertTrue(all(c[1] for c in result["checkers"]))
    # Only the new memo was copied; inputs and bytecode were not.
    self.assertEqual(len(session.cp_commands), 1)
    self.assertIn("/app/output/memo.md", session.cp_commands[0])
    self.assertNotIn("fire_test_tables", session.cp_commands[0])
    self.assertTrue(
        any("harvested deliverable" in line for line in session.logs)
    )

  def test_select_harvest_candidates_filters_and_caps(self):
    """Harvest selection excludes inputs/junk and enforces caps."""
    scratch = "/app/ensemble/traj-A"
    baseline = {"/app/files/input.xlsx"}
    entries = [
        ("/app/files/input.xlsx", 4096),  # input: never recycled
        ("/app/ensemble/traj-A/app/memo.md", 100),  # already scratch
        ("/app/output/empty.md", 0),  # zero-byte: not a deliverable
        ("/app/output/x.pyc", 500),  # bytecode junk
        ("/app/output/run.log", 800),  # logs are kept
        ("/app/output/memo.docx", 2000),
        ("/app/huge.bin", serve.MAX_HARVEST_FILE_BYTES + 1),
    ]
    selected, skipped = serve.select_harvest_candidates(
        entries, baseline, scratch
    )
    self.assertEqual(
        [p for p, _ in selected],
        ["/app/output/memo.docx", "/app/output/run.log"],
    )
    skipped_paths = [p for p, _ in skipped]
    self.assertIn("/app/output/x.pyc", skipped_paths)
    self.assertIn("/app/huge.bin", skipped_paths)
    self.assertNotIn("/app/files/input.xlsx", skipped_paths)

  def test_text_docx_converted_to_valid_docx(self):
    """Regression: memo text at a .docx path becomes a real docx.

    Three fire-test rounds scored 0 with plain text in memo.docx;
    placeholder detection flagged it but the model could not emit
    OOXML. The harness converts text/Markdown to a valid docx,
    leaves a real docx untouched, and refuses to launder explicit
    give-up text into a valid file.
    """
    memo_text = (
        "# Validation Memo\n\n"
        "The **fire test** passed & met EI19.\n\n"
        "| Check | Result |\n|---|---|\n| EI19 | Pass |\n"
    )
    docx = serve.markdown_to_docx_bytes(memo_text)
    self.assertTrue(docx.startswith(b"PK\x03\x04"))
    with zipfile.ZipFile(io.BytesIO(docx)) as archive:
      self.assertIsNone(archive.testzip())
      document = archive.read("word/document.xml").decode("utf-8")
    self.assertIn("Validation Memo", document)
    self.assertIn("fire test", document)
    self.assertIn("&amp;", document)
    self.assertIn("<w:tbl>", document)
    self.assertIn("EI19", document)
    # Converted output passes the placeholder magic check.
    self.assertIsNone(
        serve.classify_placeholder(
            "/x/memo.docx", len(docx), docx[:16], ""
        )
    )

    real_docx = serve.markdown_to_docx_bytes("Already real.")
    give_up = b"I was unable to prepare the memo."
    store = {
        "/x/memo.docx": memo_text.encode(),
        "/x/real.docx": real_docx,
        "/x/giveup.docx": give_up,
        "/x/notes.md": b"# not a docx",
    }
    logs = []

    class Session:
      async def read_file(self, path):
        return store[path]

      async def write_file(self, path, data):
        store[path] = bytes(data)
        return len(data)

      async def log(self, text):
        logs.append(text)

    converted = asyncio.run(
        serve.convert_text_docx_files(Session(), list(store))
    )
    self.assertEqual(converted, ["/x/memo.docx"])
    self.assertTrue(store["/x/memo.docx"].startswith(b"PK\x03\x04"))
    self.assertEqual(store["/x/real.docx"], real_docx)
    self.assertEqual(store["/x/giveup.docx"], give_up)
    self.assertTrue(any("converted" in line for line in logs))

  def assert_tool_pairing(self, messages):
    """Strict OpenAI-style pairing check, as Cohere enforces it."""
    pending = set()
    for message in messages:
      if message["role"] == "tool":
        self.assertIn(
            message.get("tool_call_id"), pending,
            f"orphan tool result: {message}",
        )
        pending.discard(message["tool_call_id"])
        continue
      self.assertEqual(
          pending, set(), f"unanswered tool calls before {message}"
      )
      if message["role"] == "assistant":
        for call in message.get("tool_calls") or []:
          pending.add(call["id"])
    self.assertEqual(pending, set(), "unanswered tool calls at end")

  def test_compaction_preserves_tool_pairing(self):
    """Regression: compaction must not orphan tool results.

    With COMPACT_AT_TOKENS=30000 the pilot died on Cohere's 400
    "tool call id not found": the cut backed up over a tool block,
    but the compacted conversation kept a fixed last-six slice that
    started mid-block, so tool results lost their assistant
    tool_calls turn. The tail must start at the aligned cut.
    """

    def call(call_id):
      return {
          "id": call_id,
          "type": "function",
          "function": {"name": "bash", "arguments": "{}"},
      }

    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "the task"},
    ]
    for i in range(6):
      messages.append({"role": "assistant", "tool_calls": [call(f"c{i}")]})
      messages.append({
          "role": "tool",
          "tool_call_id": f"c{i}",
          "content": f"result {i} " + "x" * 500,
      })
    # Multi-call block positioned so a fixed last-six slice would
    # start at its second tool result, orphaning it.
    messages.append(
        {"role": "assistant", "tool_calls": [call("a"), call("b")]}
    )
    messages.append(
        {"role": "tool", "tool_call_id": "a", "content": "result a"}
    )
    messages.append(
        {"role": "tool", "tool_call_id": "b", "content": "result b"}
    )
    messages.append({"role": "assistant", "tool_calls": [call("c")]})
    messages.append(
        {"role": "tool", "tool_call_id": "c", "content": "result c"}
    )
    messages.append({"role": "user", "content": "continue"})
    messages.append({"role": "assistant", "tool_calls": [call("d")]})
    messages.append(
        {"role": "tool", "tool_call_id": "d", "content": "result d"}
    )
    self.assert_tool_pairing(messages)
    self.assertEqual(messages[-6]["tool_call_id"], "b")

    sent = []

    class Message:
      content = "notes: read the inputs, drafted the memo"

    class Choice:
      message = Message()

    class Reply:
      choices = [Choice()]
      usage = None

    async def fake_create(**kwargs):
      sent.append(kwargs["messages"])
      return Reply()

    class Session:
      async def log(self, text):
        pass

    fake_client = mock.Mock()
    fake_client.chat.completions.create = fake_create
    with mock.patch.object(serve, "COMPACT_AT_TOKENS", 100), \
        mock.patch.object(serve, "client", fake_client):
      compacted = asyncio.run(serve.maybe_compact(Session(), messages))

    self.assertTrue(compacted)
    # The notes call itself was strictly valid.
    self.assertEqual(len(sent), 1)
    self.assert_tool_pairing(sent[0])
    # System + task + notes + aligned tail, pairing intact, and the
    # whole multi-call block survived together.
    self.assert_tool_pairing(messages)
    self.assertEqual(messages[0]["content"], "system prompt")
    self.assertEqual(messages[1]["content"], "the task")
    self.assertIn("[notes from earlier turns]", messages[2]["content"])
    self.assertIn("drafted the memo", messages[2]["content"])
    tool_ids = [
        m["tool_call_id"] for m in messages if m["role"] == "tool"
    ]
    self.assertEqual(tool_ids, ["a", "b", "c", "d"])

  def test_sanitize_tool_pairing_repairs_orphans(self):
    """Orphan results become user text; unanswered calls are stripped."""
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "the task"},
        {
            "role": "tool",
            "tool_call_id": "gone",
            "content": "orphaned result",
        },
        {
            "role": "assistant",
            "content": "working on it",
            "tool_calls": [{
                "id": "unanswered",
                "type": "function",
                "function": {"name": "bash", "arguments": "{}"},
            }],
        },
        {"role": "user", "content": "continue"},
    ]
    fixed = serve.sanitize_tool_pairing(messages)
    self.assert_tool_pairing(fixed)
    self.assertTrue(any(
        m["role"] == "user" and "orphaned result" in m["content"]
        for m in fixed
    ))
    self.assertFalse(any(m["role"] == "tool" for m in fixed))
    self.assertFalse(any(m.get("tool_calls") for m in fixed))
    self.assertTrue(any(
        m.get("content") == "working on it" for m in fixed
    ))

class SharedBudgetTest(unittest.TestCase):
  def test_meters_share_cap(self):
    old=serve.MAX_MODEL_CALLS; serve.MAX_MODEL_CALLS=2
    try:
      b=serve.CallBudget(); a=serve.Meter(b); c=serve.Meter(b)
      self.assertTrue(a.reserve()); self.assertTrue(c.reserve())
      self.assertFalse(a.reserve()); self.assertEqual(c.attempts,2)
    finally: serve.MAX_MODEL_CALLS=old

if __name__ == "__main__":
  unittest.main()
