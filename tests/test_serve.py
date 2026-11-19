"""Smoke test for serve.py: imports cleanly and exposes the harness API.

No model calls, no Docker. Requires the `openai` and `websockets`
packages (see requirements.txt). Run:
    python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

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


if __name__ == "__main__":
  unittest.main()
