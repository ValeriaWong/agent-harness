"""Unit tests for ensemble.py (E1-E4 pure logic).

No model calls, no Docker, no API key. Run:
    python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ensemble


class TestDetectTaskType(unittest.TestCase):
  def test_known_dev_task_id(self):
    self.assertEqual(
        ensemble.detect_task_type(
            "Task lv-cable-sizing: size the LV cable and check voltage drop."
        ),
        "checks-judge",
    )
    self.assertEqual(
        ensemble.detect_task_type("Do data-hall-mep-routing now."),
        "checks",
    )
    self.assertEqual(
        ensemble.detect_task_type("Write fire-test-validation-memo."),
        "rubric",
    )

  def test_memo_heuristic(self):
    self.assertEqual(
        ensemble.detect_task_type(
            "Write a memorandum assessing the fire-resistance report."
        ),
        "rubric",
    )

  def test_calc_heuristic(self):
    self.assertEqual(
        ensemble.detect_task_type(
            "Calculate the load and verify the sizing."
        ),
        "checks",
    )

  def test_default_is_checks_judge(self):
    self.assertEqual(ensemble.detect_task_type("Do the thing."), "checks-judge")
    self.assertEqual(ensemble.detect_task_type(""), "checks-judge")

  def test_table_covers_29_tasks(self):
    self.assertEqual(len(ensemble.DEV_TASK_GRADING), 29)
    counts = {}
    for grading in ensemble.DEV_TASK_GRADING.values():
      counts[grading] = counts.get(grading, 0) + 1
    self.assertEqual(counts, {"checks": 12, "rubric": 14, "checks-judge": 3})


class TestTrajectoryCount(unittest.TestCase):
  def test_per_type_defaults(self):
    self.assertEqual(ensemble.trajectory_count("checks", 5000), 3)
    self.assertEqual(ensemble.trajectory_count("rubric", 5000), 2)
    self.assertEqual(ensemble.trajectory_count("checks-judge", 5000), 3)

  def test_small_task_is_one(self):
    self.assertEqual(ensemble.trajectory_count("checks", 800), 1)

  def test_override_clamped(self):
    self.assertEqual(ensemble.trajectory_count("checks", 5000, n=1), 1)
    self.assertEqual(ensemble.trajectory_count("checks", 5000, n=5), 3)
    self.assertEqual(ensemble.trajectory_count("rubric", 5000, n=2), 2)


class TestValuesAgree(unittest.TestCase):
  def test_identical(self):
    a = [{"name": "load", "value": 100.0, "unit": "kN"}]
    self.assertTrue(ensemble.values_agree(a, list(a)))

  def test_within_tolerance(self):
    a = [{"name": "load", "value": 100.0, "unit": "kN"}]
    b = [{"name": "load", "value": 100.5, "unit": "kN"}]
    self.assertTrue(ensemble.values_agree(a, b))

  def test_beyond_tolerance(self):
    a = [{"name": "load", "value": 100.0, "unit": "kN"}]
    b = [{"name": "load", "value": 105.0, "unit": "kN"}]
    self.assertFalse(ensemble.values_agree(a, b))

  def test_unit_mismatch(self):
    a = [{"name": "load", "value": 100.0, "unit": "kN"}]
    b = [{"name": "load", "value": 100.0, "unit": "N"}]
    self.assertFalse(ensemble.values_agree(a, b))

  def test_count_is_exact(self):
    a = [{"name": "heads", "value": 104, "unit": "", "kind": "count"}]
    b = [{"name": "heads", "value": 103, "unit": "", "kind": "count"}]
    self.assertFalse(ensemble.values_agree(a, b))

  def test_no_shared_names(self):
    a = [{"name": "x", "value": 1, "unit": ""}]
    b = [{"name": "y", "value": 1, "unit": ""}]
    self.assertFalse(ensemble.values_agree(a, b))

  def test_string_values(self):
    a = [{"name": "option", "value": "A", "unit": ""}]
    self.assertTrue(ensemble.values_agree(a, list(a)))
    b = [{"name": "option", "value": "B", "unit": ""}]
    self.assertFalse(ensemble.values_agree(a, b))


class TestAggregateChecks(unittest.TestCase):
  def test_majority_wins(self):
    v = [{"name": "load", "value": 100.0, "unit": "kN"}]
    v2 = [{"name": "load", "value": 100.4, "unit": "kN"}]
    v3 = [{"name": "load", "value": 250.0, "unit": "kN"}]
    winner, referee = ensemble.aggregate_checks([v, v2, v3])
    self.assertEqual(winner, 0)
    self.assertFalse(referee)

  def test_total_disagreement_needs_referee(self):
    vs = [
        [{"name": "load", "value": 100.0, "unit": "kN"}],
        [{"name": "load", "value": 200.0, "unit": "kN"}],
        [{"name": "load", "value": 300.0, "unit": "kN"}],
    ]
    winner, referee = ensemble.aggregate_checks(vs)
    self.assertIsNone(winner)
    self.assertTrue(referee)


class TestAggregateRubric(unittest.TestCase):
  def test_picks_best(self):
    self.assertEqual(ensemble.aggregate_rubric([30.0, 35.5, 28.0]), 1)

  def test_empty(self):
    self.assertEqual(ensemble.aggregate_rubric([]), -1)


class TestParseVerdict(unittest.TestCase):
  def test_pass_variants(self):
    for text in ("PASS", "pass", "PASS.", "*PASS*", "  PASS\n", ""):
      is_pass, issues = ensemble.parse_verdict(text)
      self.assertTrue(is_pass, text)
      self.assertEqual(issues, [])

  def test_numbered_issues(self):
    text = "1. The cable size is wrong.\n2. Missing duct-bank detail."
    is_pass, issues = ensemble.parse_verdict(text)
    self.assertFalse(is_pass)
    self.assertEqual(len(issues), 2)

  def test_unstructured_fail(self):
    is_pass, issues = ensemble.parse_verdict("The numbers do not add up.")
    self.assertFalse(is_pass)
    self.assertEqual(issues, ["The numbers do not add up."])


class TestSelfCheckCommands(unittest.TestCase):
  def test_solution_py(self):
    cmds = ensemble.self_check_commands(
        ["/app/files/x/output/solution.py"]
    )
    self.assertEqual(len(cmds), 1)
    self.assertIn("python3 solution.py", cmds[0])

  def test_ifc(self):
    cmds = ensemble.self_check_commands(["/app/files/x/model.ifc"])
    self.assertEqual(len(cmds), 1)
    self.assertIn("FILE_SCHEMA", cmds[0])

  def test_other_files_have_no_commands(self):
    self.assertEqual(
        ensemble.self_check_commands(["/app/files/x/memo.docx"]), []
    )


class TestMirrorCommand(unittest.TestCase):
  def test_mirrors_scratch_tree(self):
    cmd = ensemble.mirror_command("/app/ensemble/traj-A")
    self.assertIn("/app/ensemble/traj-A", cmd)
    self.assertIn("shutil.copy2", cmd)
    self.assertIn("os.path.relpath", cmd)


class TestCostEstimate(unittest.TestCase):
  def test_gemini_flash(self):
    # 1M in ($0.75) + 100k out ($3.75) = 0.75 + 0.375
    self.assertAlmostEqual(
        ensemble.estimate_cost_usd("gemini-3.8-flash", 1_000_000, 100_000),
        1.125,
    )

  def test_prefix_stripped(self):
    self.assertAlmostEqual(
        ensemble.estimate_cost_usd(
            "google-cloud/gemini-3.8-flash", 1_000_000, 0
        ),
        0.75,
    )

  def test_unpriced_model_is_zero(self):
    self.assertEqual(
        ensemble.estimate_cost_usd("gemma-4-26b", 1_000_000, 1_000_000), 0.0
    )


class TestUsageRecord(unittest.TestCase):
  def test_totals_and_cost(self):
    record = ensemble.usage_record(
        "gemini-3.8-flash",
        [
            {"name": "plan", "input_tokens": 1000, "output_tokens": 100,
             "cached_tokens": 0, "calls": 1},
            {"name": "T-A", "input_tokens": 2000, "output_tokens": 200,
             "cached_tokens": 500, "calls": 3},
        ],
    )
    self.assertEqual(record["total_input_tokens"], 3000)
    self.assertEqual(record["total_output_tokens"], 300)
    self.assertEqual(record["total_calls"], 4)
    self.assertGreater(record["estimated_cost_usd"], 0)


class TestPrompts(unittest.TestCase):
  def test_checker_prompts(self):
    for kind, _ in ensemble.CHECKERS:
      prompt = ensemble.checker_prompt(kind, "/app/ensemble/traj-A", "/app")
      self.assertIn("/app/ensemble/traj-A", prompt)
      self.assertIn("PASS", prompt)
    with self.assertRaises(ValueError):
      ensemble.checker_prompt("C-nope", "/x", "/app")

  def test_extractor_prompt(self):
    prompt = ensemble.extractor_prompt(
        "/app/ensemble/traj-A", ["/app/ensemble/traj-A/a.txt"]
    )
    self.assertIn("values", prompt)
    self.assertIn("a.txt", prompt)

  def test_referee_prompt(self):
    prompt = ensemble.referee_prompt(
        "task text",
        [[{"name": "load", "value": 1, "unit": "kN"}]],
    )
    self.assertIn("task text", prompt)
    self.assertIn("load", prompt)

  def test_rubric_scorer_prompt(self):
    prompt = ensemble.rubric_scorer_prompt(
        "task text", "/app/ensemble/traj-A", ["f.txt"]
    )
    self.assertIn("total", prompt)
    self.assertIn("f.txt", prompt)


if __name__ == "__main__":
  unittest.main()
