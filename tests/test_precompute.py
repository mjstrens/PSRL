import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.cache import EvaluationCache, cache_revision, load_static_results
from evaluation.paper_evaluation import _cache_key, reset_paper_evaluation
from evaluation.precompute import DEFAULT_MODELS, DEFAULT_TASKS, preset_options, precompute
from evaluation.paper_evaluation import PAPER_MODELS
from training.session import TASK_PRESETS


class PrecomputeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_named_presets_use_effective_defaults(self):
        river = preset_options("riverswim", ("tabular",), 2)
        ocean = preset_options("oceanswim_big", ("double_q",), 2)
        self.assertEqual(river["river_swim"]["n_states"], 6)
        self.assertEqual(ocean["ocean_swim"]["size"], 10)
        self.assertEqual(ocean["run_count"], 2)
        self.assertTrue(ocean["proper_reward_prior"])

    def test_default_coverage_includes_all_non_big_tasks_and_methods(self):
        self.assertEqual(DEFAULT_TASKS, tuple(name for name, task in TASK_PRESETS.items() if not task.get("big_maze")))
        self.assertNotIn("dearden_big", DEFAULT_TASKS)
        self.assertEqual(DEFAULT_MODELS, PAPER_MODELS)

    def test_precompute_merges_presets_and_preserves_rows(self):
        output = self.root / "precomputed.json"
        cache = self.root / "cache.sqlite3"
        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1, 2)), \
                patch("evaluation.paper_evaluation.RIVERSWIM_PHASE_STEPS", 2), \
                patch("evaluation.paper_evaluation._advance_training_step", return_value={"reward": 1.0}):
            first = precompute(("riverswim",), ("tabular",), 1, output, cache)
            second = precompute(("oceanswim",), ("double_q",), 1, output, cache)
        self.assertEqual(first["revision"], cache_revision())
        self.assertEqual(set(second["presets"]), {"riverswim", "oceanswim"})
        self.assertEqual(len(second["rows"]), 4)
        self.assertEqual(json.loads(output.read_text())["rows"], second["rows"])

    def test_parallel_processes_match_serial_seeds_and_reuse_completed_jobs(self):
        serial = self.root / "serial.json"
        parallel = self.root / "parallel.json"
        options = (("riverswim",), ("double_q",), 2)
        expected = precompute(*options, serial, self.root / "serial.sqlite3")
        actual = precompute(*options, parallel, self.root / "parallel.sqlite3", workers=2)
        self.assertEqual(actual, expected)
        self.assertEqual({row["run"] for row in actual["rows"]}, {0, 1})
        self.assertEqual({row["phase"] for row in actual["rows"]}, set(range(1, 9)))
        self.assertNotEqual(actual["rows"][0]["reward"], actual["rows"][8]["reward"])
        with patch("evaluation.precompute._run_job", side_effect=AssertionError("cached job reran")):
            reused = precompute(*options, parallel, self.root / "parallel.sqlite3", workers=2)
        self.assertEqual(reused, actual)

    def test_static_results_are_read_only_fallback(self):
        options = preset_options("riverswim", ("tabular",), 1)
        evaluation, _ = reset_paper_evaluation(**options, cache=False)
        key = _cache_key(evaluation["config"], "tabular")
        artifact = self.root / "precomputed.json"
        artifact.write_text(json.dumps({
            "revision": cache_revision(),
            "rows": [{"key": key, "model": "tabular", "run": 0, "phase": 1,
                      "reward": 42.0, "cpu_time": None}],
        }))
        from evaluation import cache as cache_module
        self.addCleanup(setattr, cache_module, "_static_results", cache_module._static_results)
        self.assertTrue(load_static_results(artifact))
        cache = EvaluationCache(":memory:", revision=cache_revision(), static_results=cache_module._static_results)
        self.assertEqual(cache.get(key, "tabular", 0, 1)["reward"], 42.0)
        cache.put(key, "tabular", 0, 1, 7.0)
        self.assertEqual(cache.get(key, "tabular", 0, 1)["reward"], 7.0)
        cache.close()


if __name__ == "__main__":
    unittest.main()
