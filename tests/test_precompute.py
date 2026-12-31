import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.cache import EvaluationCache, cache_revision, load_static_results
from evaluation.paper_evaluation import _cache_key, reset_paper_evaluation
from evaluation.precompute import DEFAULT_MODELS, DEFAULT_TASKS, _run_job, preset_options, precompute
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
        without_timing = lambda data: [{k: v for k, v in row.items() if k != "cpu_time"} for row in data["rows"]]
        self.assertEqual(without_timing(actual), without_timing(expected))
        self.assertEqual({row["run"] for row in actual["rows"]}, {0, 1})
        self.assertEqual({row["phase"] for row in actual["rows"]}, set(range(1, 9)))
        self.assertNotEqual(actual["rows"][0]["reward"], actual["rows"][8]["reward"])
        self.assertTrue(all(row["cpu_time"] is not None and row["cpu_time"] >= 0 for row in actual["rows"]))
        with patch("evaluation.precompute._run_job", side_effect=AssertionError("cached job reran")):
            reused = precompute(*options, parallel, self.root / "parallel.sqlite3", workers=2)
        self.assertEqual(reused, actual)

    def test_cpu_timings_accumulate_across_runs_and_survive_reloading(self):
        from evaluation.precompute import _job_key

        output = self.root / "timings.json"
        cache = self.root / "timings.sqlite3"

        def job_result(job):
            preset, model, run = job
            key = _job_key(preset, model, run)
            values = (1.0, 3.0) if run == 0 else (2.0, 4.0)
            return [{"key": key, "model": model, "run": run, "phase": phase, "reward": 1.0,
                     "cpu_time": timing, "count_summary": None, "duration_summary": None}
                    for phase, timing in zip((1, 2), values)]

        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1, 2)), \
                patch("evaluation.precompute._run_job", side_effect=job_result):
            data = precompute(("riverswim",), ("tabular",), 2, output, cache)
            self.assertEqual([row["cpu_time"] for row in data["rows"]], [1.0, 3.0, 5.0, 7.0])
            reloaded = precompute(("riverswim",), ("tabular",), 2, output, self.root / "fresh.sqlite3")
            self.assertEqual(reloaded, data)

    def test_refresh_timings_reruns_only_jobs_missing_timing(self):
        from evaluation.precompute import _job_key

        output = self.root / "timings.json"
        cache = self.root / "timings.sqlite3"
        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1, 2)), \
                patch("evaluation.paper_evaluation.RIVERSWIM_PHASE_STEPS", 2), \
                patch("evaluation.paper_evaluation._advance_training_step", return_value={"reward": 1.0}), \
                patch("evaluation.paper_evaluation.thread_time", return_value=0.0):
            data = precompute(("riverswim",), ("tabular",), 1, output, cache)
            self.assertEqual([row["cpu_time"] for row in data["rows"]], [0.0, 0.0])
            key = _job_key("riverswim", "tabular", 0)
            database = EvaluationCache(cache)
            database.put(key, "tabular", 0, 1, 2.0, None)
            database.close()
            data["rows"][0]["cpu_time"] = None
            output.write_text(json.dumps(data))
            with patch("evaluation.precompute._run_job", wraps=_run_job) as job:
                refreshed = precompute(("riverswim",), ("tabular",), 1, output, cache, refresh_timings=True)
            job.assert_called_once_with(("riverswim", "tabular", 0))
            self.assertEqual([row["cpu_time"] for row in refreshed["rows"]], [0.0, 0.0])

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
