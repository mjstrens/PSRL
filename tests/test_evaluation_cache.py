import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.cache import EvaluationCache, cache_revision
from evaluation.paper_evaluation import _average_cpu_time, _cache_key, reset_paper_evaluation, run_paper_evaluation


class EvaluationCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "evaluation.sqlite3"
        self.cache = EvaluationCache(self.path, revision="test")

    def tearDown(self):
        self.cache.close()
        self.temp.cleanup()

    def test_sqlite_persists_phase_results_and_clears_on_revision_change(self):
        self.cache.put("key", "tabular", 0, 1, 12.5, 3.0, {"min": 1}, {"completed_episodes": 2})
        self.cache.close()
        reopened = EvaluationCache(self.path, revision="test")
        self.assertEqual(reopened.get("key", "tabular", 0, 1), {
            "reward": 12.5, "cpu_time": 3.0, "count_summary": {"min": 1},
            "duration_summary": {"completed_episodes": 2},
        })
        reopened.close()
        changed = EvaluationCache(self.path, revision="major-change")
        self.assertIsNone(changed.get("key", "tabular", 0, 1))
        changed.close()

    def test_browser_json_fallback_is_portable(self):
        class Storage:
            def __init__(self):
                self.data = {}

            def getItem(self, key):
                return self.data.get(key)

            def setItem(self, key, value):
                self.data[key] = value

        storage = Storage()
        with patch("evaluation.cache._browser_storage", return_value=storage), \
                patch("evaluation.cache.sqlite3", None):
            cache = EvaluationCache(revision="browser")
            cache.put("key", "double_q", 0, 1, 4.0)
            self.assertEqual(json.loads(next(iter(storage.data.values())))["revision"], "browser")
            reopened = EvaluationCache(revision="browser")
            self.assertEqual(reopened.get("key", "double_q", 0, 1)["reward"], 4.0)

    def test_revision_is_identical_for_checkout_and_browser_line_endings(self):
        root = self.path.parent
        (root / "evaluation").mkdir()
        (root / "requirements.txt").write_bytes(b"numpy\n")
        source = root / "evaluation" / "example.py"
        source.write_bytes(b"first\nsecond\n")
        with patch("evaluation.cache.ROOT", root):
            original = cache_revision()
            source.write_bytes(b"first\r\nsecond\r\n")
            (root / "requirements.txt").write_bytes(b"numpy\r\n")
            self.assertEqual(cache_revision(), original)
            source.write_bytes(b"first\nsecond")
            self.assertEqual(cache_revision(), original)
            source.write_bytes(b"first\nchanged\n")
            self.assertNotEqual(cache_revision(), original)

    def test_precomputed_cpu_average_takes_precedence_over_live_cache(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 2)
        options = {"models": ["tabular"], "river_swim": {"n_states": 20}}
        evaluation, _ = reset_paper_evaluation(*parameters, **options, cache=False)
        key = _cache_key(evaluation["config"], "tabular")
        static = {}
        for run in (0, 1):
            for phase in range(1, 9):
                static[EvaluationCache._row_key(key, "tabular", run, phase)] = {
                    "reward": 1.0, "cpu_time": (10.0 if run == 0 else 30.0) if phase == 8 else None,
                    "cpu_source": "precompute",
                }
        cache = EvaluationCache(":memory:", revision="test", static_results=static)
        self.addCleanup(cache.close)
        for phase in range(1, 9):
            cache.put(key, "tabular", 1, phase, 2.0, 100.0)
        restored, report = reset_paper_evaluation(*parameters, **options, cache=cache)
        self.assertEqual(_average_cpu_time(restored, "tabular"), 15.0)
        self.assertIn("| Average CPU time (s/run) | | 15.0 |", report)
        self.assertEqual(_average_cpu_time({"cpu_times": {"tabular": 12.0},
                                            "live_cpu_runs": {"tabular": 2}}, "tabular"), 6.0)

    def test_only_default_environment_and_algorithm_settings_are_cacheable(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        for options in (
            {}, {"big_maze": True, "stochastic_reward": True},
            {"river_swim": {"n_states": 20}}, {"ocean_swim": {"size": 10}},
        ):
            with self.subTest(options=options):
                args = list(parameters)
                if options.get("big_maze"):
                    args[0], args[3] = 0.995, 0.005
                evaluation, _ = reset_paper_evaluation(*args, models=["tabular"], cache=self.cache, **options)
                self.assertIsNotNone(_cache_key(evaluation["config"], "tabular"))
        evaluation, _ = reset_paper_evaluation(
            *parameters, models=["tabular"], stochastic_reward=True, proper_reward_prior=True,
            cache=self.cache,
        )
        baseline = evaluation["config"]
        self.assertIsNone(_cache_key({**baseline, "gamma": 0.9}, "tabular"))
        self.assertIsNone(_cache_key({**baseline, "transition_concentration": 2.0}, "tabular"))
        self.assertIsNone(_cache_key({**baseline, "posterior_samples": 3}, "tabular"))
        evaluation, _ = reset_paper_evaluation(
            *parameters, models=["boss_tabular"], boss_posterior_samples=3, cache=self.cache,
        )
        self.assertIsNone(_cache_key(evaluation["config"], "boss_tabular"))
        evaluation, _ = reset_paper_evaluation(
            *parameters, models=["double_q"], ocean_swim={"size": 3}, cache=self.cache,
        )
        self.assertIsNone(_cache_key(evaluation["config"], "double_q"))
        evaluation, _ = reset_paper_evaluation(
            *parameters, models=["tabular"], stochastic_reward=False, proper_reward_prior=False,
            cache=self.cache,
        )
        replication = _cache_key(evaluation["config"], "tabular")
        self.assertIsNotNone(replication)
        self.assertNotEqual(replication, _cache_key(baseline, "tabular"))
        self.assertIsNone(_cache_key({**baseline, "stochastic_reward": False}, "tabular"))
        river, _ = reset_paper_evaluation(
            *parameters, models=["tabular"], river_swim={"n_states": 20, "p_back": 0.05},
            cache=self.cache,
        )
        self.assertIsNotNone(_cache_key(river["config"], "tabular"))

    def test_completed_default_runs_restore_instantly_and_skip_recomputation(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        options = {"models": ["tabular", "double_q"], "ocean_swim": {"size": 10},
                   "proper_reward_prior": True, "cache": self.cache}

        def step(session):
            return {"reward": 1.0 if session["algorithm"] == "psrl" else 2.0}

        evaluation, _ = reset_paper_evaluation(*parameters, **options)
        with patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 100_000), \
                patch("evaluation.paper_evaluation._advance_training_step", side_effect=step):
            completed, _ = list(run_paper_evaluation(*parameters, evaluation, **options))[-1]
        self.assertEqual(completed["results"][1], [1250.0])
        self.assertEqual(completed["double_q_results"][8], [2500.0])
        restored, report = reset_paper_evaluation(*parameters, **options)
        self.assertEqual(restored["run_index"], 1)
        self.assertTrue(restored["cached_results"])
        self.assertIn("Cached default evaluation results", report)
        self.assertEqual(restored["results"][8], [1250.0])
        with patch("evaluation.paper_evaluation._advance_training_step", side_effect=AssertionError):
            result, _ = list(run_paper_evaluation(*parameters, restored, **options))[-1]
        self.assertIs(result, restored)

    def test_partial_cache_replays_for_state_but_preserves_cached_results(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        options = {"models": ["tabular"], "ocean_swim": {"size": 10},
                   "proper_reward_prior": True, "cache": self.cache}
        evaluation, _ = reset_paper_evaluation(*parameters, **options)
        key = _cache_key(evaluation["config"], "tabular", allow_nondefault_schedule=True)
        for phase in (1, 2):
            self.cache.put(key, "tabular", 0, phase, 999.0)
        restored, _ = reset_paper_evaluation(*parameters, **options)
        self.assertEqual(restored["run_index"], 0)
        with patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 100_000), \
                patch("evaluation.paper_evaluation._advance_training_step", return_value={"reward": 2.0}):
            completed, _ = list(run_paper_evaluation(*parameters, restored, **options))[-1]
        self.assertEqual(completed["results"][1], [999.0])
        self.assertEqual(completed["results"][2], [999.0])
        self.assertEqual(completed["results"][3], [2500.0])
        self.assertEqual(len(completed["results"][1]), 1)

    def test_cached_models_are_skipped_when_another_model_is_selected(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        options = {"models": ["tabular", "double_q"], "ocean_swim": {"size": 10},
                   "proper_reward_prior": True, "cache": self.cache}
        evaluation, _ = reset_paper_evaluation(*parameters, **options)
        key = _cache_key(evaluation["config"], "tabular")
        for phase in range(1, 9):
            self.cache.put(key, "tabular", 0, phase, 999.0)
        restored, _ = reset_paper_evaluation(*parameters, **options)

        def step(session):
            self.assertEqual(session["algorithm"], "double_q")
            return {"reward": 2.0}

        with patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 100_000), \
                patch("evaluation.paper_evaluation._advance_training_step", side_effect=step):
            completed, _ = list(run_paper_evaluation(*parameters, restored, **options))[-1]
        self.assertEqual(completed["results"][8], [999.0])
        self.assertEqual(completed["double_q_results"][8], [2500.0])

    def test_custom_settings_are_not_written(self):
        parameters = (0.9, True, False, 0.1, 0.0, 0, 1)
        evaluation, _ = reset_paper_evaluation(
            *parameters, models=["tabular"], ocean_swim={"size": 10}, cache=self.cache,
        )
        self.assertIsNone(_cache_key(evaluation["config"], "tabular"))
        self.assertFalse(evaluation.get("cached_results", False))

    def test_named_standard_and_big_swim_presets_are_distinct_and_cacheable(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        river_keys = []
        ocean_keys = []
        for size in (6, 20):
            evaluation, _ = reset_paper_evaluation(
                *parameters, models=["tabular"], river_swim={"n_states": size}, cache=self.cache,
            )
            river_keys.append(_cache_key(evaluation["config"], "tabular"))
        for size in (5, 10):
            evaluation, _ = reset_paper_evaluation(
                *parameters, models=["tabular"], ocean_swim={"size": size}, cache=self.cache,
            )
            ocean_keys.append(_cache_key(evaluation["config"], "tabular"))
        self.assertTrue(all(river_keys + ocean_keys))
        self.assertNotEqual(*river_keys)
        self.assertNotEqual(*ocean_keys)

    def test_short_test_phases_have_their_own_cache_key(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 2):
            evaluation, _ = reset_paper_evaluation(*parameters, models=["tabular"], cache=self.cache)
            key = _cache_key(evaluation["config"], "tabular", allow_nondefault_schedule=True)
            self.assertIsNotNone(key)
            self.cache.put(key, "tabular", 0, 1, 3.0)
            restored, _ = reset_paper_evaluation(*parameters, models=["tabular"], cache=self.cache)
            self.assertEqual(restored["results"][1], [3.0])
        evaluation, _ = reset_paper_evaluation(*parameters, models=["tabular"], cache=self.cache)
        self.assertNotEqual(_cache_key(evaluation["config"], "tabular"), key)


if __name__ == "__main__":
    unittest.main()
