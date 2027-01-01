import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from training.loop import _advance_training_step
from training.session import init_session
from ui.state import ChartSettings, ModelConfig
from ui.training_checkpoints import (
    available_steps, checkpoint_model, checkpoint_options, checkpoint_steps, generate, options_for_config,
    restore, restore_checkpoint, snapshot,
)


class TrainingCheckpointTests(unittest.TestCase):
    def test_checkpoint_schedule_increases_at_each_threshold(self):
        self.assertEqual(checkpoint_steps(2_000), [*range(0, 1_001, 100), 2_000])
        self.assertEqual(checkpoint_steps(25_000), [*range(0, 1_001, 100),
                         *range(2_000, 10_001, 1_000), 20_000, 25_000])
        self.assertEqual(checkpoint_steps(), [*range(0, 1_001, 100), *range(2_000, 10_001, 1_000)])
        self.assertEqual(checkpoint_steps().index(1_000), 10)
        self.assertEqual(checkpoint_steps().index(2_000), 11)
        self.assertEqual(checkpoint_steps().index(10_000), 19)

    def test_checkpoint_restores_exact_training_for_both_psrl_posteriors(self):
        for model in ("tabular", "pooled"):
            with self.subTest(model=model):
                options = checkpoint_options(model)
                reference = init_session(**options)
                for _ in range(100):
                    _advance_training_step(reference)
                data = snapshot(reference)
                restored = restore(init_session(**options), data)
                self.assertEqual(restored["total_steps"], 100)
                np.testing.assert_array_equal(restored["agent"].effect_counts, reference["agent"].effect_counts)
                np.testing.assert_array_equal(restored["agent"].r_sums, reference["agent"].r_sums)
                np.testing.assert_array_equal(restored["agent"].r_sums_sq, reference["agent"].r_sums_sq)
                np.testing.assert_array_equal(restored["hypothesis_q_table"], reference["hypothesis_q_table"])
                for key in ("episode_returns", "episode_expected_returns", "episode_lengths"):
                    self.assertEqual(restored[key], reference[key])
                self.assertEqual(len(restored["episode_returns"]), 3)
                for key in ("rng", "rollout_rng", "policy_rng"):
                    self.assertEqual(restored[key].bit_generator.state, reference[key].bit_generator.state)
                self.assertEqual(restored["env"].rng.bit_generator.state, reference["env"].rng.bit_generator.state)
                if model == "pooled":
                    np.testing.assert_array_equal(restored["agent"].exception_assignments,
                                                  reference["agent"].exception_assignments)
                for _ in range(35):
                    expected = _advance_training_step(reference)
                    actual = _advance_training_step(restored)
                    self.assertEqual(actual, expected)
                    np.testing.assert_array_equal(restored["agent"].effect_counts, reference["agent"].effect_counts)
                    np.testing.assert_array_equal(restored["agent"].r_sums, reference["agent"].r_sums)
                    np.testing.assert_array_equal(restored["hypothesis_q_table"], reference["hypothesis_q_table"])
                self.assertEqual(restored["episode_returns"], reference["episode_returns"])

    def test_all_evaluation_algorithms_restore_their_own_learning_state(self):
        from evaluation.paper_evaluation import PAPER_MODELS

        for model in PAPER_MODELS:
            with self.subTest(model=model):
                options = checkpoint_options(model)
                reference = init_session(**options)
                for _ in range(100):
                    _advance_training_step(reference)
                restored = restore(init_session(**options), snapshot(reference))
                for key in ("Q", "visits", "table_a", "table_b", "accumulated", "batch_count",
                            "learn_flag", "last_attempt"):
                    if hasattr(reference["agent"], key):
                        np.testing.assert_array_equal(getattr(restored["agent"], key),
                                                      getattr(reference["agent"], key))
                if hasattr(reference["agent"], "rng"):
                    self.assertEqual(restored["agent"].rng.bit_generator.state,
                                     reference["agent"].rng.bit_generator.state)
                if model in ("qlearning", "double_q", "delayed_q", "rmax"):
                    self.assertIs(restored["hypothesis_q_table"], restored["agent"].Q)
                for _ in range(20):
                    expected = _advance_training_step(reference)
                    actual = _advance_training_step(restored)
                    self.assertEqual(actual, expected)
                    if hasattr(reference["agent"], "Q"):
                        np.testing.assert_array_equal(restored["agent"].Q, reference["agent"].Q)
                self.assertEqual(restored["episode_returns"], reference["episode_returns"])

    def test_checkpoint_model_matches_ui_algorithm_variants(self):
        from dataclasses import replace

        settings = ChartSettings(environment="oceanswim", ocean_swim={"size": 10, "mdp_seed": 42,
                                                                       "reward_prior_mean": 0.0})
        base = ModelConfig(0.99, "tabular", 0, True, False, 0.1, 0.0, 0, proper_reward_prior=True)
        for algorithm in ("rmax", "qlearning", "double_q", "delayed_q"):
            config = replace(base, algorithm=algorithm, posterior_model="pooled")
            self.assertEqual(checkpoint_model(config), algorithm)
            self.assertIsNotNone(options_for_config(config, settings))
        for bonus, model in ((False, "ucbvi_theory"), (True, "ucbvi_greedy")):
            config = replace(base, algorithm="ucbvi", ucbvi_bonus_scale=bonus)
            self.assertEqual(checkpoint_model(config), model)
            self.assertIsNotNone(options_for_config(config, settings))
        for posterior in ("tabular", "pooled"):
            for samples, threshold in ((0, 0), (20, 50)):
                config = replace(base, posterior_model=posterior, posterior_samples=samples,
                                 resampling_strategy="boss_original", resampling_threshold=threshold)
                self.assertEqual(checkpoint_model(config), f"boss_{posterior}")
                self.assertIsNotNone(options_for_config(config, settings))

    def test_catalog_is_portable_and_restores_independent_copies(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "training_checkpoints.json"
            catalog = generate(("tabular", "pooled"), 200, 100, output)
            catalog = json.loads(output.read_text())
            self.assertEqual(available_steps("tabular", catalog), [0, 100, 200])
            self.assertEqual(available_steps("pooled", catalog), [0, 100, 200])
            first = restore_checkpoint("tabular", 100, catalog)
            second = restore_checkpoint("tabular", 100, catalog)
            self.assertIsNot(first["agent"], second["agent"])
            first["agent"].r_counts[0, 0] = -1
            self.assertNotEqual(second["agent"].r_counts[0, 0], -1)
            self.assertEqual(first["checkpoint_step"], 100)
            self.assertIn("checkpoint_display", first)
            self.assertEqual(len(first["episode_returns"]), 3)
            self.assertEqual(len(first["episode_expected_returns"]), 3)
            self.assertEqual(first["episode_lengths"], [28, 28, 28])
            for _ in range(100):
                _advance_training_step(second)
            reference = restore_checkpoint("tabular", 200, catalog)
            self.assertEqual(second["episode_returns"], reference["episode_returns"])
            self.assertEqual(second["episode_expected_returns"], reference["episode_expected_returns"])
            self.assertEqual(second["episode_lengths"], reference["episode_lengths"])
            self.assertTrue(all(entry["bytes"] > 0 for series in catalog["series"].values()
                                for entry in series["checkpoints"].values()))
            with self.assertRaisesRegex(ValueError, "No published checkpoint"):
                restore_checkpoint("tabular", 50, catalog)

    def test_checkpoint_available_only_for_matching_big_ocean_psrl_defaults(self):
        from ui.callbacks import checkpoint_slider_visibility

        settings = ChartSettings(environment="oceanswim", ocean_swim={"size": 10, "mdp_seed": 42,
                                                                       "reward_prior_mean": 0.0})
        config = ModelConfig(0.99, "tabular", 0, True, False, 0.1, 0.0, 0,
                             proper_reward_prior=True)
        self.assertEqual(options_for_config(config, settings)["posterior_model"], "tabular")
        self.assertIsNone(options_for_config(config, ChartSettings()))
        self.assertIsNone(options_for_config(config, ChartSettings(environment="oceanswim",
                                                                   ocean_swim={"size": 5})))
        self.assertIsNone(options_for_config(ModelConfig(0.99, "tabular", 0, True, False, 0.1, 0.0, 0,
                                                         proper_reward_prior=True, posterior_samples=2), settings))
        with patch("ui.callbacks.available_steps", return_value=[0, 100]):
            self.assertTrue(all(update["visible"] for update in checkpoint_slider_visibility(config, settings)))
            self.assertFalse(any(update["visible"] for update in checkpoint_slider_visibility(config, ChartSettings())))
            self.assertFalse(checkpoint_slider_visibility(config, ChartSettings(
                environment="oceanswim", ocean_swim={"size": 5}))[0]["visible"])
        with patch("ui.callbacks.available_steps", return_value=[]):
            self.assertFalse(checkpoint_slider_visibility(config, settings)[0]["visible"])

    def test_slider_index_maps_to_checkpoint_and_updates_readout(self):
        from ui.callbacks import checkpoint_slider_label, jump_to_checkpoint

        self.assertEqual(checkpoint_slider_label(10), "Checkpoint: **1,000 steps**")
        self.assertEqual(checkpoint_slider_label(11), "Checkpoint: **2,000 steps**")
        self.assertEqual(checkpoint_slider_label(19), "Checkpoint: **10,000 steps**")
        with patch("ui.callbacks.fast_forward", return_value="restored") as forward:
            self.assertEqual(jump_to_checkpoint(None, None, None, 11), "restored")
            forward.assert_called_once_with(None, None, None, 2_000)

    def test_hypothesis_enables_both_heatmaps(self):
        from ui.callbacks import enable_rollout_heatmaps

        settings = ChartSettings()
        self.assertFalse(settings.expected or settings.trajectory)
        expected, trajectory, expected_column, trajectory_column = enable_rollout_heatmaps(settings)
        self.assertTrue(expected and trajectory and settings.expected and settings.trajectory)
        self.assertTrue(expected_column["visible"] and trajectory_column["visible"])

    def test_fast_forward_renders_cached_posterior_mean_and_rejects_custom_settings(self):
        import gradio as gr
        from ui.callbacks import fast_forward
        from visualization.rendering import _render_learning_curve

        settings = ChartSettings(environment="oceanswim", ocean_swim={"size": 10, "mdp_seed": 42,
                                                                       "reward_prior_mean": 0.0},
                                 reward=False, movement=False)
        config = ModelConfig(0.99, "tabular", 0, True, False, 0.1, 0.0, 0, proper_reward_prior=True)
        with tempfile.TemporaryDirectory() as directory:
            catalog = generate(("tabular",), 100, 100, Path(directory) / "checkpoints.json")
            with patch("ui.callbacks.restore_checkpoint", side_effect=lambda model, step:
                       restore_checkpoint(model, step, catalog)):
                with patch("ui.callbacks._visible_charts", return_value=("expected", "trajectory", "curve")):
                    output = fast_forward(config, None, settings, 100)
            self.assertEqual(output[0]["total_steps"], 100)
            self.assertEqual(output[1:4], ("expected", "trajectory", "Checkpoint: 100 training steps | Big OceanSwim, tabular PSRL"))
            restored = output[0]
            self.assertEqual(len(restored["episode_returns"]), 3)
            chart = _render_learning_curve(restored["episode_returns"], restored["episode_lengths"], 28,
                                           restored["episode_expected_returns"], show_average=False)
            reference = init_session(**checkpoint_options("tabular"))
            for _ in range(100):
                _advance_training_step(reference)
            np.testing.assert_array_equal(chart, _render_learning_curve(
                reference["episode_returns"], reference["episode_lengths"], 28,
                reference["episode_expected_returns"], show_average=False))
            self.assertFalse(np.array_equal(chart, _render_learning_curve([], [], 28, [], show_average=False)))
            with self.assertRaisesRegex(gr.Error, "default settings"):
                fast_forward(config, None, ChartSettings(), 100)
            self.assertEqual(fast_forward(config, None, ChartSettings(), None)[0], None)

    def test_checkpoint_pooled_rollout_does_not_mutate_restored_agent(self):
        from ui.callbacks import run_rollout

        options = checkpoint_options("pooled")
        session = init_session(**options)
        session["checkpoint_step"] = 0
        original = session["agent"].exception_assignments.copy()
        config = ModelConfig(0.99, "pooled", 0, True, False, 0.1, 0.0, 0, proper_reward_prior=True)
        settings = ChartSettings(environment="oceanswim", ocean_swim=options["ocean_swim"],
                                 reward=False, movement=False, expected=False, trajectory=False)

        def rollout(current, *args, **kwargs):
            self.assertIsNot(current["agent"], session["agent"])
            current["agent"].exception_assignments[:] = ~current["agent"].exception_assignments
            yield np.zeros_like(current["agent"].r_counts)
            return {"trajectory": [(0, 0)], "value_table": np.zeros(current["agent"].env.n_states),
                    "total_reward": 0.0, "rollout_steps": 1, "episode_moves": 1, "completion_reason": "test"}

        with patch("ui.callbacks.hypothesis_rollout", side_effect=rollout):
            list(run_rollout(config, session, settings))
        np.testing.assert_array_equal(session["agent"].exception_assignments, original)


if __name__ == "__main__":
    unittest.main()
