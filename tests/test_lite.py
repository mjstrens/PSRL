import asyncio
import unittest
from unittest.mock import patch

import numpy as np

from lite.build import build_page, source_files
from runtime import backend
from ui.numeric import PortableImage
from ui.evaluation import BIG_MAZE_LITE, NO_LITE_RUNS, available_paper_runs, lite_message, lite_run_limit
from evaluation.cache import EvaluationCache
from evaluation.paper_evaluation import PAPER_PHASES, _cache_key, reset_paper_evaluation
from evaluation.precompute import preset_options


class LiteProofTests(unittest.TestCase):
    def test_build_embeds_shared_source_and_pinned_runtime(self):
        page = build_page("entrypoint.py")
        self.assertIn("<title>PSRL</title>", page)
        self.assertIn("<title>PSRL</title>", build_page("poc.py"))
        self.assertIn("@gradio/lite@5.45.0/dist/lite.js", page)
        self.assertIn('name="ui/layout.py"', page)
        self.assertIn('name="runtime/backend.py"', page)
        self.assertIn('name="requirements.txt"', page)
        self.assertIn("navigator.serviceWorker.register", page)
        self.assertIn("gradio-file name=\"app.py\" entrypoint", page)
        self.assertIn("numpy", page)
        self.assertIn("matplotlib", page)
        self.assertIn("Pillow", page)
        requirements = page.split("<gradio-requirements>", 1)[1].split("</gradio-requirements>", 1)[0]
        self.assertNotIn("numba", requirements)
        self.assertIn("runtime/backend.py", [name for name, _ in source_files()])

    def test_application_title_is_psrl(self):
        from ui import layout

        self.assertEqual(layout.demo.title, "PSRL")

    def test_training_environment_offers_named_variants(self):
        from ui import layout

        self.assertEqual(layout.training_environment_dropdown.label, "Environment")
        self.assertEqual(layout.training_environment_dropdown.value, "oceanswim_big")
        self.assertEqual(layout.paper_task_preset_dropdown.value, "oceanswim_big")
        self.assertFalse(layout.environment_dropdown.visible)
        choices = dict(layout.training_environment_dropdown.choices)
        self.assertEqual(choices["RiverSwim (6 states)"], "riverswim")
        self.assertEqual(choices["Big RiverSwim (20 states)"], "riverswim_big")
        self.assertEqual(choices["OceanSwim (5×5)"], "oceanswim")
        self.assertEqual(choices["Big OceanSwim (10×10)"], "oceanswim_big")
        self.assertEqual(choices["Custom settings"], "custom")

    def test_checkpoint_slider_is_automatic_and_returns_chart_is_first(self):
        from ui import layout

        self.assertEqual(layout.checkpoint_step.label, "Jump to checkpoint")
        self.assertEqual(layout.checkpoint_step.value, 0)
        self.assertEqual((layout.checkpoint_step.minimum, layout.checkpoint_step.maximum,
                          layout.checkpoint_step.step), (0, 19, 1))
        self.assertFalse(layout.checkpoint_step.visible)
        self.assertFalse(layout.checkpoint_step_label.visible)
        self.assertFalse(hasattr(layout, "checkpoint_btn"))
        self.assertLess(layout.learning_curve_title._id, layout.expected_return_title._id)
        self.assertLess(layout.expected_return_title._id, layout.trajectory_title._id)
        self.assertIn(".training-progress textarea", layout.INFO_CSS)
        self.assertIn('#checkpoint-slider [data-testid="number-input"]', layout.INFO_CSS)
        self.assertIn('#checkpoint-slider input[type="range"]', layout.INFO_JS)
        self.assertIn('header.append(button)', layout.INFO_JS)
        self.assertIn('.checkbox-container:has(> .info-toggle)', layout.INFO_CSS)
        self.assertTrue(any(event["targets"] == [(layout.checkpoint_step._id, "release")]
                            for event in layout.demo.config["dependencies"]))
        self.assertFalse(layout.show_expected_return_checkbox.value)
        self.assertFalse(layout.show_trajectory_checkbox.value)
        self.assertFalse(layout.expected_return_column.visible)
        self.assertFalse(layout.trajectory_column.visible)
        self.assertFalse(layout.chart_interval_input.visible)

    def test_lite_warning_is_hidden_in_native_and_styled_in_browser(self):
        from ui import layout

        self.assertFalse(layout.training_lite_warning.visible)
        self.assertFalse(layout.evaluation_lite_warning.visible)
        self.assertEqual(layout.training_lite_warning.value, f"**{layout.LITE_WARNING}**")
        self.assertEqual(layout.evaluation_lite_warning.value, layout.training_lite_warning.value)
        self.assertIn(".lite-warning", layout.INFO_CSS)

    def test_numba_adapter_keeps_python_fallback(self):
        def kernel(value):
            return value + 1

        with patch.object(backend, "numba", None):
            self.assertIs(backend.njit(cache=True)(kernel), kernel)
            self.assertEqual(backend.njit(kernel)(2), 3)

    def test_lite_images_are_inline_instead_of_file_routes(self):
        image = PortableImage()
        values = np.zeros((2, 2, 3), dtype=np.uint8)
        with patch("ui.numeric.is_lite", return_value=True):
            result = image.postprocess(values)
        self.assertTrue(result.url.startswith("data:image/png;base64,"))
        self.assertIsNone(result.path)

    def test_lite_limits_runs_to_complete_cached_columns(self):
        options = preset_options("riverswim_big", ("tabular", "boss_tabular"), 1)
        cache = EvaluationCache(":memory:", revision="test")
        self.addCleanup(cache.close)
        keys = {}
        for model in options["models"]:
            evaluation, _ = reset_paper_evaluation(**{**options, "models": (model,)}, cache=False)
            keys[model] = _cache_key(evaluation["config"], model)
        for phase in PAPER_PHASES:
            cache.put(keys["tabular"], "tabular", 0, phase, 1.0)
            cache.put(keys["boss_tabular"], "boss_tabular", 0, phase, 1.0)
            cache.put(keys["tabular"], "tabular", 1, phase, 2.0)
        self.assertEqual(available_paper_runs(options, cache), 1)
        for phase in PAPER_PHASES:
            cache.put(keys["boss_tabular"], "boss_tabular", 1, phase, 2.0)
        self.assertEqual(available_paper_runs(options, cache), 2)
        self.assertEqual(lite_run_limit(2, 16), 2)
        self.assertEqual(lite_run_limit(2, 1), 1)
        self.assertEqual(lite_run_limit(0, 16), 0)
        self.assertEqual(available_paper_runs({**options, "big_maze": True, "river_swim": None}, cache), 0)
        self.assertEqual(lite_message({"big_maze": True}), BIG_MAZE_LITE)

    def test_lite_evaluation_callbacks_never_start_uncached_runs(self):
        from ui import layout
        from ui.state import ChartSettings

        values = {name: control.value for name, control in layout.paper_controls.items()}
        values.update(psrl_enabled=True, psrl_models=["tabular"], boss_enabled=False,
                      ucbvi_enabled=False, rmax_enabled=False, model_free=[], run_count=16,
                      chart_settings=ChartSettings(environment="riverswim", river_swim={"n_states": 20}))
        args = [values[name] for name in layout.paper_controls]
        cache = EvaluationCache(":memory:", revision="test")
        self.addCleanup(cache.close)
        options = preset_options("riverswim_big", ("tabular",), 1)
        evaluation, _ = reset_paper_evaluation(**options, cache=False)
        key = _cache_key(evaluation["config"], "tabular")
        with patch("ui.layout.is_lite", return_value=True), \
                patch("ui.evaluation.get_evaluation_cache", return_value=cache), \
                patch("evaluation.paper_evaluation.get_evaluation_cache", return_value=cache):
            empty, report, slider = layout._reset_paper_evaluation(*args)
            self.assertEqual(report, NO_LITE_RUNS)
            self.assertEqual(slider["value"], 0)
            with patch("ui.layout.run_paper_evaluation", side_effect=AssertionError("uncached run started")):
                result = list(layout._run_paper_evaluation(*args, empty))
            self.assertEqual(result[0][1], NO_LITE_RUNS)
            for phase in PAPER_PHASES:
                cache.put(key, "tabular", 0, phase, 3.0)
            cached, _, slider = layout._reset_paper_evaluation(*args)
            self.assertEqual(slider["value"], 1)
            self.assertEqual(cached["run_index"], 1)
            with patch("evaluation.paper_evaluation._advance_training_step", side_effect=AssertionError("cached run restarted")):
                result = list(layout._run_paper_evaluation(*args, cached))
            self.assertEqual(result[-1][0]["run_count"], 1)

    def test_lite_blocks_big_maze_training(self):
        import gradio as gr
        from ui.callbacks import reset_agent
        from ui.state import ModelConfig

        with patch("ui.callbacks.is_lite", return_value=True):
            with self.assertRaisesRegex(gr.Error, "Big Maze is unavailable"):
                reset_agent(ModelConfig(0.99, "tabular", 0, True, False, 0.1, 0.0, 0, big_maze=True))

    def test_lite_training_reports_steps_and_refreshes_charts_between_episodes(self):
        from ui.callbacks import run_training
        from ui.state import ChartSettings, ModelConfig
        from training.session import init_session

        session = init_session(episode_step_limit=100)
        settings = ChartSettings(interval=10, reward=False, movement=False)
        config = ModelConfig(0.99, "tabular", 0, True, False, 0.1, 0.0, 100)

        def step(current):
            current["total_steps"] += 1
            current["episode_steps"] += 1
            return {"episode_complete": False}

        with patch("ui.callbacks.is_lite", return_value=True), \
                patch("ui.callbacks._advance_training_step", side_effect=step), \
                patch("ui.callbacks._visible_charts", return_value=("expected", "trajectory", "curve")) as charts:
            stream = run_training(config, session, settings)
            starting = next(stream)
            first = next(stream)
            second = next(stream)
            third = next(stream)
            stream.close()
        self.assertIn("Training running", starting[3])
        self.assertIn("Steps: 1", first[3])
        self.assertIn("Episode 1", first[3])
        self.assertIn("Steps: 5", second[3])
        self.assertIn("Steps: 10", third[3])
        self.assertEqual(third[1:3], ("expected", "trajectory"))
        charts.assert_called_once()

    def test_lite_episode_progress_tracks_completed_reporting_blocks(self):
        from ui.callbacks import _episode_progress, run_training, stop_training
        from ui.state import ChartSettings, ModelConfig
        from training.session import init_session

        session = init_session(environment="oceanswim", ocean_swim={"size": 10},
                               proper_reward_prior=True)
        settings = ChartSettings(environment="oceanswim", ocean_swim=session["ocean_swim"])
        config = ModelConfig(0.99, "tabular", 0, True, False, 0.1, 0.0, 0,
                             proper_reward_prior=True)
        self.assertEqual(_episode_progress(session), "Episode 1 (28-step block)")
        session["episode_returns"] = [1.0, 2.0, 3.0]
        session["total_steps"] = 100
        session["episode_steps"] = 16
        self.assertEqual(_episode_progress(session), "Episode 4 (28-step block)")

        def step(current):
            current["total_steps"] += 1
            return {"episode_complete": False}

        with patch("ui.callbacks.is_lite", return_value=True), \
                patch("ui.callbacks._advance_training_step", side_effect=step):
            stream = run_training(config, session, settings)
            self.assertIn("Episode 4 (28-step block)", next(stream)[3])
            stream.close()
            self.assertIn("Episode 4 (28-step block)", stop_training(session, settings)[3])

    def test_lite_trajectory_includes_active_steps(self):
        from visualization.rendering import _display_trajectories

        session = {"trajectory_history": [], "active_trajectory": [(0, 0), (0, 1)],
                   "hypothesis_value_table": np.zeros(2)}
        with patch("visualization.rendering.is_lite", return_value=True):
            self.assertEqual(_display_trajectories(session)[0]["trajectory"], [(0, 0), (0, 1)])
        with patch("visualization.rendering.is_lite", return_value=False):
            self.assertEqual(_display_trajectories(session), [])

    def test_lite_async_training_yields_to_browser_between_updates(self):
        from ui.callbacks import run_training_lite
        from ui.state import ChartSettings, ModelConfig
        from training.session import init_session

        session = init_session(episode_step_limit=100)
        config = ModelConfig(0.99, "tabular", 0, True, False, 0.1, 0.0, 100)

        def step(current):
            current["total_steps"] += 1
            return {"episode_complete": False}

        async def updates():
            stream = run_training_lite(config, session, ChartSettings(interval=10))
            first = await anext(stream)
            second = await anext(stream)
            await stream.aclose()
            return first, second

        with patch("ui.callbacks.is_lite", return_value=True), \
                patch("ui.callbacks._advance_training_step", side_effect=step):
            first, second = asyncio.run(updates())
        self.assertIn("Training running", first[3])
        self.assertIn("Steps: 1", second[3])


if __name__ == "__main__":
    unittest.main()
