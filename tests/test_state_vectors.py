import asyncio
import copy
import math
import re
import threading
import unittest
from unittest.mock import patch

import gradio as gr
import numpy as np

from algorithms.bayesian_dp import DEFAULT_ZERO_REWARD_PROBABILITY, StrensBayesianDP
from ui.callbacks import (
    ChartSettings,
    ModelConfig,
    run_rollout,
    run_training,
    set_chart_interval,
    set_expected_chart_visibility,
    set_movement_chart_visibility,
    set_reward_chart_visibility,
    set_trajectory_chart_visibility,
    stop_training,
    update_episode_timeout_default,
)
from environments.dearden_maze import DeardenMazeEnv
from algorithms.factored_mdp import (
    BayesianNonparametricFactoredMDP,
    _multiply_transition_factor_weights,
    _normalize_transition_probabilities,
    _dm_log_likelihood,
)
from algorithms.grouped_reward_model import _normal_log_likelihood
from visualization.rendering import render_sampled_reward_histogram
from environments.state_space import IntegerVectorSpace
from training.loop import _advance_training_step, _noisy_greedy_action
from training.session import (
    DEFAULT_POSTERIOR_SAMPLES,
    DEFAULT_RESAMPLING_THRESHOLD,
    RESAMPLING_FIXED_INTERVAL,
    init_session,
)


class NoisyGreedyActionTests(unittest.TestCase):
    def test_temporary_noise_breaks_exact_ties_without_mutating_q_values(self):
        q_values = np.zeros(4, dtype=np.float64)
        original_q_values = q_values.copy()

        action = _noisy_greedy_action(q_values, np.random.default_rng(0))

        self.assertNotEqual(action, 0)
        np.testing.assert_array_equal(q_values, original_q_values)


class TabularSessionTests(unittest.TestCase):
    def test_session_uses_the_tabular_agent(self):
        session = init_session()

        self.assertIs(type(session["agent"]), StrensBayesianDP)

    def test_training_resamples_at_maze_scaled_interval(self):
        for big_maze, interval in ((False, 24), (True, 72)):
            with self.subTest(big_maze=big_maze):
                session = init_session(big_maze=big_maze)
                env, agent = session["env"], session["agent"]
                values = np.zeros(env.n_states)
                q_values = np.zeros((env.n_states, env.act_dim))
                self.assertEqual(session["steps_since_hypothesis"], interval)
                session["hypothesis_q_table"] = q_values
                session["hypothesis_value_table"] = values
                session["steps_since_hypothesis"] = interval - 1
                with patch.object(env, "step", return_value=(env.pos, 0.0, False)), \
                        patch.object(agent, "update_model"), \
                        patch.object(agent, "sample_mdp", return_value=(None, None)) as sample, \
                        patch.object(agent, "solve_dp", return_value=(values, q_values)):
                    _advance_training_step(session)
                    sample.assert_not_called()
                    _advance_training_step(session)
                    sample.assert_called_once()


class ParameterVisibilityTests(unittest.TestCase):
    def test_named_task_presets_leave_algorithm_controls_available(self):
        from ui import layout as app

        self.assertEqual(app.paper_task_preset_dropdown.value, "oceanswim_big")
        settings = ChartSettings(environment="riverswim")
        updates = app._select_task_preset(
            "oceanswim", settings, "riverswim", 20, 0.35, 0.005, 1.0,
            "Continuing", True, 10, 42, 0.0, False,
        )
        self.assertEqual(settings.environment, "oceanswim")
        self.assertEqual(settings.ocean_swim["size"], 5)
        self.assertEqual(updates[app.ocean_size_slider]["value"], 5)
        self.assertEqual(app._sync_task_preset(
            "oceanswim", False, 20, 0.35, 0.005, 1.0, "Continuing", True,
            5, 42, 0.0, True, True, True,
        ), "oceanswim")
        self.assertEqual(app._sync_task_preset(
            "oceanswim", False, 20, 0.35, 0.005, 1.0, "Continuing", True,
            7, 42, 0.0, True, True, True,
        ), "custom")
        self.assertIn(("Greedy limit: bonus = 1e-6", "ucbvi_greedy"),
                      app.paper_ucbvi_models_group.choices)
        self.assertTrue(app.paper_psrl_checkbox.value)
        self.assertEqual(app.river_n_states_slider.value, 20)
        self.assertEqual(app.ocean_size_slider.value, 10)

    def test_custom_task_preset_preserves_controls_and_resets_current_evaluation(self):
        from ui import layout as app

        settings = ChartSettings(environment="riverswim", river_swim={"n_states": 20})
        updates = app._select_task_preset(
            "custom", settings, "riverswim", 20, 0.35, 0.005, 1.0,
            "Continuing", True, 10, 42, 0.0, False,
        )
        self.assertEqual(updates, {app.environment_dropdown: gr.skip()})
        event = next(event for event in app.demo.fns.values()
                     if getattr(event.fn, "__name__", "") == "_reset_for_preset")
        values = {name: control.value for name, control in app.paper_controls.items()}
        values["chart_settings"] = settings
        evaluation, report = event.fn("custom", *(values[name] for name in app.paper_controls))
        self.assertEqual(evaluation["config"]["river_swim"]["n_states"], 20)
        self.assertIn(app.CUSTOM_PRESET_NOTE, report)

    def test_any_successor_checkbox_matches_training_and_evaluation(self):
        from ui import layout as app

        dependency = next(
            dependency for dependency in app.demo.config["dependencies"]
            if (app.river_any_successor_checkbox._id, "input") in dependency["targets"]
        )
        event = app.demo.fns[dependency["id"]]
        for any_successor in (True, False):
            with self.subTest(any_successor=any_successor):
                settings = ChartSettings(environment="riverswim")
                inputs = [
                    settings if control is app.chart_settings_state else control.value
                    for control in event.inputs
                ]
                inputs[event.inputs.index(app.environment_dropdown)] = "riverswim"
                inputs[event.inputs.index(app.river_n_states_slider)] = 5
                inputs[event.inputs.index(app.river_any_successor_checkbox)] = any_successor
                event.fn(*inputs)
                self.assertEqual(settings.river_swim["neighbors_only"], not any_successor)
                session = init_session(
                    environment="riverswim", river_swim=settings.river_swim,
                )
                self.assertEqual(
                    session["env"].successors[2][0],
                    (0, 1, 2, 3, 4) if any_successor else (1, 2, 3),
                )
                values = {
                    name: settings if control is app.chart_settings_state else control.value
                    for name, control in app.paper_controls.items()
                }
                evaluation, report = app._reset_paper_evaluation(
                    *(values[name] for name in app.paper_controls)
                )
                self.assertEqual(
                    evaluation["config"]["river_swim"]["neighbors_only"], not any_successor,
                )
                custom = next(line for line in report.splitlines() if line.startswith("| Custom |"))
                self.assertEqual("neighbour-only successors=on" in custom, not any_successor)

    @patch("ui.callbacks._render_current_charts", return_value=(None, None, None))
    def test_reset_all_restores_hidden_controls_and_recreates_runs(self, _render_charts):
        from gradio.state_holder import SessionState
        from ui import layout as app

        root = next(
            dependency for dependency in app.demo.config["dependencies"]
            if (app.reset_all_btn._id, "click") in dependency["targets"]
            and dependency["outputs"]
        )
        state = SessionState(app.demo)
        changed_settings = ChartSettings(
            reward=False, movement=True, interval=99, expected=False, trajectory=False,
            environment="dearden", river_swim={"n_states": 3},
        )
        state[app.chart_settings_state._id] = changed_settings
        state[app.session_state._id] = {"total_steps": 123}
        state[app.paper_evaluation_state._id] = {"phase_steps": 456}
        for control in (
            app.episode_timeout_override_state,
            app.standard_reward_prior_std_state,
            app.standard_paper_run_count_state,
        ):
            state[control._id] = 7

        async def reset():
            dependency = root
            values = {}
            first_updates = None
            while dependency is not None:
                event = app.demo.fns[dependency["id"]]
                response = await app.demo.process_api(
                    event,
                    [None if control.stateful else values[control] for control in event.inputs],
                    state=state,
                )
                updates = dict(zip(event.outputs, response["data"], strict=True))
                if first_updates is None:
                    first_updates = updates
                    self.assertIsNone(state[app.session_state._id])
                    self.assertIsNone(state[app.paper_evaluation_state._id])
                for control, update in updates.items():
                    if not control.stateful:
                        if isinstance(update, dict) and update.get("__type__") == "update":
                            if "value" in update:
                                values[control] = update["value"]
                        else:
                            values[control] = update
                dependency = next((
                    child for child in app.demo.config["dependencies"]
                    if child["trigger_after"] == dependency["id"] and child["outputs"]
                ), None)
            return first_updates

        updates = asyncio.run(reset())
        settings = state[app.chart_settings_state._id]
        self.assertIsNot(settings, changed_settings)
        self.assertEqual(settings.environment, "oceanswim")
        self.assertEqual(settings.river_swim["n_states"], 20)
        self.assertEqual(settings.ocean_swim["size"], 10)
        self.assertEqual((settings.reward, settings.movement, settings.interval), (True, False, 10))
        for control in (
            app.episode_timeout_override_state,
            app.standard_reward_prior_std_state,
            app.standard_paper_run_count_state,
        ):
            self.assertIsNone(state[control._id])
        self.assertEqual(updates[app.posterior_samples_input]["value"], 1)
        self.assertFalse(updates[app.posterior_samples_input]["visible"])
        self.assertEqual(updates[app.resampling_threshold_input]["value"], 10)
        self.assertEqual(updates[app.pooled_local_concentration_input]["value"], 1.0)
        self.assertEqual(updates[app.algorithm_dropdown]["choices"], [["PSRL", "psrl"]])
        self.assertTrue(updates[app.neighbors_only_checkbox]["interactive"])
        self.assertTrue(updates[app.paper_cumulative_checkbox]["value"])
        session = state[app.session_state._id]
        self.assertEqual(session["total_steps"], 0)
        self.assertEqual(session["env"].n_states, 100)
        self.assertTrue(session["agent"].proper_reward_prior)
        self.assertEqual(
            state[app.paper_evaluation_state._id]["config"]["models"],
            ("tabular", "boss_tabular", "rmax", "double_q"),
        )
        settings.river_swim["n_states"] = 3
        settings.interval = 99
        asyncio.run(reset())
        self.assertEqual(state[app.chart_settings_state._id].river_swim["n_states"], 20)
        self.assertEqual(state[app.chart_settings_state._id].interval, 10)

    @patch("ui.callbacks._render_current_charts", return_value=(None, None, None))
    def test_replication_button_restores_paper_settings(self, _render_charts):
        from gradio.state_holder import SessionState
        from ui import layout as app
        from ui.callbacks import reset_agent

        event = next(
            event for event in app.demo.fns.values()
            if event.fn == app._replicate_strens_settings
        )
        settings = ChartSettings(
            reward=False, movement=False, expected=False, trajectory=False,
            environment="riverswim", river_swim={"n_states": 5},
        )
        state = SessionState(app.demo)
        state[app.chart_settings_state._id] = settings
        state[app.episode_timeout_override_state._id] = 12
        state[app.standard_reward_prior_std_state._id] = 0.03
        state[app.standard_paper_run_count_state._id] = 7
        response = asyncio.run(app.demo.process_api(
            event, [None, 5, 0.3, 0.01, 2.0, "Episodic", False], state=state,
        ))
        updates = dict(zip(event.outputs, response["data"], strict=True))

        def value(control):
            update = updates.get(control, control.value)
            return update.get("value", control.value) if isinstance(update, dict) else update

        config = ModelConfig(**{
            name: value(control) for name, control in app.model_controls.items()
        })
        session = reset_agent(config, settings)[0]
        self.assertEqual(settings.environment, "dearden")
        self.assertFalse(session["env"].big_maze)
        self.assertFalse(session["env"].stochastic_reward)
        self.assertTrue(session["env"].neighbors_only)
        self.assertFalse(session["env"].include_wall_states)
        self.assertEqual(session["algorithm"], "psrl")
        self.assertEqual(session["posterior_model"], "tabular")
        self.assertFalse(session["agent"].proper_reward_prior)
        self.assertEqual(session["gamma"], 0.99)
        self.assertEqual(session["posterior_samples"], 1)
        self.assertEqual(session["resampling_strategy"], RESAMPLING_FIXED_INTERVAL)
        self.assertEqual(session["steps_since_hypothesis"], 24)
        self.assertEqual(session["episode_step_limit"], 0)
        self.assertTrue(updates[app.neighbors_only_checkbox]["interactive"])
        self.assertFalse(updates[app.paper_cumulative_checkbox]["value"])
        for control in (
            app.episode_timeout_override_state,
            app.standard_reward_prior_std_state,
            app.standard_paper_run_count_state,
        ):
            self.assertIsNone(state[control._id])
        evaluation, report = app._reset_paper_evaluation(*(
            settings if control is app.chart_settings_state else value(control)
            for control in app.paper_inputs
        ))
        self.assertEqual(evaluation["run_count"], 16)
        self.assertEqual(evaluation["config"]["reward_prior_std"], 0.1)
        self.assertEqual(evaluation["config"]["transition_concentration"], 1.0)
        self.assertEqual(evaluation["config"]["zero_reward_probability"], 0.0)
        self.assertFalse(evaluation["cumulative_reward"])

    def test_algorithm_groups_offer_all_evaluation_methods(self):
        from ui import layout as app

        select = next(
            event for event in app.demo.fns.values()
            if event.inputs == [app.algorithm_family_dropdown]
        )
        self.assertEqual(select.outputs, [app.algorithm_dropdown])
        for family, methods in (
            ("psrl", {"psrl"}),
            ("non_bayesian", {"ucbvi", "rmax"}),
            ("model_free", {"qlearning", "double_q", "delayed_q"}),
        ):
            with self.subTest(family=family):
                update = select.fn(family)
                self.assertEqual({value for _, value in update["choices"]}, methods)
                self.assertIn(update["value"], methods)
                self.assertEqual(update["visible"], family != "psrl")

    def test_model_free_selection_hides_posterior_diagnostics(self):
        from ui import layout as app

        event = next(
            event for event in app.demo.fns.values()
            if event.fn == app._algorithm_display_updates
        )
        for algorithm in ("qlearning", "double_q", "delayed_q"):
            with self.subTest(algorithm=algorithm):
                updates = dict(zip(event.outputs, event.fn(algorithm, True, True), strict=True))
                for control in (
                    app.show_reward_distribution_checkbox,
                    app.show_movement_heatmap_checkbox,
                    app.reward_distribution_out,
                    app.movement_heatmap_out,
                ):
                    self.assertFalse(updates[control]["visible"])
                self.assertIn("Learned Values", updates[app.expected_return_title]["value"])
                self.assertIn("Policy rollout", updates[app.rollout_btn]["value"])
                psrl = dict(zip(event.outputs, event.fn("psrl", True, False), strict=True))
                self.assertTrue(psrl[app.show_reward_distribution_checkbox]["visible"])

    def test_numeric_swim_probability_clips_and_applies_only_on_commit(self):
        from gradio.state_holder import SessionState
        from ui import layout as app
        from ui.callbacks import set_environment

        dependencies = app.demo.config["dependencies"]
        for control in app.demo.blocks.values():
            if isinstance(control, gr.Number):
                for event_name in ("input", "change"):
                    self.assertFalse(any(
                        (control._id, event_name) in dependency["targets"]
                        for dependency in dependencies
                    ))
        for event_name in ("blur", "submit"):
            commit = next(
                dependency for dependency in dependencies
                if (app.river_p_right_input._id, event_name) in dependency["targets"]
            )
            apply = next(
                dependency for dependency in dependencies
                if dependency["trigger_after"] == commit["id"]
            )
            self.assertIs(app.demo.fns[apply["id"]].fn, set_environment)
            for entered, expected in ((0, 0.05), (1.2, 0.95), (0.375, 0.375)):
                with self.subTest(event=event_name, entered=entered):
                    state = SessionState(app.demo)
                    settings = ChartSettings()
                    state[app.chart_settings_state._id] = settings
                    response = asyncio.run(app.demo.process_api(
                        app.demo.fns[commit["id"]], [entered], state=state,
                    ))
                    self.assertEqual(response["data"], [expected])
                    event = app.demo.fns[apply["id"]]
                    inputs = [
                        None if control.stateful else
                        expected if control is app.river_p_right_input else control.value
                        for control in event.inputs
                    ]
                    asyncio.run(app.demo.process_api(event, inputs, state=state))
                    self.assertEqual(settings.river_swim["p_right"], expected)
                    self.assertEqual(settings.river_swim["reward_left"], 0.005)
                    self.assertEqual(settings.river_swim["reward_right"], 1.0)
        with patch("ui.numeric.gr.Warning") as warning:
            response = asyncio.run(app.demo.process_api(
                app.demo.fns[commit["id"]], [None],
            ))
        self.assertEqual(response["data"], [app.river_p_right_input.value])
        warning.assert_called_once()
        self.assertEqual(app.gamma_slider.get_block_name(), "slider")
        self.assertEqual(app.gamma_slider.preprocess(1.2), app.gamma_slider.maximum)
        self.assertEqual(app.gamma_slider.preprocess(-1), app.gamma_slider.minimum)

    def test_reward_distribution_control_toggles_histogram(self):
        from ui import layout as app

        self.assertEqual(app.show_reward_distribution_checkbox.label, "Show reward distribution")
        self.assertTrue(app.reward_distribution_out.visible)
        update = next(
            event.fn for event in app.demo.fns.values()
            if event.inputs == [
                app.show_reward_distribution_checkbox, app.chart_settings_state, app.session_state,
            ]
            and event.outputs == [app.reward_distribution_out]
        )
        settings = ChartSettings()
        self.assertTrue(update(True, settings, None)["visible"])
        self.assertFalse(update(False, settings, None)["visible"])

    def test_environment_discount_defaults_reach_evaluation(self):
        from ui import layout as app

        dependency = next(
            dependency for dependency in app.demo.config["dependencies"]
            if (app.environment_dropdown._id, "input") in dependency["targets"]
        )
        event = app.demo.fns[dependency["id"]]
        self.assertEqual(event.outputs, [app.gamma_slider])
        for environment, big_maze, expected in (
            ("dearden", False, 0.99),
            ("dearden", True, 0.995),
            ("riverswim", False, 0.99),
            ("riverswim", True, 0.99),
        ):
            with self.subTest(environment=environment, big_maze=big_maze):
                gamma = event.fn(environment, big_maze)
                self.assertEqual(gamma, expected)
                values = {name: control.value for name, control in app.paper_controls.items()}
                values.update(
                    gamma=gamma, big_maze=big_maze,
                    chart_settings=ChartSettings(
                        environment=environment, river_swim={"n_states": 4},
                    ),
                )
                evaluation, _ = app._reset_paper_evaluation(
                    *(values[name] for name in app.paper_controls)
                )
                self.assertEqual(evaluation["config"]["gamma"], expected)
                values["gamma"] = 0.975
                evaluation, _ = app._reset_paper_evaluation(
                    *(values[name] for name in app.paper_controls)
                )
                self.assertEqual(evaluation["config"]["gamma"], 0.975)
        parameter_event = next(
            event for event in app.demo.fns.values()
            if event.inputs == app.environment_inputs
            and event.outputs == app.environment_outputs
        )
        self.assertNotIn(app.gamma_slider, parameter_event.outputs)

    def test_big_maze_control_updates_default_and_saves_reward_scale(self):
        from ui import layout as app
        from ui.callbacks import select_big_maze

        event = next(
            event for event in app.demo.fns.values()
            if getattr(event.fn, "callback", None) == select_big_maze
        )
        self.assertEqual(
            event.inputs[-2:],
            [app.standard_reward_prior_std_state, app.chart_settings_state],
        )
        self.assertEqual(
            event.outputs[-4:],
            [app.gamma_slider, app.reward_prior_std_input, app.standard_reward_prior_std_state,
             app.stochastic_reward_checkbox],
        )

    def test_learning_curve_title_follows_maze_size(self):
        from ui import layout as app

        self.assertEqual(app.learning_curve_title.value, "### Returns & Reward per 28 Steps")
        self.assertEqual(app.learning_curve_out.label, "Returns & Reward per 28 Steps")
        update = next(
            event.fn for event in app.demo.fns.values()
            if event.inputs == [app.big_maze_checkbox, app.chart_settings_state]
            and event.outputs == [app.learning_curve_title, app.learning_curve_out]
        )
        for big_maze, steps in ((True, 90), (False, 30)):
            heading, image = update(big_maze, ChartSettings())
            self.assertEqual(heading["value"], f"### Returns & Reward per {steps} Steps")
            self.assertEqual(image["label"], f"Returns & Reward per {steps} Steps")
            self.assertNotIn("value", image)

    def test_big_maze_defaults_to_four_runs_and_restores_standard_count(self):
        from ui import layout as app

        self.assertEqual(app.paper_run_count_slider.value, 16)
        update = next(
            event.fn for event in app.demo.fns.values()
            if event.inputs == [
                app.big_maze_checkbox, app.paper_run_count_slider,
                app.standard_paper_run_count_state,
            ]
            and event.outputs == [app.paper_run_count_slider, app.standard_paper_run_count_state]
        )
        for standard_runs in (16, 7):
            big_count, saved = update(True, standard_runs, None)
            self.assertEqual(big_count, 4)
            self.assertEqual(saved, standard_runs)
            restored, saved = update(False, 11, saved)
            self.assertEqual(restored, standard_runs)
            self.assertIsNone(saved)

    def test_big_maze_run_count_event_preserves_user_selection(self):
        from ui import layout as app
        from gradio.state_holder import SessionState

        state = SessionState(app.demo)
        event = next(
            event for event in app.demo.fns.values()
            if event.fn == app._update_paper_run_count
        )

        async def change_maze():
            big = await app.demo.process_api(event, [True, 7, None], state=state)
            self.assertEqual(big["data"][0], 4)
            standard = await app.demo.process_api(event, [False, 11, None], state=state)
            self.assertEqual(standard["data"][0], 7)

        asyncio.run(change_maze())

    def test_controls_follow_selected_models(self):
        from ui import layout as app

        pooled_controls = [
            app.pooled_shared_concentration_input,
            app.pooled_local_concentration_input,
        ]
        self.assertTrue(all(not control.visible for control in pooled_controls))
        self.assertTrue(app.reward_prior_kappa_input.visible)
        self.assertFalse(app.zero_reward_probability_input.visible)

        pooled_update = next(
            event.fn for event in app.demo.fns.values()
            if event.inputs == [app.posterior_model_dropdown]
            and event.outputs == pooled_controls + [app.show_movement_heatmap_checkbox]
        )
        for model, visible in (("tabular", False), ("pooled", True)):
            *updates, heatmaps = pooled_update(model)
            self.assertEqual([update["visible"] for update in updates], [visible, visible])
            self.assertEqual(heatmaps, gr.skip())

        kappa_update = next(
            event.fn for event in app.demo.fns.values()
            if event.inputs == [app.proper_reward_prior_input]
            and event.outputs == [app.reward_prior_kappa_input]
        )
        self.assertFalse(kappa_update(False)["visible"])
        self.assertTrue(kappa_update(True)["visible"])


class BaselineTrainingUITests(unittest.TestCase):
    def test_baselines_reset_train_and_roll_out_without_bayesian_status(self):
        from algorithms.modelfree import MODEL_FREE_AGENTS
        from ui.callbacks import reset_agent

        for algorithm, agent_type in MODEL_FREE_AGENTS.items():
            with self.subTest(algorithm=algorithm):
                settings = ChartSettings(
                    reward=False, movement=False, expected=False, trajectory=False,
                    environment="riverswim", river_swim={"n_states": 4},
                )
                config = ModelConfig(
                    0.9, "tabular", 0, True, False, 0.1, 0.0, 20,
                    algorithm=algorithm,
                )
                session, _, _, status, *_ = reset_agent(config, settings)
                self.assertIsInstance(session["agent"], agent_type)
                self.assertNotIn("posterior", status)
                self.assertNotIn("reward prior", status)
                training = run_training(config, session, settings)
                try:
                    trained = next(training)[0]
                finally:
                    training.close()
                self.assertIs(trained, session)
                self.assertEqual(trained["total_steps"], 20)
                self.assertEqual(int(trained["agent"].r_counts.sum()), 20)
                counts = trained["agent"].r_counts.copy()
                rollout = list(run_rollout(config, trained, settings))
                self.assertTrue(rollout[-1][3].startswith("Policy rollout "))
                np.testing.assert_array_equal(trained["agent"].r_counts, counts)


class RewardHypothesisTests(unittest.TestCase):
    def test_proper_reward_prior_and_posterior_parameters(self):
        env = DeardenMazeEnv()
        agent = StrensBayesianDP(
            env, reward_prior_std=2.0, proper_reward_prior=True,
            reward_prior_kappa=0.25,
        )
        state = env.start_state
        index = (env.pos_to_idx(state), 1)
        agent.update_model(state, 1, env._move(state, 1), 2.0)
        self.assertAlmostEqual(agent._mean_rewards()[index], 2.0 / 1.25)
        agent.update_model(state, 1, env._move(state, 1), 0.0)

        class RecordingRng:
            def gamma(self, shape, scale):
                self.shape = shape.copy()
                return np.ones_like(shape)

            def normal(self, loc, scale):
                self.loc = loc.copy()
                self.scale = scale.copy()
                return loc

        rng = RecordingRng()
        samples = agent._sample_rewards(rng)
        beta = (4.0 + 2.0 + 0.25 * 2.0 / 2.25) / 2.0
        self.assertAlmostEqual(agent.posterior_mean_mdp()[1][index], 2.0 / 2.25)
        self.assertAlmostEqual(samples[index], 2.0 / 2.25)
        self.assertAlmostEqual(rng.shape[index], 2.0)
        self.assertAlmostEqual(rng.scale[index], math.sqrt(beta / 2.25))
        unobserved = (index[0], 0)
        self.assertEqual(rng.shape[unobserved], 1.0)
        self.assertAlmostEqual(rng.scale[unobserved], math.sqrt(2.0 / 0.25))
        self.assertIn("obs μ=1", agent._reward_report(
            np.where(agent.r_counts > 0, 1.0, 0.0)
        ))

    def test_proper_reward_prior_validation_and_pooled_session(self):
        env = DeardenMazeEnv()
        for kappa in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(kappa=kappa):
                with self.assertRaises(ValueError):
                    StrensBayesianDP(env, reward_prior_kappa=kappa)
        with self.assertRaisesRegex(ValueError, "zero_reward_probability=0"):
            StrensBayesianDP(
                env, proper_reward_prior=True, zero_reward_probability=0.1
            )
        for model in ("tabular", "pooled"):
            with self.subTest(model=model):
                session = init_session(
                    posterior_model=model, proper_reward_prior=True,
                    reward_prior_kappa=0.02,
                )
                self.assertTrue(session["agent"].proper_reward_prior)
                self.assertEqual(session["agent"].reward_prior_kappa, 0.02)
                self.assertEqual(session["reward_prior_kappa"], 0.02)

    def test_factored_model_uses_the_tabular_reward_model(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        state = env.start_state
        next_state = env._move(state, 1)
        tabular = StrensBayesianDP(env, reward_prior_std=1.0)
        factored = BayesianNonparametricFactoredMDP(env, reward_prior_std=1.0)
        for reward in (0.0, 0.0, 2.0):
            tabular.update_model(state, 1, next_state, reward)
            factored.update_model(state, 1, next_state, reward)

        np.testing.assert_array_equal(
            factored.posterior_mean_mdp()[1], tabular._mean_rewards()
        )
        np.testing.assert_array_equal(
            factored._sample_rewards(np.random.default_rng(3)),
            tabular._sample_rewards(np.random.default_rng(3)),
        )

    def test_tabular_posterior_mean_is_the_sample_mean(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        state = env.start_state
        next_state = env._move(state, 1)
        agent = StrensBayesianDP(env, reward_prior_std=1.0)
        for reward in (0.0, 0.0, 2.0):
            agent.update_model(state, 1, next_state, reward)
        means = agent._mean_rewards()
        self.assertAlmostEqual(means[env.pos_to_idx(state), 1], 2.0 / 3.0)
        self.assertEqual(means[env.pos_to_idx(state), 0], 0.0)

    def test_zero_reward_probability_controls_unobserved_rewards(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        all_zero = StrensBayesianDP(env, zero_reward_probability=1.0)
        self.assertTrue(np.all(all_zero._sample_rewards(np.random.default_rng(0)) == 0.0))
        none_zero = StrensBayesianDP(env, zero_reward_probability=0.0)
        self.assertTrue(np.all(none_zero._sample_rewards(np.random.default_rng(0)) != 0.0))

    def test_tabular_observed_sampling_is_centred_on_the_sample_mean(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        state = env.start_state
        next_state = env._move(state, 1)
        agent = StrensBayesianDP(env, reward_prior_std=1.0)
        for reward in (0.0, 0.0, 3.0):
            agent.update_model(state, 1, next_state, reward)
        index = (env.pos_to_idx(state), 1)
        samples = np.array([
            agent._sample_rewards(np.random.default_rng(seed))[index]
            for seed in range(4000)
        ])
        self.assertAlmostEqual(samples.mean(), 1.0, delta=0.1)

    def test_unobserved_rewards_are_never_exactly_zero(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        agent = StrensBayesianDP(env)
        sampled = agent._sample_rewards(np.random.default_rng(1))
        self.assertTrue(np.all(sampled != 0.0))

    def test_factored_likelihood_strongly_separates_different_rewards(self):
        parameters = (0.1, 1.0)
        mixed = np.array([0.0, 0.0, 3.0])
        split = _normal_log_likelihood((0, 0, 1), mixed, parameters)
        joint = _normal_log_likelihood((0, 0, 0), mixed, parameters)
        self.assertGreater(split - joint, 100.0)

    def test_factored_likelihood_matches_numerical_marginal(self):
        sigma, kappa = 0.7, 2.0
        rewards = np.array([0.5, 1.5, 1.0])
        mu = np.linspace(-12.0, 12.0, 400001)
        log_integrand = (
            -0.5 * kappa * mu**2
            + 0.5 * math.log(kappa / (2.0 * math.pi))
            + sum(
                -0.5 * ((r - mu) / sigma) ** 2
                - 0.5 * math.log(2.0 * math.pi * sigma**2)
                for r in rewards
            )
        )
        numerical = math.log(np.sum(np.exp(log_integrand)) * (mu[1] - mu[0]))
        analytic = _normal_log_likelihood((0, 0, 0), rewards, (sigma, kappa))
        self.assertAlmostEqual(analytic, numerical, places=5)

class ChartUpdateTests(unittest.TestCase):
    def test_control_defaults_and_gradio_wiring(self):
        from ui import layout as app

        self.assertEqual(app.chart_interval_input.value, 10)
        settings = copy.deepcopy(app.chart_settings_state.value)
        self.assertEqual(settings.interval, 10)
        self.assertTrue(settings.reward)
        self.assertFalse(settings.movement)
        self.assertFalse(settings.expected or settings.trajectory)
        for callback, inputs in (
            (set_chart_interval, [app.chart_interval_input, app.chart_settings_state]),
            (set_expected_chart_visibility, [
                app.show_expected_return_checkbox, app.chart_settings_state,
                app.session_state, app.flag_state_dropdown,
            ]),
            (set_trajectory_chart_visibility, [
                app.show_trajectory_checkbox, app.chart_settings_state,
                app.session_state, app.flag_state_dropdown,
            ]),
            (set_movement_chart_visibility, [
                app.show_movement_heatmap_checkbox, app.chart_settings_state, app.session_state,
            ]),
        ):
            self.assertTrue(any(event.fn == callback and event.inputs == inputs for event in app.demo.fns.values()))
        timeout_default_event = next(
            event for event in app.demo.fns.values()
            if event.fn == update_episode_timeout_default
        )
        self.assertEqual(
            timeout_default_event.inputs,
            [
                app.environment_dropdown,
                app.river_n_states_slider,
                app.river_mode_radio,
                app.episode_timeout_override_state,
            ],
        )
        self.assertEqual(timeout_default_event.outputs, [app.episode_timeout_slider])
        self.assertTrue(app.episode_timeout_slider.visible)
        self.assertEqual(app.episode_timeout_slider.step, 1)
        self.assertTrue(any(
            event.inputs == [app.episode_timeout_slider]
            and event.outputs == [app.episode_timeout_override_state]
            for event in app.demo.fns.values()
        ))

    def test_interval_changes_during_training_and_performance_updates_each_episode(self):
        session = init_session(episode_step_limit=1)
        agent = session["agent"]
        settings = ChartSettings(reward=False, movement=False, interval=2, expected=False, trajectory=False)
        values = np.zeros(agent.env.n_states)
        q_values = np.zeros((agent.env.n_states, agent.env.act_dim))
        performance = np.zeros((2, 2, 3), dtype=np.uint8)
        with patch.object(agent, "solve_dp", return_value=(values, q_values)), \
                patch.object(agent, "posterior_mean_mdp") as posterior, \
                patch("ui.callbacks.render_observed_movement_heatmaps") as movement, \
                patch("ui.callbacks.render_sampled_reward_histogram") as histogram, \
                patch("ui.callbacks._render_learning_curve", return_value=performance) as fast_curve, \
                patch("visualization.rendering._render_learning_curve", return_value=performance) as refresh_curve:
            stream = run_training(
                ModelConfig(0.99, "tabular", 0, True, False, 0.1, DEFAULT_ZERO_REWARD_PROBABILITY, 1),
                session, chart_settings=settings,
            )
            first = next(stream)
            second = next(stream)
            set_chart_interval(1, settings)
            third = next(stream)
            stream.close()

        for output in (first, second, third):
            self.assertIs(output[4], performance)
            for index in (1, 2, 5, 6):
                self.assertEqual(output[index], gr.skip())
        self.assertEqual(fast_curve.call_count, 1)
        self.assertEqual(refresh_curve.call_count, 2)
        posterior.assert_not_called()
        movement.assert_not_called()
        histogram.assert_not_called()
        self.assertEqual(len(session["episode_returns"]), 3)

    def test_default_interval_refreshes_after_ten_episodes(self):
        session = init_session(episode_step_limit=1)
        settings = ChartSettings(movement=False, expected=False, trajectory=False)
        performance = np.zeros((2, 2, 3), dtype=np.uint8)
        session["training_sampled_rewards"] = np.zeros_like(session["agent"].r_counts)

        def finish_episode(current):
            current["episode_returns"].append(0.0)
            current["episode_lengths"].append(1)
            return {"episode_complete": True, "completion_reason": "timeout", "episode_steps": 1}

        with patch("ui.callbacks._advance_training_step", side_effect=finish_episode), \
                patch("ui.callbacks._render_learning_curve", return_value=performance), \
                patch("ui.callbacks._render_current_charts", return_value=(None, None, performance)) as charts:
            stream = run_training(
                ModelConfig(0.99, "tabular", 0, True, False, 0.1, DEFAULT_ZERO_REWARD_PROBABILITY, 1),
                session, chart_settings=settings,
            )
            for _ in range(9):
                self.assertIs(next(stream)[4], performance)
            charts.assert_not_called()
            self.assertIs(next(stream)[4], performance)
            stream.close()
        charts.assert_called_once()

    def test_gradio_events_mutate_the_shared_session_settings(self):
        from ui import layout as app
        from gradio.state_holder import SessionState

        state = SessionState(app.demo)
        settings = state[app.chart_settings_state._id]
        state[app.session_state._id] = init_session()
        event = next(event for event in app.demo.fns.values() if event.fn == set_movement_chart_visibility)
        interval_event = next(event for event in app.demo.fns.values() if event.fn == set_chart_interval)

        async def change_controls():
            await app.demo.process_api(event, [False, None, None], state=state)
            await app.demo.process_api(interval_event, [3, None], state=state)

        asyncio.run(change_controls())
        self.assertIs(state[app.chart_settings_state._id], settings)
        self.assertFalse(settings.movement)
        self.assertEqual(settings.interval, 3)

    def test_gradio_interval_change_affects_active_training_generator(self):
        from ui import layout as app
        from gradio.state_holder import SessionState

        state = SessionState(app.demo)
        session = init_session(episode_step_limit=1)
        session["training_sampled_rewards"] = np.zeros_like(session["agent"].r_counts)
        state[app.session_state._id] = session
        event = next(
            event for event in app.demo.fns.values()
            if getattr(event.fn, "callback", None) == run_training
        )
        interval_event = next(event for event in app.demo.fns.values() if event.fn == set_chart_interval)
        inputs = [
            0.99, "tabular", 0, True, False, 0.1, 0.0, 1,
            1.0, 1.0, 1.0, False, 0.01, False, "psrl", 1.0, False,
            DEFAULT_POSTERIOR_SAMPLES, RESAMPLING_FIXED_INTERVAL,
            DEFAULT_RESAMPLING_THRESHOLD, None, None,
        ]

        def finish_episode(current):
            current["episode_returns"].append(0.0)
            current["episode_lengths"].append(1)
            return {"episode_complete": True, "completion_reason": "timeout", "episode_steps": 1}

        async def change_while_running():
            first = await app.demo.process_api(event, inputs, state=state)
            self.assertTrue(first["is_generating"])
            charts.assert_not_called()
            await app.demo.process_api(interval_event, [1, None], state=state)
            second = await app.demo.process_api(event, inputs, state=state, iterator=first["iterator"])
            await second["iterator"].aclose()

        with patch("ui.callbacks._advance_training_step", side_effect=finish_episode), \
                patch("ui.callbacks._render_learning_curve", return_value=None), \
                patch("ui.callbacks._render_current_charts", return_value=(None, None, None)) as charts, \
                patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None):
            asyncio.run(change_while_running())
        charts.assert_called_once()

    def test_gradio_heatmap_visibility_events_update_layouts(self):
        from ui import layout as app
        from gradio.state_holder import SessionState

        state = SessionState(app.demo)
        state[app.session_state._id] = init_session()
        settings = state[app.chart_settings_state._id]

        async def toggle(callback):
            event = next(event for event in app.demo.fns.values() if event.fn == callback)
            hidden = await app.demo.process_api(event, [False, None, None, 0], state=state)
            shown = await app.demo.process_api(event, [True, None, None, 0], state=state)
            self.assertFalse(hidden["data"][0]["visible"])
            self.assertTrue(shown["data"][0]["visible"])

        with patch("ui.callbacks._render_current_charts", return_value=(None, None, None)) as charts:
            asyncio.run(toggle(set_expected_chart_visibility))
            asyncio.run(toggle(set_trajectory_chart_visibility))
        self.assertTrue(settings.expected and settings.trajectory)
        self.assertEqual(charts.call_count, 2)

    def test_hidden_rollout_keeps_rewards_without_rendering_optional_charts(self):
        session = init_session(episode_step_limit=1)
        settings = ChartSettings(reward=False, movement=False, expected=False, trajectory=False)
        agent = session["agent"]
        rewards = np.full_like(agent.r_counts, 2.0)
        values = np.zeros(agent.env.n_states)
        q_values = np.zeros((agent.env.n_states, agent.env.act_dim))
        with patch.object(agent, "sample_mdp", return_value=(None, rewards)), \
                patch.object(agent, "solve_dp", return_value=(values, q_values)), \
                patch.object(agent, "posterior_mean_mdp") as posterior, \
                patch("ui.callbacks.render_sampled_reward_histogram") as histogram, \
                patch("ui.callbacks.render_observed_movement_heatmaps") as movement:
            outputs = list(run_rollout(
                ModelConfig(0.99, "tabular", 0, True, False, 0.1, DEFAULT_ZERO_REWARD_PROBABILITY, 1),
                session, chart_settings=settings,
            ))
        self.assertEqual(outputs[0][-1], gr.skip())
        self.assertEqual(outputs[-1][5], gr.skip())
        np.testing.assert_array_equal(session["reward_hypothesis_rewards"], rewards)
        posterior.assert_not_called()
        histogram.assert_not_called()
        movement.assert_not_called()

    def test_showing_hidden_charts_renders_latest_data(self):
        settings = ChartSettings(reward=False, movement=False, expected=False, trajectory=False)
        session = init_session()
        rewards = np.full_like(session["agent"].r_counts, 2.0)
        session["reward_hypothesis_rewards"] = rewards
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        with patch("ui.callbacks.render_sampled_reward_histogram", return_value=image) as histogram, \
                patch("ui.callbacks.render_observed_movement_heatmaps", return_value=image) as movement, \
                patch("ui.callbacks._render_current_charts", return_value=(image, image, image)) as charts:
            self.assertIs(set_reward_chart_visibility(True, settings, session)["value"], image)
            self.assertIs(set_movement_chart_visibility(True, settings, session)["value"], image)
            self.assertIs(set_expected_chart_visibility(True, settings, session, 0)[1], image)
            self.assertIs(set_trajectory_chart_visibility(True, settings, session, 0)[1], image)
            np.testing.assert_array_equal(histogram.call_args.args[0], rewards)
            movement.assert_called_once_with(session["agent"])
            self.assertEqual(charts.call_count, 2)
            set_reward_chart_visibility(False, settings, session)
            set_movement_chart_visibility(False, settings, session)
            set_expected_chart_visibility(False, settings, session, 0)
            set_trajectory_chart_visibility(False, settings, session, 0)
            self.assertEqual(charts.call_count, 2)
            histogram.assert_called_once()
            movement.assert_called_once()

    def test_interval_rejects_nonpositive_or_fractional_values(self):
        settings = ChartSettings()
        for interval in (0, -1, 1.5, float("nan")):
            with self.subTest(interval=interval), self.assertRaises(gr.Error):
                set_chart_interval(interval, settings)
        self.assertEqual(settings.interval, 10)


class RewardHypothesisReportTests(unittest.TestCase):
    def test_report_lists_state_actions_with_sampled_mean_above_threshold(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        agent = BayesianNonparametricFactoredMDP(env, zero_reward_probability=1.0)
        state = env.start_state
        other_state = env._move(state, 1)
        agent.update_model(state, 1, other_state, 2.0)
        agent.update_model(state, 1, other_state, 2.0)
        agent.update_model(other_state, 0, state, 0.0)
        other_agent = copy.deepcopy(agent)

        with patch.object(agent, "_gibbs_sweep"), patch.object(other_agent, "_gibbs_sweep"):
            probabilities, rewards, report = agent.sample_mdp_with_reward_report(
                np.random.default_rng(42)
            )
            expected_probabilities, expected_rewards = other_agent.sample_mdp(
                np.random.default_rng(42)
            )

        np.testing.assert_array_equal(probabilities, expected_probabilities)
        np.testing.assert_array_equal(rewards, expected_rewards)
        sampled_mean = rewards[env.pos_to_idx(state), 1]
        self.assertIn("#obs=2 | obs μ=2", report)
        self.assertIn(f"samp μ={sampled_mean:.3g}", report)
        self.assertEqual(report.count("#obs="), 1)

    def test_training_displays_latest_sample_for_each_episode(self):
        session = init_session(episode_step_limit=3)
        env, agent = session["env"], session["agent"]
        value_table = np.zeros(agent.env.n_states)
        q_table = np.zeros((agent.env.n_states, agent.env.act_dim))
        rewards = [np.full_like(agent.r_counts, i) for i in range(6)]
        images = [np.full((2, 2, 3), i, dtype=np.uint8) for i in (1, 2)]
        with patch("training.loop.HYPOTHESIS_RESAMPLE_INTERVAL", 1), \
                patch.object(env, "step", return_value=(env.pos, 0.0, False)), \
                patch.object(agent, "sample_mdp", side_effect=[(None, r) for r in rewards]) as sample, \
                patch.object(agent, "solve_dp", return_value=(value_table, q_table)), \
                patch("ui.callbacks.render_sampled_reward_histogram", side_effect=images) as histogram, \
                patch("ui.callbacks._render_current_charts", return_value=(None, None, None)), \
                patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None):
            stream = run_training(
                ModelConfig(0.99, "tabular", 0, True, False, 0.1, DEFAULT_ZERO_REWARD_PROBABILITY, 3),
                session,
            )
            first = next(stream)
            second = next(stream)
            stream.close()

        self.assertEqual(sample.call_count, 6)
        self.assertEqual(histogram.call_count, 2)
        np.testing.assert_array_equal(histogram.call_args_list[0].args[0], rewards[2])
        np.testing.assert_array_equal(histogram.call_args_list[1].args[0], rewards[5])
        self.assertIs(first[-1], images[0])
        self.assertIs(second[-1], images[1])
        self.assertIs(session["reward_hypothesis_histogram"], images[1])
        self.assertEqual(len(session["episode_returns"]), 2)

    def test_training_restores_its_sample_after_a_rollout(self):
        session = init_session(episode_step_limit=2)
        env, agent = session["env"], session["agent"]
        rewards = np.full_like(agent.r_counts, 2.0)
        values = np.zeros(env.n_states)
        q_values = np.zeros((env.n_states, env.act_dim))
        training_image = np.ones((2, 2, 3), dtype=np.uint8)
        with patch.object(env, "step", return_value=(env.pos, 0.0, False)), \
                patch.object(agent, "sample_mdp", return_value=(None, rewards)) as sample, \
                patch.object(agent, "solve_dp", return_value=(values, q_values)), \
                patch("ui.callbacks.render_sampled_reward_histogram", return_value=training_image) as histogram, \
                patch("ui.callbacks._render_current_charts", return_value=(None, None, None)), \
                patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None):
            _advance_training_step(session)
            session["reward_hypothesis_histogram"] = np.zeros_like(training_image)
            stream = run_training(
                ModelConfig(0.99, "tabular", 0, True, False, 0.1, DEFAULT_ZERO_REWARD_PROBABILITY, 2),
                session,
            )
            output = next(stream)
            stream.close()

        sample.assert_called_once()
        histogram.assert_called_once()
        np.testing.assert_array_equal(histogram.call_args.args[0], rewards)
        self.assertIs(output[-1], training_image)

    def test_training_renders_real_tabular_and_pooled_reward_samples(self):
        for model in ("tabular", "pooled"):
            with self.subTest(model=model):
                session = init_session(posterior_model=model, episode_step_limit=1)
                agent = session["agent"]
                values = np.zeros(agent.env.n_states)
                q_values = np.zeros((agent.env.n_states, agent.env.act_dim))
                with patch.object(agent, "solve_dp", return_value=(values, q_values)), \
                        patch("ui.callbacks._render_current_charts", return_value=(None, None, None)), \
                        patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None):
                    stream = run_training(
                        ModelConfig(0.99, model, 0, True, False, 0.1, DEFAULT_ZERO_REWARD_PROBABILITY, 1),
                        session,
                    )
                    output = next(stream)
                    stream.close()

                self.assertEqual(session["training_sampled_rewards"].shape, agent.r_counts.shape)
                self.assertEqual(output[-1].shape, (340, 720, 3))
                self.assertIs(output[-1], session["reward_hypothesis_histogram"])

    def test_training_new_session_clears_previous_histogram(self):
        session = init_session(episode_step_limit=1)
        session["reward_hypothesis_histogram"] = np.zeros((2, 2, 3), dtype=np.uint8)
        stream = run_training(
            ModelConfig(0.9, "tabular", 0, True, False, 0.1, DEFAULT_ZERO_REWARD_PROBABILITY, 1),
            session,
        )
        output = next(stream)
        stream.close()

        self.assertIsNot(output[0], session)
        self.assertIsNone(output[0]["reward_hypothesis_histogram"])
        self.assertIsNone(output[-1])

    def test_rollout_displays_all_initial_sampled_rewards_before_first_step(self):
        session = init_session(episode_step_limit=2)
        agent = session["agent"]
        value_table = np.zeros(agent.env.n_states)
        q_table = np.zeros((agent.env.n_states, agent.env.act_dim))
        rewards = np.arange(agent.env.n_states * agent.env.act_dim, dtype=float).reshape(
            agent.env.n_states, agent.env.act_dim
        )
        with patch.object(agent, "solve_dp", return_value=(value_table, q_table)), \
                patch("ui.callbacks._render_current_charts", return_value=(None, None, None)), \
                patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None), \
                patch("training.loop.HYPOTHESIS_RESAMPLE_INTERVAL", 1), \
                patch.object(agent, "sample_mdp", side_effect=[(None, rewards), (None, rewards + 1)]) as sample, \
                patch("ui.callbacks.render_sampled_reward_histogram", wraps=render_sampled_reward_histogram) as histogram, \
                patch.object(DeardenMazeEnv, "step", autospec=True, side_effect=DeardenMazeEnv.step) as step:
            stream = run_rollout(
                ModelConfig(0.99, "tabular", 0, True, False, 0.1, DEFAULT_ZERO_REWARD_PROBABILITY, 2),
                session,
            )
            first = next(stream)
            step.assert_not_called()
            outputs = [first, *stream]
        self.assertEqual(step.call_count, 2)
        self.assertEqual(sample.call_count, 2)
        histogram.assert_called_once()
        np.testing.assert_array_equal(histogram.call_args.args[0], rewards)
        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0][-1].shape, (340, 720, 3))
        self.assertIs(outputs[0][-1], session["reward_hypothesis_histogram"])
        self.assertEqual(outputs[1][-1], gr.skip())
        self.assertIn("timed out", outputs[1][3])

    def test_pause_without_session_preserves_output_order(self):
        output = stop_training(None)
        self.assertEqual(len(output), 7)
        self.assertEqual(output[3], "No training session is available to stop.")

    def test_big_maze_rollout_uses_matching_environment(self):
        session = init_session(big_maze=True, episode_step_limit=1)
        agent = session["agent"]
        values = np.zeros(agent.env.n_states)
        q_values = np.zeros((agent.env.n_states, agent.env.act_dim))
        with patch.object(agent, "solve_dp", return_value=(values, q_values)), \
                patch("ui.callbacks._render_current_charts", return_value=(None, None, None)), \
                patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None), \
                patch("training.loop.DeardenMazeEnv", wraps=DeardenMazeEnv) as create_env:
            outputs = list(run_rollout(
                ModelConfig(0.99, "tabular", 0, True, False, 0.1, 0.0, 1, big_maze=True),
                session,
            ))
        self.assertTrue(create_env.call_args.kwargs["big_maze"])
        self.assertIn("timed out", outputs[-1][3])

    def test_big_maze_rollout_scales_resampling_interval(self):
        session = init_session(big_maze=True, episode_step_limit=4)
        agent = session["agent"]
        values = np.zeros(agent.env.n_states)
        q_values = np.zeros((agent.env.n_states, agent.env.act_dim))
        with patch("training.loop.HYPOTHESIS_RESAMPLE_INTERVAL", 1), \
                patch.object(DeardenMazeEnv, "step", return_value=(agent.env.pos, 0.0, False)), \
                patch.object(agent, "sample_mdp", return_value=(None, np.zeros_like(agent.r_counts))) as sample, \
                patch.object(agent, "solve_dp", return_value=(values, q_values)), \
                patch("ui.callbacks._render_current_charts", return_value=(None, None, None)), \
                patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None):
            outputs = list(run_rollout(
                ModelConfig(0.99, "tabular", 0, True, False, 0.1, 0.0, 4, big_maze=True),
                session,
            ))
        self.assertEqual(sample.call_count, 2)
        self.assertIn("timed out after 4 moves", outputs[-1][3])


class FactoredLikelihoodCacheTests(unittest.TestCase):
    def test_model_lock_is_recreated_when_model_is_deepcopied(self):
        agent = BayesianNonparametricFactoredMDP(DeardenMazeEnv(slip_prob=0.0))

        copied_agent = copy.deepcopy(agent)

        self.assertIsNot(copied_agent._model_lock, agent._model_lock)

    def test_cached_transition_score_matches_and_reuses_likelihood(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        agent = BayesianNonparametricFactoredMDP(env)
        state = env.start_state
        next_state = env._move(state, 1)
        agent.update_model(state, 1, next_state, 0.0)
        _, outputs = agent._prepare_gibbs_cache()
        mask = agent._input_masks[0]
        output_codes, cardinality = agent._output_codes(outputs, (0,))
        selected_rows = np.ones(len(outputs), dtype=bool)
        eta = agent.alpha0 / cardinality

        expected = _dm_log_likelihood(
            agent._transition_group_id_cache[mask][selected_rows],
            output_codes[selected_rows],
            agent._transition_group_count_cache[mask],
            cardinality,
            eta,
        )
        actual = agent._cached_transition_dm_score(
            mask,
            selected_rows,
            output_codes,
            cardinality,
            eta,
        )
        cache_size = len(agent._transition_dm_score_cache)
        repeated = agent._cached_transition_dm_score(
            mask,
            selected_rows,
            output_codes,
            cardinality,
            eta,
        )

        self.assertEqual(actual, expected)
        self.assertEqual(repeated, expected)
        self.assertEqual(len(agent._transition_dm_score_cache), cache_size)

    def test_sampling_waits_for_concurrent_model_update(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        agent = BayesianNonparametricFactoredMDP(env)
        state = env.start_state
        next_state = env._move(state, 1)
        agent.update_model(state, 1, next_state, 0.0)

        input_appended = threading.Event()
        finish_update = threading.Event()
        sample_attempted = threading.Event()
        sweep_started = threading.Event()
        errors = []

        class PausingInputs(list):
            def append(self, value):
                super().append(value)
                input_appended.set()
                if not finish_update.wait(timeout=5):
                    raise TimeoutError("Test update was not released.")

        agent.transition_inputs = PausingInputs(agent.transition_inputs)
        original_sweep = agent._gibbs_sweep

        def tracked_sweep(rng):
            sweep_started.set()
            return original_sweep(rng)

        agent._gibbs_sweep = tracked_sweep

        def update_model():
            try:
                agent.update_model(state, 1, next_state, 0.0)
            except Exception as error:
                errors.append(error)

        def sample_model():
            try:
                sample_attempted.set()
                agent.sample_mdp(np.random.default_rng(1))
            except Exception as error:
                errors.append(error)

        update_thread = threading.Thread(target=update_model)
        sample_thread = threading.Thread(target=sample_model)
        update_thread.start()
        self.assertTrue(input_appended.wait(timeout=5))
        sample_thread.start()
        try:
            self.assertTrue(sample_attempted.wait(timeout=5))
            self.assertFalse(sweep_started.wait(timeout=0.1))
        finally:
            finish_update.set()

        update_thread.join(timeout=10)
        sample_thread.join(timeout=30)
        self.assertFalse(update_thread.is_alive())
        self.assertFalse(sample_thread.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(sweep_started.is_set())
        self.assertEqual(len(agent.transition_inputs), len(agent.transition_outputs))


class NumbaSamplingKernelTests(unittest.TestCase):
    def test_numba_dp_preserves_broadcasting_and_rejects_invalid_shapes(self):
        agent = StrensBayesianDP(DeardenMazeEnv())
        probabilities, rewards = agent.sample_mdp(np.random.default_rng(42))
        probabilities = probabilities[:, :1, :]
        rewards = rewards[:, :1]
        initial = np.arange(agent.env.n_states, dtype=np.float64) / 10
        agent._last_value_estimate = initial.copy()
        expected_first_q = rewards + agent.gamma * np.sum(
            probabilities * initial[agent.effect_successors], axis=2
        )
        expected_values = np.max(expected_first_q, axis=1)
        expected_q = rewards + agent.gamma * np.sum(
            probabilities * expected_values[agent.effect_successors], axis=2
        )

        values, q_values = agent.solve_dp(probabilities, rewards, max_iters=1)

        np.testing.assert_allclose(values, expected_values)
        np.testing.assert_allclose(q_values, expected_q)
        with self.assertRaises(ValueError):
            agent.solve_dp(probabilities[:-1], rewards)
        with self.assertRaises(ValueError):
            agent.solve_dp(probabilities, rewards[:-1])

    def test_numba_dp_matches_numpy_for_cold_and_warm_starts(self):
        rng = np.random.default_rng(42)
        for neighbors_only in (True, False):
            with self.subTest(neighbors_only=neighbors_only):
                env = DeardenMazeEnv(neighbors_only=neighbors_only)
                agent = StrensBayesianDP(env)
                probabilities, rewards = agent.sample_mdp(rng)
                for max_iters, initial_values in (
                    (0, None),
                    (1, rng.normal(size=env.n_states)),
                    (7, rng.normal(size=env.n_states)),
                    (1000, None),
                ):
                    with self.subTest(max_iters=max_iters):
                        agent._last_value_estimate = (
                            None if initial_values is None else initial_values.copy()
                        )
                        expected = (
                            np.zeros(env.n_states)
                            if initial_values is None else initial_values.copy()
                        )
                        iterations = 0
                        converged = False
                        for iteration in range(1, max_iters + 1):
                            q_values = rewards + agent.gamma * np.sum(
                                probabilities * expected[agent.effect_successors], axis=2
                            )
                            next_values = np.max(q_values, axis=1)
                            difference = float(np.max(np.abs(next_values - expected)))
                            expected = next_values
                            iterations = iteration
                            if difference < 0.01:
                                converged = True
                                break
                        expected_q = rewards + agent.gamma * np.sum(
                            probabilities * expected[agent.effect_successors], axis=2
                        )

                        values, q_values = agent.solve_dp(
                            probabilities, rewards, max_iters=max_iters
                        )

                        np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-12)
                        np.testing.assert_allclose(q_values, expected_q, rtol=1e-12, atol=1e-12)
                        self.assertEqual(agent.last_solve_iterations, iterations)
                        self.assertEqual(agent.last_solve_converged, converged)
                        np.testing.assert_array_equal(agent._last_value_estimate, values)

    def test_numba_transition_kernels_match_reference_calculation(self):
        normal_effect_mask = np.array(
            [
                [[True, False, True], [False, True, False]],
                [[True, True, False], [False, False, False]],
            ],
            dtype=bool,
        )
        candidate_codes = np.array(
            [
                [[0, -1, 1], [-1, 1, -1]],
                [[1, 0, -1], [-1, -1, -1]],
            ],
            dtype=np.int64,
        )
        query_states = np.array([0, 0, 1, 1], dtype=np.int64)
        query_actions = np.array([0, 1, 0, 1], dtype=np.int64)
        theta_by_query = np.array(
            [
                [0.25, 0.75],
                [0.6, 0.4],
                [0.3, 0.7],
                [0.5, 0.5],
            ],
            dtype=np.float64,
        )
        joint_weights = np.ones((4, 3), dtype=np.float64)
        expected_weights = joint_weights.copy()

        for query_index, (state, action) in enumerate(
            zip(query_states, query_actions)
        ):
            slots = np.flatnonzero(normal_effect_mask[state, action])
            expected_weights[query_index, slots] *= theta_by_query[
                query_index,
                candidate_codes[state, action, slots],
            ]

        _multiply_transition_factor_weights(
            joint_weights,
            theta_by_query,
            candidate_codes,
            normal_effect_mask,
            query_states,
            query_actions,
        )
        np.testing.assert_array_equal(joint_weights, expected_weights)

        reset_probabilities = np.array([0.1, 0.2, 0.3, 0.4])
        probabilities = _normalize_transition_probabilities(
            joint_weights,
            normal_effect_mask,
            reset_probabilities,
            query_states,
            query_actions,
            3,
        )
        self.assertEqual(probabilities.shape, (4, 4))
        np.testing.assert_allclose(np.sum(probabilities, axis=1), 1.0)
        self.assertEqual(probabilities[3, 3], 1.0)


class IntegerVectorSpaceTests(unittest.TestCase):
    def test_bounds_and_effect_application(self):
        space = IntegerVectorSpace(
            dimensions=(("x", 0, 2), ("flag", 0, 1)),
            states=((0, 0), (1, 0), (2, 1)),
        )

        self.assertEqual(space.effect_lower_bounds, (-2, -1))
        self.assertEqual(space.effect_upper_bounds, (2, 1))
        self.assertEqual(space.apply_effect((1, 0), (1, 1)), (2, 1))
        self.assertEqual(space.index_of((2, 1)), 2)
        with self.assertRaises(ValueError):
            space.apply_effect((1, 0), (0, 1))


class StationaryOccupancyTests(unittest.TestCase):
    def test_big_wall_maze_occupancy_handles_deep_state_graph(self):
        env = DeardenMazeEnv(big_maze=True, include_wall_states=True)
        agent = StrensBayesianDP(env)
        probabilities, _ = agent.posterior_mean_mdp()
        q_values = np.random.default_rng(42).normal(
            size=(env.n_states, env.act_dim)
        )

        occupancy = agent.stationary_state_occupancy(probabilities, q_values)

        self.assertAlmostEqual(float(np.sum(occupancy)), 1.0)
        self.assertTrue(np.all(occupancy >= 0.0))

    def test_reducible_policy_uses_start_state_absorption_weights(self):
        agent = StrensBayesianDP(DeardenMazeEnv(slip_prob=0.0))
        state_count, action_count, effect_count = agent.effect_mask.shape
        start = agent.env.pos_to_idx(agent.env.start_state)
        first_recurrent = (start + 1) % state_count
        second_recurrent = (start + 2) % state_count
        successors = np.broadcast_to(
            np.arange(state_count)[:, None, None],
            agent.effect_successors.shape,
        ).copy()
        successors[start, 0, 0] = first_recurrent
        successors[start, 0, 1] = second_recurrent
        probabilities = np.zeros((state_count, action_count, effect_count))
        probabilities[:, 0, 0] = 1.0
        probabilities[start, 0, 0] = 0.5
        probabilities[start, 0, 1] = 0.5
        q_values = np.zeros((state_count, action_count))
        q_values[:, 1:] = -1.0
        agent.effect_successors = successors

        occupancy = agent.stationary_state_occupancy(probabilities, q_values)

        self.assertAlmostEqual(occupancy[first_recurrent], 0.5)
        self.assertAlmostEqual(occupancy[second_recurrent], 0.5)
        self.assertAlmostEqual(float(np.sum(occupancy)), 1.0)
        self.assertEqual(np.count_nonzero(occupancy), 2)


class VectorStateMazeTests(unittest.TestCase):
    def test_stochastic_reward_defaults_and_distribution(self):
        self.assertFalse(DeardenMazeEnv().stochastic_reward)
        self.assertTrue(DeardenMazeEnv(big_maze=True).stochastic_reward)
        self.assertEqual(DeardenMazeEnv(big_maze=True).max_reward, 9.0)
        env = DeardenMazeEnv(stochastic_reward=True)
        draws = {k: [env._goal_reward(k) for _ in range(4000)] for k in (1, 2, 3)}
        self.assertEqual(set(draws[1]), {1.0})
        self.assertEqual(set(draws[2]), {1.0, 3.0})
        self.assertEqual(set(draws[3]), {1.0, 9.0})
        for k in (1, 2, 3):
            self.assertAlmostEqual(float(np.mean(draws[k])), k, delta=0.25)

    def test_big_maze_scales_geometry_and_collects_centered_flags(self):
        env = DeardenMazeEnv(big_maze=True, slip_prob=0.0, stochastic_reward=False)
        expected_walls = {
            (row * 3 + dr, col * 3 + dc)
            for row, col in DeardenMazeEnv.WALLS
            for dr in range(3)
            for dc in range(3)
        }
        self.assertEqual((env.rows, env.cols), (18, 21))
        self.assertEqual(env.walls, expected_walls)
        self.assertEqual(env.n_states, 2376)
        self.assertEqual((env.start, env.goal), ((0, 0), (0, 20)))
        self.assertEqual(
            env.flag_locations, {(16, 1): 0, (1, 7): 1, (13, 19): 2}
        )
        for location, flag in env.flag_locations.items():
            state = env.state_from_flag_mask(*location, 0)
            self.assertEqual(env._move(state, 1)[:2], (location[0] + 1, location[1]))
            self.assertEqual(env._move(state, 1)[2 + flag], 1)

        env.pos = env.state_from_flag_mask(1, 20, 7)
        successor, reward, reached = env.step(0)
        self.assertTrue(reached)
        self.assertEqual(reward, 3.0)
        self.assertEqual(successor, env.start_state)
        self.assertEqual(env.last_goal_state[:2], env.goal)

        walls_included = DeardenMazeEnv(big_maze=True, include_wall_states=True)
        self.assertEqual(walls_included.n_states, 3024)
        self.assertEqual(walls_included.walls, expected_walls)

    def test_big_maze_requires_neighbor_limited_successors(self):
        with self.assertRaisesRegex(ValueError, "immediate-neighbour"):
            DeardenMazeEnv(big_maze=True, neighbors_only=False)

    def test_big_maze_models_sample_and_train(self):
        for model in ("tabular", "pooled"):
            with self.subTest(model=model):
                session = init_session(big_maze=True, posterior_model=model)
                self.assertEqual(session["env"].n_states, 2376)
                probabilities, rewards = session["agent"].sample_mdp(
                    np.random.default_rng(42)
                )
                np.testing.assert_allclose(probabilities.sum(axis=2), 1.0)
                self.assertEqual(rewards.shape, (2376, 4))
                self.assertEqual(session["env"].flag_locations[(1, 7)], 1)
                _advance_training_step(session)
                self.assertEqual(session["total_steps"], 1)

    def test_neighbor_setting_controls_transition_support_size(self):
        limited = DeardenMazeEnv(neighbors_only=True)
        unrestricted = DeardenMazeEnv(neighbors_only=False)

        self.assertLessEqual(
            max(
                len(limited.successors[state][action])
                for state in range(limited.n_states)
                for action in range(limited.act_dim)
            ),
            5,
        )
        self.assertEqual(
            len(unrestricted.successors[0][0]),
            unrestricted.n_states,
        )

    def test_flags_are_separate_coordinates_collected_on_departure(self):
        env = DeardenMazeEnv(slip_prob=0.0)

        self.assertEqual(env.n_states, 264)
        self.assertEqual(
            env.state_space.dimension_names,
            ("row", "column", "flag_0", "flag_1", "flag_2"),
        )
        state = env.start_state
        for action in (1, 1, 3, 3, 0, 0):
            state = env._move(state, action)
        self.assertEqual(state, (0, 2, 0, 0, 0))
        self.assertEqual(env.flag_mask_from_state(state), 0)
        self.assertEqual(
            env.pos_to_idx(state),
            env.pos_to_idx(env.state_from_flag_mask(0, 2, 0)),
        )
        self.assertEqual(env._move(state, 2), state)
        departed = env._move(state, 1)
        self.assertEqual(departed, (1, 2, 0, 1, 0))
        self.assertEqual(env.flag_mask_from_state(departed), 2)

    def test_wall_transition_support_updates_departed_flag(self):
        env = DeardenMazeEnv(include_wall_states=True, slip_prob=0.0)
        source = (0, 2, 0, 0, 0)
        expected = (0, 1, 0, 1, 0)

        successor_indices = env.successors[env.pos_to_idx(source)][2]

        self.assertIn(env.pos_to_idx(expected), successor_indices)

    def test_transitions_use_coordinate_effect_vectors(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        agent = StrensBayesianDP(env)
        source = (0, 5, 0, 0, 0)
        source_index = env.pos_to_idx(source)
        start_index = env.pos_to_idx(env.start_state)
        effect_slot = int(np.flatnonzero(
            agent.effect_mask[source_index, 3]
            & np.all(
                agent.effects[source_index, 3]
                == np.subtract(env.start_state, source),
                axis=1,
            )
        )[0])

        self.assertEqual(agent.effects.ndim, 4)
        self.assertEqual(agent.effect_counts.shape, agent.effect_mask.shape)
        self.assertEqual(
            agent.effect_successors[source_index, 3, effect_slot],
            start_index,
        )
        agent.update_model(source, 3, env.start_state, 1.0, goal_reached=True)
        self.assertEqual(agent.effect_counts[source_index, 3, effect_slot], 1.0)
        self.assertEqual(agent.observed_reset_counts_by_action[3], 1)
        probabilities, rewards = agent.sample_mdp(np.random.default_rng(5))
        value_table, q_table = agent.solve_dp(
            probabilities,
            rewards,
            max_iters=5,
        )
        self.assertEqual(value_table.shape, (env.n_states,))
        self.assertEqual(q_table.shape, (env.n_states, env.act_dim))

    def test_sampled_model_keeps_effect_probabilities_separate_from_vectors(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        agent = StrensBayesianDP(env)

        probabilities, rewards = agent.sample_mdp(np.random.default_rng(4))

        self.assertEqual(probabilities.shape, agent.effect_mask.shape)
        self.assertEqual(rewards.shape, (env.n_states, env.act_dim))
        np.testing.assert_allclose(np.sum(probabilities, axis=2), 1.0)

    def test_factored_model_samples_and_solves_an_mdp(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        agent = BayesianNonparametricFactoredMDP(env)
        prior_probabilities, prior_rewards = agent.posterior_mean_mdp()
        self.assertEqual(prior_probabilities.shape, agent.effect_mask.shape)
        self.assertEqual(prior_rewards.shape, (env.n_states, env.act_dim))
        np.testing.assert_allclose(np.sum(prior_probabilities, axis=2), 1.0)
        has_normal_successors = np.any(agent._normal_effect_mask, axis=2)
        reset_prior_probability = (
            agent.RESET_BETA_PRIOR[0] / sum(agent.RESET_BETA_PRIOR)
        )
        np.testing.assert_allclose(
            prior_probabilities[:, :, -1][has_normal_successors],
            reset_prior_probability,
        )
        np.testing.assert_allclose(
            prior_probabilities[:, :, -1][~has_normal_successors],
            1.0,
        )

        start = env.start_state
        after_move = env._move(start, 1)
        agent.update_model(start, 1, after_move, 0.0)
        agent.update_model((0, 5, 0, 0, 0), 3, start, 1.0, goal_reached=True)

        probabilities, rewards = agent.sample_mdp(np.random.default_rng(4))

        self.assertEqual(probabilities.shape, agent.effect_mask.shape)
        self.assertEqual(rewards.shape, (env.n_states, env.act_dim))
        self.assertEqual(agent.output_partition.shape, (env.state_space.n_dimensions,))
        np.testing.assert_allclose(np.sum(probabilities, axis=2), 1.0)
        self.assertTrue(np.all(np.isfinite(rewards)))
        values, q_values = agent.solve_dp(
            probabilities,
            rewards,
            max_iters=5,
        )
        self.assertEqual(values.shape, (env.n_states,))
        self.assertEqual(q_values.shape, (env.n_states, env.act_dim))

    def test_factored_model_uses_all_observations(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        agent = BayesianNonparametricFactoredMDP(
            env,
            reward_prior_std=1.0,
            zero_reward_probability=0.0,
        )
        state = env.start_state
        next_state = env._move(state, 1)
        agent.update_model(state, 1, next_state, 0.0)
        agent.update_model(state, 1, next_state, 0.0)
        agent.update_model(state, 1, next_state, 2.0)

        _, rewards = agent.posterior_mean_mdp()

        self.assertAlmostEqual(rewards[env.pos_to_idx(state), 1], 2.0 / 3.0)
        self.assertEqual(np.count_nonzero(rewards), 1)

    def test_factored_projection_codes_preserve_input_groups(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        agent = BayesianNonparametricFactoredMDP(env)
        inputs, _ = agent._all_state_action_inputs()

        for mask in agent._input_masks:
            selected = tuple(
                index for index, included in enumerate(mask) if included
            )
            encoded = agent._project_keys(inputs, mask)
            expected_to_encoded = {}
            encoded_to_expected = {}
            for row, key in zip(inputs, encoded):
                expected = tuple(int(row[index]) for index in selected)
                self.assertEqual(expected_to_encoded.setdefault(expected, key), key)
                self.assertEqual(encoded_to_expected.setdefault(key, expected), expected)


if __name__ == "__main__":
    unittest.main()
