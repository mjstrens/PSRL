import unittest
from unittest.mock import patch

from evaluation.paper_evaluation import (
    PAPER_MODELS, _paper_results_report, reset_paper_evaluation, run_paper_evaluation,
    set_paper_cumulative, stop_paper_evaluation,
)
from training.session import (
    RESAMPLING_BOSS_ORIGINAL,
    RESAMPLING_FIXED_INTERVAL,
    init_session,
)


class PaperEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cache_patch = patch("evaluation.paper_evaluation.get_evaluation_cache", return_value=None)
        self.cache_patch.start()
        self.addCleanup(self.cache_patch.stop)

    def test_evaluation_table_bold_values_keep_the_table_font_size(self):
        from ui import layout

        self.assertTrue(layout.paper_cumulative_checkbox.value)
        self.assertIn(
            ".evaluation-results table strong {\n    font-size: inherit;\n    font-weight: 700;",
            layout.INFO_CSS,
        )

    def test_cumulative_reward_sums_within_runs_without_changing_phase_data(self):
        evaluation, _ = reset_paper_evaluation(
            0.99, True, False, 0.1, 0.0, 0, 2, models=["tabular", "pooled"],
        )
        self.assertTrue(evaluation["cumulative_reward"])
        evaluation["results"][1] = [1.0, 3.0]
        evaluation["results"][2] = [4.0, 8.0]
        evaluation["results"][3] = [2.0, 6.0]
        evaluation["pooled_results"][1] = [2.0, 4.0]
        evaluation["pooled_results"][2] = [5.0, 9.0]
        evaluation["pooled_results"][3] = [3.0, 7.0]
        same, report = set_paper_cumulative(True, evaluation)
        self.assertIs(same, evaluation)
        self.assertIn("### **Dearden Maze:** cumulative reward", report)
        self.assertIn("cumulative reward earned", report)
        self.assertIn("by the end of each 20,000-step phase", report)
        self.assertIn("| 2 | 2 | 2513.0 ± — | 8.0 ± 3.0 | **10.0 ± 3.0** |", report)
        self.assertIn("| 3 | 2 | — | 12.0 ± 5.0 | **15.0 ± 5.0** |", report)
        self.assertEqual(evaluation["results"][2], [4.0, 8.0])
        self.assertEqual(evaluation["pooled_results"][2], [5.0, 9.0])
        _, report = set_paper_cumulative(False, evaluation)
        self.assertIn("| 2 | 2 | 1763.0 ± 7.0 | 6.0 ± 2.0 | **7.0 ± 2.0** |", report)

    def test_cumulative_reward_excludes_runs_missing_a_previous_phase(self):
        evaluation, _ = reset_paper_evaluation(
            0.99, True, False, 0.1, 0.0, 0, 2, models=["tabular"],
            cumulative_reward=True,
        )
        evaluation["results"][1] = [1.0]
        evaluation["results"][2] = [4.0, 8.0]
        report = _paper_results_report(evaluation)
        self.assertIn("| 2 | 1 | 2513.0 ± — | 5.0 ± — |", report)
        self.assertIn("a run is included only when all preceding phases are available", report)

    def test_large_reward_entries_share_a_thousands_multiplier_in_the_heading(self):
        evaluation, _ = reset_paper_evaluation(
            0.99, True, False, 0.1, 0.0, 0, 2, models=["tabular", "pooled"],
            ocean_swim={"size": 10}, cumulative_reward=False,
        )
        evaluation["results"][1] = [35084.1, 35284.1]
        evaluation["pooled_results"][1] = [10000.0, 10000.0]
        evaluation["results"][2] = [-12000.0, -12000.0]
        evaluation["pooled_results"][2] = [9999.0, 9999.0]
        report = _paper_results_report(evaluation)
        self.assertIn("(mean ± standard error; **×1,000**):", report)
        self.assertIn("| 1 | 2 | **35.2 ± 0.1** | 10.0 ± 0.0 |", report)
        self.assertIn("| 2 | 2 | -12.0 ± 0.0 | **10.0 ± 0.0** |", report)
        self.assertEqual(evaluation["results"][1], [35084.1, 35284.1])

    def test_reward_scaling_threshold_and_standard_errors(self):
        evaluation, _ = reset_paper_evaluation(
            0.99, True, False, 0.1, 0.0, 0, 2, models=["tabular"],
            ocean_swim={"size": 10}, cumulative_reward=False,
        )
        evaluation["results"][1] = [9999.9]
        self.assertNotIn("×1,000", _paper_results_report(evaluation))
        evaluation["results"][1] = [10000.0]
        self.assertIn("(mean ± standard error; **×1,000**):", _paper_results_report(evaluation))
        evaluation["results"][1] = [-20000.0, 20000.0]
        report = _paper_results_report(evaluation)
        self.assertIn("(mean ± standard error; **×1,000**):", report)
        self.assertIn("| 1 | 2 | 0.0 ± 20.0 |", report)

    def test_scaling_applies_to_cumulative_values_and_published_reference(self):
        evaluation, _ = reset_paper_evaluation(
            0.99, True, False, 0.1, 0.0, 0, 1, models=["tabular"],
            cumulative_reward=True,
        )
        evaluation["results"][1] = [6000.0]
        evaluation["results"][2] = [5000.0]
        report = _paper_results_report(evaluation)
        self.assertIn("(mean ± standard error; **×1,000**):", report)
        self.assertIn("| 1 | 1 | 0.8 ± 0.0 | 6.0 ± — |", report)
        self.assertIn("| 2 | 1 | 2.5 ± — | 11.0 ± — |", report)

    def test_cumulative_display_does_not_restart_an_evaluation(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        evaluation, _ = reset_paper_evaluation(
            *parameters, models=["tabular"], cumulative_reward=False,
        )
        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1, 2)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 2), \
                patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", return_value={"reward": 1.0}):
            stream = run_paper_evaluation(
                *parameters, evaluation, models=["tabular"], cumulative_reward=False,
            )
            paused, _ = next(stream)
            session = paused["session"]
            set_paper_cumulative(True, paused)
            resumed, report = next(stream)
            self.assertIs(resumed, paused)
            self.assertIs(resumed["session"], session)
            self.assertIn("cumulative reward earned", report)
            stream.close()
            resumed, _ = next(run_paper_evaluation(
                *parameters, paused, models=["tabular"], cumulative_reward=True,
            ))
            self.assertIs(resumed, paused)
            self.assertIs(resumed["session"], session)

    def test_cpu_time_accumulates_per_model_across_phases_runs_and_resume(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 2)
        models = ["boss_tabular", "double_q"]
        cpu_clock = 0.0

        def create_session(*args, **kwargs):
            nonlocal cpu_clock
            session = init_session(*args, **kwargs)
            cpu_clock += 1.0 if session["algorithm"] == "psrl" else 2.0
            return session

        def step(session):
            nonlocal cpu_clock
            cpu_clock += 3.0 if session["algorithm"] == "psrl" else 7.0
            return {"reward": 1.0}

        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1, 2)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 3), \
                patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 1), \
                patch("evaluation.paper_evaluation.thread_time", side_effect=lambda: cpu_clock), \
                patch("evaluation.paper_evaluation.init_session", side_effect=create_session) as create, \
                patch("evaluation.paper_evaluation._advance_training_step", side_effect=step):
            evaluation, _ = reset_paper_evaluation(*parameters, models=models)
            stream = run_paper_evaluation(*parameters, evaluation, models=models)
            paused, _ = next(stream)
            stream.close()
            self.assertEqual(paused["cpu_times"], {"boss_tabular": 4.0, "double_q": 9.0})
            _, paused_report = stop_paper_evaluation(paused)
            self.assertIn("| Average CPU time (s/run) | | — | 4.0 | 9.0 |", paused_report)
            cpu_clock += 1000.0
            completed, report = list(run_paper_evaluation(
                *parameters, paused, models=models,
            ))[-1]
            self.assertIs(completed, paused)
            self.assertEqual(create.call_count, 4)
            self.assertEqual(completed["cpu_times"], {"boss_tabular": 38.0, "double_q": 88.0})
            rows = [line for line in report.splitlines() if line.startswith("|")]
            self.assertEqual(rows[-1], "| Average CPU time (s/run) | | — | 19.0 | 44.0 |")
            self.assertEqual(len({len(row.split("|")) for row in rows}), 1)
            reset, _ = reset_paper_evaluation(*parameters, models=models)
            self.assertEqual(reset["cpu_times"], {"boss_tabular": 0.0, "double_q": 0.0})

    def test_cpu_time_stays_unavailable_when_resuming_an_untimed_evaluation(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 2), \
                patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", return_value={"reward": 0.0}):
            evaluation, _ = reset_paper_evaluation(*parameters, models=["tabular"])
            stream = run_paper_evaluation(*parameters, evaluation, models=["tabular"])
            paused, _ = next(stream)
            stream.close()
            del paused["cpu_times"]
            completed, report = list(run_paper_evaluation(
                *parameters, paused, models=["tabular"],
            ))[-1]
        self.assertIs(completed, paused)
        self.assertEqual(completed["cpu_times"], {"tabular": None})
        self.assertIn("| Average CPU time (s/run) | | — | — |", report)

    def test_progress_only_reports_run_phase_steps_and_status(self):
        parameters = (0.95, True, False, 0.2, 0.0, 12, 2)
        options = {
            "transition_concentration": 0.5, "proper_reward_prior": True,
            "reward_prior_kappa": 0.03, "stochastic_reward": True, "models": ["tabular"],
        }
        evaluation, ready = reset_paper_evaluation(*parameters, **options)
        self.assertEqual(
            ready.split("\n\n", 1)[0],
            "Progress: Ready: Run 1 of 2, phase 1: 0/20,000 steps",
        )
        evaluation["phase_steps"] = 7
        _, paused = stop_paper_evaluation(evaluation)
        self.assertEqual(
            paused.split("\n\n", 1)[0],
            "Progress: Paused at run 1 of 2, phase 1, 7/20,000 steps",
        )
        with patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 3), \
                patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", return_value={"reward": 42.0}):
            stream = run_paper_evaluation(*parameters, evaluation, **options)
            _, running = next(stream)
            stream.close()
        self.assertEqual(
            running.split("\n\n", 1)[0], "Progress: Run 1 of 2, phase 1: 1/3 steps",
        )
        for report in (ready, paused, running):
            self.assertNotIn("Settings:", report)
            self.assertIn("| Custom |", report)
            self.assertIn("σ₀=0.2", report)
            self.assertIn("κ₀=0.03", report)
            self.assertIn("tabular α=0.5", report)

    def test_custom_row_formats_numeric_overrides_to_three_significant_figures(self):
        _, report = reset_paper_evaluation(
            0.987654, False, False, 0.123456, 0.0, 0, 1,
            transition_concentration=12345.6, alpha_shared=1.23456,
            proper_reward_prior=True, reward_prior_kappa=0.000123456,
            models=["tabular", "pooled"],
        )
        row = next(line for line in report.splitlines() if line.startswith("| Custom |"))
        for setting in (
            "γ=0.988", "σ₀=0.123", "κ₀=0.000123",
            "tabular α=1.23e+04", "shared α=1.23",
            "neighbour-only successors=off",
        ):
            self.assertIn(setting, row)
        self.assertNotIn("0.987654", row)
        self.assertNotIn("0.123456", row)

    def test_custom_row_is_empty_for_training_defaults_in_each_environment(self):
        for gamma, scale, big_maze, river_swim in (
            (0.99, 0.1, False, None),
            (0.995, 0.005, True, None),
            (0.99, 0.1, False, {
                "n_states": 20, "p_right": 0.35, "reward_left": 0.005,
                "reward_right": 1.0, "episodic": False, "neighbors_only": False,
            }),
        ):
            with self.subTest(big_maze=big_maze, river_swim=river_swim):
                _, report = reset_paper_evaluation(
                    gamma, True, False, scale, 0.0, 0, 16,
                    proper_reward_prior=True, stochastic_reward=True,
                    big_maze=big_maze, river_swim=river_swim, models=PAPER_MODELS,
                )
                rows = [line for line in report.splitlines() if line.startswith("|")]
                self.assertEqual(rows[3], "| Custom | | " + " | ".join(["—"] * len(PAPER_MODELS)) + " |")
                self.assertEqual(len({len(row.split("|")) for row in rows}), 1)

    def test_custom_row_filters_overrides_by_method_and_posterior(self):
        _, report = reset_paper_evaluation(
            0.95, False, True, 0.2, 0.1, 12, 16,
            transition_concentration=2.0, alpha_shared=3.0, alpha_specific=4.0,
            proper_reward_prior=False, reward_prior_kappa=0.4,
            stochastic_reward=False, models=PAPER_MODELS,
        )
        rows = [line for line in report.splitlines() if line.startswith("|")]
        headers = [cell.strip() for cell in rows[0].strip("|").split("|")]
        custom = dict(zip(
            headers, (cell.strip() for cell in rows[3].strip("|").split("|")), strict=True,
        ))
        self.assertEqual(custom["Strens 2000 published"], "—")
        for label in headers[3:]:
            self.assertIn("γ=0.95", custom[label])
            self.assertIn("timeout=12", custom[label])
            self.assertIn("wall states=on", custom[label])
            self.assertIn("stochastic rewards=off", custom[label])
            self.assertNotIn("κ₀", custom[label])
        tabular = custom["PSRL [Tabular]"]
        pooled = custom["PSRL [Pooled]"]
        self.assertIn("reward prior=legacy", tabular)
        self.assertIn("σ₀=0.2", tabular)
        self.assertIn("P(reward=0)=0.1", tabular)
        self.assertIn("tabular α=2", tabular)
        self.assertNotIn("shared α", tabular)
        self.assertIn("shared α=3", pooled)
        self.assertIn("local α=4", pooled)
        self.assertNotIn("tabular α", pooled)
        self.assertEqual(tabular, custom["BOSS [Tabular]"])
        self.assertEqual(pooled, custom["BOSS [Pooled]"])
        for label in headers[7:]:
            self.assertNotIn("reward prior", custom[label])
            self.assertNotIn("σ₀", custom[label])
            self.assertNotIn("α", custom[label])
        self.assertIn("neighbour-only successors=off", custom["R-Max"])
        self.assertNotIn("successors", custom["Double Q-learning"])
        self.assertEqual(len({len(row.split("|")) for row in rows}), 1)

    def test_custom_row_uses_effective_riverswim_settings(self):
        for episodic, timeout in ((True, 12), (False, 99)):
            with self.subTest(episodic=episodic):
                _, report = reset_paper_evaluation(
                    0.99, True, True, 0.1, 0.0, timeout, 16,
                    proper_reward_prior=True, reward_prior_kappa=0.02,
                    big_maze=True, stochastic_reward=True,
                    river_swim={
                        "n_states": 6, "p_right": 0.5, "reward_left": 0.02,
                        "reward_right": 2.0, "episodic": episodic, "neighbors_only": True,
                    },
                    models=["tabular", "rmax", "double_q"],
                )
                row = next(line for line in report.splitlines() if line.startswith("| Custom |"))
                tabular, rmax, double_q = (cell.strip() for cell in row.split("|")[3:-1])
                for cell in (tabular, rmax, double_q):
                    for setting in ("states=6", "p_right=0.5", "left reward=0.02", "right reward=2"):
                        self.assertIn(setting, cell)
                    self.assertNotIn("γ=", cell)
                    self.assertNotIn("wall states", cell)
                    self.assertNotIn("stochastic rewards", cell)
                    self.assertEqual("task=episodic" in cell, episodic)
                    self.assertEqual("timeout=12" in cell, episodic)
                    if not episodic:
                        self.assertNotIn("timeout", cell)
                self.assertIn("κ₀=0.02", tabular)
                self.assertNotIn("σ₀", tabular)
                self.assertIn("neighbour-only successors=on", rmax)
                self.assertNotIn("successors", double_q)
                self.assertNotIn("κ₀", double_q)

    def test_nested_selectors_gate_children_and_use_method_defaults(self):
        from ui import layout

        values = {name: control.value for name, control in layout.paper_controls.items()}
        evaluation, _ = layout._reset_paper_evaluation(
            *(values[name] for name in layout.paper_controls)
        )
        self.assertEqual(
            evaluation["config"]["models"], ("tabular", "boss_tabular", "rmax", "double_q"),
        )
        values.update(
            psrl_enabled=True, psrl_models=["pooled"],
            boss_enabled=True, boss_models=["boss_tabular", "boss_pooled"],
            ucbvi_enabled=True, ucbvi_models=["ucbvi_theory", "ucbvi_greedy"],
            rmax_enabled=False, model_free=[],
        )

        def reset():
            return layout._reset_paper_evaluation(
                *(values[name] for name in layout.paper_controls)
            )[0]

        config = reset()["config"]
        self.assertEqual(config["models"], (
            "pooled", "boss_tabular", "boss_pooled", "ucbvi_theory", "ucbvi_greedy",
        ))
        self.assertEqual(config["posterior_samples"], 1)
        self.assertEqual(config["resampling_strategy"], RESAMPLING_FIXED_INTERVAL)
        self.assertEqual(config["boss_posterior_samples"], 0)
        self.assertEqual(config["boss_resampling_strategy"], RESAMPLING_BOSS_ORIGINAL)
        self.assertEqual(config["boss_resampling_threshold"], 0)
        values.update(psrl_enabled=False, ucbvi_enabled=False)
        self.assertEqual(reset()["config"]["models"], ("boss_tabular", "boss_pooled"))
        for parent, children in (
            (layout.paper_psrl_checkbox, layout.paper_psrl_options),
            (layout.paper_boss_checkbox, layout.paper_boss_options),
            (layout.paper_ucbvi_checkbox, layout.paper_ucbvi_models_group),
        ):
            event = next(
                event for event in layout.demo.fns.values()
                if event.inputs == [parent] and event.outputs == [children]
            )
            self.assertFalse(event.fn(False)["visible"])
            self.assertNotIn("value", event.fn(False))
            self.assertTrue(event.fn(True)["visible"])
        values["boss_enabled"] = False
        with self.assertRaisesRegex(ValueError, "at least one"):
            reset()

    def test_psrl_boss_and_both_ucbvi_variants_run_as_distinct_paired_columns(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        models = ["tabular", "pooled", "boss_tabular", "boss_pooled",
                  "ucbvi_theory", "ucbvi_greedy"]
        options = {
            "models": models, "boss_posterior_samples": 3, "boss_resampling_threshold": 4,
        }
        evaluation, _ = reset_paper_evaluation(*parameters, **options)
        sessions = {}

        def step(session):
            key = (
                session["algorithm"], session["posterior_model"],
                session["posterior_samples"], session["ucbvi_bonus_scale"],
            )
            sessions[key] = session
            return {"reward": float(session["posterior_samples"])}

        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 2), \
                patch("evaluation.paper_evaluation._advance_training_step", side_effect=step), \
                patch("evaluation.paper_evaluation.init_session", wraps=init_session) as create:
            completed, report = list(run_paper_evaluation(
                *parameters, evaluation, **options,
            ))[-1]

        self.assertEqual(len(sessions), 6)
        self.assertEqual({call.kwargs["seed"] for call in create.call_args_list}, {7})
        for session in sessions.values():
            if session["algorithm"] == "psrl":
                boss = session["posterior_samples"] == 3
                self.assertEqual(
                    session["resampling_strategy"],
                    RESAMPLING_BOSS_ORIGINAL if boss else RESAMPLING_FIXED_INTERVAL,
                )
                if boss:
                    self.assertEqual(session["resampling_threshold"], 4)
        self.assertEqual(completed["results"][1], [2.0])
        self.assertEqual(completed["pooled_results"][1], [2.0])
        self.assertEqual(completed["boss_tabular_results"][1], [6.0])
        self.assertEqual(completed["boss_pooled_results"][1], [6.0])
        rows = [line for line in report.splitlines() if line.startswith("|")]
        self.assertIn("PSRL [Pooled] | BOSS [Tabular] | BOSS [Pooled]", rows[0])
        self.assertIn("UCBVI [Theory: bonus=1] | UCBVI [Greedy limit: bonus=1e-6]", rows[0])
        self.assertIn(
            "Strens, 2000 | N/A, 2026 | Asmuth et al., 2009 | N/A, 2026",
            rows[2],
        )
        self.assertIn("Azar et al., 2017 | Azar et al., 2017", rows[2])
        self.assertEqual(len({len(row.split("|")) for row in rows}), 1)

    def test_boss_evaluation_resumes_and_restarts_when_boss_parameters_change(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        options = {"models": ["boss_pooled"], "boss_posterior_samples": 3}
        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 3), \
                patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", return_value={"reward": 1.0}):
            evaluation, _ = reset_paper_evaluation(*parameters, **options)
            stream = run_paper_evaluation(*parameters, evaluation, **options)
            paused, _ = next(stream)
            stream.close()
            session = paused["boss_pooled_session"]
            stream = run_paper_evaluation(*parameters, paused, **options)
            resumed, _ = next(stream)
            stream.close()
            self.assertIs(resumed, paused)
            self.assertIs(resumed["boss_pooled_session"], session)
            self.assertEqual(resumed["phase_steps"], 2)
            stream = run_paper_evaluation(
                *parameters, resumed, models=["boss_pooled"], boss_posterior_samples=4,
            )
            restarted, _ = next(stream)
            stream.close()
            self.assertIsNot(restarted, resumed)
            self.assertEqual(restarted["phase_steps"], 1)
            self.assertEqual(restarted["boss_pooled_session"]["posterior_samples"], 4)

    def test_comparing_boss_preserves_real_psrl_runs(self):
        parameters = (0.9, True, False, 0.1, 0.0, 0, 1)
        options = {
            "river_swim": {"n_states": 4}, "boss_posterior_samples": 2,
            "boss_resampling_threshold": 3,
        }
        created = []

        def create_session(*args, **kwargs):
            session = init_session(*args, **kwargs)
            created.append(session)
            return session

        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.RIVERSWIM_PHASE_STEPS", 12), \
                patch("evaluation.paper_evaluation.init_session", side_effect=create_session):
            baseline, _ = list(run_paper_evaluation(
                *parameters, None, models=["tabular", "pooled"], **options,
            ))[-1]
            compared, _ = list(run_paper_evaluation(
                *parameters, None,
                models=["tabular", "pooled", "boss_tabular", "boss_pooled"],
                **options,
            ))[-1]
        self.assertEqual(compared["results"], baseline["results"])
        self.assertEqual(compared["pooled_results"], baseline["pooled_results"])
        self.assertEqual(len(created), 6)
        for session in created:
            self.assertEqual(session["total_steps"], 12)
            self.assertEqual(
                int(session["agent"].r_counts.sum())
                + session.get("boss_ignored_observations", 0),
                12,
            )
            self.assertEqual(
                session["hypothesis_q_table"].shape,
                (4, 2 * session["posterior_samples"]),
            )

    def test_paper_evaluation_uses_and_names_boss_settings(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        options = {
            "models": ["tabular"],
            "posterior_samples": 2,
            "resampling_strategy": RESAMPLING_BOSS_ORIGINAL,
            "resampling_threshold": 3,
        }
        evaluation, ready = reset_paper_evaluation(*parameters, **options)
        self.assertIn("| BOSS [Tabular] |", ready)
        seen = {}

        def fake_step(session):
            seen.update(
                posterior_samples=session["posterior_samples"],
                resampling_strategy=session["resampling_strategy"],
                resampling_threshold=session["resampling_threshold"],
            )
            return {"reward": 1.0}

        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", new=fake_step):
            completed, report = list(run_paper_evaluation(
                *parameters, evaluation, **options,
            ))[-1]

        self.assertEqual(seen, {
            "posterior_samples": 2,
            "resampling_strategy": RESAMPLING_BOSS_ORIGINAL,
            "resampling_threshold": 3,
        })
        self.assertIn("| BOSS [Tabular] |", report)
        self.assertEqual(completed["config"]["resampling_threshold"], 3)

    def test_model_free_agents_run_in_evaluation(self):
        models = ["qlearning", "double_q", "delayed_q", "rmax"]
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        evaluation, _ = reset_paper_evaluation(*parameters, models=models)
        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 200), \
                patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 1000):
            _, report = list(run_paper_evaluation(
                *parameters, evaluation, models=models,
            ))[-1]
        for label in ("Q-learning", "Double Q-learning", "Delayed Q-learning", "R-Max"):
            self.assertIn(f"| {label} |", report)

    def test_model_selection_includes_ucbvi_and_skips_unselected(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        evaluation, _ = reset_paper_evaluation(*parameters, models=["ucbvi_theory", "tabular"])
        self.assertEqual(evaluation["config"]["models"], ("tabular", "ucbvi_theory"))
        seen = []

        def fake_step(session):
            seen.append(session["algorithm"] + "/" + str(session["ucbvi_bonus_scale"]))
            return {"reward": 1.0}

        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 3), \
                patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 100), \
                patch("evaluation.paper_evaluation._advance_training_step", new=fake_step):
            _, report = list(run_paper_evaluation(
                *parameters, evaluation, models=["ucbvi_theory", "tabular"],
            ))[-1]
        self.assertEqual(set(seen), {"psrl/1.0", "ucbvi/1.0"})
        self.assertIn("UCBVI [Theory: bonus=1]", report)
        self.assertNotIn("PSRL [Pooled] |", report)
        with self.assertRaises(ValueError):
            reset_paper_evaluation(*parameters, models=[])
    def test_phase_length_progress_and_both_model_step_counts(self):
        for big_maze, phase_length in ((False, 20_000), (True, 60_000)):
            with self.subTest(big_maze=big_maze):
                parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
                evaluation, ready = reset_paper_evaluation(*parameters, big_maze=big_maze)
                self.assertIn(f"{phase_length:,}-step phase", ready)
                evaluation["phase_steps"] = 1234
                _, paused = stop_paper_evaluation(evaluation)
                self.assertIn(f"1,234/{phase_length:,} steps", paused)
                evaluation["phase_steps"] = 0
                counts = {"tabular": 0, "pooled": 0}

                def fake_step(session):
                    model = session["posterior_model"]
                    counts[model] += 1
                    return {"reward": 1.0 if model == "tabular" else 2.0}

                with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                        patch("evaluation.paper_evaluation._advance_training_step", new=fake_step):
                    stream = run_paper_evaluation(*parameters, evaluation, big_maze=big_maze)
                    _, progress = next(stream)
                    self.assertIn(f"5,000/{phase_length:,} steps", progress)
                    completed, report = list(stream)[-1]

                self.assertEqual(counts, {"tabular": phase_length, "pooled": phase_length})
                self.assertEqual(completed["results"][1], [float(phase_length)])
                self.assertEqual(completed["pooled_results"][1], [float(phase_length * 2)])
                self.assertIn(f"{phase_length:,}-step phase", report)

    def test_previous_big_maze_evaluation_restarts_for_new_phase_length(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        previous, _ = reset_paper_evaluation(*parameters, big_maze=True)
        del previous["config"]["phase_length"]
        previous["results"][1].append(99.0)
        with patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", return_value={"reward": 0.0}):
            stream = run_paper_evaluation(*parameters, previous, big_maze=True)
            restarted, progress = next(stream)
            stream.close()
        self.assertIsNot(restarted, previous)
        self.assertEqual(restarted["results"][1], [])
        self.assertIn("1/60,000 steps", progress)

    def test_previous_standard_evaluation_can_resume(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        previous, _ = reset_paper_evaluation(*parameters)
        del previous["config"]["phase_length"]
        previous["results"][1].append(99.0)
        with patch("evaluation.paper_evaluation.PAPER_PROGRESS_INTERVAL", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", return_value={"reward": 0.0}):
            stream = run_paper_evaluation(*parameters, previous)
            resumed, progress = next(stream)
            stream.close()
        self.assertIs(resumed, previous)
        self.assertEqual(resumed["results"][1], [99.0])
        self.assertIn("1/20,000 steps", progress)

    def test_paper_evaluation_reports_tabular_and_pooled_columns(self):
        evaluation, _ = reset_paper_evaluation(
            0.99,
            True,
            False,
            0.1,
            0.0,
            0,
            1,
        )

        def fake_step(session):
            return {
                "reward": 1.0 if session["posterior_model"] == "tabular" else 2.0
            }

        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", side_effect=fake_step):
            updates = list(
                run_paper_evaluation(
                    0.99,
                    True,
                    False,
                    0.1,
                    0.0,
                    0,
                    1,
                    evaluation,
                )
            )

        completed_evaluation, report = updates[-1]
        self.assertEqual(completed_evaluation["results"][1], [1.0])
        self.assertEqual(completed_evaluation["pooled_results"][1], [2.0])
        self.assertIn("| PSRL [Tabular] | PSRL [Pooled] |", report)
        self.assertIn("| Author, year | | Strens, 2000 | Strens, 2000 | N/A, 2026 |", report)
        self.assertIn("| Phase | Runs | Strens 2000 published |", report)
        self.assertIn("| 1 | 1 | 750.0 ± 6.0 | 1.0 ± — | **2.0 ± —** |", report)

    def test_paper_evaluation_applies_and_tracks_concentrations(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        evaluation, _ = reset_paper_evaluation(*parameters)
        seen = {}

        def fake_step(session):
            agent = session["agent"]
            if session["posterior_model"] == "tabular":
                seen["tabular"] = agent.transition_concentration
            else:
                seen["pooled"] = (agent.alpha_shared, agent.alpha_specific)
            return {"reward": 0.0}

        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", side_effect=fake_step):
            updates = list(
                run_paper_evaluation(*parameters, evaluation, 0.5, 0.6, 0.7)
            )

        completed, report = updates[-1]
        self.assertEqual(seen, {"tabular": 0.5, "pooled": (0.6, 0.7)})
        self.assertEqual(completed["config"]["alpha_specific"], 0.7)
        self.assertIn("tabular α=0.5", report)
        self.assertIn("shared α=0.6<br>local α=0.7", report)

    def test_paper_evaluation_uses_proper_prior_in_both_models(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        evaluation, _ = reset_paper_evaluation(*parameters)
        seen = {}

        def fake_step(session):
            agent = session["agent"]
            seen[session["posterior_model"]] = (
                agent.proper_reward_prior, agent.reward_prior_kappa
            )
            return {"reward": 0.0}

        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", side_effect=fake_step):
            updates = list(
                run_paper_evaluation(
                    *parameters, evaluation, proper_reward_prior=True,
                    reward_prior_kappa=0.02,
                )
            )

        completed, report = updates[-1]
        self.assertEqual(seen, {
            "tabular": (True, 0.02), "pooled": (True, 0.02)
        })
        self.assertTrue(completed["config"]["proper_reward_prior"])
        self.assertIn("κ₀=0.02", report)

    def test_big_maze_is_recorded_and_propagated_to_paired_runs(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        evaluation, _ = reset_paper_evaluation(*parameters)
        seen = {}

        def fake_step(session):
            seen[session["posterior_model"]] = session["env"].big_maze
            return {"reward": 0.0}

        with patch("evaluation.paper_evaluation.PAPER_PHASES", (1,)), \
                patch("evaluation.paper_evaluation.PAPER_PHASE_STEPS", 1), \
                patch("evaluation.paper_evaluation._advance_training_step", side_effect=fake_step):
            completed, report = list(run_paper_evaluation(
                *parameters, evaluation, big_maze=True,
            ))[-1]

        self.assertEqual(seen, {"tabular": True, "pooled": True})
        self.assertTrue(completed["config"]["big_maze"])
        self.assertIn("Big Maze:", report)
        self.assertNotIn("Strens 2000 published", report)
        self.assertIn("| Phase | Runs | PSRL [Tabular] | PSRL [Pooled] |", report)
        self.assertIn("| 1 | 1 | 0.0 ± — | 0.0 ± — |", report)
        self.assertNotIn("750.0 ± 6.0", report)
        self.assertNotIn("Reference results", report)

    def test_big_maze_report_omits_reference_at_all_progress_stages(self):
        parameters = (0.995, True, False, 0.005, 0.0, 0, 4)
        evaluation, ready = reset_paper_evaluation(*parameters, big_maze=True)
        evaluation["cumulative_reward"] = False
        evaluation["results"][2] = [1.0, 3.0]
        evaluation["pooled_results"][2] = [2.0, 4.0]
        for report in (ready, _paper_results_report(evaluation, "Paused")):
            rows = [line for line in report.splitlines() if line.startswith("|")]
            self.assertEqual(len(rows), 13)
            self.assertTrue(all(len(row.split("|")) == 6 for row in rows))
            self.assertNotIn("Strens 2000 published", report)
        self.assertIn("| 2 | 2 | 2.0 ± 1.0 | **3.0 ± 1.0** |", _paper_results_report(evaluation))


if __name__ == "__main__":
    unittest.main()
