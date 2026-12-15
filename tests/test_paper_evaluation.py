import unittest
from unittest.mock import patch

from paper_evaluation import (
    _paper_results_report, reset_paper_evaluation, run_paper_evaluation, stop_paper_evaluation,
)


class PaperEvaluationTests(unittest.TestCase):
    def test_model_free_agents_run_in_evaluation(self):
        models = ["qlearning", "double_q", "delayed_q", "rmax"]
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        evaluation, _ = reset_paper_evaluation(*parameters, models=models)
        with patch("paper_evaluation.PAPER_PHASES", (1,)), \
                patch("paper_evaluation.PAPER_PHASE_STEPS", 200), \
                patch("paper_evaluation.PAPER_PROGRESS_INTERVAL", 1000):
            _, report = list(run_paper_evaluation(
                *parameters, evaluation, models=models,
            ))[-1]
        for label in ("Q-learning", "Double Q-learning", "Delayed Q-learning", "R-Max"):
            self.assertIn(f"{label} |", report)

    def test_model_selection_includes_ucbvi_and_skips_unselected(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        evaluation, _ = reset_paper_evaluation(*parameters, models=["ucbvi_theory", "tabular"])
        self.assertEqual(evaluation["config"]["models"], ("tabular", "ucbvi_theory"))
        seen = []

        def fake_step(session):
            seen.append(session["algorithm"] + "/" + str(session["ucbvi_bonus_scale"]))
            return {"reward": 1.0}

        with patch("paper_evaluation.PAPER_PHASES", (1,)), \
                patch("paper_evaluation.PAPER_PHASE_STEPS", 3), \
                patch("paper_evaluation.PAPER_PROGRESS_INTERVAL", 100), \
                patch("paper_evaluation._advance_training_step", new=fake_step):
            _, report = list(run_paper_evaluation(
                *parameters, evaluation, models=["ucbvi_theory", "tabular"],
            ))[-1]
        self.assertEqual(set(seen), {"psrl/1.0", "ucbvi/1.0"})
        self.assertIn("UCBVI-BF theory", report)
        self.assertNotIn("Pooled PSRL |", report)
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

                with patch("paper_evaluation.PAPER_PHASES", (1,)), \
                        patch("paper_evaluation._advance_training_step", new=fake_step):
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
        with patch("paper_evaluation.PAPER_PROGRESS_INTERVAL", 1), \
                patch("paper_evaluation._advance_training_step", return_value={"reward": 0.0}):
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
        with patch("paper_evaluation.PAPER_PROGRESS_INTERVAL", 1), \
                patch("paper_evaluation._advance_training_step", return_value={"reward": 0.0}):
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

        with patch("paper_evaluation.PAPER_PHASES", (1,)), \
                patch("paper_evaluation.PAPER_PHASE_STEPS", 1), \
                patch("paper_evaluation._advance_training_step", side_effect=fake_step):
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
        self.assertIn("| Tabular PSRL (2000) | Pooled PSRL (2026) |", report)
        self.assertIn("| Phase | Runs | Strens 2000 published |", report)
        self.assertIn("| 1 | 1 | 750 ± 6 | 1.0 ± — | **2.0 ± —** |", report)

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

        with patch("paper_evaluation.PAPER_PHASES", (1,)), \
                patch("paper_evaluation.PAPER_PHASE_STEPS", 1), \
                patch("paper_evaluation._advance_training_step", side_effect=fake_step):
            updates = list(
                run_paper_evaluation(*parameters, evaluation, 0.5, 0.6, 0.7)
            )

        completed, report = updates[-1]
        self.assertEqual(seen, {"tabular": 0.5, "pooled": (0.6, 0.7)})
        self.assertEqual(completed["config"]["alpha_specific"], 0.7)
        self.assertIn("tabular α=0.5, pooled shared α=0.6, pooled local α=0.7", report)
        self.assertIn("settings differ from the paper defaults", report)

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

        with patch("paper_evaluation.PAPER_PHASES", (1,)), \
                patch("paper_evaluation.PAPER_PHASE_STEPS", 1), \
                patch("paper_evaluation._advance_training_step", side_effect=fake_step):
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
        self.assertIn("reward model=proper, κ₀=0.02", report)
        self.assertIn("settings differ from the paper defaults", report)

    def test_big_maze_is_recorded_and_propagated_to_paired_runs(self):
        parameters = (0.99, True, False, 0.1, 0.0, 0, 1)
        evaluation, _ = reset_paper_evaluation(*parameters)
        seen = {}

        def fake_step(session):
            seen[session["posterior_model"]] = session["env"].big_maze
            return {"reward": 0.0}

        with patch("paper_evaluation.PAPER_PHASES", (1,)), \
                patch("paper_evaluation.PAPER_PHASE_STEPS", 1), \
                patch("paper_evaluation._advance_training_step", side_effect=fake_step):
            completed, report = list(run_paper_evaluation(
                *parameters, evaluation, big_maze=True,
            ))[-1]

        self.assertEqual(seen, {"tabular": True, "pooled": True})
        self.assertTrue(completed["config"]["big_maze"])
        self.assertIn("maze=big", report)
        self.assertIn("settings differ from the paper defaults", report)
        self.assertNotIn("Strens 2000 published", report)
        self.assertIn("| Phase | Runs | Tabular PSRL (2000) | Pooled PSRL (2026) |", report)
        self.assertIn("| 1 | 1 | 0.0 ± — | 0.0 ± — |", report)
        self.assertNotIn("750 ± 6", report)
        self.assertNotIn("Reference results", report)

    def test_big_maze_report_omits_reference_at_all_progress_stages(self):
        parameters = (0.995, True, False, 0.005, 0.0, 0, 4)
        evaluation, ready = reset_paper_evaluation(*parameters, big_maze=True)
        evaluation["results"][2] = [1.0, 3.0]
        evaluation["pooled_results"][2] = [2.0, 4.0]
        for report in (ready, _paper_results_report(evaluation, "Paused")):
            rows = [line for line in report.splitlines() if line.startswith("|")]
            self.assertEqual(len(rows), 10)
            self.assertTrue(all(len(row.split("|")) == 6 for row in rows))
            self.assertNotIn("Strens 2000 published", report)
        self.assertIn("| 2 | 2 | 2.0 ± 1.0 | **3.0 ± 1.0** |", _paper_results_report(evaluation))


if __name__ == "__main__":
    unittest.main()
