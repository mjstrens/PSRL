import unittest
from unittest.mock import patch

import numpy as np

from training.loop import _advance_training_step, _noisy_greedy_action, plan_hypothesis
from training.session import (
    ENVIRONMENT_RIVERSWIM,
    RESAMPLING_BOSS_ORIGINAL,
    RESAMPLING_COUNT_THRESHOLD,
    RESAMPLING_FIXED_INTERVAL,
    init_session,
    posterior_sampling_variant_name,
)


class BossVariantTests(unittest.TestCase):
    def test_training_method_selector_applies_defaults(self):
        from ui import layout

        event = next(
            event for event in layout.demo.fns.values()
            if event.inputs == [layout.posterior_method_dropdown]
            and event.fn == layout._select_posterior_method
        )
        self.assertEqual(event.outputs, [
            layout.posterior_samples_input,
            layout.resampling_strategy_dropdown,
            layout.resampling_threshold_input,
        ])
        self.assertFalse(layout.posterior_samples_input.visible)
        for method, k, resampling, visible in (
            ("BOSS", 0, RESAMPLING_BOSS_ORIGINAL, True),
            ("Thompson", 1, RESAMPLING_FIXED_INTERVAL, False),
        ):
            sample_update, strategy_update, threshold_update = event.fn(method)
            self.assertEqual(sample_update["value"], k)
            self.assertEqual(sample_update["visible"], visible)
            self.assertEqual(strategy_update["value"], resampling)
            self.assertEqual(threshold_update["visible"], visible)
            self.assertEqual(threshold_update["value"], 0 if visible else 10)

    def test_auto_counts_scale_with_problem_only_for_count_and_freeze(self):
        def counts(strategy, n_states=20):
            session = init_session(
                environment=ENVIRONMENT_RIVERSWIM,
                river_swim={"n_states": n_states},
                posterior_samples=0,
                resampling_strategy=strategy,
                resampling_threshold=0,
            )
            return session["posterior_samples"], session["resampling_threshold"]

        self.assertEqual(counts(RESAMPLING_BOSS_ORIGINAL), (20, 24))
        self.assertEqual(counts(RESAMPLING_BOSS_ORIGINAL, 6), (10, 10))
        self.assertEqual(counts(RESAMPLING_COUNT_THRESHOLD), (5, 10))
        self.assertEqual(counts(RESAMPLING_FIXED_INTERVAL), (5, 10))

    def test_advanced_resampling_override_preserves_method_defaults(self):
        from ui import layout

        for method in ("Thompson", "BOSS"):
            for strategy in (
                RESAMPLING_BOSS_ORIGINAL,
                RESAMPLING_COUNT_THRESHOLD,
                RESAMPLING_FIXED_INTERVAL,
            ):
                with self.subTest(method=method, strategy=strategy):
                    samples, resampling, threshold, selector = (
                        layout._posterior_controls_visibility("psrl", method, strategy)
                    )
                    self.assertEqual(samples["visible"], method == "BOSS")
                    self.assertTrue(resampling["visible"])
                    self.assertEqual(
                        threshold["visible"], strategy != RESAMPLING_FIXED_INTERVAL
                    )
                    self.assertTrue(selector["visible"])
                    self.assertTrue(all(
                        "value" not in update
                        for update in (samples, resampling, threshold, selector)
                    ))
        self.assertTrue(all(
            not update["visible"]
            for update in layout._posterior_controls_visibility(
                "ucbvi", "BOSS", RESAMPLING_COUNT_THRESHOLD
            )
        ))

    def test_gradio_sampling_controls_only_apply_to_training(self):
        from ui import layout
        from ui.callbacks import run_training

        training_event = next(
            event for event in layout.demo.fns.values()
            if getattr(event.fn, "callback", None) == run_training
        )
        self.assertEqual(
            training_event.inputs[-5:],
            [
                layout.posterior_samples_input,
                layout.resampling_strategy_dropdown,
                layout.resampling_threshold_input,
                layout.session_state,
                layout.chart_settings_state,
            ],
        )
        evaluation_event = next(
            event for event in layout.demo.fns.values()
            if event.fn == layout._run_paper_evaluation
        )
        for control in (
            layout.posterior_samples_input,
            layout.resampling_strategy_dropdown,
            layout.resampling_threshold_input,
        ):
            self.assertNotIn(control, evaluation_event.inputs)

    def test_variant_names_cover_all_configurations(self):
        cases = (
            (1, RESAMPLING_FIXED_INTERVAL, "Strens PSRL"),
            (3, RESAMPLING_FIXED_INTERVAL, "Multi-sample optimistic PSRL"),
            (1, RESAMPLING_COUNT_THRESHOLD, "PSRL with count trigger"),
            (3, RESAMPLING_COUNT_THRESHOLD, "Multi-sample PSRL with count trigger"),
            (1, RESAMPLING_BOSS_ORIGINAL, "BOSS (K=1)"),
            (3, RESAMPLING_BOSS_ORIGINAL, "BOSS"),
        )
        for samples, strategy, expected in cases:
            with self.subTest(samples=samples, strategy=strategy):
                self.assertEqual(
                    posterior_sampling_variant_name(samples, strategy), expected
                )

    def test_k_one_fixed_interval_preserves_the_single_sample_random_sequence(self):
        expected = init_session(gamma=0.9, seed=31)
        actual = init_session(gamma=0.9, seed=31)

        p_model, r_model = expected["agent"].sample_mdp(expected["rng"])
        value_table, q_table = expected["agent"].solve_dp(p_model, r_model)
        state_index = expected["env"].pos_to_idx(expected["env"].pos)
        _noisy_greedy_action(q_table[state_index], expected["policy_rng"])
        expected["policy_rng"].random()

        with patch.object(
            actual["agent"], "sample_mdp", wraps=actual["agent"].sample_mdp
        ) as sample:
            _advance_training_step(actual)

        sample.assert_called_once()
        np.testing.assert_array_equal(actual["training_sampled_rewards"], r_model)
        np.testing.assert_array_equal(actual["hypothesis_value_table"], value_table)
        np.testing.assert_array_equal(actual["hypothesis_q_table"], q_table)
        self.assertEqual(
            actual["rng"].bit_generator.state,
            expected["rng"].bit_generator.state,
        )
        self.assertEqual(
            actual["policy_rng"].bit_generator.state,
            expected["policy_rng"].bit_generator.state,
        )

    def test_multi_sample_plan_uses_optimistic_augmented_action_values(self):
        session = init_session(
            gamma=0.5,
            environment=ENVIRONMENT_RIVERSWIM,
            river_swim={"n_states": 2},
        )
        agent = session["agent"]
        n_states, n_actions, _ = agent.effect_successors.shape
        p_model = np.zeros_like(agent.effect_successors, dtype=np.float64)
        rows, actions = np.indices(agent.effect_mask.shape[:2])
        first_effect = np.argmax(agent.effect_mask, axis=2)
        p_model[rows, actions, first_effect] = 1.0
        zero_rewards = np.zeros((n_states, n_actions))
        one_rewards = np.ones((n_states, n_actions))

        with patch.object(
            agent,
            "sample_mdp",
            side_effect=[(p_model, zero_rewards), (p_model, one_rewards)],
        ) as sample:
            _, _, values, q_table = plan_hypothesis(
                agent, np.random.default_rng(7), posterior_samples=2
            )

        self.assertEqual(sample.call_count, 2)
        self.assertEqual(q_table.shape, (n_states, 2 * n_actions))
        self.assertTrue(np.all(q_table[:, n_actions:] > q_table[:, :n_actions]))
        np.testing.assert_allclose(values, q_table.max(axis=1), atol=0.011)

    def test_augmented_action_executes_its_original_environment_action(self):
        session = init_session(
            environment=ENVIRONMENT_RIVERSWIM,
            river_swim={"n_states": 3},
            posterior_samples=2,
        )
        env = session["env"]
        action_count = env.act_dim
        q_table = np.zeros((env.n_states, 2 * action_count))
        state_index = env.pos_to_idx(env.pos)
        q_table[state_index, action_count + 1] = 1.0
        session["hypothesis_q_table"] = q_table
        session["hypothesis_value_table"] = np.zeros(env.n_states)
        session["steps_since_hypothesis"] = 0

        with patch("training.loop._noisy_greedy_action", return_value=action_count + 1), \
                patch.object(env, "step", wraps=env.step) as step:
            _advance_training_step(session)

        step.assert_called_once_with(1)

    def test_multi_sample_fixed_interval_resamples_the_full_set(self):
        session = init_session(
            environment=ENVIRONMENT_RIVERSWIM,
            river_swim={"n_states": 2},
            posterior_samples=2,
        )
        agent = session["agent"]

        with patch("training.loop.HYPOTHESIS_RESAMPLE_INTERVAL", 1), \
                patch("training.loop._noisy_greedy_action", return_value=0), \
                patch.object(agent, "sample_mdp", wraps=agent.sample_mdp) as sample:
            _advance_training_step(session)
            _advance_training_step(session)

        self.assertEqual(sample.call_count, 4)

    def test_count_threshold_resamples_once_per_new_threshold_batch(self):
        for samples in (1, 2):
            with self.subTest(samples=samples):
                session = init_session(
                    environment=ENVIRONMENT_RIVERSWIM,
                    river_swim={"n_states": 2},
                    posterior_samples=samples,
                    resampling_strategy=RESAMPLING_COUNT_THRESHOLD,
                    resampling_threshold=2,
                )
                agent = session["agent"]
                with patch("training.loop._noisy_greedy_action", return_value=0), \
                        patch.object(
                            agent, "sample_mdp", wraps=agent.sample_mdp
                        ) as sample:
                    for _ in range(4):
                        _advance_training_step(session)

                self.assertEqual(sample.call_count, 2 * samples)
                self.assertEqual(session["resampling_count_baseline"][0, 0], 2)

    def test_exact_boss_freezes_known_pairs_and_resamples_only_when_one_becomes_known(self):
        session = init_session(
            environment=ENVIRONMENT_RIVERSWIM,
            river_swim={"n_states": 2},
            posterior_samples=2,
            resampling_strategy=RESAMPLING_BOSS_ORIGINAL,
            resampling_threshold=2,
        )
        agent = session["agent"]
        with patch("training.loop._noisy_greedy_action", return_value=0), \
                patch.object(agent, "sample_mdp", wraps=agent.sample_mdp) as sample:
            for _ in range(5):
                _advance_training_step(session)
                self.assertLessEqual(agent.r_counts.max(), 2)

        known_pairs = int(np.sum(agent.r_counts >= 2))
        self.assertGreaterEqual(known_pairs, 1)
        # one initial draw plus one redraw per pair that became known, K samples each
        self.assertEqual(sample.call_count, 2 * (1 + known_pairs))
        self.assertEqual(
            int(agent.r_counts.sum()) + session["boss_ignored_observations"], 5
        )


if __name__ == "__main__":
    unittest.main()
