import unittest
from unittest.mock import patch

import numpy as np

from algorithms.bayesian_dp import StrensBayesianDP
from environments.oceanswim import OceanSwimEnv
from evaluation.paper_evaluation import reset_paper_evaluation, run_paper_evaluation
from training.loop import _advance_training_step, hypothesis_rollout
from training.session import ENVIRONMENT_OCEANSWIM, init_session
from ui.callbacks import (
    ChartSettings, _session_needs_reset, set_environment,
)
from ui.state import ModelConfig
from visualization.rendering import _render_current_charts


class OceanSwimTests(unittest.TestCase):
    def test_square_states_successors_and_grid(self):
        env = OceanSwimEnv(size=3)
        self.assertEqual((env.rows, env.cols, env.n_states, env.act_dim), (3, 3, 9, 4))
        self.assertEqual(env.states[0], (0, 0))
        self.assertEqual(env.states[-1], (2, 2))
        self.assertEqual(env.successors[0][0], (0, 3, 1))
        self.assertEqual(env.successors[4][0], (4, 1, 7, 3, 5))
        self.assertEqual(env.successors[8][3], (8, 5, 7))
        self.assertEqual(env.walls, set())
        self.assertEqual(env.flag_locations, {})
        self.assertIsNone(env.goal)
        self.assertEqual(env.state_grid(np.arange(9), -1).tolist(),
                         [[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        self.assertEqual(env.most_visited_flag_states(np.zeros(9)).shape, (3, 3))
        all_states = OceanSwimEnv(size=3, neighbors_only=False)
        self.assertEqual(all_states.successors[0][0], tuple(range(9)))

    def test_mdp_draw_is_reproducible_and_distinct_from_dynamics(self):
        first = OceanSwimEnv(size=3, seed=1,
                             transition_concentration=0.7, reward_prior_mean=2,
                             reward_prior_std=0.3)
        second = OceanSwimEnv(size=3, seed=999,
                              transition_concentration=0.7, reward_prior_mean=2,
                              reward_prior_std=0.3)
        changed = OceanSwimEnv(size=3, seed=1, mdp_seed=11,
                               transition_concentration=0.7, reward_prior_mean=2,
                               reward_prior_std=0.3)
        p, r = first.true_mdp()
        np.testing.assert_array_equal(p, second.true_mdp()[0])
        np.testing.assert_array_equal(r, second.true_mdp()[1])
        self.assertEqual(first.mdp_seed, 42)
        self.assertEqual(second.mdp_seed, 42)
        self.assertFalse(np.array_equal(p, changed.true_mdp()[0]))
        self.assertFalse(np.array_equal(r, changed.true_mdp()[1]))
        np.testing.assert_allclose(p.sum(axis=2), 1)
        self.assertTrue(np.all(p[p > 0] > 0))
        self.assertTrue(np.any(r != r[0, 0]))
        for s in range(9):
            for a in range(4):
                self.assertEqual(set(np.flatnonzero(p[s, a])), set(first.successors[s][a]))
                for target in first.successors[s][a]:
                    self.assertEqual(first.state_space.apply_effect(
                        first.states[s], first.state_space.effect_between(first.states[s], first.states[target])
                    ), first.states[target])
        initial = first.reset()
        next_state, reward, done = first.step(2)
        self.assertEqual(initial, (0, 0))
        self.assertNotEqual(reward, r[0, 2])
        self.assertEqual(first.last_expected_reward, r[0, 2])
        first.reset()
        self.assertNotEqual(first.step(2)[1], reward)
        self.assertFalse(done)
        self.assertGreater(p[0, 2, first.pos_to_idx(next_state)], 0)
        self.assertEqual(first.reset(), initial)

    def test_reward_zero_mass_and_prior_parameters(self):
        env = OceanSwimEnv(size=3, reward_prior_mean=3,
                           reward_prior_std=0.1, zero_reward_probability=1)
        np.testing.assert_allclose(env.true_mdp()[0].sum(axis=2), np.ones((9, 4)))
        np.testing.assert_array_equal(env.true_mdp()[1], np.zeros((9, 4)))
        np.testing.assert_array_equal(env.reward_noise_std, np.zeros((9, 4)))
        self.assertEqual(env.max_reward, 1)
        self.assertEqual(env.step(0)[1], 0)
        for options in ({"size": 0}, {"size": 2}, {"size": 17}, {"size": 3.5},
                        {"transition_concentration": 0},
                        {"reward_prior_std": -1}, {"zero_reward_probability": 1.1},
                        {"reward_prior_kappa": 0},
                        {"proper_reward_prior": True, "zero_reward_probability": 0.1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                OceanSwimEnv(**options)

    def test_reward_noise_and_means_follow_the_selected_prior(self):
        for proper in (False, True):
            with self.subTest(proper=proper):
                env = OceanSwimEnv(size=3, mdp_seed=8, proper_reward_prior=proper,
                                   reward_prior_kappa=0.25, reward_prior_std=0.2,
                                   reward_prior_mean=0.5)
                rng = np.random.default_rng(8)
                for actions in env.successors:
                    for successors in actions:
                        rng.dirichlet(np.ones(len(successors)))
                shape = (env.n_states, env.act_dim)
                precision = rng.gamma(1.0, 2.0 / 0.2**2, size=shape)
                noise = 1.0 / np.sqrt(precision)
                means = rng.normal(0.5, noise / (0.25**0.5 if proper else 1))
                np.testing.assert_allclose(env.reward_noise_std, noise)
                np.testing.assert_allclose(env.true_mdp()[1], means)
                self.assertTrue(env.stochastic_reward)
                self.assertTrue(np.all(noise > 0))
                self.assertNotEqual(noise.min(), noise.max())

    def test_tabular_posterior_uses_full_dirichlet_support(self):
        env = OceanSwimEnv(size=3)
        agent = StrensBayesianDP(env, transition_concentration=0.7)
        for _ in range(3):
            p, _ = agent.sample_mdp(np.random.default_rng(5))
            for state, actions in enumerate(env.successors):
                for action, successors in enumerate(actions):
                    slots = np.flatnonzero(p[state, action])
                    self.assertEqual(set(agent.effect_successors[state, action, slots]), set(successors))
        mean, _ = agent.posterior_mean_mdp()
        for state, actions in enumerate(env.successors):
            for action, successors in enumerate(actions):
                np.testing.assert_allclose(mean[state, action, :len(successors)], 1 / len(successors))
        state = env.states[4]
        target = env.states[1]
        agent.update_model(state, 0, target, 0.2)
        agent.update_model(state, 0, target, 0.3)
        mean, _ = agent.posterior_mean_mdp()
        slots = np.flatnonzero(agent.effect_mask[4, 0])
        target_slot = np.flatnonzero(agent.effect_successors[4, 0] == 1)[0]
        np.testing.assert_allclose(mean[4, 0, slots], [
            2.7 / 5.5 if slot == target_slot else 0.7 / 5.5 for slot in slots
        ])

    def test_ocean_planning_converges_tightly_at_sixteen(self):
        env = OceanSwimEnv(size=16)
        agent = StrensBayesianDP(env, gamma=0.99)
        p, r = env.true_mdp()
        sparse = np.zeros_like(agent.effect_counts)
        for state, action, slot in np.ndindex(sparse.shape):
            if agent.effect_mask[state, action, slot]:
                target = agent.effect_successors[state, action, slot]
                sparse[state, action, slot] = p[state, action, target]
        values, q = agent.solve_dp(sparse, r)
        self.assertTrue(agent.last_solve_converged)
        self.assertGreater(agent.last_solve_iterations, 1000)
        np.testing.assert_allclose(values, q.max(axis=1), atol=1e-6, rtol=0)

    def test_every_allowed_successor_stays_positive_for_ergodicity(self):
        for neighbors_only in (True, False):
            for alpha in (1.0, 1e-6, 1e-300):
                with self.subTest(neighbors_only=neighbors_only, alpha=alpha):
                    env = OceanSwimEnv(size=3, neighbors_only=neighbors_only,
                                       transition_concentration=alpha)
                    p, _ = env.true_mdp()
                    np.testing.assert_allclose(p.sum(axis=2), 1)
                    for action in range(env.act_dim):
                        for state, successors in enumerate(env.successors):
                            self.assertEqual(set(np.flatnonzero(p[state, action])),
                                             set(successors[action]))
                            self.assertGreater(p[state, action, state], 0)
                        reached = {0}
                        frontier = [0]
                        while frontier:
                            state = frontier.pop()
                            for successor in np.flatnonzero(p[state, action]):
                                if successor not in reached:
                                    reached.add(successor)
                                    frontier.append(successor)
                        self.assertEqual(reached, set(range(env.n_states)))

    def test_training_rendering_and_rollout_share_fixed_mdp(self):
        for algorithm, posterior in (("psrl", "tabular"), ("psrl", "pooled"),
                                     ("ucbvi", "tabular"), ("qlearning", "tabular")):
            with self.subTest(algorithm=algorithm, posterior=posterior):
                session = init_session(
                    0.9, environment=ENVIRONMENT_OCEANSWIM, ocean_swim={"size": 3},
                    neighbors_only=False, algorithm=algorithm, posterior_model=posterior,
                    proper_reward_prior=True,
                )
                env = session["env"]
                self.assertTrue(session["continuing"])
                self.assertEqual(session["episode_step_limit"], 14)
                for _ in range(28):
                    counts = session["agent"].r_counts.copy()
                    step = _advance_training_step(session)
                    state, action = np.argwhere(session["agent"].r_counts != counts)[0]
                    self.assertEqual(step["expected_reward"], env.true_mdp()[1][state, action])
                self.assertEqual(len(session["episode_returns"]), 2)
                self.assertNotEqual(step["expected_reward"], step["reward"])
                self.assertEqual(session["agent"].r_counts.sum(), 28)
                combined, trajectory, _ = _render_current_charts(session, "viridis", -1)
                self.assertEqual(combined.shape[:2], (3 * 64, 3 * 64))
                self.assertEqual(trajectory.shape[:2], (3 * 64, 3 * 64))
                rollout = hypothesis_rollout(session, False, False, False)
                next(rollout)
                with self.assertRaises(StopIteration) as done:
                    next(rollout)
                self.assertEqual(done.exception.value["episode_moves"], 14)
                np.testing.assert_array_equal(env.true_mdp()[0],
                                              OceanSwimEnv(size=3, seed=99,
                                                           neighbors_only=False).true_mdp()[0])

    def test_ui_and_evaluation_use_ocean_settings(self):
        settings = ChartSettings()
        updates = set_environment(settings, ENVIRONMENT_OCEANSWIM, 20, 0.35, 0.005, 1,
                                  ocean_size=3, ocean_seed=42, ocean_reward_mean=0.5)
        self.assertTrue(updates[1]["visible"])
        self.assertTrue(updates[4]["visible"])
        self.assertFalse(updates[-2]["visible"])
        config = ModelConfig(gamma=0.9, posterior_model="tabular", flag_state=-1,
                             neighbors_only=True, include_wall_states=False,
                             reward_prior_std=0.1, zero_reward_probability=0,
                             episode_step_limit=0, stochastic_reward=True, big_maze=True)
        session = init_session(0.9, environment=ENVIRONMENT_OCEANSWIM, ocean_swim=settings.ocean_swim)
        self.assertFalse(_session_needs_reset(session, config, settings))
        settings.ocean_swim["mdp_seed"] = 10
        self.assertTrue(_session_needs_reset(session, config, settings))
        evaluation, report = reset_paper_evaluation(
            0.9, True, False, 0.1, 0, 0, 1, models=["tabular"], ocean_swim={"size": 3},
        )
        self.assertEqual(evaluation["config"]["phase_length"], 1250)
        self.assertIn("OceanSwim", report)
        self.assertNotIn("Strens 2000 published", report)
        evaluation["config"]["phase_length"] = 1
        evaluation["run_count"] = 1
        with patch("evaluation.paper_evaluation._phase_length", return_value=1):
            run = run_paper_evaluation(
                0.9, True, False, 0.1, 0, 0, 1, evaluation, models=["tabular"],
                ocean_swim={"size": 3},
            )
            first_phase = next(run)[0]
            self.assertEqual(first_phase["session"]["env"].size, 3)
            completed = list(run)[-1][0]
        self.assertEqual(len(completed["results"][1]), 1)

    def test_size_boundaries_and_ui_slider(self):
        from ui import layout as app

        self.assertEqual((app.ocean_size_slider.minimum, app.ocean_size_slider.maximum), (3, 16))
        self.assertEqual(OceanSwimEnv().size, 10)
        self.assertEqual(ChartSettings().ocean_swim["size"], 10)
        self.assertEqual(app.ocean_size_slider.value, 10)
        self.assertTrue(app.ocean_seed_input.interactive)
        for size in (3, 10, 11, 16):
            with self.subTest(size=size):
                env = OceanSwimEnv(size=size)
                self.assertEqual((env.rows, env.cols, env.n_states), (size, size, size * size))
                self.assertEqual(env.states[-1], (size - 1, size - 1))
                np.testing.assert_allclose(env.true_mdp()[0].sum(axis=2), 1)
        self.assertEqual(OceanSwimEnv(size=3.0).size, 3)
        settings = ChartSettings()
        set_environment(settings, ENVIRONMENT_OCEANSWIM, 20, 0.35, 0.005, 1,
                        ocean_size=16)
        session = init_session(0.9, environment=ENVIRONMENT_OCEANSWIM,
                               ocean_swim=settings.ocean_swim)
        self.assertEqual(session["env"].n_states, 256)
        self.assertEqual(session["episode_step_limit"], 40)
        for size in (2, 17):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "between 3 and 16"):
                set_environment(settings, ENVIRONMENT_OCEANSWIM, 20, 0.35, 0.005, 1,
                                ocean_size=size)


if __name__ == "__main__":
    unittest.main()
