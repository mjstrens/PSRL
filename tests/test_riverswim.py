import unittest

import numpy as np

from ui.callbacks import (
    ChartSettings,
    _algorithm_settings_changed,
    set_environment,
    update_episode_timeout_default,
)
from evaluation.paper_evaluation import reset_paper_evaluation
from visualization.rendering import _render_current_charts
from environments.riverswim import RiverSwimEnv
from training.loop import _advance_training_step
from training.session import ENVIRONMENT_DEARDEN, ENVIRONMENT_RIVERSWIM, init_session


class RiverSwimTests(unittest.TestCase):
    def test_dynamics_and_rewards(self):
        env = RiverSwimEnv(n_states=5, p_right=0.4, p_back=0.1)
        p, r = env.true_mdp()
        np.testing.assert_allclose(p.sum(axis=2), 1.0)
        self.assertEqual(env.state_space.n_dimensions, 1)
        np.testing.assert_allclose(p[2, 1, [1, 2, 3]], [0.1, 0.5, 0.4])
        self.assertEqual(p[2, 0, 1], 1.0)
        np.testing.assert_allclose(p[0, 1, :2], [0.4, 0.6])
        np.testing.assert_allclose(p[4, 1, 3:], [0.4, 0.6])
        self.assertEqual(env.start_state, (0,))
        self.assertEqual(r[0, 0], 0.005)
        self.assertEqual(r[4, 1], 0.6)
        self.assertEqual(float(r.sum()), 0.605)
        for s in range(env.n_states):
            for a in range(env.act_dim):
                support = set(env.successors[s][a])
                self.assertTrue(set(np.flatnonzero(p[s, a])) <= support)

    def test_agents_train_and_render(self):
        for algorithm, posterior in (
            ("psrl", "tabular"), ("psrl", "pooled"), ("ucbvi", "tabular"),
        ):
            with self.subTest(algorithm=algorithm, posterior=posterior):
                session = init_session(
                    0.95,
                    environment=ENVIRONMENT_RIVERSWIM,
                    river_swim={"n_states": 4},
                    algorithm=algorithm,
                    posterior_model=posterior,
                    proper_reward_prior=True,
                )
                self.assertEqual(session["episode_step_limit"], 20)
                for _ in range(80):
                    step = _advance_training_step(session)
                self.assertEqual(len(session["episode_returns"]), 4)
                self.assertAlmostEqual(
                    sum(session["episode_returns"]) + session["episode_reward_sum"],
                    session["training_reward"],
                )
                combined, trajectory, _ = _render_current_charts(session, "viridis", 0)
                self.assertEqual(combined.shape[:2], (64, 4 * 64))
                self.assertIn("expected_reward", step)

    def test_run_wrapper_is_a_generator_function(self):
        import inspect

        from ui import layout as app

        self.assertTrue(inspect.isgeneratorfunction(app._run_paper_evaluation))

    def test_successor_support_option(self):
        self.assertEqual(RiverSwimEnv(n_states=5).successors[2][0], (0, 1, 2, 3, 4))
        self.assertEqual(
            RiverSwimEnv(n_states=5, neighbors_only=True).successors[2][0], (1, 2, 3)
        )

    def test_episodic_mode_uses_configured_timeout(self):
        for n_states, expected in ((6, 20), (10, 28)):
            session = init_session(
                0.95, environment=ENVIRONMENT_RIVERSWIM,
                episode_step_limit=expected,
                river_swim={"n_states": n_states, "episodic": True},
            )
            self.assertEqual(session["episode_step_limit"], expected)
            self.assertFalse(session["continuing"])

        no_timeout = init_session(
            0.95, environment=ENVIRONMENT_RIVERSWIM,
            river_swim={"n_states": 10, "episodic": True},
        )
        self.assertEqual(no_timeout["episode_step_limit"], 0)

        session = init_session(
            0.95, environment=ENVIRONMENT_RIVERSWIM, river_swim={"n_states": 10},
        )
        self.assertTrue(session["continuing"])

    def test_episodic_timeout_default_tracks_states_until_overridden(self):
        for n_states, expected in ((6, 20), (10, 28)):
            update = update_episode_timeout_default(
                ENVIRONMENT_RIVERSWIM, n_states, "Episodic", None,
            )
            self.assertEqual(update["value"], expected)

        overridden = update_episode_timeout_default(
            ENVIRONMENT_RIVERSWIM, 10, "Episodic", 12,
        )
        self.assertNotIn("value", overridden)
        continuing = update_episode_timeout_default(
            ENVIRONMENT_RIVERSWIM, 10, "Continuing", 12,
        )
        self.assertEqual(continuing["value"], 0)

    def test_environment_selection_and_evaluation(self):
        settings = ChartSettings()
        continuing = set_environment(settings, ENVIRONMENT_RIVERSWIM, 5, 0.3, 0.01, 2.0)
        self.assertEqual(settings.river_swim["n_states"], 5)
        self.assertFalse(continuing[-1]["visible"])
        session = init_session(0.9)
        self.assertTrue(_algorithm_settings_changed(session, "psrl", 0.0, None, settings))
        episodic = set_environment(
            settings, ENVIRONMENT_RIVERSWIM, 5, 0.3, 0.01, 2.0, river_mode="Episodic",
        )
        self.assertTrue(episodic[-1]["visible"])
        dearden = set_environment(settings, ENVIRONMENT_DEARDEN, 5, 0.3, 0.01, 2.0)
        self.assertTrue(dearden[-1]["visible"])

        evaluation, report = reset_paper_evaluation(
            0.9, True, False, 0.01, 0.0, 0, 1, river_swim={"n_states": 4},
        )
        self.assertEqual(evaluation["config"]["river_swim"], {"n_states": 4})
        self.assertIn("RiverSwim", report)
        self.assertNotIn("Strens 2000 published", report)


if __name__ == "__main__":
    unittest.main()
