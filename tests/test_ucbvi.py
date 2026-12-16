import unittest
from unittest.mock import patch

import numpy as np

from ui.callbacks import ModelConfig, update_flag_state
from training.loop import _advance_training_step
from training.session import init_session
from algorithms.ucbvi import UCBVIAgent


class UCBVITests(unittest.TestCase):
    def test_optimistic_plan_is_capped_and_unvisited_pairs_get_v_max(self):
        session = init_session(0.9, algorithm="ucbvi", ucbvi_bonus_scale=0.01)
        agent = session["agent"]
        self.assertIsInstance(agent, UCBVIAgent)
        for _ in range(300):
            _advance_training_step(session)
        agent.sample_mdp()
        self.assertLessEqual(agent.Q.max(), agent.v_max + 1e-9)
        np.testing.assert_allclose(agent.Q[agent.r_counts == 0], agent.v_max)
        p_model, _ = agent.posterior_mean_mdp()
        np.testing.assert_allclose(p_model.sum(axis=2), 1.0)

    @patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None)
    @patch("ui.callbacks._render_current_charts", return_value=(None, None, None))
    def test_changing_algorithm_starts_a_fresh_session(self, _charts, _movement):
        session = init_session(0.9)
        result = update_flag_state(
            ModelConfig(0.9, "tabular", 0, True, False, 0.1, 0.0, 0, algorithm="ucbvi"),
            session,
        )
        self.assertIsNot(result[0], session)
        self.assertIsInstance(result[0]["agent"], UCBVIAgent)


if __name__ == "__main__":
    unittest.main()
