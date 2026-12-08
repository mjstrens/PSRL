import unittest

import numpy as np

from bayesian_dp import StrensBayesianDP
from environment import DeardenMazeEnv
from state_space import IntegerVectorSpace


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


class VectorStateMazeTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
