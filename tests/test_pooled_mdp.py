import copy
import unittest
from unittest.mock import patch

import numpy as np

from ui.callbacks import ModelConfig, select_big_maze, select_reward_prior, update_flag_state
from algorithms.bayesian_dp import StrensBayesianDP
from environments.dearden_maze import DeardenMazeEnv
from algorithms.pooled_mdp import PooledStrensBayesianDP
from visualization.rendering import (
    MOST_VISITED_FLAG_STATES,
    _exception_location_counts,
    render_exception_action_transition_heatmaps,
    render_observed_movement_heatmaps,
    render_pooled_action_transition_heatmaps,
)
from training.loop import _advance_training_step
from training.session import init_session


class PooledStrensBayesianDPTests(unittest.TestCase):
    def test_compiled_pooled_counts_match_numpy_reference(self):
        rng = np.random.default_rng(42)
        for include_wall_states in (False, True):
            with self.subTest(include_wall_states=include_wall_states):
                agent = PooledStrensBayesianDP(
                    DeardenMazeEnv(include_wall_states=include_wall_states)
                )
                agent.effect_counts[:] = rng.integers(0, 5, size=agent.effect_counts.shape)
                agent.exception_assignments[:] = rng.random(agent.exception_assignments.shape) < 0.3
                for action in range(agent.env.act_dim):
                    ids = agent._global_effect_ids[:, action, :]
                    included = agent.effect_mask[:, action, :] & (
                        ~agent.exception_assignments[:, action, None]
                    )
                    included &= agent._fixed_modal_support(action)[:, None]
                    included &= np.isin(ids, sorted(agent._modal_effect_ids[action]))
                    expected = np.bincount(
                        ids[included],
                        weights=agent.effect_counts[:, action, :][included],
                        minlength=len(agent._action_effects[action]),
                    )
                    np.testing.assert_array_equal(agent._pooled_effect_counts(action), expected)

    def test_compiled_transition_assembly_preserves_seeded_sampler(self):
        branches = {"shared": 0, "exception": 0, "fallback": 0}

        def reference_assembly(effect_ids, effect_mask, exceptions, shared, specific):
            probabilities = np.zeros_like(specific)
            for state, action in np.ndindex(exceptions.shape):
                slots = np.flatnonzero(effect_mask[state, action])
                if exceptions[state, action]:
                    branches["exception"] += 1
                    probabilities[state, action] = specific[state, action]
                    continue
                local_shared = shared[action, effect_ids[state, action, slots]]
                total = float(np.sum(local_shared))
                if total > 0.0:
                    branches["shared"] += 1
                    probabilities[state, action, slots] = local_shared / total
                else:
                    branches["fallback"] += 1
                    probabilities[state, action] = specific[state, action]
            return probabilities

        agent = PooledStrensBayesianDP(DeardenMazeEnv())
        state_index = int(np.flatnonzero(agent._fixed_modal_support(0))[0])
        state = agent.env.states[state_index]
        agent.update_model(state, 0, state, 0.0)
        reference_agent = copy.deepcopy(agent)
        rng, reference_rng = np.random.default_rng(19), np.random.default_rng(19)

        actual = agent.sample_mdp(rng)
        with patch("algorithms.pooled_mdp._assemble_sampled_transitions", side_effect=reference_assembly):
            expected = reference_agent.sample_mdp(reference_rng)

        np.testing.assert_allclose(actual[0], expected[0], rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(actual[1], expected[1])
        np.testing.assert_array_equal(agent.exception_assignments, reference_agent.exception_assignments)
        self.assertEqual(rng.random(), reference_rng.random())
        self.assertGreater(branches["shared"], 0)
        self.assertGreater(branches["exception"], 0)

    def test_reset_assignments_uses_prior_and_preserves_observations(self):
        agent = PooledStrensBayesianDP(
            DeardenMazeEnv(), exception_probability=0.25
        )
        compatible_index = int(np.flatnonzero(
            agent._fixed_modal_support(0)
        )[0])
        compatible = agent.env.states[compatible_index]
        agent.update_model(compatible, 0, compatible, 0.0)
        counts = agent.effect_counts.copy()
        agent.exception_assignments[:] = True
        expected = np.random.default_rng(42).random(
            agent.exception_assignments.shape
        ) < 0.25

        agent.reset_exception_assignments(np.random.default_rng(42))

        np.testing.assert_array_equal(agent.exception_assignments, expected)
        np.testing.assert_array_equal(agent.effect_counts, counts)

    def test_training_reuses_previous_assignments_after_initial_sample(self):
        session = init_session(posterior_model="pooled", episode_step_limit=2)
        agent = session["agent"]
        values = np.zeros(agent.env.n_states)
        q_values = np.zeros((agent.env.n_states, agent.env.act_dim))
        shared_starting_assignments = []
        sample_shared = agent._sample_shared_parameters

        def capture_shared(rng):
            shared_starting_assignments.append(agent.exception_assignments.copy())
            return sample_shared(rng)

        with (
            patch("training.loop.HYPOTHESIS_RESAMPLE_INTERVAL", 1),
            patch.object(agent, "reset_exception_assignments",
                         wraps=agent.reset_exception_assignments) as reset,
            patch.object(agent, "_update_exception_assignments",
                         wraps=agent._update_exception_assignments) as update,
            patch.object(agent, "_sample_shared_parameters", side_effect=capture_shared),
            patch.object(agent, "solve_dp", return_value=(values, q_values)),
        ):
            _advance_training_step(session)
            self.assertEqual(reset.call_count, 1)
            for _ in range(2):
                previous = agent.exception_assignments.copy()
                next_shared_call = len(shared_starting_assignments)
                _advance_training_step(session)
                np.testing.assert_array_equal(
                    shared_starting_assignments[next_shared_call], previous
                )
                self.assertEqual(reset.call_count, 1)

        self.assertEqual(int(agent.effect_counts.sum()), 3)
        self.assertEqual(update.call_count, 3 * agent.gibbs_cycles)

    def test_local_default_matches_tabular_posterior(self):
        env = DeardenMazeEnv()
        tabular = StrensBayesianDP(env)
        pooled = PooledStrensBayesianDP(env)
        state = env.start_state
        tabular.update_model(state, 0, state, 0.0)
        pooled.update_model(state, 0, state, 0.0)
        index = env.pos_to_idx(state)

        np.testing.assert_allclose(
            pooled._specific_posterior_mean(index, 0),
            tabular.posterior_mean_mdp()[0][index, 0],
        )

    def test_local_samples_preserve_support_and_posterior_means(self):
        env = DeardenMazeEnv()
        agent = PooledStrensBayesianDP(env, alpha_specific=0.5)
        state = env.state_from_flag_mask(2, 2, 0)
        index = env.pos_to_idx(state)
        successors = env.successors[index][0]
        for successor, repetitions in ((successors[0], 3), (successors[1], 1)):
            for _ in range(repetitions):
                agent.update_model(state, 0, env.idx_to_pos(successor), 0.0)
        unobserved = env.pos_to_idx(env.state_from_flag_mask(1, 0, 0))
        goal = env.state_from_flag_mask(*env.goal, 0)
        goal_index = env.pos_to_idx(goal)
        agent.update_model(goal, 0, env.start_state, 0.0, goal_reached=True)
        rows = ((index, 0), (unobserved, 0), (goal_index, 0))
        observed = agent.effect_counts[index, 0] > 0
        unseen = agent.effect_mask[index, 0] & ~observed
        totals = np.zeros((len(rows), agent.effect_counts.shape[2]))
        rng = np.random.default_rng(42)
        for _ in range(3000):
            probabilities = agent._sample_specific_parameters(rng)
            self.assertTrue(np.all(probabilities[index, 0, observed] > 0.0))
            self.assertEqual(np.count_nonzero(probabilities[index, 0, unseen]), 1)
            for row, (state_index, action) in enumerate(rows):
                totals[row] += probabilities[state_index, action]

        for row, (state_index, action) in enumerate(rows):
            np.testing.assert_allclose(
                totals[row] / 3000,
                agent._specific_posterior_mean(state_index, action),
                atol=0.03,
            )

    def test_shared_sampler_excludes_exception_observations(self):
        env = DeardenMazeEnv()
        agent = PooledStrensBayesianDP(env, alpha_shared=0.25)
        start_index = int(np.flatnonzero(
            agent._fixed_modal_support(1)
        )[0])
        start = env.states[start_index]
        down_successor = next(
            env.idx_to_pos(successor)
            for successor in env.successors[start_index][1]
            if tuple(
                next_value - current_value
                for current_value, next_value in zip(
                    start,
                    env.idx_to_pos(successor),
                )
            ) == (1, 0, 0, 0, 0)
        )
        blocked = env.state_from_flag_mask(5, 2, 0)
        for _ in range(2):
            agent.update_model(start, 1, down_successor, 0.0)
        for _ in range(5):
            agent.update_model(blocked, 1, blocked, 0.0)
        agent.exception_assignments[:, 1] = False
        agent.exception_assignments[env.pos_to_idx(blocked), 1] = True

        class RecordingRng:
            def __init__(self):
                self.shapes = []

            def gamma(self, shape, scale):
                self.shapes.append(shape.copy())
                return np.ones_like(shape)

        rng = RecordingRng()
        shared = agent._sample_shared_parameters(rng)
        down = agent._action_effects[1].index((1, 0, 0, 0, 0))
        modal_ids = np.flatnonzero(agent._modal_effect_masks[1])
        expected_shapes = np.full(len(modal_ids), 0.25)
        expected_shapes[np.flatnonzero(modal_ids == down)[0]] += 2
        np.testing.assert_array_equal(rng.shapes[1], expected_shapes)
        for action in range(env.act_dim):
            modal = agent._modal_effect_masks[action]
            np.testing.assert_allclose(shared[action][modal], 1 / np.sum(modal))
            self.assertTrue(np.all(shared[action][~modal] == 0))

        mean = agent._shared_posterior_means()[1]
        np.testing.assert_allclose(mean[modal_ids], expected_shapes / np.sum(expected_shapes))

    def test_modal_prior_is_positive_without_shared_observations(self):
        agent = PooledStrensBayesianDP(DeardenMazeEnv(), alpha_shared=0.25)
        self.assertFalse(agent._exception_assignments_initialized)
        for action, mean in enumerate(agent._shared_posterior_means()):
            modal = agent._modal_effect_masks[action]
            np.testing.assert_allclose(mean[modal], 1 / np.sum(modal))
            self.assertTrue(np.all(mean[~modal] == 0))
            np.testing.assert_array_equal(
                agent.exception_assignments[:, action],
                ~agent._fixed_modal_support(action),
            )

        sampled = agent._sample_shared_parameters(np.random.default_rng(42))
        for action, probabilities in enumerate(sampled):
            modal = agent._modal_effect_masks[action]
            self.assertTrue(np.all(probabilities[modal] > 0))
            self.assertTrue(np.all(probabilities[~modal] == 0))
            self.assertAlmostEqual(float(np.sum(probabilities)), 1.0)

        start = agent.env.pos_to_idx(agent.env.start_state)
        self.assertTrue(agent.exception_assignments[start, 0])
        np.testing.assert_allclose(
            agent.posterior_mean_mdp()[0][start, 0],
            agent._specific_posterior_mean(start, 0),
        )

    def test_exception_can_rejoin_when_its_modal_effect_is_unseen_in_pool(self):
        agent = PooledStrensBayesianDP(DeardenMazeEnv())
        first, second = map(int, np.flatnonzero(agent._fixed_modal_support(0))[:2])
        first_state, second_state = agent.env.states[first], agent.env.states[second]
        right = next(
            agent.env.idx_to_pos(successor)
            for successor in agent.env.successors[first][0]
            if agent.env.idx_to_pos(successor)[:2] == (first_state[0], first_state[1] + 1)
        )
        agent.update_model(first_state, 0, right, 0.0)
        for _ in range(5):
            agent.update_model(second_state, 0, second_state, 0.0)
        agent.exception_assignments[:] = True
        agent.exception_assignments[second, 0] = False

        right_id = agent._action_effects[0].index((0, 1, 0, 0, 0))
        self.assertEqual(agent._pooled_effect_counts(0)[right_id], 0)
        shared = agent._shared_posterior_means()
        self.assertAlmostEqual(shared[0][right_id], 0.1)
        specific = agent._sample_specific_parameters(np.random.default_rng(42))

        class FixedRng:
            def random(self, size):
                return np.full(size, 0.999)

        agent._update_exception_assignments(FixedRng(), shared, specific)

        self.assertFalse(agent.exception_assignments[first, 0])

    def test_sampler_reports_unnormalizable_weights(self):
        agent = PooledStrensBayesianDP(DeardenMazeEnv())

        class ZeroRng:
            def integers(self, low, high):
                return np.zeros_like(high)

            def gamma(self, shape, scale):
                return np.zeros_like(shape)

        with self.assertRaisesRegex(FloatingPointError, "Local transition weights"):
            agent._sample_specific_parameters(ZeroRng())
        compatible_index = int(np.flatnonzero(
            agent._fixed_modal_support(0)
        )[0])
        compatible = agent.env.states[compatible_index]
        agent.update_model(compatible, 0, compatible, 0.0)
        with self.assertRaisesRegex(FloatingPointError, "Shared transition weights"):
            agent._sample_shared_parameters(ZeroRng())

        class PartiallyZeroRng:
            def gamma(self, shape, scale):
                weights = np.ones_like(shape)
                weights[0] = 0
                return weights

        with self.assertRaisesRegex(FloatingPointError, "alpha_shared"):
            agent._sample_shared_parameters(PartiallyZeroRng())

    def test_session_propagates_custom_concentrations(self):
        tabular = init_session(transition_concentration=0.25)
        pooled = init_session(
            posterior_model="pooled", alpha_shared=0.4, alpha_specific=0.7
        )

        self.assertEqual(tabular["agent"].transition_concentration, 0.25)
        self.assertEqual(pooled["agent"].alpha_shared, 0.4)
        self.assertEqual(pooled["agent"].alpha_specific, 0.7)

    def test_tabular_concentration_changes_posterior_mean(self):
        env = DeardenMazeEnv(include_wall_states=True)
        agent = StrensBayesianDP(env, transition_concentration=0.5)
        state = env.start_state
        agent.update_model(state, 0, state, 0.0)
        index = env.pos_to_idx(state)
        slot = np.flatnonzero(
            agent.effect_mask[index, 0]
            & (agent.effect_successors[index, 0] == index)
        )[0]
        mean = agent.posterior_mean_mdp()[0]

        self.assertAlmostEqual(mean[index, 0, slot], 0.75)

    def test_tabular_sampler_uses_configured_concentration(self):
        agent = StrensBayesianDP(DeardenMazeEnv(), transition_concentration=0.25)
        agent.update_model(agent.env.start_state, 0, agent.env.start_state, 0.0)

        class RecordingRng:
            def random(self, shape):
                return np.zeros(shape)

            def gamma(self, shape, scale):
                self.shapes = shape.copy()
                return np.ones_like(shape)

        rng = RecordingRng()
        with patch.object(agent, "_sample_rewards", return_value=np.zeros_like(agent.r_counts)):
            agent.sample_mdp(rng)

        self.assertIn(1.25, rng.shapes)
        self.assertTrue(np.all((rng.shapes == 0.25) | (rng.shapes == 1.25)))

    def test_invalid_concentrations_are_rejected(self):
        env = DeardenMazeEnv()
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    StrensBayesianDP(env, transition_concentration=value)
                with self.assertRaises(ValueError):
                    init_session(alpha_shared=value)

    def test_pooled_session_can_be_selected(self):
        session = init_session(posterior_model="pooled")

        self.assertIsInstance(session["agent"], PooledStrensBayesianDP)
        self.assertEqual(session["posterior_model"], "pooled")

    def test_illegal_shared_effect_forces_observed_and_unobserved_exceptions(self):
        env = DeardenMazeEnv()
        agent = PooledStrensBayesianDP(env, exception_probability=1e-12)
        observed = env.state_from_flag_mask(5, 2, 0)
        unobserved = env.state_from_flag_mask(5, 3, 0)
        compatible_index = int(np.flatnonzero(
            agent._fixed_modal_support(1)
        )[0])
        compatible = env.states[compatible_index]
        agent.update_model(observed, 1, observed, 0.0)
        shared = [np.zeros(len(effects)) for effects in agent._action_effects]
        for effect, probability in (
            ((0, 0, 0, 0, 0), 0.2),
            ((1, 0, 0, 0, 0), 0.8),
        ):
            shared[1][agent._action_effects[1].index(effect)] = probability
        specific = agent._sample_specific_parameters(np.random.default_rng(1))

        agent._update_exception_assignments(
            np.random.default_rng(2), shared, specific
        )

        self.assertTrue(agent.exception_assignments[env.pos_to_idx(observed), 1])
        self.assertTrue(agent.exception_assignments[env.pos_to_idx(unobserved), 1])
        self.assertFalse(agent.exception_assignments[env.pos_to_idx(compatible), 1])

    def test_sample_and_updated_posterior_exclude_incompatible_pairs(self):
        env = DeardenMazeEnv()
        agent = PooledStrensBayesianDP(env, exception_probability=1e-12)
        state_index = int(np.flatnonzero(
            agent._fixed_modal_support(1)
        )[0])
        state = env.states[state_index]
        down = (1, 0, 0, 0, 0)
        down_successor = next(
            env.idx_to_pos(successor)
            for successor in env.successors[state_index][1]
            if tuple(
                next_value - current_value
                for current_value, next_value in zip(
                    state,
                    env.idx_to_pos(successor),
                )
            ) == down
        )
        bottom_index = env.pos_to_idx(env.state_from_flag_mask(5, 2, 0))
        for _ in range(60):
            agent.update_model(state, 1, state, 0.0)
            agent.update_model(state, 1, down_successor, 0.0)

        self.assertTrue(agent.exception_assignments[bottom_index, 1])
        probabilities, _ = agent.sample_mdp(np.random.default_rng(42))
        shared = agent._shared_posterior_means()
        incompatible = agent._incompatible_shared_effects(shared)

        self.assertTrue(np.all(shared[1][agent._modal_effect_masks[1]] > 0))
        self.assertTrue(np.all(shared[1][~agent._modal_effect_masks[1]] == 0))
        self.assertFalse(agent.exception_assignments[env.pos_to_idx(state), 1])
        self.assertTrue(agent.exception_assignments[bottom_index, 1])
        self.assertFalse(np.any(incompatible & ~agent.exception_assignments))
        self.assertAlmostEqual(float(np.sum(probabilities[bottom_index, 1])), 1.0)
        np.testing.assert_allclose(
            agent.posterior_mean_mdp()[0][bottom_index, 1],
            agent._specific_posterior_mean(bottom_index, 1),
        )

    def test_empty_shared_distribution_keeps_prior_assignments(self):
        agent = PooledStrensBayesianDP(DeardenMazeEnv(), exception_probability=1e-12)
        shared = [np.zeros(len(effects)) for effects in agent._action_effects]
        specific = agent._sample_specific_parameters(np.random.default_rng(1))

        agent._update_exception_assignments(
            np.random.default_rng(2), shared, specific
        )

        for action in range(agent.env.act_dim):
            np.testing.assert_array_equal(
                agent.exception_assignments[:, action],
                ~agent._fixed_modal_support(action),
            )
        self.assertFalse(agent._mark_incompatible_exceptions(shared))

    def test_exception_assignment_uses_observed_likelihood(self):
        env = DeardenMazeEnv()
        agent = PooledStrensBayesianDP(env, exception_probability=0.2)
        state_index = int(np.flatnonzero(
            agent._fixed_modal_support(1)
        )[0])
        state = env.states[state_index]
        down_successors = [
            env.idx_to_pos(successor)
            for successor in env.successors[state_index][1]
            if tuple(
                next_value - current_value
                for current_value, next_value in zip(
                    state,
                    env.idx_to_pos(successor),
                )
            ) == (1, 0, 0, 0, 0)
        ]
        down_successor = down_successors[0]
        for successor in (state, state, down_successor):
            agent.update_model(state, 1, successor, 0.0)
        shared = [np.zeros(len(effects)) for effects in agent._action_effects]
        specific = np.zeros_like(agent.effect_counts)
        for effect, shared_probability, local_probability in (
            ((0, 0, 0, 0, 0), 0.7, 0.4),
            ((1, 0, 0, 0, 0), 0.3, 0.6),
        ):
            effect_id = agent._action_effects[1].index(effect)
            shared[1][effect_id] = shared_probability
            slot = np.flatnonzero(agent._global_effect_ids[state_index, 1] == effect_id)[0]
            specific[state_index, 1, slot] = local_probability

        class FixedRng:
            def __init__(self, value):
                self.value = value

            def random(self, size=None):
                return self.value if size is None else np.full(size, self.value)

        odds = (0.2 / 0.8) * (0.4 / 0.7) ** 2 * (0.6 / 0.3)
        probability = odds / (1.0 + odds)
        for offset, expected in ((-0.001, True), (0.001, False)):
            agent._update_exception_assignments(
                FixedRng(probability + offset), shared, specific
            )
            self.assertEqual(agent.exception_assignments[state_index, 1], expected)

        shared[1][agent._action_effects[1].index((1, 0, 0, 0, 0))] = 0.0
        agent._update_exception_assignments(FixedRng(0.999), shared, specific)
        self.assertTrue(agent.exception_assignments[state_index, 1])

    def test_final_shared_redraw_rechecks_compatibility(self):
        env = DeardenMazeEnv()
        agent = PooledStrensBayesianDP(env, exception_probability=1e-12)
        shared_self = [np.zeros(len(effects)) for effects in agent._action_effects]
        shared_self[1][agent._action_effects[1].index((0, 0, 0, 0, 0))] = 1.0
        shared_with_down = [values.copy() for values in shared_self]
        shared_with_down[1][agent._action_effects[1].index((0, 0, 0, 0, 0))] = 0.5
        shared_with_down[1][agent._action_effects[1].index((1, 0, 0, 0, 0))] = 0.5
        bottom_index = env.pos_to_idx(env.state_from_flag_mask(5, 2, 0))

        with patch.object(
            agent, "_sample_shared_parameters",
            side_effect=[shared_self] * agent.gibbs_cycles + [shared_with_down],
        ) as sample_shared:
            probabilities, _ = agent.sample_mdp(np.random.default_rng(42))

        self.assertEqual(sample_shared.call_count, agent.gibbs_cycles + 1)
        self.assertTrue(agent.exception_assignments[bottom_index, 1])
        self.assertAlmostEqual(float(np.sum(probabilities[bottom_index, 1])), 1.0)

    def test_compatibility_includes_flag_changes(self):
        env = DeardenMazeEnv()
        agent = PooledStrensBayesianDP(env)
        shared = [np.zeros(len(effects)) for effects in agent._action_effects]
        shared[0][agent._action_effects[0].index((-1, 0, 1, 0, 0))] = 1.0
        at_flag = env.pos_to_idx(env.state_from_flag_mask(5, 0, 0))
        elsewhere = env.pos_to_idx(env.state_from_flag_mask(2, 2, 0))

        incompatible = agent._incompatible_shared_effects(shared)

        self.assertTrue(incompatible[at_flag, 0])
        self.assertTrue(incompatible[elsewhere, 0])

    def test_modal_legal_effect_set_keeps_48_pairs_per_action(self):
        agent = PooledStrensBayesianDP(DeardenMazeEnv())

        for action in range(agent.env.act_dim):
            self.assertEqual(
                int(np.sum(agent._fixed_modal_support(action))),
                48,
            )

    @patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None)
    @patch("ui.callbacks._render_current_charts", return_value=(None, None, None))
    def test_selecting_pooled_resets_an_existing_session(
        self,
        _render_charts,
        _render_movement,
    ):
        existing_session = init_session()

        updated_session, *_ = update_flag_state(
            ModelConfig(0.99, "pooled", 0, True, False, 0.1, 0.0, 0),
            existing_session,
        )

        self.assertIsInstance(updated_session["agent"], PooledStrensBayesianDP)
        self.assertEqual(updated_session["posterior_model"], "pooled")

    @patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None)
    @patch("ui.callbacks._render_current_charts", return_value=(None, None, None))
    def test_changing_concentration_resets_existing_session(
        self, _render_charts, _render_movement
    ):
        existing_session = init_session(posterior_model="pooled")

        updated_session, *_ = update_flag_state(
            ModelConfig(0.99, "pooled", 0, True, False, 0.1, 0.0, 0, 1.0, 0.5, 0.25),
            existing_session,
        )

        self.assertIsNot(updated_session, existing_session)
        self.assertEqual(updated_session["agent"].alpha_shared, 0.5)
        self.assertEqual(updated_session["agent"].alpha_specific, 0.25)

    @patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None)
    @patch("ui.callbacks._render_current_charts", return_value=(None, None, None))
    def test_changing_proper_reward_prior_resets_existing_session(
        self, _render_charts, _render_movement
    ):
        existing_session = init_session(posterior_model="pooled")

        updated_session, *_ = update_flag_state(
            ModelConfig(
                0.99, "pooled", 0, True, False, 0.1, 0.0, 0, 1.0, 1.0, 1.0, True, 0.02
            ),
            existing_session,
        )

        self.assertIsNot(updated_session, existing_session)
        self.assertTrue(updated_session["agent"].proper_reward_prior)
        self.assertEqual(updated_session["agent"].reward_prior_kappa, 0.02)

    @patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None)
    @patch("ui.callbacks._render_current_charts", return_value=(None, None, None))
    def test_selecting_proper_reward_prior_resets_both_controls(
        self, _render_charts, _render_movement
    ):
        existing_session = init_session(posterior_model="pooled")
        selected = select_reward_prior(
            ModelConfig(
                0.99, "pooled", 0, True, False, 0.1, 0.0, 0, 1.0, 1.0, 1.0, True, 0.2
            ),
            existing_session,
        )
        session = selected[0]
        self.assertEqual(selected[-2:], (0.01, 0.01))
        self.assertTrue(session["agent"].proper_reward_prior)
        self.assertEqual(session["agent"].reward_prior_std, 0.01)
        self.assertEqual(session["agent"].reward_prior_kappa, 0.01)

        edited, *_ = update_flag_state(
            ModelConfig(
                0.99, "pooled", 0, True, False, 0.03, 0.0, 0, 1.0, 1.0, 1.0, True, 0.04
            ),
            session,
        )
        self.assertEqual(edited["agent"].reward_prior_std, 0.03)
        self.assertEqual(edited["agent"].reward_prior_kappa, 0.04)

        legacy = select_reward_prior(
            ModelConfig(
                0.99, "pooled", 0, True, False, 0.03, 0.0, 0, 1.0, 1.0, 1.0, False, 0.04
            ),
            edited,
        )
        self.assertEqual(legacy[-2:], (0.03, 0.04))
        self.assertFalse(legacy[0]["agent"].proper_reward_prior)
        reselected = select_reward_prior(
            ModelConfig(
                0.99, "pooled", 0, True, False, 0.03, 0.0, 0, 1.0, 1.0, 1.0, True, 0.04
            ),
            legacy[0],
        )
        self.assertEqual(reselected[-2:], (0.01, 0.01))

    @patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None)
    @patch("ui.callbacks._render_current_charts", return_value=(None, None, None))
    def test_selecting_proper_reward_prior_uses_big_maze_scale(
        self, _render_charts, _render_movement
    ):
        existing_session = init_session(big_maze=True, reward_prior_std=0.03)
        selected = select_reward_prior(
            ModelConfig(
                0.995, "tabular", 0, True, False, 0.03, 0.0, 0,
                1.0, 1.0, 1.0, True, 0.2, True,
            ),
            existing_session,
        )
        self.assertEqual(selected[-2:], (0.005, 0.01))
        self.assertTrue(selected[0]["agent"].proper_reward_prior)
        self.assertEqual(selected[0]["agent"].reward_prior_std, 0.005)
        self.assertEqual(selected[0]["agent"].reward_prior_kappa, 0.01)

    @patch("ui.callbacks.render_observed_movement_heatmaps", return_value=None)
    @patch("ui.callbacks._render_current_charts", return_value=(None, None, None))
    def test_selecting_big_maze_restricts_neighbors_and_flag_choices(
        self, _render_charts, _render_movement
    ):
        existing_session = init_session(gamma=0.975)
        selected = select_big_maze(
            ModelConfig(
                0.975, "tabular", MOST_VISITED_FLAG_STATES, False, False, 0.1, 0.0, 0,
                1.0, 1.0, 1.0, False, 0.01, True, "psrl", 1.0,
            ),
            existing_session,
        )
        self.assertTrue(selected[0]["env"].big_maze)
        self.assertTrue(selected[0]["env"].neighbors_only)
        self.assertEqual(selected[0]["gamma"], 0.995)
        self.assertEqual(selected[0]["agent"].gamma, 0.995)
        self.assertEqual(selected[0]["agent"].reward_prior_std, 0.005)
        self.assertEqual(selected[-4:-1], (0.995, 0.005, 0.1))
        self.assertTrue(selected[-6]["value"])
        self.assertFalse(selected[-6]["interactive"])
        self.assertEqual(selected[-5]["value"], 0)
        self.assertNotIn(MOST_VISITED_FLAG_STATES, [value for _, value in selected[-5]["choices"]])
        self.assertEqual(_render_charts.call_args.args[2], 0)

        fixed = select_big_maze(
            ModelConfig(
                0.985, "tabular", 3, True, False, 0.03, 0.0, 0,
                1.0, 1.0, 1.0, False, 0.01, True, "psrl", 1.0, True,
            ),
            selected[0], selected[-2],
        )
        self.assertEqual(fixed[-5]["value"], 3)
        self.assertEqual(fixed[-4:-1], (0.985, 0.03, 0.1))
        self.assertEqual(fixed[0]["agent"].gamma, 0.985)
        self.assertEqual(fixed[0]["agent"].reward_prior_std, 0.03)

        standard = select_big_maze(
            ModelConfig(
                0.985, "tabular", 3, True, False, 0.03, 0.0, 0,
                1.0, 1.0, 1.0, False, 0.01, False, "psrl", 1.0, False,
            ),
            fixed[0], fixed[-2],
        )
        self.assertFalse(standard[0]["env"].big_maze)
        self.assertEqual(standard[0]["gamma"], 0.99)
        self.assertEqual(standard[0]["agent"].gamma, 0.99)
        self.assertEqual(standard[0]["agent"].reward_prior_std, 0.1)
        self.assertEqual(standard[-4:-1], (0.99, 0.1, None))
        self.assertTrue(standard[-6]["interactive"])
        self.assertEqual(standard[-5]["value"], 3)
        self.assertIn(MOST_VISITED_FLAG_STATES, [value for _, value in standard[-5]["choices"]])

    def test_shared_observed_effect_pools_across_states(self):
        env = DeardenMazeEnv(slip_prob=0.0)
        agent = PooledStrensBayesianDP(
            env,
            exception_probability=1e-8,
        )
        examples: dict[tuple[int, tuple[int, ...]], tuple[int, int]] = {}
        selected = None
        for state, action, slot in zip(*np.nonzero(agent.effect_mask)):
            if not agent._fixed_modal_support(action)[state]:
                continue
            effect = tuple(int(value) for value in agent.effects[state, action, slot])
            key = (action, effect)
            if key in examples:
                first_state, first_slot = examples[key]
                if state != first_state:
                    selected = (
                        first_state,
                        state,
                        action,
                        first_slot,
                        slot,
                    )
                    break
            else:
                examples[key] = (state, slot)
        self.assertIsNotNone(selected)
        first_state, second_state, action, first_slot, second_slot = selected
        effect = agent.effects[first_state, action, first_slot].copy()
        successor = env.state_space.apply_effect(
            env.states[first_state],
            tuple(int(value) for value in effect),
        )
        second_successor = env.state_space.apply_effect(
            env.states[second_state],
            tuple(int(value) for value in effect),
        )
        for _ in range(100):
            agent.update_model(env.states[first_state], action, successor, 0.0)
            agent.update_model(env.states[second_state], action, second_successor, 0.0)

        probabilities, _ = agent.sample_mdp(np.random.default_rng(42))

        self.assertFalse(agent.exception_assignments[first_state, action])
        self.assertFalse(agent.exception_assignments[second_state, action])
        self.assertGreater(probabilities[first_state, action, first_slot], 0.5)
        np.testing.assert_allclose(
            probabilities[first_state, action, first_slot],
            probabilities[second_state, action, second_slot],
        )

    def test_sampled_and_posterior_mean_rows_are_normalized(self):
        agent = PooledStrensBayesianDP(DeardenMazeEnv())

        sampled_probabilities, _ = agent.sample_mdp(np.random.default_rng(7))
        mean_probabilities, _ = agent.posterior_mean_mdp()

        np.testing.assert_allclose(
            np.sum(sampled_probabilities, axis=2),
            1.0,
        )
        np.testing.assert_allclose(
            np.sum(mean_probabilities, axis=2),
            1.0,
        )
        self.assertTrue(np.all(sampled_probabilities[~agent.effect_mask] == 0.0))
        self.assertTrue(np.all(mean_probabilities[~agent.effect_mask] == 0.0))

    def test_action_transition_means_render_in_the_heatmap_layout(self):
        agent = PooledStrensBayesianDP(DeardenMazeEnv())

        action_means = agent.pooled_action_transition_means()
        heatmap = render_observed_movement_heatmaps(agent)

        self.assertEqual(len(action_means), agent.env.act_dim)
        for means in action_means:
            self.assertAlmostEqual(sum(means.values()), 1.0)
        self.assertEqual(heatmap.shape, (1560, 720, 3))

    def test_exception_location_counts_include_only_observed_active_pairs(self):
        env = DeardenMazeEnv(include_wall_states=True)
        agent = PooledStrensBayesianDP(env)
        location = env.start
        wall = next(iter(env.walls))
        for flag_mask in range(env.FLAG_STATE_COUNT):
            state = env.state_from_flag_mask(*location, flag_mask)
            index = env.pos_to_idx(state)
            agent.exception_assignments[index, 0] = True
            agent.update_model(state, 0, env.idx_to_pos(env.successors[index][0][0]), 0.0)
        state = env.state_from_flag_mask(*wall, 0)
        index = env.pos_to_idx(state)
        agent.exception_assignments[index, 1] = True
        agent.update_model(state, 1, env.idx_to_pos(env.successors[index][1][0]), 0.0)
        agent.update_model(state, 1, env.idx_to_pos(env.successors[index][1][0]), 0.0)
        agent.exception_assignments[index, 2] = True
        agent.update_model(state, 3, env.idx_to_pos(env.successors[index][3][0]), 0.0)

        counts = _exception_location_counts(agent)

        self.assertEqual(counts[0, *location], 8)
        self.assertEqual(counts[1, *wall], 1)
        self.assertEqual(counts[2, *wall], 0)
        self.assertEqual(counts[3, *wall], 1)
        self.assertEqual(int(counts.sum()), 10)

    def test_exception_heatmaps_average_active_pairs_per_action(self):
        env = DeardenMazeEnv()
        agent = PooledStrensBayesianDP(env)
        first = env.start_state
        second = env.state_from_flag_mask(*env.start, 1)
        first_index = env.pos_to_idx(first)
        second_index = env.pos_to_idx(second)
        agent.update_model(first, 0, first, 0.0)
        agent.update_model(second, 0, second, 0.0)
        agent.update_model(second, 0, second, 0.0)
        agent.exception_assignments[:] = False
        agent.exception_assignments[first_index, 0] = True
        agent.exception_assignments[second_index, 0] = True
        agent.exception_assignments[first_index, 1] = True

        with patch("visualization.rendering._render_action_heatmaps") as render:
            render_exception_action_transition_heatmaps(agent)

        args, kwargs = render.call_args
        movement, resets = args[:2]
        self.assertAlmostEqual(movement[0, 1, 1], (2 / 3 + 3 / 4) / 2)
        self.assertAlmostEqual(movement[1, 1, 1], 0.5)
        self.assertAlmostEqual(float(np.sum(movement[0]) + resets[0]), 1.0)
        self.assertIn("exceptions: 2", kwargs["panel_details"][0])
        self.assertIn("exceptions: 1", kwargs["panel_details"][1])
        self.assertIn("exceptions: 0, mean: n/a", kwargs["panel_details"][2])
        np.testing.assert_array_equal(kwargs["available"], [True, True, False, False])

    def test_pooled_heatmaps_count_non_exception_pairs_per_action(self):
        agent = PooledStrensBayesianDP(DeardenMazeEnv())
        agent.exception_assignments[:] = False
        agent.exception_assignments[:2, 0] = True
        agent.exception_assignments[:, 1] = True
        agent.exception_assignments[0, 3] = True

        with patch("visualization.rendering._render_action_heatmaps") as render:
            render_pooled_action_transition_heatmaps(agent)

        details = render.call_args.kwargs["panel_details"]
        count = agent.env.n_states
        self.assertIn(f"pooled: {count - 2},", details[0])
        self.assertIn("pooled: 0,", details[1])
        self.assertIn(f"pooled: {count},", details[2])
        self.assertIn(f"pooled: {count - 1},", details[3])
        self.assertTrue(all("reset mean:" in detail for detail in details))

    def test_exception_heatmap_keeps_reset_probability_separate(self):
        env = DeardenMazeEnv()
        agent = PooledStrensBayesianDP(env)
        agent.exception_assignments[:] = False
        goal = env.state_from_flag_mask(*env.goal, 0)
        goal_index = env.pos_to_idx(goal)
        agent.exception_assignments[goal_index, 2] = True

        with patch("visualization.rendering._render_action_heatmaps") as render:
            render_exception_action_transition_heatmaps(agent)

        movement, resets = render.call_args.args[:2]
        self.assertEqual(resets[2], 1.0)
        self.assertEqual(float(np.sum(movement[2])), 0.0)
        self.assertIn("exceptions: 1, reset: 1.00", render.call_args.kwargs["panel_details"][2])

    def test_prior_parameters_are_validated(self):
        env = DeardenMazeEnv()

        with self.assertRaises(ValueError):
            PooledStrensBayesianDP(env, alpha_shared=0.0)
        with self.assertRaises(ValueError):
            PooledStrensBayesianDP(env, alpha_specific=-1.0)
        with self.assertRaises(ValueError):
            PooledStrensBayesianDP(env, exception_probability=1.0)
        with self.assertRaises(ValueError):
            PooledStrensBayesianDP(env, gibbs_cycles=0)


if __name__ == "__main__":
    unittest.main()
