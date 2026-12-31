from __future__ import annotations

import math
import numpy as np

from environments.protocol import Environment
from planning.value_iteration import DP_MAX_ITERATIONS, DP_TOLERANCE, solve_dp_kernel

DEFAULT_ZERO_REWARD_PROBABILITY = 0.0
REWARD_REPORT_THRESHOLD = 0.5
ACTION_LETTERS = "UDLR"


def compact_state_action(
    values: tuple[int, ...],
    mask: tuple[bool, ...] | None = None,
) -> str:
    """Format (*state, action) as e.g. "16***;U"; unused inputs show as "*"."""
    if mask is None:
        mask = (True,) * len(values)
    parts = [
        str(value) if used else "*"
        for value, used in zip(values[:-1], mask[:-1])
    ]
    separator = "," if any(len(part) > 1 for part in parts) else ""
    action = ACTION_LETTERS[values[-1]] if mask[-1] else "*"
    return f"{separator.join(parts)};{action}"
DEFAULT_REWARD_PRIOR_STD = 0.1
DEFAULT_REWARD_PRIOR_KAPPA = 0.01
DEFAULT_TRANSITION_CONCENTRATION = 1.0


class StrensBayesianDP:
    """Bayesian DP with sparse transitions and configurable reward priors."""

    REWARD_PRIOR_MEAN = 0.0

    def __init__(
        self,
        env: Environment,
        gamma: float = 0.99,
        reward_prior_std: float = DEFAULT_REWARD_PRIOR_STD,
        zero_reward_probability: float = DEFAULT_ZERO_REWARD_PROBABILITY,
        transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
        proper_reward_prior: bool = False,
        reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    ):
        if not math.isfinite(reward_prior_std) or reward_prior_std <= 0.0:
            raise ValueError("reward_prior_std must be greater than 0.")
        if not math.isfinite(zero_reward_probability) or not (
            0.0 <= zero_reward_probability <= 1.0
        ):
            raise ValueError("zero_reward_probability must be between 0 and 1.")
        if not math.isfinite(transition_concentration) or transition_concentration <= 0:
            raise ValueError("transition_concentration must be greater than 0.")
        if not math.isfinite(reward_prior_kappa) or reward_prior_kappa <= 0:
            raise ValueError("reward_prior_kappa must be greater than 0.")
        if proper_reward_prior and zero_reward_probability != 0.0:
            raise ValueError("The proper reward prior requires zero_reward_probability=0.")
        self.env = env
        self.gamma = float(gamma)
        self.reward_prior_std = float(reward_prior_std)
        self.zero_reward_probability = float(zero_reward_probability)
        self.transition_concentration = float(transition_concentration)
        self.proper_reward_prior = bool(proper_reward_prior)
        self.reward_prior_kappa = float(reward_prior_kappa)
        self.full_transition_prior = getattr(env, "full_transition_prior", False)
        self.reward_prior_mean = getattr(env, "reward_prior_mean", self.REWARD_PRIOR_MEAN)
        n_s = env.n_states
        n_a = env.act_dim
        max_effects = max(
            len(env.successors[s][a])
            for s in range(n_s)
            for a in range(n_a)
        )
        n_dimensions = env.state_space.n_dimensions
        self.effects = np.zeros(
            (n_s, n_a, max_effects, n_dimensions),
            dtype=np.int64,
        )
        self.effect_mask = np.zeros((n_s, n_a, max_effects), dtype=bool)
        for s in range(n_s):
            for a in range(n_a):
                successors = env.successors[s][a]
                effects = [
                    env.state_space.effect_between(
                        env.states[s], env.states[successor]
                    )
                    for successor in successors
                ]
                self.effects[s, a, :len(effects)] = effects
                self.effect_mask[s, a, :len(effects)] = True
        self.effect_successors = self._effect_successor_indices()

        self.effect_counts = np.zeros(self.effect_mask.shape, dtype=np.float64)
        self.observed_effect_counts_by_action: dict[
            int,
            dict[tuple[int, ...], int],
        ] = {
            action: {} for action in range(n_a)
        }
        self.observed_movement_counts_by_action = {
            action: np.zeros((3, 3), dtype=np.int64)
            for action in range(n_a)
        }
        self.observed_reset_counts_by_action = {
            action: 0 for action in range(n_a)
        }
        self.r_counts = np.zeros((n_s, n_a), dtype=np.float64)
        self.r_sums = np.zeros((n_s, n_a), dtype=np.float64)
        self.r_sums_sq = np.zeros((n_s, n_a), dtype=np.float64)
        self.last_solve_converged = True
        self.last_solve_iterations = 0
        self._last_value_estimate: np.ndarray | None = None

    def _effect_successor_indices(self) -> np.ndarray:
        successors = np.empty(self.effect_mask.shape, dtype=np.int32)
        for state_index, action, effect_index in np.ndindex(self.effect_mask.shape):
            state = self.env.states[state_index]
            effect = self.effects[state_index, action, effect_index]
            successor = self.env.state_space.apply_effect(
                state,
                effect,
            )
            successors[state_index, action, effect_index] = self.env.pos_to_idx(
                successor
            )
        return successors

    def update_model(
        self,
        state: tuple[int, ...],
        action: int,
        next_state: tuple[int, ...],
        reward: float,
        goal_reached: bool = False,
    ) -> None:
        s = self.env.pos_to_idx(state)
        a = int(action)
        effect = self.env.state_space.effect_between(state, next_state)
        slots = np.flatnonzero(
            self.effect_mask[s, a]
            & np.all(self.effects[s, a] == effect, axis=1)
        )
        if not len(slots):
            raise ValueError(
                f"Observed transition {state} --{action}--> {next_state} "
                f"with effect {effect} is outside the maze topology."
            )
        observed_delta = effect
        is_reset = goal_reached or (
            state[:2] == self.env.goal
            and next_state == self.env.start_state
        )
        # a 1-D state is a single row
        if len(state) == 1:
            row_delta, col_delta = 0, next_state[0] - state[0]
        else:
            row_delta = next_state[0] - state[0]
            col_delta = next_state[1] - state[1]
        if not is_reset and not getattr(self.env, "allow_arbitrary_movement", False) and not (
            -1 <= row_delta <= 1 and -1 <= col_delta <= 1
        ):
            raise ValueError(
                f"Observed movement {state} --> {next_state} is outside "
                "the 3-by-3 movement support."
            )

        self.effect_counts[s, a, slots[0]] += 1.0
        action_effect_counts = self.observed_effect_counts_by_action[a]
        action_effect_counts[observed_delta] = (
            action_effect_counts.get(observed_delta, 0) + 1
        )
        if is_reset:
            self.observed_reset_counts_by_action[a] += 1
        elif -1 <= row_delta <= 1 and -1 <= col_delta <= 1:
            self.observed_movement_counts_by_action[a][
                row_delta + 1,
                col_delta + 1,
            ] += 1
        self.r_counts[s, a] += 1.0
        self.r_sums[s, a] += float(reward)
        self.r_sums_sq[s, a] += float(reward) ** 2

    def _mean_rewards(self) -> np.ndarray:
        if self.proper_reward_prior:
            return (
                self.r_sums + self.reward_prior_kappa * self.reward_prior_mean
            ) / (self.r_counts + self.reward_prior_kappa)
        means = np.zeros_like(self.r_sums)
        observed = self.r_counts > 0
        means[observed] = self.r_sums[observed] / self.r_counts[observed]
        return means

    def _sample_rewards(self, rng: np.random.Generator) -> np.ndarray:
        if self.proper_reward_prior:
            counts = self.r_counts
            kappa = self.reward_prior_kappa + counts
            means = self._mean_rewards()
            sample_means = np.divide(
                self.r_sums, counts,
                out=np.zeros_like(self.r_sums), where=counts > 0,
            )
            squared_deviations = np.maximum(
                self.r_sums_sq - counts * sample_means**2, 0.0
            )
            beta = 0.5 * (
                self.reward_prior_std**2 + squared_deviations
                + self.reward_prior_kappa * counts / kappa
                * (sample_means - self.reward_prior_mean)**2
            )
            precision_gamma = rng.gamma(1.0 + counts / 2.0, scale=1.0)
            return rng.normal(means, np.sqrt(beta / (precision_gamma * kappa)))

        means = self._mean_rewards()
        samples = np.empty_like(means)
        unobserved = self.r_counts == 0
        unobserved_count = int(np.sum(unobserved))
        zero_draws = rng.random(unobserved_count) < self.zero_reward_probability
        unobserved_samples = np.zeros(unobserved_count, dtype=np.float64)
        nonzero_draws = ~zero_draws
        if np.any(nonzero_draws):
            sample_count = int(np.sum(nonzero_draws))
            if self.zero_reward_probability > 0.0:
                unobserved_samples[nonzero_draws] = rng.normal(
                    self.reward_prior_mean,
                    self.reward_prior_std,
                    size=sample_count,
                )
            else:
                # For psi = 1/sigma, the paper prior gives psi^2 ~ Gamma(1, 2/sigma_0^2).
                prior_precision_squared = rng.gamma(
                    shape=1.0,
                    scale=2.0 / self.reward_prior_std**2,
                    size=sample_count,
                )
                prior_sigma = 1.0 / np.sqrt(prior_precision_squared)
                unobserved_samples[nonzero_draws] = rng.normal(
                    self.reward_prior_mean,
                    prior_sigma,
                )
        samples[unobserved] = unobserved_samples

        observed = ~unobserved
        if np.any(observed):
            counts = self.r_counts[observed]
            sample_means = means[observed]
            sample_variances = np.maximum(
                self.r_sums_sq[observed] / counts - sample_means**2,
                0.0,
            )
            precision_gamma = rng.gamma(counts / 2.0, scale=1.0)
            precision = np.sqrt(
                2.0
                * precision_gamma
                / (counts * sample_variances + self.reward_prior_std**2)
            )
            sigma = 1.0 / precision
            samples[observed] = rng.normal(
                sample_means,
                sigma / np.sqrt(counts),
            )
        return samples

    def _reward_posterior_mean(self) -> np.ndarray:
        if self.proper_reward_prior or not hasattr(self.env, "reward_prior_mean"):
            return self._mean_rewards()
        means = np.full_like(
            self.r_sums, (1.0 - self.zero_reward_probability) * self.reward_prior_mean,
        )
        observed = self.r_counts > 0
        means[observed] = self.r_sums[observed] / self.r_counts[observed]
        return means

    def _reward_report(self, sampled_rewards: np.ndarray) -> str:
        observed_means = np.divide(
            self.r_sums, self.r_counts,
            out=np.zeros_like(self.r_sums), where=self.r_counts > 0,
        )
        dimension_names = ", ".join(self.env.state_space.dimension_names)
        lines = [
            "Sampled rewards use the state-action specific Strens model. "
            f"Notation: <{dimension_names}>;<action U/D/L/R>.\n"
            f"State-actions observed: {int(np.sum(self.r_counts > 0))} of "
            f"{self.r_counts.size}; showing those with a sampled mean > "
            f"{REWARD_REPORT_THRESHOLD:g}."
        ]
        for state_index, action in zip(
            *np.nonzero(sampled_rewards > REWARD_REPORT_THRESHOLD)
        ):
            state = self.env.states[int(state_index)]
            lines.append(
                f"{compact_state_action((*state, int(action)))}"
                f" | #obs={int(self.r_counts[state_index, action])}"
                f" | obs μ={observed_means[state_index, action]:.3g}"
                f" | samp μ={sampled_rewards[state_index, action]:.3g}"
            )
        return "\n".join(lines)

    def sample_mdp_with_reward_report(
        self,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        p_model, r_model = self.sample_mdp(rng)
        return p_model, r_model, self._reward_report(r_model)

    def sample_mdp(
        self,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        counts = self.effect_counts
        if self.full_transition_prior:
            return self._sample_full_transitions(rng, self.transition_concentration), self._sample_rewards(rng)
        observed = self.effect_mask & (counts > 0)
        unseen = self.effect_mask & ~observed
        unseen_count = np.sum(unseen, axis=2)

        selection_keys = rng.random(counts.shape)
        selection_keys[~unseen] = np.inf
        selected_slots = np.argmin(selection_keys, axis=2)
        has_unseen = unseen_count > 0
        new_effect = np.zeros_like(self.effect_mask)
        rows, actions = np.nonzero(has_unseen)
        new_effect[rows, actions, selected_slots[rows, actions]] = True
        active = observed | new_effect

        weights = np.zeros_like(counts)
        weights[active] = rng.gamma(
            counts[active] + self.transition_concentration, scale=1.0
        )
        p_model = weights / np.sum(weights, axis=2, keepdims=True)
        return p_model, self._sample_rewards(rng)

    @staticmethod
    def _normalize_full_transition_weights(weights: np.ndarray, mask: np.ndarray) -> np.ndarray:
        probabilities = np.zeros_like(weights)
        totals = np.sum(weights, axis=-1, keepdims=True)
        np.divide(weights, totals, out=probabilities, where=mask & (totals > 0))
        if np.any(mask & (probabilities == 0)):
            probabilities[mask & (probabilities == 0)] = np.finfo(float).tiny
            probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
        return probabilities

    def _sample_full_transitions(self, rng: np.random.Generator, concentration: float) -> np.ndarray:
        mask = self.effect_mask
        weights = np.zeros_like(self.effect_counts)
        weights[mask] = rng.gamma(self.effect_counts[mask] + concentration, scale=1.0)
        if not np.all(np.isfinite(weights)):
            raise FloatingPointError("Full transition weights are not finite.")
        empty = np.sum(weights, axis=-1) == 0
        if np.any(empty):
            for state, action in zip(*np.nonzero(empty)):
                slots = np.flatnonzero(mask[state, action])
                weights[state, action, slots[rng.integers(len(slots))]] = 1.0
        return self._normalize_full_transition_weights(weights, mask)

    def _full_transition_mean(self, concentration: float) -> np.ndarray:
        return self._normalize_full_transition_weights(
            (self.effect_counts + concentration) * self.effect_mask, self.effect_mask,
        )

    def posterior_mean_mdp(self) -> tuple[np.ndarray, np.ndarray]:
        counts = self.effect_counts
        if self.full_transition_prior:
            return self._full_transition_mean(self.transition_concentration), self._reward_posterior_mean()
        observed = self.effect_mask & (counts > 0)
        unseen = self.effect_mask & ~observed
        unseen_count = np.sum(unseen, axis=2, keepdims=True)
        support_size = np.sum(observed, axis=2, keepdims=True) + (unseen_count > 0)
        denominator = (
            np.sum(counts, axis=2, keepdims=True)
            + support_size * self.transition_concentration
        )

        p_mean = np.zeros_like(counts)
        observed_probabilities = np.divide(
            counts + self.transition_concentration,
            denominator,
            out=np.zeros_like(counts),
            where=observed & (denominator > 0),
        )
        unseen_probabilities = np.divide(
            self.transition_concentration,
            unseen_count * denominator,
            out=np.zeros_like(counts),
            where=unseen & (denominator > 0),
        )
        p_mean[observed] = observed_probabilities[observed]
        p_mean[unseen] = unseen_probabilities[unseen]
        return p_mean, self._reward_posterior_mean()

    def solve_dp(
        self,
        p_model: np.ndarray,
        r_model: np.ndarray,
        tol: float = DP_TOLERANCE,
        max_iters: int = DP_MAX_ITERATIONS,
        *,
        successors: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        planning_tolerance = getattr(self.env, "planning_tolerance", None)
        if planning_tolerance is not None:
            tol = min(tol, planning_tolerance)
            if 0 < self.gamma < 1 and tol > 0 and max_iters == DP_MAX_ITERATIONS:
                max_iters = max(max_iters, math.ceil(math.log(tol) / math.log(self.gamma)) + 1000)
        effect_successors = self.effect_successors if successors is None else successors
        if p_model.shape != effect_successors.shape:
            p_model = np.broadcast_to(p_model, effect_successors.shape)
        if r_model.shape != effect_successors.shape[:2]:
            r_model = np.broadcast_to(r_model, effect_successors.shape[:2])
        if self._last_value_estimate is None:
            values = np.zeros(self.env.n_states, dtype=np.float64)
        else:
            values = self._last_value_estimate.copy()
        values, q_table, self.last_solve_iterations, self.last_solve_converged = (
            solve_dp_kernel(
                p_model,
                r_model,
                effect_successors,
                values,
                self.gamma,
                tol,
                max_iters,
            )
        )
        self._last_value_estimate = values.copy()
        return values, q_table

    def stationary_state_occupancy(
        self,
        p_model: np.ndarray,
        q_table: np.ndarray,
    ) -> np.ndarray:
        """Return long-run occupancy from the environment start state."""
        policy = np.argmax(q_table, axis=1)
        states = np.arange(self.env.n_states)
        successor_indices = self.effect_successors[states, policy]
        successor_probabilities = p_model[states, policy]

        transition_matrix = np.zeros(
            (self.env.n_states, self.env.n_states),
            dtype=np.float64,
        )
        for state in states:
            np.add.at(
                transition_matrix[state],
                successor_indices[state],
                successor_probabilities[state],
            )

        adjacency = [
            np.flatnonzero(transition_matrix[state] > 0.0).tolist()
            for state in states
        ]
        discovery_indices = np.full(self.env.n_states, -1, dtype=np.int64)
        low_links = np.zeros(self.env.n_states, dtype=np.int64)
        stack: list[int] = []
        on_stack = np.zeros(self.env.n_states, dtype=bool)
        components: list[list[int]] = []
        next_discovery_index = 0

        for root in states:
            if discovery_indices[root] != -1:
                continue
            state = int(root)
            discovery_indices[state] = low_links[state] = next_discovery_index
            next_discovery_index += 1
            stack.append(state)
            on_stack[state] = True
            traversal = [(state, iter(adjacency[state]))]
            while traversal:
                state, successors = traversal[-1]
                successor = next(successors, None)
                if successor is not None:
                    if discovery_indices[successor] == -1:
                        discovery_indices[successor] = low_links[successor] = (
                            next_discovery_index
                        )
                        next_discovery_index += 1
                        stack.append(successor)
                        on_stack[successor] = True
                        traversal.append((successor, iter(adjacency[successor])))
                    elif on_stack[successor]:
                        low_links[state] = min(
                            low_links[state], discovery_indices[successor]
                        )
                    continue

                if low_links[state] == discovery_indices[state]:
                    component = []
                    while True:
                        member = stack.pop()
                        on_stack[member] = False
                        component.append(member)
                        if member == state:
                            break
                    components.append(component)
                traversal.pop()
                if traversal:
                    parent = traversal[-1][0]
                    low_links[parent] = min(low_links[parent], low_links[state])

        component_ids = np.empty(self.env.n_states, dtype=np.int64)
        for component_id, component in enumerate(components):
            component_ids[component] = component_id
        recurrent_components = [
            component
            for component_id, component in enumerate(components)
            if all(
                component_ids[successor] == component_id
                for state in component
                for successor in adjacency[state]
            )
        ]
        recurrent_states = {
            state for component in recurrent_components for state in component
        }
        transient_states = np.asarray(
            [state for state in states if state not in recurrent_states],
            dtype=np.int64,
        )
        initial_state = self.env.pos_to_idx(self.env.start_state)
        recurrent_weights = np.zeros(len(recurrent_components), dtype=np.float64)
        if initial_state in recurrent_states:
            recurrent_weights[
                next(
                    index
                    for index, component in enumerate(recurrent_components)
                    if initial_state in component
                )
            ] = 1.0
        else:
            transient_matrix = transition_matrix[
                np.ix_(transient_states, transient_states)
            ]
            absorption_matrix = np.column_stack(
                [
                    np.sum(
                        transition_matrix[
                            np.ix_(transient_states, component)
                        ],
                        axis=1,
                    )
                    for component in recurrent_components
                ]
            )
            absorption_probabilities = np.linalg.solve(
                np.eye(len(transient_states)) - transient_matrix,
                absorption_matrix,
            )
            initial_row = int(np.flatnonzero(transient_states == initial_state)[0])
            recurrent_weights = absorption_probabilities[initial_row]

        occupancy = np.zeros(self.env.n_states, dtype=np.float64)
        for weight, component in zip(recurrent_weights, recurrent_components):
            component_states = np.asarray(component, dtype=np.int64)
            component_transition = transition_matrix[
                np.ix_(component_states, component_states)
            ]
            system = component_transition.T - np.eye(len(component_states))
            system[-1, :] = 1.0
            right_hand_side = np.zeros(len(component_states), dtype=np.float64)
            right_hand_side[-1] = 1.0
            component_occupancy = np.linalg.solve(system, right_hand_side)
            occupancy[component_states] += weight * component_occupancy

        if np.any(occupancy < -1e-10):
            raise RuntimeError("Stationary state occupancy has negative probabilities.")
        occupancy = np.maximum(occupancy, 0.0)
        total = float(np.sum(occupancy))
        if not math.isfinite(total) or total <= 0.0:
            raise RuntimeError("Stationary state occupancy could not be normalized.")
        occupancy /= total
        residual = float(
            np.max(np.abs(transition_matrix.T @ occupancy - occupancy))
        )
        if residual > 1e-8:
            raise RuntimeError(
                f"Stationary state occupancy residual is too large: {residual:g}."
            )
        return occupancy
