from __future__ import annotations

import math
import numpy as np

from environment import DeardenMazeEnv

DEFAULT_ZERO_REWARD_PROBABILITY = 0.0
DEFAULT_REWARD_PRIOR_STD = 0.1
DP_TOLERANCE = 1e-2
DP_MAX_ITERATIONS = 1_000


class StrensBayesianDP:
    """Bayesian DP with sparse transitions and configurable reward priors."""

    REWARD_PRIOR_MEAN = 0.0
    def __init__(
        self,
        env: DeardenMazeEnv,
        gamma: float = 0.99,
        zero_reward_probability: float = DEFAULT_ZERO_REWARD_PROBABILITY,
        reward_prior_std: float = DEFAULT_REWARD_PRIOR_STD,
    ):
        if not math.isfinite(zero_reward_probability) or not (
            0.0 <= zero_reward_probability <= 1.0
        ):
            raise ValueError("zero_reward_probability must be between 0 and 1.")
        if not math.isfinite(reward_prior_std) or reward_prior_std <= 0.0:
            raise ValueError("reward_prior_std must be greater than 0.")
        self.env = env
        self.gamma = float(gamma)
        self.zero_reward_probability = float(zero_reward_probability)
        self.reward_prior_std = float(reward_prior_std)
        n_s = env.n_states
        n_a = env.act_dim
        max_successors = max(
            len(env.successors[s][a])
            for s in range(n_s)
            for a in range(n_a)
        )
        self.successor_indices = np.zeros((n_s, n_a, max_successors), dtype=np.int32)
        self.successor_mask = np.zeros((n_s, n_a, max_successors), dtype=bool)
        for s in range(n_s):
            for a in range(n_a):
                successors = env.successors[s][a]
                self.successor_indices[s, a, :len(successors)] = successors
                self.successor_mask[s, a, :len(successors)] = True
        self.wall_state_mask = np.fromiter(
            (state[:2] in env.walls for state in env.states),
            dtype=bool,
            count=n_s,
        )
        self.wall_successor_mask = self.successor_mask & self.wall_state_mask[
            self.successor_indices
        ]

        self.transition_counts = np.zeros_like(self.successor_indices, dtype=np.float64)
        self.r_counts = np.zeros((n_s, n_a), dtype=np.float64)
        self.r_sums = np.zeros((n_s, n_a), dtype=np.float64)
        self.r_sums_sq = np.zeros((n_s, n_a), dtype=np.float64)
        self.last_solve_converged = True
        self.last_solve_iterations = 0
        self._last_value_estimate: np.ndarray | None = None

    def update_model(
        self,
        state: tuple[int, int, int],
        action: int,
        next_state: tuple[int, int, int],
        reward: float,
    ) -> None:
        s = self.env.pos_to_idx(state)
        a = int(action)
        successor = self.env.pos_to_idx(next_state)
        slots = np.flatnonzero(
            self.successor_mask[s, a]
            & (self.successor_indices[s, a] == successor)
        )
        if not len(slots):
            raise ValueError(
                f"Observed transition {state} --{action}--> {next_state} "
                "is outside the maze topology."
            )
        self.transition_counts[s, a, slots[0]] += 1.0
        self.r_counts[s, a] += 1.0
        self.r_sums[s, a] += float(reward)
        self.r_sums_sq[s, a] += float(reward) ** 2

    def _mean_rewards(self) -> np.ndarray:
        means = np.full_like(self.r_sums, self.REWARD_PRIOR_MEAN)
        observed = self.r_counts > 0
        means[observed] = self.r_sums[observed] / self.r_counts[observed]
        return means

    def _sample_rewards(self, rng: np.random.Generator) -> np.ndarray:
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
                    self.REWARD_PRIOR_MEAN,
                    self.reward_prior_std,
                    size=sample_count,
                )
            else:
                # For ψ = 1/σ, the paper prior gives ψ² ~ Gamma(1, 2/σ₀²).
                prior_precision_squared = rng.gamma(
                    shape=1.0,
                    scale=2.0 / self.reward_prior_std**2,
                    size=sample_count,
                )
                prior_sigma = 1.0 / np.sqrt(prior_precision_squared)
                unobserved_samples[nonzero_draws] = rng.normal(
                    self.REWARD_PRIOR_MEAN,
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
                / (
                    counts * sample_variances
                    + self.reward_prior_std**2
                )
            )
            sigma = 1.0 / precision
            samples[observed] = rng.normal(
                sample_means,
                sigma / np.sqrt(counts),
            )
        return samples

    def sample_mdp(
        self,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        counts = self.transition_counts
        observed = self.successor_mask & (counts > 0)
        unseen = self.successor_mask & ~observed
        unseen_count = np.sum(unseen, axis=2)

        selection_keys = rng.random(counts.shape)
        selection_keys[~unseen] = np.inf
        selected_slots = np.argmin(selection_keys, axis=2)
        has_unseen = unseen_count > 0
        new_successor = np.zeros_like(self.successor_mask)
        rows, actions = np.nonzero(has_unseen)
        new_successor[rows, actions, selected_slots[rows, actions]] = True
        active = observed | new_successor

        weights = np.zeros_like(counts)
        weights[active] = rng.gamma(counts[active] + 1.0, scale=1.0)
        p_model = weights / np.sum(weights, axis=2, keepdims=True)
        return p_model, self._sample_rewards(rng)

    def wall_transition_probabilities(self, p_model: np.ndarray) -> np.ndarray:
        if p_model.shape != self.successor_indices.shape:
            raise ValueError("p_model shape does not match the successor support.")
        return np.sum(p_model * self.wall_successor_mask, axis=2)

    def posterior_mean_wall_transition_probability(
        self,
        state_index: int,
        action: int,
    ) -> float:
        counts = self.transition_counts[state_index, action]
        support = self.successor_mask[state_index, action]
        observed = support & (counts > 0)
        unseen = support & ~observed
        unseen_count = int(np.sum(unseen))
        support_size = int(np.sum(observed)) + int(unseen_count > 0)
        denominator = float(np.sum(counts)) + support_size
        wall_successors = self.wall_successor_mask[state_index, action]

        probability_mass = float(np.sum(counts[observed & wall_successors] + 1.0))
        if unseen_count:
            probability_mass += (
                float(np.sum(unseen & wall_successors)) / unseen_count
            )
        return probability_mass / denominator

    def sampled_reward_contributions_by_wall_transition(
        self,
        p_model: np.ndarray,
        r_model: np.ndarray,
    ) -> dict[str, float]:
        if p_model.shape != self.successor_indices.shape:
            raise ValueError("p_model shape does not match the successor support.")
        if r_model.shape != self.r_counts.shape:
            raise ValueError("r_model shape does not match the state-action space.")

        weighted_rewards = p_model * np.maximum(r_model, 0.0)[:, :, None]
        source_is_wall = self.wall_state_mask[:, None, None]
        non_wall_successors = self.successor_mask & ~self.wall_successor_mask
        return {
            "into_wall": float(
                np.sum(weighted_rewards * ~source_is_wall * self.wall_successor_mask)
            ),
            "between_walls": float(
                np.sum(weighted_rewards * source_is_wall * self.wall_successor_mask)
            ),
            "out_of_wall": float(
                np.sum(weighted_rewards * source_is_wall * non_wall_successors)
            ),
            "non_wall_to_non_wall": float(
                np.sum(weighted_rewards * ~source_is_wall * non_wall_successors)
            ),
        }

    def posterior_mean_mdp(self) -> tuple[np.ndarray, np.ndarray]:
        counts = self.transition_counts
        observed = self.successor_mask & (counts > 0)
        unseen = self.successor_mask & ~observed
        unseen_count = np.sum(unseen, axis=2, keepdims=True)
        support_size = np.sum(observed, axis=2, keepdims=True) + (unseen_count > 0)
        denominator = np.sum(counts, axis=2, keepdims=True) + support_size

        p_mean = np.zeros_like(counts)
        observed_probabilities = np.divide(
            counts + 1.0,
            denominator,
            out=np.zeros_like(counts),
            where=observed & (denominator > 0),
        )
        unseen_probabilities = np.divide(
            1.0,
            unseen_count * denominator,
            out=np.zeros_like(counts),
            where=unseen & (denominator > 0),
        )
        p_mean[observed] = observed_probabilities[observed]
        p_mean[unseen] = unseen_probabilities[unseen]
        return p_mean, self._mean_rewards()

    def solve_dp(
        self,
        p_model: np.ndarray,
        r_model: np.ndarray,
        tol: float = DP_TOLERANCE,
        max_iters: int = DP_MAX_ITERATIONS,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._last_value_estimate is None:
            values = np.zeros(self.env.n_states, dtype=np.float64)
        else:
            values = self._last_value_estimate.copy()
        self.last_solve_converged = False
        self.last_solve_iterations = 0
        for iteration in range(1, max_iters + 1):
            successor_values = values[self.successor_indices]
            q_table = r_model + self.gamma * np.sum(
                p_model * successor_values,
                axis=2,
            )
            next_values = np.max(q_table, axis=1)
            difference = float(np.max(np.abs(next_values - values)))
            values = next_values
            self.last_solve_iterations = iteration
            if difference < tol:
                self.last_solve_converged = True
                break

        successor_values = values[self.successor_indices]
        q_table = r_model + self.gamma * np.sum(
            p_model * successor_values,
            axis=2,
        )
        self._last_value_estimate = values.copy()
        return values, q_table

    def stationary_state_occupancy(
        self,
        p_model: np.ndarray,
        q_table: np.ndarray,
    ) -> np.ndarray:
        policy = np.argmax(q_table, axis=1)
        states = np.arange(self.env.n_states)
        successor_indices = self.successor_indices[states, policy]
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

        system = transition_matrix.T - np.eye(self.env.n_states)
        system[-1, :] = 1.0
        right_hand_side = np.zeros(self.env.n_states, dtype=np.float64)
        right_hand_side[-1] = 1.0
        occupancy = np.linalg.solve(system, right_hand_side)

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
