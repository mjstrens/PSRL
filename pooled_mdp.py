from __future__ import annotations

import math

import numpy as np
from numba import njit

from bayesian_dp import (
    DEFAULT_REWARD_PRIOR_KAPPA,
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_TRANSITION_CONCENTRATION,
    DEFAULT_ZERO_REWARD_PROBABILITY,
    StrensBayesianDP,
)
from environment import DeardenMazeEnv


@njit(cache=True)
def _count_pooled_effects(
    effect_ids: np.ndarray,
    effect_counts: np.ndarray,
    effect_mask: np.ndarray,
    exception_assignments: np.ndarray,
    fixed_support: np.ndarray,
    modal_effects: np.ndarray,
    action: int,
) -> np.ndarray:
    counts = np.zeros(len(modal_effects), dtype=np.float64)
    for state in range(effect_ids.shape[0]):
        if exception_assignments[state, action] or not fixed_support[state]:
            continue
        for slot in range(effect_ids.shape[2]):
            if effect_mask[state, action, slot]:
                effect_id = effect_ids[state, action, slot]
                if modal_effects[effect_id]:
                    counts[effect_id] += effect_counts[state, action, slot]
    return counts


@njit(cache=True)
def _assemble_sampled_transitions(
    effect_ids: np.ndarray,
    effect_mask: np.ndarray,
    exception_assignments: np.ndarray,
    shared: np.ndarray,
    specific: np.ndarray,
) -> np.ndarray:
    probabilities = specific.copy()
    for state in range(effect_ids.shape[0]):
        for action in range(effect_ids.shape[1]):
            if exception_assignments[state, action]:
                continue
            total = 0.0
            for slot in range(effect_ids.shape[2]):
                if effect_mask[state, action, slot]:
                    total += shared[action, effect_ids[state, action, slot]]
            if total > 0.0:
                for slot in range(effect_ids.shape[2]):
                    if effect_mask[state, action, slot]:
                        probabilities[state, action, slot] = (
                            shared[action, effect_ids[state, action, slot]] / total
                        )
                    else:
                        probabilities[state, action, slot] = 0.0
    return probabilities


class PooledStrensBayesianDP(StrensBayesianDP):
    """Two-level action-shared/default and state-action exception transition model."""

    DEFAULT_ALPHA_SHARED = 1.0
    DEFAULT_ALPHA_SPECIFIC = DEFAULT_TRANSITION_CONCENTRATION
    DEFAULT_EXCEPTION_PROBABILITY = 0.05
    DEFAULT_GIBBS_CYCLES = 4

    def __init__(
        self,
        env: DeardenMazeEnv,
        gamma: float = 0.99,
        reward_prior_std: float = DEFAULT_REWARD_PRIOR_STD,
        zero_reward_probability: float = DEFAULT_ZERO_REWARD_PROBABILITY,
        alpha_shared: float = DEFAULT_ALPHA_SHARED,
        alpha_specific: float = DEFAULT_ALPHA_SPECIFIC,
        exception_probability: float = DEFAULT_EXCEPTION_PROBABILITY,
        gibbs_cycles: int = DEFAULT_GIBBS_CYCLES,
        proper_reward_prior: bool = False,
        reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    ):
        super().__init__(
            env=env,
            gamma=gamma,
            reward_prior_std=reward_prior_std,
            zero_reward_probability=zero_reward_probability,
            proper_reward_prior=proper_reward_prior,
            reward_prior_kappa=reward_prior_kappa,
        )
        if not math.isfinite(alpha_shared) or alpha_shared <= 0.0:
            raise ValueError("alpha_shared must be greater than 0.")
        if not math.isfinite(alpha_specific) or alpha_specific <= 0.0:
            raise ValueError("alpha_specific must be greater than 0.")
        if not 0.0 < exception_probability < 1.0:
            raise ValueError("exception_probability must be strictly between 0 and 1.")
        if isinstance(gibbs_cycles, bool) or int(gibbs_cycles) != gibbs_cycles or gibbs_cycles < 1:
            raise ValueError("gibbs_cycles must be a positive integer.")

        self.alpha_shared = float(alpha_shared)
        self.alpha_specific = float(alpha_specific)
        self.exception_probability = float(exception_probability)
        self.gibbs_cycles = int(gibbs_cycles)
        self.exception_assignments = np.zeros(
            self.effect_mask.shape[:2],
            dtype=bool,
        )
        self._global_effect_ids = np.full(
            self.effect_mask.shape,
            -1,
            dtype=np.int32,
        )
        self._action_effects: list[tuple[tuple[int, ...], ...]] = []
        self._legal_shared_effects: list[np.ndarray] = []
        zero_flags = (0,) * max(env.state_space.n_dimensions - 2, 0)
        if env.state_space.n_dimensions == 1:
            modal_locations = ((0,), (-1,), (1,))
        else:
            modal_locations = (
                (0, 0),
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
            )
        modal_effects = tuple(
            location + zero_flags
            for location in modal_locations
        )
        self._modal_effect_ids: list[frozenset[int]] = []
        for action in range(env.act_dim):
            effects = sorted({
                tuple(int(value) for value in self.effects[state, action, slot])
                for state in range(env.n_states)
                for slot in np.flatnonzero(self.effect_mask[state, action])
            })
            effect_ids = {effect: index for index, effect in enumerate(effects)}
            self._action_effects.append(tuple(effects))
            self._modal_effect_ids.append(
                frozenset(
                    effect_ids[effect]
                    for effect in modal_effects
                    if effect in effect_ids
                )
            )
            legal_effects = np.zeros((env.n_states, len(effects)), dtype=bool)
            for state in range(env.n_states):
                for slot in np.flatnonzero(self.effect_mask[state, action]):
                    effect = tuple(
                        int(value) for value in self.effects[state, action, slot]
                    )
                    self._global_effect_ids[state, action, slot] = effect_ids[effect]
                    legal_effects[state, effect_ids[effect]] = True
            self._legal_shared_effects.append(legal_effects)

        self._fixed_modal_supports = np.ones(
            (env.n_states, env.act_dim), dtype=bool
        )
        self._modal_effect_masks = []
        for action in range(env.act_dim):
            modal_ids = sorted(self._modal_effect_ids[action])
            self._modal_effect_masks.append(
                np.isin(np.arange(len(self._action_effects[action])), modal_ids)
            )
            for modal_effect_id in modal_ids:
                self._fixed_modal_supports[:, action] &= np.any(
                    self._global_effect_ids[:, action, :] == modal_effect_id,
                    axis=1,
                )
        self.exception_assignments[:] = ~self._fixed_modal_supports
        self._exception_assignments_initialized = False

    def update_model(
        self,
        state: tuple[int, ...],
        action: int,
        next_state: tuple[int, ...],
        reward: float,
        goal_reached: bool = False,
    ) -> None:
        super().update_model(state, action, next_state, reward, goal_reached)
        if not self.exception_assignments[self.env.pos_to_idx(state), int(action)]:
            while self._mark_incompatible_exceptions(self._shared_posterior_means()):
                pass

    def reset_exception_assignments(self, rng: np.random.Generator) -> None:
        self.exception_assignments[:] = (
            rng.random(self.exception_assignments.shape) < self.exception_probability
        )
        self._exception_assignments_initialized = True

    def _fixed_modal_support(self, action: int) -> np.ndarray:
        return self._fixed_modal_supports[:, action].copy()

    def _incompatible_shared_effects(self, shared: list[np.ndarray]) -> np.ndarray:
        incompatible = np.zeros_like(self.exception_assignments)
        for action, probabilities in enumerate(shared):
            fixed_modal_support = self._fixed_modal_support(action)
            dynamic_incompatibility = np.any(
                (probabilities > 0.0) & ~self._legal_shared_effects[action],
                axis=1,
            )
            incompatible[:, action] = ~fixed_modal_support | dynamic_incompatibility
        return incompatible

    def _mark_incompatible_exceptions(self, shared: list[np.ndarray]) -> bool:
        newly_incompatible = (
            self._incompatible_shared_effects(shared) & ~self.exception_assignments
        )
        self.exception_assignments[newly_incompatible] = True
        return bool(np.any(newly_incompatible))

    def _sample_specific_parameters(
        self,
        rng: np.random.Generator,
    ) -> np.ndarray:
        observed = self.effect_mask & (self.effect_counts > 0)
        unseen = self.effect_mask & ~observed
        unseen_count = np.sum(unseen, axis=2)
        selected = rng.integers(0, np.maximum(unseen_count, 1))
        active = observed | (
            unseen & (np.cumsum(unseen, axis=2) == selected[:, :, None] + 1)
        )
        weights = np.zeros_like(self.effect_counts)
        weights[active] = rng.gamma(
            self.effect_counts[active] + self.alpha_specific, scale=1.0
        )
        totals = np.sum(weights, axis=2, keepdims=True)
        if not np.all(np.isfinite(totals) & (totals > 0.0)):
            raise FloatingPointError("Local transition weights could not be normalized.")
        return weights / totals

    def _pooled_effect_counts(self, action: int) -> np.ndarray:
        return _count_pooled_effects(
            self._global_effect_ids,
            self.effect_counts,
            self.effect_mask,
            self.exception_assignments,
            self._fixed_modal_supports[:, action],
            self._modal_effect_masks[action],
            action,
        )

    def _sample_shared_parameters(
        self,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        parameters = []
        for action in range(self.env.act_dim):
            counts = self._pooled_effect_counts(action)
            modal = self._modal_effect_masks[action]
            probabilities = np.zeros_like(counts)
            weights = rng.gamma(
                counts[modal] + self.alpha_shared,
                scale=1.0,
            )
            total = float(np.sum(weights))
            if (
                not np.all(np.isfinite(weights) & (weights > 0.0))
                or not math.isfinite(total)
                or total <= 0.0
            ):
                raise FloatingPointError(
                    "Shared transition weights could not be normalized; "
                    "alpha_shared may be too small or large."
                )
            probabilities[modal] = weights / total
            if not np.all(probabilities[modal] > 0.0):
                raise FloatingPointError(
                    "Shared transition weights could not be normalized; "
                    "alpha_shared may be too small or large."
                )
            parameters.append(probabilities)
        return parameters

    def _update_exception_assignments(
        self,
        rng: np.random.Generator,
        shared: list[np.ndarray],
        specific: np.ndarray,
    ) -> None:
        log_prior_odds = math.log(
            self.exception_probability / (1.0 - self.exception_probability)
        )
        incompatible = self._incompatible_shared_effects(shared)
        probabilities = np.full(
            self.exception_assignments.shape, self.exception_probability
        )
        for action, shared_action in enumerate(shared):
            if not np.any(shared_action > 0.0):
                continue
            observed = (
                self.effect_mask[:, action, :]
                & (self.effect_counts[:, action, :] > 0)
            )
            effect_ids = np.maximum(self._global_effect_ids[:, action, :], 0)
            local_shared = shared_action[effect_ids]
            missing = np.any(observed & (local_shared <= 0.0), axis=1)
            probabilities[missing, action] = 1.0
            evaluate = np.any(observed, axis=1) & ~missing & ~incompatible[:, action]
            active = observed & evaluate[:, None]
            local_specific = specific[:, action, :][active]
            if not np.all(np.isfinite(local_specific) & (local_specific > 0.0)):
                raise FloatingPointError("Observed local transition probability is not positive.")
            log_ratio = np.zeros_like(local_shared)
            log_ratio[active] = np.log(local_specific) - np.log(local_shared[active])
            log_odds = log_prior_odds + np.sum(
                self.effect_counts[:, action, :] * log_ratio, axis=1
            )
            probabilities[evaluate, action] = np.exp(
                -np.logaddexp(0.0, -log_odds[evaluate])
            )
        probabilities[incompatible] = 1.0
        self.exception_assignments[:] = (
            rng.random(probabilities.shape) < probabilities
        )

    def _specific_posterior_mean(self, state: int, action: int) -> np.ndarray:
        valid = self.effect_mask[state, action]
        counts = self.effect_counts[state, action]
        observed = valid & (counts > 0)
        unseen = valid & ~observed
        unseen_count = int(np.sum(unseen))
        observed_count = int(np.sum(observed))
        candidate_count = int(unseen_count > 0)
        active_count = observed_count + candidate_count
        denominator = float(np.sum(counts)) + active_count * self.alpha_specific

        probabilities = np.zeros_like(counts)
        probabilities[observed] = (
            counts[observed] + self.alpha_specific
        ) / denominator
        if unseen_count:
            probabilities[unseen] = (
                self.alpha_specific / denominator / unseen_count
            )
        return probabilities

    def _shared_posterior_means(self) -> list[np.ndarray]:
        shared_means = []
        for action in range(self.env.act_dim):
            pooled_counts = self._pooled_effect_counts(action)
            modal = self._modal_effect_masks[action]
            means = np.zeros_like(pooled_counts)
            weights = pooled_counts[modal] + self.alpha_shared
            means[modal] = weights / np.sum(weights)
            shared_means.append(means)
        return shared_means

    def _posterior_mean_row(
        self,
        state: int,
        action: int,
        shared_means: list[np.ndarray],
    ) -> np.ndarray:
        if self.exception_assignments[state, action]:
            return self._specific_posterior_mean(state, action)
        valid_slots = np.flatnonzero(self.effect_mask[state, action])
        local_shared = shared_means[action][
            self._global_effect_ids[state, action, valid_slots]
        ]
        total = float(np.sum(local_shared))
        if total > 0.0:
            row = np.zeros_like(self.effect_counts[state, action])
            row[valid_slots] = local_shared / total
            return row
        return self._specific_posterior_mean(state, action)

    def sample_mdp(
        self,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._exception_assignments_initialized:
            self.reset_exception_assignments(rng)
        for _ in range(self.gibbs_cycles):
            shared = self._sample_shared_parameters(rng)
            specific = self._sample_specific_parameters(rng)
            self._update_exception_assignments(rng, shared, specific)

        shared = self._sample_shared_parameters(rng)
        while self._mark_incompatible_exceptions(shared):
            shared = self._sample_shared_parameters(rng)
        specific = self._sample_specific_parameters(rng)
        shared_array = np.zeros(
            (self.env.act_dim, max(len(values) for values in shared)), dtype=np.float64
        )
        for action, values in enumerate(shared):
            shared_array[action, :len(values)] = values
        p_model = _assemble_sampled_transitions(
            self._global_effect_ids,
            self.effect_mask,
            self.exception_assignments,
            shared_array,
            specific,
        )

        return p_model, self._sample_rewards(rng)

    def posterior_mean_mdp(self) -> tuple[np.ndarray, np.ndarray]:
        shared_means = self._shared_posterior_means()
        p_mean = np.zeros_like(self.effect_counts)
        for state, action in np.ndindex(self.effect_counts.shape[:2]):
            p_mean[state, action] = self._posterior_mean_row(
                state,
                action,
                shared_means,
            )
        return p_mean, self._mean_rewards()

    def pooled_action_transition_means(
        self,
    ) -> list[dict[tuple[int, ...], float]]:
        shared_means = self._shared_posterior_means()
        state_means = None
        action_means = []
        for action, effects in enumerate(self._action_effects):
            means = shared_means[action].copy()
            if not np.any(means):
                if state_means is None:
                    state_means = self.posterior_mean_mdp()[0]
                means = np.zeros(len(effects), dtype=np.float64)
                for state in range(self.env.n_states):
                    for slot in np.flatnonzero(self.effect_mask[state, action]):
                        effect_id = self._global_effect_ids[state, action, slot]
                        means[effect_id] += (
                            state_means[state, action, slot] / self.env.n_states
                        )
            action_means.append(
                {
                    effect: float(means[index])
                    for index, effect in enumerate(effects)
                }
            )
        return action_means

    def exception_action_transition_means(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return exception counts and equally weighted local means per action."""
        counts = np.sum(self.exception_assignments, axis=0)
        probabilities = np.zeros_like(self.effect_counts)
        for state, action in zip(*np.nonzero(self.exception_assignments)):
            probabilities[state, action] = (
                self._specific_posterior_mean(state, action) / counts[action]
            )
        return counts, probabilities

    def posterior_mean_wall_transition_probability(
        self,
        state_index: int,
        action: int,
    ) -> float:
        shared_means = self._shared_posterior_means()
        row = self._posterior_mean_row(state_index, action, shared_means)
        return float(np.sum(row * self.wall_effect_mask[state_index, action]))
