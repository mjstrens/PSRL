from __future__ import annotations

from collections import Counter, defaultdict
import math
import threading

import numpy as np
from numba import njit

from bayesian_dp import (
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_ZERO_REWARD_PROBABILITY,
    compact_state_action,
    StrensBayesianDP,
)
from environment import DeardenMazeEnv


@njit(cache=True)
def _multiply_transition_factor_weights(
    joint_normal_weights: np.ndarray,
    theta_by_query: np.ndarray,
    candidate_codes: np.ndarray,
    normal_effect_mask: np.ndarray,
    query_states: np.ndarray,
    query_actions: np.ndarray,
) -> None:
    for query_index in range(len(query_states)):
        state_index = query_states[query_index]
        action = query_actions[query_index]
        for effect_index in range(joint_normal_weights.shape[1]):
            if normal_effect_mask[state_index, action, effect_index]:
                outcome_code = candidate_codes[
                    state_index,
                    action,
                    effect_index,
                ]
                joint_normal_weights[query_index, effect_index] *= (
                    theta_by_query[query_index, outcome_code]
                )


@njit(cache=True)
def _normalize_transition_probabilities(
    joint_normal_weights: np.ndarray,
    normal_effect_mask: np.ndarray,
    reset_probabilities: np.ndarray,
    query_states: np.ndarray,
    query_actions: np.ndarray,
    reset_effect_index: int,
) -> np.ndarray:
    probabilities = np.zeros(
        (len(query_states), joint_normal_weights.shape[1] + 1),
        dtype=np.float64,
    )
    for query_index in range(len(query_states)):
        state_index = query_states[query_index]
        action = query_actions[query_index]
        total = 0.0
        valid_effect_count = 0
        for effect_index in range(joint_normal_weights.shape[1]):
            if normal_effect_mask[state_index, action, effect_index]:
                total += joint_normal_weights[query_index, effect_index]
                valid_effect_count += 1

        if (
            valid_effect_count == 0
            or total <= 0.0
            or not math.isfinite(total)
        ):
            probabilities[query_index, reset_effect_index] = 1.0
            continue

        normal_probability = 1.0 - reset_probabilities[query_index]
        for effect_index in range(joint_normal_weights.shape[1]):
            if normal_effect_mask[state_index, action, effect_index]:
                probabilities[query_index, effect_index] = (
                    joint_normal_weights[query_index, effect_index]
                    / total
                    * normal_probability
                )
        probabilities[query_index, reset_effect_index] = (
            reset_probabilities[query_index]
        )
    return probabilities


def _logsumexp(values: list[float]) -> float:
    maximum = max(values)
    if not math.isfinite(maximum):
        return maximum
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def _sample_log_weights(
    log_weights: list[float],
    rng: np.random.Generator,
) -> int:
    maximum = max(log_weights)
    if not math.isfinite(maximum):
        raise FloatingPointError("Cannot sample from non-finite log weights.")
    weights = np.exp(np.asarray(log_weights, dtype=np.float64) - maximum)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        raise FloatingPointError("Posterior weights could not be normalized.")
    return int(rng.choice(len(log_weights), p=weights / total))


def _mask_log_prior(mask: tuple[bool, ...], probability: float) -> float:
    included = sum(mask)
    return (
        included * math.log(probability)
        + (len(mask) - included) * math.log1p(-probability)
    )


def _component_log_prior(
    default_mask: tuple[bool, ...],
    exception_mask: tuple[bool, ...],
    gates: dict[int, bool],
    pi_in: float,
    pi_exc: float,
) -> float:
    return (
        _mask_log_prior(default_mask, pi_in)
        + _mask_log_prior(exception_mask, pi_in)
        + sum(
            math.log(pi_exc if active else 1.0 - pi_exc)
            for active in gates.values()
        )
    )


def _dm_log_likelihood(
    group_ids: np.ndarray,
    outcomes: np.ndarray,
    group_count: int,
    cardinality: int,
    eta: float,
) -> float:
    if not len(group_ids):
        return 0.0

    encoded_counts = np.bincount(
        group_ids * cardinality + outcomes,
        minlength=group_count * cardinality,
    )
    counts = encoded_counts.reshape((group_count, cardinality))
    totals = np.sum(counts, axis=1)
    observed_groups = totals > 0
    counts = counts[observed_groups]
    totals = totals[observed_groups]
    nonzero_counts = counts[counts > 0]
    log_total_terms = np.fromiter(
        (math.lgamma(float(total) + cardinality * eta) for total in totals),
        dtype=np.float64,
        count=len(totals),
    )
    log_count_terms = np.fromiter(
        (math.lgamma(float(count) + eta) for count in nonzero_counts),
        dtype=np.float64,
        count=len(nonzero_counts),
    )
    return float(
        len(totals) * math.lgamma(cardinality * eta)
        - np.sum(log_total_terms)
        + np.sum(log_count_terms)
        - len(nonzero_counts) * math.lgamma(eta)
    )


class BayesianNonparametricFactoredMDP(StrensBayesianDP):
    """CRP-partitioned transition factors with the Strens state-action rewards.

    Rewards use the inherited state-action specific Strens model. The earlier
    grouped reward model lives in ``grouped_reward_model.py`` and is disabled.
    """

    DEFAULT_ALPHA_CRP = 0.5
    DEFAULT_ALPHA0 = 0.5
    DEFAULT_PI_IN = 0.05
    DEFAULT_PI_EXC = 0.05
    RESET_BETA_PRIOR = (1.0, 99.0)
    GIBBS_SWEEPS_PER_SAMPLE = 1

    def __init__(
        self,
        env: DeardenMazeEnv,
        gamma: float = 0.99,
        reward_prior_std: float = DEFAULT_REWARD_PRIOR_STD,
        zero_reward_probability: float = DEFAULT_ZERO_REWARD_PROBABILITY,
        alpha_crp: float = DEFAULT_ALPHA_CRP,
        alpha0: float = DEFAULT_ALPHA0,
        pi_in: float = DEFAULT_PI_IN,
        pi_exc: float = DEFAULT_PI_EXC,
    ):
        super().__init__(
            env=env,
            gamma=gamma,
            reward_prior_std=reward_prior_std,
            zero_reward_probability=zero_reward_probability,
        )
        self._model_lock = threading.RLock()
        if not math.isfinite(alpha_crp) or alpha_crp <= 0.0:
            raise ValueError("alpha_crp must be greater than 0.")
        if not math.isfinite(alpha0) or alpha0 <= 0.0:
            raise ValueError("alpha0 must be greater than 0.")
        if not 0.0 < pi_in < 1.0 or not 0.0 < pi_exc < 1.0:
            raise ValueError("pi_in and pi_exc must be strictly between 0 and 1.")

        self.alpha_crp = float(alpha_crp)
        self.alpha0 = float(alpha0)
        self.pi_in = float(pi_in)
        self.pi_exc = float(pi_exc)
        self.input_dimensions = env.state_space.n_dimensions + 1
        self.output_dimensions = env.state_space.n_dimensions
        self._input_masks = tuple(
            tuple(bool(mask & (1 << index)) for index in range(self.input_dimensions))
            for mask in range(1 << self.input_dimensions)
        )
        input_lower_bounds = (
            *env.state_space.lower_bounds,
            0,
        )
        input_upper_bounds = (
            *env.state_space.upper_bounds,
            env.act_dim - 1,
        )
        input_cardinalities = tuple(
            upper - lower + 1
            for lower, upper in zip(input_lower_bounds, input_upper_bounds)
        )
        self._projection_encoders: dict[
            tuple[bool, ...],
            tuple[np.ndarray, np.ndarray, np.ndarray],
        ] = {}
        for mask in self._input_masks:
            selected = tuple(
                index for index, included in enumerate(mask) if included
            )
            weights = tuple(
                math.prod(
                    input_cardinalities[dimension]
                    for dimension in selected[:position]
                )
                for position in range(len(selected))
            )
            self._projection_encoders[mask] = (
                np.asarray(selected, dtype=np.intp),
                np.asarray(
                    [input_lower_bounds[index] for index in selected],
                    dtype=np.int64,
                ),
                np.asarray(weights, dtype=np.int64),
            )

        self._base_effects = self.effects.copy()
        self._base_effect_mask = self.effect_mask.copy()
        self._base_effect_successors = self.effect_successors.copy()
        base_wall_effect_mask = self.wall_effect_mask.copy()
        self._reset_candidate_mask = self._find_reset_candidates()
        self._normal_effect_mask = (
            self._base_effect_mask & ~self._reset_candidate_mask
        )
        self.output_values = self._build_output_values()
        self._output_value_arrays = tuple(
            np.asarray(values, dtype=np.int64)
            for values in self.output_values
        )
        self._candidate_code_cache: dict[tuple[int, ...], np.ndarray] = {}

        self._reset_effect_index = self._base_effect_mask.shape[2]
        self.effects = np.zeros(
            (
                env.n_states,
                env.act_dim,
                self._reset_effect_index + 1,
                self.output_dimensions,
            ),
            dtype=np.int64,
        )
        self.effects[:, :, :self._reset_effect_index] = self._base_effects
        self.effect_mask = np.zeros(
            (env.n_states, env.act_dim, self._reset_effect_index + 1),
            dtype=bool,
        )
        self.effect_mask[:, :, :self._reset_effect_index] = self._base_effect_mask
        self.effect_mask[:, :, self._reset_effect_index] = True
        self.effect_successors = np.empty(self.effect_mask.shape, dtype=np.int32)
        self.effect_successors[:, :, :self._reset_effect_index] = (
            self._base_effect_successors
        )
        self.effect_successors[:, :, self._reset_effect_index] = env.pos_to_idx(
            env.start_state
        )
        self.wall_effect_mask = np.zeros(self.effect_mask.shape, dtype=bool)
        self.wall_effect_mask[:, :, :self._reset_effect_index] = (
            base_wall_effect_mask
        )
        self.effect_counts = np.pad(
            self.effect_counts,
            ((0, 0), (0, 0), (0, 1)),
        )

        zero_mask = tuple(False for _ in range(self.input_dimensions))
        self.output_partition = np.arange(self.output_dimensions, dtype=np.int64)
        self.transition_components = {
            output: {
                "g_def": zero_mask,
                "g_exc": zero_mask,
                "gates": {},
            }
            for output in range(self.output_dimensions)
        }
        self.reset_mask = zero_mask
        self.transition_inputs: list[tuple[int, ...]] = []
        self.transition_outputs: list[tuple[int, ...]] = []
        self.reset_inputs: list[tuple[int, ...]] = []
        self.reset_observations: list[bool] = []
        self._transition_key_cache: dict[
            tuple[bool, ...],
            tuple[int, ...],
        ] = {}
        self._transition_group_id_cache: dict[
            tuple[bool, ...],
            np.ndarray,
        ] = {}
        self._transition_group_count_cache: dict[tuple[bool, ...], int] = {}
        self._transition_code_cache: dict[tuple[int, ...], np.ndarray] = {}
        self._transition_cardinality_cache: dict[tuple[int, ...], int] = {}
        self._transition_dm_score_cache: dict[
            tuple[bytes, bytes, int, int, float],
            float,
        ] = {}
        self._data_version = 0
        self._last_sampled_theta: dict[int, tuple[dict, tuple[int, ...]]] = {}
        self._cache_version = -1
        self._transition_key_arrays: dict[tuple[bool, ...], np.ndarray] = {}
        self._transition_key_groups: dict[
            tuple[bool, ...],
            tuple[list[int], np.ndarray],
        ] = {}
        self._cached_transition_inputs = np.empty(
            (0, self.input_dimensions),
            dtype=np.int64,
        )
        self._cached_transition_outputs = np.empty(
            (0, self.output_dimensions),
            dtype=np.int64,
        )
        self._posterior_mean_wall_probabilities: dict[
            tuple[int, int],
            float,
        ] | None = None

    def __getstate__(self) -> dict:
        with self._model_lock:
            state = self.__dict__.copy()
            state.pop("_model_lock")
            return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._model_lock = threading.RLock()
        self._cache_version = -1
        self._transition_key_arrays = {}
        self._transition_key_groups = {}

    def _find_reset_candidates(self) -> np.ndarray:
        mask = np.zeros_like(self._base_effect_mask)
        for state_index, state in enumerate(self.env.states):
            for action in range(self.env.act_dim):
                reset_flags = self.env.reset_successors[state_index][action]
                mask[state_index, action, :len(reset_flags)] = reset_flags
        return mask

    def _build_output_values(self) -> tuple[tuple[int, ...], ...]:
        values = []
        for dimension in range(self.output_dimensions):
            observed_support = self._base_effects[:, :, :, dimension][
                self._normal_effect_mask
            ]
            unique_values = tuple(int(value) for value in np.unique(observed_support))
            if not unique_values:
                raise ValueError(
                    f"No normal transition outputs are supported for dimension {dimension}."
                )
            values.append(unique_values)
        return tuple(values)

    def _inputs_array(
        self,
        records: list[tuple[int, ...]],
    ) -> np.ndarray:
        if not records:
            return np.empty((0, self.input_dimensions), dtype=np.int64)
        return np.asarray(records, dtype=np.int64)

    def _project_key_array(
        self,
        inputs: np.ndarray,
        mask: tuple[bool, ...],
    ) -> np.ndarray:
        selected, lower_bounds, weights = self._projection_encoders[mask]
        if not len(selected):
            return np.zeros(len(inputs), dtype=np.int64)
        return (inputs[:, selected] - lower_bounds) @ weights

    def _project_keys(
        self,
        inputs: np.ndarray,
        mask: tuple[bool, ...],
    ) -> tuple[int, ...]:
        return tuple(self._project_key_array(inputs, mask).tolist())

    @staticmethod
    def _key_groups(
        key_array: np.ndarray,
    ) -> tuple[list[int], np.ndarray]:
        if not len(key_array):
            return [], np.empty(0, dtype=np.int64)
        unique_keys, first_seen, inverse = np.unique(
            key_array,
            return_index=True,
            return_inverse=True,
        )
        # Label groups by first appearance to match dict.fromkeys ordering.
        order = np.argsort(first_seen, kind="stable")
        relabel = np.empty(len(order), dtype=np.int64)
        relabel[order] = np.arange(len(order))
        return unique_keys[order].tolist(), relabel[inverse]

    @staticmethod
    def _active_rows(
        key_groups: tuple[list[int], np.ndarray],
        gates: dict[int, bool],
    ) -> np.ndarray:
        unique_keys, inverse = key_groups
        flags = np.fromiter(
            (gates.get(key, False) for key in unique_keys),
            dtype=bool,
            count=len(unique_keys),
        )
        return flags[inverse]

    def _sync_component_gates(
        self,
        component: dict,
        inputs: np.ndarray,
    ) -> None:
        keys = self._project_keys(inputs, component["g_exc"])
        component["gates"] = {
            key: component["gates"].get(key, False)
            for key in dict.fromkeys(keys)
        }

    def update_model(
        self,
        state: tuple[int, ...],
        action: int,
        next_state: tuple[int, ...],
        reward: float,
        goal_reached: bool = False,
    ) -> None:
        with self._model_lock:
            super().update_model(state, action, next_state, reward, goal_reached)
            inputs = (*state, int(action))
            self.reset_inputs.append(inputs)
            self.reset_observations.append(bool(goal_reached))
            if not goal_reached:
                self.transition_inputs.append(inputs)
                self.transition_outputs.append(
                    tuple(
                        int(next_value - current_value)
                        for current_value, next_value in zip(state, next_state)
                    )
                )

            self._data_version += 1
            self._posterior_mean_wall_probabilities = None
            transition_inputs = self._inputs_array(self.transition_inputs)
            for component in self.transition_components.values():
                self._sync_component_gates(component, transition_inputs)

    def _prepare_gibbs_cache(self) -> tuple[np.ndarray, np.ndarray]:
        if self._cache_version == self._data_version:
            return self._cached_transition_inputs, self._cached_transition_outputs

        transition_inputs = self._inputs_array(self.transition_inputs)
        transition_outputs = np.asarray(
            self.transition_outputs,
            dtype=np.int64,
        ).reshape((-1, self.output_dimensions))

        self._transition_key_arrays = {
            mask: self._project_key_array(transition_inputs, mask)
            for mask in self._input_masks
        }
        self._transition_key_cache = {
            mask: tuple(keys.tolist())
            for mask, keys in self._transition_key_arrays.items()
        }
        self._transition_key_groups = {
            mask: self._key_groups(keys)
            for mask, keys in self._transition_key_arrays.items()
        }
        self._transition_group_id_cache = {}
        self._transition_group_count_cache = {}
        for mask, (unique_keys, group_ids) in self._transition_key_groups.items():
            self._transition_group_id_cache[mask] = group_ids
            self._transition_group_count_cache[mask] = len(unique_keys)
        self._transition_code_cache = {}
        self._transition_cardinality_cache = {}
        self._cached_transition_inputs = transition_inputs
        self._cached_transition_outputs = transition_outputs
        self._cache_version = self._data_version
        return self._cached_transition_inputs, self._cached_transition_outputs

    def _output_codes(
        self,
        outputs: np.ndarray,
        dimensions: tuple[int, ...],
    ) -> tuple[np.ndarray, int]:
        if dimensions in self._transition_code_cache:
            return (
                self._transition_code_cache[dimensions],
                self._transition_cardinality_cache[dimensions],
            )
        cardinalities = tuple(
            len(self.output_values[dimension])
            for dimension in dimensions
        )
        cardinality = math.prod(cardinalities)
        if len(outputs) == 0:
            codes = np.empty(0, dtype=np.int64)
        else:
            value_indices = np.empty((len(outputs), len(dimensions)), dtype=np.int64)
            for column, dimension in enumerate(dimensions):
                value_indices[:, column] = np.searchsorted(
                    self._output_value_arrays[dimension],
                    outputs[:, dimension],
                )
            radices = np.asarray(
                [math.prod(cardinalities[:index]) for index in range(len(dimensions))],
                dtype=np.int64,
            )
            codes = value_indices @ radices
        self._transition_code_cache[dimensions] = codes
        self._transition_cardinality_cache[dimensions] = cardinality
        return codes, cardinality

    def _cached_transition_dm_score(
        self,
        mask: tuple[bool, ...],
        selected_rows: np.ndarray,
        output_codes: np.ndarray,
        cardinality: int,
        eta: float,
    ) -> float:
        group_ids = self._transition_group_id_cache[mask][selected_rows]
        selected_outcomes = output_codes[selected_rows]
        group_count = self._transition_group_count_cache[mask]
        cache_key = (
            group_ids.tobytes(),
            selected_outcomes.tobytes(),
            group_count,
            cardinality,
            eta,
        )
        if cache_key not in self._transition_dm_score_cache:
            self._transition_dm_score_cache[cache_key] = _dm_log_likelihood(
                group_ids,
                selected_outcomes,
                group_count,
                cardinality,
                eta,
            )
        return self._transition_dm_score_cache[cache_key]

    def _component_log_joint(
        self,
        inputs: np.ndarray,
        output_codes: np.ndarray,
        cardinality: int,
        component: dict,
        default_mask: tuple[bool, ...],
        exception_mask: tuple[bool, ...],
        gates: dict[int, bool],
        key_groups: dict[tuple[bool, ...], tuple[list[int], np.ndarray]],
        alpha0: float,
    ) -> float:
        active = self._active_rows(key_groups[exception_mask], gates)
        score = _component_log_prior(
            default_mask,
            exception_mask,
            gates,
            self.pi_in,
            self.pi_exc,
        )
        eta = alpha0 / cardinality
        if np.any(~active):
            score += self._cached_transition_dm_score(
                default_mask,
                ~active,
                output_codes,
                cardinality,
                eta,
            )
        if np.any(active):
            score += self._cached_transition_dm_score(
                exception_mask,
                active,
                output_codes,
                cardinality,
                eta,
            )
        del inputs, component
        return score

    def _project_gates(
        self,
        old_active: np.ndarray,
        new_exception_mask: tuple[bool, ...],
        key_store: tuple[dict, dict, dict],
    ) -> dict[int, bool]:
        key_cache, key_arrays, _ = key_store
        projected = {
            key: False for key in dict.fromkeys(key_cache[new_exception_mask])
        }
        if old_active.any():
            for key in set(key_arrays[new_exception_mask][old_active].tolist()):
                projected[key] = True
        return projected

    def _update_bitmasks_and_gates(
        self,
        component: dict,
        score_function,
        key_store: tuple[dict, dict, dict],
        rng: np.random.Generator,
    ) -> None:
        default_scores = [
            score_function(mask, component["g_exc"], component["gates"])
            for mask in self._input_masks
        ]
        component["g_def"] = self._input_masks[
            _sample_log_weights(default_scores, rng)
        ]

        old_active = self._active_rows(
            key_store[2][component["g_exc"]],
            component["gates"],
        )
        projected_gates = [
            self._project_gates(old_active, mask, key_store)
            for mask in self._input_masks
        ]
        exception_scores = [
            score_function(component["g_def"], mask, gates)
            for mask, gates in zip(self._input_masks, projected_gates)
        ]
        selected = _sample_log_weights(exception_scores, rng)
        component["g_exc"] = self._input_masks[selected]
        component["gates"] = projected_gates[selected]

        for key in tuple(component["gates"]):
            component["gates"][key] = False
            score_false = score_function(
                component["g_def"],
                component["g_exc"],
                component["gates"],
            )
            component["gates"][key] = True
            score_true = score_function(
                component["g_def"],
                component["g_exc"],
                component["gates"],
            )
            component["gates"][key] = bool(
                _sample_log_weights([score_false, score_true], rng)
            )

    def _sample_reset_mask(
        self,
        inputs: np.ndarray,
        reset_values: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        positive_prior, negative_prior = self.RESET_BETA_PRIOR
        log_weights = []
        resets = np.asarray(reset_values, dtype=bool)
        for mask in self._input_masks:
            key_array = self._project_key_array(inputs, mask)
            if not len(key_array):
                log_weights.append(_mask_log_prior(mask, self.pi_in))
                continue
            _, first_seen, group_ids = np.unique(
                key_array,
                return_index=True,
                return_inverse=True,
            )
            group_count = len(first_seen)
            reset_counts = np.bincount(
                group_ids[resets],
                minlength=group_count,
            ).tolist()
            total_counts = np.bincount(group_ids, minlength=group_count).tolist()
            marginal = 0.0
            for group in np.argsort(first_seen, kind="stable").tolist():
                # Preserves the original orientation: the first Beta parameter
                # pairs with the count of non-reset observations.
                positives = total_counts[group] - reset_counts[group]
                negatives = reset_counts[group]
                marginal += (
                    math.lgamma(positive_prior + positives)
                    + math.lgamma(negative_prior + negatives)
                    - math.lgamma(
                        positive_prior + negative_prior + positives + negatives
                    )
                    - math.lgamma(positive_prior)
                    - math.lgamma(negative_prior)
                    + math.lgamma(positive_prior + negative_prior)
                )
            log_weights.append(marginal + _mask_log_prior(mask, self.pi_in))
        self.reset_mask = self._input_masks[_sample_log_weights(log_weights, rng)]

    def _gibbs_sweep(self, rng: np.random.Generator) -> None:
        self._transition_dm_score_cache.clear()
        transition_inputs, transition_outputs = self._prepare_gibbs_cache()
        output_codes_by_dimension = {
            (dimension,): self._output_codes(
                transition_outputs,
                (dimension,),
            )[0]
            for dimension in range(self.output_dimensions)
        }

        for output in range(self.output_dimensions):
            old_component = int(self.output_partition[output])
            self.output_partition[output] = -1
            if not np.any(self.output_partition == old_component):
                del self.transition_components[old_component]

            active_components = list(self.transition_components)
            log_probabilities = []
            candidates: list[tuple[int, tuple[int, ...] | None]] = []
            for component_id in active_components:
                output_set = set(
                    np.flatnonzero(self.output_partition == component_id).tolist()
                )
                component = self.transition_components[component_id]
                output_dimensions = tuple(sorted(output_set | {output}))
                joint_codes, cardinality = self._output_codes(
                    transition_outputs,
                    output_dimensions,
                )
                joint_score = self._component_log_joint(
                    transition_inputs,
                    joint_codes,
                    cardinality,
                    component,
                    component["g_def"],
                    component["g_exc"],
                    component["gates"],
                    self._transition_key_groups,
                    self.alpha0,
                )
                current_dimensions = tuple(sorted(output_set))
                if current_dimensions:
                    current_codes, current_cardinality = self._output_codes(
                        transition_outputs,
                        current_dimensions,
                    )
                    current_score = self._component_log_joint(
                        transition_inputs,
                        current_codes,
                        current_cardinality,
                        component,
                        component["g_def"],
                        component["g_exc"],
                        component["gates"],
                        self._transition_key_groups,
                        self.alpha0,
                    )
                else:
                    current_score = 0.0
                log_probabilities.append(
                    math.log(len(output_set)) + joint_score - current_score
                )
                candidates.append((component_id, None))

            new_scores = []
            for mask in self._input_masks:
                gate_keys = dict.fromkeys(
                    self._transition_key_cache[mask]
                )
                new_component = {
                    "g_def": mask,
                    "g_exc": mask,
                    "gates": {key: False for key in gate_keys},
                }
                codes = output_codes_by_dimension[(output,)]
                cardinality = len(self.output_values[output])
                new_scores.append(
                    self._component_log_joint(
                        transition_inputs,
                        codes,
                        cardinality,
                        new_component,
                        mask,
                        mask,
                        new_component["gates"],
                        self._transition_key_groups,
                        self.alpha0,
                    )
                )
            log_probabilities.append(
                math.log(self.alpha_crp) + _logsumexp(new_scores)
            )
            new_component_id = max(active_components, default=-1) + 1
            candidates.append((new_component_id, None))
            chosen = _sample_log_weights(log_probabilities, rng)
            component_id, _ = candidates[chosen]
            if chosen == len(candidates) - 1:
                mask_index = _sample_log_weights(new_scores, rng)
                mask = self._input_masks[mask_index]
                gates = {
                    key: False
                    for key in dict.fromkeys(self._transition_key_cache[mask])
                }
                self.transition_components[component_id] = {
                    "g_def": mask,
                    "g_exc": mask,
                    "gates": gates,
                }
            self.output_partition[output] = component_id

        for component_id, component in self.transition_components.items():
            dimensions = tuple(
                np.flatnonzero(self.output_partition == component_id).tolist()
            )
            codes, cardinality = self._output_codes(
                transition_outputs,
                dimensions,
            )

            def transition_score(default_mask, exception_mask, gates):
                return self._component_log_joint(
                    transition_inputs,
                    codes,
                    cardinality,
                    component,
                    default_mask,
                    exception_mask,
                    gates,
                    self._transition_key_groups,
                    self.alpha0,
                )

            self._update_bitmasks_and_gates(
                component,
                transition_score,
                (
                    self._transition_key_cache,
                    self._transition_key_arrays,
                    self._transition_key_groups,
                ),
                rng,
            )

        reset_inputs = self._inputs_array(self.reset_inputs)
        self._sample_reset_mask(
            reset_inputs,
            np.asarray(self.reset_observations, dtype=bool),
            rng,
        )

    def _candidate_codes(self, dimensions: tuple[int, ...]) -> np.ndarray:
        cached = self._candidate_code_cache.get(dimensions)
        if cached is not None:
            return cached
        codes = np.full(self._normal_effect_mask.shape, -1, dtype=np.int64)
        cardinalities = tuple(
            len(self.output_values[dimension])
            for dimension in dimensions
        )
        effects = self._base_effects[self._normal_effect_mask]
        value_indices = np.column_stack(
            [
                np.searchsorted(
                    self._output_value_arrays[dimension],
                    effects[:, dimension],
                )
                for dimension in dimensions
            ]
        )
        radices = np.asarray(
            [math.prod(cardinalities[:index]) for index in range(len(dimensions))],
            dtype=np.int64,
        )
        codes[self._normal_effect_mask] = value_indices @ radices
        self._candidate_code_cache[dimensions] = codes
        return codes

    def _bucket_counts(
        self,
        inputs: np.ndarray,
        output_codes: np.ndarray,
        component: dict,
        key_cache: dict[tuple[bool, ...], tuple[int, ...]],
    ) -> dict[tuple[bool, int], Counter[int]]:
        default_keys = key_cache[component["g_def"]]
        exception_keys = key_cache[component["g_exc"]]
        counts: dict[tuple[bool, int], Counter[int]] = defaultdict(Counter)
        for default_key, exception_key, output in zip(
            default_keys,
            exception_keys,
            output_codes,
        ):
            is_exception = component["gates"].get(exception_key, False)
            key = exception_key if is_exception else default_key
            counts[(is_exception, key)][int(output)] += 1
        del inputs
        return counts

    def _sample_transition_probabilities(
        self,
        inputs: np.ndarray,
        pairs: list[tuple[int, int]],
        rng: np.random.Generator | None,
    ) -> np.ndarray:
        self._prepare_gibbs_cache()
        sample = rng is not None
        if sample:
            self._last_sampled_theta = {}
        transition_inputs = self._inputs_array(self.transition_inputs)
        transition_outputs = np.asarray(
            self.transition_outputs,
            dtype=np.int64,
        ).reshape((-1, self.output_dimensions))
        reset_inputs = self._inputs_array(self.reset_inputs)
        reset_values = np.asarray(self.reset_observations, dtype=bool)
        reset_probabilities = self._reset_probabilities(
            reset_inputs,
            reset_values,
            inputs,
            rng,
            sample,
        )

        pair_indices = np.asarray(pairs, dtype=np.int64)
        query_states = np.ascontiguousarray(pair_indices[:, 0])
        query_actions = np.ascontiguousarray(pair_indices[:, 1])
        joint_normal_weights = np.ones(
            (len(pairs), self._base_effect_mask.shape[2]),
            dtype=np.float64,
        )
        for component_id, component in self.transition_components.items():
            dimensions = tuple(
                np.flatnonzero(self.output_partition == component_id).tolist()
            )
            candidate_codes = self._candidate_codes(dimensions)
            observed_codes, cardinality = self._output_codes(
                transition_outputs,
                dimensions,
            )
            counts = self._bucket_counts(
                transition_inputs,
                observed_codes,
                component,
                self._transition_key_cache,
            )
            eta = self.alpha0 / cardinality
            default_query_keys = self._project_keys(inputs, component["g_def"])
            exception_query_keys = self._project_keys(inputs, component["g_exc"])
            theta_by_query = np.empty(
                (len(pairs), cardinality),
                dtype=np.float64,
            )
            theta_by_bucket: dict[
                tuple[bool, int],
                np.ndarray,
            ] = {}
            gate_draws: dict[int, bool] = {}
            for query_index, (state_index, action) in enumerate(pairs):
                exception_key = exception_query_keys[query_index]
                if exception_key in component["gates"]:
                    is_exception = component["gates"][exception_key]
                elif exception_key in gate_draws:
                    is_exception = gate_draws[exception_key]
                elif sample:
                    is_exception = bool(rng.random() < self.pi_exc)
                    gate_draws[exception_key] = is_exception
                else:
                    is_exception = False
                bucket_key = (
                    exception_key
                    if is_exception
                    else default_query_keys[query_index]
                )
                bucket = (is_exception, bucket_key)
                theta = theta_by_bucket.get(bucket)
                if theta is None:
                    concentration = np.full(cardinality, eta, dtype=np.float64)
                    for outcome, count in counts.get(bucket, {}).items():
                        concentration[outcome] += count
                    theta = (
                        rng.dirichlet(concentration)
                        if sample
                        else concentration / np.sum(concentration)
                    )
                    theta_by_bucket[bucket] = theta

                theta_by_query[query_index] = theta

            if sample:
                self._last_sampled_theta[component_id] = (
                    theta_by_bucket,
                    dimensions,
                )
            _multiply_transition_factor_weights(
                joint_normal_weights,
                theta_by_query,
                candidate_codes,
                self._normal_effect_mask,
                query_states,
                query_actions,
            )

        return _normalize_transition_probabilities(
            joint_normal_weights,
            self._normal_effect_mask,
            reset_probabilities,
            query_states,
            query_actions,
            self._reset_effect_index,
        )

    def _reset_probabilities(
        self,
        observed_inputs: np.ndarray,
        observed_resets: np.ndarray,
        query_inputs: np.ndarray,
        rng: np.random.Generator | None,
        sample: bool,
    ) -> np.ndarray:
        observed_keys = self._project_keys(observed_inputs, self.reset_mask)
        query_keys = self._project_keys(query_inputs, self.reset_mask)
        counts: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        for key, is_reset in zip(observed_keys, observed_resets):
            counts[key][int(is_reset)] += 1
        alpha, beta = self.RESET_BETA_PRIOR
        probabilities = np.empty(len(query_keys), dtype=np.float64)
        sampled_by_key: dict[int, float] = {}
        for index, key in enumerate(query_keys):
            positives, negatives = counts[key]
            if sample:
                if key not in sampled_by_key:
                    sampled_by_key[key] = float(
                        rng.beta(alpha + positives, beta + negatives)
                    )
                probabilities[index] = sampled_by_key[key]
            else:
                probabilities[index] = (
                    alpha + positives
                ) / (
                    alpha + beta + positives + negatives
                )
        return probabilities

    def _sample_mdp(
        self,
        rng: np.random.Generator,
        report: list[str] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        with self._model_lock:
            for _ in range(self.GIBBS_SWEEPS_PER_SAMPLE):
                self._gibbs_sweep(rng)
            inputs, pairs = self._all_state_action_inputs()
            p_model = self._sample_transition_probabilities(inputs, pairs, rng)
            r_model = StrensBayesianDP._sample_rewards(self, rng)
            if report is not None:
                report.append(self._reward_report(r_model))
            self._posterior_mean_wall_probabilities = {}
            return p_model.reshape(self.effect_mask.shape), r_model

    def sample_mdp(
        self,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._sample_mdp(rng, None)

    def sample_mdp_with_reward_report(
        self,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        report: list[str] = []
        p_model, r_model = self._sample_mdp(rng, report)
        return p_model, r_model, "\n".join(report)

    def _component_group_lines(
        self,
        component_id: int,
        component: dict,
        dimension_ids: list[int],
        names: tuple[str, ...],
        transition_inputs: np.ndarray,
    ) -> list[str]:
        if not len(transition_inputs):
            return self._unobserved_group_lines(component_id, set())
        default_mask = component["g_def"]
        exception_mask = component["g_exc"]
        default_keys = self._project_keys(transition_inputs, default_mask)
        exception_keys = self._project_keys(transition_inputs, exception_mask)
        groups: dict[tuple[bool, int], tuple[tuple[int, ...], Counter]] = {}
        for row, (default_key, exception_key) in enumerate(
            zip(default_keys, exception_keys)
        ):
            is_exception = component["gates"].get(exception_key, False)
            key = (is_exception, exception_key if is_exception else default_key)
            if key not in groups:
                groups[key] = (tuple(transition_inputs[row].tolist()), Counter())
            outputs = self.transition_outputs[row]
            groups[key][1][tuple(outputs[d] for d in dimension_ids)] += 1

        lines = []
        for (is_exception, group_key), (example, outcomes) in sorted(
            groups.items(), key=lambda item: (item[0][0], -sum(item[1][1].values()))
        ):
            mask = exception_mask if is_exception else default_mask
            described = compact_state_action(example, mask)
            theta = self._last_sampled_theta.get(component_id, ({}, ()))[0].get(
                (is_exception, group_key)
            )
            if theta is None:
                outcome_text = ", ".join(
                    f"{self._compact_output(dimension_ids, outcome)} x{count}"
                    for outcome, count in outcomes.most_common()
                )
                label = "observed outputs"
            else:
                outcome_text = ", ".join(
                    f"{self._compact_output(dimension_ids, self._decode_output(dimension_ids, code))}"
                    f" {theta[code]:.3g}"
                    for code in np.argsort(-theta)
                    if theta[code] >= 0.005
                )
                label = "sampled θ"
            lines.append(
                f"  {'exception' if is_exception else 'default'} group "
                f"[{described}] | #obs={sum(outcomes.values())}"
                f" | {label}: {outcome_text}"
            )
        lines.extend(self._unobserved_group_lines(component_id, set(groups)))
        return lines

    def _unobserved_group_lines(
        self,
        component_id: int,
        observed_groups: set[tuple[bool, int]],
    ) -> list[str]:
        sampled = self._last_sampled_theta.get(component_id)
        if sampled is None:
            return []
        unobserved = len(set(sampled[0]) - observed_groups)
        if not unobserved:
            return []
        return [f"  (+{unobserved} groups with no observations not shown)"]

    def _decode_output(
        self,
        dimension_ids: list[int],
        code: int,
    ) -> tuple[int, ...]:
        values = []
        for dimension in dimension_ids:
            options = self.output_values[dimension]
            values.append(int(options[code % len(options)]))
            code //= len(options)
        return tuple(values)

    def _compact_output(
        self,
        dimension_ids: list[int],
        outcome: tuple[int, ...],
    ) -> str:
        """Format output changes as e.g. "+0**": 0 no change, +/- one step, * not in output."""
        symbols = {0: "0", 1: "+", -1: "-"}
        text = ["*"] * self.output_dimensions
        for dimension, value in zip(dimension_ids, outcome):
            text[dimension] = symbols.get(value, f"{value:+d}")
        return "".join(text)

    def transition_model_report(self) -> str:
        names = (*self.env.state_space.dimension_names, "action")

        def inputs_of(mask: tuple[bool, ...]) -> str:
            selected = [name for name, used in zip(names, mask) if used]
            return ", ".join(selected) if selected else "none"

        with self._model_lock:
            transition_inputs = self._inputs_array(self.transition_inputs)
            lines = [
                "Current transition model: state dimensions are partitioned into "
                "components; each component's outcomes (changes in its dimensions) "
                "depend on its default inputs, with exception groups for gated "
                "input combinations. Each group shows its sampled multinomial "
                "parameters θ (observed counts if no sample exists yet). "
                f"Group notation: <{', '.join(names[:-1])}>;<action U/D/L/R>, "
                "with * for inputs the group ignores. Output notation: "
                f"<{', '.join(names[:-1])}> changes, 0 = no change, + = +1, "
                "- = -1, * = not in the component's outputs."
            ]
            for component_id, component in self.transition_components.items():
                dimension_ids = np.flatnonzero(
                    self.output_partition == component_id
                ).tolist()
                dimensions = [names[dimension] for dimension in dimension_ids]
                active_gates = sum(component["gates"].values())
                possible = "; ".join(
                    f"{names[dimension]} in "
                    f"{{{', '.join(self._compact_output([dimension], (value,)).replace('*', '') for value in self.output_values[dimension])}}}"
                    for dimension in dimension_ids
                )
                lines.append(
                    f"\ncomponent {component_id}: outputs (changes in) "
                    f"[{', '.join(dimensions)}]"
                    f"\n  possible outputs: {possible}"
                    f"\n  default inputs: {inputs_of(component['g_def'])}"
                    f"\n  exception inputs: {inputs_of(component['g_exc'])}"
                    f" | active exception groups: {active_gates}"
                )
                lines.extend(
                    self._component_group_lines(
                        component_id,
                        component,
                        dimension_ids,
                        names,
                        transition_inputs,
                    )
                )
            lines.append(
                f"\nreset (goal) inputs: {inputs_of(self.reset_mask)}"
                f" | observations: {len(self.reset_observations)}"
            )
            return "\n".join(lines)

    def _all_state_action_inputs(
        self,
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        states = np.repeat(np.arange(self.env.n_states), self.env.act_dim)
        actions = np.tile(np.arange(self.env.act_dim), self.env.n_states)
        inputs = np.asarray(
            [
                (*self.env.states[state_index], int(action))
                for state_index, action in zip(states, actions)
            ],
            dtype=np.int64,
        )
        return inputs, list(zip(states.tolist(), actions.tolist()))

    def posterior_mean_mdp(self) -> tuple[np.ndarray, np.ndarray]:
        with self._model_lock:
            inputs, pairs = self._all_state_action_inputs()
            p_model = self._sample_transition_probabilities(inputs, pairs, None)
            r_model = self._mean_rewards()
            wall_probabilities = self.wall_transition_probabilities(
                p_model.reshape(self.effect_mask.shape)
            )
            self._posterior_mean_wall_probabilities = {
                (state_index, action): float(wall_probabilities[state_index, action])
                for state_index, action in np.ndindex(wall_probabilities.shape)
            }
            return p_model.reshape(self.effect_mask.shape), r_model

    def posterior_mean_wall_transition_probability(
        self,
        state_index: int,
        action: int,
    ) -> float:
        with self._model_lock:
            if self._posterior_mean_wall_probabilities is None:
                self._posterior_mean_wall_probabilities = {}
            key = (state_index, action)
            if key not in self._posterior_mean_wall_probabilities:
                query_inputs = np.asarray(
                    [(*self.env.states[state_index], int(action))],
                    dtype=np.int64,
                )
                probabilities = self._sample_transition_probabilities(
                    query_inputs,
                    [key],
                    None,
                )[0]
                self._posterior_mean_wall_probabilities[key] = float(
                    np.sum(probabilities * self.wall_effect_mask[state_index, action])
                )
            return self._posterior_mean_wall_probabilities[key]
