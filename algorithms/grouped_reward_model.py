"""Disabled grouped (default/exception) reward model for the factored MDP.

The factored model currently uses the state-action specific Strens reward model
inherited from ``StrensBayesianDP``. This module keeps the earlier model, in which
rewards were Gaussian with fixed noise sigma and a N(0, 1/kappa_0) prior on each
group mean, with groups chosen by default/exception input masks and gates.

To re-enable it, mix ``GroupedRewardModelMixin`` in before the factored class and
call its hooks:

* ``_init_grouped_rewards`` at the end of ``__init__``;
* ``_record_grouped_reward`` from ``update_model``;
* ``_prepare_grouped_reward_cache`` from ``_prepare_gibbs_cache``;
* ``_gibbs_sweep_rewards`` at the end of ``_gibbs_sweep``;
* ``_sample_grouped_rewards`` from ``_sample_mdp`` / ``posterior_mean_mdp``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np

from algorithms.factored_mdp import _component_log_prior


def _normal_posterior(
    rewards: np.ndarray,
    parameters: tuple[float, float],
) -> tuple[float, float]:
    noise_std, prior_precision = parameters
    count = int(len(rewards))
    precision_n = prior_precision + count / noise_std**2
    mean_n = float(np.sum(rewards)) / noise_std**2 / precision_n
    return mean_n, precision_n


def _normal_log_likelihood(
    keys: tuple[int, ...],
    rewards: np.ndarray,
    parameters: tuple[float, float],
) -> float:
    if not len(keys):
        return 0.0
    _, group_ids = np.unique(np.asarray(keys, dtype=np.int64), return_inverse=True)
    return _normal_log_likelihood_by_group(group_ids, rewards, parameters)


def _normal_log_likelihood_by_group(
    group_ids: np.ndarray,
    rewards: np.ndarray,
    parameters: tuple[float, float],
) -> float:
    # Groups are visited in order of first appearance, and each group keeps its
    # observations in original order, so the arithmetic matches a dict-of-lists.
    if not len(group_ids):
        return 0.0
    order = np.argsort(group_ids, kind="stable")
    sorted_ids = group_ids[order]
    starts = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
    ends = np.r_[starts[1:], len(order)]
    visit = np.argsort(order[starts], kind="stable")

    noise_std, prior_precision = parameters
    noise_variance = noise_std**2
    log_likelihood = 0.0
    for group_index in visit:
        values = rewards[order[starts[group_index]:ends[group_index]]]
        count = len(values)
        mean = float(np.mean(values))
        sum_squared_deviations = float(np.sum((values - mean) ** 2))
        precision_n = prior_precision + count / noise_variance
        log_likelihood += (
            -0.5 * count * math.log(2.0 * math.pi * noise_variance)
            - sum_squared_deviations / (2.0 * noise_variance)
            + 0.5 * math.log(prior_precision / precision_n)
            - prior_precision * count * mean**2
            / (2.0 * noise_variance * precision_n)
        )
    return log_likelihood


class GroupedRewardModelMixin:
    """Default/exception grouped reward model (currently not used)."""

    def _init_grouped_rewards(
        self,
        reward_prior_std: float,
        reward_prior_kappa: float,
    ) -> None:
        zero_mask = tuple(False for _ in range(self.input_dimensions))
        self.reward_component = {
            "g_def": zero_mask,
            "g_exc": zero_mask,
            "gates": {},
        }
        self.reward_inputs: list[tuple[int, ...]] = []
        self.reward_observations: list[float] = []
        self._reward_key_cache: dict[tuple[bool, ...], tuple[int, ...]] = {}
        self._reward_key_arrays: dict[tuple[bool, ...], np.ndarray] = {}
        self._reward_key_groups: dict[
            tuple[bool, ...],
            tuple[list[int], np.ndarray],
        ] = {}
        self.normal_parameters = (
            float(reward_prior_std),
            float(reward_prior_kappa),
        )

    def _record_grouped_reward(
        self,
        inputs: tuple[int, ...],
        reward: float,
    ) -> None:
        self.reward_inputs.append(inputs)
        self.reward_observations.append(float(reward))
        self._sync_component_gates(
            self.reward_component,
            self._inputs_array(self.reward_inputs),
        )

    def _prepare_grouped_reward_cache(self) -> None:
        reward_inputs = self._inputs_array(self.reward_inputs)
        self._reward_key_arrays = {
            mask: self._project_key_array(reward_inputs, mask)
            for mask in self._input_masks
        }
        self._reward_key_cache = {
            mask: tuple(keys.tolist())
            for mask, keys in self._reward_key_arrays.items()
        }
        self._reward_key_groups = {
            mask: self._key_groups(keys)
            for mask, keys in self._reward_key_arrays.items()
        }

    def _reward_log_joint(
        self,
        rewards: np.ndarray,
        component: dict,
        default_mask: tuple[bool, ...],
        exception_mask: tuple[bool, ...],
        gates: dict[int, bool],
    ) -> float:
        active = self._active_rows(self._reward_key_groups[exception_mask], gates)
        score = _component_log_prior(
            default_mask,
            exception_mask,
            gates,
            self.pi_in,
            self.pi_exc,
        )
        default_ids = self._reward_key_groups[default_mask][1]
        exception_ids = self._reward_key_groups[exception_mask][1]
        if np.any(~active):
            score += _normal_log_likelihood_by_group(
                default_ids[~active],
                rewards[~active],
                self.normal_parameters,
            )
        if np.any(active):
            score += _normal_log_likelihood_by_group(
                exception_ids[active],
                rewards[active],
                self.normal_parameters,
            )
        del component
        return score

    def _gibbs_sweep_rewards(self, rng: np.random.Generator) -> None:
        reward_values = np.asarray(self.reward_observations, dtype=np.float64)

        def reward_score(default_mask, exception_mask, gates):
            return self._reward_log_joint(
                reward_values,
                self.reward_component,
                default_mask,
                exception_mask,
                gates,
            )

        self._update_bitmasks_and_gates(
            self.reward_component,
            reward_score,
            (
                self._reward_key_cache,
                self._reward_key_arrays,
                self._reward_key_groups,
            ),
            rng,
        )

    def _sample_grouped_rewards(
        self,
        query_inputs: np.ndarray,
        rng: np.random.Generator | None,
        report: list[str] | None = None,
    ) -> np.ndarray:
        sample = rng is not None
        rewards = np.asarray(self.reward_observations, dtype=np.float64)
        observed_inputs = self._inputs_array(self.reward_inputs)
        default_keys = self._project_keys(
            observed_inputs,
            self.reward_component["g_def"],
        )
        exception_keys = self._project_keys(
            observed_inputs,
            self.reward_component["g_exc"],
        )
        active = [
            self.reward_component["gates"].get(key, False)
            for key in exception_keys
        ]
        grouped: dict[tuple[bool, int], list[float]] = defaultdict(list)
        nonzero_observations: dict[
            tuple[bool, int], Counter[tuple[tuple[int, ...], float]]
        ] = defaultdict(Counter)
        for inputs, default_key, exception_key, is_exception, reward in zip(
            observed_inputs,
            default_keys,
            exception_keys,
            active,
            rewards,
        ):
            key = exception_key if is_exception else default_key
            bucket = (is_exception, key)
            grouped[bucket].append(float(reward))
            if report is not None and reward != 0.0:
                nonzero_observations[bucket][
                    (tuple(int(value) for value in inputs), float(reward))
                ] += 1

        query_default_keys = self._project_keys(
            query_inputs,
            self.reward_component["g_def"],
        )
        query_exception_keys = self._project_keys(
            query_inputs,
            self.reward_component["g_exc"],
        )
        sampled_gates: dict[int, bool] = {}
        sampled_parameters: dict[tuple[bool, int], float] = {}
        group_inputs: dict[tuple[bool, int], np.ndarray] = {}
        group_sizes: Counter[tuple[bool, int]] = Counter()
        result = np.empty(len(query_inputs), dtype=np.float64)
        for index, (default_key, exception_key) in enumerate(
            zip(query_default_keys, query_exception_keys)
        ):
            if exception_key in self.reward_component["gates"]:
                is_exception = self.reward_component["gates"][exception_key]
            elif exception_key in sampled_gates:
                is_exception = sampled_gates[exception_key]
            elif sample:
                is_exception = bool(rng.random() < self.pi_exc)
                sampled_gates[exception_key] = is_exception
            else:
                is_exception = False
            key = exception_key if is_exception else default_key
            bucket = (is_exception, key)
            if report is not None:
                group_inputs.setdefault(bucket, query_inputs[index])
                group_sizes[bucket] += 1
            if bucket not in sampled_parameters:
                observations = grouped.get(bucket, ())
                mean_n, precision_n = _normal_posterior(
                    np.asarray(observations, dtype=np.float64),
                    self.normal_parameters,
                )
                value = (
                    float(rng.normal(mean_n, math.sqrt(1.0 / precision_n)))
                    if sample
                    else mean_n
                )
                sampled_parameters[bucket] = value
            result[index] = sampled_parameters[bucket]

        if report is not None:
            names = (*self.env.state_space.dimension_names, "action")

            def describe(mask: tuple[bool, ...], inputs: np.ndarray) -> str:
                values = [
                    f"{name}={int(value)}"
                    for name, value, selected in zip(names, inputs, mask)
                    if selected
                ]
                return ", ".join(values) if values else "all inputs"

            report.append(
                "Sampled reward groups (actions: 0=up, 1=down, 2=left, 3=right).\n"
                "Default groups exclude inputs belonging to an exception group."
            )
            for bucket, value in sampled_parameters.items():
                is_exception, _ = bucket
                mask = self.reward_component["g_exc" if is_exception else "g_def"]
                label = "exception" if is_exception else "default"
                observations = grouped.get(bucket, ())
                observed_mean = (
                    f"{float(np.mean(observations)):.6g}" if observations else "n/a"
                )
                report.append(
                    f"\n{label} [{describe(mask, group_inputs[bucket])}]"
                    f" | state/actions={group_sizes[bucket]}"
                    f" | sampled mean={value:.6g}"
                    f" | observations={len(observations)}"
                    f" | observed mean={observed_mean}"
                )
                for (inputs, reward), count in sorted(
                    nonzero_observations.get(bucket, {}).items()
                ):
                    report.append(
                        f"  nonzero: state={inputs[:-1]}, action={inputs[-1]}, "
                        f"reward={reward:.6g}, count={count}"
                    )
        return result
