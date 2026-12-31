"""Value-iteration kernels shared by the planning-based agents."""

from __future__ import annotations

import math

import numpy as np

from runtime.backend import njit

DP_TOLERANCE = 1e-2
DP_MAX_ITERATIONS = 1_000


@njit(cache=True)
def solve_dp_kernel(
    p_model: np.ndarray,
    r_model: np.ndarray,
    successors: np.ndarray,
    values: np.ndarray,
    gamma: float,
    tol: float,
    max_iters: int,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    n_states, n_actions, n_effects = p_model.shape
    next_values = np.empty(n_states, dtype=np.float64)
    iterations = 0
    converged = False
    for iteration in range(1, max_iters + 1):
        difference = 0.0
        for state in range(n_states):
            best = -np.inf
            for action in range(n_actions):
                expected = 0.0
                for effect in range(n_effects):
                    expected += p_model[state, action, effect] * values[
                        successors[state, action, effect]
                    ]
                q_value = r_model[state, action] + gamma * expected
                if q_value > best or np.isnan(q_value):
                    best = q_value
            next_values[state] = best
            delta = abs(best - values[state])
            if delta > difference or np.isnan(delta):
                difference = delta
        values, next_values = next_values, values
        iterations = iteration
        if difference < tol:
            converged = True
            break

    q_table = np.empty((n_states, n_actions), dtype=np.float64)
    for state in range(n_states):
        for action in range(n_actions):
            expected = 0.0
            for effect in range(n_effects):
                expected += p_model[state, action, effect] * values[
                    successors[state, action, effect]
                ]
            q_table[state, action] = r_model[state, action] + gamma * expected
    return values, q_table, iterations, converged


@njit(cache=True)
def optimistic_value_iteration(
    p_model: np.ndarray,
    successors: np.ndarray,
    r_hat: np.ndarray,
    static_bonus: np.ndarray,
    counts: np.ndarray,
    q_table: np.ndarray,
    gamma: float,
    v_max: float,
    scale: float,
    log_term: float,
    use_variance: bool,
    tol: float,
    max_iters: int,
) -> tuple[int, bool]:
    n_states, n_actions, n_effects = p_model.shape
    values = np.empty(n_states, dtype=np.float64)
    new_q = np.empty_like(q_table)
    for iteration in range(1, max_iters + 1):
        for state in range(n_states):
            best = q_table[state, 0]
            for action in range(1, n_actions):
                if q_table[state, action] > best:
                    best = q_table[state, action]
            values[state] = best
        difference = 0.0
        for state in range(n_states):
            for action in range(n_actions):
                n = counts[state, action]
                if n <= 0.0:
                    new_q[state, action] = v_max
                else:
                    mean = 0.0
                    second = 0.0
                    for effect in range(n_effects):
                        value = values[successors[state, action, effect]]
                        probability = p_model[state, action, effect]
                        mean += probability * value
                        second += probability * value * value
                    bonus = static_bonus[state, action]
                    if use_variance:
                        variance = max(second - mean * mean, 0.0)
                        bonus += math.sqrt(8.0 * log_term * variance / n)
                    bonus = min(scale * bonus, v_max)
                    new_q[state, action] = min(
                        r_hat[state, action] + bonus + gamma * mean, v_max
                    )
                difference = max(
                    difference, abs(new_q[state, action] - q_table[state, action])
                )
        q_table[:, :] = new_q
        if difference < tol:
            return iteration, True
    return max_iters, False
