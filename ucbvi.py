"""Tabular UCBVI (Bernstein-Freedman bonus) for continuing, discounted tasks.

Adapted from rlberry's UCBVIAgent (rlberry_research/agents/ucbvi/ucbvi.py,
MIT licence) and the UCBVI-BF bonus of Azar, Osband & Munos (2017),
"Minimax Regret Bounds for Reinforcement Learning". Finite-horizon backward
induction is replaced by stationary optimistic value iteration with
H -> v_max = r_max / (1 - gamma), so cost does not grow with the horizon.

The agent reuses StrensBayesianDP's sparse successor support and count
storage, so it has the same prior topology knowledge as PSRL and plugs into
the app's rendering. The maximum-likelihood model is P_hat = counts / n
(uniform over the support when n = 0).

Bonus types
-----------
"bernstein":  sqrt(8 L Var_P(V) / n) + 14 v_max L / (3 n)
              + sqrt(8/n * sum_s' P(s'|s,a) min(1e4 v_max^3 S^2 L^2 / n(s'), v_max^2))
              with L = log(5 S A (t + 1) / delta). The variance term is
              recomputed in every value-iteration sweep.
"simplified": rlberry's sqrt(1/n) + v_max / n (no variance term).
Either is multiplied by ``bonus_scale_factor`` and capped at v_max; pairs with
n = 0 get v_max.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from bayesian_dp import DP_MAX_ITERATIONS, DP_TOLERANCE, StrensBayesianDP
from environment import DeardenMazeEnv

BONUS_TYPES = ("bernstein", "simplified")
THEORY_BONUS_SCALE = 1.0
GREEDY_BONUS_SCALE = 1e-6
DEFAULT_BONUS_SCALE = THEORY_BONUS_SCALE
DEFAULT_DELTA = 0.1


def resolve_bonus_scale(value: float | bool) -> float:
    """Map the UI's "greedy limit" checkbox (bool) or an explicit scale to a scale."""
    if isinstance(value, bool):
        return GREEDY_BONUS_SCALE if value else THEORY_BONUS_SCALE
    return float(value)


@njit(cache=True)
def _optimistic_value_iteration(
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


class UCBVIAgent(StrensBayesianDP):
    def __init__(
        self,
        env: DeardenMazeEnv,
        gamma: float = 0.99,
        bonus_type: str = "bernstein",
        bonus_scale_factor: float = DEFAULT_BONUS_SCALE,
        delta: float = DEFAULT_DELTA,
        reward_max: float | None = None,
        seed: int = 0,
    ):
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma must be in [0, 1) for a continuing task.")
        if bonus_type not in BONUS_TYPES:
            raise ValueError(f"Unknown bonus_type: {bonus_type}")
        if not math.isfinite(bonus_scale_factor) or bonus_scale_factor <= 0.0:
            raise ValueError("bonus_scale_factor must be greater than 0.")
        if not 0.0 < delta < 1.0:
            raise ValueError("delta must be in (0, 1).")
        super().__init__(env, gamma=gamma)
        self.bonus_type = bonus_type
        self.bonus_scale_factor = float(bonus_scale_factor)
        self.delta = float(delta)
        self.reward_max = float(
            getattr(env, "max_reward", getattr(env, "FLAG_COUNT", 1.0))
            if reward_max is None
            else reward_max
        )
        if self.reward_max <= 0.0:
            raise ValueError("reward_max must be greater than 0.")
        self.v_max = self.reward_max / (1.0 - self.gamma)
        self.rng = np.random.default_rng(seed)
        self.Q = np.full((env.n_states, env.act_dim), self.v_max)

    def _index(self, state) -> int:
        if isinstance(state, (int, np.integer)):
            return int(state)
        return self.env.pos_to_idx(state)

    def update(self, state, action: int, reward: float, next_state) -> None:
        self.update_model(state, action, next_state, reward, False)

    def _empirical_transitions(self) -> np.ndarray:
        n = self.r_counts[:, :, None]
        support = self.effect_mask
        uniform = support / np.maximum(support.sum(axis=2, keepdims=True), 1)
        return np.where(n > 0, self.effect_counts / np.maximum(n, 1.0), uniform)

    def posterior_mean_mdp(self) -> tuple[np.ndarray, np.ndarray]:
        """Maximum-likelihood model (no prior); named for interface compatibility."""
        return self._empirical_transitions(), self._mean_rewards()

    def posterior_mean_wall_transition_probability(
        self,
        state_index: int,
        action: int,
    ) -> float:
        p_model = self._empirical_transitions()[state_index, action]
        return float(np.sum(p_model * self.wall_effect_mask[state_index, action]))

    def _log_term(self) -> float:
        total = float(self.r_counts.sum())
        return math.log(
            5.0 * self.env.n_states * self.env.act_dim * (total + 1.0) / self.delta
        )

    def _static_bonus(self, p_model: np.ndarray) -> np.ndarray:
        n = np.maximum(self.r_counts, 1.0)
        v = self.v_max
        if self.bonus_type == "simplified":
            return v / n + np.sqrt(1.0 / n)
        log_term = self._log_term()
        state_counts = self.r_counts.sum(axis=1)
        with np.errstate(divide="ignore"):
            cap = np.minimum(
                1e4 * v**3 * self.env.n_states**2 * log_term**2 / state_counts,
                v**2,
            )
        cap = np.where(state_counts > 0, cap, v**2)
        propagated = np.sqrt(8.0 / n * np.sum(p_model * cap[self.effect_successors], axis=2))
        return 14.0 * v * log_term / (3.0 * n) + propagated

    def sample_mdp(
        self,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Plan optimistically and return (P_hat, R_hat + final bonus).

        ``rng`` is unused; the name matches the posterior-sampling agents.
        The optimistic Q-values are left in ``self.Q``.
        """
        p_model = self._empirical_transitions()
        r_hat = self._mean_rewards()
        static = self._static_bonus(p_model)
        self.last_solve_iterations, self.last_solve_converged = _optimistic_value_iteration(
            p_model,
            self.effect_successors,
            r_hat,
            static,
            self.r_counts,
            self.Q,
            self.gamma,
            self.v_max,
            self.bonus_scale_factor,
            self._log_term(),
            self.bonus_type == "bernstein",
            DP_TOLERANCE,
            DP_MAX_ITERATIONS,
        )
        v_hat = self.Q.max(axis=1)
        implied_bonus = self.Q - self.gamma * np.sum(
            p_model * v_hat[self.effect_successors], axis=2
        )
        return p_model, np.where(self.r_counts > 0, implied_bonus, r_hat)

    def optimistic_values(self) -> tuple[np.ndarray, np.ndarray]:
        """Value and Q tables of the latest optimistic plan."""
        return self.Q.max(axis=1), self.Q.copy()

    def select_action(self, state) -> int:
        """Optimistic action from the latest plan, breaking ties at random."""
        q_values = self.Q[self._index(state)]
        return int(self.rng.choice(np.flatnonzero(q_values >= q_values.max() - 1e-9)))

    def policy(self, state) -> int:
        """Greedy action of the bonus-free recommended policy."""
        _, q_table = self.solve_dp(*self.posterior_mean_mdp())
        return int(np.argmax(q_table[self._index(state)]))

    def run(self, n_steps: int, replan_interval: int = 24) -> float:
        """Act in ``self.env`` for ``n_steps``; return the total reward."""
        env = self.env
        total = 0.0
        self.sample_mdp()
        for t in range(n_steps):
            state = env.pos
            action = self.select_action(state)
            next_state, reward, _ = env.step(action)
            self.update(state, action, reward, next_state)
            total += reward
            if (t + 1) % replan_interval == 0:
                self.sample_mdp()
        return total
