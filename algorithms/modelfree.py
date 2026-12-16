"""Tabular baseline agents: Q-learning, Double Q-learning, Delayed Q-learning, R-Max.

They are standard textbook algorithms for continuing, discounted tasks (Delayed
Q-learning follows Strehl et al. 2006). Each agent subclasses StrensBayesianDP
only to reuse its transition/reward counting so the app's per-pair statistics
still work; the policy comes entirely from the agent's own ``Q`` table, which is
updated in place so the training loop always acts on the latest values.

Q-learning and Double Q-learning explore epsilon-greedily from Q = 0.
Delayed Q-learning explores through optimistic initialisation (Q = v_max).
"""
from __future__ import annotations

import numpy as np

from algorithms.bayesian_dp import StrensBayesianDP
from planning.value_iteration import DP_MAX_ITERATIONS, DP_TOLERANCE
from environments.protocol import Environment

DEFAULT_EPSILON = 0.1
LEARNING_RATE_POWER = 0.6
DELAYED_Q_BATCH = 10
DELAYED_Q_EPSILON = 0.1
RMAX_KNOWN_COUNT = 10


class ModelFreeAgent(StrensBayesianDP):
    exploration_epsilon = 0.0

    def __init__(
        self,
        env: Environment,
        gamma: float = 0.99,
        seed: int = 0,
        reward_max: float | None = None,
    ):
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma must be in [0, 1) for a continuing task.")
        super().__init__(env, gamma=gamma)
        self.reward_max = float(
            getattr(env, "max_reward", getattr(env, "FLAG_COUNT", 1.0))
            if reward_max is None
            else reward_max
        )
        self.v_max = self.reward_max / (1.0 - self.gamma)
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((env.n_states, env.act_dim))
        self.visits = np.zeros((env.n_states, env.act_dim))

    def _index(self, state) -> int:
        if isinstance(state, (int, np.integer)):
            return int(state)
        return self.env.pos_to_idx(state)

    def sample_mdp(self, rng=None) -> tuple[np.ndarray, np.ndarray]:
        """Empirical model for display only; the policy ignores it."""
        n = self.r_counts[:, :, None]
        support = self.effect_mask
        uniform = support / np.maximum(support.sum(axis=2, keepdims=True), 1)
        p_model = np.where(n > 0, self.effect_counts / np.maximum(n, 1.0), uniform)
        return p_model, self._mean_rewards()

    def optimistic_values(self) -> tuple[np.ndarray, np.ndarray]:
        """Live Q table (not a copy) so in-loop updates change the policy."""
        return self.Q.max(axis=1), self.Q

    def update_model(self, state, action, next_state, reward, goal_reached=False):
        super().update_model(state, action, next_state, reward, goal_reached)
        self._learn(self._index(state), action, float(reward), self._index(next_state))

    def _learn(self, s: int, a: int, reward: float, next_s: int) -> None:
        raise NotImplementedError

    def _learning_rate(self, s: int, a: int) -> float:
        self.visits[s, a] += 1.0
        return self.visits[s, a] ** -LEARNING_RATE_POWER


class QLearningAgent(ModelFreeAgent):
    exploration_epsilon = DEFAULT_EPSILON

    def _learn(self, s, a, reward, next_s):
        alpha = self._learning_rate(s, a)
        target = reward + self.gamma * self.Q[next_s].max()
        self.Q[s, a] += alpha * (target - self.Q[s, a])


class DoubleQLearningAgent(ModelFreeAgent):
    exploration_epsilon = DEFAULT_EPSILON

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.table_a = np.zeros_like(self.Q)
        self.table_b = np.zeros_like(self.Q)

    def _learn(self, s, a, reward, next_s):
        alpha = self._learning_rate(s, a)
        update, other = (
            (self.table_a, self.table_b)
            if self.rng.random() < 0.5
            else (self.table_b, self.table_a)
        )
        best = int(np.argmax(update[next_s]))
        target = reward + self.gamma * other[next_s, best]
        update[s, a] += alpha * (target - update[s, a])
        self.Q[s, a] = 0.5 * (self.table_a[s, a] + self.table_b[s, a])


class DelayedQLearningAgent(ModelFreeAgent):
    def __init__(
        self,
        env: Environment,
        gamma: float = 0.99,
        seed: int = 0,
        reward_max: float | None = None,
        batch_size: int = DELAYED_Q_BATCH,
        epsilon1: float = DELAYED_Q_EPSILON,
    ):
        super().__init__(env, gamma=gamma, seed=seed, reward_max=reward_max)
        self.batch_size = int(batch_size)
        self.epsilon1 = float(epsilon1)
        self.Q[:] = self.v_max
        self.accumulated = np.zeros_like(self.Q)
        self.batch_count = np.zeros(self.Q.shape, dtype=int)
        self.learn_flag = np.ones(self.Q.shape, dtype=bool)
        self.last_attempt = np.zeros(self.Q.shape, dtype=int)
        self.last_update = 0
        self.t = 0

    def _learn(self, s, a, reward, next_s):
        self.t += 1
        self.visits[s, a] += 1.0
        if not self.learn_flag[s, a]:
            if self.last_attempt[s, a] < self.last_update:
                self.learn_flag[s, a] = True
            else:
                return
        self.accumulated[s, a] += reward + self.gamma * self.Q[next_s].max()
        self.batch_count[s, a] += 1
        if self.batch_count[s, a] < self.batch_size:
            return
        batch_mean = self.accumulated[s, a] / self.batch_size
        if self.Q[s, a] - batch_mean >= 2.0 * self.epsilon1:
            self.Q[s, a] = batch_mean + self.epsilon1
            self.last_update = self.t
        elif self.last_attempt[s, a] >= self.last_update:
            self.learn_flag[s, a] = False
        self.last_attempt[s, a] = self.t
        self.accumulated[s, a] = 0.0
        self.batch_count[s, a] = 0


class RMaxAgent(ModelFreeAgent):
    """R-Max (Brafman & Tennenholtz 2002): model-based, with unknown pairs
    valued at v_max until visited ``known_count`` times; plans on the
    empirical model every time the training loop replans."""

    def __init__(self, env: Environment, gamma=0.99, seed=0, reward_max=None,
                 known_count: int = RMAX_KNOWN_COUNT):
        super().__init__(env, gamma=gamma, seed=seed, reward_max=reward_max)
        self.known_count = int(known_count)
        self.Q[:] = self.v_max

    def _learn(self, s, a, reward, next_s):
        pass

    def sample_mdp(self, rng=None):
        p_model, r_hat = super().sample_mdp(rng)
        known = self.r_counts >= self.known_count
        successors = self.effect_successors
        for _ in range(DP_MAX_ITERATIONS):
            values = self.Q.max(axis=1)
            planned = r_hat + self.gamma * np.sum(p_model * values[successors], axis=2)
            new_q = np.where(known, np.minimum(planned, self.v_max), self.v_max)
            difference = np.max(np.abs(new_q - self.Q))
            self.Q[:] = new_q
            if difference < DP_TOLERANCE:
                break
        return p_model, r_hat


MODEL_FREE_AGENTS = {
    "qlearning": QLearningAgent,
    "double_q": DoubleQLearningAgent,
    "delayed_q": DelayedQLearningAgent,
    "rmax": RMaxAgent,
}
