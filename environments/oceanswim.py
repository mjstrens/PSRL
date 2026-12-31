from __future__ import annotations

import math

import numpy as np

from environments.state_space import IntegerVectorSpace


class OceanSwimEnv:
    """Continuing random MDP on a square grid, drawn once and held fixed.

    Every state-action pair has an independent Dirichlet transition prior over
    its allowed successors and a Normal-Gamma prior for its stochastic rewards. The
    prior is uniform across successors; action names are not movement biases.
    Allowed successors retain positive probability to keep each fixed policy ergodic.
    The MDP seed defaults to a fixed value; the separate dynamics seed controls
    trajectories. An explicit MDP seed can select another reproducible draw.
    """

    DELTAS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
    ACTION_LABELS = ("up", "down", "left", "right")
    FLAG_COUNT = 0
    FLAG_STATE_COUNT = 1
    full_transition_prior = True
    planning_tolerance = 1e-6
    MIN_SIZE = 3
    MAX_SIZE = 16
    DEFAULT_SIZE = 10
    DEFAULT_MDP_SEED = 42
    DEFAULT_REWARD_PRIOR_MEAN = 0.0

    def __init__(
        self,
        size: int = DEFAULT_SIZE,
        seed: int = 42,
        mdp_seed: int | None = None,
        neighbors_only: bool = True,
        transition_concentration: float = 1.0,
        reward_prior_mean: float = DEFAULT_REWARD_PRIOR_MEAN,
        reward_prior_std: float = 0.1,
        zero_reward_probability: float = 0.0,
        proper_reward_prior: bool = False,
        reward_prior_kappa: float = 0.01,
    ):
        self.size = self.validate_size(size)
        if not math.isfinite(transition_concentration) or transition_concentration <= 0:
            raise ValueError("transition_concentration must be greater than 0.")
        if not math.isfinite(reward_prior_mean):
            raise ValueError("reward_prior_mean must be finite.")
        if not math.isfinite(reward_prior_std) or reward_prior_std <= 0:
            raise ValueError("reward_prior_std must be greater than 0.")
        if not math.isfinite(zero_reward_probability) or not 0 <= zero_reward_probability <= 1:
            raise ValueError("zero_reward_probability must be between 0 and 1.")
        if not math.isfinite(reward_prior_kappa) or reward_prior_kappa <= 0:
            raise ValueError("reward_prior_kappa must be greater than 0.")
        if proper_reward_prior and zero_reward_probability != 0:
            raise ValueError("The proper reward prior requires zero_reward_probability=0.")
        self.mdp_seed = int(self.DEFAULT_MDP_SEED if mdp_seed is None else mdp_seed)
        self.neighbors_only = bool(neighbors_only)
        self.transition_concentration = float(transition_concentration)
        self.reward_prior_mean = float(reward_prior_mean)
        self.reward_prior_std = float(reward_prior_std)
        self.zero_reward_probability = float(zero_reward_probability)
        self.proper_reward_prior = bool(proper_reward_prior)
        self.reward_prior_kappa = float(reward_prior_kappa)
        self.rng = np.random.default_rng(seed)
        self.rows = self.cols = self.size
        self.scale = 1
        self.big_maze = False
        self.stochastic_reward = True
        self.start = (0, 0)
        self.goal = None
        self.walls = set()
        self.flag_locations = {}
        self.locations = [(r, c) for r in range(self.rows) for c in range(self.cols)]
        self.state_space = IntegerVectorSpace(
            dimensions=(("row", 0, self.rows - 1), ("column", 0, self.cols - 1)),
            states=self.locations,
        )
        self.states = list(self.state_space.states)
        self.state_indices = self.state_space.state_indices
        self.start_state = self.start
        self.successors = [
            [self._successors(state)] * self.act_dim for state in self.states
        ]
        self.reset_successors = [
            [(False,) * len(successors) for successors in actions]
            for actions in self.successors
        ]
        self._p = np.zeros((self.n_states, self.act_dim, self.n_states))
        prior_rng = np.random.default_rng(self.mdp_seed)
        for s, actions in enumerate(self.successors):
            for a, successors in enumerate(actions):
                probabilities = prior_rng.dirichlet(
                    np.full(len(successors), self.transition_concentration)
                )
                if np.any(probabilities == 0):
                    # Tiny concentrations can underflow in a Dirichlet draw.
                    probabilities = np.maximum(probabilities, np.finfo(float).tiny)
                    probabilities /= probabilities.sum()
                self._p[s, a, list(successors)] = probabilities
        shape = (self.n_states, self.act_dim)
        if self.proper_reward_prior or self.zero_reward_probability == 0:
            precision = prior_rng.gamma(1.0, 2.0 / self.reward_prior_std**2, size=shape)
            self.reward_noise_std = 1.0 / np.sqrt(precision)
        else:
            self.reward_noise_std = np.full(shape, self.reward_prior_std)
        mean_std = self.reward_noise_std / math.sqrt(self.reward_prior_kappa) if self.proper_reward_prior else self.reward_noise_std
        self._r = prior_rng.normal(self.reward_prior_mean, mean_std)
        if self.zero_reward_probability:
            zero = prior_rng.random(shape) < self.zero_reward_probability
            self._r[zero] = 0.0
            self.reward_noise_std[zero] = 0.0
        # Bound for expected rewards; individual Normal observations are unbounded.
        self.max_reward = max(1.0, float(np.max(self._r)))
        self.last_goal_state = None
        self.reset()

    @classmethod
    def validate_size(cls, size: int) -> int:
        if (isinstance(size, bool) or not isinstance(size, (int, float, np.integer, np.floating))
                or not math.isfinite(size) or int(size) != size
                or not cls.MIN_SIZE <= size <= cls.MAX_SIZE):
            raise ValueError(f"size must be an integer between {cls.MIN_SIZE} and {cls.MAX_SIZE}.")
        return int(size)

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def act_dim(self) -> int:
        return len(self.DELTAS)

    @property
    def reward_rate_steps(self) -> int:
        return 8 + 2 * self.size

    @property
    def allow_arbitrary_movement(self) -> bool:
        return not self.neighbors_only

    def _successors(self, state: tuple[int, int]) -> tuple[int, ...]:
        if not self.neighbors_only:
            return tuple(range(self.n_states))
        row, col = state
        successors = [self.pos_to_idx(state)]
        for dr, dc in self.DELTAS.values():
            target = (row + dr, col + dc)
            if 0 <= target[0] < self.rows and 0 <= target[1] < self.cols:
                successors.append(self.pos_to_idx(target))
        return tuple(successors)

    def true_mdp(self) -> tuple[np.ndarray, np.ndarray]:
        """Return transitions and expected rewards, not individual reward draws."""
        return self._p.copy(), self._r.copy()

    def pos_to_idx(self, state: tuple[int, ...]) -> int:
        return self.state_space.index_of(state)

    def idx_to_pos(self, idx: int) -> tuple[int, ...]:
        return self.states[idx]

    def state_from_flag_mask(self, row: int, column: int, mask: int) -> tuple[int, ...]:
        return (row, column)

    def flag_mask_from_state(self, state: tuple[int, ...]) -> int:
        return 0

    def most_visited_flag_states(self, state_occupancy: np.ndarray) -> np.ndarray:
        if state_occupancy.shape != (self.n_states,):
            raise ValueError(f"Expected {self.n_states} state occupancies, received shape {state_occupancy.shape}.")
        return np.zeros((self.rows, self.cols), dtype=np.int8)

    def state_grid(self, values: np.ndarray, flag_state=0) -> np.ndarray:
        return np.asarray(values, dtype=np.float32).reshape(self.rows, self.cols)

    def reset(self) -> tuple[int, ...]:
        self.pos = self.start_state
        self.steps = 0
        self.last_expected_reward = 0.0
        return self.pos

    def step(self, action: int) -> tuple[tuple[int, ...], float, bool]:
        if action not in self.DELTAS:
            raise ValueError(f"Unknown action: {action}")
        s = self.pos_to_idx(self.pos)
        successors = self.successors[s][action]
        probabilities = self._p[s, action, list(successors)]
        target = int(self.rng.choice(successors, p=probabilities))
        reward = float(self.rng.normal(self._r[s, action], self.reward_noise_std[s, action]))
        self.pos = self.idx_to_pos(target)
        self.last_expected_reward = float(self._r[s, action])
        self.steps += 1
        return self.pos, reward, False
