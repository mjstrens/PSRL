from __future__ import annotations

import numpy as np

from state_space import IntegerVectorSpace


class RiverSwimEnv:
    """RiverSwim as drawn in Osband, Russo & Van Roy (2013), Figure 1.

    The state is (position,), starting at the far left. Action 0 swims left
    with the current and always succeeds. Action 1 swims right against it. In
    the paper's six-state chain, the interior states advance with probability
    0.35, are swept back with 0.05 and stay with 0.6; the left bank advances
    with 0.6 and stays with 0.4; the right bank stays with 0.6 and is swept
    back with 0.4. Reward 5/1000 is paid for swimming left at the left bank,
    and reward 1 is paid when the agent stays at the right bank after swimming
    right (so that action's expected reward is 0.6). ``n_states`` and the
    interior ``p_right`` generalise the difficulty; the defaults are the paper's.
    """

    ACTION_LEFT = 0
    ACTION_RIGHT = 1
    act_dim = 2
    FLAG_COUNT = 0
    FLAG_STATE_COUNT = 1
    ACTION_LABELS = ("left", "right")
    BANK_FORWARD = 0.6  # right action at the left bank; right bank stays with this too

    def __init__(
        self,
        n_states: int = 20,
        p_right: float = 0.35,
        p_back: float = 0.05,
        reward_left: float = 0.005,
        reward_right: float = 1.0,
        seed: int = 42,
        neighbors_only: bool = False,
    ):
        if int(n_states) != n_states or n_states < 2:
            raise ValueError("n_states must be an integer of at least 2.")
        if not 0.0 <= p_right <= 1.0 or not 0.0 <= p_back <= 1.0 or p_right + p_back > 1.0:
            raise ValueError("p_right and p_back must be probabilities summing to at most 1.")
        if reward_left < 0.0 or reward_right < 0.0:
            raise ValueError("Rewards must be non-negative.")
        self.n = int(n_states)
        self.p_right = float(p_right)
        self.p_back = float(p_back)
        self.reward_left = float(reward_left)
        self.reward_right = float(reward_right)
        self.neighbors_only = bool(neighbors_only)
        self.rng = np.random.default_rng(seed)

        # Grid-style attributes the rest of the app expects
        self.big_maze = False
        self.stochastic_reward = False
        self.scale = 1
        self.rows, self.cols = 1, self.n
        self.walls: set = set()
        self.flag_locations: dict = {}
        self.goal = None
        self.last_goal_state = None
        self.last_expected_reward = 0.0

        self.state_space = IntegerVectorSpace(
            dimensions=(("position", 0, self.n - 1),),
            states=((i,) for i in range(self.n)),
            periodic=not self.neighbors_only,
        )
        self.states = list(self.state_space.states)
        self.state_indices = self.state_space.state_indices
        self.start_state = (0,)
        self.pos = self.start_state
        self.steps = 0
        self.successors = [
            [self._successors(s, a) for a in range(self.act_dim)]
            for s in range(self.n)
        ]
        self.reset_successors = [
            [(False,) * len(self.successors[s][a]) for a in range(self.act_dim)]
            for s in range(self.n)
        ]

    @property
    def n_states(self) -> int:
        return self.n

    @property
    def reward_rate_steps(self) -> int:
        return 8 + 2 * self.n

    @property
    def max_reward(self) -> float:
        return max(self.reward_left, self.reward_right)

    def _outcomes(self, s: int, action: int) -> dict[int, float]:
        """Next-state distribution for (s, action)."""
        if action == self.ACTION_LEFT:
            return {max(s - 1, 0): 1.0}
        if s == 0:
            return {1: self.BANK_FORWARD, 0: 1.0 - self.BANK_FORWARD}
        if s == self.n - 1:
            return {s - 1: 1.0 - self.BANK_FORWARD, s: self.BANK_FORWARD}
        outcomes = {s + 1: self.p_right, s - 1: self.p_back}
        outcomes[s] = 1.0 - self.p_right - self.p_back
        return {t: p for t, p in outcomes.items() if p > 0.0}

    def _successors(self, s: int, action: int) -> tuple[int, ...]:
        # the agent is told only the allowed successors, not the dynamics
        if not self.neighbors_only:
            return tuple(range(self.n))
        if s == 0:
            return (0, 1)
        if s == self.n - 1:
            return (s - 1, s)
        return (s - 1, s, s + 1)

    def expected_reward(self, s: int, action: int) -> float:
        if s == 0 and action == self.ACTION_LEFT:
            return self.reward_left
        if s == self.n - 1 and action == self.ACTION_RIGHT:
            return self.reward_right * self.BANK_FORWARD
        return 0.0

    def true_mdp(self) -> tuple[np.ndarray, np.ndarray]:
        p = np.zeros((self.n, self.act_dim, self.n))
        r = np.zeros((self.n, self.act_dim))
        for s in range(self.n):
            for a in range(self.act_dim):
                for target, prob in self._outcomes(s, a).items():
                    p[s, a, target] = prob
                r[s, a] = self.expected_reward(s, a)
        return p, r

    def pos_to_idx(self, state: tuple[int, ...]) -> int:
        return self.state_space.index_of(state)

    def idx_to_pos(self, idx: int) -> tuple[int, ...]:
        return self.states[idx]

    # Grid-renderer adapters: the maze views draw a 1 x n strip
    @property
    def locations(self) -> list[tuple[int, int]]:
        return [(0, c) for c in range(self.n)]

    @property
    def start(self) -> tuple[int, int]:
        return (0, self.start_state[0])

    def state_from_flag_mask(self, row: int, column: int, mask: int) -> tuple[int, ...]:
        return (column,)

    def flag_mask_from_state(self, state: tuple[int, ...]) -> int:
        return 0

    def most_visited_flag_states(self, state_occupancy: np.ndarray) -> np.ndarray:
        return np.zeros((1, self.n), dtype=np.int8)

    def state_grid(self, values: np.ndarray, flag_state=0) -> np.ndarray:
        return np.asarray(values, dtype=np.float32).reshape(1, self.n)

    @staticmethod
    def grid_state(state: tuple[int, ...]) -> tuple[int, int]:
        return (0, state[0])

    def would_action_hit_wall(self, state: tuple[int, ...], action: int) -> bool:
        return False

    def reset(self) -> tuple[int, ...]:
        self.pos = self.start_state
        self.steps = 0
        self.last_expected_reward = 0.0
        return self.pos

    def step(self, action: int) -> tuple[tuple[int, ...], float, bool]:
        if action not in (self.ACTION_LEFT, self.ACTION_RIGHT):
            raise ValueError(f"Unknown action: {action}")
        self.steps += 1
        s = self.pos[0]
        outcomes = self._outcomes(s, int(action))
        targets = list(outcomes)
        next_s = int(self.rng.choice(targets, p=list(outcomes.values())))
        self.pos = (next_s,)
        reward = self.reward_left if s == 0 and action == self.ACTION_LEFT else 0.0
        if s == self.n - 1 and action == self.ACTION_RIGHT and next_s == s:
            reward = self.reward_right
        self.last_expected_reward = self.expected_reward(s, int(action))
        return self.pos, reward, False
