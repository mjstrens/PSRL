from __future__ import annotations

from itertools import product
import numpy as np

from state_space import IntegerVectorSpace


class DeardenMazeEnv:
    """The Dearden Maze environment used by acguez/bamcp."""

    # 0: Up, 1: Down, 2: Left, 3: Right
    DELTAS = {
        0: (-1, 0),
        1: (1, 0),
        2: (0, -1),
        3: (0, 1),
    }
    PERPENDICULAR_ACTIONS = {
        0: (2, 3),
        1: (2, 3),
        2: (0, 1),
        3: (0, 1),
    }
    ROWS = 6
    COLS = 7
    BIG_MAZE_SCALE = 3
    WALLS = {
        (0, 1), (1, 1),
        (0, 4), (1, 4),
        (3, 0), (3, 1),
        (3, 5), (3, 6),
        (5, 6),
    }
    FLAG_LOCATIONS = {
        (5, 0): 0,
        (0, 2): 1,
        (4, 6): 2,
    }
    FLAG_COUNT = 3
    FLAG_STATE_COUNT = 1 << FLAG_COUNT
    # flags held -> ((reward, probability), ...) at the goal when stochastic_reward is on;
    # the means (1, 2, 3) equal the deterministic reward
    STOCHASTIC_REWARDS = {
        1: ((1.0, 1.0),),
        2: ((1.0, 0.5), (3.0, 0.5)),
        3: ((1.0, 0.75), (9.0, 0.25)),
    }

    def __init__(
        self,
        slip_prob: float = 0.1,
        seed: int = 42,
        neighbors_only: bool = True,
        include_wall_states: bool = False,
        big_maze: bool = False,
        stochastic_reward: bool | None = None,
    ):
        if big_maze and not neighbors_only:
            raise ValueError("Big Maze requires immediate-neighbour successors.")
        self.big_maze = bool(big_maze)
        self.stochastic_reward = self.big_maze if stochastic_reward is None else bool(stochastic_reward)
        self.scale = self.BIG_MAZE_SCALE if self.big_maze else 1
        scale = self.scale
        self.rows = self.ROWS * scale
        self.cols = self.COLS * scale
        self.slip_prob = float(np.clip(slip_prob, 0.0, 0.5))
        self.neighbors_only = bool(neighbors_only)
        self.include_wall_states = bool(include_wall_states)
        self.rng = np.random.default_rng(seed)
        self.start = (0, 0)
        self.goal = (0, self.cols - 1)
        self.walls = {
            (row * scale + dr, col * scale + dc)
            for row, col in self.WALLS
            for dr in range(scale)
            for dc in range(scale)
        }
        self.flag_locations = {
            (row * scale + scale // 2, col * scale + scale // 2): flag
            for (row, col), flag in self.FLAG_LOCATIONS.items()
        }
        self.locations = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.include_wall_states or (r, c) not in self.walls
        ]
        self.location_indices = {location: i for i, location in enumerate(self.locations)}
        self.state_space = IntegerVectorSpace(
            dimensions=(
                ("row", 0, self.rows - 1),
                ("column", 0, self.cols - 1),
                *((f"flag_{index}", 0, 1) for index in range(self.FLAG_COUNT)),
            ),
            states=(
                (r, c, *flags)
                for r, c in self.locations
                for flags in product((0, 1), repeat=self.FLAG_COUNT)
            ),
        )
        self.states = list(self.state_space.states)
        self.state_indices = self.state_space.state_indices
        self.start_state = self.state_from_flag_mask(*self.start, 0)
        self.pos = self.start_state
        self.steps = 0
        self.successors, self.reset_successors = self._build_successors()
        self.last_goal_state = None
        self.last_expected_reward = 0.0

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def act_dim(self) -> int:
        return 4

    def pos_to_idx(self, state: tuple[int, ...]) -> int:
        return self.state_space.index_of(state)

    def idx_to_pos(self, idx: int) -> tuple[int, ...]:
        return self.states[idx]

    def state_from_flag_mask(self, row: int, column: int, mask: int) -> tuple[int, ...]:
        if not 0 <= mask < self.FLAG_STATE_COUNT:
            raise ValueError(
                f"Flag mask must be between 0 and {self.FLAG_STATE_COUNT - 1}."
            )
        return (
            row,
            column,
            *((mask >> index) & 1 for index in range(self.FLAG_COUNT)),
        )

    def flag_mask_from_state(self, state: tuple[int, ...]) -> int:
        return sum(
            int(flag) << index
            for index, flag in enumerate(state[2:])
        )

    def most_visited_flag_states(self, state_occupancy: np.ndarray) -> np.ndarray:
        if state_occupancy.shape != (self.n_states,):
            raise ValueError(
                f"Expected {self.n_states} state occupancies, "
                f"received shape {state_occupancy.shape}."
            )

        flag_states = np.full((self.rows, self.cols), -1, dtype=np.int8)
        for r, c in self.locations:
            indices = [
                self.pos_to_idx(self.state_from_flag_mask(r, c, mask))
                for mask in range(self.FLAG_STATE_COUNT)
            ]
            flag_states[r, c] = int(np.argmax(state_occupancy[indices]))
        return flag_states

    def state_grid(
        self,
        values: np.ndarray,
        flag_state: int | np.ndarray,
    ) -> np.ndarray:
        if isinstance(flag_state, np.ndarray) and flag_state.shape != (
            self.rows,
            self.cols,
        ):
            raise ValueError(
                f"Expected flag-state map shape {(self.rows, self.cols)}, "
                f"received shape {flag_state.shape}."
            )

        grid = np.full((self.rows, self.cols), np.nan, dtype=np.float32)
        for r, c in self.locations:
            state_flags = (
                int(flag_state[r, c])
                if isinstance(flag_state, np.ndarray)
                else flag_state
            )
            grid[r, c] = float(
                values[self.pos_to_idx(self.state_from_flag_mask(r, c, state_flags))]
            )
        return grid

    def _state_after_departure(
        self,
        state: tuple[int, ...],
        destination: tuple[int, int],
    ) -> tuple[int, ...]:
        flags = list(state[2:])
        if destination != state[:2]:
            flag_index = self.flag_locations.get(state[:2])
            if flag_index is not None:
                flags[flag_index] = 1
        return (*destination, *flags)

    def _move(self, state: tuple[int, ...], action: int) -> tuple[int, ...]:
        r, c = state[:2]
        dr, dc = self.DELTAS[action]
        next_location = (r + dr, c + dc)
        if (
            next_location not in self.walls
            and 0 <= next_location[0] < self.rows
            and 0 <= next_location[1] < self.cols
        ):
            r, c = next_location
        return self._state_after_departure(state, (r, c))

    def would_action_hit_wall(
        self,
        state: tuple[int, ...],
        action: int,
    ) -> bool:
        r, c = state[:2]
        dr, dc = self.DELTAS[action]
        return (r + dr, c + dc) in self.walls

    def _build_successors(
        self,
    ) -> tuple[list[list[tuple[int, ...]]], list[list[tuple[bool, ...]]]]:
        successors = []
        reset_successors = []
        for state in self.states:
            if state[:2] == self.goal:
                allowable = (self.pos_to_idx(self.start_state),)
                allowable_resets = (True,)
            elif not self.neighbors_only:
                allowable = tuple(range(self.n_states))
                allowable_resets = (False,) * self.n_states
            else:
                possible_successors = [self.pos_to_idx(state)]
                possible_resets = [False]
                for direction in range(self.act_dim):
                    r, c = state[:2]
                    dr, dc = self.DELTAS[direction]
                    next_location = (r + dr, c + dc)
                    if (
                        self.include_wall_states
                        and next_location in self.walls
                    ):
                        successor = self._state_after_departure(
                            state,
                            next_location,
                        )
                    else:
                        successor = self._move(state, direction)
                    is_reset = successor[:2] == self.goal
                    if successor[:2] == self.goal:
                        successor = self.start_state
                    successor_index = self.pos_to_idx(successor)
                    if successor_index in possible_successors:
                        existing_index = possible_successors.index(successor_index)
                        possible_resets[existing_index] |= is_reset
                    else:
                        possible_successors.append(successor_index)
                        possible_resets.append(is_reset)
                allowable = tuple(possible_successors)
                allowable_resets = tuple(possible_resets)
            successors.append([allowable] * self.act_dim)
            reset_successors.append([allowable_resets] * self.act_dim)
        return successors, reset_successors

    def reset(self) -> tuple[int, ...]:
        self.pos = self.start_state
        self.steps = 0
        self.last_goal_state = None
        return self.pos

    def _goal_reward(self, flag_count: int) -> float:
        if not self.stochastic_reward or flag_count == 0:
            return float(flag_count)
        outcomes = self.STOCHASTIC_REWARDS[flag_count]
        rewards, probabilities = zip(*outcomes)
        return float(self.rng.choice(rewards, p=probabilities))

    @property
    def max_reward(self) -> float:
        if self.stochastic_reward:
            return max(r for outcomes in self.STOCHASTIC_REWARDS.values() for r, _ in outcomes)
        return float(self.FLAG_COUNT)

    def step(self, action: int) -> tuple[tuple[int, ...], float, bool]:
        if action not in self.DELTAS:
            raise ValueError(f"Unknown action: {action}")

        self.steps += 1
        self.last_goal_state = None
        self.last_expected_reward = 0.0
        chosen_action = int(action)
        if self.slip_prob > 0.0 and self.rng.random() < self.slip_prob:
            chosen_action = int(self.rng.choice(self.PERPENDICULAR_ACTIONS[chosen_action]))

        self.pos = self._move(self.pos, chosen_action)
        if self.pos[:2] == self.goal:
            reward = self._goal_reward(sum(self.pos[2:]))
            self.last_expected_reward = float(sum(self.pos[2:]))
            self.last_goal_state = self.pos
            self.pos = self.start_state
            return self.pos, reward, True
        return self.pos, 0.0, False
