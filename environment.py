from __future__ import annotations

import numpy as np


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

    def __init__(
        self,
        slip_prob: float = 0.1,
        seed: int = 42,
        neighbors_only: bool = True,
        include_wall_states: bool = False,
    ):
        self.rows = self.ROWS
        self.cols = self.COLS
        self.slip_prob = float(np.clip(slip_prob, 0.0, 0.5))
        self.neighbors_only = bool(neighbors_only)
        self.include_wall_states = bool(include_wall_states)
        self.rng = np.random.default_rng(seed)
        self.start = (0, 0)
        self.goal = (0, 6)
        self.walls = set(self.WALLS)
        self.locations = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.include_wall_states or (r, c) not in self.walls
        ]
        self.location_indices = {location: i for i, location in enumerate(self.locations)}
        self.states = [
            (r, c, flags)
            for r, c in self.locations
            for flags in range(self.FLAG_STATE_COUNT)
        ]
        self.state_indices = {state: i for i, state in enumerate(self.states)}
        self.start_state = (self.start[0], self.start[1], 0)
        self.pos = self.start_state
        self.steps = 0
        self.successors = self._build_successors()
        self.last_goal_state = None

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def act_dim(self) -> int:
        return 4

    def pos_to_idx(self, state: tuple[int, int, int]) -> int:
        return self.state_indices[state]

    def idx_to_pos(self, idx: int) -> tuple[int, int, int]:
        return self.states[idx]

    def most_visited_flag_states(self, state_occupancy: np.ndarray) -> np.ndarray:
        if state_occupancy.shape != (self.n_states,):
            raise ValueError(
                f"Expected {self.n_states} state occupancies, "
                f"received shape {state_occupancy.shape}."
            )

        flag_states = np.full((self.rows, self.cols), -1, dtype=np.int8)
        for r, c in self.locations:
            indices = [
                self.pos_to_idx((r, c, flags))
                for flags in range(self.FLAG_STATE_COUNT)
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
            grid[r, c] = float(values[self.pos_to_idx((r, c, state_flags))])
        return grid

    def _move(self, state: tuple[int, int, int], action: int) -> tuple[int, int, int]:
        r, c, flags = state
        dr, dc = self.DELTAS[action]
        next_location = (r + dr, c + dc)
        if (
            next_location not in self.walls
            and 0 <= next_location[0] < self.rows
            and 0 <= next_location[1] < self.cols
        ):
            r, c = next_location
        flag_index = self.FLAG_LOCATIONS.get((r, c))
        if flag_index is not None:
            flags |= 1 << flag_index
        return r, c, flags

    def would_action_hit_wall(
        self,
        state: tuple[int, int, int],
        action: int,
    ) -> bool:
        r, c, _ = state
        dr, dc = self.DELTAS[action]
        return (r + dr, c + dc) in self.walls

    def _build_successors(self) -> list[list[tuple[int, ...]]]:
        successors = []
        for state in self.states:
            if state[:2] == self.goal:
                allowable = (self.pos_to_idx(self.start_state),)
            elif not self.neighbors_only:
                allowable = tuple(range(self.n_states))
            else:
                possible_successors = [self.pos_to_idx(state)]
                for direction in range(self.act_dim):
                    r, c, flags = state
                    dr, dc = self.DELTAS[direction]
                    next_location = (r + dr, c + dc)
                    if (
                        self.include_wall_states
                        and next_location in self.walls
                    ):
                        successor = (*next_location, flags)
                    else:
                        successor = self._move(state, direction)
                    if successor[:2] == self.goal:
                        successor = self.start_state
                    possible_successors.append(self.pos_to_idx(successor))
                allowable = tuple(dict.fromkeys(possible_successors))
            successors.append([allowable] * self.act_dim)
        return successors

    def reset(self) -> tuple[int, int, int]:
        self.pos = self.start_state
        self.steps = 0
        self.last_goal_state = None
        return self.pos

    def step(self, action: int) -> tuple[tuple[int, int, int], float, bool]:
        if action not in self.DELTAS:
            raise ValueError(f"Unknown action: {action}")

        self.steps += 1
        self.last_goal_state = None
        chosen_action = int(action)
        if self.slip_prob > 0.0 and self.rng.random() < self.slip_prob:
            chosen_action = int(self.rng.choice(self.PERPENDICULAR_ACTIONS[chosen_action]))

        self.pos = self._move(self.pos, chosen_action)
        if self.pos[:2] == self.goal:
            reward = float(bin(int(self.pos[2])).count("1"))
            self.last_goal_state = self.pos
            self.pos = self.start_state
            return self.pos, reward, True
        return self.pos, 0.0, False
