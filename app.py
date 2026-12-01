import math
import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EPISODE_STEP_LIMIT = 50
HYPOTHESIS_RESAMPLE_INTERVAL = 24
MAX_DISPLAYED_TRAJECTORIES = 20
VALUE_COLOR_MIN = 0.0
VALUE_COLOR_MAX = 30.0
TRAJECTORY_VALUE_COLOR_MAX = 250.0
MOST_VISITED_FLAG_STATES = -1
DEFAULT_ZERO_REWARD_PROBABILITY = 0.95

try:
    import matplotlib as _mpl
    from matplotlib import cm as _mpl_cm
except ImportError:
    _mpl = None
    _mpl_cm = None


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
    ):
        self.rows = self.ROWS
        self.cols = self.COLS
        self.slip_prob = float(np.clip(slip_prob, 0.0, 0.5))
        self.neighbors_only = bool(neighbors_only)
        self.rng = np.random.default_rng(seed)
        self.start = (0, 0)
        self.goal = (0, 6)
        self.walls = set(self.WALLS)
        self.locations = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.walls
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

    def _build_successors(self) -> list[list[tuple[int, ...]]]:
        successors = []
        for state in self.states:
            if state[:2] == self.goal:
                allowable = (self.pos_to_idx(self.start_state),)
            elif not self.neighbors_only:
                allowable = tuple(range(self.n_states))
            else:
                allowable = tuple(
                    dict.fromkeys(
                        (
                            self.pos_to_idx(state),
                            *(
                                self.pos_to_idx(self._move(state, direction))
                                for direction in range(self.act_dim)
                            ),
                        )
                    )
                )
            successors.append([allowable] * self.act_dim)
        return successors

    def reset(self) -> tuple[int, int, int]:
        self.pos = self.start_state
        self.steps = 0
        return self.pos

    def step(self, action: int) -> tuple[tuple[int, int, int], float, bool]:
        if action not in self.DELTAS:
            raise ValueError(f"Unknown action: {action}")

        self.steps += 1
        if self.pos[:2] == self.goal:
            reward = float(int(self.pos[2]).bit_count())
            self.pos = self.start_state
            return self.pos, reward, False

        chosen_action = int(action)
        if self.slip_prob > 0.0 and self.rng.random() < self.slip_prob:
            chosen_action = int(self.rng.choice(self.PERPENDICULAR_ACTIONS[chosen_action]))

        self.pos = self._move(self.pos, chosen_action)
        return self.pos, 0.0, False


class StrensBayesianDP:
    """Bayesian DP with configurable transition and zero-inflated reward priors."""

    REWARD_PRIOR_MEAN = 0.0
    REWARD_PRIOR_STD = 1.0

    def __init__(
        self,
        env: DeardenMazeEnv,
        gamma: float = 0.99,
        zero_reward_probability: float = DEFAULT_ZERO_REWARD_PROBABILITY,
    ):
        if not math.isfinite(zero_reward_probability) or not (
            0.0 <= zero_reward_probability <= 1.0
        ):
            raise ValueError("zero_reward_probability must be between 0 and 1.")
        self.env = env
        self.gamma = float(gamma)
        self.zero_reward_probability = float(zero_reward_probability)
        n_s = env.n_states
        n_a = env.act_dim
        max_successors = max(
            len(env.successors[s][a])
            for s in range(n_s)
            for a in range(n_a)
        )
        self.successor_indices = np.zeros((n_s, n_a, max_successors), dtype=np.int32)
        self.successor_mask = np.zeros((n_s, n_a, max_successors), dtype=bool)
        for s in range(n_s):
            for a in range(n_a):
                successors = env.successors[s][a]
                self.successor_indices[s, a, :len(successors)] = successors
                self.successor_mask[s, a, :len(successors)] = True

        self.transition_counts = np.zeros_like(self.successor_indices, dtype=np.float64)
        self.r_counts = np.zeros((n_s, n_a), dtype=np.float64)
        self.r_sums = np.zeros((n_s, n_a), dtype=np.float64)
        self.r_sums_sq = np.zeros((n_s, n_a), dtype=np.float64)

    def update_model(
        self,
        state: tuple[int, int, int],
        action: int,
        next_state: tuple[int, int, int],
        reward: float,
    ) -> None:
        s = self.env.pos_to_idx(state)
        a = int(action)
        successor = self.env.pos_to_idx(next_state)
        slots = np.flatnonzero(
            self.successor_mask[s, a]
            & (self.successor_indices[s, a] == successor)
        )
        if not len(slots):
            raise ValueError(
                f"Observed transition {state} --{action}--> {next_state} "
                "is outside the maze topology."
            )
        self.transition_counts[s, a, slots[0]] += 1.0
        self.r_counts[s, a] += 1.0
        self.r_sums[s, a] += float(reward)
        self.r_sums_sq[s, a] += float(reward) ** 2

    def _mean_rewards(self) -> np.ndarray:
        means = np.full_like(self.r_sums, self.REWARD_PRIOR_MEAN)
        observed = self.r_counts > 0
        means[observed] = self.r_sums[observed] / self.r_counts[observed]
        return means

    def _sample_rewards(self, rng: np.random.Generator) -> np.ndarray:
        means = self._mean_rewards()
        samples = np.empty_like(means)
        unobserved = self.r_counts == 0
        unobserved_count = int(np.sum(unobserved))
        zero_draws = rng.random(unobserved_count) < self.zero_reward_probability
        unobserved_samples = np.zeros(unobserved_count, dtype=np.float64)
        nonzero_draws = ~zero_draws
        if np.any(nonzero_draws):
            unobserved_samples[nonzero_draws] = rng.normal(
                self.REWARD_PRIOR_MEAN,
                self.REWARD_PRIOR_STD,
                size=int(np.sum(nonzero_draws)),
            )
        samples[unobserved] = unobserved_samples

        observed = ~unobserved
        if np.any(observed):
            counts = self.r_counts[observed]
            sample_means = means[observed]
            sample_variances = np.maximum(
                self.r_sums_sq[observed] / counts - sample_means**2,
                0.0,
            )
            precision_gamma = rng.gamma(counts / 2.0, scale=1.0)
            precision = np.sqrt(
                2.0
                * precision_gamma
                / (
                    counts * sample_variances
                    + self.REWARD_PRIOR_STD**2
                )
            )
            sigma = 1.0 / precision
            samples[observed] = rng.normal(
                sample_means,
                sigma / np.sqrt(counts),
            )
        return samples

    def sample_mdp(
        self,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        counts = self.transition_counts
        observed = self.successor_mask & (counts > 0)
        unseen = self.successor_mask & ~observed
        unseen_count = np.sum(unseen, axis=2)

        selection_keys = rng.random(counts.shape)
        selection_keys[~unseen] = np.inf
        selected_slots = np.argmin(selection_keys, axis=2)
        has_unseen = unseen_count > 0
        new_successor = np.zeros_like(self.successor_mask)
        rows, actions = np.nonzero(has_unseen)
        new_successor[rows, actions, selected_slots[rows, actions]] = True
        active = observed | new_successor

        weights = np.zeros_like(counts)
        weights[active] = rng.gamma(counts[active] + 1.0, scale=1.0)
        p_model = weights / np.sum(weights, axis=2, keepdims=True)
        return p_model, self._sample_rewards(rng)

    def posterior_mean_mdp(self) -> tuple[np.ndarray, np.ndarray]:
        counts = self.transition_counts
        observed = self.successor_mask & (counts > 0)
        unseen = self.successor_mask & ~observed
        unseen_count = np.sum(unseen, axis=2, keepdims=True)
        support_size = np.sum(observed, axis=2, keepdims=True) + (unseen_count > 0)
        denominator = np.sum(counts, axis=2, keepdims=True) + support_size

        p_mean = np.zeros_like(counts)
        observed_probabilities = np.divide(
            counts + 1.0,
            denominator,
            out=np.zeros_like(counts),
            where=observed & (denominator > 0),
        )
        unseen_probabilities = np.divide(
            1.0,
            unseen_count * denominator,
            out=np.zeros_like(counts),
            where=unseen & (denominator > 0),
        )
        p_mean[observed] = observed_probabilities[observed]
        p_mean[unseen] = unseen_probabilities[unseen]
        return p_mean, self._mean_rewards()

    def solve_dp(
        self,
        p_model: np.ndarray,
        r_model: np.ndarray,
        tol: float = 1e-4,
        max_iters: int = 20_000,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.zeros(self.env.n_states, dtype=np.float64)
        for _ in range(max_iters):
            successor_values = values[self.successor_indices]
            q_table = r_model + self.gamma * np.sum(
                p_model * successor_values,
                axis=2,
            )
            next_values = np.max(q_table, axis=1)
            difference = float(np.max(np.abs(next_values - values)))
            values = next_values
            if difference < tol:
                break
        else:
            raise RuntimeError(
                f"Value iteration did not converge within {max_iters} iterations."
            )

        successor_values = values[self.successor_indices]
        q_table = r_model + self.gamma * np.sum(
            p_model * successor_values,
            axis=2,
        )
        return values, q_table

    def stationary_state_occupancy(
        self,
        p_model: np.ndarray,
        q_table: np.ndarray,
    ) -> np.ndarray:
        policy = np.argmax(q_table, axis=1)
        states = np.arange(self.env.n_states)
        successor_indices = self.successor_indices[states, policy]
        successor_probabilities = p_model[states, policy]

        transition_matrix = np.zeros(
            (self.env.n_states, self.env.n_states),
            dtype=np.float64,
        )
        for state in states:
            np.add.at(
                transition_matrix[state],
                successor_indices[state],
                successor_probabilities[state],
            )

        system = transition_matrix.T - np.eye(self.env.n_states)
        system[-1, :] = 1.0
        right_hand_side = np.zeros(self.env.n_states, dtype=np.float64)
        right_hand_side[-1] = 1.0
        occupancy = np.linalg.solve(system, right_hand_side)

        if np.any(occupancy < -1e-10):
            raise RuntimeError("Stationary state occupancy has negative probabilities.")
        occupancy = np.maximum(occupancy, 0.0)
        total = float(np.sum(occupancy))
        if not math.isfinite(total) or total <= 0.0:
            raise RuntimeError("Stationary state occupancy could not be normalized.")
        occupancy /= total
        residual = float(
            np.max(np.abs(transition_matrix.T @ occupancy - occupancy))
        )
        if residual > 1e-8:
            raise RuntimeError(
                f"Stationary state occupancy residual is too large: {residual:g}."
            )
        return occupancy


def compute_value_map(
    agent: StrensBayesianDP,
    mdp_model: tuple[np.ndarray, np.ndarray],
    flag_state: int | np.ndarray = 0,
) -> np.ndarray:
    """Return a value slice for one flag mask or a per-cell flag-state map."""
    p_model, r_model = mdp_model
    v_table, _ = agent.solve_dp(p_model, r_model)
    return _value_table_to_grid(agent, v_table, flag_state)


def _value_table_to_grid(
    agent: StrensBayesianDP,
    v_table: np.ndarray,
    flag_state: int | np.ndarray = 0,
) -> np.ndarray:
    return agent.env.state_grid(v_table, flag_state)


def compute_greedy_policy_grid(
    agent: StrensBayesianDP,
    mdp_model: tuple[np.ndarray, np.ndarray] | None = None,
    flag_state: int | np.ndarray = 0,
) -> np.ndarray:
    """Return greedy actions for one flag mask or a per-cell flag-state map."""
    if mdp_model is None:
        mdp_model = agent.posterior_mean_mdp()

    p_model, r_model = mdp_model
    _, q_table = agent.solve_dp(p_model, r_model)
    greedy = np.full((agent.env.rows, agent.env.cols), -1, dtype=np.int32)
    for r, c in agent.env.locations:
        if (r, c) != agent.env.goal:
            state_flags = (
                int(flag_state[r, c])
                if isinstance(flag_state, np.ndarray)
                else flag_state
            )
            state_idx = agent.env.pos_to_idx((r, c, state_flags))
            greedy[r, c] = int(np.argmax(q_table[state_idx]))
    return greedy


def _value_to_rgb(norm: float, cmap_name: str = "viridis") -> tuple[int, int, int]:
    """Map normalized value norm in [0, 1] to an RGB tuple using a heatmap colormap."""
    t = float(np.clip(norm, 0.0, 1.0))
    if _mpl_cm is not None:
        cmap_registry = getattr(_mpl, "colormaps", None)
        if cmap_registry is not None:
            rgba = cmap_registry[cmap_name](t)
        else:
            rgba = _mpl_cm.get_cmap(cmap_name)(t)
        return (int(round(rgba[0] * 255.0)), int(round(rgba[1] * 255.0)), int(round(rgba[2] * 255.0)))

    stops = [
        (0.0, (68, 1, 84)),
        (0.33, (59, 82, 139)),
        (0.66, (33, 145, 140)),
        (1.0, (253, 231, 37)),
    ]
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        if p0 <= t <= p1:
            w = (t - p0) / max(p1 - p0, 1e-9)
            return (
                int(round(c0[0] + w * (c1[0] - c0[0]))),
                int(round(c0[1] + w * (c1[1] - c0[1]))),
                int(round(c0[2] + w * (c1[2] - c0[2]))),
            )
    return stops[-1][1]


def _luminance(rgb: tuple[int, int, int]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _load_font(cell_px: int):
    font_size = max(10, int(cell_px * 0.22))
    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(font_path, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_action_arrow(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    action: int,
    color: tuple[int, int, int],
    length: float = 10.0,
):
    """Draw an arrow matching the environment's action direction."""
    if action not in DeardenMazeEnv.DELTAS:
        return

    dr, dc = DeardenMazeEnv.DELTAS[action]
    dx, dy = float(dc), float(dr)
    half = length * 0.5
    x_start, y_start = cx - dx * half, cy - dy * half
    x_end, y_end = cx + dx * half, cy + dy * half
    head_length = length * 0.38
    head_width = length * 0.42
    perp_x, perp_y = -dy, dx
    head_base_x = x_end - dx * head_length
    head_base_y = y_end - dy * head_length

    draw.line([(x_start, y_start), (x_end, y_end)], fill=color, width=3)
    draw.polygon(
        [
            (x_end, y_end),
            (head_base_x + perp_x * head_width / 2, head_base_y + perp_y * head_width / 2),
            (head_base_x - perp_x * head_width / 2, head_base_y - perp_y * head_width / 2),
        ],
        fill=color,
    )


def _draw_start_goal_icons(draw: ImageDraw.ImageDraw, env: DeardenMazeEnv, cell_px: int):
    font = _load_font(cell_px)
    radius = cell_px * 0.16
    for position, label in ((env.start, "S"), (env.goal, "G")):
        cell_x = position[1] * cell_px
        cell_y = position[0] * cell_px
        center_x = cell_x + cell_px - radius - 4
        center_y = cell_y + radius + 4
        draw.ellipse(
            (center_x - radius, center_y - radius, center_x + radius, center_y + radius),
            fill=(34, 197, 94),
            outline=(248, 250, 252),
            width=2,
        )
        label_box = draw.textbbox((0, 0), label, font=font)
        label_x = center_x - (label_box[2] - label_box[0]) / 2 - label_box[0]
        label_y = center_y - (label_box[3] - label_box[1]) / 2 - label_box[1]
        draw.text((label_x, label_y), label, fill=(255, 255, 255), font=font)


def _draw_flag_icons(
    draw: ImageDraw.ImageDraw,
    env: DeardenMazeEnv,
    cell_px: int,
    flag_state: int | np.ndarray,
):
    for location, flag_index in env.FLAG_LOCATIONS.items():
        state_flags = (
            int(flag_state[location])
            if isinstance(flag_state, np.ndarray)
            else flag_state
        )
        cell_x = location[1] * cell_px
        cell_y = location[0] * cell_px
        pole_x = cell_x + cell_px * 0.24
        pole_top = cell_y + cell_px * 0.2
        pole_bottom = cell_y + cell_px * 0.8
        color = (34, 197, 94) if state_flags & (1 << flag_index) else (245, 158, 11)
        draw.line(
            [(pole_x, pole_top), (pole_x, pole_bottom)],
            fill=(15, 23, 42),
            width=2,
        )
        draw.polygon(
            [
                (pole_x, pole_top),
                (pole_x + cell_px * 0.36, pole_top + cell_px * 0.12),
                (pole_x, pole_top + cell_px * 0.24),
            ],
            fill=color,
            outline=(15, 23, 42),
        )


def render_combined_view(
    env: DeardenMazeEnv,
    val_grid: np.ndarray,
    policy_grid: np.ndarray,
    cmap_name: str = "viridis",
    cell_px: int = 64,
    flag_state: int | np.ndarray = 0,
    vmin_fixed: float | None = None,
    vmax_fixed: float | None = None,
) -> np.ndarray:
    """Render heatmap expected discounted return, numeric value, and greedy action arrow per cell."""
    img = Image.new(
        "RGB",
        (env.cols * cell_px, env.rows * cell_px),
        color=(241, 245, 249),
    )
    draw = ImageDraw.Draw(img)
    font = _load_font(cell_px)

    valid_mask = ~np.isnan(val_grid)
    vmin = VALUE_COLOR_MIN if vmin_fixed is None else float(vmin_fixed)
    vmax = VALUE_COLOR_MAX if vmax_fixed is None else float(vmax_fixed)

    span = max(vmax - vmin, 1e-6)
    for r in range(env.rows):
        for c in range(env.cols):
            x0, y0 = c * cell_px, r * cell_px
            x1, y1 = x0 + cell_px, y0 + cell_px

            if (r, c) in env.walls or not valid_mask[r, c]:
                draw.rectangle([x0, y0, x1, y1], fill=(30, 41, 59), outline=(71, 85, 105))
                continue

            is_goal = (r, c) == env.goal
            val = float(val_grid[r, c])
            norm = float(np.clip((val - vmin) / span, 0.0, 1.0))
            cell_rgb = _value_to_rgb(norm, cmap_name=cmap_name)

            draw.rectangle([x0, y0, x1, y1], fill=cell_rgb, outline=(148, 163, 184))

            text_color = (15, 23, 42) if _luminance(cell_rgb) >= 140.0 else (248, 250, 252)
            action = -1 if is_goal else int(policy_grid[r, c])
            has_arrow = action in (0, 1, 2, 3)

            label = f"{val:.1f}"
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            label_center_x = x0 + cell_px * (0.34 if (r, c) == env.start else 0.5)
            tx = label_center_x - tw / 2.0 - bbox[0]
            y_center_target = y0 + (cell_px * 0.36 if has_arrow else cell_px * 0.5)
            ty = y_center_target - th / 2.0 - bbox[1]
            draw.text((tx, ty), label, fill=text_color, font=font)

            if has_arrow:
                arrow_y = y0 + cell_px * 0.74
                _draw_action_arrow(
                    draw,
                    cx=x0 + cell_px * 0.5,
                    cy=arrow_y,
                    action=action,
                    color=text_color,
                    length=max(12.0, cell_px * 0.32),
                )

    _draw_flag_icons(draw, env, cell_px, flag_state)
    _draw_start_goal_icons(draw, env, cell_px)

    return np.asarray(img, dtype=np.uint8)


def render_trajectory_history(
    env: DeardenMazeEnv,
    trajectories: list[dict],
    value_grid: np.ndarray | None = None,
    cmap_name: str = "viridis",
    cell_px: int = 64,
    flag_state: int | np.ndarray = 0,
) -> np.ndarray:
    """Render recent paths and highlight the latest path at its actual coordinates."""
    displayed_trajectories = trajectories[-MAX_DISPLAYED_TRAJECTORIES:]
    if displayed_trajectories:
        record = displayed_trajectories[-1]
        if "value_table" in record:
            value_grid = env.state_grid(record["value_table"], flag_state)
        else:
            value_grid = record["value_grid"]

    img = Image.new(
        "RGB",
        (env.cols * cell_px, env.rows * cell_px),
        color=(248, 250, 252),
    )
    draw = ImageDraw.Draw(img)

    valid_mask = (
        ~np.isnan(value_grid)
        if value_grid is not None
        else np.zeros((env.rows, env.cols), dtype=bool)
    )
    vmin = VALUE_COLOR_MIN
    vmax = TRAJECTORY_VALUE_COLOR_MAX
    value_span = max(vmax - vmin, 1e-6)

    for r in range(env.rows):
        for c in range(env.cols):
            x0, y0 = c * cell_px, r * cell_px
            x1, y1 = x0 + cell_px, y0 + cell_px
            if (r, c) in env.walls:
                fill = (30, 41, 59)
            elif valid_mask[r, c]:
                cell_value = float(value_grid[r, c])
                norm = float(np.clip((cell_value - vmin) / value_span, 0.0, 1.0))
                fill = _value_to_rgb(norm, cmap_name=cmap_name)
            else:
                fill = (248, 250, 252)
            draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(148, 163, 184), width=1)

    overlay = Image.new("RGBA", img.size, color=(0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    jitter_columns = math.ceil(math.sqrt(len(displayed_trajectories)))
    jitter_rows = math.ceil(len(displayed_trajectories) / max(jitter_columns, 1))
    jitter_spacing = 2.5
    for index, trajectory_record in enumerate(displayed_trajectories):
        trajectory = trajectory_record["trajectory"]
        if len(trajectory) < 2:
            continue
        row = index // jitter_columns
        row_start = row * jitter_columns
        row_count = min(jitter_columns, len(displayed_trajectories) - row_start)
        column = index - row_start
        is_latest = index == len(displayed_trajectories) - 1
        offset_x = 0.0 if is_latest else (column - (row_count - 1) / 2) * jitter_spacing
        offset_y = 0.0 if is_latest else (row - (jitter_rows - 1) / 2) * jitter_spacing
        points = [
            (
                state[1] * cell_px + cell_px / 2 + offset_x,
                state[0] * cell_px + cell_px / 2 + offset_y,
            )
            for state in trajectory
        ]
        color = (220, 38, 38, 200) if is_latest else (100, 100, 100, 100)
        overlay_draw.line(points, fill=color, width=4)

    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)
    _draw_flag_icons(draw, env, cell_px, flag_state)
    _draw_start_goal_icons(draw, env, cell_px)
    return np.asarray(img, dtype=np.uint8)


def _render_learning_curve(episode_returns: list[float]) -> np.ndarray:
    width, height = 720, 300
    img = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    font = _load_font(64)

    values = [float(value) for value in episode_returns]
    if not values:
        message = "Complete an episode to display episode returns."
        message_box = draw.textbbox((0, 0), message, font=font)
        draw.text(
            ((width - message_box[2]) / 2, height // 2),
            message,
            fill=(100, 116, 139),
            font=font,
        )
        return np.asarray(img, dtype=np.uint8)

    left, top, right, bottom = 64, 24, width - 20, height - 42
    low, high = min(values), max(values)
    padding = max((high - low) * 0.1, abs(low) * 0.05, 0.5)
    y_min, y_max = low - padding, high + padding

    for tick in range(5):
        fraction = tick / 4
        y = int(bottom - fraction * (bottom - top))
        value = y_min + fraction * (y_max - y_min)
        draw.line([(left, y), (right, y)], fill=(226, 232, 240), width=1)
        label = f"{value:.1f}"
        label_box = draw.textbbox((0, 0), label, font=font)
        draw.text(
            (left - label_box[2] - 8, y - (label_box[3] - label_box[1]) / 2),
            label,
            fill=(71, 85, 105),
            font=font,
        )

    draw.line([(left, top), (left, bottom), (right, bottom)], fill=(100, 116, 139), width=2)

    def point(index: int, value: float) -> tuple[int, int]:
        x_fraction = index / max(len(values) - 1, 1)
        x = int(left + x_fraction * (right - left))
        y = int(bottom - (value - y_min) / (y_max - y_min) * (bottom - top))
        return x, y

    raw_points = [point(i, value) for i, value in enumerate(values)]
    if len(raw_points) == 1:
        x, y = raw_points[0]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(59, 130, 246))
    else:
        draw.line(raw_points, fill=(59, 130, 246), width=2)

    window = min(10, len(values))
    averages = [
        float(np.mean(values[max(0, i - window + 1):i + 1]))
        for i in range(len(values))
    ]
    average_points = [point(i, value) for i, value in enumerate(averages)]
    if len(average_points) == 1:
        x, y = average_points[0]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(239, 68, 68))
    else:
        draw.line(average_points, fill=(239, 68, 68), width=3)

    draw.text((left, height - 30), "Episode 1", fill=(71, 85, 105), font=font)
    end_label = f"Episode {len(values)}"
    end_box = draw.textbbox((0, 0), end_label, font=font)
    draw.text((right - end_box[2], height - 30), end_label, fill=(71, 85, 105), font=font)
    legend_y = top + 5
    draw.line(
        [(right - 190, legend_y + 7), (right - 170, legend_y + 7)],
        fill=(59, 130, 246),
        width=2,
    )
    draw.text((right - 164, legend_y), "Episode return", fill=(71, 85, 105), font=font)
    draw.line(
        [(right - 92, legend_y + 7), (right - 72, legend_y + 7)],
        fill=(239, 68, 68),
        width=3,
    )
    draw.text((right - 66, legend_y), "Avg(10)", fill=(71, 85, 105), font=font)
    return np.asarray(img, dtype=np.uint8)


def render_views(
    session: dict,
    flag_state: int | np.ndarray = 0,
    cmap_name: str = "viridis",
    mdp_model: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    env = session["env"]
    agent = session["agent"]
    if mdp_model is None:
        mdp_model = agent.posterior_mean_mdp()
    val_grid = compute_value_map(agent, mdp_model, flag_state)
    policy_grid = compute_greedy_policy_grid(
        agent,
        mdp_model=mdp_model,
        flag_state=flag_state,
    )
    return render_combined_view(
        env,
        val_grid,
        policy_grid,
        cmap_name=cmap_name,
        flag_state=flag_state,
    )


def init_session(
    gamma: float = 0.99,
    seed: int = 7,
    neighbors_only: bool = True,
    zero_reward_probability: float = DEFAULT_ZERO_REWARD_PROBABILITY,
):
    env = DeardenMazeEnv(
        slip_prob=0.1,
        seed=seed,
        neighbors_only=neighbors_only,
    )
    agent = StrensBayesianDP(
        env=env,
        gamma=float(gamma),
        zero_reward_probability=zero_reward_probability,
    )
    env.reset()
    return {
        "env": env,
        "agent": agent,
        "rng": np.random.default_rng(seed),
        "rollout_rng": np.random.default_rng(seed + 1),
        "gamma": float(gamma),
        "neighbors_only": bool(neighbors_only),
        "zero_reward_probability": float(zero_reward_probability),
        "total_steps": 0,
        "training_reward": 0.0,
        "episode_returns": [],
        "goals_reached": 0,
        "episode_steps": 0,
        "trajectory_history": [],
        "active_trajectory": [env.start_state],
        "steps_since_hypothesis": HYPOTHESIS_RESAMPLE_INTERVAL,
        "hypothesis_q_table": None,
        "hypothesis_value_table": None,
        "current_q_table": None,
        "current_value_table": None,
    }


def _display_trajectories(session: dict) -> list[dict]:
    return list(session["trajectory_history"][-MAX_DISPLAYED_TRAJECTORIES:])


def _render_current_charts(
    session: dict,
    cmap_name: str,
    flag_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    env = session["env"]
    agent = session["agent"]
    mdp_model = agent.posterior_mean_mdp()
    value_table, q_table = agent.solve_dp(*mdp_model)
    session["current_value_table"] = value_table
    session["current_q_table"] = q_table
    if flag_state == MOST_VISITED_FLAG_STATES:
        occupancy = agent.stationary_state_occupancy(
            mdp_model[0],
            q_table,
        )
        display_flag_states = env.most_visited_flag_states(occupancy)
    else:
        display_flag_states = flag_state

    mean_value_grid = env.state_grid(value_table, display_flag_states)
    policy_grid = np.full((env.rows, env.cols), -1, dtype=np.int32)
    for r, c in env.locations:
        if (r, c) != env.goal:
            state_flags = (
                int(display_flag_states[r, c])
                if isinstance(display_flag_states, np.ndarray)
                else display_flag_states
            )
            policy_grid[r, c] = int(
                np.argmax(q_table[env.pos_to_idx((r, c, state_flags))])
            )
    combined_img = render_combined_view(
        env,
        mean_value_grid,
        policy_grid,
        cmap_name=cmap_name,
        flag_state=display_flag_states,
    )
    trajectory_img = render_trajectory_history(
        env,
        _display_trajectories(session),
        value_grid=mean_value_grid,
        cmap_name=cmap_name,
        flag_state=display_flag_states,
    )
    learning_curve = _render_learning_curve(session["episode_returns"])
    return combined_img, trajectory_img, learning_curve


def _flag_state_description(flag_state: int) -> str:
    if flag_state == MOST_VISITED_FLAG_STATES:
        return (
            "per-cell most-visited flag states under posterior-mean DP occupancy "
            "(ties use 000)"
        )
    return f"flag mask {flag_state:03b}"


def reset_agent(
    gamma: float,
    cmap_name: str,
    flag_state: int,
    neighbors_only: bool,
    zero_reward_probability: float,
):
    new_session = init_session(
        gamma,
        neighbors_only=neighbors_only,
        zero_reward_probability=zero_reward_probability,
    )
    combined_img, trajectory_img, learning_curve = _render_current_charts(
        new_session,
        cmap_name,
        flag_state,
    )
    status = (
        f"Reset to the Dearden Maze environment: 33 locations, 3 flags, 0.1 slip; "
        f"gamma={float(gamma):g}, P(reward=0)={zero_reward_probability:.0%}, "
        f"{_flag_state_description(flag_state)}."
    )
    return new_session, combined_img, trajectory_img, status, learning_curve


def run_training(
    gamma: float,
    cmap_name: str,
    flag_state: int,
    neighbors_only: bool,
    zero_reward_probability: float,
    session: dict | None,
):
    if (
        session is None
        or abs(session["gamma"] - float(gamma)) > 1e-9
        or session.get("neighbors_only", True) != bool(neighbors_only)
        or abs(
            session.get(
                "zero_reward_probability",
                DEFAULT_ZERO_REWARD_PROBABILITY,
            )
            - float(zero_reward_probability)
        )
        > 1e-12
    ):
        session = init_session(
            gamma,
            neighbors_only=neighbors_only,
            zero_reward_probability=zero_reward_probability,
        )

    env = session["env"]
    agent = session["agent"]
    rng = session["rng"]
    trajectory = list(session["active_trajectory"])
    q_table = session["hypothesis_q_table"]
    value_table = session["hypothesis_value_table"]
    steps_since_hypothesis = session["steps_since_hypothesis"]
    episode_steps = session["episode_steps"]

    while True:
        state = env.pos
        if q_table is None or steps_since_hypothesis >= HYPOTHESIS_RESAMPLE_INTERVAL:
            p_model, r_model = agent.sample_mdp(rng)
            value_table, q_table = agent.solve_dp(p_model, r_model)
            steps_since_hypothesis = 0

        state_index = env.pos_to_idx(state)
        action = int(np.argmax(q_table[state_index]))
        next_state, reward, _ = env.step(action)
        agent.update_model(state, action, next_state, reward)
        payout = state[:2] == env.goal
        episode_complete = False
        completion_reason = ""
        completed_episode_steps = 0
        if payout:
            completed_episode_steps = episode_steps
            session["episode_returns"].append(reward)
            session["goals_reached"] += 1
            session["trajectory_history"].append(
                {
                    "trajectory": trajectory,
                    "value_table": value_table.copy(),
                }
            )
            session["trajectory_history"] = session["trajectory_history"][
                -MAX_DISPLAYED_TRAJECTORIES:
            ]
            trajectory = [env.start_state]
            episode_steps = 0
            q_table = None
            value_table = None
            steps_since_hypothesis = HYPOTHESIS_RESAMPLE_INTERVAL
            episode_complete = True
            completion_reason = "goal"
        else:
            trajectory.append(next_state)
            episode_steps += 1
            steps_since_hypothesis += 1
            if (
                episode_steps >= EPISODE_STEP_LIMIT
                and next_state[:2] != env.goal
            ):
                completed_episode_steps = episode_steps
                session["episode_returns"].append(0.0)
                session["trajectory_history"].append(
                    {
                        "trajectory": trajectory,
                        "value_table": value_table.copy(),
                    }
                )
                session["trajectory_history"] = session["trajectory_history"][
                    -MAX_DISPLAYED_TRAJECTORIES:
                ]
                env.reset()
                trajectory = [env.start_state]
                episode_steps = 0
                q_table = None
                value_table = None
                steps_since_hypothesis = HYPOTHESIS_RESAMPLE_INTERVAL
                episode_complete = True
                completion_reason = f"{EPISODE_STEP_LIMIT}-step timeout"
        session["training_reward"] += reward
        session["total_steps"] += 1
        session["active_trajectory"] = trajectory
        session["hypothesis_q_table"] = q_table
        session["hypothesis_value_table"] = value_table
        session["steps_since_hypothesis"] = steps_since_hypothesis
        session["episode_steps"] = episode_steps

        if episode_complete:
            combined_img, trajectory_img, learning_curve = _render_current_charts(
                session,
                cmap_name,
                flag_state,
            )
            total_observations = int(np.sum(agent.r_counts))
            yield (
                session,
                combined_img,
                trajectory_img,
                f"Episode {len(session['episode_returns'])} complete "
                f"({completion_reason}) | "
                f"Episode moves: {completed_episode_steps}/"
                f"{EPISODE_STEP_LIMIT} | "
                f"Return: {session['episode_returns'][-1]:.2f} | "
                f"Steps: {session['total_steps']:,} | "
                f"Accumulated reward: {session['training_reward']:.2f} | "
                f"Goals: {session['goals_reached']} | "
                f"{total_observations:,} transitions observed.",
                learning_curve,
            )


def stop_training(session: dict | None):
    if session is None:
        return session, gr.skip(), gr.skip(), "No training session is available to stop.", gr.skip()

    total_observations = int(np.sum(session["agent"].r_counts))
    status = (
        f"Training paused at step {session['total_steps']:,} | "
        f"Episode progress: {session['episode_steps']}/{EPISODE_STEP_LIMIT} moves | "
        f"Accumulated reward: {session['training_reward']:.2f}; "
        f"{total_observations:,} transitions observed."
    )
    return session, gr.skip(), gr.skip(), status, gr.skip()


def run_rollout(
    gamma: float,
    cmap_name: str,
    flag_state: int,
    neighbors_only: bool,
    zero_reward_probability: float,
    session: dict | None,
):
    if (
        session is None
        or abs(session["gamma"] - float(gamma)) > 1e-9
        or session.get("neighbors_only", True) != bool(neighbors_only)
        or abs(
            session.get(
                "zero_reward_probability",
                DEFAULT_ZERO_REWARD_PROBABILITY,
            )
            - float(zero_reward_probability)
        )
        > 1e-12
    ):
        session = init_session(
            gamma,
            neighbors_only=neighbors_only,
            zero_reward_probability=zero_reward_probability,
        )

    agent = session["agent"]
    rng = session["rollout_rng"]
    rollout_env = DeardenMazeEnv(
        seed=int(rng.integers(0, 2**32 - 1)),
        neighbors_only=neighbors_only,
    )
    trajectory = [rollout_env.pos]
    total_reward = 0.0
    rollout_steps = 0
    episode_moves = 0
    steps_since_hypothesis = HYPOTHESIS_RESAMPLE_INTERVAL
    q_table = None
    value_table = None
    completion_reason = ""

    while True:
        state = rollout_env.pos
        if q_table is None or steps_since_hypothesis >= HYPOTHESIS_RESAMPLE_INTERVAL:
            p_model, r_model = agent.sample_mdp(rng)
            value_table, q_table = agent.solve_dp(p_model, r_model)
            steps_since_hypothesis = 0

        s_idx = rollout_env.pos_to_idx(state)
        action = int(np.argmax(q_table[s_idx]))
        next_state, reward, _ = rollout_env.step(action)
        total_reward += reward
        rollout_steps += 1
        payout = state[:2] == rollout_env.goal
        if payout:
            session["trajectory_history"] = [
                {"trajectory": trajectory, "value_table": value_table.copy()}
            ]
            completion_reason = "reached goal"
            break
        trajectory.append(next_state)
        episode_moves += 1
        steps_since_hypothesis += 1
        if episode_moves >= EPISODE_STEP_LIMIT and next_state[:2] != rollout_env.goal:
            session["trajectory_history"] = [
                {"trajectory": trajectory, "value_table": value_table.copy()}
            ]
            completion_reason = "timed out"
            break

    session["active_trajectory"] = []
    combined_img, trajectory_img, learning_curve = _render_current_charts(
        session,
        cmap_name,
        flag_state,
    )
    status = (
        f"Hypothesis rollout {completion_reason} after {episode_moves} moves "
        f"({rollout_steps} environment steps) | "
        f"Reward: {total_reward:.2f}"
    )
    return session, combined_img, trajectory_img, status, learning_curve


def update_flag_state(
    gamma: float,
    cmap_name: str,
    flag_state: int,
    neighbors_only: bool,
    zero_reward_probability: float,
    session: dict | None,
):
    if (
        session is None
        or abs(session["gamma"] - float(gamma)) > 1e-9
        or session.get("neighbors_only", True) != bool(neighbors_only)
        or abs(
            session.get(
                "zero_reward_probability",
                DEFAULT_ZERO_REWARD_PROBABILITY,
            )
            - float(zero_reward_probability)
        )
        > 1e-12
    ):
        session = init_session(
            gamma,
            neighbors_only=neighbors_only,
            zero_reward_probability=zero_reward_probability,
        )
    combined_img, trajectory_img, learning_curve = _render_current_charts(
        session,
        cmap_name,
        flag_state,
    )
    return (
        session,
        combined_img,
        trajectory_img,
        f"Showing {_flag_state_description(flag_state)}.",
        learning_curve,
    )


with gr.Blocks(title="Strens Bayesian DP · Dearden Maze") as demo:
    gr.Markdown(
        "## Strens Bayesian DP · Dearden Maze\n"
        "Uses the 6×7 Dearden Maze environment from acguez/bamcp: 33 locations, three flags, "
        "0.1 perpendicular-action slip, and reward equal to collected flags when exiting the "
        "goal state, followed by reset to start. Planning remains Strens-style Bayesian DP: "
        "sample a transition model over the selected successor support and a reward model from "
        "the configured zero/Gaussian mixture prior, then run value "
        "iteration over all 264 states. The app resamples its hypothesis every 24 steps and "
        f"continues training until Pause. Episodes end at the goal or after "
        f"{EPISODE_STEP_LIMIT} moves; timed-out "
        "episodes return zero, and charts refresh only when an episode completes. Unobserved "
        "rewards use a zero/Gaussian mixture prior controlled below."
    )
    session_state = gr.State()

    with gr.Row():
        with gr.Column(scale=1):
            gamma_slider = gr.Slider(
                0.8,
                0.999,
                value=0.99,
                step=0.005,
                label="Discount factor γ (replication setting)",
            )
            flag_state_dropdown = gr.Dropdown(
                choices=[
                    ("Most visited (posterior-mean occupancy)", MOST_VISITED_FLAG_STATES),
                    ("No flags (000)", 0),
                    ("South flag (001)", 1),
                    ("North flag (010)", 2),
                    ("North + South (011)", 3),
                    ("East flag (100)", 4),
                    ("East + South (101)", 5),
                    ("North + East (110)", 6),
                    ("All flags (111)", 7),
                ],
                value=MOST_VISITED_FLAG_STATES,
                label="Flag-state value slice",
            )
            neighbors_only_checkbox = gr.Checkbox(
                value=True,
                label="Limit successors to immediate neighbours",
                info=(
                    "Checked: self and immediate neighbours; unchecked: any of the "
                    "264 states. The goal still resets to start."
                ),
            )
            zero_reward_probability_slider = gr.Slider(
                0.0,
                1.0,
                value=DEFAULT_ZERO_REWARD_PROBABILITY,
                step=0.01,
                label="Prior probability of zero reward",
                info=(
                    "For unobserved state-action rewards: exactly zero with this probability; "
                    "otherwise use the existing N(0, 1) Gaussian prior. Observed rewards use "
                    "the existing Gaussian posterior."
                ),
            )
            cmap_dropdown = gr.Dropdown(
                choices=["viridis", "plasma", "magma", "inferno", "cividis"],
                value="viridis",
                label="Heatmap Colormap",
            )

            with gr.Row():
                rewind_btn = gr.Button("⏮ Reset")
                play_btn = gr.Button("▶ Train", variant="primary")
                pause_btn = gr.Button("⏸ Pause", variant="stop")
                rollout_btn = gr.Button("🎲 Hypothesis")

        with gr.Column(scale=3):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Expected Return Heatmap & Greedy Policy")
                    combined_out = gr.Image(
                        label="Expected Return Heatmap & Greedy Policy",
                        show_label=False,
                        type="numpy",
                    )
                with gr.Column():
                    gr.Markdown("### Last 20 Trajectories")
                    trajectory_out = gr.Image(
                        label="Last 20 Trajectories",
                        show_label=False,
                        type="numpy",
                    )
            status_out = gr.Textbox(label="Status & Metrics", interactive=False)
            gr.Markdown("### Return per Completed Episode")
            learning_curve_out = gr.Image(
                label="Return per Completed Episode",
                show_label=False,
                type="numpy",
            )

    base_params = [
        gamma_slider,
        cmap_dropdown,
        flag_state_dropdown,
        neighbors_only_checkbox,
        zero_reward_probability_slider,
    ]
    view_outputs = [session_state, combined_out, trajectory_out, status_out, learning_curve_out]

    demo.load(
        fn=reset_agent,
        inputs=base_params,
        outputs=view_outputs,
    )
    rewind_btn.click(
        fn=reset_agent,
        inputs=base_params,
        outputs=view_outputs,
    )
    training_event = play_btn.click(
        fn=run_training,
        inputs=base_params + [session_state],
        outputs=view_outputs,
        concurrency_limit=1,
    )
    pause_btn.click(
        fn=stop_training,
        inputs=[session_state],
        outputs=view_outputs,
        cancels=[training_event],
    )
    rollout_btn.click(
        fn=run_rollout,
        inputs=base_params + [session_state],
        outputs=view_outputs,
    )
    flag_state_dropdown.change(
        fn=update_flag_state,
        inputs=base_params + [session_state],
        outputs=view_outputs,
    )
    neighbors_only_checkbox.change(
        fn=update_flag_state,
        inputs=base_params + [session_state],
        outputs=view_outputs,
    )
    zero_reward_probability_slider.change(
        fn=update_flag_state,
        inputs=base_params + [session_state],
        outputs=view_outputs,
    )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=8000,
        share=False,
        inbrowser=True,
    )


# $cfPaths = @(
#     "$env:ProgramFiles\cloudflared\cloudflared.exe",
#     "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe",
#     "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Cloudflare.cloudflared*\cloudflared.exe"
# )
# $cf = Get-ChildItem -Path $cfPaths -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName

# if ($cf) {
#     Write-Host "Found at: $cf"
#     & $cf tunnel --url http://127.0.0.1:8000
# } else {
#     Write-Host "Not found in standard winget paths."
# }