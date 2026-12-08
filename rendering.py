from __future__ import annotations

import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bayesian_dp import StrensBayesianDP
from environment import DeardenMazeEnv

MAX_DISPLAYED_TRAJECTORIES = 20
MOST_VISITED_FLAG_STATES = -1
DEFAULT_COLORMAP = "viridis"
LEARNING_CURVE_WINDOW = 10
REWARD_RATE_STEP_WINDOW = 30

try:
    import matplotlib as _mpl
    from matplotlib import cm as _mpl_cm
except ImportError:
    _mpl = None
    _mpl_cm = None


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
            state_idx = agent.env.pos_to_idx(
                agent.env.state_from_flag_mask(r, c, state_flags)
            )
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

def _value_range(value_grid: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float]:
    if not np.any(valid_mask):
        return 0.0, 0.0
    valid_values = value_grid[valid_mask]
    return float(np.min(valid_values)), float(np.max(valid_values))

def _normalize_value(value: float, vmin: float, vmax: float) -> float:
    if vmax <= vmin:
        return 0.5
    return float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))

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

    valid_mask = np.isfinite(val_grid)
    color_mask = valid_mask.copy()
    for r, c in env.walls:
        color_mask[r, c] = False
    vmin, vmax = _value_range(val_grid, color_mask)
    if vmin_fixed is not None:
        vmin = float(vmin_fixed)
    if vmax_fixed is not None:
        vmax = float(vmax_fixed)

    for r in range(env.rows):
        for c in range(env.cols):
            x0, y0 = c * cell_px, r * cell_px
            x1, y1 = x0 + cell_px, y0 + cell_px

            if (r, c) in env.walls or not valid_mask[r, c]:
                draw.rectangle([x0, y0, x1, y1], fill=(30, 41, 59), outline=(71, 85, 105))
                continue

            is_goal = (r, c) == env.goal
            val = float(val_grid[r, c])
            norm = _normalize_value(val, vmin, vmax)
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
        np.isfinite(value_grid)
        if value_grid is not None
        else np.zeros((env.rows, env.cols), dtype=bool)
    )
    if value_grid is None:
        vmin = vmax = 0.0
    else:
        vmin, vmax = _value_range(value_grid, valid_mask)

    for r in range(env.rows):
        for c in range(env.cols):
            x0, y0 = c * cell_px, r * cell_px
            x1, y1 = x0 + cell_px, y0 + cell_px
            if value_grid is not None and valid_mask[r, c]:
                cell_value = float(value_grid[r, c])
                norm = _normalize_value(cell_value, vmin, vmax)
                fill = _value_to_rgb(norm, cmap_name=cmap_name)
            elif (r, c) in env.walls:
                fill = (30, 41, 59)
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
    font = _load_font(cell_px)
    for r in range(env.rows):
        for c in range(env.cols):
            if value_grid is None or not valid_mask[r, c]:
                continue

            cell_value = float(value_grid[r, c])
            norm = _normalize_value(cell_value, vmin, vmax)
            cell_rgb = _value_to_rgb(norm, cmap_name=cmap_name)
            text_color = (
                (15, 23, 42)
                if _luminance(cell_rgb) >= 140.0
                else (248, 250, 252)
            )
            label = f"{cell_value:.1f}"
            bbox = draw.textbbox((0, 0), label, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            x = c * cell_px + (cell_px - text_width) / 2.0 - bbox[0]
            y = r * cell_px + (cell_px - text_height) / 2.0 - bbox[1]
            draw.text((x, y), label, fill=text_color, font=font)

    _draw_flag_icons(draw, env, cell_px, flag_state)
    _draw_start_goal_icons(draw, env, cell_px)
    return np.asarray(img, dtype=np.uint8)

def _rolling_reward_per_30_steps(
    episode_returns: list[float],
    episode_lengths: list[int],
) -> list[float]:
    if len(episode_returns) != len(episode_lengths):
        raise ValueError("Episode returns and lengths must have matching counts.")
    if any(length <= 0 for length in episode_lengths):
        raise ValueError("Completed episode lengths must be positive.")

    reward_rates = []
    for end_index in range(len(episode_returns)):
        start_index = max(0, end_index - LEARNING_CURVE_WINDOW + 1)
        total_reward = sum(episode_returns[start_index:end_index + 1])
        total_steps = sum(episode_lengths[start_index:end_index + 1])
        reward_rates.append(REWARD_RATE_STEP_WINDOW * total_reward / total_steps)
    return reward_rates


def _render_learning_curve(
    episode_returns: list[float],
    episode_lengths: list[int],
) -> np.ndarray:
    width, height = 720, 300
    img = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    font = _load_font(64)

    values = [float(value) for value in episode_returns]
    durations = [int(value) for value in episode_lengths]
    reward_per_30_steps = _rolling_reward_per_30_steps(values, durations)
    if not values:
        message = "Complete an episode to display returns and reward per 30 steps."
        message_box = draw.textbbox((0, 0), message, font=font)
        draw.text(
            ((width - message_box[2]) / 2, height // 2),
            message,
            fill=(100, 116, 139),
            font=font,
        )
        return np.asarray(img, dtype=np.uint8)

    left, top, right, bottom = 64, 24, width - 20, height - 42
    window = min(LEARNING_CURVE_WINDOW, len(values))
    averages = [
        float(np.mean(values[max(0, i - window + 1):i + 1]))
        for i in range(len(values))
    ]
    plotted_values = values + averages + reward_per_30_steps
    low, high = min(plotted_values), max(plotted_values)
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

    average_points = [point(i, value) for i, value in enumerate(averages)]
    if len(average_points) == 1:
        x, y = average_points[0]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(239, 68, 68))
    else:
        draw.line(average_points, fill=(239, 68, 68), width=3)

    reward_rate_points = [
        point(i, value) for i, value in enumerate(reward_per_30_steps)
    ]
    if len(reward_rate_points) == 1:
        x, y = reward_rate_points[0]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(16, 185, 129))
    else:
        draw.line(reward_rate_points, fill=(16, 185, 129), width=2)

    draw.text((left, height - 30), "Episode 1", fill=(71, 85, 105), font=font)
    end_label = f"Episode {len(values)}"
    end_box = draw.textbbox((0, 0), end_label, font=font)
    draw.text((right - end_box[2], height - 30), end_label, fill=(71, 85, 105), font=font)
    legend_y = top + 5
    draw.line(
        [(left + 105, legend_y + 7), (left + 125, legend_y + 7)],
        fill=(59, 130, 246),
        width=2,
    )
    draw.text((left + 131, legend_y), "Episode return", fill=(71, 85, 105), font=font)
    draw.line(
        [(left + 275, legend_y + 7), (left + 295, legend_y + 7)],
        fill=(239, 68, 68),
        width=3,
    )
    draw.text((left + 301, legend_y), "Avg(10)", fill=(71, 85, 105), font=font)
    draw.line(
        [(left + 380, legend_y + 7), (left + 400, legend_y + 7)],
        fill=(16, 185, 129),
        width=2,
    )
    draw.text(
        (left + 406, legend_y),
        "Reward/30 (10 ep.)",
        fill=(71, 85, 105),
        font=font,
    )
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

def render_observed_movement_heatmaps(agent: StrensBayesianDP) -> np.ndarray:
    width, height = 720, 520
    image = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(image)
    title_font = _load_font(64)
    label_font = _load_font(44)
    count_font = _load_font(58)
    draw.text(
        (14, 8),
        "Observed movement counts by action",
        fill=(30, 41, 59),
        font=title_font,
    )
    draw.text(
        (14, 30),
        "Rows: row change; columns: column change. Cell color/count shows frequency; resets are separate.",
        fill=(71, 85, 105),
        font=label_font,
    )

    action_names = ("Up", "Down", "Left", "Right")
    maximum_count = max(
        (
            int(np.max(counts))
            for counts in agent.observed_movement_counts_by_action.values()
        ),
        default=0,
    )
    panel_width = 344
    panel_height = 222
    panel_positions = ((12, 58), (364, 58), (12, 288), (364, 288))
    cell_width = 78
    cell_height = 44

    def draw_centered_text(
        text: str,
        center_x: int,
        center_y: int,
        font: ImageFont.ImageFont,
        fill: tuple[int, int, int],
    ) -> None:
        bounds = draw.textbbox((0, 0), text, font=font)
        text_width = bounds[2] - bounds[0]
        text_height = bounds[3] - bounds[1]
        draw.text(
            (center_x - text_width // 2, center_y - text_height // 2 - bounds[1]),
            text,
            fill=fill,
            font=font,
        )

    for action, (panel_x, panel_y) in enumerate(panel_positions):
        draw.rectangle(
            (
                panel_x,
                panel_y,
                panel_x + panel_width,
                panel_y + panel_height,
            ),
            outline=(203, 213, 225),
            width=1,
        )
        draw.text(
            (panel_x + 8, panel_y + 5),
            f"{action_names[action]} (resets: "
            f"{agent.observed_reset_counts_by_action[action]})",
            fill=(30, 41, 59),
            font=label_font,
        )

        grid_x = panel_x + 74
        grid_y = panel_y + 56
        for column, delta_column in enumerate((-1, 0, 1)):
            draw_centered_text(
                f"dc={delta_column:+d}",
                grid_x + column * cell_width + cell_width // 2,
                panel_y + 43,
                label_font,
                (71, 85, 105),
            )

        counts = agent.observed_movement_counts_by_action[action]
        for row, delta_row in enumerate((-1, 0, 1)):
            draw_centered_text(
                f"dr={delta_row:+d}",
                panel_x + 36,
                grid_y + row * cell_height + cell_height // 2,
                label_font,
                (71, 85, 105),
            )
            for column, delta_column in enumerate((-1, 0, 1)):
                count = int(counts[delta_row + 1, delta_column + 1])
                background = (
                    _value_to_rgb(count / maximum_count)
                    if count and maximum_count
                    else (226, 232, 240)
                )
                left = grid_x + column * cell_width
                top = grid_y + row * cell_height
                draw.rectangle(
                    (left, top, left + cell_width, top + cell_height),
                    fill=background,
                    outline=(248, 250, 252),
                    width=2,
                )
                text_color = (
                    (255, 255, 255)
                    if _luminance(background) < 140
                    else (30, 41, 59)
                )
                draw_centered_text(
                    str(count),
                    left + cell_width // 2,
                    top + cell_height // 2,
                    count_font,
                    text_color,
                )

    return np.asarray(image, dtype=np.uint8)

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
                np.argmax(
                    q_table[
                        env.pos_to_idx(env.state_from_flag_mask(r, c, state_flags))
                    ]
                )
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
    learning_curve = _render_learning_curve(
        session["episode_returns"],
        session["episode_lengths"],
    )
    return combined_img, trajectory_img, learning_curve
