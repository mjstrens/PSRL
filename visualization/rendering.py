from __future__ import annotations

from collections.abc import Callable
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from algorithms.bayesian_dp import StrensBayesianDP
from algorithms.modelfree import ModelFreeAgent
from environments.dearden_maze import DeardenMazeEnv
from environments.protocol import Environment
from algorithms.pooled_mdp import PooledStrensBayesianDP
from runtime.backend import is_lite

MAX_DISPLAYED_TRAJECTORIES = 20
MOST_VISITED_FLAG_STATES = -1
DEFAULT_COLORMAP = "viridis"
LEARNING_CURVE_WINDOW = 50
REWARD_RATE_STEPS = 30


def reward_rate_steps_for(env: Environment) -> int:
    """Window for reward-per-steps reporting; RiverSwim scales it with its size."""
    return getattr(env, "reward_rate_steps", REWARD_RATE_STEPS * env.scale)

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

def _font_at_size(font_size: int, scalable_fallback: bool = False):
    font_paths = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "DejaVuSans-Bold.ttf",
    )
    if scalable_fallback:
        font_paths += ("arial.ttf",)
    for font_path in font_paths:
        try:
            return ImageFont.truetype(font_path, font_size)
        except OSError:
            continue
    if scalable_fallback:
        try:
            return ImageFont.load_default(size=font_size)
        except TypeError:
            pass
    return ImageFont.load_default()


def _load_font(cell_px: int, min_font_size: int = 10):
    font_size = max(min_font_size, int(cell_px * 0.22))
    return _font_at_size(font_size, scalable_fallback=min_font_size < 10)


def _heatmap_value_font(cell_px: int, labels: list[str], width_ratio: float = 0.62):
    unique_labels = set(labels)
    for size in range(max(8, int(cell_px * 0.3)), 5, -1):
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            font = _font_at_size(size, scalable_fallback=True)
        bounds = [font.getbbox(label) for label in unique_labels]
        if all(
            right - left <= cell_px * width_ratio and bottom - top <= cell_px * 0.27
            for left, top, right, bottom in bounds
        ):
            return font
    try:
        return ImageFont.load_default(size=6)
    except TypeError:
        return _font_at_size(6, scalable_fallback=True)


def _heatmap_value_scale(value_grid: np.ndarray, valid_mask: np.ndarray) -> int:
    maximum = float(np.max(np.abs(value_grid[valid_mask]))) if np.any(valid_mask) else 0.0
    scale = 1
    while maximum / scale > 1000:
        scale *= 1000
    return scale


def _format_heatmap_value(value: float, precision: int = 3) -> str:
    if precision < 1:
        raise ValueError("Heatmap precision must be at least one significant figure.")
    if value == 0:
        return "0" if precision == 1 else "0." + "0" * (precision - 1)
    decimal_places = max(0, precision - 1 - math.floor(math.log10(abs(value))))
    positional = f"{value:.{decimal_places}f}"
    if abs(value) >= 0.001:
        return positional
    scientific = np.format_float_scientific(
        value, precision=precision - 1, unique=False, trim="k",
    )
    mantissa, exponent = scientific.split("e")
    scientific = f"{mantissa.rstrip('.')}e{int(exponent)}"
    return scientific if len(scientific) < len(positional) else positional


def _fit_heatmap_value(value: float, font, width: float) -> str:
    for precision in (3, 2, 1):
        label = _format_heatmap_value(value, precision)
        left, _, right, _ = font.getbbox(label)
        if right - left <= width:
            return label
    if 0 < abs(value) < 0.001:
        left, _, right, _ = font.getbbox("~0")
        if right - left <= width:
            return "~0"
    return ""


def _add_scale_header(image: Image.Image, scale: int) -> Image.Image:
    header_height = 24
    result = Image.new("RGB", (image.width, image.height + header_height), (248, 250, 252))
    result.paste(image, (0, header_height))
    label = (
        "Values in thousands (x 1,000)" if scale == 1000
        else f"Values divided by {scale:,}"
    )
    ImageDraw.Draw(result).text(
        (8, 4), label, fill=(30, 41, 59),
        font=_font_at_size(14, scalable_fallback=True),
    )
    return result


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

def _draw_start_goal_icons(draw: ImageDraw.ImageDraw, env: Environment, cell_px: int):
    font = _load_font(cell_px)
    radius = cell_px * 0.16
    for position, label in ((env.start, "S"), (env.goal, "G")):
        if position is None:
            continue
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
    env: Environment,
    cell_px: int,
    flag_state: int | np.ndarray,
):
    for location, flag_index in env.flag_locations.items():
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
    env: Environment,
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

    valid_mask = np.isfinite(val_grid)
    color_mask = valid_mask.copy()
    for r, c in env.walls:
        color_mask[r, c] = False
    value_scale = _heatmap_value_scale(val_grid, color_mask)
    labels = [_format_heatmap_value(float(value) / value_scale) for value in val_grid[color_mask]]
    font = _heatmap_value_font(cell_px, labels)
    flag_labels = [
        _format_heatmap_value(float(val_grid[location]) / value_scale)
        for location in env.flag_locations if color_mask[location]
    ]
    flag_font = _heatmap_value_font(cell_px, flag_labels, width_ratio=0.34)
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

            label_font = flag_font if (r, c) in env.flag_locations else font
            label = _fit_heatmap_value(
                val / value_scale, label_font, cell_px * (0.34 if (r, c) in env.flag_locations else 0.62),
            )
            bbox = draw.textbbox((0, 0), label, font=label_font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            label_center_x = x0 + cell_px * (
                0.34 if (r, c) == env.start
                else 0.79 if (r, c) in env.flag_locations
                else 0.5
            )
            tx = label_center_x - tw / 2.0 - bbox[0]
            y_center_target = y0 + (cell_px * 0.36 if has_arrow else cell_px * 0.5)
            ty = y_center_target - th / 2.0 - bbox[1]
            draw.text((tx, ty), label, fill=text_color, font=label_font)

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

    if value_scale > 1:
        img = _add_scale_header(img, value_scale)
    return np.asarray(img, dtype=np.uint8)

def render_trajectory_history(
    env: Environment,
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
    value_scale = (
        _heatmap_value_scale(value_grid, valid_mask) if value_grid is not None else 1
    )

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
    labels = (
        [_format_heatmap_value(float(value) / value_scale) for value in value_grid[valid_mask]]
        if value_grid is not None else []
    )
    font = _heatmap_value_font(cell_px, labels)
    flag_labels = (
        [
            _format_heatmap_value(float(value_grid[location]) / value_scale)
            for location in env.flag_locations if valid_mask[location]
        ]
        if value_grid is not None else []
    )
    flag_font = _heatmap_value_font(cell_px, flag_labels, width_ratio=0.34)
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
            label_font = flag_font if (r, c) in env.flag_locations else font
            label = _fit_heatmap_value(
                cell_value / value_scale, label_font, cell_px * (0.34 if (r, c) in env.flag_locations else 0.62),
            )
            bbox = draw.textbbox((0, 0), label, font=label_font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            label_center_x = c * cell_px + cell_px * (
                0.79 if (r, c) in env.flag_locations else 0.5
            )
            x = label_center_x - text_width / 2.0 - bbox[0]
            y = r * cell_px + (cell_px - text_height) / 2.0 - bbox[1]
            draw.text((x, y), label, fill=text_color, font=label_font)

    _draw_flag_icons(draw, env, cell_px, flag_state)
    _draw_start_goal_icons(draw, env, cell_px)
    if value_scale > 1:
        img = _add_scale_header(img, value_scale)
    return np.asarray(img, dtype=np.uint8)

def _rolling_reward_per_steps(
    episode_returns: list[float],
    episode_lengths: list[int],
    reward_rate_steps: int,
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
        reward_rates.append(reward_rate_steps * total_reward / total_steps)
    return reward_rates


def _integer_axis_ticks(low: float, high: float) -> tuple[int, int, list[int]]:
    padding = max((high - low) * 0.1, abs(low) * 0.05, 0.5)
    axis_low = math.floor(low - padding)
    axis_high = math.ceil(high + padding)
    step = max(1, math.ceil((axis_high - axis_low) / 4))
    y_min = math.floor(axis_low / step) * step
    y_max = math.ceil(axis_high / step) * step
    ticks = list(range(y_min, y_max + 1, step))
    return y_min, y_max, ticks


def _sampled_reward_bins(sampled_rewards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore"):
        bin_indices = np.floor(sampled_rewards.ravel() * 20)
    if not np.all(np.isfinite(bin_indices)):
        raise ValueError("Sampled rewards are too large to bin.")
    return np.unique(bin_indices, return_counts=True)


def render_sampled_reward_histogram(
    sampled_rewards: np.ndarray, reward_max: float = 3.0,
) -> np.ndarray:
    if sampled_rewards.ndim != 2 or sampled_rewards.size == 0:
        raise ValueError("Sampled rewards must be a non-empty state-action matrix.")
    if not np.all(np.isfinite(sampled_rewards)):
        raise ValueError("Sampled rewards must all be finite.")

    bin_indices, counts = _sampled_reward_bins(sampled_rewards)
    axis_min = min(0.0, float(bin_indices[0]) / 20)
    axis_max = max(float(reward_max), (float(bin_indices[-1]) + 1) / 20)
    if not math.isfinite(axis_max - axis_min):
        raise ValueError("Sampled reward range is too large to display.")
    width, height = 720, 340
    image = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(image)
    title_font = _font_at_size(16, scalable_fallback=True)
    label_font = _font_at_size(13, scalable_fallback=True)
    draw.text(
        (14, 8),
        f"Sampled rewards across {sampled_rewards.size:,} state-action pairs",
        fill=(30, 41, 59),
        font=title_font,
    )

    left, top, right, bottom = 76, 46, width - 24, height - 52
    compressed = axis_max - axis_min > 8 + (reward_max - 3.0)
    core_left = left + (0.15 * (right - left) if compressed and axis_min < 0 else 0)
    core_right = right - (0.15 * (right - left) if compressed and axis_max > reward_max else 0)

    def reward_x(value: float) -> float:
        if not compressed:
            return left + (value - axis_min) / (axis_max - axis_min) * (right - left)
        if value < 0:
            return left + (value - axis_min) / -axis_min * (core_left - left)
        if value > reward_max:
            return core_right + (value - reward_max) / (axis_max - reward_max) * (right - core_right)
        return core_left + value / reward_max * (core_right - core_left)

    actual_maximum_count = int(np.max(counts))
    maximum_count = min(actual_maximum_count, 100)
    for count in sorted({0, (maximum_count + 1) // 2, maximum_count}):
        y = int(bottom - count / maximum_count * (bottom - top))
        draw.line([(left, y), (right, y)], fill=(226, 232, 240))
        label = f"{count:,}"
        bounds = draw.textbbox((0, 0), label, font=label_font)
        draw.text(
            (left - (bounds[2] - bounds[0]) - 8, y - (bounds[3] - bounds[1]) / 2 - bounds[1]),
            label, fill=(71, 85, 105), font=label_font,
        )

    for index, count in zip(bin_indices, counts):
        x0 = min(right - 1, max(left, int(reward_x(float(index) / 20))))
        x1 = min(right - 1, max(x0, int(reward_x((float(index) + 1) / 20)) - 1))
        y = bottom - max(1, int(min(count, maximum_count) / maximum_count * (bottom - top)))
        draw.rectangle((x0, y, x1, bottom - 1), fill=(59, 130, 246))

    draw.line([(left, top), (left, bottom), (right, bottom)], fill=(100, 116, 139), width=2)
    ticks = [(float(value), str(value)) for value in range(int(reward_max) + 1)]
    if axis_min < 0 and reward_x(0) - left >= 40:
        ticks.insert(0, (axis_min, f"{axis_min:.3g}"))
    if axis_max > reward_max and right - reward_x(reward_max) >= 40:
        ticks.append((axis_max, f"{axis_max:.3g}"))
    for value, label in ticks:
        x = reward_x(value)
        draw.line([(x, bottom), (x, bottom + 3)], fill=(100, 116, 139))
        bounds = draw.textbbox((0, 0), label, font=label_font)
        label_width = bounds[2] - bounds[0]
        label_x = min(max(x - label_width / 2, 0), width - label_width)
        draw.text((label_x, bottom + 5), label, fill=(71, 85, 105), font=label_font)
    axis_label = "Sampled reward (bin width 0.05"
    axis_label += "; tails compressed)" if compressed else ")"
    draw.text((left, height - 20), axis_label, fill=(71, 85, 105), font=label_font)
    count_label = "Pairs (capped at 100)" if actual_maximum_count > 100 else "Pairs"
    draw.text((14, 28), count_label, fill=(71, 85, 105), font=label_font)
    return np.asarray(image, dtype=np.uint8)


def _render_learning_curve(
    episode_returns: list[float],
    episode_lengths: list[int],
    reward_rate_steps: int = REWARD_RATE_STEPS,
    expected_returns: list[float] | None = None,
    show_average: bool = True,
) -> np.ndarray:
    width, height = 720, 300
    img = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    font = _load_font(64)

    values = [float(value) for value in episode_returns]
    durations = [int(value) for value in episode_lengths]
    rate_values = (
        [float(value) for value in expected_returns]
        if expected_returns is not None and len(expected_returns) == len(values)
        else values
    )
    reward_per_steps = _rolling_reward_per_steps(rate_values, durations, reward_rate_steps)
    if not values:
        message = f"Complete an episode to display returns and reward per {reward_rate_steps} steps."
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
    plotted_values = values + (averages if show_average else []) + reward_per_steps
    low, high = min(plotted_values), max(plotted_values)
    y_min, y_max, ticks = _integer_axis_ticks(low, high)

    for value in ticks:
        fraction = (value - y_min) / (y_max - y_min)
        y = int(bottom - fraction * (bottom - top))
        draw.line([(left, y), (right, y)], fill=(226, 232, 240), width=1)
        label = str(value)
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
    if not show_average:
        pass
    elif len(average_points) == 1:
        x, y = average_points[0]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(239, 68, 68))
    else:
        draw.line(average_points, fill=(239, 68, 68), width=3)

    reward_rate_points = [
        point(i, value) for i, value in enumerate(reward_per_steps)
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
    rate_x = left + 275
    if show_average:
        draw.line(
            [(left + 275, legend_y + 7), (left + 295, legend_y + 7)],
            fill=(239, 68, 68),
            width=3,
        )
        draw.text((left + 301, legend_y), f"Avg({LEARNING_CURVE_WINDOW})", fill=(71, 85, 105), font=font)
        rate_x = left + 380
    draw.line(
        [(rate_x, legend_y + 7), (rate_x + 20, legend_y + 7)],
        fill=(16, 185, 129),
        width=2,
    )
    draw.text(
        (rate_x + 26, legend_y),
        f"Reward/{reward_rate_steps} ({LEARNING_CURVE_WINDOW} ep.)",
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

def _planar(vector) -> tuple[int, int]:
    """(row, column) of a state or effect; a 1-D vector is a single row."""
    return (0, int(vector[0])) if len(vector) == 1 else (int(vector[0]), int(vector[1]))


def _row_deltas(env: Environment) -> tuple[int, ...]:
    return (0,) if env.state_space.n_dimensions == 1 else (-1, 0, 1)


def _action_names(env: Environment) -> tuple[str, ...]:
    return tuple(name.capitalize() for name in getattr(env, "ACTION_LABELS", ())) or (
        "Up", "Down", "Left", "Right",
    )


def render_observed_movement_heatmaps(agent: StrensBayesianDP) -> np.ndarray:
    if isinstance(agent, PooledStrensBayesianDP):
        return np.concatenate(
            (
                render_pooled_action_transition_heatmaps(agent),
                render_exception_action_transition_heatmaps(agent),
                render_exception_location_heatmaps(agent),
            ),
            axis=0,
        )

    movement_values = np.stack([
        agent.observed_movement_counts_by_action[action]
        for action in range(agent.env.act_dim)
    ]).astype(np.float64)
    reset_values = np.asarray(
        [
            agent.observed_reset_counts_by_action[action]
            for action in range(agent.env.act_dim)
        ],
        dtype=np.float64,
    )
    return _render_action_heatmaps(
        movement_values,
        reset_values,
        "Observed movement counts by action",
        "Rows: row change; columns: column change. Cell color/count shows frequency; resets are separate.",
        "resets",
        lambda value: str(int(value)),
        action_names=_action_names(agent.env),
        row_deltas=_row_deltas(agent.env),
    )


def render_pooled_action_transition_heatmaps(
    agent: PooledStrensBayesianDP,
) -> np.ndarray:
    movement_values = np.zeros((agent.env.act_dim, 3, 3), dtype=np.float64)
    reset_values = np.zeros(agent.env.act_dim, dtype=np.float64)
    start_index = agent.env.pos_to_idx(agent.env.start_state)
    reset_effects = [set() for _ in range(agent.env.act_dim)]
    for state, source in enumerate(agent.env.states):
        if source[:2] != agent.env.goal:
            continue
        for action in range(agent.env.act_dim):
            for slot in np.flatnonzero(agent.effect_mask[state, action]):
                if agent.effect_successors[state, action, slot] == start_index:
                    reset_effects[action].add(
                        tuple(int(value) for value in agent.effects[state, action, slot])
                    )

    for action, effect_means in enumerate(agent.pooled_action_transition_means()):
        for effect, probability in effect_means.items():
            if effect in reset_effects[action]:
                reset_values[action] += probability
            elif -1 <= _planar(effect)[0] <= 1 and -1 <= _planar(effect)[1] <= 1:
                dr, dc = _planar(effect)
                movement_values[action, dr + 1, dc + 1] += probability

    pooled_counts = np.sum(~agent.exception_assignments, axis=0)
    return _render_action_heatmaps(
        movement_values,
        reset_values,
        "Pooled action transition means",
        "Shared effect probabilities; rows: row change; columns: column change. Reset means are separate.",
        "reset mean",
        _format_heatmap_value,
        panel_details=[
            f"pooled: {pooled_counts[action]}, reset mean: {_format_heatmap_value(reset_values[action])}"
            for action in range(agent.env.act_dim)
        ],
        action_names=_action_names(agent.env),
        row_deltas=_row_deltas(agent.env),
    )


def render_exception_action_transition_heatmaps(
    agent: PooledStrensBayesianDP,
) -> np.ndarray:
    counts, probabilities = agent.exception_action_transition_means()
    movement_values = np.zeros((agent.env.act_dim, 3, 3), dtype=np.float64)
    reset_values = np.zeros(agent.env.act_dim, dtype=np.float64)
    other_values = np.zeros(agent.env.act_dim, dtype=np.float64)
    for state, action in zip(*np.nonzero(agent.exception_assignments)):
        for slot in np.flatnonzero(agent.effect_mask[state, action]):
            probability = probabilities[state, action, slot]
            dr, dc = _planar(agent.effects[state, action, slot])
            if agent.env.reset_successors[state][action][slot]:
                reset_values[action] += probability
            elif -1 <= dr <= 1 and -1 <= dc <= 1:
                movement_values[action, dr + 1, dc + 1] += probability
            else:
                other_values[action] += probability

    details = [
        f"exceptions: {counts[action]}, reset: {_format_heatmap_value(reset_values[action])}, "
        f"other: {_format_heatmap_value(other_values[action])}"
        if counts[action]
        else "exceptions: 0, mean: n/a"
        for action in range(agent.env.act_dim)
    ]
    return _render_action_heatmaps(
        movement_values,
        reset_values,
        "Sampled exception transition means by action",
        "Equal average per sampled-exception state-action pair, including unobserved pairs; flag changes combined.",
        "reset mean",
        _format_heatmap_value,
        panel_details=details,
        available=counts > 0,
        action_names=_action_names(agent.env),
        row_deltas=_row_deltas(agent.env),
    )


def _exception_location_counts(agent: PooledStrensBayesianDP) -> np.ndarray:
    counts = np.zeros(
        (agent.env.act_dim, agent.env.rows, agent.env.cols), dtype=np.int32
    )
    observed_exceptions = agent.exception_assignments & np.any(
        agent.effect_counts > 0, axis=2
    )
    for state, action in zip(*np.nonzero(observed_exceptions)):
        row, column = _planar(agent.env.states[state])
        counts[action, row, column] += 1
    return counts


def render_exception_location_heatmaps(
    agent: PooledStrensBayesianDP,
) -> np.ndarray:
    env = agent.env
    counts = _exception_location_counts(agent)
    image = Image.new("RGB", (720, 520), color=(248, 250, 252))
    draw = ImageDraw.Draw(image)
    title_font = _load_font(64)
    label_font = _load_font(44)
    if env.rows > 1:
        cell_w, cell_h = 42 // env.scale, 28 // env.scale
    else:
        # a single row is stretched to fit the panel however many columns
        cell_w, cell_h = min(42, 294 // env.cols), 28
    count_font = _load_font(58 * cell_w // 42, min_font_size=7)
    draw.text(
        (14, 8), "Observed sampled exceptions by location",
        fill=(30, 41, 59), font=title_font,
    )
    draw.text(
        (14, 30),
        f"Flag states per action (0-{env.FLAG_STATE_COUNT}); dark cells are unavailable.",
        fill=(71, 85, 105), font=label_font,
    )

    locations = set(env.locations)
    panel_height = 222 if env.rows > 1 else 80
    second_row_y = 58 + panel_height + 8
    for action, (panel_x, panel_y) in enumerate(
        ((12, 58), (364, 58), (12, second_row_y), (364, second_row_y))[:env.act_dim]
    ):
        draw.rectangle(
            (panel_x, panel_y, panel_x + 344, panel_y + panel_height),
            outline=(203, 213, 225),
        )
        draw.text(
            (panel_x + 8, panel_y + 5),
            _action_names(env)[action],
            fill=(30, 41, 59), font=label_font,
        )
        for row in range(env.rows):
            for column in range(env.cols):
                left = panel_x + 25 + column * cell_w
                top = panel_y + 38 + row * cell_h
                right = left + cell_w
                bottom = top + cell_h
                box = (left, top, right, bottom)
                if (row, column) not in locations:
                    draw.rectangle(box, fill=(30, 41, 59), outline=(71, 85, 105))
                    continue
                count = int(counts[action, row, column])
                background = (
                    _value_to_rgb(count / env.FLAG_STATE_COUNT)
                    if count else (226, 232, 240)
                )
                outline = (30, 41, 59) if (row, column) in env.walls else (203, 213, 225)
                draw.rectangle(box, fill=background, outline=outline)
                text_color = (15, 23, 42) if _luminance(background) > 140 else (255, 255, 255)
                text = str(count)
                bounds = draw.textbbox((0, 0), text, font=count_font)
                draw.text(
                    (left + (right - left - (bounds[2] - bounds[0])) // 2,
                     top + (bottom - top - (bounds[3] - bounds[1])) // 2 - bounds[1]),
                    text, fill=text_color, font=count_font,
                )
    if env.act_dim <= 2:
        image = image.crop((0, 0, 720, second_row_y))
    return np.asarray(image, dtype=np.uint8)


def _render_action_heatmaps(
    movement_values: np.ndarray,
    reset_values: np.ndarray,
    title: str,
    subtitle: str,
    reset_label: str,
    value_formatter: Callable[[float], str],
    panel_details: list[str] | None = None,
    available: np.ndarray | None = None,
    action_names: tuple[str, ...] = ("Up", "Down", "Left", "Right"),
    row_deltas: tuple[int, ...] = (-1, 0, 1),
) -> np.ndarray:
    width, height = 720, 520
    image = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(image)
    title_font = _load_font(64)
    label_font = _load_font(44)
    count_font = _heatmap_value_font(
        58, [value_formatter(float(value)) for value in movement_values.flat]
    )
    draw.text(
        (14, 8),
        title,
        fill=(30, 41, 59),
        font=title_font,
    )
    draw.text(
        (14, 30),
        subtitle,
        fill=(71, 85, 105),
        font=label_font,
    )

    maximum_value = float(np.max(movement_values))
    panel_width = 344
    cell_height = 44
    panel_height = 56 + cell_height * len(row_deltas) + 34
    second_row_y = 58 + panel_height + 8
    panel_positions = ((12, 58), (364, 58), (12, second_row_y), (364, second_row_y))
    cell_width = 78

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

    for action, (panel_x, panel_y) in enumerate(panel_positions[:len(movement_values)]):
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
        detail = (
            panel_details[action]
            if panel_details is not None
            else f"{reset_label}: {value_formatter(reset_values[action])}"
        )
        draw.text(
            (panel_x + 8, panel_y + 5),
            f"{action_names[action]} ({detail})",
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

        values = movement_values[action]
        for row, delta_row in enumerate(row_deltas):
            draw_centered_text(
                f"dr={delta_row:+d}",
                panel_x + 36,
                grid_y + row * cell_height + cell_height // 2,
                label_font,
                (71, 85, 105),
            )
            for column, delta_column in enumerate((-1, 0, 1)):
                value = float(values[delta_row + 1, delta_column + 1])
                background = (
                    _value_to_rgb(value / maximum_value)
                    if value and maximum_value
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
                    value_formatter(value)
                    if available is None or available[action]
                    else "n/a",
                    left + cell_width // 2,
                    top + cell_height // 2,
                    count_font,
                    text_color,
                )

    if len(movement_values) <= 2:
        image = image.crop((0, 0, width, second_row_y))
    return np.asarray(image, dtype=np.uint8)

def _display_trajectories(session: dict) -> list[dict]:
    trajectories = list(session["trajectory_history"][-MAX_DISPLAYED_TRAJECTORIES:])
    if is_lite() and session.get("active_trajectory") and session.get("hypothesis_value_table") is not None:
        trajectories.append({
            "trajectory": list(session["active_trajectory"]),
            "value_table": session["hypothesis_value_table"],
        })
    return trajectories[-MAX_DISPLAYED_TRAJECTORIES:]

def _render_current_charts(
    session: dict,
    cmap_name: str,
    flag_state: int,
    show_expected: bool = True,
    show_trajectory: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    env = session["env"]
    if env.big_maze and flag_state == MOST_VISITED_FLAG_STATES:
        raise ValueError("Most visited flag states are unavailable for Big Maze.")
    learning_curve = _render_learning_curve(
        session["episode_returns"],
        session["episode_lengths"],
        reward_rate_steps_for(env),
        session.get("episode_expected_returns"),
        show_average=not hasattr(env, "reward_rate_steps"),
    )
    if not show_expected and not show_trajectory:
        return None, None, learning_curve

    agent = session["agent"]
    checkpoint_display = session.pop("checkpoint_display", None)
    if checkpoint_display is not None:
        value_table, q_table = checkpoint_display
    elif isinstance(agent, ModelFreeAgent):
        mdp_model = ModelFreeAgent.sample_mdp(agent)
        value_table, q_table = agent.optimistic_values()
    else:
        mdp_model = agent.posterior_mean_mdp()
        value_table, q_table = agent.solve_dp(*mdp_model)
    session["current_value_table"] = value_table
    session["current_q_table"] = q_table
    if flag_state == MOST_VISITED_FLAG_STATES and env.FLAG_COUNT:
        if checkpoint_display is not None:
            mdp_model = agent.posterior_mean_mdp()
        occupancy = agent.stationary_state_occupancy(
            mdp_model[0],
            q_table,
        )
        display_flag_states = env.most_visited_flag_states(occupancy)
    else:
        display_flag_states = 0 if flag_state == MOST_VISITED_FLAG_STATES else flag_state

    mean_value_grid = env.state_grid(value_table, display_flag_states)
    combined_img = None
    if show_expected:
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
            env, mean_value_grid, _arrow_policy(env, policy_grid),
            cmap_name=cmap_name, flag_state=display_flag_states,
        )
    trajectory_img = None
    if show_trajectory:
        trajectory_img = render_trajectory_history(
            env, _grid_trajectories(env, _display_trajectories(session)),
            value_grid=mean_value_grid,
            cmap_name=cmap_name, flag_state=display_flag_states,
        )
    return combined_img, trajectory_img, learning_curve


def _arrow_policy(env: Environment, policy_grid: np.ndarray) -> np.ndarray:
    """Map non-maze actions (RiverSwim left/right) onto the maze arrow codes."""
    if not hasattr(env, "grid_state"):
        return policy_grid
    mapped = policy_grid.copy()
    mapped[policy_grid == env.ACTION_LEFT] = 2
    mapped[policy_grid == env.ACTION_RIGHT] = 3
    return mapped


def _grid_trajectories(env: Environment, trajectories: list[dict]) -> list[dict]:
    if not hasattr(env, "grid_state"):
        return trajectories
    return [
        {**record, "trajectory": [env.grid_state(state) for state in record["trajectory"]]}
        for record in trajectories
    ]
