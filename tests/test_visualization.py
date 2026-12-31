import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from environments.dearden_maze import DeardenMazeEnv
from visualization.rendering import (
    MOST_VISITED_FLAG_STATES,
    _draw_flag_icons,
    _fit_heatmap_value,
    _format_heatmap_value,
    _heatmap_value_font,
    _integer_axis_ticks,
    _load_font,
    _render_current_charts,
    _render_learning_curve,
    _rolling_reward_per_steps,
    _sampled_reward_bins,
    _value_to_rgb,
    render_combined_view,
    render_exception_location_heatmaps,
    render_observed_movement_heatmaps,
    render_sampled_reward_histogram,
    render_trajectory_history,
)


class BaselineValueChartTests(unittest.TestCase):
    def test_value_charts_use_learned_q_without_planning_or_mutating_the_agent(self):
        from algorithms.modelfree import MODEL_FREE_AGENTS
        from training.session import init_session

        for algorithm in MODEL_FREE_AGENTS:
            with self.subTest(algorithm=algorithm):
                session = init_session(
                    0.9, algorithm=algorithm, environment="riverswim",
                    river_swim={"n_states": 4},
                )
                agent = session["agent"]
                expected_q = np.arange(agent.Q.size, dtype=float).reshape(agent.Q.shape)
                agent.Q[:] = expected_q
                with patch.object(agent, "posterior_mean_mdp", side_effect=AssertionError), \
                        patch.object(agent, "solve_dp", side_effect=AssertionError), \
                        patch.object(agent, "sample_mdp", side_effect=AssertionError):
                    combined, trajectory, _ = _render_current_charts(session, "viridis", 0)
                np.testing.assert_array_equal(session["current_q_table"], expected_q)
                np.testing.assert_array_equal(
                    session["current_value_table"], expected_q.max(axis=1)
                )
                np.testing.assert_array_equal(agent.Q, expected_q)
                self.assertEqual(combined.shape[:2], (64, 256))
                self.assertEqual(trajectory.shape[:2], (64, 256))


class RewardHistogramTests(unittest.TestCase):
    def test_histogram_includes_all_pairs_and_outliers(self):
        rewards = np.array([[-10.0, 0.0, 0.0], [0.001, 2.0, 1000.0]])
        with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
            image = render_sampled_reward_histogram(rewards)

        indices, counts = _sampled_reward_bins(rewards)
        self.assertEqual(int(counts.sum()), rewards.size)
        np.testing.assert_array_equal(indices, [-200, 0, 40, 20000])
        np.testing.assert_array_equal(counts, [1, 3, 1, 1])
        self.assertIn("Sampled rewards across 6 state-action pairs", [call.args[2] for call in text.call_args_list])
        self.assertEqual(image.shape, (340, 720, 3))

    def test_bins_have_width_005_and_include_boundaries(self):
        rewards = np.array([[-0.101, -0.1, -0.051, -0.05, -0.001, 0, 0.001,
                             0.049, 0.05, 0.099, 0.1, 0.15, 3]])
        indices, counts = _sampled_reward_bins(rewards)
        np.testing.assert_array_equal(indices, [-3, -2, -1, 0, 1, 2, 3, 60])
        np.testing.assert_array_equal(counts, [1, 2, 2, 3, 2, 1, 1, 1])

    def test_zero_through_three_are_distinct_axis_labels_even_with_outliers(self):
        for rewards in (np.zeros((1, 3)), np.array([[-1000.0, 0.0, 1000.0]])):
            with self.subTest(rewards=rewards), \
                    patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
                render_sampled_reward_histogram(rewards)
            ticks = {
                call.args[2]: call.args[1][0]
                for call in text.call_args_list
                if call.args[1][1] == 293 and call.args[2] in ("0", "1", "2", "3")
            }
            self.assertEqual(set(ticks), {"0", "1", "2", "3"})
            self.assertTrue(all(ticks[str(i + 1)] - ticks[str(i)] > 20 for i in range(3)))

    def test_y_axis_caps_bars_at_100_and_marks_clipping(self):
        rewards = np.array([[0.0] * 105 + [1.0] * 50 + [2.0] * 101])
        with patch.object(ImageDraw.ImageDraw, "rectangle", autospec=True) as rectangles, \
                patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
            render_sampled_reward_histogram(rewards)
        self.assertEqual([call.args[1][1] for call in rectangles.call_args_list], [46, 167, 46])
        labels = [call.args[2] for call in text.call_args_list]
        self.assertIn("Pairs (capped at 100)", labels)
        self.assertIn("100", labels)

    def test_constant_values_are_rendered(self):
        image = render_sampled_reward_histogram(np.zeros((2, 3)))
        self.assertEqual(image.shape, (340, 720, 3))
        self.assertTrue(np.any(np.all(image == [59, 130, 246], axis=2)))

    def test_sparse_outlier_bin_is_visible(self):
        rewards = np.zeros((1, 1001))
        rewards[0, -1] = 1000
        image = render_sampled_reward_histogram(rewards)
        self.assertTrue(np.any(np.all(image[287, 670:696] == [59, 130, 246], axis=1)))

    def test_empty_invalid_shape_and_nonfinite_values_are_rejected(self):
        for rewards in (np.empty((0, 2)), np.array([1.0, 2.0]),
                        np.array([[np.nan]]), np.array([[np.inf]])):
            with self.subTest(rewards=rewards), self.assertRaises(ValueError):
                render_sampled_reward_histogram(rewards)


class LearningCurveAxisTests(unittest.TestCase):
    def test_axis_uses_integer_ticks_and_covers_plotted_values(self):
        for low, high in ((0.0, 0.0), (0.15, 0.85), (2.2, 8.7), (-5.4, -1.1)):
            with self.subTest(low=low, high=high):
                y_min, y_max, ticks = _integer_axis_ticks(low, high)

                self.assertLessEqual(y_min, low)
                self.assertGreaterEqual(y_max, high)
                self.assertLessEqual(len(ticks), 5)
                self.assertTrue(all(isinstance(tick, int) for tick in ticks))

    def test_big_maze_flag_icons_use_scaled_positions(self):
        env = DeardenMazeEnv(big_maze=True)
        cell_px = 32
        image = Image.new("RGB", (env.cols * cell_px, env.rows * cell_px), "white")
        _draw_flag_icons(ImageDraw.Draw(image), env, cell_px, 0)

        for row, col in env.flag_locations:
            pixel = (col * cell_px + int(cell_px * 0.24), row * cell_px + cell_px // 2)
            self.assertEqual(image.getpixel(pixel), (15, 23, 42))

    def test_big_maze_rejects_most_visited_before_calculating_occupancy(self):
        session = {"env": DeardenMazeEnv(big_maze=True)}
        with self.assertRaisesRegex(ValueError, "unavailable for Big Maze"):
            _render_current_charts(session, "viridis", MOST_VISITED_FLAG_STATES)

    def test_reward_rate_scales_values_and_chart_labels(self):
        self.assertEqual(_rolling_reward_per_steps([1, 3], [30, 90], 30), [1, 1])
        self.assertEqual(_rolling_reward_per_steps([1, 3], [30, 90], 90), [3, 3])
        for steps in (30, 90):
            with self.subTest(steps=steps), \
                    patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
                _render_learning_curve([1], [30], steps)
                self.assertIn(f"Reward/{steps} (50 ep.)", [call.args[2] for call in text.call_args_list])
                text.reset_mock()
                _render_learning_curve([], [], steps)
                self.assertIn(
                    f"Complete an episode to display returns and reward per {steps} steps.",
                    [call.args[2] for call in text.call_args_list],
                )

    def test_chart_uses_maze_scale_for_reward_rate(self):
        for big_maze, steps in ((False, 30), (True, 90)):
            with self.subTest(big_maze=big_maze):
                env = DeardenMazeEnv(big_maze=big_maze)
                agent = Mock()
                agent.posterior_mean_mdp.return_value = (None, None)
                agent.solve_dp.return_value = (
                    np.zeros(env.n_states),
                    np.zeros((env.n_states, env.act_dim)),
                )
                session = {
                    "env": env, "agent": agent, "trajectory_history": [],
                    "episode_returns": [3], "episode_lengths": [90],
                }
                with patch("visualization.rendering.render_combined_view"), \
                        patch("visualization.rendering.render_trajectory_history"), \
                        patch("visualization.rendering._render_learning_curve") as curve:
                    _render_current_charts(session, "viridis", 0)
                curve.assert_called_once_with([3], [90], steps, None, show_average=True)

    def test_hidden_return_and_trajectory_charts_are_not_rendered(self):
        env = DeardenMazeEnv()
        agent = Mock()
        agent.posterior_mean_mdp.return_value = (None, None)
        agent.solve_dp.return_value = (
            np.zeros(env.n_states), np.zeros((env.n_states, env.act_dim)),
        )
        session = {
            "env": env, "agent": agent, "trajectory_history": [],
            "episode_returns": [], "episode_lengths": [],
        }
        with patch("visualization.rendering.render_combined_view") as expected, \
                patch("visualization.rendering.render_trajectory_history") as trajectory:
            _render_current_charts(session, "viridis", 0, False, False)
            agent.posterior_mean_mdp.assert_not_called()
            expected.assert_not_called()
            trajectory.assert_not_called()
            _render_current_charts(session, "viridis", 0, True, False)
            expected.assert_called_once()
            trajectory.assert_not_called()
            expected.reset_mock()
            _render_current_charts(session, "viridis", 0, False, True)
            expected.assert_not_called()
            trajectory.assert_called_once()

    def test_exception_location_maps_fit_each_panel_at_both_scales(self):
        panels = ((12, 58), (364, 58), (12, 288), (364, 288))
        for big_maze in (False, True):
            with self.subTest(big_maze=big_maze):
                env = DeardenMazeEnv(big_maze=big_maze, include_wall_states=True)
                counts = np.zeros((env.act_dim, env.rows, env.cols), dtype=np.int32)
                counts[:, -1, -1] = [1, 2, 3, 4]
                with patch("visualization.rendering._exception_location_counts", return_value=counts):
                    image = render_exception_location_heatmaps(Mock(env=env))

                self.assertEqual(image.shape, (520, 720, 3))
                for action, (panel_x, panel_y) in enumerate(panels):
                    left = panel_x + 25 + (env.cols - 1) * 42 // env.scale
                    top = panel_y + 38 + (env.rows - 1) * 28 // env.scale
                    self.assertLessEqual(panel_x + 25 + env.cols * 42 // env.scale, panel_x + 344)
                    self.assertLessEqual(panel_y + 38 + env.rows * 28 // env.scale, panel_y + 222)
                    self.assertEqual(
                        tuple(image[top + 1, left + 1]),
                        _value_to_rgb((action + 1) / env.FLAG_STATE_COUNT),
                    )

    def test_big_maze_exception_count_font_fits_smallest_cell(self):
        bounds = _load_font(58 // 3, min_font_size=7).getbbox("8")
        self.assertLessEqual(bounds[3] - bounds[1], 28 // 3 - 1)

    def test_return_heatmaps_scale_only_above_threshold(self):
        env = DeardenMazeEnv()
        policy = np.full((env.rows, env.cols), -1)
        grid = np.full((env.rows, env.cols), np.nan)
        grid[2, 2], grid[2, 3] = 1000, 500
        for render in (
            lambda values: render_combined_view(env, values, policy),
            lambda values: render_trajectory_history(env, [], value_grid=values),
        ):
            with self.subTest(render=render):
                normal = render(grid)
                self.assertEqual(normal.shape, (env.rows * 64, env.cols * 64, 3))
                scaled_grid = grid.copy()
                scaled_grid[2, 2] = 1001
                with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
                    scaled = render(scaled_grid)
                labels = [call.args[2] for call in text.call_args_list]
                self.assertEqual(scaled.shape, (env.rows * 64 + 24, env.cols * 64, 3))
                self.assertIn("Values in thousands (x 1,000)", labels)
                self.assertIn("1.00", labels)
                self.assertIn("0.500", labels)

    def test_return_heatmaps_use_fixed_labels_and_bound_tiny_values(self):
        env = DeardenMazeEnv()
        policy = np.full((env.rows, env.cols), -1)
        grid = np.full((env.rows, env.cols), np.nan)
        for location, value in zip(env.locations, (100.0, 999.0, 0.00001, -0.00001)):
            grid[location] = value
        for render in (
            lambda: render_combined_view(env, grid, policy),
            lambda: render_trajectory_history(env, [], value_grid=grid),
        ):
            with self.subTest(render=render), \
                    patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
                render()
                labels = [call.args[2] for call in text.call_args_list if call.args[2] not in ("S", "G")]
                self.assertCountEqual(labels, ["100", "999", "1.00e-5", "-1.00e-5"])

    def test_return_heatmaps_scale_large_negative_values_repeatedly(self):
        env = DeardenMazeEnv()
        policy = np.full((env.rows, env.cols), -1)
        grid = np.full((env.rows, env.cols), np.nan)
        grid[env.locations[0]], grid[env.locations[1]] = -1_000_001, 1000
        for render in (
            lambda: render_combined_view(env, grid, policy),
            lambda: render_trajectory_history(env, [], value_grid=grid),
        ):
            with self.subTest(render=render), \
                    patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
                render()
                labels = [call.args[2] for call in text.call_args_list]
                self.assertIn("Values divided by 1,000,000", labels)
                self.assertIn("-1.00", labels)
                self.assertIn("0.00100", labels)

    def test_return_heatmap_ignores_hidden_wall_values_for_scaling(self):
        env = DeardenMazeEnv(include_wall_states=True)
        grid = np.zeros((env.rows, env.cols))
        wall = next(iter(env.walls))
        grid[wall] = 5000
        policy = np.full((env.rows, env.cols), -1)

        image = render_combined_view(env, grid, policy)

        self.assertEqual(image.shape, (env.rows * 64, env.cols * 64, 3))

    def test_trajectory_scaling_uses_latest_recorded_value_grid(self):
        env = DeardenMazeEnv()
        current = np.zeros((env.rows, env.cols))
        recorded = current.copy()
        recorded[2, 2] = 2000
        image = render_trajectory_history(
            env, [{"trajectory": [], "value_grid": recorded}], value_grid=current
        )
        self.assertEqual(image.shape, (env.rows * 64 + 24, env.cols * 64, 3))

    def test_value_labels_fit_beside_flag_icons(self):
        env = DeardenMazeEnv()
        grid = np.full((env.rows, env.cols), np.nan)
        location = next(iter(env.flag_locations))
        grid[location] = 1234
        policy = np.full((env.rows, env.cols), -1)
        for render in (
            lambda: render_combined_view(env, grid, policy),
            lambda: render_trajectory_history(env, [], value_grid=grid),
        ):
            with self.subTest(render=render), \
                    patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
                render()
                label = next(call for call in text.call_args_list if call.args[2] == "1.23")
                x = label.args[1][0]
                bounds = label.kwargs["font"].getbbox("1.23")
                self.assertGreaterEqual(x + bounds[0], location[1] * 64 + 0.6 * 64)
                self.assertLessEqual(x + bounds[2], (location[1] + 1) * 64)

    def test_value_scaling_does_not_change_heatmap_colors(self):
        env = DeardenMazeEnv()
        grid = np.full((env.rows, env.cols), np.nan)
        grid[2, 2], grid[2, 3] = 500, 1000
        policy = np.full((env.rows, env.cols), -1)
        normal = render_combined_view(env, grid, policy)
        scaled = render_combined_view(env, grid * 2, policy)
        np.testing.assert_array_equal(normal[132, 132], scaled[156, 132])

    def test_return_heatmap_value_font_is_larger_when_labels_fit(self):
        old_bounds = _load_font(64).getbbox("0.5")
        font = _heatmap_value_font(64, ["0.5", "1.2"])
        bounds = font.getbbox("0.5")
        self.assertGreater(bounds[3] - bounds[1], old_bounds[3] - old_bounds[1])
        self.assertLessEqual(bounds[2] - bounds[0], 64 * 0.62)

    def test_heatmap_values_use_three_significant_figures_when_they_fit(self):
        for value, expected in (
            (0.0, "0.00"), (1.0, "1.00"), (0.5, "0.500"), (1.23456, "1.23"),
            (12.3456, "12.3"), (123.456, "123"), (-0.012345, "-0.0123"),
            (0.00012345, "1.23e-4"), (-0.00001, "-1.00e-5"),
        ):
            with self.subTest(value=value):
                self.assertEqual(_format_heatmap_value(value), expected)
        font = _heatmap_value_font(64, ["-1.23e-4"])
        self.assertEqual(_fit_heatmap_value(-0.000123, font, 64 * 0.62), "-1.23e-4")
        flag_font = _heatmap_value_font(64, ["-1.23e-4"], width_ratio=0.34)
        self.assertEqual(_fit_heatmap_value(-0.000123, flag_font, 64 * 0.34), "-1.23e-4")
        self.assertEqual(_fit_heatmap_value(-0.000123, flag_font, 20), "-1.2e-4")
        self.assertEqual(_fit_heatmap_value(-0.0001, flag_font, 15), "-1e-4")

    def test_movement_count_heatmap_displays_full_integer_counts(self):
        env = DeardenMazeEnv()
        agent = Mock()
        agent.env = env
        agent.observed_movement_counts_by_action = {
            action: np.zeros((3, 3), dtype=np.int64)
            for action in range(env.act_dim)
        }
        agent.observed_reset_counts_by_action = {action: 250 for action in range(env.act_dim)}
        agent.observed_reset_counts_by_action[0] = 2_000_000
        counts = agent.observed_movement_counts_by_action[0]
        counts[0, 0], counts[1, 1] = 1001, 999999
        with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
            render_observed_movement_heatmaps(agent)
        labels = [call.args[2] for call in text.call_args_list]
        self.assertIn("1001", labels)
        self.assertIn("999999", labels)
        self.assertIn("Up (resets: 2000000)", labels)
        self.assertIn("Down (resets: 250)", labels)
        self.assertIn("Observed movement counts by action", labels)


if __name__ == "__main__":
    unittest.main()
