import os
import socket
import sys

if __name__ == "__main__":
    print("Loading PSRL app (imports can take about 10 seconds)...", flush=True)

import gradio as gr

from bayesian_dp import (
    DEFAULT_REWARD_PRIOR_KAPPA,
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_TRANSITION_CONCENTRATION,
    DEFAULT_ZERO_REWARD_PROBABILITY,
    DP_MAX_ITERATIONS,
    DP_TOLERANCE,
)
from callbacks import (
    ChartSettings,
    FLAG_STATE_CHOICES,
    reset_agent,
    run_rollout,
    run_training,
    select_big_maze,
    select_reward_prior,
    set_chart_interval,
    set_environment,
    set_expected_chart_visibility,
    set_movement_chart_visibility,
    set_reward_chart_visibility,
    set_trajectory_chart_visibility,
    stop_training,
    update_flag_state,
)
from environment import DeardenMazeEnv
from paper_evaluation import (
    BIG_MAZE_RUN_COUNT,
    DEFAULT_PAPER_MODELS,
    PAPER_PHASE_STEPS,
    PAPER_RUN_COUNT,
    reset_paper_evaluation,
    run_paper_evaluation,
    stop_paper_evaluation,
)
from pooled_mdp import PooledStrensBayesianDP
from rendering import MOST_VISITED_FLAG_STATES, REWARD_RATE_STEPS
from training import (
    ALGORITHM_PSRL,
    ALGORITHM_UCBVI,
    DEFAULT_EPISODE_STEP_LIMIT,
    ENVIRONMENT_DEARDEN,
    ENVIRONMENT_RIVERSWIM,
    HYPOTHESIS_RESAMPLE_INTERVAL,
    RIVERSWIM_EPISODE_STEPS,
)
from ucbvi import GREEDY_BONUS_SCALE

def _river_swim_spec(settings: ChartSettings) -> dict | None:
    if settings.environment != ENVIRONMENT_RIVERSWIM:
        return None
    return dict(settings.river_swim)


def _merge_model_groups(args):
    """Join the two model checkbox groups (the last two args before settings)."""
    *rest, model_based, model_free, settings = args
    return [*rest, [*model_based, *model_free]], settings


def _reset_paper_evaluation(*args):
    evaluation_args, settings = _merge_model_groups(args)
    return reset_paper_evaluation(*evaluation_args, river_swim=_river_swim_spec(settings))


def _run_paper_evaluation(*args):
    evaluation_args, settings = _merge_model_groups(args)
    yield from run_paper_evaluation(*evaluation_args, river_swim=_river_swim_spec(settings))


DEFAULT_ENVIRONMENT = ENVIRONMENT_RIVERSWIM
DEFAULT_RIVERSWIM = DEFAULT_ENVIRONMENT == ENVIRONMENT_RIVERSWIM


def _learning_curve_title(big_maze: bool, settings: ChartSettings | None = None) -> str:
    if settings is not None and settings.environment == ENVIRONMENT_RIVERSWIM:
        steps = 8 + 2 * int(settings.river_swim.get("n_states", 20))
    else:
        steps = REWARD_RATE_STEPS * (DeardenMazeEnv.BIG_MAZE_SCALE if big_maze else 1)
    return f"Returns & Reward per {steps} Steps"


def _update_learning_curve_title(big_maze: bool, settings: ChartSettings | None = None):
    title = _learning_curve_title(big_maze, settings)
    return gr.update(value=f"### {title}"), gr.update(label=title)


def _update_paper_run_count(big_maze: bool, current: int, standard: int | None):
    if big_maze:
        return BIG_MAZE_RUN_COUNT, int(current)
    return (PAPER_RUN_COUNT if standard is None else standard), None


with gr.Blocks(title="Explorations in Posterior Sampling for Reinforcement Learning") as demo:
    gr.Markdown(
        "## Explorations in Posterior Sampling for Reinforcement Learning\n"
        "Uses the 6×7 Dearden Maze environment from acguez/bamcp or an expanded 18×21 Big Maze, "
        "with three flags, "
        "0.1 perpendicular-action slip, exit-triggered flag collection, and reward equal to collected "
        "flags on reaching the goal, followed immediately by reset to start. Choose the tabular "
        "Strens Bayesian DP posterior or its two-level pooled variant, which shares action-level "
        "transition effects by default and samples local state-action exceptions. Both run value "
        "iteration over the selected state space. The app resamples "
        "its hypothesis every 24 steps (72 in Big Maze) and "
        "continues training until Pause. The sampled reward model can be shown "
        "during training or before a hypothesis rollout begins. By default episodes have no artificial timeout "
        "(paper behavior); an optional timeout is available below. The performance chart refreshes "
        "each episode; other charts refresh at the selected interval. Rewards use a state-action model with unknown "
        "mean and precision; an optional proper Normal-Gamma prior is available. "
        "DP value iteration is capped at "
        f"{DP_MAX_ITERATIONS} sweeps at tolerance {DP_TOLERANCE:g}; if it does not "
        "converge, the last iterate is used."
    )
    session_state = gr.State()
    chart_settings_state = gr.State(ChartSettings(
        environment=DEFAULT_ENVIRONMENT,
        river_swim={
            "n_states": 20, "p_right": 0.35, "reward_left": 0.005,
            "reward_right": 1.0, "episodic": False, "neighbors_only": False,
        },
    ))
    paper_evaluation_state = gr.State()
    standard_gamma_state = gr.State()
    standard_reward_prior_std_state = gr.State()
    standard_paper_run_count_state = gr.State()

    with gr.Tabs():
        with gr.Tab("Interactive training"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Accordion("Environment", open=True):
                        environment_dropdown = gr.Dropdown(
                            choices=[
                                ("Dearden Maze", ENVIRONMENT_DEARDEN),
                                ("RiverSwim", ENVIRONMENT_RIVERSWIM),
                            ],
                            value=DEFAULT_ENVIRONMENT,
                            label="Environment",
                            info="Changing it starts a fresh session.",
                        )
                        with gr.Column(visible=DEFAULT_ENVIRONMENT == ENVIRONMENT_RIVERSWIM) as river_swim_group:
                            river_mode_radio = gr.Radio(
                                ["Continuing", "Episodic"], value="Continuing",
                                label="Task type",
                                info=(
                                    "Continuing: never resets (returns reported per "
                                    f"{RIVERSWIM_EPISODE_STEPS}-step block). Episodic: the state resets "
                                    "to the start after the episode timeout."
                                ),
                            )
                            river_any_successor_checkbox = gr.Checkbox(
                                value=True,
                                label="Successors can be any state",
                                info=(
                                    "Checked: the agent allows a transition from any state to any "
                                    "state; unchecked: only itself and its immediate neighbours. "
                                    "Changing this starts a fresh session."
                                ),
                            )
                            river_n_states_slider = gr.Slider(
                                2, 30, value=20, step=1,
                                label="RiverSwim states",
                                info="More states make the large right-bank reward harder to find.",
                            )
                            river_p_right_slider = gr.Slider(
                                0.05, 0.95, value=0.35, step=0.05,
                                label="P(swim right succeeds)",
                                info=(
                                    "Swimming right moves forward from interior states with this probability (paper: 0.35), "
                                    "is swept back with 0.05, and otherwise stays. Lower is harder."
                                ),
                            )
                            river_reward_left_input = gr.Number(
                                value=0.005, label="Left-bank reward (small, easy)",
                                info="Paid for swimming left in the first state (paper: 5/1000).",
                            )
                            river_reward_right_input = gr.Number(
                                value=1.0, label="Right-bank reward (large, hard)",
                                info="Paid when staying in the last state after swimming right (probability 0.6).",
                            )
                            gr.Markdown(
                                "Osband et al. (2013) RiverSwim: starts in the first state. Episodic "
                                "uses the episode timeout setting, or 8 + 2 ? states (20 at six "
                                "states) when it is 0."
                            )
                        big_maze_checkbox = gr.Checkbox(
                            value=False,
                            visible=not DEFAULT_RIVERSWIM,
                            label="Big Maze (18×21)",
                            info=(
                                "Split each original cell into 3×3 cells. Requires "
                                "immediate-neighbour successors; changing this starts a fresh session. "
                                "Switching back restores the standard-maze discount factor "
                                "and reward prior scale."
                            ),
                        )
                        stochastic_reward_checkbox = gr.Checkbox(
                            value=True,
                            visible=not DEFAULT_RIVERSWIM,
                            label="Stochastic reward",
                            info=(
                                "At the goal: 1 flag pays 1; 2 flags pay 1 or 3 (50/50); "
                                "3 flags pay 1 (75%) or 9 (25%). Means are unchanged (1, 2, 3). "
                                "Changing this starts a fresh session."
                            ),
                        )
                        neighbors_only_checkbox = gr.Checkbox(
                            value=True,
                            visible=not DEFAULT_RIVERSWIM,
                            label="Limit successors to immediate neighbours",
                            info=(
                                "Checked: self and immediate neighbours; unchecked: any state in "
                                "the selected state space. Big Maze requires this option. "
                                "The goal still resets to start."
                            ),
                        )
                        include_wall_states_checkbox = gr.Checkbox(
                            value=False,
                            visible=not DEFAULT_RIVERSWIM,
                            label="Include wall cells as model states",
                            info=(
                                "Wall cells can be hypothesized as successors, but the simulator "
                                "still blocks movement into them."
                            ),
                        )
                        gamma_slider = gr.Slider(
                            0.8,
                            0.999,
                            value=0.99,
                            step=0.005,
                            label="Discount factor γ (replication setting)",
                            info="Selecting Big Maze sets γ to 0.995; you can adjust it.",
                        )
                        episode_timeout_slider = gr.Slider(
                            0,
                            200,
                            value=DEFAULT_EPISODE_STEP_LIMIT,
                            step=10,
                            label="Optional episode timeout (moves)",
                            info="0 disables the timeout and follows the paper.",
                        )
                    with gr.Accordion("RL Algorithm", open=True):
                        algorithm_dropdown = gr.Dropdown(
                            choices=[
                                ("PSRL (Strens 2000)", ALGORITHM_PSRL),
                                ("UCBVI-BF (Azar, Osband & Munos 2017)", ALGORITHM_UCBVI),
                            ],
                            value=ALGORITHM_PSRL,
                            label="Algorithm family",
                            info=(
                                "PSRL samples a hypothesis from a Bayesian posterior. UCBVI-BF is "
                                "frequentist: it plans on the empirical model with a Bernstein-Freedman "
                                "exploration bonus (stationary, discounted, continuing; same successor "
                                "support as PSRL) and replans at the same interval. Changing it starts "
                                "a fresh session. Charts show the bonus-free plan on the empirical model."
                            ),
                        )
                        ucbvi_bonus_scale_input = gr.Checkbox(
                            value=False,
                            label=f"UCBVI-BF (greedy limit, bonus scale = {GREEDY_BONUS_SCALE:g})",
                            info=(
                                "Off: the full theoretical Bernstein-Freedman bonus (scale 1), capped at "
                                "r_max/(1-γ). On: scale the bonus by 1e-6, so optimism only breaks ties "
                                "and the agent is essentially greedy on the empirical model. Tuned on "
                                "the standard maze; it forfeits the regret guarantee."
                            ),
                            visible=False,
                        )
                        posterior_model_dropdown = gr.Dropdown(
                            choices=[
                                ("Tabular Strens Bayesian DP", "tabular"),
                                ("Pooled (action-shared + local exceptions)", "pooled"),
                            ],
                            value="tabular",
                            label="Posterior model",
                            info=(
                                "Pooled mode shares ordinary movement effects across states "
                                "for each action, with a positive prior for every shared effect. "
                                "Exceptions are updated over four Gibbs cycles per hypothesis, "
                                "starting from the previous assignments. Pairs where any shared "
                                "effect is illegal are exceptions. Changing model or "
                                "concentrations starts a fresh session."
                            ),
                        )
                        tabular_concentration_input = gr.Number(
                            value=DEFAULT_TRANSITION_CONCENTRATION,
                            label="Tabular transition concentration α",
                            info="Positive pseudo-count per active effect.",
                        )
                        pooled_shared_concentration_input = gr.Number(
                            value=PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
                            label="Pooled shared concentration α",
                            info="Positive pseudo-count for each modal shared effect.",
                            visible=False,
                        )
                        pooled_local_concentration_input = gr.Number(
                            value=PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
                            label="Pooled local concentration α",
                            info="Positive pseudo-count per active exception effect.",
                            visible=False,
                        )
                        reward_prior_std_input = gr.Number(
                            value=DEFAULT_REWARD_PRIOR_STD,
                            label="Reward prior scale σ₀",
                            info=(
                                "Positive scale for reward noise. In proper-prior mode, the "
                                "conditional prior standard deviation of the mean is σ/√κ₀. "
                                "Selecting Big Maze sets σ₀ to 0.005; you can adjust it."
                            ),
                        )
                        proper_reward_prior_input = gr.Checkbox(
                            value=True,
                            label="Use proper reward prior",
                            info=(
                                "Use a coherent Normal-Gamma prior and posterior for each "
                                "state-action reward. Enabling sets κ₀ to 0.01 and σ₀ "
                                "to 0.01 (0.005 for Big Maze), and starts a fresh session."
                            ),
                        )
                        reward_prior_kappa_input = gr.Number(
                            value=DEFAULT_REWARD_PRIOR_KAPPA,
                            label="Reward prior mean weight κ₀",
                            info=(
                                "Positive effective prior observation count in proper-prior "
                                "mode. Smaller values make observations dominate more quickly."
                            ),
                            visible=True,
                        )
                        zero_reward_probability_input = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            step=0.01,
                            value=DEFAULT_ZERO_REWARD_PROBABILITY,
                            label="Prior probability of zero reward",
                            info="Disabled for now; fixed at zero.",
                            interactive=False,
                            visible=False,
                        )
                    with gr.Accordion("Diagnostics", open=True):
                        flag_state_dropdown = gr.Dropdown(
                            choices=FLAG_STATE_CHOICES,
                            value=MOST_VISITED_FLAG_STATES,
                            visible=not DEFAULT_RIVERSWIM,
                            label="Flag-state value slice",
                            info="Most visited is unavailable for Big Maze.",
                        )
                        show_reward_distribution_checkbox = gr.Checkbox(
                            value=True,
                            label="Show reward distribution",
                            info=(
                                "Shows all state-action rewards in the latest training sample "
                                "(updated after each episode) or initial rollout hypothesis."
                            ),
                        )
                        show_movement_heatmap_checkbox = gr.Checkbox(
                            value=False,
                            label="Show action transition heatmaps",
                            info=(
                                "Off by default; switched on automatically for the pooled model. "
                                "Pooled mode also shows mean local transitions and counts for "
                                "sampled exception state-actions in the latest hypothesis, plus "
                                "maps of observed sampled exceptions by location and action."
                            ),
                        )
                        show_expected_return_checkbox = gr.Checkbox(
                            value=True, label="Show expected return heatmap",
                        )
                        show_trajectory_checkbox = gr.Checkbox(
                            value=True, label="Show recent trajectories heatmap",
                        )
                        chart_interval_input = gr.Number(
                            value=10,
                            minimum=1,
                            precision=0,
                            label="Update charts every N episodes",
                            info="The performance chart and status update every episode.",
                        )

                    with gr.Row():
                        rewind_btn = gr.Button("⏮ Reset")
                        play_btn = gr.Button("▶ Train", variant="primary")
                        pause_btn = gr.Button("⏸ Pause", variant="stop")
                        rollout_btn = gr.Button("🎲 Hypothesis")

                with gr.Column(scale=3):
                    with gr.Row():
                        with gr.Column() as expected_return_column:
                            gr.Markdown("### Expected Return Heatmap & Greedy Policy")
                            combined_out = gr.Image(
                                label="Expected Return Heatmap & Greedy Policy",
                                show_label=False,
                                type="numpy",
                            )
                        with gr.Column() as trajectory_column:
                            gr.Markdown("### Recent Trajectories and Sampled Expected Returns")
                            trajectory_out = gr.Image(
                                label="Recent Trajectories and Sampled Expected Returns",
                                show_label=False,
                                type="numpy",
                            )
                    status_out = gr.Textbox(label="Status & Metrics", interactive=False)
                    reward_distribution_out = gr.Image(
                        label="Sampled reward distribution",
                        alt_text="Histogram of sampled rewards across all state-action pairs.",
                        type="numpy",
                        interactive=False,
                        visible=True,
                    )
                    movement_heatmap_out = gr.Image(
                        label="Action transition heatmaps",
                        interactive=False,
                        type="numpy",
                        visible=False,
                    )
                    initial_title = _learning_curve_title(False, chart_settings_state.value)
                    learning_curve_title = gr.Markdown(f"### {initial_title}")
                    learning_curve_out = gr.Image(
                        label=initial_title,
                        show_label=False,
                        type="numpy",
                    )

        with gr.Tab("Evaluation"):
            gr.Markdown(
                "## Multiple Comparison Runs\n"
                "By default, run 16 independent paired standard-maze trials (4 for Big Maze) for the selected models "
                "(tabular PSRL, pooled PSRL, and/or UCBVI-BF), each with "
                f"eight {PAPER_PHASE_STEPS:,}-step phases "
                f"({PAPER_PHASE_STEPS * DeardenMazeEnv.BIG_MAZE_SCALE:,} steps for Big Maze). "
                "RiverSwim phases are 1,250 steps. "
                "Progress is saved every 5,000 steps so evaluation can be paused "
                "and resumed. The results table updates at the end of every phase; paper "
                "reference values are available for standard-maze phases 1, 2, and 8. Concentrations "
                "use the settings on the Interactive training tab."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    paper_run_count_slider = gr.Slider(
                        1,
                        PAPER_RUN_COUNT,
                        value=PAPER_RUN_COUNT,
                        step=1,
                        label="Independent runs",
                        info="The paper used 16 standard-maze runs; Big Maze defaults to 4.",
                    )
                    paper_model_free_group = gr.CheckboxGroup(
                        choices=[
                            ("Q-learning (Watkins 1989, epsilon-greedy)", "qlearning"),
                            ("Delayed Q-learning (Strehl et al. 2006, optimistic)", "delayed_q"),
                            ("Double Q-learning (van Hasselt 2010, epsilon-greedy)", "double_q"),
                        ],
                        value=["qlearning"],
                        label="Methods that do not estimate a model",
                    )
                    paper_models_group = gr.CheckboxGroup(
                        choices=[
                            ("Tabular PSRL (Strens 2000)", "tabular"),
                            ("R-Max (Brafman & Tennenholtz 2002)", "rmax"),
                            ("UCBVI-BF (Azar et al. 2017, theory bonus scale 1)", "ucbvi_theory"),
                            (f"UCBVI-BF (Azar et al. 2017, greedy limit, bonus scale = {GREEDY_BONUS_SCALE:g})", "ucbvi_greedy"),
                            ("Pooled PSRL (2026)", "pooled"),
                        ],
                        value=["tabular", "rmax", "pooled"],
                        label="Methods that estimate a model",
                        info="Select at least one method across both groups.",
                    )
                    with gr.Row():
                        paper_evaluation_btn = gr.Button(
                            "Go",
                            variant="primary",
                        )
                        pause_paper_evaluation_btn = gr.Button(
                            "Pause evaluation",
                            variant="stop",
                        )
                        reset_paper_evaluation_btn = gr.Button("Reset evaluation")
                with gr.Column(scale=2):
                    paper_results_out = gr.Markdown()

    base_params = [
        gamma_slider,
        posterior_model_dropdown,
        flag_state_dropdown,
        neighbors_only_checkbox,
        include_wall_states_checkbox,
        reward_prior_std_input,
        zero_reward_probability_input,
        episode_timeout_slider,
    ]
    view_outputs = [
        session_state,
        combined_out,
        trajectory_out,
        status_out,
        learning_curve_out,
        movement_heatmap_out,
        reward_distribution_out,
    ]
    concentration_params = [
        tabular_concentration_input,
        pooled_shared_concentration_input,
        pooled_local_concentration_input,
    ]
    paper_model_params = [
        proper_reward_prior_input, reward_prior_kappa_input, big_maze_checkbox,
    ]
    additional_model_params = paper_model_params + [
        algorithm_dropdown, ucbvi_bonus_scale_input, stochastic_reward_checkbox,
    ]

    demo.load(
        fn=reset_agent,
        inputs=base_params + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    rewind_btn.click(
        fn=reset_agent,
        inputs=base_params + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    training_event = play_btn.click(
        fn=run_training,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
        concurrency_limit=1,
    )
    pause_btn.click(
        fn=stop_training,
        inputs=[session_state, chart_settings_state],
        outputs=view_outputs,
        cancels=[training_event],
    )
    rollout_btn.click(
        fn=run_rollout,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    flag_state_dropdown.change(
        fn=update_flag_state,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    posterior_model_dropdown.change(
        fn=update_flag_state,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    algorithm_dropdown.change(
        fn=update_flag_state,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    ucbvi_bonus_scale_input.change(
        fn=update_flag_state,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    stochastic_reward_checkbox.input(
        fn=update_flag_state,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    algorithm_dropdown.change(
        fn=lambda algorithm, model, proper: (
            gr.update(visible=algorithm == ALGORITHM_UCBVI),
            *(gr.update(visible=algorithm == ALGORITHM_PSRL) for _ in range(4)),
            gr.update(visible=algorithm == ALGORITHM_PSRL and model == "pooled"),
            gr.update(visible=algorithm == ALGORITHM_PSRL and model == "pooled"),
            gr.update(visible=algorithm == ALGORITHM_PSRL and bool(proper)),
            algorithm == ALGORITHM_PSRL and model == "pooled",
        ),
        inputs=[algorithm_dropdown, posterior_model_dropdown, proper_reward_prior_input],
        outputs=[
            ucbvi_bonus_scale_input,
            posterior_model_dropdown,
            tabular_concentration_input,
            reward_prior_std_input,
            proper_reward_prior_input,
            pooled_shared_concentration_input,
            pooled_local_concentration_input,
            reward_prior_kappa_input,
            show_movement_heatmap_checkbox,
        ],
    )
    posterior_model_dropdown.change(
        fn=lambda model: (
            gr.update(visible=model == "pooled"),
            gr.update(visible=model == "pooled"),
            model == "pooled",
        ),
        inputs=[posterior_model_dropdown],
        outputs=[
            pooled_shared_concentration_input,
            pooled_local_concentration_input,
            show_movement_heatmap_checkbox,
        ],
    )
    environment_inputs = [
        chart_settings_state, environment_dropdown, river_n_states_slider,
        river_p_right_slider, river_reward_left_input, river_reward_right_input,
        river_mode_radio, river_any_successor_checkbox,
    ]
    environment_outputs = [
        river_swim_group, big_maze_checkbox, stochastic_reward_checkbox,
        neighbors_only_checkbox, include_wall_states_checkbox, flag_state_dropdown,
    ]
    for environment_control, event_name in (
        (environment_dropdown, "input"),
        (river_n_states_slider, "release"),
        (river_p_right_slider, "release"),
        (river_reward_left_input, "input"),
        (river_reward_right_input, "input"),
        (river_mode_radio, "input"),
        (river_any_successor_checkbox, "input"),
    ):
        getattr(environment_control, event_name)(
            fn=set_environment,
            inputs=environment_inputs,
            outputs=environment_outputs,
        ).then(
            fn=_update_learning_curve_title,
            inputs=[big_maze_checkbox, chart_settings_state],
            outputs=[learning_curve_title, learning_curve_out],
        ).then(
            fn=update_flag_state,
            inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
            outputs=view_outputs,
        )
    neighbors_only_checkbox.input(
        fn=update_flag_state,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    big_maze_select_event = big_maze_checkbox.input(
        fn=select_big_maze,
        inputs=base_params + [session_state] + concentration_params + additional_model_params
        + [standard_gamma_state, standard_reward_prior_std_state, chart_settings_state],
        outputs=view_outputs + [
            neighbors_only_checkbox, flag_state_dropdown, gamma_slider, standard_gamma_state,
            reward_prior_std_input, standard_reward_prior_std_state, stochastic_reward_checkbox,
        ],
    )
    big_maze_checkbox.change(
        fn=_update_learning_curve_title,
        inputs=[big_maze_checkbox, chart_settings_state],
        outputs=[learning_curve_title, learning_curve_out],
    )
    include_wall_states_checkbox.change(
        fn=update_flag_state,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    reward_prior_std_input.input(
        fn=update_flag_state,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    reward_prior_kappa_input.input(
        fn=update_flag_state,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    proper_reward_prior_input.input(
        fn=select_reward_prior,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs + [reward_prior_std_input, reward_prior_kappa_input],
    )
    proper_reward_prior_input.change(
        fn=lambda proper: gr.update(visible=bool(proper)),
        inputs=[proper_reward_prior_input],
        outputs=[reward_prior_kappa_input],
    )
    episode_timeout_slider.change(
        fn=update_flag_state,
        inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
        outputs=view_outputs,
    )
    for model_input in concentration_params:
        model_input.change(
            fn=update_flag_state,
            inputs=base_params + [session_state] + concentration_params + additional_model_params + [chart_settings_state],
            outputs=view_outputs,
        )
    show_reward_distribution_checkbox.change(
        fn=set_reward_chart_visibility,
        inputs=[show_reward_distribution_checkbox, chart_settings_state, session_state],
        outputs=[reward_distribution_out],
    )
    show_movement_heatmap_checkbox.change(
        fn=set_movement_chart_visibility,
        inputs=[show_movement_heatmap_checkbox, chart_settings_state, session_state],
        outputs=[movement_heatmap_out],
    )
    show_expected_return_checkbox.change(
        fn=set_expected_chart_visibility,
        inputs=[show_expected_return_checkbox, chart_settings_state, session_state, flag_state_dropdown],
        outputs=[expected_return_column, combined_out],
    )
    show_trajectory_checkbox.change(
        fn=set_trajectory_chart_visibility,
        inputs=[show_trajectory_checkbox, chart_settings_state, session_state, flag_state_dropdown],
        outputs=[trajectory_column, trajectory_out],
    )
    chart_interval_input.input(
        fn=set_chart_interval,
        inputs=[chart_interval_input, chart_settings_state],
        outputs=[],
    )
    paper_eval_params = [
        gamma_slider,
        neighbors_only_checkbox,
        include_wall_states_checkbox,
        reward_prior_std_input,
        zero_reward_probability_input,
        episode_timeout_slider,
        paper_run_count_slider,
    ]
    paper_model_inputs = paper_model_params + [stochastic_reward_checkbox, paper_models_group, paper_model_free_group]
    paper_environment_input = [chart_settings_state]
    demo.load(
        fn=_reset_paper_evaluation,
        inputs=paper_eval_params + concentration_params + paper_model_inputs + paper_environment_input,
        outputs=[paper_evaluation_state, paper_results_out],
    )
    paper_evaluation_event = paper_evaluation_btn.click(
        fn=_run_paper_evaluation,
        inputs=paper_eval_params + [paper_evaluation_state] + concentration_params + paper_model_inputs + paper_environment_input,
        outputs=[paper_evaluation_state, paper_results_out],
        concurrency_limit=1,
    )
    pause_paper_evaluation_btn.click(
        fn=stop_paper_evaluation,
        inputs=[paper_evaluation_state],
        outputs=[paper_evaluation_state, paper_results_out],
        cancels=[paper_evaluation_event],
    )
    reset_paper_evaluation_btn.click(
        fn=_reset_paper_evaluation,
        inputs=paper_eval_params + concentration_params + paper_model_inputs + paper_environment_input,
        outputs=[paper_evaluation_state, paper_results_out],
    )
    big_maze_select_event.then(
        fn=_update_paper_run_count,
        inputs=[big_maze_checkbox, paper_run_count_slider, standard_paper_run_count_state],
        outputs=[paper_run_count_slider, standard_paper_run_count_state],
        cancels=[paper_evaluation_event],
    ).then(
        fn=_reset_paper_evaluation,
        inputs=paper_eval_params + concentration_params + paper_model_inputs + paper_environment_input,
        outputs=[paper_evaluation_state, paper_results_out],
    )

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        return probe.connect_ex((host, port)) != 0


if __name__ == "__main__":
    if not _port_is_free(SERVER_HOST, SERVER_PORT):
        sys.exit(
            f"Cannot start: port {SERVER_PORT} on {SERVER_HOST} is already in use, "
            "probably by another running copy of this app. Stop that process "
            f"or change SERVER_PORT in {os.path.basename(__file__)}."
        )
    print(f"Starting server at http://{SERVER_HOST}:{SERVER_PORT}", flush=True)
    demo.launch(
        server_name=SERVER_HOST,
        server_port=SERVER_PORT,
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