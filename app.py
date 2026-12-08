import gradio as gr

from bayesian_dp import (
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_ZERO_REWARD_PROBABILITY,
    DP_MAX_ITERATIONS,
    DP_TOLERANCE,
)
from callbacks import (
    reset_agent,
    run_rollout,
    run_training,
    stop_training,
    switch_to_v2,
    update_flag_state,
)
from paper_evaluation import (
    PAPER_PHASE_STEPS,
    PAPER_RUN_COUNT,
    reset_paper_evaluation,
    run_paper_evaluation,
    stop_paper_evaluation,
)
from rendering import MOST_VISITED_FLAG_STATES
from training import DEFAULT_EPISODE_STEP_LIMIT, HYPOTHESIS_RESAMPLE_INTERVAL

with gr.Blocks(title="Strens Bayesian DP · Dearden Maze") as demo:
    gr.Markdown(
        "## Strens Bayesian DP · Dearden Maze\n"
        "Uses the 6×7 Dearden Maze environment from acguez/bamcp: 33 walkable locations, three flags, "
        "0.1 perpendicular-action slip, and reward equal to collected flags when entering the "
        "goal state, followed immediately by reset to start. Planning remains Strens-style Bayesian DP: "
        "sample an effect model (s, a, s′−s) over the selected integer-difference support, "
        "with a special goal-reset effect, and a reward model from "
        "the configured reward prior, then run value "
        "iteration over all 264 states. The app resamples its hypothesis every 24 steps and "
        "continues training until Pause. By default episodes have no artificial timeout "
        "(paper behavior); an optional timeout is available below. Charts refresh only when "
        "an episode completes. Unobserved rewards use the paper's hierarchical sigma/mean "
        "prior when the zero-reward probability is 0; when positive, rewards are zero with "
        "that probability and otherwise sampled from Normal(0, σ₀). DP value iteration is capped at "
        f"{DP_MAX_ITERATIONS} sweeps at tolerance {DP_TOLERANCE:g}; if it does not "
        "converge, the last iterate is used."
    )
    session_state = gr.State()
    paper_evaluation_state = gr.State()

    with gr.Tabs():
        with gr.Tab("Interactive training"):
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
                            "Checked: self and immediate neighbours; unchecked: any state in "
                            "the selected state space. The goal still resets to start."
                        ),
                    )
                    include_wall_states_checkbox = gr.Checkbox(
                        value=False,
                        label="Include wall cells as model states",
                        info=(
                            "Wall cells can be hypothesized as successors, but the simulator "
                            "still blocks movement into them."
                        ),
                    )
                    zero_reward_probability_slider = gr.Slider(
                        0.0,
                        1.0,
                        value=DEFAULT_ZERO_REWARD_PROBABILITY,
                        step=0.01,
                        label="Prior probability of zero reward",
                        info=(
                            "At 0%, unobserved rewards use the paper's two-stage prior. "
                            "Above 0%, they are exactly zero with this probability; otherwise "
                            "sample Normal(0, σ₀)."
                        ),
                    )
                    switch_to_v2_btn = gr.Button("Switch to V2")
                    reward_prior_std_input = gr.Number(
                        value=DEFAULT_REWARD_PRIOR_STD,
                        label="Reward prior scale σ₀",
                        info=(
                            "Must be greater than 0. Used as the hierarchy scale when the "
                            "zero-reward probability is 0; otherwise it is the normal "
                            "standard deviation."
                        ),
                    )
                    episode_timeout_slider = gr.Slider(
                        0,
                        200,
                        value=DEFAULT_EPISODE_STEP_LIMIT,
                        step=10,
                        label="Optional episode timeout (moves)",
                        info="0 disables the timeout and follows the paper.",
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
                    movement_heatmap_out = gr.Image(
                        label="Observed movement by action",
                        interactive=False,
                        type="numpy",
                    )
                    gr.Markdown("### Returns & Reward per 30 Steps")
                    learning_curve_out = gr.Image(
                        label="Returns & Reward per 30 Steps",
                        show_label=False,
                        type="numpy",
                    )

        with gr.Tab("Paper evaluation"):
            gr.Markdown(
                "## Strens paper-phase evaluation\n"
                "By default, run 16 independent Maze trials, each with eight 20,000-step "
                "phases. Progress is saved every 5,000 steps so evaluation can be paused "
                "and resumed. The results table updates at the end of every phase; paper "
                "reference values are available for phases 1, 2, and 8."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    paper_run_count_slider = gr.Slider(
                        1,
                        PAPER_RUN_COUNT,
                        value=PAPER_RUN_COUNT,
                        step=1,
                        label="Independent runs",
                        info="The paper used 16. Reduce this for a faster exploratory check.",
                    )
                    with gr.Row():
                        paper_evaluation_btn = gr.Button(
                            "Run paper phases",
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
        flag_state_dropdown,
        neighbors_only_checkbox,
        include_wall_states_checkbox,
        zero_reward_probability_slider,
        reward_prior_std_input,
        episode_timeout_slider,
    ]
    view_outputs = [
        session_state,
        combined_out,
        trajectory_out,
        status_out,
        learning_curve_out,
        movement_heatmap_out,
    ]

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
    switch_to_v2_btn.click(
        fn=switch_to_v2,
        inputs=[
            flag_state_dropdown,
            neighbors_only_checkbox,
            include_wall_states_checkbox,
            reward_prior_std_input,
            episode_timeout_slider,
            session_state,
        ],
        outputs=[gamma_slider, zero_reward_probability_slider] + view_outputs,
        cancels=[training_event],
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
    include_wall_states_checkbox.change(
        fn=update_flag_state,
        inputs=base_params + [session_state],
        outputs=view_outputs,
    )
    zero_reward_probability_slider.change(
        fn=update_flag_state,
        inputs=base_params + [session_state],
        outputs=view_outputs,
    )
    reward_prior_std_input.change(
        fn=update_flag_state,
        inputs=base_params + [session_state],
        outputs=view_outputs,
    )
    episode_timeout_slider.change(
        fn=update_flag_state,
        inputs=base_params + [session_state],
        outputs=view_outputs,
    )
    paper_eval_params = [
        gamma_slider,
        neighbors_only_checkbox,
        include_wall_states_checkbox,
        zero_reward_probability_slider,
        reward_prior_std_input,
        episode_timeout_slider,
        paper_run_count_slider,
    ]
    demo.load(
        fn=reset_paper_evaluation,
        inputs=paper_eval_params,
        outputs=[paper_evaluation_state, paper_results_out],
    )
    paper_evaluation_event = paper_evaluation_btn.click(
        fn=run_paper_evaluation,
        inputs=paper_eval_params + [paper_evaluation_state],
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
        fn=reset_paper_evaluation,
        inputs=paper_eval_params,
        outputs=[paper_evaluation_state, paper_results_out],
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