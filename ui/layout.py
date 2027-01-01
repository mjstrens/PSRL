from copy import deepcopy
from dataclasses import fields

import gradio as gr

from algorithms.bayesian_dp import (
    DEFAULT_REWARD_PRIOR_KAPPA,
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_TRANSITION_CONCENTRATION,
    DEFAULT_ZERO_REWARD_PROBABILITY,
)
from algorithms.pooled_mdp import PooledStrensBayesianDP
from algorithms.modelfree import (
    DEFAULT_EPSILON,
    DELAYED_Q_BATCH,
    DELAYED_Q_EPSILON,
    LEARNING_RATE_POWER,
    MODEL_FREE_AGENTS,
    RMAX_KNOWN_COUNT,
)
from algorithms.ucbvi import GREEDY_BONUS_SCALE
from environments.dearden_maze import DeardenMazeEnv
from environments.oceanswim import OceanSwimEnv
from evaluation.paper_evaluation import (
    BIG_MAZE_RUN_COUNT,
    DEFAULT_PAPER_MODELS,
    PAPER_PHASE_STEPS,
    PAPER_RUN_COUNT,
    reset_paper_evaluation,
    run_paper_evaluation,
    set_paper_cumulative,
    stop_paper_evaluation,
)
from planning.value_iteration import DP_MAX_ITERATIONS, DP_TOLERANCE
from training.session import (
    ALGORITHM_PSRL,
    ALGORITHM_UCBVI,
    AUTO_COUNT,
    BIG_MAZE_DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_BOSS_POSTERIOR_SAMPLES,
    DEFAULT_EPISODE_STEP_LIMIT,
    DEFAULT_OCEAN_SWIM_OPTIONS,
    DEFAULT_POSTERIOR_SAMPLES,
    DEFAULT_RESAMPLING_THRESHOLD,
    DEFAULT_RIVER_SWIM_OPTIONS,
    DEFAULT_TRAINING_PROPER_REWARD_PRIOR,
    DEFAULT_TRAINING_STOCHASTIC_REWARD,
    ENVIRONMENT_DEARDEN,
    ENVIRONMENT_OCEANSWIM,
    ENVIRONMENT_RIVERSWIM,
    HYPOTHESIS_RESAMPLE_INTERVAL,
    RESAMPLING_BOSS_ORIGINAL,
    RESAMPLING_COUNT_THRESHOLD,
    RESAMPLING_FIXED_INTERVAL,
    RIVERSWIM_EPISODE_STEPS,
    TASK_PRESETS,
    task_preset_for,
)
from ui.callbacks import (
    ALGORITHM_LABELS,
    checkpoint_slider_label,
    checkpoint_slider_visibility,
    enable_rollout_heatmaps,
    environment_default_gamma,
    jump_to_checkpoint,
    reset_agent,
    run_rollout,
    run_training,
    run_training_lite,
    select_big_maze,
    select_reward_prior,
    set_chart_interval,
    set_environment,
    set_expected_chart_visibility,
    set_movement_chart_visibility,
    set_reward_chart_visibility,
    set_trajectory_chart_visibility,
    stop_training,
    update_episode_timeout_default,
    update_flag_state,
)
from ui.state import FLAG_STATE_CHOICES, ChartSettings, ModelConfig, with_config
from ui.numeric import ClippedNumber, ClippedSlider, PortableImage
from ui.evaluation import available_paper_runs, default_lite_runs, lite_message, lite_run_limit
from ui.training_checkpoints import checkpoint_steps
from runtime.backend import is_lite
from visualization.rendering import MOST_VISITED_FLAG_STATES, REWARD_RATE_STEPS


def _river_swim_spec(settings: ChartSettings) -> dict | None:
    if settings.environment != ENVIRONMENT_RIVERSWIM:
        return None
    return dict(settings.river_swim)


def _ocean_swim_spec(settings: ChartSettings) -> dict | None:
    if settings.environment != ENVIRONMENT_OCEANSWIM:
        return None
    return dict(settings.ocean_swim)


def _paper_evaluation_callbacks(names):
    """Build paper-evaluation handlers that read the Gradio inputs by name.

    `names` lists the inputs in order; the run handler also takes the saved
    evaluation state as its last input.
    """
    def options(values):
        options = dict(zip(names, values, strict=True))
        models = list(options.pop("model_free"))
        for family in ("psrl", "boss", "ucbvi"):
            enabled = options.pop(f"{family}_enabled")
            selected = options.pop(f"{family}_models")
            if enabled:
                models.extend(selected)
        if options.pop("rmax_enabled"):
            models.append("rmax")
        settings = options.pop("chart_settings")
        return {
            **options, "models": models, "river_swim": _river_swim_spec(settings),
            "ocean_swim": _ocean_swim_spec(settings),
        }

    def reset(*values, preserve=False):
        selected = options(values)
        if not is_lite():
            return reset_paper_evaluation(**selected)
        available = available_paper_runs(selected)
        requested = selected["run_count"] if preserve else None
        limit = lite_run_limit(available, requested)
        evaluation, report = reset_paper_evaluation(**{
            **selected, "run_count": limit or 1,
            "models": selected["models"] or ("tabular",),
        })
        if not available:
            evaluation["lite_no_runs"] = lite_message(selected)
            report = evaluation["lite_no_runs"]
        return evaluation, report, gr.update(
            minimum=1 if available else 0, maximum=max(1, available), value=limit,
            interactive=available > 1,
        )

    def run(*values):
        *values, evaluation = values
        selected = options(values)
        if not is_lite():
            yield from run_paper_evaluation(evaluation=evaluation, **selected)
            return
        available = available_paper_runs(selected)
        if not available:
            evaluation, report, _ = reset(*values, preserve=True)
            yield evaluation, report
            return
        selected["run_count"] = lite_run_limit(available, selected["run_count"])
        evaluation, _ = reset_paper_evaluation(**selected)
        if evaluation["run_index"] < evaluation["run_count"]:
            evaluation["lite_no_runs"] = lite_message(selected)
            yield evaluation, evaluation["lite_no_runs"]
            return
        yield from run_paper_evaluation(evaluation=evaluation, **selected)

    return reset, run, lambda *values: reset(*values, preserve=True)


DEFAULT_ENVIRONMENT = ENVIRONMENT_OCEANSWIM
DEFAULT_RIVERSWIM = DEFAULT_ENVIRONMENT == ENVIRONMENT_RIVERSWIM
DEFAULT_DEARDEN = DEFAULT_ENVIRONMENT == ENVIRONMENT_DEARDEN
DEFAULT_TASK_PRESET = "oceanswim_big"
TRAINING_ENVIRONMENT_CHOICES = [
    (preset["label"], name) for name, preset in TASK_PRESETS.items()
    if not (is_lite() and preset.get("big_maze"))
] + [("Custom settings", "custom")]
LITE_DEFAULT_RUNS = default_lite_runs(DEFAULT_TASK_PRESET) if is_lite() else PAPER_RUN_COUNT
LITE_WARNING = "WARNING! Browser mode computation will be SLOW: consider downloading the repo."
CUSTOM_PRESET_NOTE = "Custom settings selected. Adjust the controls in Interactive training; current values are unchanged."
ALGORITHM_FAMILIES = {
    ALGORITHM_PSRL: (ALGORITHM_PSRL,),
    "non_bayesian": (ALGORITHM_UCBVI, "rmax"),
    "model_free": tuple(name for name in MODEL_FREE_AGENTS if name != "rmax"),
}
def _sync_task_preset(environment, big, river_size, p_right, reward_left, reward_right,
                      river_mode, any_successor, ocean_size, ocean_seed, reward_mean, neighbors,
                      stochastic, proper):
    if environment == ENVIRONMENT_RIVERSWIM and (
        p_right != DEFAULT_RIVER_SWIM_OPTIONS["p_right"]
        or reward_left != DEFAULT_RIVER_SWIM_OPTIONS["reward_left"]
        or reward_right != DEFAULT_RIVER_SWIM_OPTIONS["reward_right"]
        or river_mode != "Continuing" or not any_successor
    ):
        return "custom"
    if environment == ENVIRONMENT_OCEANSWIM and (
        ocean_seed != DEFAULT_OCEAN_SWIM_OPTIONS["mdp_seed"]
        or reward_mean != DEFAULT_OCEAN_SWIM_OPTIONS["reward_prior_mean"] or not neighbors
    ):
        return "custom"
    if environment == ENVIRONMENT_DEARDEN and not big and stochastic != proper:
        return "custom"
    return task_preset_for(environment, big, river_size, ocean_size, stochastic, proper)


def _select_task_preset(preset, settings, environment, river_size, p_right, reward_left, reward_right,
                        river_mode, any_successor, ocean_size, ocean_seed, reward_mean, big):
    if preset == "custom":
        return {environment_dropdown: gr.skip()}
    task = TASK_PRESETS[preset]
    if is_lite() and task.get("big_maze"):
        raise gr.Error("Big Maze is unavailable in Gradio Lite.")
    environment = task["environment"]
    big = task.get("big_maze", False)
    if "n_states" in task:
        river_size = task["n_states"]
    if "size" in task:
        ocean_size = task["size"]
    updates = dict(zip(environment_outputs, set_environment(
        settings, environment, river_size, p_right, reward_left, reward_right,
        river_mode, any_successor, ocean_size, ocean_seed, reward_mean,
    ), strict=True))
    updates.update({
        environment_dropdown: gr.update(value=environment),
        big_maze_checkbox: gr.update(
            value=big, visible=environment == ENVIRONMENT_DEARDEN and not is_lite(),
        ),
        river_n_states_slider: gr.update(value=river_size),
        ocean_size_slider: gr.update(value=ocean_size),
        gamma_slider: gr.update(value=environment_default_gamma(environment, big)),
        reward_prior_std_input: gr.update(value=(
            BIG_MAZE_DEFAULT_REWARD_PRIOR_STD if environment == ENVIRONMENT_DEARDEN and big
            else DEFAULT_REWARD_PRIOR_STD
        )),
    })
    if environment == ENVIRONMENT_DEARDEN:
        replication = task.get("replication", False)
        updates.update({
            stochastic_reward_checkbox: gr.update(value=not replication, visible=True),
            proper_reward_prior_input: gr.update(value=not replication),
        })
        if replication:
            updates[paper_cumulative_checkbox] = gr.update(value=False)
    return updates


def _select_algorithm_family(family: str):
    algorithms = ALGORITHM_FAMILIES[family]
    return gr.update(
        choices=[(ALGORITHM_LABELS[name], name) for name in algorithms],
        value=algorithms[0],
        visible=family != ALGORITHM_PSRL,
    )


def _algorithm_display_updates(algorithm: str, show_reward: bool, show_movement: bool):
    psrl = algorithm == ALGORITHM_PSRL
    model_free = algorithm in ALGORITHM_FAMILIES["model_free"]
    if model_free:
        value_title = "Learned Values & Greedy Policy"
        trajectory_title = "Recent Trajectories & Learned Values"
    elif algorithm == "rmax":
        value_title = "Optimistic Values & Greedy Policy"
        trajectory_title = "Recent Trajectories & Optimistic Values"
    else:
        value_title = "Expected Return Heatmap & Greedy Policy"
        trajectory_title = (
            "Recent Trajectories and Sampled Expected Returns"
            if psrl else "Recent Trajectories & Policy Values"
        )
    parameter_notes = {
        ALGORITHM_PSRL: "",
        ALGORITHM_UCBVI: (
            "Uses an empirical model with a Bernstein-Freedman exploration bonus. "
            "Choose the greedy limit above to reduce the bonus."
        ),
        "rmax": (
            f"State-action pairs become known after {RMAX_KNOWN_COUNT} observations. "
            "Unknown pairs retain optimistic values; planning uses the fixed-step interval."
        ),
        "qlearning": (
            f"Epsilon-greedy exploration: epsilon={DEFAULT_EPSILON:g}. "
            f"Learning rate: visits^(-{LEARNING_RATE_POWER:g})."
        ),
        "double_q": (
            f"Epsilon-greedy exploration: epsilon={DEFAULT_EPSILON:g}. "
            f"Two Q tables; learning rate: visits^(-{LEARNING_RATE_POWER:g})."
        ),
        "delayed_q": (
            f"Optimistic initial values; batch size={DELAYED_Q_BATCH}, "
            f"epsilon_1={DELAYED_Q_EPSILON:g}."
        ),
    }
    return (
        gr.update(value="🎲 Hypothesis" if psrl else "🎲 Policy rollout"),
        gr.update(value=f"### {value_title}"),
        gr.update(label=value_title),
        gr.update(value=f"### {trajectory_title}"),
        gr.update(label=trajectory_title),
        gr.update(visible=psrl),
        gr.update(visible=not model_free),
        gr.update(visible=psrl and show_reward),
        gr.update(visible=not model_free and show_movement),
        gr.update(label="Show learned value heatmap" if model_free else "Show expected return heatmap"),
        gr.update(value=parameter_notes[algorithm], visible=not psrl),
    )


def _learning_curve_title(big_maze: bool, settings: ChartSettings | None = None) -> str:
    if settings is not None and settings.environment == ENVIRONMENT_RIVERSWIM:
        steps = 8 + 2 * int(settings.river_swim.get("n_states", 20))
    elif settings is not None and settings.environment == ENVIRONMENT_OCEANSWIM:
        steps = 8 + 2 * int(settings.ocean_swim.get("size", DEFAULT_OCEAN_SWIM_OPTIONS["size"]))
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


def _select_posterior_method(method: str):
    if method not in ("Thompson", "BOSS"):
        raise ValueError(f"Unknown posterior-sampling method: {method}")
    boss = method == "BOSS"
    return (
        gr.update(value=AUTO_COUNT if boss else 1, visible=boss),
        gr.update(value=RESAMPLING_BOSS_ORIGINAL if boss else RESAMPLING_FIXED_INTERVAL),
        gr.update(
            value=AUTO_COUNT if boss else DEFAULT_RESAMPLING_THRESHOLD, visible=boss
        ),
    )


def _replicate_strens_settings(
    settings: ChartSettings,
    n_states: float,
    p_right: float,
    reward_left: float,
    reward_right: float,
    river_mode: str,
    any_successor: bool,
    ocean_size: float = DEFAULT_OCEAN_SWIM_OPTIONS["size"],
    ocean_seed: float = DEFAULT_OCEAN_SWIM_OPTIONS["mdp_seed"],
    ocean_reward_mean: float = DEFAULT_OCEAN_SWIM_OPTIONS["reward_prior_mean"],
):
    config = ModelConfig(
        gamma=environment_default_gamma(ENVIRONMENT_DEARDEN),
        posterior_model="tabular",
        flag_state=MOST_VISITED_FLAG_STATES,
        neighbors_only=True,
        include_wall_states=False,
        reward_prior_std=DEFAULT_REWARD_PRIOR_STD,
        zero_reward_probability=DEFAULT_ZERO_REWARD_PROBABILITY,
        episode_step_limit=DEFAULT_EPISODE_STEP_LIMIT,
        stochastic_reward=False,
    )
    updates = dict(zip(
        environment_outputs,
        set_environment(
            settings, ENVIRONMENT_DEARDEN, n_states, p_right,
            reward_left, reward_right, river_mode, any_successor,
            ocean_size, ocean_seed, ocean_reward_mean,
        ),
        strict=True,
    ))
    updates.update({
        model_controls[field.name]: gr.update(value=getattr(config, field.name))
        for field in fields(ModelConfig)
    })
    updates.update({
        environment_dropdown: ENVIRONMENT_DEARDEN,
        algorithm_family_dropdown: ALGORITHM_PSRL,
        algorithm_dropdown: _select_algorithm_family(ALGORITHM_PSRL),
        posterior_method_dropdown: gr.update(value="Thompson", visible=True),
        posterior_model_dropdown: gr.update(value="tabular", visible=True),
        big_maze_checkbox: gr.update(value=False, visible=not is_lite()),
        stochastic_reward_checkbox: gr.update(value=False, visible=True),
        neighbors_only_checkbox: gr.update(value=True, visible=True, interactive=True),
        include_wall_states_checkbox: gr.update(value=False, visible=True),
        flag_state_dropdown: gr.update(
            value=MOST_VISITED_FLAG_STATES, choices=FLAG_STATE_CHOICES, visible=True,
        ),
        episode_timeout_slider: gr.update(value=DEFAULT_EPISODE_STEP_LIMIT, visible=True),
        posterior_samples_input: gr.update(value=DEFAULT_POSTERIOR_SAMPLES, visible=False),
        resampling_strategy_dropdown: gr.update(value=RESAMPLING_FIXED_INTERVAL, visible=True),
        resampling_threshold_input: gr.update(value=DEFAULT_RESAMPLING_THRESHOLD, visible=False),
        tabular_concentration_input: gr.update(value=DEFAULT_TRANSITION_CONCENTRATION, visible=True),
        pooled_shared_concentration_input: gr.update(
            value=config.alpha_shared, visible=False,
        ),
        pooled_local_concentration_input: gr.update(
            value=config.alpha_specific, visible=False,
        ),
        reward_prior_std_input: gr.update(value=DEFAULT_REWARD_PRIOR_STD, visible=True),
        proper_reward_prior_input: gr.update(value=False, visible=True),
        reward_prior_kappa_input: gr.update(value=DEFAULT_REWARD_PRIOR_KAPPA, visible=False),
        episode_timeout_override_state: None,
        standard_reward_prior_std_state: None,
        paper_run_count_slider: LITE_DEFAULT_RUNS,
        standard_paper_run_count_state: None,
        paper_cumulative_checkbox: gr.update(value=False),
        paper_task_preset_dropdown: gr.update(value="dearden_replication"),
        play_btn: gr.update(visible=True),
        pause_btn: gr.update(visible=False),
    })
    return updates


def _reset_all_settings():
    return {control: deepcopy(default) for control, default in _reset_all_defaults.items()}


def _number_commit(control: ClippedNumber, event_name: str):
    return getattr(control, event_name)(
        fn=lambda value: value,
        inputs=[control],
        outputs=[control],
    )


def _posterior_controls_visibility(
    algorithm: str, method: str, resampling_strategy: str
):
    psrl = algorithm == ALGORITHM_PSRL
    return (
        gr.update(visible=psrl and method == "BOSS"),
        gr.update(visible=psrl),
        gr.update(visible=psrl and resampling_strategy != RESAMPLING_FIXED_INTERVAL),
        gr.update(visible=psrl),
    )


INFO_CSS = """
.lite-warning {
    border: 2px solid #b45309;
    border-left-width: 6px;
    border-radius: 0.5rem;
    background: #fff4d6;
    padding: 0.75rem 1rem;
}
.lite-warning, .lite-warning p, .lite-warning strong {
    color: #7c2d12;
}
.lite-warning p {
    margin: 0;
    font-weight: 700;
}
.training-progress textarea {
    min-height: 8rem;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    overflow-y: auto;
}
#checkpoint-slider .tab-like-container,
#checkpoint-slider [data-testid="number-input"],
#checkpoint-slider [data-testid="min-value"],
#checkpoint-slider [data-testid="max-value"] {
    display: none !important;
}
.evaluation-suboptions {
    padding-left: 1rem;
}
.evaluation-results th {
    font-family: system-ui, sans-serif;
    font-weight: 700;
}
.evaluation-results table strong {
    font-size: inherit;
    font-weight: 700;
}
.psrl-optimality-note > .label-wrap > span:first-child {
    font-style: italic;
}
.info-text {
    display: none !important;
}
.info-text:popover-open {
    display: block !important;
    position: fixed;
    margin: 0;
    width: min(28rem, calc(100vw - 2rem));
    max-height: calc(100vh - 2rem);
    overflow: auto;
    box-sizing: border-box;
    padding: 10px 14px;
    font-size: var(--text-md);
    color: var(--body-text-color);
    background: var(--background-fill-primary);
    border: 1px solid var(--border-color-primary);
    border-radius: var(--radius-md);
    box-shadow: var(--shadow-drop-lg);
    overflow-wrap: anywhere;
}
.info-toggle {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.4rem;
    height: 1.4rem;
    margin-left: 0.4rem;
    padding: 0;
    border: 1px solid var(--border-color-primary);
    border-radius: 50%;
    background: var(--background-fill-secondary);
    color: var(--body-text-color);
    font: bold 0.85rem Georgia, serif;
    cursor: pointer;
    vertical-align: middle;
}
.info-toggle:focus-visible {
    outline: 2px solid var(--color-accent);
    outline-offset: 2px;
}
[data-testid="block-info"]:has(> .info-toggle) {
    display: flex !important;
    width: 100%;
    align-items: center;
    justify-content: space-between;
}
.checkbox-container:has(> .info-toggle) {
    display: flex !important;
    width: 100%;
    align-items: center;
}
.checkbox-container:has(> .info-toggle) .label-text {
    flex: 1;
}
.info-toggle {
    margin-left: auto;
    flex: 0 0 1.4rem;
}
.info-placeholder {
    display: none !important;
}
"""

INFO_JS = """
() => {
    let nextId = 0;
    const installHelp = () => {
        document.querySelectorAll(".info-text:not([popover]), .block .container .md p:not([popover])").forEach(info => {
            info.classList.add("info-text");
            const block = info.closest(".block");
            const labelElement = block?.querySelector(
                '[data-testid="block-info"], .label-text, .container > span.has-info'
            );
            const label = labelElement?.textContent.trim() || "this setting";
            info.id = `setting-info-${nextId++}`;
            info.setAttribute("popover", "auto");
            const button = document.createElement("button");
            button.type = "button";
            button.className = "info-toggle";
            button.textContent = "i";
            button.setAttribute("aria-label", `Information: ${label}`);
            button.setAttribute("aria-controls", info.id);
            button.setAttribute("aria-expanded", "false");
            button.onclick = event => {
                // Some Gradio controls place their info inside the input label.
                event.preventDefault();
                event.stopPropagation();
                if (info.matches(":popover-open")) {
                    info.hidePopover();
                    return;
                }
                info.showPopover();
                const anchor = button.getBoundingClientRect();
                const width = info.offsetWidth;
                const height = info.offsetHeight;
                info.style.left = `${Math.max(16, Math.min(
                    anchor.left, innerWidth - width - 16
                ))}px`;
                info.style.top = `${Math.max(16, Math.min(
                    anchor.bottom + 6, innerHeight - height - 16
                ))}px`;
            };
            info.addEventListener("toggle", () => {
                button.setAttribute("aria-expanded", String(
                    info.matches(":popover-open")
                ));
            });
            const header = labelElement?.matches('[data-testid="block-info"], .container > span.has-info')
                ? labelElement : block?.querySelector(".checkbox-container");
            if (header) {
                header.append(button);
            } else {
                info.before(button);
            }
            if (info.parentElement?.matches(".md") && block) {
                info.parentElement.classList.add("info-placeholder");
                block.append(info);
            }
        });
    };
    installHelp();
    new MutationObserver(installHelp).observe(
        document.querySelector(".gradio-container"),
        {childList: true, subtree: true}
    );
    const closeHelp = () => {
        document.querySelectorAll(".info-text:popover-open").forEach(
            info => info.hidePopover()
        );
    };
    document.addEventListener("keydown", event => {
        if (event.key === "Escape" &&
            document.querySelector(".info-text:popover-open")) {
            event.preventDefault();
            event.stopPropagation();
            closeHelp();
        }
    }, true);
    window.addEventListener("resize", closeHelp);
    document.addEventListener("keyup", event => {
        if (event.target.matches?.('#checkpoint-slider input[type="range"]') &&
            ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"].includes(event.key)) {
            event.target.dispatchEvent(new PointerEvent("pointerup", {bubbles: true}));
        }
    });
}
"""

with gr.Blocks(
    title="PSRL",
    **({"css": INFO_CSS, "js": INFO_JS} if is_lite() else {}),
) as demo:
    gr.Markdown(
        "## Explorations in Posterior Sampling for Reinforcement Learning\n"
        "Compare posterior-sampling agents with other RL methods on the Dearden Maze, RiverSwim and OceanSwim."
    )
    session_state = gr.State()
    chart_settings_state = gr.State(ChartSettings(
        environment=DEFAULT_ENVIRONMENT,
        river_swim=DEFAULT_RIVER_SWIM_OPTIONS,
        ocean_swim=DEFAULT_OCEAN_SWIM_OPTIONS,
    ))
    paper_evaluation_state = gr.State()
    episode_timeout_override_state = gr.State(None)
    standard_reward_prior_std_state = gr.State()
    standard_paper_run_count_state = gr.State()

    with gr.Tabs():
        with gr.Tab("Interactive training"):
            training_lite_warning = gr.Markdown(
                f"**{LITE_WARNING}**", visible=is_lite(), elem_classes=["lite-warning"],
            )
            with gr.Accordion(
                "Why is Posterior Sampling Better than Optimism for Reinforcement Learning?",
                open=False,
                elem_classes=["psrl-optimality-note"],
            ):
                gr.Markdown(
                    r"""**Posterior Sampling for Reinforcement Learning (PSRL)** explores by sampling a single MDP
from its posterior per episode. For finite-horizon tabular problems, Osband, Russo,
and Van Roy (*NeurIPS*, 2013) established a Bayesian regret bound of
$\tilde{O}(HS\sqrt{AT})$, subsequently tightened by Osband and Van Roy (*ICML*, 2017)
to $\tilde{O}(H\sqrt{SAT})$, matching existing minimax regret lower-bound dependence
on states $S$, actions $A$, and total timesteps $T$, with episode horizon $H$.
These results show that statistically efficient exploration does not require
explicitly optimistic model-merging: unlike **BOSS** (Asmuth et al., *UAI*, 2009),
PSRL plans using one sampled model rather than an action space expanded across
$K$ samples.""",
                    latex_delimiters=[{"left": "$", "right": "$", "display": False}],
                )

            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Row():
                        rewind_btn = gr.Button("⏮ Reset")
                        # one Train/Pause control: only the button matching the current state is shown
                        play_btn = gr.Button("▶ Train", variant="primary")
                        pause_btn = gr.Button("⏸ Pause", variant="stop", visible=False)
                        rollout_btn = gr.Button("🎲 Hypothesis")
                    with gr.Row():
                        checkpoint_step = ClippedSlider(
                            minimum=0, maximum=len(checkpoint_steps()) - 1, step=1, value=0,
                            label="Jump to checkpoint",
                            info="Big OceanSwim: available for all default algorithm choices. Release to jump.",
                            elem_id="checkpoint-slider", visible=False,
                        )
                    checkpoint_step_label = gr.Markdown("Checkpoint: **0 steps**", visible=False)
                    if is_lite():
                        status_out = gr.Textbox(
                            label="Training progress", value="Ready. Press Train to start.",
                            interactive=False, lines=5, max_lines=10, elem_classes=["training-progress"],
                        )
                    environment_dropdown = gr.Dropdown(
                        choices=[
                            ("Dearden Maze", ENVIRONMENT_DEARDEN),
                            ("RiverSwim", ENVIRONMENT_RIVERSWIM),
                            ("OceanSwim", ENVIRONMENT_OCEANSWIM),
                        ],
                        value=DEFAULT_ENVIRONMENT,
                        label="Environment family",
                        visible=False,
                    )
                    training_environment_dropdown = gr.Dropdown(
                        choices=TRAINING_ENVIRONMENT_CHOICES,
                        value=DEFAULT_TASK_PRESET,
                        label="Environment",
                        info="Choose a named variant, or adjust its individual parameters below.",
                    )
                    algorithm_family_dropdown = gr.Dropdown(
                        choices=[
                            ("PSRL", ALGORITHM_PSRL),
                            ("Non-Bayesian model-based", "non_bayesian"),
                            ("Model-free", "model_free"),
                        ],
                        value=ALGORITHM_PSRL,
                        label="Algorithm family",
                        info=(
                            "PSRL samples models from a Bayesian posterior. Non-Bayesian "
                            "model-based methods use empirical models and optimistic planning. "
                            "Model-free methods learn action values directly. Changing the "
                            "algorithm starts a fresh session."
                        ),
                    )
                    algorithm_dropdown = gr.Dropdown(
                        choices=[("PSRL", ALGORITHM_PSRL)],
                        value=ALGORITHM_PSRL,
                        label="Method",
                        visible=False,
                    )
                    posterior_model_dropdown = gr.Dropdown(
                        choices=[
                            ("Tabular", "tabular"),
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
                    posterior_method_dropdown = gr.Dropdown(
                        choices=[
                            ("Thompson (Strens 2000)", "Thompson"),
                            ("BOSS (Asmuth & Littman, 2000)", "BOSS"),
                        ],
                        value="Thompson",
                        label="Posterior-sampling method",
                        info=(
                            "Thompson uses one posterior sample and defaults to fixed-interval "
                            "resampling. BOSS defaults to five samples and BOSS "
                            "resampling as published (pairs frozen once known). Override "
                            "resampling in Algorithm parameters."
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
                    with gr.Accordion("Environment parameters", open=False) as environment_accordion:
                        with gr.Column(visible=DEFAULT_ENVIRONMENT == ENVIRONMENT_RIVERSWIM) as river_swim_group:
                            river_mode_radio = gr.Radio(
                                ["Continuing", "Episodic"],
                                value="Episodic" if DEFAULT_RIVER_SWIM_OPTIONS["episodic"] else "Continuing",
                                label="Task type",
                                info=(
                                    "Continuing: never resets (returns reported per "
                                    f"{RIVERSWIM_EPISODE_STEPS}-step block). Episodic: the state resets "
                                    "to the start after the episode timeout."
                                ),
                            )
                            river_any_successor_checkbox = gr.Checkbox(
                                value=not DEFAULT_RIVER_SWIM_OPTIONS["neighbors_only"],
                                label="Successors can be any state",
                                info=(
                                    "Checked: the agent allows a transition from any state to any "
                                    "state; unchecked: only itself and its immediate neighbours. "
                                    "Changing this starts a fresh session."
                                ),
                            )
                            river_n_states_slider = ClippedSlider(
                                2, 30, value=DEFAULT_RIVER_SWIM_OPTIONS["n_states"], step=1,
                                label="RiverSwim states",
                                info="More states make the large right-bank reward harder to find.",
                            )
                            river_p_right_input = ClippedNumber(
                                minimum=0.05, maximum=0.95,
                                value=DEFAULT_RIVER_SWIM_OPTIONS["p_right"], step=0.05,
                                label="P(swim right succeeds)",
                                info=(
                                    "Swimming right moves forward from interior states with this probability (paper: 0.35), "
                                    "is swept back with 0.05, and otherwise stays. Lower is harder."
                                ),
                            )
                            with gr.Row():
                                river_reward_left_input = ClippedNumber(
                                    value=DEFAULT_RIVER_SWIM_OPTIONS["reward_left"],
                                    label="Left-bank reward", min_width=0,
                                    info="Small, easy reward: paid for swimming left in the first state (paper: 5/1000).",
                                )
                                river_reward_right_input = ClippedNumber(
                                    value=DEFAULT_RIVER_SWIM_OPTIONS["reward_right"],
                                    label="Right-bank reward", min_width=0,
                                    info="Large, hard-to-reach reward: paid when staying in the last state after swimming right (probability 0.6).",
                                )
                        with gr.Column(visible=DEFAULT_ENVIRONMENT == ENVIRONMENT_OCEANSWIM) as ocean_swim_group:
                            ocean_size_slider = ClippedSlider(
                                OceanSwimEnv.MIN_SIZE, OceanSwimEnv.MAX_SIZE,
                                value=DEFAULT_OCEAN_SWIM_OPTIONS["size"], step=1,
                                label="OceanSwim grid side",
                                info=(
                                    f"Choose {OceanSwimEnv.MIN_SIZE}×{OceanSwimEnv.MIN_SIZE} through "
                                    f"{OceanSwimEnv.MAX_SIZE}×{OceanSwimEnv.MAX_SIZE} states, "
                                    "with four actions (up, down, left, right)."
                                ),
                            )
                            ocean_seed_input = ClippedNumber(
                                value=DEFAULT_OCEAN_SWIM_OPTIONS["mdp_seed"],
                                minimum=0, precision=0, interactive=True,
                                label="OceanSwim MDP seed",
                                info="Defaults to 42 across methods and runs; change it to draw another reproducible MDP.",
                            )
                            ocean_reward_mean_input = ClippedNumber(
                                value=DEFAULT_OCEAN_SWIM_OPTIONS["reward_prior_mean"],
                                label="OceanSwim reward prior mean",
                                info="State-action reward means are drawn from this prior mean and the reward prior settings below.",
                            )
                            gr.Markdown(
                                "Transitions are independently drawn from a Dirichlet prior over allowed successors "
                                "(the tabular concentration below); rewards are stochastic, with means and noise drawn "
                                "from the reward prior below. Tabular PSRL uses the same transition and reward priors. "
                                "Actions are labels, not movement biases. No flags, walls or goal."
                            )
                        big_maze_checkbox = gr.Checkbox(
                            value=False,
                            visible=DEFAULT_DEARDEN and not is_lite(),
                            interactive=not is_lite(),
                            label="Big Maze (18×21)",
                            info=(
                                "Split each original cell into 3×3 cells. Requires "
                                "immediate-neighbour successors; changing this starts a fresh session. "
                                "Switching back sets the standard-maze discount default "
                                "and restores the reward prior scale."
                            ),
                        )
                        stochastic_reward_checkbox = gr.Checkbox(
                            value=DEFAULT_TRAINING_STOCHASTIC_REWARD,
                            visible=DEFAULT_DEARDEN,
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
                                "The maze goal still resets to start; OceanSwim has no walls or reset goal."
                            ),
                        )
                        include_wall_states_checkbox = gr.Checkbox(
                            value=False,
                            visible=DEFAULT_DEARDEN,
                            label="Include wall cells as model states",
                            info=(
                                "Wall cells can be hypothesized as successors, but the simulator "
                                "still blocks movement into them."
                            ),
                        )
                        episode_timeout_slider = ClippedSlider(
                            0,
                            200,
                            value=DEFAULT_EPISODE_STEP_LIMIT,
                            visible=not DEFAULT_RIVERSWIM,
                            step=1,
                            label="Optional episode timeout (moves)",
                            info="0 disables the timeout; continuing OceanSwim reports in 8 + 2 × grid side steps.",
                        )
                    with gr.Accordion("Algorithm parameters", open=False) as algorithm_accordion:
                        gamma_slider = ClippedSlider(
                            0.8,
                            0.999,
                            value=environment_default_gamma(DEFAULT_ENVIRONMENT),
                            step=0.005,
                            label="Discount factor γ",
                            info=(
                                "Selecting an environment sets its default: 0.99 for Dearden Maze "
                                "and RiverSwim, 0.995 for Big Maze. You can override it; evaluation "
                                "uses the same value."
                            ),
                        )
                        algorithm_parameter_notes = gr.Markdown(visible=False)
                        posterior_samples_input = ClippedNumber(
                            value=DEFAULT_POSTERIOR_SAMPLES,
                            minimum=AUTO_COUNT,
                            maximum=500,
                            step=1,
                            precision=0,
                            label="Posterior MDP samples K",
                            info=(
                                "For K > 1, planning maximizes over all sampled action versions. "
                                "0 = automatic: 2 + states + actions for Count + Freeze (BOSS), "
                                f"{DEFAULT_BOSS_POSTERIOR_SAMPLES} for other strategies."
                            ),
                            visible=False,
                        )
                        resampling_strategy_dropdown = gr.Dropdown(
                            choices=[
                                ("Fixed Interval", RESAMPLING_FIXED_INTERVAL),
                                ("Count + Freeze (BOSS)", RESAMPLING_BOSS_ORIGINAL),
                                ("Count Trigger", RESAMPLING_COUNT_THRESHOLD),
                            ],
                            value=RESAMPLING_FIXED_INTERVAL,
                            label="Resampling strategy",
                            info=(
                                "Fixed Interval resamples every fixed number of steps. Count + Freeze "
                                "(BOSS, Asmuth et al., 2009) freezes a state-action pair's posterior "
                                "once it has B observations and redraws the K models only when a pair "
                                "becomes known; it keeps no asymptotic zero-regret guarantee because "
                                "learning stops. Count Trigger keeps learning and resamples once any "
                                "pair gains B observations since the last draw. Thompson defaults to "
                                "Fixed Interval, BOSS to Count + Freeze."
                            ),
                        )
                        resampling_threshold_input = ClippedNumber(
                            value=DEFAULT_RESAMPLING_THRESHOLD,
                            minimum=AUTO_COUNT,
                            maximum=1000,
                            step=1,
                            precision=0,
                            label="Count threshold B",
                            info=(
                                "0 = automatic: 2 + states + actions for Count + Freeze (BOSS), "
                                f"{DEFAULT_RESAMPLING_THRESHOLD} for Count Trigger."
                            ),
                            visible=False,
                        )
                        tabular_concentration_input = ClippedNumber(
                            value=DEFAULT_TRANSITION_CONCENTRATION,
                            label="Tabular transition concentration α",
                            info="Positive pseudo-count per active effect; also the OceanSwim Dirichlet concentration per successor.",
                        )
                        pooled_shared_concentration_input = ClippedNumber(
                            value=PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
                            label="Pooled shared concentration α",
                            info="Positive pseudo-count for each modal shared effect.",
                            visible=False,
                        )
                        pooled_local_concentration_input = ClippedNumber(
                            value=PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
                            label="Pooled local concentration α",
                            info="Positive pseudo-count per active exception effect.",
                            visible=False,
                        )
                        reward_prior_std_input = ClippedNumber(
                            value=DEFAULT_REWARD_PRIOR_STD,
                            label="Reward prior scale σ₀",
                            info=(
                                "Positive scale for reward noise. In proper-prior mode, the "
                                "conditional prior standard deviation of the mean is σ/√κ₀. "
                                "Selecting Big Maze sets σ₀ to 0.005; you can adjust it. "
                                "OceanSwim uses this as its reward-prior scale."
                            ),
                        )
                        proper_reward_prior_input = gr.Checkbox(
                            value=DEFAULT_TRAINING_PROPER_REWARD_PRIOR,
                            label="Use proper reward prior",
                            info=(
                                "Use a coherent Normal-Gamma prior and posterior for each "
                                "state-action reward. Enabling sets κ₀ to 0.01 and σ₀ "
                                "to 0.01 (0.005 for Big Maze), and starts a fresh session."
                            ),
                        )
                        reward_prior_kappa_input = ClippedNumber(
                            value=DEFAULT_REWARD_PRIOR_KAPPA,
                            label="Reward prior mean weight κ₀",
                            info=(
                                "Positive effective prior observation count in proper-prior "
                                "mode. Smaller values make observations dominate more quickly."
                            ),
                            visible=True,
                        )
                        zero_reward_probability_input = ClippedSlider(
                            minimum=0.0,
                            maximum=1.0,
                            step=0.01,
                            value=DEFAULT_ZERO_REWARD_PROBABILITY,
                            label="Prior probability of zero reward",
                            info="Disabled for now; fixed at zero.",
                            interactive=False,
                            visible=False,
                        )
                    with gr.Accordion("Diagnostics", open=False) as diagnostics_accordion:
                        flag_state_dropdown = gr.Dropdown(
                            choices=FLAG_STATE_CHOICES,
                            value=MOST_VISITED_FLAG_STATES,
                            visible=DEFAULT_DEARDEN,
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
                                "Off by default, including for the pooled model. "
                                "Pooled mode also shows mean local transitions and counts for "
                                "sampled exception state-actions in the latest hypothesis, plus "
                                "maps of observed sampled exceptions by location and action."
                            ),
                        )
                        show_expected_return_checkbox = gr.Checkbox(
                            value=False, label="Show expected return heatmap",
                        )
                        show_trajectory_checkbox = gr.Checkbox(
                            value=False, label="Show recent trajectories heatmap",
                        )
                        chart_interval_input = ClippedNumber(
                            value=10,
                            minimum=1,
                            precision=0,
                            visible=False,
                            label="Update charts every N steps" if is_lite() else "Update charts every N episodes",
                            info=(
                                "Training progress updates every 5 steps; charts refresh at this step interval."
                                if is_lite() else "The performance chart and status update every episode."
                            ),
                        )
                    reset_all_btn = gr.Button("Reset All")
                    replicate_strens_btn = gr.Button("Replicate (Strens, 2000) settings")

                with gr.Column(scale=3):
                    initial_title = _learning_curve_title(False, chart_settings_state.value)
                    learning_curve_title = gr.Markdown(f"### {initial_title}")
                    learning_curve_out = PortableImage(
                        label=initial_title,
                        show_label=False,
                        type="numpy",
                    )
                    with gr.Column(visible=False) as expected_return_column:
                        expected_return_title = gr.Markdown("### Expected Return Heatmap & Greedy Policy")
                        combined_out = PortableImage(
                            label="Expected Return Heatmap & Greedy Policy",
                            show_label=False,
                            type="numpy",
                        )
                    with gr.Column(visible=False) as trajectory_column:
                        trajectory_title = gr.Markdown("### Recent Trajectories and Sampled Expected Returns")
                        trajectory_out = PortableImage(
                            label="Recent Trajectories and Sampled Expected Returns",
                            show_label=False,
                            type="numpy",
                        )
                    reward_distribution_out = PortableImage(
                        label="Sampled reward distribution",
                        type="numpy",
                        interactive=False,
                        visible=True,
                    )
                    movement_heatmap_out = PortableImage(
                        label="Action transition heatmaps",
                        interactive=False,
                        type="numpy",
                        visible=False,
                    )
                    if not is_lite():
                        with gr.Accordion("Status & Metrics", open=False):
                            status_out = gr.Textbox(show_label=False, interactive=False)

            with gr.Accordion("About", open=False):
                gr.Markdown(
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
                    "each episode; other charts refresh at the selected interval. Heatmap values show three significant "
                    "figures when space permits; counts remain exact. Rewards use a state-action model with unknown "
                    "mean and precision; an optional proper Normal-Gamma prior is available. "
                    "OceanSwim is a continuing square grid with no flags or goal: each state-action transition is drawn "
                    "from a Dirichlet prior and stochastic state-action rewards from a Normal-Gamma prior. The MDP seed fixes "
                    "the draw across methods and evaluation runs (default seed 42); a positive timeout optionally resets to the start. "
                    "DP value iteration is capped at "
                    f"{DP_MAX_ITERATIONS} sweeps at tolerance {DP_TOLERANCE:g}; if it does not "
                    "converge, the last iterate is used."
                )

        # keep at most one configuration accordion open at a time
        configuration_accordions = (
            environment_accordion, algorithm_accordion, diagnostics_accordion,
        )
        for opened in configuration_accordions:
            others = [a for a in configuration_accordions if a is not opened]
            opened.expand(
                lambda count=len(others): [gr.Accordion(open=False)] * count,
                outputs=others,
                show_progress="hidden",
            )

        with gr.Tab("Evaluation"):
            evaluation_lite_warning = gr.Markdown(
                f"**{LITE_WARNING}**", visible=is_lite(), elem_classes=["lite-warning"],
            )
            gr.Markdown(
                "## Multiple Comparison Runs\n"
                "By default, run 16 independent paired standard-maze trials (4 for Big Maze) for the selected models "
                "(PSRL, BOSS, UCBVI, R-Max, and/or Q-learning variants), each with "
                f"eight {PAPER_PHASE_STEPS:,}-step phases "
                f"({PAPER_PHASE_STEPS * DeardenMazeEnv.BIG_MAZE_SCALE:,} steps for Big Maze). "
                "RiverSwim and OceanSwim phases are 1,250 steps. "
                "Progress is saved every 5,000 steps so evaluation can be paused "
                "and resumed. The results table updates at the end of every phase. "
                "Completed phases for default settings are cached locally and restored instantly; "
                "custom settings are not cached. In Gradio Lite, only precomputed runs are available; "
                "the repetition limit follows the selected methods, and Big Maze is unavailable. "
                "New evaluation runs are disabled; interactive training remains available for other environments. "
                "CPU times for precomputed results come from the machine that generated them. "
                "PSRL and BOSS use their default "
                "sampling settings. Each checked suboption runs "
                "independently and gets its own results column; unchecked parent methods are excluded."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    paper_task_preset_dropdown = gr.Dropdown(
                        choices=[
                            (preset["label"], name) for name, preset in TASK_PRESETS.items()
                            if not (is_lite() and preset.get("big_maze"))
                        ] + [("Custom settings", "custom")],
                        value=DEFAULT_TASK_PRESET,
                        label="Task preset",
                        info="Named presets are precomputed. Custom settings keeps the current controls; edit them in Interactive training.",
                    )
                    paper_run_count_slider = ClippedSlider(
                        0 if is_lite() else 1,
                        PAPER_RUN_COUNT,
                        value=LITE_DEFAULT_RUNS,
                        step=1,
                        label="Independent runs",
                        interactive=not is_lite() or LITE_DEFAULT_RUNS > 1,
                        info=(
                            "Defaults to all precomputed runs for the selected methods; cannot be increased in Lite."
                            if is_lite() else "The paper used 16 standard-maze runs; Big Maze defaults to 4."
                        ),
                    )
                    paper_cumulative_checkbox = gr.Checkbox(
                        value=True,
                        label="Show cumulative reward",
                        info="Off: reward per phase. On: total reward from phase 1 to the end of each phase, within each run.",
                    )
                    gr.Markdown("### Model-based methods")
                    paper_psrl_checkbox = gr.Checkbox(value=True, label="PSRL (Thompson)")
                    with gr.Column(elem_classes=["evaluation-suboptions"]) as paper_psrl_options:
                        paper_psrl_models_group = gr.CheckboxGroup(
                            choices=[("Tabular", "tabular"), ("Pooled", "pooled")],
                            value=["tabular"],
                            label="PSRL posterior models",
                            show_label=False,
                        )
                    paper_boss_checkbox = gr.Checkbox(value=True, label="BOSS")
                    with gr.Column(elem_classes=["evaluation-suboptions"]) as paper_boss_options:
                        paper_boss_models_group = gr.CheckboxGroup(
                            choices=[("Tabular", "boss_tabular"), ("Pooled", "boss_pooled")],
                            value=["boss_tabular"],
                            label="BOSS posterior models",
                            show_label=False,
                        )
                    paper_ucbvi_checkbox = gr.Checkbox(value=False, label="UCBVI")
                    paper_ucbvi_models_group = gr.CheckboxGroup(
                        choices=[
                            ("Theory: bonus=1", "ucbvi_theory"),
                            ("Greedy limit: bonus = 1e-6", "ucbvi_greedy"),
                        ],
                        value=["ucbvi_theory", "ucbvi_greedy"],
                        visible=False,
                        label="UCBVI variants",
                        show_label=False,
                        elem_classes=["evaluation-suboptions"],
                    )
                    paper_rmax_checkbox = gr.Checkbox(value=True, label="R-Max")
                    gr.Markdown("### Model-free methods")
                    paper_model_free_group = gr.CheckboxGroup(
                        choices=[
                            ("Q-learning", "qlearning"),
                            ("Delayed Q-learning", "delayed_q"),
                            ("Double Q-learning", "double_q"),
                        ],
                        value=["double_q"],
                        label="Model-free methods",
                        show_label=False,
                    )
                    with gr.Row():
                        paper_evaluation_btn = gr.Button("▶", variant="primary", min_width=60)
                        pause_paper_evaluation_btn = gr.Button(
                            "⏸", variant="stop", visible=False, min_width=60,
                        )
                        reset_paper_evaluation_btn = gr.Button("⏮", min_width=60)
                with gr.Column(scale=2):
                    paper_results_out = gr.Markdown(elem_classes=["evaluation-results"])

    model_controls = {
        "gamma": gamma_slider,
        "posterior_model": posterior_model_dropdown,
        "flag_state": flag_state_dropdown,
        "neighbors_only": neighbors_only_checkbox,
        "include_wall_states": include_wall_states_checkbox,
        "reward_prior_std": reward_prior_std_input,
        "zero_reward_probability": zero_reward_probability_input,
        "episode_step_limit": episode_timeout_slider,
        "transition_concentration": tabular_concentration_input,
        "alpha_shared": pooled_shared_concentration_input,
        "alpha_specific": pooled_local_concentration_input,
        "proper_reward_prior": proper_reward_prior_input,
        "reward_prior_kappa": reward_prior_kappa_input,
        "big_maze": big_maze_checkbox,
        "algorithm": algorithm_dropdown,
        "ucbvi_bonus_scale": ucbvi_bonus_scale_input,
        "stochastic_reward": stochastic_reward_checkbox,
        "posterior_samples": posterior_samples_input,
        "resampling_strategy": resampling_strategy_dropdown,
        "resampling_threshold": resampling_threshold_input,
    }
    model_inputs = [model_controls[field.name] for field in fields(ModelConfig)]
    session_inputs = model_inputs + [session_state, chart_settings_state]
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

    demo.load(
        fn=with_config(reset_agent),
        inputs=model_inputs + [chart_settings_state],
        outputs=view_outputs,
    )
    checkpoint_visibility = with_config(checkpoint_slider_visibility)
    checkpoint_visibility_inputs = model_inputs + [chart_settings_state]
    demo.load(
        fn=checkpoint_visibility, inputs=checkpoint_visibility_inputs, outputs=[checkpoint_step, checkpoint_step_label],
    )
    rewind_btn.click(
        fn=with_config(reset_agent),
        inputs=model_inputs + [chart_settings_state],
        outputs=view_outputs,
    ).then(
        fn=checkpoint_visibility, inputs=checkpoint_visibility_inputs, outputs=[checkpoint_step, checkpoint_step_label],
    )
    show_pause = lambda: (gr.Button(visible=False), gr.Button(visible=True))
    show_train = lambda: (gr.Button(visible=True), gr.Button(visible=False))
    training_event = play_btn.click(
        fn=show_pause,
        outputs=[play_btn, pause_btn],
        queue=False,
    ).then(
        fn=with_config(run_training_lite if is_lite() else run_training),
        inputs=session_inputs,
        outputs=view_outputs,
        concurrency_limit=1,
    )
    training_event.then(fn=show_train, outputs=[play_btn, pause_btn], queue=False)
    pause_btn.click(
        fn=stop_training,
        inputs=[session_state, chart_settings_state],
        outputs=view_outputs,
        cancels=[training_event],
    ).then(fn=show_train, outputs=[play_btn, pause_btn], queue=False)
    rollout_event = rollout_btn.click(
        fn=enable_rollout_heatmaps, inputs=[chart_settings_state],
        outputs=[show_expected_return_checkbox, show_trajectory_checkbox,
                 expected_return_column, trajectory_column],
        queue=False,
    ).then(
        fn=with_config(run_rollout),
        inputs=session_inputs,
        outputs=view_outputs,
    )
    checkpoint_step.release(
        fn=with_config(jump_to_checkpoint),
        inputs=session_inputs + [checkpoint_step],
        outputs=view_outputs,
        cancels=[training_event, rollout_event],
    ).then(fn=show_train, outputs=[play_btn, pause_btn], queue=False)
    checkpoint_step.input(
        fn=checkpoint_slider_label, inputs=[checkpoint_step], outputs=[checkpoint_step_label],
    )
    for control in model_inputs:
        if control is flag_state_dropdown:
            continue
        if isinstance(control, gr.Number):
            for event_name in ("blur", "submit"):
                getattr(control, event_name)(
                    fn=checkpoint_visibility, inputs=checkpoint_visibility_inputs, outputs=[checkpoint_step, checkpoint_step_label],
                )
        else:
            control.change(
                fn=checkpoint_visibility, inputs=checkpoint_visibility_inputs, outputs=[checkpoint_step, checkpoint_step_label],
            )
    episode_timeout_slider.input(
    fn=lambda timeout: int(timeout),
    inputs=[episode_timeout_slider],
    outputs=[episode_timeout_override_state],
    queue=False,
    )
    update_view = with_config(update_flag_state)
    flag_state_dropdown.change(
        fn=update_view,
        inputs=session_inputs,
        outputs=view_outputs,
    )
    posterior_model_dropdown.change(
        fn=update_view,
        inputs=session_inputs,
        outputs=view_outputs,
    )
    algorithm_family_dropdown.input(
        fn=_select_algorithm_family,
        inputs=[algorithm_family_dropdown],
        outputs=[algorithm_dropdown],
    )
    algorithm_dropdown.change(
        fn=update_view,
        inputs=session_inputs,
        outputs=view_outputs,
    )
    algorithm_dropdown.change(
        fn=_algorithm_display_updates,
        inputs=[
            algorithm_dropdown, show_reward_distribution_checkbox,
            show_movement_heatmap_checkbox,
        ],
        outputs=[
            rollout_btn,
            expected_return_title,
            combined_out,
            trajectory_title,
            trajectory_out,
            show_reward_distribution_checkbox,
            show_movement_heatmap_checkbox,
            reward_distribution_out,
            movement_heatmap_out,
            show_expected_return_checkbox,
            algorithm_parameter_notes,
        ],
    )
    ucbvi_bonus_scale_input.change(
        fn=update_view,
        inputs=session_inputs,
        outputs=view_outputs,
    )
    stochastic_reward_checkbox.input(
        fn=update_view,
        inputs=session_inputs,
        outputs=view_outputs,
    )
    algorithm_dropdown.change(
        fn=lambda algorithm, model, proper: (
            gr.update(visible=algorithm == ALGORITHM_UCBVI),
            *(gr.update(visible=algorithm == ALGORITHM_PSRL) for _ in range(4)),
            gr.update(visible=algorithm == ALGORITHM_PSRL and model == "pooled"),
            gr.update(visible=algorithm == ALGORITHM_PSRL and model == "pooled"),
            gr.update(visible=algorithm == ALGORITHM_PSRL and bool(proper)),
            gr.skip(),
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
    posterior_method_dropdown.input(
        fn=_select_posterior_method,
        inputs=[posterior_method_dropdown],
        outputs=[
            posterior_samples_input,
            resampling_strategy_dropdown,
            resampling_threshold_input,
        ],
    ).then(
        fn=update_view,
        inputs=session_inputs,
        outputs=view_outputs,
    ).then(
        fn=checkpoint_visibility, inputs=checkpoint_visibility_inputs, outputs=[checkpoint_step, checkpoint_step_label],
    )
    for control in (algorithm_dropdown, resampling_strategy_dropdown):
        control.change(
            fn=_posterior_controls_visibility,
            inputs=[
                algorithm_dropdown, posterior_method_dropdown,
                resampling_strategy_dropdown,
            ],
            outputs=[
                posterior_samples_input,
                resampling_strategy_dropdown,
                resampling_threshold_input,
                posterior_method_dropdown,
            ],
        )
    for sampling_control in (
        posterior_samples_input,
        resampling_strategy_dropdown,
        resampling_threshold_input,
    ):
        if isinstance(sampling_control, ClippedNumber):
            for event_name in ("blur", "submit"):
                _number_commit(sampling_control, event_name).then(
                    fn=update_view, inputs=session_inputs, outputs=view_outputs,
                )
        else:
            sampling_control.change(
                fn=update_view, inputs=session_inputs, outputs=view_outputs,
            )
    posterior_model_dropdown.change(
        fn=lambda model: (
            gr.update(visible=model == "pooled"),
            gr.update(visible=model == "pooled"),
            gr.skip(),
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
        river_p_right_input, river_reward_left_input, river_reward_right_input,
        river_mode_radio, river_any_successor_checkbox,
        ocean_size_slider, ocean_seed_input, ocean_reward_mean_input,
    ]
    environment_outputs = [
        river_swim_group, ocean_swim_group, big_maze_checkbox, stochastic_reward_checkbox,
        neighbors_only_checkbox, include_wall_states_checkbox, flag_state_dropdown,
        episode_timeout_slider,
    ]
    training_environment_event = training_environment_dropdown.select(
        fn=_select_task_preset,
        inputs=[training_environment_dropdown, *environment_inputs, big_maze_checkbox],
        outputs=list(dict.fromkeys([
            environment_dropdown, big_maze_checkbox, river_n_states_slider, ocean_size_slider,
            gamma_slider, reward_prior_std_input, stochastic_reward_checkbox,
            proper_reward_prior_input, paper_cumulative_checkbox, *environment_outputs,
        ])),
    ).then(
        fn=update_view, inputs=session_inputs, outputs=view_outputs,
    ).then(
        fn=_update_learning_curve_title, inputs=[big_maze_checkbox, chart_settings_state],
        outputs=[learning_curve_title, learning_curve_out],
    ).then(
        fn=checkpoint_visibility, inputs=checkpoint_visibility_inputs, outputs=[checkpoint_step, checkpoint_step_label],
    )
    environment_select_event = environment_dropdown.input(
        fn=environment_default_gamma,
        inputs=[environment_dropdown, big_maze_checkbox],
        outputs=[gamma_slider],
    )
    for environment_control, event_name in (
        (environment_dropdown, "input"),
        (river_n_states_slider, "release"),
        (river_p_right_input, "blur"),
        (river_p_right_input, "submit"),
        (river_reward_left_input, "blur"),
        (river_reward_left_input, "submit"),
        (river_reward_right_input, "blur"),
        (river_reward_right_input, "submit"),
        (river_mode_radio, "input"),
        (river_any_successor_checkbox, "input"),
        (ocean_size_slider, "release"),
        (ocean_seed_input, "blur"),
        (ocean_seed_input, "submit"),
        (ocean_reward_mean_input, "blur"),
        (ocean_reward_mean_input, "submit"),
    ):
        if environment_control is environment_dropdown:
            register_event = environment_select_event.then
        elif isinstance(environment_control, ClippedNumber):
            register_event = _number_commit(environment_control, event_name).then
        else:
            register_event = getattr(environment_control, event_name)
        environment_update_event = register_event(
            fn=set_environment,
            inputs=environment_inputs,
            outputs=environment_outputs,
        ).then(
            fn=update_episode_timeout_default,
            inputs=[
                environment_dropdown, river_n_states_slider, river_mode_radio,
                episode_timeout_override_state,
            ],
            outputs=[episode_timeout_slider],
        ).then(
            fn=_update_learning_curve_title,
            inputs=[big_maze_checkbox, chart_settings_state],
            outputs=[learning_curve_title, learning_curve_out],
        ).then(
            fn=update_view,
            inputs=session_inputs,
            outputs=view_outputs,
        ).then(
            fn=checkpoint_visibility, inputs=checkpoint_visibility_inputs, outputs=[checkpoint_step, checkpoint_step_label],
        )
        if environment_control is environment_dropdown:
            environment_select_event = environment_update_event
    for control, events in (
        (environment_dropdown, ("change",)), (big_maze_checkbox, ("change",)),
        (river_n_states_slider, ("release",)), (ocean_size_slider, ("release",)),
        (river_p_right_input, ("blur", "submit")), (river_reward_left_input, ("blur", "submit")),
        (river_reward_right_input, ("blur", "submit")), (river_mode_radio, ("change",)),
        (river_any_successor_checkbox, ("change",)), (ocean_seed_input, ("blur", "submit")),
        (ocean_reward_mean_input, ("blur", "submit")), (neighbors_only_checkbox, ("change",)),
        (stochastic_reward_checkbox, ("change",)), (proper_reward_prior_input, ("change",)),
    ):
        for event in events:
            getattr(control, event)(
                fn=_sync_task_preset,
                inputs=[
                    environment_dropdown, big_maze_checkbox, river_n_states_slider, river_p_right_input,
                    river_reward_left_input, river_reward_right_input, river_mode_radio,
                    river_any_successor_checkbox, ocean_size_slider, ocean_seed_input,
                    ocean_reward_mean_input, neighbors_only_checkbox, stochastic_reward_checkbox,
                    proper_reward_prior_input,
                ],
                outputs=[training_environment_dropdown],
            )
    neighbors_only_checkbox.input(
        fn=update_view,
        inputs=session_inputs,
        outputs=view_outputs,
    )
    big_maze_select_event = big_maze_checkbox.input(
        fn=with_config(select_big_maze),
        inputs=model_inputs + [
            session_state, standard_reward_prior_std_state,
            chart_settings_state,
        ],
        outputs=view_outputs + [
            neighbors_only_checkbox, flag_state_dropdown, gamma_slider,
            reward_prior_std_input, standard_reward_prior_std_state, stochastic_reward_checkbox,
        ],
    )
    big_maze_checkbox.change(
        fn=_update_learning_curve_title,
        inputs=[big_maze_checkbox, chart_settings_state],
        outputs=[learning_curve_title, learning_curve_out],
    )
    include_wall_states_checkbox.change(
        fn=update_view,
        inputs=session_inputs,
        outputs=view_outputs,
    )
    proper_reward_prior_input.input(
        fn=with_config(select_reward_prior),
        inputs=session_inputs,
        outputs=view_outputs + [reward_prior_std_input, reward_prior_kappa_input],
    ).then(
        fn=checkpoint_visibility, inputs=checkpoint_visibility_inputs, outputs=[checkpoint_step, checkpoint_step_label],
    )
    proper_reward_prior_input.change(
        fn=lambda proper: gr.update(visible=bool(proper)),
        inputs=[proper_reward_prior_input],
        outputs=[reward_prior_kappa_input],
    )
    episode_timeout_slider.change(
        fn=update_view,
        inputs=session_inputs,
        outputs=view_outputs,
    )
    for model_input in (
        reward_prior_std_input, reward_prior_kappa_input, *concentration_params,
    ):
        for event_name in ("blur", "submit"):
            _number_commit(model_input, event_name).then(
                fn=update_view, inputs=session_inputs, outputs=view_outputs,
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
    for event_name in ("blur", "submit"):
        _number_commit(chart_interval_input, event_name).then(
            fn=set_chart_interval,
            inputs=[chart_interval_input, chart_settings_state],
            outputs=[],
        )
    for control in (
        river_n_states_slider, episode_timeout_slider, gamma_slider,
        zero_reward_probability_input, paper_run_count_slider, ocean_size_slider,
    ):
        if control is not paper_run_count_slider or not is_lite():
            control.release(fn=lambda value: value, inputs=[control], outputs=[control])
    paper_controls = {
        "gamma": gamma_slider,
        "neighbors_only": neighbors_only_checkbox,
        "include_wall_states": include_wall_states_checkbox,
        "reward_prior_std": reward_prior_std_input,
        "zero_reward_probability": zero_reward_probability_input,
        "episode_step_limit": episode_timeout_slider,
        "run_count": paper_run_count_slider,
        "transition_concentration": tabular_concentration_input,
        "alpha_shared": pooled_shared_concentration_input,
        "alpha_specific": pooled_local_concentration_input,
        "proper_reward_prior": proper_reward_prior_input,
        "reward_prior_kappa": reward_prior_kappa_input,
        "big_maze": big_maze_checkbox,
        "stochastic_reward": stochastic_reward_checkbox,
        "psrl_enabled": paper_psrl_checkbox,
        "psrl_models": paper_psrl_models_group,
        "boss_enabled": paper_boss_checkbox,
        "boss_models": paper_boss_models_group,
        "ucbvi_enabled": paper_ucbvi_checkbox,
        "ucbvi_models": paper_ucbvi_models_group,
        "rmax_enabled": paper_rmax_checkbox,
        "model_free": paper_model_free_group,
        "chart_settings": chart_settings_state,
        "cumulative_reward": paper_cumulative_checkbox,
    }
    for parent, children in (
        (paper_psrl_checkbox, paper_psrl_options),
        (paper_boss_checkbox, paper_boss_options),
        (paper_ucbvi_checkbox, paper_ucbvi_models_group),
    ):
        parent.change(
            fn=lambda enabled: gr.update(visible=enabled),
            inputs=[parent],
            outputs=[children],
        )
    paper_inputs = list(paper_controls.values())
    _reset_paper_evaluation, _run_paper_evaluation, _change_paper_run_count = _paper_evaluation_callbacks(
        tuple(paper_controls)
    )
    paper_reset_outputs = [paper_evaluation_state, paper_results_out]
    if is_lite():
        paper_reset_outputs.append(paper_run_count_slider)
    task_preset_inputs = [
        environment_dropdown, big_maze_checkbox, river_n_states_slider, river_p_right_input,
        river_reward_left_input, river_reward_right_input, river_mode_radio,
        river_any_successor_checkbox, ocean_size_slider, ocean_seed_input,
        ocean_reward_mean_input, neighbors_only_checkbox, stochastic_reward_checkbox,
        proper_reward_prior_input,
    ]
    def _reset_for_preset(preset, *values):
        result = _reset_paper_evaluation(*values)
        if preset == "custom":
            evaluation, report, *controls = result
            return (evaluation, f"{CUSTOM_PRESET_NOTE}\n\n{report}", *controls)
        return result

    def _update_for_preset(preset, *values):
        if preset == "custom":
            return (gr.skip(),) * len(view_outputs)
        return update_view(*values)

    def _set_paper_cumulative(cumulative, evaluation):
        if is_lite() and evaluation is not None and evaluation.get("lite_no_runs"):
            evaluation["cumulative_reward"] = bool(cumulative)
            return evaluation, evaluation["lite_no_runs"]
        return set_paper_cumulative(cumulative, evaluation)

    for control, events in (
        (environment_dropdown, ("input",)), (big_maze_checkbox, ("input",)),
        (river_n_states_slider, ("release",)), (ocean_size_slider, ("release",)),
        (river_p_right_input, ("blur", "submit")), (river_reward_left_input, ("blur", "submit")),
        (river_reward_right_input, ("blur", "submit")), (river_mode_radio, ("input",)),
        (river_any_successor_checkbox, ("input",)), (ocean_seed_input, ("blur", "submit")),
        (ocean_reward_mean_input, ("blur", "submit")), (neighbors_only_checkbox, ("input",)),
        (stochastic_reward_checkbox, ("input",)), (proper_reward_prior_input, ("input",)),
    ):
        for event in events:
            getattr(control, event)(
                fn=_sync_task_preset, inputs=task_preset_inputs,
                outputs=[paper_task_preset_dropdown],
            )
    paper_cumulative_checkbox.change(
        fn=_set_paper_cumulative,
        inputs=[paper_cumulative_checkbox, paper_evaluation_state],
        outputs=[paper_evaluation_state, paper_results_out],
        queue=False,
    )
    if is_lite():
        paper_run_count_slider.release(
            fn=_change_paper_run_count, inputs=paper_inputs, outputs=paper_reset_outputs,
        )
        for control in (
            gamma_slider, neighbors_only_checkbox, include_wall_states_checkbox, reward_prior_std_input,
            zero_reward_probability_input, episode_timeout_slider, tabular_concentration_input,
            pooled_shared_concentration_input, pooled_local_concentration_input,
            proper_reward_prior_input, reward_prior_kappa_input,
            stochastic_reward_checkbox, paper_psrl_checkbox, paper_psrl_models_group,
            paper_boss_checkbox, paper_boss_models_group, paper_ucbvi_checkbox, paper_ucbvi_models_group,
            paper_rmax_checkbox, paper_model_free_group,
        ):
            if isinstance(control, ClippedNumber):
                for event_name in ("blur", "submit"):
                    _number_commit(control, event_name).then(
                        fn=_reset_paper_evaluation, inputs=paper_inputs, outputs=paper_reset_outputs,
                    )
            elif isinstance(control, ClippedSlider):
                control.release(fn=_reset_paper_evaluation, inputs=paper_inputs, outputs=paper_reset_outputs)
            else:
                control.change(fn=_reset_paper_evaluation, inputs=paper_inputs, outputs=paper_reset_outputs)
    demo.load(
        fn=_reset_paper_evaluation,
        inputs=paper_inputs,
        outputs=paper_reset_outputs,
    )
    eval_btns = [paper_evaluation_btn, pause_paper_evaluation_btn]
    show_eval_pause = lambda: (gr.Button(visible=False), gr.Button(visible=True))
    show_eval_go = lambda: (gr.Button(visible=True), gr.Button(visible=False))
    paper_evaluation_event = paper_evaluation_btn.click(
        fn=show_eval_pause,
        outputs=eval_btns,
        queue=False,
    ).then(
        fn=_run_paper_evaluation,
        inputs=paper_inputs + [paper_evaluation_state],
        outputs=[paper_evaluation_state, paper_results_out],
        concurrency_limit=1,
    )
    paper_evaluation_event.then(fn=show_eval_go, outputs=eval_btns, queue=False)
    training_environment_dropdown.select(
        fn=lambda preset: preset,
        inputs=[training_environment_dropdown],
        outputs=[paper_task_preset_dropdown],
    )
    training_environment_event.then(
        fn=_reset_paper_evaluation,
        inputs=paper_inputs,
        outputs=paper_reset_outputs,
        cancels=[paper_evaluation_event],
    )
    paper_task_preset_dropdown.change(
        fn=_select_task_preset,
        inputs=[paper_task_preset_dropdown, *environment_inputs, big_maze_checkbox],
        outputs=list(dict.fromkeys([
            environment_dropdown, big_maze_checkbox, river_n_states_slider, ocean_size_slider,
            gamma_slider, reward_prior_std_input, stochastic_reward_checkbox,
            proper_reward_prior_input, paper_cumulative_checkbox, *environment_outputs,
        ])),
    ).then(
        fn=_update_for_preset,
        inputs=[paper_task_preset_dropdown, *session_inputs],
        outputs=view_outputs,
    ).then(
        fn=_reset_for_preset,
        inputs=[paper_task_preset_dropdown, *paper_inputs],
        outputs=paper_reset_outputs,
        cancels=[paper_evaluation_event],
    )
    pause_paper_evaluation_btn.click(
        fn=stop_paper_evaluation,
        inputs=[paper_evaluation_state],
        outputs=[paper_evaluation_state, paper_results_out],
        cancels=[paper_evaluation_event],
    ).then(fn=show_eval_go, outputs=eval_btns, queue=False)
    reset_paper_evaluation_btn.click(
        fn=_reset_paper_evaluation,
        inputs=paper_inputs,
        outputs=paper_reset_outputs,
        cancels=[paper_evaluation_event],
    ).then(fn=show_eval_go, outputs=eval_btns, queue=False)
    environment_select_event.then(
        fn=_reset_paper_evaluation,
        inputs=paper_inputs,
        outputs=paper_reset_outputs,
        cancels=[paper_evaluation_event],
    ).then(fn=show_eval_go, outputs=eval_btns, queue=False)
    big_maze_select_event.then(
        fn=_update_paper_run_count,
        inputs=[big_maze_checkbox, paper_run_count_slider, standard_paper_run_count_state],
        outputs=[paper_run_count_slider, standard_paper_run_count_state],
        cancels=[paper_evaluation_event],
    ).then(
        fn=_reset_paper_evaluation,
        inputs=paper_inputs,
        outputs=paper_reset_outputs,
    ).then(fn=show_eval_go, outputs=eval_btns, queue=False)
    replicate_strens_btn.click(
        fn=_replicate_strens_settings,
        inputs=[chart_settings_state, *environment_inputs[2:8]],
        outputs=list(dict.fromkeys([
            *model_inputs, *environment_outputs,
            environment_dropdown, algorithm_family_dropdown, posterior_method_dropdown,
            episode_timeout_override_state, standard_reward_prior_std_state,
            paper_run_count_slider, standard_paper_run_count_state, paper_cumulative_checkbox,
            paper_task_preset_dropdown,
            play_btn, pause_btn,
        ])),
        cancels=[training_event, rollout_event, paper_evaluation_event],
        queue=False,
    ).then(
        fn=_update_learning_curve_title,
        inputs=[big_maze_checkbox, chart_settings_state],
        outputs=[learning_curve_title, learning_curve_out],
    ).then(
        fn=with_config(reset_agent),
        inputs=model_inputs + [chart_settings_state],
        outputs=view_outputs,
    ).then(
        fn=checkpoint_visibility, inputs=checkpoint_visibility_inputs, outputs=[checkpoint_step, checkpoint_step_label],
    ).then(
        fn=_reset_paper_evaluation,
        inputs=paper_inputs,
        outputs=paper_reset_outputs,
    ).then(fn=show_eval_go, outputs=eval_btns, queue=False)
    reset_input_types = (
        gr.Checkbox, gr.CheckboxGroup, gr.Dropdown, gr.Number,
        gr.Radio, gr.Slider, gr.Textbox,
    )
    reset_all_controls = list(dict.fromkeys([
        *(
            control for control in demo.blocks.values()
            if isinstance(control, (*reset_input_types, gr.State, gr.Accordion))
        ),
        *view_outputs, paper_results_out,
        expected_return_title, trajectory_title, learning_curve_title, algorithm_parameter_notes,
        river_swim_group, ocean_swim_group, expected_return_column, trajectory_column,
        paper_psrl_options, paper_boss_options, play_btn, pause_btn, rollout_btn,
        *eval_btns,
    ]))
    _reset_all_defaults = {}
    for control in reset_all_controls:
        if isinstance(control, gr.State):
            _reset_all_defaults[control] = deepcopy(control.value)
        else:
            config = control.get_config()
            properties = {
                name: config[name]
                for name in ("value", "visible", "interactive", "choices", "label", "open")
                if name in config
            }
            if isinstance(control, reset_input_types):
                properties["interactive"] = control.interactive is not False
            _reset_all_defaults[control] = deepcopy(gr.update(**properties))
    reset_all_btn.click(
        fn=_reset_all_settings,
        outputs=reset_all_controls,
        cancels=[training_event, rollout_event, paper_evaluation_event],
        queue=False,
    ).then(
        fn=with_config(reset_agent),
        inputs=model_inputs + [chart_settings_state],
        outputs=view_outputs,
    ).then(
        fn=checkpoint_visibility, inputs=checkpoint_visibility_inputs, outputs=[checkpoint_step, checkpoint_step_label],
    ).then(
        fn=_reset_paper_evaluation,
        inputs=paper_inputs,
        outputs=paper_reset_outputs,
    )
