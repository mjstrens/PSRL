from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
import math

import gradio as gr
import numpy as np

from algorithms.bayesian_dp import (
    DEFAULT_REWARD_PRIOR_KAPPA,
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_TRANSITION_CONCENTRATION,
    DEFAULT_ZERO_REWARD_PROBABILITY,
)
from algorithms.pooled_mdp import PooledStrensBayesianDP
from algorithms.ucbvi import DEFAULT_BONUS_SCALE, resolve_bonus_scale
from environments.oceanswim import OceanSwimEnv
from runtime.backend import is_lite
from training.loop import (
    _average_episode_duration_statistics,
    _advance_training_step,
    hypothesis_rollout,
)
from training.session import (
    ALGORITHM_PSRL,
    ALGORITHM_UCBVI,
    BIG_MAZE_DEFAULT_GAMMA,
    BIG_MAZE_DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_GAMMA,
    DEFAULT_EPISODE_STEP_LIMIT,
    DEFAULT_POSTERIOR_SAMPLES,
    DEFAULT_RESAMPLING_THRESHOLD,
    ENVIRONMENT_DEARDEN,
    ENVIRONMENT_OCEANSWIM,
    ENVIRONMENT_RIVERSWIM,
    RESAMPLING_FIXED_INTERVAL,
    environment_default_gamma,
    init_session,
    posterior_sampling_variant_name,
    riverswim_episode_steps,
)
from ui.state import (
    FLAG_STATE_CHOICES,
    ChartSettings,
    ModelConfig,
    _chart_lock,
    with_config,
)
from ui.training_checkpoints import (
    available_steps, checkpoint_label, checkpoint_model, checkpoint_steps, options_for_config, restore_checkpoint,
)
from visualization.rendering import (
    DEFAULT_COLORMAP,
    MOST_VISITED_FLAG_STATES,
    reward_rate_steps_for,
    _render_learning_curve,
    _render_current_charts,
    render_observed_movement_heatmaps,
    render_sampled_reward_histogram,
)

PROPER_REWARD_PRIOR_STD = 0.01
LITE_STATUS_STEPS = 5
ALGORITHM_LABELS = {
    ALGORITHM_PSRL: "PSRL",
    ALGORITHM_UCBVI: "UCBVI-BF (Azar, Osband & Munos 2017)",
    "rmax": "R-Max (Brafman & Tennenholtz 2002)",
    "qlearning": "Q-learning (Watkins 1989)",
    "double_q": "Double Q-learning (van Hasselt 2010)",
    "delayed_q": "Delayed Q-learning (Strehl et al. 2006)",
}


def _ensure_lite_environment(config: ModelConfig):
    if is_lite() and config.big_maze:
        raise gr.Error("Big Maze is unavailable in Gradio Lite.")


def _environment_options(settings: "ChartSettings | None") -> dict:
    if settings is None:
        return {}
    if settings.environment == ENVIRONMENT_RIVERSWIM:
        return {"environment": ENVIRONMENT_RIVERSWIM, "river_swim": dict(settings.river_swim)}
    if settings.environment == ENVIRONMENT_OCEANSWIM:
        return {"environment": ENVIRONMENT_OCEANSWIM, "ocean_swim": dict(settings.ocean_swim)}
    return {}


def _algorithm_settings_changed(
    session: dict, algorithm: str, ucbvi_bonus_scale: float,
    stochastic_reward: bool | None = None,
    chart_settings: "ChartSettings | None" = None,
) -> bool:
    if session.get("algorithm", ALGORITHM_PSRL) != algorithm:
        return True
    if chart_settings is not None and (
        session.get("environment", ENVIRONMENT_DEARDEN) != chart_settings.environment
        or (
            chart_settings.environment == ENVIRONMENT_RIVERSWIM
            and session.get("river_swim") != chart_settings.river_swim
        )
        or (
            chart_settings.environment == ENVIRONMENT_OCEANSWIM
            and session.get("ocean_swim") != chart_settings.ocean_swim
        )
    ):
        return True
    if (
        stochastic_reward is not None
        and session.get("environment", ENVIRONMENT_DEARDEN) == ENVIRONMENT_DEARDEN
        and session.get("stochastic_reward", False) != bool(stochastic_reward)
    ):
        return True
    return (
        algorithm == ALGORITHM_UCBVI
        and abs(
            session.get("ucbvi_bonus_scale", DEFAULT_BONUS_SCALE)
            - resolve_bonus_scale(ucbvi_bonus_scale)
        )
        > 1e-12
    )


def _session_needs_reset(
    session: dict | None, config: ModelConfig, chart_settings: ChartSettings | None,
) -> bool:
    return (
        session is None
        or _algorithm_settings_changed(
            session, config.algorithm, config.ucbvi_bonus_scale,
            config.stochastic_reward, chart_settings,
        )
        or abs(session["gamma"] - float(config.gamma)) > 1e-9
        or session.get("posterior_model", "tabular") != config.posterior_model
        or session.get("transition_concentration", DEFAULT_TRANSITION_CONCENTRATION)
        != float(config.transition_concentration)
        or session.get("alpha_shared", PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED)
        != float(config.alpha_shared)
        or session.get("alpha_specific", PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC)
        != float(config.alpha_specific)
        or session.get("proper_reward_prior", False) != bool(config.proper_reward_prior)
        or session.get("reward_prior_kappa", DEFAULT_REWARD_PRIOR_KAPPA)
        != float(config.reward_prior_kappa)
        or session.get("neighbors_only", True) != bool(config.neighbors_only)
        or (
            session.get("environment", ENVIRONMENT_DEARDEN) == ENVIRONMENT_DEARDEN
            and (
                session.get("include_wall_states", False) != bool(config.include_wall_states)
                or session.get("big_maze", False) != bool(config.big_maze)
            )
        )
        or abs(
            session.get("reward_prior_std", DEFAULT_REWARD_PRIOR_STD)
            - float(config.reward_prior_std)
        )
        > 1e-12
        or abs(
            session.get("zero_reward_probability", DEFAULT_ZERO_REWARD_PROBABILITY)
            - float(config.zero_reward_probability)
        )
        > 1e-12
        or (
            config.algorithm == ALGORITHM_PSRL
            and (
                session.get(
                    "resampling_setting",
                    (
                        session.get("posterior_samples", DEFAULT_POSTERIOR_SAMPLES),
                        session.get("resampling_threshold", DEFAULT_RESAMPLING_THRESHOLD),
                    ),
                )[0] != int(config.posterior_samples)
                or session.get(
                    "resampling_strategy", RESAMPLING_FIXED_INTERVAL
                ) != config.resampling_strategy
                or (
                    config.resampling_strategy != RESAMPLING_FIXED_INTERVAL
                    and session.get(
                        "resampling_setting",
                        (
                            session.get("posterior_samples", DEFAULT_POSTERIOR_SAMPLES),
                            session.get("resampling_threshold", DEFAULT_RESAMPLING_THRESHOLD),
                        ),
                    )[1] != int(config.resampling_threshold)
                )
            )
        )
        or session.get(
            "episode_step_limit_setting",
            session.get("episode_step_limit", DEFAULT_EPISODE_STEP_LIMIT),
        ) != int(config.episode_step_limit)
    )


def _observed_transitions(session: dict) -> int:
    # BOSS skips model updates for known pairs; count those transitions too.
    return int(np.sum(session["agent"].r_counts)) + int(
        session.get("boss_ignored_observations", 0)
    )


def _episode_progress(session: dict) -> str:
    number = len(session["episode_returns"]) + 1
    if session.get("continuing"):
        return f"Episode {number:,} ({session['episode_step_limit']:,}-step block)"
    return f"Episode {number:,}"


def _new_session(config: ModelConfig, chart_settings: ChartSettings | None) -> dict:
    return init_session(
        config.gamma,
        neighbors_only=config.neighbors_only,
        include_wall_states=config.include_wall_states,
        episode_step_limit=config.episode_step_limit,
        reward_prior_std=config.reward_prior_std,
        zero_reward_probability=config.zero_reward_probability,
        posterior_model=config.posterior_model,
        transition_concentration=config.transition_concentration,
        alpha_shared=config.alpha_shared,
        alpha_specific=config.alpha_specific,
        proper_reward_prior=config.proper_reward_prior,
        reward_prior_kappa=config.reward_prior_kappa,
        big_maze=config.big_maze,
        algorithm=config.algorithm,
        ucbvi_bonus_scale=config.ucbvi_bonus_scale,
        stochastic_reward=config.stochastic_reward,
        posterior_samples=config.posterior_samples,
        resampling_strategy=config.resampling_strategy,
        resampling_threshold=config.resampling_threshold,
        **_environment_options(chart_settings),
    )


def set_environment(
    settings: ChartSettings,
    environment: str,
    n_states: float,
    p_right: float,
    reward_left: float,
    reward_right: float,
    river_mode: str = "Continuing",
    any_successor: bool = True,
    ocean_size: float = OceanSwimEnv.DEFAULT_SIZE,
    ocean_seed: float = 42,
    ocean_reward_mean: float = 0.0,
):
    """Store the UI environment choice, converting unrestricted to neighbour-only support."""
    if environment == ENVIRONMENT_OCEANSWIM:
        OceanSwimEnv.validate_size(ocean_size)
    with settings.lock:
        settings.environment = environment
        settings.river_swim = {
            "n_states": int(n_states),
            "p_right": float(p_right),
            "reward_left": float(reward_left),
            "reward_right": float(reward_right),
            "episodic": river_mode == "Episodic",
            "neighbors_only": not bool(any_successor),
        }
        settings.ocean_swim = {
            "size": int(ocean_size),
            "mdp_seed": int(ocean_seed),
            "reward_prior_mean": float(ocean_reward_mean),
        }
    river = environment == ENVIRONMENT_RIVERSWIM
    ocean = environment == ENVIRONMENT_OCEANSWIM
    show_episode_timeout = not river or river_mode == "Episodic"
    return (
        gr.update(visible=river),
        gr.update(visible=ocean),
        gr.update(visible=False, value=False, interactive=False) if is_lite()
        else gr.update(visible=not river and not ocean),
        gr.update(visible=not river and not ocean),
        gr.update(visible=not river),
        *(gr.update(visible=not river and not ocean) for _ in range(2)),
        gr.update(visible=show_episode_timeout),
    )


def update_episode_timeout_default(
    environment: str,
    n_states: float,
    river_mode: str,
    timeout_override: int | None,
):
    if environment == ENVIRONMENT_RIVERSWIM and river_mode != "Episodic":
        return gr.update(value=DEFAULT_EPISODE_STEP_LIMIT)
    if timeout_override is not None:
        return gr.update()
    if environment == ENVIRONMENT_RIVERSWIM and river_mode == "Episodic":
        return gr.update(value=riverswim_episode_steps(int(n_states)))
    return gr.update(value=DEFAULT_EPISODE_STEP_LIMIT)


def _movement_chart(agent, settings: ChartSettings | None):
    if settings is not None and not settings.movement:
        return gr.skip()
    return render_observed_movement_heatmaps(agent)


def _reward_chart(session: dict, settings: ChartSettings | None):
    if settings is not None and not settings.reward:
        return gr.skip()
    rewards = session["reward_hypothesis_rewards"]
    histogram = (
        render_sampled_reward_histogram(rewards, reward_max=session["env"].max_reward)
        if rewards is not None else None
    )
    session["reward_hypothesis_histogram"] = histogram
    return histogram


def _visible_charts(session: dict, flag_state: int, settings: ChartSettings | None):
    if settings is None:
        return _render_current_charts(session, DEFAULT_COLORMAP, flag_state)
    expected, trajectory, performance = _render_current_charts(
        session, DEFAULT_COLORMAP, flag_state,
        show_expected=settings.expected, show_trajectory=settings.trajectory,
    )
    return (
        expected if settings.expected else gr.skip(),
        trajectory if settings.trajectory else gr.skip(),
        performance,
    )


def set_expected_chart_visibility(
    show: bool, settings: ChartSettings, session: dict | None, flag_state: int,
):
    with settings.lock:
        if settings.expected == bool(show):
            return gr.update(visible=bool(show)), gr.skip()
        settings.expected = bool(show)
        if not show or session is None:
            return gr.update(visible=bool(show)), gr.skip()
        image, _, _ = _render_current_charts(
            session, DEFAULT_COLORMAP, flag_state, show_expected=True, show_trajectory=False,
        )
        return gr.update(visible=True), image


def set_trajectory_chart_visibility(
    show: bool, settings: ChartSettings, session: dict | None, flag_state: int,
):
    with settings.lock:
        if settings.trajectory == bool(show):
            return gr.update(visible=bool(show)), gr.skip()
        settings.trajectory = bool(show)
        if not show or session is None:
            return gr.update(visible=bool(show)), gr.skip()
        _, image, _ = _render_current_charts(
            session, DEFAULT_COLORMAP, flag_state, show_expected=False, show_trajectory=True,
        )
        return gr.update(visible=True), image


def set_reward_chart_visibility(show: bool, settings: ChartSettings, session: dict | None):
    with settings.lock:
        settings.reward = bool(show)
        if not show:
            return gr.update(visible=False)
        return gr.update(visible=True, value=_reward_chart(session, settings) if session else None)


def set_movement_chart_visibility(show: bool, settings: ChartSettings, session: dict | None):
    with settings.lock:
        settings.movement = bool(show)
        if not show:
            return gr.update(visible=False)
        return gr.update(
            visible=True,
            value=_movement_chart(session["agent"], settings) if session else None,
        )


def set_chart_interval(interval: int | float | None, settings: ChartSettings):
    if interval is None or not math.isfinite(interval) or interval < 1 or int(interval) != interval:
        raise gr.Error("Chart update interval must be a positive whole number.")
    with settings.lock:
        settings.interval = int(interval)


def enable_rollout_heatmaps(settings: ChartSettings):
    with settings.lock:
        settings.expected = settings.trajectory = True
    return True, True, gr.update(visible=True), gr.update(visible=True)


def _flag_state_description(flag_state: int) -> str:
    if flag_state == MOST_VISITED_FLAG_STATES:
        return (
            "per-cell most-visited flag states under displayed-policy occupancy "
            "(ties use 000)"
        )
    return f"flag mask {flag_state:03b}"

def _average_episode_duration_summary(session: dict) -> str:
    completed_episodes, average_steps = _average_episode_duration_statistics(session)
    if completed_episodes == 0:
        return "Average episode duration: no completed episodes."
    if average_steps is None:
        return "Average episode duration: unavailable for earlier episodes."

    return (
        f"Average episode duration: {average_steps:.1f} steps "
        f"(n={completed_episodes:,})."
    )

def reset_agent(config: ModelConfig, chart_settings: ChartSettings | None = None):
    _ensure_lite_environment(config)
    new_session = _new_session(config, chart_settings)
    with _chart_lock(chart_settings):
        combined_img, trajectory_img, learning_curve = _visible_charts(
            new_session, config.flag_state, chart_settings,
        )
        movement = _movement_chart(new_session["agent"], chart_settings)
    env = new_session["env"]
    environment_text = (
        f"RiverSwim ({env.n_states} states, p_right={env.p_right:g}, "
        f"rewards {env.reward_left:g}/{env.reward_right:g}, "
        f"episode timeout={new_session['episode_step_limit']} moves)"
        if new_session["environment"] == ENVIRONMENT_RIVERSWIM
        else (
            f"OceanSwim ({env.size}×{env.size}, MDP seed={env.mdp_seed}, "
            f"transition α={env.transition_concentration:g}, "
            f"stochastic reward prior mean={env.reward_prior_mean:g}, scale={env.reward_prior_std:g})"
            if new_session["environment"] == ENVIRONMENT_OCEANSWIM
            else "the Dearden Maze environment"
        )
    )
    algorithm_name = ALGORITHM_LABELS[config.algorithm]
    if config.algorithm == ALGORITHM_PSRL:
        algorithm_name = posterior_sampling_variant_name(
            new_session["posterior_samples"], config.resampling_strategy
        )
        algorithm_name += f" (K={new_session['posterior_samples']}"
        if config.resampling_strategy != RESAMPLING_FIXED_INTERVAL:
            algorithm_name += f", B={new_session['resampling_threshold']}"
        algorithm_name += ")"
    status = (
        f"Reset to {environment_text} using {algorithm_name}"
        f"{f' with the {config.posterior_model} posterior' if config.algorithm == ALGORITHM_PSRL else ''}: "
        + (
            ""
            if new_session["environment"] in (ENVIRONMENT_RIVERSWIM, ENVIRONMENT_OCEANSWIM)
            else f"{env.rows}×{env.cols}, "
            f"{env.rows * env.cols - len(env.walls)} walkable locations, "
            "3 flags, 0.1 slip; "
        ) +
        f"gamma={float(config.gamma):g}, "
        + (
            f"reward prior sigma_0={float(config.reward_prior_std):g}, "
            f"P(reward=0)={float(config.zero_reward_probability):.0%}, "
            f"reward model={'proper' if config.proper_reward_prior else 'legacy'}, "
            f"kappa_0={float(config.reward_prior_kappa):g}, "
            if config.algorithm == ALGORITHM_PSRL else ""
        ) +
        (f"wall states={'included' if config.include_wall_states else 'excluded'}, "
         if new_session["environment"] == ENVIRONMENT_DEARDEN else "") +
        (f"continuing ({new_session['episode_step_limit']}-step reporting blocks), "
         if new_session.get("continuing") and new_session["environment"] == ENVIRONMENT_OCEANSWIM
         else f"episode timeout={'off' if int(config.episode_step_limit) == 0 else f'{int(config.episode_step_limit)} moves'}, ")
        + (f"{_flag_state_description(config.flag_state)}."
           if new_session["environment"] == ENVIRONMENT_DEARDEN else "no flags.")
    )
    if is_lite():
        status = f"Steps: 0 | {_episode_progress(new_session)} | {status}"
    return (
        new_session,
        combined_img,
        trajectory_img,
        status,
        learning_curve,
        movement,
        new_session["reward_hypothesis_histogram"],
    )


def fast_forward(config: ModelConfig, session: dict | None,
                 chart_settings: ChartSettings | None, step: int | None):
    if step is None:
        return (session, *(gr.skip() for _ in range(6)))
    options = options_for_config(config, chart_settings)
    if options is None:
        raise gr.Error("Checkpoints are available for Big OceanSwim (10×10) with default settings for each algorithm.")
    try:
        model = checkpoint_model(config)
        restored = restore_checkpoint(model, int(step))
    except ValueError as error:
        raise gr.Error(str(error)) from error
    with _chart_lock(chart_settings):
        combined_img, trajectory_img, learning_curve = _visible_charts(
            restored, config.flag_state, chart_settings,
        )
        movement = _movement_chart(restored["agent"], chart_settings)
        histogram = _reward_chart(restored, chart_settings)
    status = f"Checkpoint: {step:,} training steps | Big OceanSwim, {checkpoint_label(model)}"
    if is_lite():
        status = f"Steps: {step:,} | {_episode_progress(restored)} | {status}"
    return restored, combined_img, trajectory_img, status, learning_curve, movement, histogram


def checkpoint_slider_visibility(config: ModelConfig, chart_settings: ChartSettings | None):
    options = options_for_config(config, chart_settings)
    update = gr.update(visible=options is not None and bool(available_steps(checkpoint_model(config))))
    return update, update


def checkpoint_slider_label(index: int):
    step = checkpoint_steps()[int(index)]
    return f"Checkpoint: **{step:,} steps**"


def jump_to_checkpoint(config: ModelConfig, session: dict | None,
                       chart_settings: ChartSettings | None, index: int):
    return fast_forward(config, session, chart_settings, checkpoint_steps()[int(index)])


def run_training(
    config: ModelConfig,
    session: dict | None,
    chart_settings: ChartSettings | None = None,
):
    _ensure_lite_environment(config)
    if _session_needs_reset(session, config, chart_settings):
        session = _new_session(config, chart_settings)
        status = f"Steps: 0 | {_episode_progress(session)} | Ready to train." if is_lite() else gr.skip()
        yield (session, gr.skip(), gr.skip(), status, gr.skip(), gr.skip(), None)
    elif is_lite():
        yield (session, gr.skip(), gr.skip(),
               f"Steps: {session['total_steps']:,} | {_episode_progress(session)} | Training running…",
               gr.skip(), gr.skip(), gr.skip())

    while True:
        with _chart_lock(chart_settings):
            step_result = _advance_training_step(session)
            lite = is_lite()
            total_steps = session.get("total_steps", 0)
            if step_result["episode_complete"]:
                session["reward_hypothesis_rewards"] = session["training_sampled_rewards"]
                total_observations = _observed_transitions(session)
                episode_count = len(session["episode_returns"])
                refresh = lite or chart_settings is None or episode_count % chart_settings.interval == 0
                if refresh:
                    combined_img, trajectory_img, learning_curve = _visible_charts(
                        session, config.flag_state, chart_settings,
                    )
                    movement = _movement_chart(session["agent"], chart_settings)
                    histogram = _reward_chart(session, chart_settings)
                else:
                    combined_img, trajectory_img = gr.skip(), gr.skip()
                    learning_curve = _render_learning_curve(
                        session["episode_returns"],
                        session["episode_lengths"],
                        reward_rate_steps_for(session["env"]),
                        session.get("episode_expected_returns"),
                        show_average=not hasattr(session["env"], "reward_rate_steps"),
                    )
                    movement, histogram = gr.skip(), gr.skip()
                step_status = "" if lite else f"Steps: {total_steps:,} | "
                status = (
                    f"Episode {episode_count} complete "
                    f"({step_result['completion_reason']}) | "
                    f"Episode moves: {step_result['episode_steps']}/"
                    f"{int(config.episode_step_limit) or 'no-limit'} | "
                    f"{_average_episode_duration_summary(session)} | "
                    f"Return: {session['episode_returns'][-1]:.2f} | "
                    f"{step_status}"
                    f"Accumulated reward: {session['training_reward']:.2f} | "
                    f"Goals: {session['goals_reached']} | "
                    f"{total_observations:,} transitions observed"
                )
                if lite:
                    status = f"Steps: {total_steps:,} | {status}"
                output = (
                    session, combined_img, trajectory_img, status,
                    learning_curve, movement, histogram,
                )
            elif lite and (total_steps == 1 or total_steps % LITE_STATUS_STEPS == 0):
                refresh = chart_settings is None or total_steps % chart_settings.interval == 0
                if refresh:
                    if session.get("training_sampled_rewards") is not None:
                        session["reward_hypothesis_rewards"] = session["training_sampled_rewards"]
                    combined_img, trajectory_img, learning_curve = _visible_charts(
                        session, config.flag_state, chart_settings,
                    )
                    movement = _movement_chart(session["agent"], chart_settings)
                    histogram = _reward_chart(session, chart_settings)
                else:
                    combined_img = trajectory_img = learning_curve = movement = histogram = gr.skip()
                status = (
                    f"Steps: {total_steps:,} | {_episode_progress(session)} | "
                    f"Episode moves: {session['episode_steps']}/"
                    f"{session.get('episode_step_limit', 0) or 'no-limit'} | "
                    f"Accumulated reward: {session['training_reward']:.2f} | "
                    f"{_observed_transitions(session):,} transitions observed"
                )
                output = (session, combined_img, trajectory_img, status, learning_curve, movement, histogram)
        if step_result["episode_complete"]:
            yield output
        elif lite and (total_steps == 1 or total_steps % LITE_STATUS_STEPS == 0):
            yield output


async def run_training_lite(config: ModelConfig, session: dict | None,
                            chart_settings: ChartSettings | None = None):
    stream = run_training(config, session, chart_settings)
    try:
        while True:
            try:
                output = next(stream)
            except StopIteration:
                return
            yield output
            await asyncio.sleep(0.01)
    finally:
        stream.close()


def stop_training(session: dict | None, chart_settings: ChartSettings | None = None):
    if session is None:
        return (
            session,
            gr.skip(),
            gr.skip(),
            "No training session is available to stop.",
            gr.skip(),
            gr.skip(),
            gr.skip(),
        )

    with _chart_lock(chart_settings):
        total_observations = _observed_transitions(session)
        status = (
            f"Training paused at step {session['total_steps']:,} | "
            f"{_episode_progress(session)} | "
            f"Episode progress: {session['episode_steps']}/"
            f"{session.get('episode_step_limit', 0) or 'no-limit'} moves | "
            f"{_average_episode_duration_summary(session)} | "
            f"Accumulated reward: {session['training_reward']:.2f}; "
            f"{total_observations:,} transitions observed"
        )
        if is_lite():
            status = f"Steps: {session['total_steps']:,} | {status}"
        return (
            session,
            gr.skip(),
            gr.skip(),
            status,
            gr.skip(),
            _movement_chart(session["agent"], chart_settings),
            gr.skip(),
        )

def run_rollout(
    config: ModelConfig,
    session: dict | None,
    chart_settings: ChartSettings | None = None,
):
    _ensure_lite_environment(config)
    if _session_needs_reset(session, config, chart_settings):
        session = _new_session(config, chart_settings)

    rollout_session = session
    if session.get("checkpoint_step") is not None and session["posterior_model"] == "pooled":
        rollout_session = {**session, "agent": deepcopy(session["agent"])}
    rollout = hypothesis_rollout(
        rollout_session,
        config.neighbors_only,
        config.include_wall_states,
        config.big_maze,
        plan_lock=lambda: _chart_lock(chart_settings),
    )
    result = None
    try:
        session["reward_hypothesis_rewards"] = next(rollout)
        with _chart_lock(chart_settings):
            histogram = _reward_chart(session, chart_settings)
        yield (
            session,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            histogram,
        )
        next(rollout)
    except StopIteration as done:
        result = done.value
    trajectory = result["trajectory"]
    value_table = result["value_table"]
    total_reward = result["total_reward"]
    rollout_steps = result["rollout_steps"]
    episode_moves = result["episode_moves"]
    completion_reason = result["completion_reason"]
    agent = session["agent"]
    with _chart_lock(chart_settings):
        session["trajectory_history"] = [
            {"trajectory": trajectory, "value_table": value_table.copy()}
        ]
        session["active_trajectory"] = []
        combined_img, trajectory_img, learning_curve = _visible_charts(
            session, config.flag_state, chart_settings,
        )
        movement = _movement_chart(agent, chart_settings)
        status = (
            f"{'Hypothesis' if config.algorithm == ALGORITHM_PSRL else 'Policy'} "
            f"rollout {completion_reason} after {episode_moves} moves "
            f"({rollout_steps} environment steps) | "
            f"Reward: {total_reward:.2f}"
        )
    yield (
        session,
        combined_img,
        trajectory_img,
        status,
        learning_curve,
        movement,
        gr.skip(),
    )

def update_flag_state(
    config: ModelConfig,
    session: dict | None,
    chart_settings: ChartSettings | None = None,
):
    histogram = gr.skip()
    if _session_needs_reset(session, config, chart_settings):
        session = _new_session(config, chart_settings)
        histogram = session["reward_hypothesis_histogram"]
    with _chart_lock(chart_settings):
        combined_img, trajectory_img, learning_curve = _visible_charts(
            session, config.flag_state, chart_settings,
        )
        return (
            session,
            combined_img,
            trajectory_img,
            f"Showing {_flag_state_description(config.flag_state)}.",
            learning_curve,
            _movement_chart(session["agent"], chart_settings),
            histogram,
        )


def select_reward_prior(
    config: ModelConfig,
    session: dict | None,
    chart_settings: ChartSettings | None = None,
):
    if config.proper_reward_prior:
        config = replace(
            config,
            reward_prior_std=(
                BIG_MAZE_DEFAULT_REWARD_PRIOR_STD
                if config.big_maze else PROPER_REWARD_PRIOR_STD
            ),
            reward_prior_kappa=DEFAULT_REWARD_PRIOR_KAPPA,
        )
    result = update_flag_state(config, session, chart_settings)
    return (*result, config.reward_prior_std, config.reward_prior_kappa)


def select_big_maze(
    config: ModelConfig,
    session: dict | None,
    standard_reward_prior_std: float | None = None,
    chart_settings: ChartSettings | None = None,
):
    _ensure_lite_environment(config)
    if config.big_maze:
        if session is None or not session.get("big_maze", False):
            standard_reward_prior_std = config.reward_prior_std
            config = replace(
                config,
                gamma=environment_default_gamma(ENVIRONMENT_DEARDEN, True),
                reward_prior_std=BIG_MAZE_DEFAULT_REWARD_PRIOR_STD,
            )
        config = replace(config, neighbors_only=True)
        if config.flag_state == MOST_VISITED_FLAG_STATES:
            config = replace(config, flag_state=0)
    else:
        if session is None or session.get("big_maze", False):
            config = replace(config, gamma=environment_default_gamma(ENVIRONMENT_DEARDEN))
        if standard_reward_prior_std is not None:
            config = replace(config, reward_prior_std=standard_reward_prior_std)
            standard_reward_prior_std = None
    result = update_flag_state(config, session, chart_settings)
    choices = FLAG_STATE_CHOICES[1:] if config.big_maze else FLAG_STATE_CHOICES
    return (
        *result,
        gr.update(value=config.neighbors_only, interactive=not config.big_maze),
        gr.update(choices=choices, value=config.flag_state),
        config.gamma,
        config.reward_prior_std,
        standard_reward_prior_std,
        config.stochastic_reward,
    )
