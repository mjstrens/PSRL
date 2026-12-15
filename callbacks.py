from __future__ import annotations

from contextlib import nullcontext
import math
from threading import RLock

import gradio as gr
import numpy as np

from bayesian_dp import (
    DEFAULT_REWARD_PRIOR_KAPPA,
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_TRANSITION_CONCENTRATION,
    DEFAULT_ZERO_REWARD_PROBABILITY,
)
from environment import DeardenMazeEnv
from pooled_mdp import PooledStrensBayesianDP
from rendering import (
    DEFAULT_COLORMAP,
    MOST_VISITED_FLAG_STATES,
    reward_rate_steps_for,
    _render_learning_curve,
    _render_current_charts,
    render_observed_movement_heatmaps,
    render_sampled_reward_histogram,
)
from training import (
    ALGORITHM_PSRL,
    ALGORITHM_UCBVI,
    DEFAULT_EPISODE_STEP_LIMIT,
    ENVIRONMENT_DEARDEN,
    ENVIRONMENT_RIVERSWIM,
    HYPOTHESIS_RESAMPLE_INTERVAL,
    make_river_swim,
    _average_episode_duration_statistics,
    _advance_training_step,
    _greedy_wall_attempt_statistics,
    _noisy_greedy_action,
    init_session,
    plan_hypothesis,
)
from ucbvi import DEFAULT_BONUS_SCALE, resolve_bonus_scale

PROPER_REWARD_PRIOR_STD = 0.01
BIG_MAZE_DEFAULT_GAMMA = 0.995
BIG_MAZE_DEFAULT_REWARD_PRIOR_STD = 0.005
ALGORITHM_LABELS = {
    ALGORITHM_PSRL: "PSRL (Strens 2000)",
    ALGORITHM_UCBVI: "UCBVI-BF (Azar, Osband & Munos 2017)",
}


def _environment_options(settings: "ChartSettings | None") -> dict:
    if settings is None or settings.environment != ENVIRONMENT_RIVERSWIM:
        return {}
    return {"environment": ENVIRONMENT_RIVERSWIM, "river_swim": dict(settings.river_swim)}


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
    ):
        return True
    if (
        stochastic_reward is not None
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

FLAG_STATE_CHOICES = [
    ("Most visited (posterior-mean occupancy)", MOST_VISITED_FLAG_STATES),
    ("No flags (000)", 0),
    ("South flag (001)", 1),
    ("North flag (010)", 2),
    ("North + South (011)", 3),
    ("East flag (100)", 4),
    ("East + South (101)", 5),
    ("North + East (110)", 6),
    ("All flags (111)", 7),
]


class ChartSettings:
    """Per-browser-session UI settings shared by every handler (charts and environment choice)."""

    def __init__(
        self, reward: bool = True, movement: bool = False, interval: int = 10,
        expected: bool = True, trajectory: bool = True,
        environment: str = ENVIRONMENT_DEARDEN, river_swim: dict | None = None,
    ):
        self.reward = reward
        self.movement = movement
        self.interval = interval
        self.expected = expected
        self.trajectory = trajectory
        self.environment = environment
        self.river_swim = dict(river_swim or {})
        self.lock = RLock()

    def __deepcopy__(self, memo):
        copied = ChartSettings(
            self.reward, self.movement, self.interval, self.expected, self.trajectory,
            self.environment, self.river_swim,
        )
        memo[id(self)] = copied
        return copied


def _chart_lock(settings: ChartSettings | None):
    return settings.lock if settings is not None else nullcontext()


def set_environment(
    settings: ChartSettings,
    environment: str,
    n_states: float,
    p_right: float,
    reward_left: float,
    reward_right: float,
    river_mode: str = "Continuing",
    neighbors_only: bool = False,
):
    """Store the environment choice and return the matching control visibility."""
    with settings.lock:
        settings.environment = environment
        settings.river_swim = {
            "n_states": int(n_states),
            "p_right": float(p_right),
            "reward_left": float(reward_left),
            "reward_right": float(reward_right),
            "episodic": river_mode == "Episodic",
            "neighbors_only": bool(neighbors_only),
        }
    river = environment == ENVIRONMENT_RIVERSWIM
    return (
        gr.update(visible=river),
        *(gr.update(visible=not river) for _ in range(5)),
    )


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


def _flag_state_description(flag_state: int) -> str:
    if flag_state == MOST_VISITED_FLAG_STATES:
        return (
            "per-cell most-visited flag states under posterior-mean DP occupancy "
            "(ties use 000)"
        )
    return f"flag mask {flag_state:03b}"

def _wall_probability_summary(session: dict) -> str:
    count = int(session.get("wall_transition_probability_count", 0))
    if count == 0:
        return "Wall-transition probability: no training decisions measured."
    sampled_mean = (
        session["wall_transition_probability_sampled_sum"] / count
    )
    posterior_mean = (
        session["wall_transition_probability_posterior_sum"] / count
    )
    return (
        f"Wall-transition P on chosen state-action pairs: sampled-model mean "
        f"{sampled_mean:.2%}, posterior mean {posterior_mean:.2%} (n={count:,})."
    )

def _greedy_wall_attempt_summary(session: dict) -> str:
    attempts, actions, proportion = _greedy_wall_attempt_statistics(session)
    if proportion is None:
        return (
            "Greedy commands targeting internal wall cells before slip: "
            "no actions measured."
        )
    return (
        f"Greedy commands targeting internal wall cells before slip: "
        f"{attempts:,}/{actions:,} "
        f"({proportion:.2%})."
    )

def _wall_statistics_suffix(session: dict) -> str:
    if not session.get("include_wall_states", False):
        return ""
    return (
        f" | {_wall_probability_summary(session)} | "
        f"{_greedy_wall_attempt_summary(session)}"
    )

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

def reset_agent(
    gamma: float,
    posterior_model: str,
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    reward_prior_std: float,
    zero_reward_probability: float,
    episode_step_limit: int,
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
    alpha_shared: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
    alpha_specific: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
    proper_reward_prior: bool = False,
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    big_maze: bool = False,
    algorithm: str = ALGORITHM_PSRL,
    ucbvi_bonus_scale: float = DEFAULT_BONUS_SCALE,
    stochastic_reward: bool | None = None,
    chart_settings: ChartSettings | None = None,
):
    new_session = init_session(
        gamma,
        neighbors_only=neighbors_only,
        include_wall_states=include_wall_states,
        episode_step_limit=episode_step_limit,
        reward_prior_std=reward_prior_std,
        zero_reward_probability=zero_reward_probability,
        posterior_model=posterior_model,
        transition_concentration=transition_concentration,
        alpha_shared=alpha_shared,
        alpha_specific=alpha_specific,
        proper_reward_prior=proper_reward_prior,
        reward_prior_kappa=reward_prior_kappa,
        big_maze=big_maze,
        algorithm=algorithm,
        ucbvi_bonus_scale=ucbvi_bonus_scale,
        stochastic_reward=stochastic_reward,
        **_environment_options(chart_settings),
    )
    with _chart_lock(chart_settings):
        combined_img, trajectory_img, learning_curve = _visible_charts(
            new_session, flag_state, chart_settings,
        )
        movement = _movement_chart(new_session["agent"], chart_settings)
    env = new_session["env"]
    environment_text = (
        f"RiverSwim ({env.n_states} states, p_right={env.p_right:g}, "
        f"rewards {env.reward_left:g}/{env.reward_right:g}, "
        f"episode timeout={new_session['episode_step_limit']} moves)"
        if new_session["environment"] == ENVIRONMENT_RIVERSWIM
        else "the Dearden Maze environment"
    )
    status = (
        f"Reset to {environment_text} using {ALGORITHM_LABELS[algorithm]}"
        f"{f' with the {posterior_model} posterior' if algorithm == ALGORITHM_PSRL else ''}: "
        + (
            ""
            if new_session["environment"] == ENVIRONMENT_RIVERSWIM
            else f"{env.rows}×{env.cols}, "
            f"{env.rows * env.cols - len(env.walls)} walkable locations, "
            "3 flags, 0.1 slip; "
        ) +
        f"gamma={float(gamma):g}, "
        f"reward prior sigma_0={float(reward_prior_std):g}, P(reward=0)={float(zero_reward_probability):.0%}, "
        f"reward model={'proper' if proper_reward_prior else 'legacy'}, "
        f"kappa_0={float(reward_prior_kappa):g}, "
        f"wall states={'included' if include_wall_states else 'excluded'}, "
        f"episode timeout={'off' if int(episode_step_limit) == 0 else f'{int(episode_step_limit)} moves'}, "
        f"{_flag_state_description(flag_state)}."
    )
    return (
        new_session,
        combined_img,
        trajectory_img,
        status,
        learning_curve,
        movement,
        new_session["reward_hypothesis_histogram"],
    )

def run_training(
    gamma: float,
    posterior_model: str,
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    reward_prior_std: float,
    zero_reward_probability: float,
    episode_step_limit: int,
    session: dict | None,
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
    alpha_shared: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
    alpha_specific: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
    proper_reward_prior: bool = False,
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    big_maze: bool = False,
    algorithm: str = ALGORITHM_PSRL,
    ucbvi_bonus_scale: float = DEFAULT_BONUS_SCALE,
    stochastic_reward: bool | None = None,
    chart_settings: ChartSettings | None = None,
):
    if (
        session is None
        or _algorithm_settings_changed(
            session, algorithm, ucbvi_bonus_scale, stochastic_reward, chart_settings,
        )
        or abs(session["gamma"] - float(gamma)) > 1e-9
        or session.get("posterior_model", "tabular") != posterior_model
        or session.get("transition_concentration", DEFAULT_TRANSITION_CONCENTRATION)
        != float(transition_concentration)
        or session.get("alpha_shared", PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED)
        != float(alpha_shared)
        or session.get("alpha_specific", PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC)
        != float(alpha_specific)
        or session.get("proper_reward_prior", False) != bool(proper_reward_prior)
        or session.get("reward_prior_kappa", DEFAULT_REWARD_PRIOR_KAPPA)
        != float(reward_prior_kappa)
        or session.get("neighbors_only", True) != bool(neighbors_only)
        or session.get("include_wall_states", False) != bool(include_wall_states)
        or session.get("big_maze", False) != bool(big_maze)
        or abs(
            session.get("reward_prior_std", DEFAULT_REWARD_PRIOR_STD)
            - float(reward_prior_std)
        )
        > 1e-12
        or abs(
            session.get("zero_reward_probability", DEFAULT_ZERO_REWARD_PROBABILITY)
            - float(zero_reward_probability)
        )
        > 1e-12
        or session.get(
            "episode_step_limit_setting",
            session.get("episode_step_limit", DEFAULT_EPISODE_STEP_LIMIT),
        ) != int(episode_step_limit)
    ):
        session = init_session(
            gamma,
            neighbors_only=neighbors_only,
            include_wall_states=include_wall_states,
            episode_step_limit=episode_step_limit,
            reward_prior_std=reward_prior_std,
            zero_reward_probability=zero_reward_probability,
            posterior_model=posterior_model,
            transition_concentration=transition_concentration,
            alpha_shared=alpha_shared,
            alpha_specific=alpha_specific,
            proper_reward_prior=proper_reward_prior,
            reward_prior_kappa=reward_prior_kappa,
            big_maze=big_maze,
            algorithm=algorithm,
            ucbvi_bonus_scale=ucbvi_bonus_scale,
            stochastic_reward=stochastic_reward,
            **_environment_options(chart_settings),
        )
        yield (session, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), None)

    while True:
        with _chart_lock(chart_settings):
            step_result = _advance_training_step(session)
            if step_result["episode_complete"]:
                session["reward_hypothesis_rewards"] = session["training_sampled_rewards"]
                total_observations = int(np.sum(session["agent"].r_counts))
                episode_count = len(session["episode_returns"])
                refresh = chart_settings is None or episode_count % chart_settings.interval == 0
                if refresh:
                    combined_img, trajectory_img, learning_curve = _visible_charts(
                        session, flag_state, chart_settings,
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
                status = (
                    f"Episode {episode_count} complete "
                    f"({step_result['completion_reason']}) | "
                    f"Episode moves: {step_result['episode_steps']}/"
                    f"{int(episode_step_limit) or 'no-limit'} | "
                    f"{_average_episode_duration_summary(session)} | "
                    f"Return: {session['episode_returns'][-1]:.2f} | "
                    f"Steps: {session['total_steps']:,} | "
                    f"Accumulated reward: {session['training_reward']:.2f} | "
                    f"Goals: {session['goals_reached']} | "
                    f"{total_observations:,} transitions observed"
                    f"{_wall_statistics_suffix(session)}"
                )
                output = (
                    session, combined_img, trajectory_img, status,
                    learning_curve, movement, histogram,
                )
        if step_result["episode_complete"]:
            yield output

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
        total_observations = int(np.sum(session["agent"].r_counts))
        status = (
            f"Training paused at step {session['total_steps']:,} | "
            f"Episode progress: {session['episode_steps']}/"
            f"{session.get('episode_step_limit', 0) or 'no-limit'} moves | "
            f"{_average_episode_duration_summary(session)} | "
            f"Accumulated reward: {session['training_reward']:.2f}; "
            f"{total_observations:,} transitions observed"
            f"{_wall_statistics_suffix(session)}"
        )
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
    gamma: float,
    posterior_model: str,
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    reward_prior_std: float,
    zero_reward_probability: float,
    episode_step_limit: int,
    session: dict | None,
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
    alpha_shared: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
    alpha_specific: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
    proper_reward_prior: bool = False,
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    big_maze: bool = False,
    algorithm: str = ALGORITHM_PSRL,
    ucbvi_bonus_scale: float = DEFAULT_BONUS_SCALE,
    stochastic_reward: bool | None = None,
    chart_settings: ChartSettings | None = None,
):
    if (
        session is None
        or _algorithm_settings_changed(
            session, algorithm, ucbvi_bonus_scale, stochastic_reward, chart_settings,
        )
        or abs(session["gamma"] - float(gamma)) > 1e-9
        or session.get("posterior_model", "tabular") != posterior_model
        or session.get("transition_concentration", DEFAULT_TRANSITION_CONCENTRATION)
        != float(transition_concentration)
        or session.get("alpha_shared", PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED)
        != float(alpha_shared)
        or session.get("alpha_specific", PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC)
        != float(alpha_specific)
        or session.get("proper_reward_prior", False) != bool(proper_reward_prior)
        or session.get("reward_prior_kappa", DEFAULT_REWARD_PRIOR_KAPPA)
        != float(reward_prior_kappa)
        or session.get("neighbors_only", True) != bool(neighbors_only)
        or session.get("include_wall_states", False) != bool(include_wall_states)
        or session.get("big_maze", False) != bool(big_maze)
        or abs(
            session.get("reward_prior_std", DEFAULT_REWARD_PRIOR_STD)
            - float(reward_prior_std)
        )
        > 1e-12
        or abs(
            session.get("zero_reward_probability", DEFAULT_ZERO_REWARD_PROBABILITY)
            - float(zero_reward_probability)
        )
        > 1e-12
        or session.get(
            "episode_step_limit_setting",
            session.get("episode_step_limit", DEFAULT_EPISODE_STEP_LIMIT),
        ) != int(episode_step_limit)
    ):
        session = init_session(
            gamma,
            neighbors_only=neighbors_only,
            include_wall_states=include_wall_states,
            episode_step_limit=episode_step_limit,
            reward_prior_std=reward_prior_std,
            zero_reward_probability=zero_reward_probability,
            posterior_model=posterior_model,
            transition_concentration=transition_concentration,
            alpha_shared=alpha_shared,
            alpha_specific=alpha_specific,
            proper_reward_prior=proper_reward_prior,
            reward_prior_kappa=reward_prior_kappa,
            big_maze=big_maze,
            algorithm=algorithm,
            ucbvi_bonus_scale=ucbvi_bonus_scale,
            stochastic_reward=stochastic_reward,
            **_environment_options(chart_settings),
        )

    agent = session["agent"]
    rng = session["rollout_rng"]
    policy_rng = session["policy_rng"]
    rollout_seed = int(rng.integers(0, 2**32 - 1))
    if session.get("environment", ENVIRONMENT_DEARDEN) == ENVIRONMENT_RIVERSWIM:
        rollout_env = make_river_swim(session["river_swim"], rollout_seed)
    else:
        rollout_env = DeardenMazeEnv(
            seed=rollout_seed,
            neighbors_only=neighbors_only,
            include_wall_states=include_wall_states,
            big_maze=big_maze,
            stochastic_reward=session.get("stochastic_reward", False),
        )
    trajectory = [rollout_env.pos]
    total_reward = 0.0
    rollout_steps = 0
    episode_moves = 0
    resample_interval = HYPOTHESIS_RESAMPLE_INTERVAL * rollout_env.scale
    steps_since_hypothesis = resample_interval
    q_table = None
    value_table = None
    completion_reason = ""

    while True:
        state = rollout_env.pos
        if q_table is None or steps_since_hypothesis >= resample_interval:
            initial_sample = q_table is None
            with _chart_lock(chart_settings):
                p_model, r_model, value_table, q_table = plan_hypothesis(agent, rng)
                steps_since_hypothesis = 0
                if initial_sample:
                    session["reward_hypothesis_rewards"] = r_model
                    histogram = _reward_chart(session, chart_settings)
            if initial_sample:
                yield (
                    session,
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    histogram,
                )

        s_idx = rollout_env.pos_to_idx(state)
        action = _noisy_greedy_action(q_table[s_idx], policy_rng)
        next_state, reward, goal_reached = rollout_env.step(action)
        total_reward += reward
        rollout_steps += 1
        payout = goal_reached
        if payout:
            episode_moves += 1
            if rollout_env.last_goal_state is not None:
                trajectory.append(rollout_env.last_goal_state)
            completion_reason = "reached goal"
            break
        trajectory.append(next_state)
        episode_moves += 1
        steps_since_hypothesis += 1
        if (
            session["episode_step_limit"] > 0
            and episode_moves >= session["episode_step_limit"]
            and not goal_reached
        ):
            completion_reason = "timed out"
            break

    with _chart_lock(chart_settings):
        session["trajectory_history"] = [
            {"trajectory": trajectory, "value_table": value_table.copy()}
        ]
        session["active_trajectory"] = []
        combined_img, trajectory_img, learning_curve = _visible_charts(
            session, flag_state, chart_settings,
        )
        movement = _movement_chart(agent, chart_settings)
        status = (
            f"Hypothesis rollout {completion_reason} after {episode_moves} moves "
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
    gamma: float,
    posterior_model: str,
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    reward_prior_std: float,
    zero_reward_probability: float,
    episode_step_limit: int,
    session: dict | None,
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
    alpha_shared: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
    alpha_specific: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
    proper_reward_prior: bool = False,
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    big_maze: bool = False,
    algorithm: str = ALGORITHM_PSRL,
    ucbvi_bonus_scale: float = DEFAULT_BONUS_SCALE,
    stochastic_reward: bool | None = None,
    chart_settings: ChartSettings | None = None,
):
    histogram = gr.skip()
    if (
        session is None
        or _algorithm_settings_changed(
            session, algorithm, ucbvi_bonus_scale, stochastic_reward, chart_settings,
        )
        or abs(session["gamma"] - float(gamma)) > 1e-9
        or session.get("posterior_model", "tabular") != posterior_model
        or session.get("transition_concentration", DEFAULT_TRANSITION_CONCENTRATION)
        != float(transition_concentration)
        or session.get("alpha_shared", PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED)
        != float(alpha_shared)
        or session.get("alpha_specific", PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC)
        != float(alpha_specific)
        or session.get("proper_reward_prior", False) != bool(proper_reward_prior)
        or session.get("reward_prior_kappa", DEFAULT_REWARD_PRIOR_KAPPA)
        != float(reward_prior_kappa)
        or session.get("neighbors_only", True) != bool(neighbors_only)
        or session.get("include_wall_states", False) != bool(include_wall_states)
        or session.get("big_maze", False) != bool(big_maze)
        or abs(
            session.get("reward_prior_std", DEFAULT_REWARD_PRIOR_STD)
            - float(reward_prior_std)
        )
        > 1e-12
        or abs(
            session.get("zero_reward_probability", DEFAULT_ZERO_REWARD_PROBABILITY)
            - float(zero_reward_probability)
        )
        > 1e-12
        or session.get(
            "episode_step_limit_setting",
            session.get("episode_step_limit", DEFAULT_EPISODE_STEP_LIMIT),
        ) != int(episode_step_limit)
    ):
        session = init_session(
            gamma,
            neighbors_only=neighbors_only,
            include_wall_states=include_wall_states,
            episode_step_limit=episode_step_limit,
            reward_prior_std=reward_prior_std,
            zero_reward_probability=zero_reward_probability,
            posterior_model=posterior_model,
            transition_concentration=transition_concentration,
            alpha_shared=alpha_shared,
            alpha_specific=alpha_specific,
            proper_reward_prior=proper_reward_prior,
            reward_prior_kappa=reward_prior_kappa,
            big_maze=big_maze,
            algorithm=algorithm,
            ucbvi_bonus_scale=ucbvi_bonus_scale,
            stochastic_reward=stochastic_reward,
            **_environment_options(chart_settings),
        )
        histogram = session["reward_hypothesis_histogram"]
    with _chart_lock(chart_settings):
        combined_img, trajectory_img, learning_curve = _visible_charts(
            session, flag_state, chart_settings,
        )
        return (
            session,
            combined_img,
            trajectory_img,
            f"Showing {_flag_state_description(flag_state)}.",
            learning_curve,
            _movement_chart(session["agent"], chart_settings),
            histogram,
        )


def select_reward_prior(
    gamma: float,
    posterior_model: str,
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    reward_prior_std: float,
    zero_reward_probability: float,
    episode_step_limit: int,
    session: dict | None,
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
    alpha_shared: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
    alpha_specific: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
    proper_reward_prior: bool = False,
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    big_maze: bool = False,
    algorithm: str = ALGORITHM_PSRL,
    ucbvi_bonus_scale: float = DEFAULT_BONUS_SCALE,
    stochastic_reward: bool | None = None,
    chart_settings: ChartSettings | None = None,
):
    if proper_reward_prior:
        reward_prior_std = (
            BIG_MAZE_DEFAULT_REWARD_PRIOR_STD if big_maze else PROPER_REWARD_PRIOR_STD
        )
        reward_prior_kappa = DEFAULT_REWARD_PRIOR_KAPPA
    result = update_flag_state(
        gamma, posterior_model, flag_state, neighbors_only, include_wall_states,
        reward_prior_std, zero_reward_probability, episode_step_limit, session,
        transition_concentration, alpha_shared, alpha_specific,
        proper_reward_prior, reward_prior_kappa, big_maze,
        algorithm, ucbvi_bonus_scale, stochastic_reward, chart_settings,
    )
    return (*result, reward_prior_std, reward_prior_kappa)


def select_big_maze(
    gamma: float,
    posterior_model: str,
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    reward_prior_std: float,
    zero_reward_probability: float,
    episode_step_limit: int,
    session: dict | None,
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
    alpha_shared: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
    alpha_specific: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
    proper_reward_prior: bool = False,
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    big_maze: bool = False,
    algorithm: str = ALGORITHM_PSRL,
    ucbvi_bonus_scale: float = DEFAULT_BONUS_SCALE,
    stochastic_reward: bool | None = None,
    standard_gamma: float | None = None,
    standard_reward_prior_std: float | None = None,
    chart_settings: ChartSettings | None = None,
):
    if big_maze:
        if session is None or not session.get("big_maze", False):
            standard_gamma = gamma
            gamma = BIG_MAZE_DEFAULT_GAMMA
            standard_reward_prior_std = reward_prior_std
            reward_prior_std = BIG_MAZE_DEFAULT_REWARD_PRIOR_STD
        neighbors_only = True
        if flag_state == MOST_VISITED_FLAG_STATES:
            flag_state = 0
    else:
        if standard_gamma is not None:
            gamma = standard_gamma
            standard_gamma = None
        if standard_reward_prior_std is not None:
            reward_prior_std = standard_reward_prior_std
            standard_reward_prior_std = None
    result = update_flag_state(
        gamma, posterior_model, flag_state, neighbors_only, include_wall_states,
        reward_prior_std, zero_reward_probability, episode_step_limit, session,
        transition_concentration, alpha_shared, alpha_specific,
        proper_reward_prior, reward_prior_kappa, big_maze,
        algorithm, ucbvi_bonus_scale, stochastic_reward, chart_settings,
    )
    choices = FLAG_STATE_CHOICES[1:] if big_maze else FLAG_STATE_CHOICES
    return (
        *result,
        gr.update(value=neighbors_only, interactive=not big_maze),
        gr.update(choices=choices, value=flag_state),
        gamma,
        standard_gamma,
        reward_prior_std,
        standard_reward_prior_std,
        stochastic_reward,
    )
