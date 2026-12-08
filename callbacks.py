from __future__ import annotations

import gradio as gr
import numpy as np

from bayesian_dp import DEFAULT_REWARD_PRIOR_STD, DEFAULT_ZERO_REWARD_PROBABILITY
from environment import DeardenMazeEnv
from rendering import (
    DEFAULT_COLORMAP,
    MOST_VISITED_FLAG_STATES,
    _render_current_charts,
    render_observed_movement_heatmaps,
)
from training import (
    DEFAULT_EPISODE_STEP_LIMIT,
    HYPOTHESIS_RESAMPLE_INTERVAL,
    _average_episode_duration_statistics,
    _advance_training_step,
    _greedy_wall_attempt_statistics,
    init_session,
)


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
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    zero_reward_probability: float,
    reward_prior_std: float,
    episode_step_limit: int,
):
    new_session = init_session(
        gamma,
        neighbors_only=neighbors_only,
        include_wall_states=include_wall_states,
        zero_reward_probability=zero_reward_probability,
        episode_step_limit=episode_step_limit,
        reward_prior_std=reward_prior_std,
    )
    combined_img, trajectory_img, learning_curve = _render_current_charts(
        new_session,
        DEFAULT_COLORMAP,
        flag_state,
    )
    status = (
        f"Reset to the Dearden Maze environment: 33 walkable locations, 3 flags, 0.1 slip; "
        f"gamma={float(gamma):g}, P(reward=0)={zero_reward_probability:.0%}, "
        f"reward prior sigma_0={float(reward_prior_std):g}, "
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
        render_observed_movement_heatmaps(new_session["agent"]),
    )

def run_training(
    gamma: float,
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    zero_reward_probability: float,
    reward_prior_std: float,
    episode_step_limit: int,
    session: dict | None,
):
    if (
        session is None
        or abs(session["gamma"] - float(gamma)) > 1e-9
        or session.get("neighbors_only", True) != bool(neighbors_only)
        or session.get("include_wall_states", False) != bool(include_wall_states)
        or abs(
            session.get(
                "zero_reward_probability",
                DEFAULT_ZERO_REWARD_PROBABILITY,
            )
            - float(zero_reward_probability)
        )
        > 1e-12
        or abs(
            session.get("reward_prior_std", DEFAULT_REWARD_PRIOR_STD)
            - float(reward_prior_std)
        )
        > 1e-12
        or session.get("episode_step_limit", DEFAULT_EPISODE_STEP_LIMIT)
        != int(episode_step_limit)
    ):
        session = init_session(
            gamma,
            neighbors_only=neighbors_only,
            include_wall_states=include_wall_states,
            zero_reward_probability=zero_reward_probability,
            episode_step_limit=episode_step_limit,
            reward_prior_std=reward_prior_std,
        )

    while True:
        step_result = _advance_training_step(session)
        if step_result["episode_complete"]:
            combined_img, trajectory_img, learning_curve = _render_current_charts(
                session,
                DEFAULT_COLORMAP,
                flag_state,
            )
            total_observations = int(np.sum(session["agent"].r_counts))
            episode_count = len(session["episode_returns"])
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
            yield (
                session,
                combined_img,
                trajectory_img,
                status,
                learning_curve,
                render_observed_movement_heatmaps(session["agent"]),
            )

def stop_training(session: dict | None):
    if session is None:
        return (
            session,
            gr.skip(),
            gr.skip(),
            "No training session is available to stop.",
            gr.skip(),
            gr.skip(),
        )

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
        render_observed_movement_heatmaps(session["agent"]),
    )

def run_rollout(
    gamma: float,
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    zero_reward_probability: float,
    reward_prior_std: float,
    episode_step_limit: int,
    session: dict | None,
):
    if (
        session is None
        or abs(session["gamma"] - float(gamma)) > 1e-9
        or session.get("neighbors_only", True) != bool(neighbors_only)
        or session.get("include_wall_states", False) != bool(include_wall_states)
        or abs(
            session.get(
                "zero_reward_probability",
                DEFAULT_ZERO_REWARD_PROBABILITY,
            )
            - float(zero_reward_probability)
        )
        > 1e-12
        or abs(
            session.get("reward_prior_std", DEFAULT_REWARD_PRIOR_STD)
            - float(reward_prior_std)
        )
        > 1e-12
        or session.get("episode_step_limit", DEFAULT_EPISODE_STEP_LIMIT)
        != int(episode_step_limit)
    ):
        session = init_session(
            gamma,
            neighbors_only=neighbors_only,
            include_wall_states=include_wall_states,
            zero_reward_probability=zero_reward_probability,
            episode_step_limit=episode_step_limit,
            reward_prior_std=reward_prior_std,
        )

    agent = session["agent"]
    rng = session["rollout_rng"]
    rollout_env = DeardenMazeEnv(
        seed=int(rng.integers(0, 2**32 - 1)),
        neighbors_only=neighbors_only,
        include_wall_states=include_wall_states,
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
        next_state, reward, goal_reached = rollout_env.step(action)
        total_reward += reward
        rollout_steps += 1
        payout = goal_reached
        if payout:
            episode_moves += 1
            if rollout_env.last_goal_state is not None:
                trajectory.append(rollout_env.last_goal_state)
            session["trajectory_history"] = [
                {"trajectory": trajectory, "value_table": value_table.copy()}
            ]
            completion_reason = "reached goal"
            break
        trajectory.append(next_state)
        episode_moves += 1
        steps_since_hypothesis += 1
        if (
            int(episode_step_limit) > 0
            and episode_moves >= int(episode_step_limit)
            and not goal_reached
        ):
            session["trajectory_history"] = [
                {"trajectory": trajectory, "value_table": value_table.copy()}
            ]
            completion_reason = "timed out"
            break

    session["active_trajectory"] = []
    combined_img, trajectory_img, learning_curve = _render_current_charts(
        session,
        DEFAULT_COLORMAP,
        flag_state,
    )
    status = (
        f"Hypothesis rollout {completion_reason} after {episode_moves} moves "
        f"({rollout_steps} environment steps) | "
        f"Reward: {total_reward:.2f}"
    )
    return (
        session,
        combined_img,
        trajectory_img,
        status,
        learning_curve,
        render_observed_movement_heatmaps(agent),
    )

def update_flag_state(
    gamma: float,
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    zero_reward_probability: float,
    reward_prior_std: float,
    episode_step_limit: int,
    session: dict | None,
):
    if (
        session is None
        or abs(session["gamma"] - float(gamma)) > 1e-9
        or session.get("neighbors_only", True) != bool(neighbors_only)
        or session.get("include_wall_states", False) != bool(include_wall_states)
        or abs(
            session.get(
                "zero_reward_probability",
                DEFAULT_ZERO_REWARD_PROBABILITY,
            )
            - float(zero_reward_probability)
        )
        > 1e-12
        or abs(
            session.get("reward_prior_std", DEFAULT_REWARD_PRIOR_STD)
            - float(reward_prior_std)
        )
        > 1e-12
        or session.get("episode_step_limit", DEFAULT_EPISODE_STEP_LIMIT)
        != int(episode_step_limit)
    ):
        session = init_session(
            gamma,
            neighbors_only=neighbors_only,
            include_wall_states=include_wall_states,
            zero_reward_probability=zero_reward_probability,
            episode_step_limit=episode_step_limit,
            reward_prior_std=reward_prior_std,
        )
    combined_img, trajectory_img, learning_curve = _render_current_charts(
        session,
        DEFAULT_COLORMAP,
        flag_state,
    )
    return (
        session,
        combined_img,
        trajectory_img,
        f"Showing {_flag_state_description(flag_state)}.",
        learning_curve,
        render_observed_movement_heatmaps(session["agent"]),
    )

def switch_to_v2(
    flag_state: int,
    neighbors_only: bool,
    include_wall_states: bool,
    reward_prior_std: float,
    episode_step_limit: int,
    session: dict | None,
):
    gamma = 0.98
    zero_reward_probability = 0.99
    updated = update_flag_state(
        gamma,
        flag_state,
        neighbors_only,
        include_wall_states,
        zero_reward_probability,
        reward_prior_std,
        episode_step_limit,
        session,
    )
    return gamma, zero_reward_probability, *updated
