from __future__ import annotations

import numpy as np

from bayesian_dp import (
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_ZERO_REWARD_PROBABILITY,
    StrensBayesianDP,
)
from environment import DeardenMazeEnv
from rendering import MAX_DISPLAYED_TRAJECTORIES

HYPOTHESIS_RESAMPLE_INTERVAL = 24
DEFAULT_EPISODE_STEP_LIMIT = 0


def init_session(
    gamma: float = 0.99,
    seed: int = 7,
    neighbors_only: bool = True,
    zero_reward_probability: float = DEFAULT_ZERO_REWARD_PROBABILITY,
    episode_step_limit: int = DEFAULT_EPISODE_STEP_LIMIT,
    reward_prior_std: float = DEFAULT_REWARD_PRIOR_STD,
    include_wall_states: bool = False,
):
    env = DeardenMazeEnv(
        slip_prob=0.1,
        seed=seed,
        neighbors_only=neighbors_only,
        include_wall_states=include_wall_states,
    )
    agent = StrensBayesianDP(
        env=env,
        gamma=float(gamma),
        zero_reward_probability=zero_reward_probability,
        reward_prior_std=reward_prior_std,
    )
    env.reset()
    return {
        "env": env,
        "agent": agent,
        "rng": np.random.default_rng(seed),
        "rollout_rng": np.random.default_rng(seed + 1),
        "gamma": float(gamma),
        "neighbors_only": bool(neighbors_only),
        "include_wall_states": bool(include_wall_states),
        "zero_reward_probability": float(zero_reward_probability),
        "reward_prior_std": float(reward_prior_std),
        "episode_step_limit": int(episode_step_limit),
        "total_steps": 0,
        "training_reward": 0.0,
        "episode_returns": [],
        "episode_lengths": [],
        "completed_episode_steps_total": 0,
        "goals_reached": 0,
        "episode_steps": 0,
        "trajectory_history": [],
        "active_trajectory": [env.start_state],
        "steps_since_hypothesis": HYPOTHESIS_RESAMPLE_INTERVAL,
        "hypothesis_q_table": None,
        "hypothesis_value_table": None,
        "hypothesis_wall_probabilities": None,
        "wall_transition_probability_sampled_sum": 0.0,
        "wall_transition_probability_posterior_sum": 0.0,
        "wall_transition_probability_count": 0,
        "last_wall_transition_probability_sampled": 0.0,
        "last_wall_transition_probability_posterior": 0.0,
        "greedy_action_count": 0,
        "greedy_wall_attempt_count": 0,
        "hypothetical_reward_contributions": {
            "into_wall": 0.0,
            "between_walls": 0.0,
            "out_of_wall": 0.0,
            "non_wall_to_non_wall": 0.0,
        },
        "hypothetical_reward_hypothesis_count": 0,
        "current_q_table": None,
        "current_value_table": None,
    }


def _greedy_wall_attempt_statistics(
    session: dict,
) -> tuple[int, int, float | None]:
    action_count = int(session["greedy_action_count"])
    wall_attempt_count = int(session["greedy_wall_attempt_count"])
    proportion = wall_attempt_count / action_count if action_count else None
    return wall_attempt_count, action_count, proportion


def _average_episode_duration_statistics(
    session: dict,
) -> tuple[int, float | None]:
    completed_episodes = len(session["episode_returns"])
    if completed_episodes == 0:
        return 0, None

    completed_steps = session.get("completed_episode_steps_total")
    if completed_steps is None:
        return completed_episodes, None
    return completed_episodes, completed_steps / completed_episodes


def _advance_training_step(session: dict) -> dict:
    env = session["env"]
    agent = session["agent"]
    rng = session["rng"]
    trajectory = session["active_trajectory"]
    q_table = session["hypothesis_q_table"]
    value_table = session["hypothesis_value_table"]
    wall_probabilities = session.get("hypothesis_wall_probabilities")
    steps_since_hypothesis = session["steps_since_hypothesis"]
    episode_steps = session["episode_steps"]

    state = env.pos
    if (
        q_table is None
        or wall_probabilities is None
        or steps_since_hypothesis >= HYPOTHESIS_RESAMPLE_INTERVAL
    ):
        p_model, r_model = agent.sample_mdp(rng)
        contributions = agent.sampled_reward_contributions_by_wall_transition(
            p_model,
            r_model,
        )
        for category, contribution in contributions.items():
            session["hypothetical_reward_contributions"][category] += contribution
        session["hypothetical_reward_hypothesis_count"] += 1
        value_table, q_table = agent.solve_dp(p_model, r_model)
        wall_probabilities = agent.wall_transition_probabilities(p_model)
        steps_since_hypothesis = 0

    state_index = env.pos_to_idx(state)
    action = int(np.argmax(q_table[state_index]))
    greedy_wall_attempt = env.would_action_hit_wall(state, action)
    session["greedy_action_count"] += 1
    if greedy_wall_attempt:
        session["greedy_wall_attempt_count"] += 1
    sampled_wall_probability = float(wall_probabilities[state_index, action])
    posterior_wall_probability = agent.posterior_mean_wall_transition_probability(
        state_index,
        action,
    )
    next_state, reward, goal_reached = env.step(action)
    agent.update_model(state, action, next_state, reward, goal_reached)
    session["wall_transition_probability_sampled_sum"] += sampled_wall_probability
    session["wall_transition_probability_posterior_sum"] += posterior_wall_probability
    session["wall_transition_probability_count"] += 1
    session["last_wall_transition_probability_sampled"] = sampled_wall_probability
    session["last_wall_transition_probability_posterior"] = posterior_wall_probability

    completed_episode = False
    completed_episode_steps = 0
    completion_reason = ""
    if goal_reached:
        completed_episode = True
        completed_episode_steps = episode_steps + 1
        session["episode_returns"].append(reward)
        session["goals_reached"] += 1
        if env.last_goal_state is not None:
            trajectory.append(env.last_goal_state)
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
        completion_reason = "goal"
    else:
        trajectory.append(next_state)
        episode_steps += 1
        steps_since_hypothesis += 1
        episode_step_limit = session["episode_step_limit"]
        if (
            episode_step_limit > 0
            and episode_steps >= episode_step_limit
        ):
            completed_episode = True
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
            completion_reason = f"{episode_step_limit}-step timeout"

    if completed_episode:
        session["completed_episode_steps_total"] += completed_episode_steps
        session["episode_lengths"].append(completed_episode_steps)

    session["training_reward"] += reward
    session["total_steps"] += 1
    session["active_trajectory"] = trajectory
    session["hypothesis_q_table"] = q_table
    session["hypothesis_value_table"] = value_table
    session["hypothesis_wall_probabilities"] = wall_probabilities
    session["steps_since_hypothesis"] = steps_since_hypothesis
    session["episode_steps"] = episode_steps
    return {
        "episode_complete": completed_episode,
        "episode_steps": completed_episode_steps,
        "completion_reason": completion_reason,
        "reward": reward,
        "sampled_wall_transition_probability": sampled_wall_probability,
        "posterior_wall_transition_probability": posterior_wall_probability,
        "greedy_wall_attempt": greedy_wall_attempt,
    }
