from __future__ import annotations

from contextlib import nullcontext

import numpy as np

from algorithms.modelfree import ModelFreeAgent
from algorithms.ucbvi import UCBVIAgent
from environments.dearden_maze import DeardenMazeEnv
from training.session import (
    DEFAULT_RESAMPLING_THRESHOLD,
    ENVIRONMENT_DEARDEN,
    ENVIRONMENT_OCEANSWIM,
    ENVIRONMENT_RIVERSWIM,
    HYPOTHESIS_RESAMPLE_INTERVAL,
    Q_VALUE_NOISE_STD,
    RESAMPLING_BOSS_ORIGINAL,
    RESAMPLING_COUNT_THRESHOLD,
    RESAMPLING_FIXED_INTERVAL,
    make_ocean_swim,
    make_river_swim,
)
from visualization.rendering import MAX_DISPLAYED_TRAJECTORIES


def plan_hypothesis(
    agent,
    rng: np.random.Generator,
    posterior_samples: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (p_model, r_model, value_table, q_table) for the acting policy.

    PSRL can plan over one or several sampled action sets; UCBVI uses its
    empirical model with exploration bonuses.
    """
    p_model, r_model = agent.sample_mdp(rng)
    if isinstance(agent, (UCBVIAgent, ModelFreeAgent)):
        value_table, q_table = agent.optimistic_values()
    elif posterior_samples == 1:
        value_table, q_table = agent.solve_dp(p_model, r_model)
    else:
        sampled_models = [(p_model, r_model)] + [
            agent.sample_mdp(rng) for _ in range(posterior_samples - 1)
        ]
        p_augmented = np.concatenate(
            [sampled_p for sampled_p, _ in sampled_models],
            axis=1,
        )
        r_augmented = np.concatenate(
            [sampled_r for _, sampled_r in sampled_models],
            axis=1,
        )
        successors = np.tile(agent.effect_successors, (1, posterior_samples, 1))
        value_table, q_table = agent.solve_dp(
            p_augmented,
            r_augmented,
            successors=successors,
        )
    return p_model, r_model, value_table, q_table


def hypothesis_rollout(
    session: dict,
    neighbors_only: bool,
    include_wall_states: bool,
    big_maze: bool,
    plan_lock=nullcontext,
):
    """Roll out one episode on a sampled hypothesis, independent of any UI.

    Yields the first sampled reward model once, then returns a result dict
    (via StopIteration.value) with the trajectory, value table, reward,
    step counts and completion reason. ``plan_lock`` guards each planning call.
    """
    agent = session["agent"]
    rng = session["rollout_rng"]
    policy_rng = session["policy_rng"]
    rollout_seed = int(rng.integers(0, 2**32 - 1))
    if session.get("environment", ENVIRONMENT_DEARDEN) == ENVIRONMENT_RIVERSWIM:
        rollout_env = make_river_swim(session["river_swim"], rollout_seed)
    elif session.get("environment") == ENVIRONMENT_OCEANSWIM:
        rollout_env = make_ocean_swim(
            session["ocean_swim"], rollout_seed, neighbors_only,
            session["transition_concentration"], session["reward_prior_std"],
            session["zero_reward_probability"], session["proper_reward_prior"],
            session["reward_prior_kappa"],
        )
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
    posterior_samples = session.get("posterior_samples", 1)
    resampling_strategy = session.get(
        "resampling_strategy", RESAMPLING_FIXED_INTERVAL
    )
    resampling_threshold = session.get(
        "resampling_threshold", DEFAULT_RESAMPLING_THRESHOLD
    )
    visits_since_resample = np.zeros_like(agent.r_counts, dtype=np.int64)
    q_table = None
    value_table = None
    completion_reason = ""

    while True:
        state = rollout_env.pos
        if q_table is None:
            resample = True
        elif resampling_strategy == RESAMPLING_BOSS_ORIGINAL:
            resample = False  # rollouts do not learn, so no pair becomes known
        elif resampling_strategy == RESAMPLING_COUNT_THRESHOLD:
            resample = bool(np.any(visits_since_resample >= resampling_threshold))
        else:
            resample = steps_since_hypothesis >= resample_interval
        if resample:
            initial_sample = q_table is None
            with plan_lock():
                _, r_model, value_table, q_table = plan_hypothesis(
                    agent, rng, posterior_samples
                )
                steps_since_hypothesis = 0
                visits_since_resample.fill(0)
            if initial_sample:
                yield r_model

        s_idx = rollout_env.pos_to_idx(state)
        planned_action = _noisy_greedy_action(q_table[s_idx], policy_rng)
        action = planned_action % rollout_env.act_dim
        visits_since_resample[s_idx, action] += 1
        next_state, reward, goal_reached = rollout_env.step(action)
        total_reward += reward
        rollout_steps += 1
        if goal_reached:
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
        ):
            completion_reason = "timed out"
            break

    return {
        "trajectory": trajectory,
        "value_table": value_table,
        "total_reward": total_reward,
        "rollout_steps": rollout_steps,
        "episode_moves": episode_moves,
        "completion_reason": completion_reason,
    }


def _noisy_greedy_action(
    q_values: np.ndarray,
    rng: np.random.Generator,
) -> int:
    noisy_q_values = q_values + rng.normal(
        0.0,
        Q_VALUE_NOISE_STD,
        size=q_values.shape,
    )
    return int(np.argmax(noisy_q_values))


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
    policy_rng = session["policy_rng"]
    trajectory = session["active_trajectory"]
    q_table = session["hypothesis_q_table"]
    value_table = session["hypothesis_value_table"]
    steps_since_hypothesis = session["steps_since_hypothesis"]
    resample_interval = HYPOTHESIS_RESAMPLE_INTERVAL * env.scale
    episode_steps = session["episode_steps"]

    state = env.pos
    resampling_strategy = session.get(
        "resampling_strategy", RESAMPLING_FIXED_INTERVAL
    )
    if q_table is None:
        resample = True
    elif resampling_strategy == RESAMPLING_BOSS_ORIGINAL:
        resample = bool(session.get("boss_resample_pending", False))
    elif resampling_strategy == RESAMPLING_COUNT_THRESHOLD:
        baseline = session.get(
            "resampling_count_baseline", np.zeros_like(agent.r_counts)
        )
        count_delta = agent.r_counts - baseline
        resample = bool(
            np.any(
                count_delta
                >= session.get("resampling_threshold", DEFAULT_RESAMPLING_THRESHOLD)
            )
        )
    else:
        resample = steps_since_hypothesis >= resample_interval
    if resample:
        _, r_model, value_table, q_table = plan_hypothesis(
            agent, rng, session.get("posterior_samples", 1)
        )
        session["training_sampled_rewards"] = r_model
        if resampling_strategy == RESAMPLING_COUNT_THRESHOLD:
            session["resampling_count_baseline"] = agent.r_counts.copy()
        session["boss_resample_pending"] = False
        steps_since_hypothesis = 0

    state_index = env.pos_to_idx(state)
    planned_action = _noisy_greedy_action(q_table[state_index], policy_rng)
    action = planned_action % env.act_dim
    if policy_rng.random() < getattr(agent, "exploration_epsilon", 0.0):
        action = int(policy_rng.integers(env.act_dim))
    next_state, reward, goal_reached = env.step(action)
    expected_reward = float(env.last_expected_reward)
    session["episode_reward_sum"] = session.get("episode_reward_sum", 0.0) + reward
    session["episode_expected_sum"] = session.get("episode_expected_sum", 0.0) + expected_reward
    if resampling_strategy == RESAMPLING_BOSS_ORIGINAL:
        # BOSS as published: a pair's posterior is frozen once it has B observations,
        # and the sampled model set is redrawn only when a pair becomes known.
        threshold = session.get("resampling_threshold", DEFAULT_RESAMPLING_THRESHOLD)
        if agent.r_counts[state_index, action] >= threshold:
            session["boss_ignored_observations"] = (
                session.get("boss_ignored_observations", 0) + 1
            )
        else:
            agent.update_model(state, action, next_state, reward, goal_reached)
            if agent.r_counts[state_index, action] >= threshold:
                session["boss_resample_pending"] = True
    else:
        agent.update_model(state, action, next_state, reward, goal_reached)

    completed_episode = False
    completed_episode_steps = 0
    completion_reason = ""
    if goal_reached:
        completed_episode = True
        completed_episode_steps = episode_steps + 1
        session["episode_returns"].append(session["episode_reward_sum"])
        session.setdefault("episode_expected_returns", []).append(
            session["episode_expected_sum"]
        )
        session["episode_reward_sum"] = session["episode_expected_sum"] = 0.0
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
        if resampling_strategy == RESAMPLING_FIXED_INTERVAL:
            q_table = None
            value_table = None
            steps_since_hypothesis = resample_interval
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
            session["episode_returns"].append(session["episode_reward_sum"])
            session.setdefault("episode_expected_returns", []).append(
                session["episode_expected_sum"]
            )
            session["episode_reward_sum"] = session["episode_expected_sum"] = 0.0
            session["trajectory_history"].append(
                {
                    "trajectory": trajectory,
                    "value_table": value_table.copy(),
                }
            )
            session["trajectory_history"] = session["trajectory_history"][
                -MAX_DISPLAYED_TRAJECTORIES:
            ]
            episode_steps = 0
            if session.get("continuing"):
                # no environment reset: the block only delimits reporting
                trajectory = [env.pos]
                completion_reason = f"{episode_step_limit}-step block"
            else:
                env.reset()
                trajectory = [env.start_state]
                if resampling_strategy == RESAMPLING_FIXED_INTERVAL:
                    q_table = None
                    value_table = None
                    steps_since_hypothesis = resample_interval
                completion_reason = f"{episode_step_limit}-step timeout"

    if completed_episode:
        session["completed_episode_steps_total"] += completed_episode_steps
        session["episode_lengths"].append(completed_episode_steps)

    session["training_reward"] += reward
    session["total_steps"] += 1
    session["active_trajectory"] = trajectory
    session["hypothesis_q_table"] = q_table
    session["hypothesis_value_table"] = value_table
    session["steps_since_hypothesis"] = steps_since_hypothesis
    session["episode_steps"] = episode_steps
    return {
        "episode_complete": completed_episode,
        "episode_steps": completed_episode_steps,
        "completion_reason": completion_reason,
        "reward": reward,
        "expected_reward": expected_reward,
    }
