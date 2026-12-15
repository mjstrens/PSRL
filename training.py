from __future__ import annotations

import math
import numpy as np

from bayesian_dp import (
    DEFAULT_REWARD_PRIOR_KAPPA,
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_TRANSITION_CONCENTRATION,
    DEFAULT_ZERO_REWARD_PROBABILITY,
    StrensBayesianDP,
)
from environment import DeardenMazeEnv
from pooled_mdp import PooledStrensBayesianDP
from riverswim import RiverSwimEnv
from rendering import MAX_DISPLAYED_TRAJECTORIES
from modelfree import MODEL_FREE_AGENTS, ModelFreeAgent
from ucbvi import DEFAULT_BONUS_SCALE, UCBVIAgent, resolve_bonus_scale

HYPOTHESIS_RESAMPLE_INTERVAL = 24
DEFAULT_EPISODE_STEP_LIMIT = 0
Q_VALUE_NOISE_STD = 1e-6
ALGORITHM_PSRL = "psrl"
ALGORITHM_UCBVI = "ucbvi"
ENVIRONMENT_DEARDEN = "dearden"
ENVIRONMENT_RIVERSWIM = "riverswim"
RIVERSWIM_EPISODE_STEPS = 20  # reporting block length when there is no reset


def riverswim_episode_steps(n_states: int) -> int:
    """Episodic timeout that gives 20 steps at the paper's six states."""
    return 8 + 2 * int(n_states)


def make_river_swim(params: dict | None, seed: int) -> RiverSwimEnv:
    env_params = {k: v for k, v in (params or {}).items() if k != "episodic"}
    return RiverSwimEnv(seed=seed, **env_params)


def plan_hypothesis(
    agent,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (p_model, r_model, value_table, q_table) for the acting policy.

    PSRL samples an MDP from its posterior and solves it; UCBVI plans on its
    empirical model with exploration bonuses.
    """
    p_model, r_model = agent.sample_mdp(rng)
    if isinstance(agent, (UCBVIAgent, ModelFreeAgent)):
        value_table, q_table = agent.optimistic_values()
    else:
        value_table, q_table = agent.solve_dp(p_model, r_model)
    return p_model, r_model, value_table, q_table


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


def init_session(
    gamma: float = 0.99,
    seed: int = 7,
    neighbors_only: bool = True,
    episode_step_limit: int = DEFAULT_EPISODE_STEP_LIMIT,
    reward_prior_std: float = DEFAULT_REWARD_PRIOR_STD,
    zero_reward_probability: float = DEFAULT_ZERO_REWARD_PROBABILITY,
    include_wall_states: bool = False,
    posterior_model: str = "tabular",
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
    alpha_shared: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
    alpha_specific: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
    proper_reward_prior: bool = False,
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    big_maze: bool = False,
    algorithm: str = ALGORITHM_PSRL,
    ucbvi_bonus_scale: float = DEFAULT_BONUS_SCALE,
    stochastic_reward: bool | None = None,
    environment: str = ENVIRONMENT_DEARDEN,
    river_swim: dict | None = None,
):
    if algorithm not in (ALGORITHM_PSRL, ALGORITHM_UCBVI, *MODEL_FREE_AGENTS):
        raise ValueError(f"Unknown algorithm: {algorithm}")
    for name, value in (
        ("transition_concentration", transition_concentration),
        ("alpha_shared", alpha_shared),
        ("alpha_specific", alpha_specific),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be greater than 0.")
    env = None
    requested_step_limit = int(episode_step_limit)
    if environment == ENVIRONMENT_RIVERSWIM:
        env = make_river_swim(river_swim, seed)
        river_episodic = bool((river_swim or {}).get("episodic", False))
        if not river_episodic:
            episode_step_limit = RIVERSWIM_EPISODE_STEPS
        elif episode_step_limit == 0:
            episode_step_limit = riverswim_episode_steps(env.n_states)
        include_wall_states = False
    elif environment == ENVIRONMENT_DEARDEN:
        env = DeardenMazeEnv(
            slip_prob=0.1,
            seed=seed,
            neighbors_only=neighbors_only,
            include_wall_states=include_wall_states,
            big_maze=big_maze,
            stochastic_reward=stochastic_reward,
        )
    else:
        raise ValueError(f"Unknown environment: {environment}")
    agent_options = {
        "env": env,
        "gamma": float(gamma),
        "reward_prior_std": reward_prior_std,
        "zero_reward_probability": zero_reward_probability,
        "proper_reward_prior": proper_reward_prior,
        "reward_prior_kappa": reward_prior_kappa,
    }
    if algorithm in MODEL_FREE_AGENTS:
        agent = MODEL_FREE_AGENTS[algorithm](env, gamma=float(gamma), seed=seed + 3)
    elif algorithm == ALGORITHM_UCBVI:
        agent = UCBVIAgent(
            env,
            gamma=float(gamma),
            bonus_scale_factor=resolve_bonus_scale(ucbvi_bonus_scale),
            seed=seed + 3,
        )
    elif posterior_model == "tabular":
        agent = StrensBayesianDP(
            **agent_options,
            transition_concentration=transition_concentration,
        )
    elif posterior_model == "pooled":
        agent = PooledStrensBayesianDP(
            **agent_options,
            alpha_shared=alpha_shared,
            alpha_specific=alpha_specific,
        )
    else:
        raise ValueError(f"Unknown posterior model: {posterior_model}")
    env.reset()
    return {
        "env": env,
        "agent": agent,
        "rng": np.random.default_rng(seed),
        "rollout_rng": np.random.default_rng(seed + 1),
        "policy_rng": np.random.default_rng(seed + 2),
        "gamma": float(gamma),
        "neighbors_only": bool(neighbors_only),
        "include_wall_states": bool(include_wall_states),
        "big_maze": bool(big_maze),
        "environment": environment,
        "river_swim": dict(river_swim or {}),
        "stochastic_reward": env.stochastic_reward,
        "posterior_model": posterior_model,
        "algorithm": algorithm,
        "ucbvi_bonus_scale": resolve_bonus_scale(ucbvi_bonus_scale),
        "transition_concentration": float(transition_concentration),
        "alpha_shared": float(alpha_shared),
        "alpha_specific": float(alpha_specific),
        "reward_prior_std": float(reward_prior_std),
        "zero_reward_probability": float(zero_reward_probability),
        "proper_reward_prior": bool(proper_reward_prior),
        "reward_prior_kappa": float(reward_prior_kappa),
        "episode_step_limit": int(episode_step_limit),
        "episode_step_limit_setting": requested_step_limit,
        "continuing": environment == ENVIRONMENT_RIVERSWIM and not river_episodic,
        "total_steps": 0,
        "training_reward": 0.0,
        "episode_returns": [],
        "episode_expected_returns": [],
        "episode_lengths": [],
        "completed_episode_steps_total": 0,
        "goals_reached": 0,
        "episode_steps": 0,
        "trajectory_history": [],
        "active_trajectory": [env.start_state],
        "steps_since_hypothesis": HYPOTHESIS_RESAMPLE_INTERVAL * env.scale,
        "hypothesis_q_table": None,
        "hypothesis_value_table": None,
        "hypothesis_wall_probabilities": None,
        "training_sampled_rewards": None,
        "reward_hypothesis_rewards": None,
        "reward_hypothesis_histogram": None,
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
    policy_rng = session["policy_rng"]
    trajectory = session["active_trajectory"]
    q_table = session["hypothesis_q_table"]
    value_table = session["hypothesis_value_table"]
    wall_probabilities = session.get("hypothesis_wall_probabilities")
    steps_since_hypothesis = session["steps_since_hypothesis"]
    resample_interval = HYPOTHESIS_RESAMPLE_INTERVAL * env.scale
    episode_steps = session["episode_steps"]

    state = env.pos
    track_walls = bool(session["include_wall_states"])
    if (
        q_table is None
        or (track_walls and wall_probabilities is None)
        or steps_since_hypothesis >= resample_interval
    ):
        p_model, r_model, value_table, q_table = plan_hypothesis(agent, rng)
        if track_walls:
            contributions = agent.sampled_reward_contributions_by_wall_transition(
                p_model,
                r_model,
            )
            for category, contribution in contributions.items():
                session["hypothetical_reward_contributions"][category] += contribution
            session["hypothetical_reward_hypothesis_count"] += 1
            wall_probabilities = agent.wall_transition_probabilities(p_model)
        session["training_sampled_rewards"] = r_model
        steps_since_hypothesis = 0

    state_index = env.pos_to_idx(state)
    action = _noisy_greedy_action(q_table[state_index], policy_rng)
    if policy_rng.random() < getattr(agent, "exploration_epsilon", 0.0):
        action = int(policy_rng.integers(env.act_dim))
    greedy_wall_attempt = env.would_action_hit_wall(state, action)
    session["greedy_action_count"] += 1
    if greedy_wall_attempt:
        session["greedy_wall_attempt_count"] += 1
    sampled_wall_probability = 0.0
    posterior_wall_probability = 0.0
    if track_walls:
        sampled_wall_probability = float(wall_probabilities[state_index, action])
        posterior_wall_probability = agent.posterior_mean_wall_transition_probability(
            state_index,
            action,
        )
    next_state, reward, goal_reached = env.step(action)
    expected_reward = float(env.last_expected_reward)
    session["episode_reward_sum"] = session.get("episode_reward_sum", 0.0) + reward
    session["episode_expected_sum"] = session.get("episode_expected_sum", 0.0) + expected_reward
    agent.update_model(state, action, next_state, reward, goal_reached)
    if track_walls:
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
    session["hypothesis_wall_probabilities"] = wall_probabilities
    session["steps_since_hypothesis"] = steps_since_hypothesis
    session["episode_steps"] = episode_steps
    return {
        "episode_complete": completed_episode,
        "episode_steps": completed_episode_steps,
        "completion_reason": completion_reason,
        "reward": reward,
        "expected_reward": expected_reward,
        "sampled_wall_transition_probability": sampled_wall_probability,
        "posterior_wall_transition_probability": posterior_wall_probability,
        "greedy_wall_attempt": greedy_wall_attempt,
    }
