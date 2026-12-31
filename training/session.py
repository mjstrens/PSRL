from __future__ import annotations

import math
import numpy as np

from algorithms.bayesian_dp import (
    DEFAULT_REWARD_PRIOR_KAPPA,
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_TRANSITION_CONCENTRATION,
    DEFAULT_ZERO_REWARD_PROBABILITY,
    StrensBayesianDP,
)
from algorithms.modelfree import MODEL_FREE_AGENTS
from algorithms.pooled_mdp import PooledStrensBayesianDP
from algorithms.ucbvi import DEFAULT_BONUS_SCALE, UCBVIAgent, resolve_bonus_scale
from environments.dearden_maze import DeardenMazeEnv
from environments.oceanswim import OceanSwimEnv
from environments.protocol import Environment
from environments.riverswim import RiverSwimEnv

HYPOTHESIS_RESAMPLE_INTERVAL = 24
DEFAULT_EPISODE_STEP_LIMIT = 0
DEFAULT_POSTERIOR_SAMPLES = 1
DEFAULT_BOSS_POSTERIOR_SAMPLES = 5
RESAMPLING_FIXED_INTERVAL = "fixed_interval"
RESAMPLING_COUNT_THRESHOLD = "count_threshold"
RESAMPLING_BOSS_ORIGINAL = "boss_original"
DEFAULT_RESAMPLING_THRESHOLD = 10
AUTO_COUNT = 0  # K or B left at 0: Count + Freeze (BOSS) uses 2 + states + actions, capped
AUTO_MAX_POSTERIOR_SAMPLES = 20
AUTO_MAX_RESAMPLING_THRESHOLD = 50
Q_VALUE_NOISE_STD = 1e-6
ALGORITHM_PSRL = "psrl"
ALGORITHM_UCBVI = "ucbvi"
ENVIRONMENT_DEARDEN = "dearden"
ENVIRONMENT_RIVERSWIM = "riverswim"
ENVIRONMENT_OCEANSWIM = "oceanswim"
RIVERSWIM_EPISODE_STEPS = 20  # reporting block length when there is no reset
DEFAULT_GAMMA = 0.99
BIG_MAZE_DEFAULT_GAMMA = 0.995
BIG_MAZE_DEFAULT_REWARD_PRIOR_STD = 0.005
DEFAULT_TRAINING_PROPER_REWARD_PRIOR = True
DEFAULT_TRAINING_STOCHASTIC_REWARD = True
DEFAULT_RIVER_SWIM_OPTIONS = {
    "n_states": 20, "p_right": 0.35, "reward_left": 0.005,
    "reward_right": 1.0, "episodic": False, "neighbors_only": False,
}
DEFAULT_OCEAN_SWIM_OPTIONS = {
    "size": OceanSwimEnv.DEFAULT_SIZE,
    "mdp_seed": OceanSwimEnv.DEFAULT_MDP_SEED,
    "reward_prior_mean": OceanSwimEnv.DEFAULT_REWARD_PRIOR_MEAN,
}
TASK_PRESETS = {
    "dearden": {"label": "Dearden Maze (6×7)", "environment": ENVIRONMENT_DEARDEN, "big_maze": False},
    "dearden_big": {"label": "Big Maze (18×21)", "environment": ENVIRONMENT_DEARDEN, "big_maze": True},
    "dearden_replication": {"label": "Dearden Maze – Strens replication", "environment": ENVIRONMENT_DEARDEN,
                            "big_maze": False, "replication": True},
    "riverswim": {"label": "RiverSwim (6 states)", "environment": ENVIRONMENT_RIVERSWIM, "n_states": 6},
    "riverswim_big": {"label": "Big RiverSwim (20 states)", "environment": ENVIRONMENT_RIVERSWIM, "n_states": 20},
    "oceanswim": {"label": "OceanSwim (5×5)", "environment": ENVIRONMENT_OCEANSWIM, "size": 5},
    "oceanswim_big": {"label": "Big OceanSwim (10×10)", "environment": ENVIRONMENT_OCEANSWIM, "size": 10},
}
DEFAULT_TASK_PRESET = "riverswim_big"


def task_preset_for(
    environment: str, big_maze: bool = False, river_size: int | None = None,
    ocean_size: int | None = None, stochastic_reward: bool | None = None,
    proper_reward_prior: bool | None = None,
) -> str:
    if environment == ENVIRONMENT_DEARDEN:
        if big_maze:
            return "dearden_big"
        return "dearden_replication" if stochastic_reward is False and proper_reward_prior is False else "dearden"
    if environment == ENVIRONMENT_RIVERSWIM:
        return next((name for name, preset in TASK_PRESETS.items()
                     if preset["environment"] == environment and preset.get("n_states") == river_size), "custom")
    if environment == ENVIRONMENT_OCEANSWIM:
        return next((name for name, preset in TASK_PRESETS.items()
                     if preset["environment"] == environment and preset.get("size") == ocean_size), "custom")
    return "custom"


def environment_default_gamma(environment: str, big_maze: bool = False) -> float:
    if environment == ENVIRONMENT_DEARDEN and big_maze:
        return BIG_MAZE_DEFAULT_GAMMA
    return DEFAULT_GAMMA


def riverswim_episode_steps(n_states: int) -> int:
    """Default episodic timeout that gives 20 steps at the paper's six states."""
    return 8 + 2 * int(n_states)


def posterior_sampling_variant_name(
    posterior_samples: int,
    resampling_strategy: str,
) -> str:
    if resampling_strategy == RESAMPLING_BOSS_ORIGINAL:
        return "BOSS" if posterior_samples > 1 else "BOSS (K=1)"
    if resampling_strategy == RESAMPLING_COUNT_THRESHOLD:
        return (
            "Multi-sample PSRL with count trigger"
            if posterior_samples > 1
            else "PSRL with count trigger"
        )
    return (
        "Strens PSRL"
        if posterior_samples == 1
        else "Multi-sample optimistic PSRL"
    )


def validate_resampling_options(
    posterior_samples: int,
    resampling_strategy: str,
    resampling_threshold: int,
) -> tuple[int, str, int]:
    if (
        int(posterior_samples) != posterior_samples
        or posterior_samples < AUTO_COUNT
    ):
        raise ValueError("posterior_samples must be a positive integer.")
    if resampling_strategy not in (
        RESAMPLING_FIXED_INTERVAL,
        RESAMPLING_COUNT_THRESHOLD,
        RESAMPLING_BOSS_ORIGINAL,
    ):
        raise ValueError(f"Unknown resampling strategy: {resampling_strategy}")
    if (
        int(resampling_threshold) != resampling_threshold
        or resampling_threshold < AUTO_COUNT
    ):
        raise ValueError("resampling_threshold must be a positive integer.")
    return int(posterior_samples), resampling_strategy, int(resampling_threshold)


def resolve_resampling_counts(
    env,
    posterior_samples: int,
    resampling_strategy: str,
    resampling_threshold: int,
) -> tuple[int, int]:
    """Replace AUTO_COUNT placeholders; only Count + Freeze scales with the problem."""
    auto = 2 + env.n_states + env.act_dim
    boss = resampling_strategy == RESAMPLING_BOSS_ORIGINAL
    if posterior_samples == AUTO_COUNT:
        posterior_samples = min(auto, AUTO_MAX_POSTERIOR_SAMPLES) if boss else DEFAULT_BOSS_POSTERIOR_SAMPLES
    if resampling_threshold == AUTO_COUNT:
        resampling_threshold = min(auto, AUTO_MAX_RESAMPLING_THRESHOLD) if boss else DEFAULT_RESAMPLING_THRESHOLD
    return posterior_samples, resampling_threshold


def make_river_swim(params: dict | None, seed: int) -> RiverSwimEnv:
    env_params = {k: v for k, v in (params or {}).items() if k != "episodic"}
    return RiverSwimEnv(seed=seed, **env_params)


def make_ocean_swim(
    params: dict | None,
    seed: int,
    neighbors_only: bool = True,
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
    reward_prior_std: float = DEFAULT_REWARD_PRIOR_STD,
    zero_reward_probability: float = DEFAULT_ZERO_REWARD_PROBABILITY,
    proper_reward_prior: bool = False,
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
) -> OceanSwimEnv:
    options = {
        **DEFAULT_OCEAN_SWIM_OPTIONS,
        "neighbors_only": neighbors_only,
        "transition_concentration": transition_concentration,
        "reward_prior_std": reward_prior_std,
        "zero_reward_probability": zero_reward_probability,
        "proper_reward_prior": proper_reward_prior,
        "reward_prior_kappa": reward_prior_kappa,
        **(params or {}),
    }
    return OceanSwimEnv(seed=seed, **options)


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
    posterior_samples: int = DEFAULT_POSTERIOR_SAMPLES,
    resampling_strategy: str = RESAMPLING_FIXED_INTERVAL,
    resampling_threshold: int = DEFAULT_RESAMPLING_THRESHOLD,
    ocean_swim: dict | None = None,
):
    if algorithm not in (ALGORITHM_PSRL, ALGORITHM_UCBVI, *MODEL_FREE_AGENTS):
        raise ValueError(f"Unknown algorithm: {algorithm}")
    posterior_samples, resampling_strategy, resampling_threshold = (
        validate_resampling_options(
            posterior_samples, resampling_strategy, resampling_threshold
        )
    )
    if algorithm != ALGORITHM_PSRL:
        posterior_samples = DEFAULT_POSTERIOR_SAMPLES
        resampling_strategy = RESAMPLING_FIXED_INTERVAL
        resampling_threshold = DEFAULT_RESAMPLING_THRESHOLD
    for name, value in (
        ("transition_concentration", transition_concentration),
        ("alpha_shared", alpha_shared),
        ("alpha_specific", alpha_specific),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be greater than 0.")
    env: Environment
    requested_step_limit = int(episode_step_limit)
    continuing = False
    if environment == ENVIRONMENT_RIVERSWIM:
        env = make_river_swim(river_swim, seed)
        river_episodic = bool((river_swim or {}).get("episodic", False))
        if not river_episodic:
            episode_step_limit = RIVERSWIM_EPISODE_STEPS
        continuing = not river_episodic
        include_wall_states = False
    elif environment == ENVIRONMENT_OCEANSWIM:
        env = make_ocean_swim(
            ocean_swim, seed, neighbors_only, transition_concentration,
            reward_prior_std, zero_reward_probability, proper_reward_prior, reward_prior_kappa,
        )
        if not episode_step_limit:
            episode_step_limit = env.reward_rate_steps
            continuing = True
        include_wall_states = False
        big_maze = False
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
    resampling_setting = (posterior_samples, resampling_threshold)
    posterior_samples, resampling_threshold = resolve_resampling_counts(
        env, posterior_samples, resampling_strategy, resampling_threshold
    )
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
        "ocean_swim": {**DEFAULT_OCEAN_SWIM_OPTIONS, **(ocean_swim or {})},
        "stochastic_reward": env.stochastic_reward,
        "posterior_model": posterior_model,
        "algorithm": algorithm,
        "ucbvi_bonus_scale": resolve_bonus_scale(ucbvi_bonus_scale),
        "posterior_samples": posterior_samples,
        "resampling_strategy": resampling_strategy,
        "resampling_threshold": resampling_threshold,
        "resampling_setting": resampling_setting,
        "resampling_count_baseline": agent.r_counts.copy(),
        "transition_concentration": float(transition_concentration),
        "alpha_shared": float(alpha_shared),
        "alpha_specific": float(alpha_specific),
        "reward_prior_std": float(reward_prior_std),
        "zero_reward_probability": float(zero_reward_probability),
        "proper_reward_prior": bool(proper_reward_prior),
        "reward_prior_kappa": float(reward_prior_kappa),
        "episode_step_limit": int(episode_step_limit),
        "episode_step_limit_setting": requested_step_limit,
        "continuing": continuing,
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
        "training_sampled_rewards": None,
        "reward_hypothesis_rewards": None,
        "reward_hypothesis_histogram": None,
        "current_q_table": None,
        "current_value_table": None,
    }
