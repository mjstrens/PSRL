"""Availability and safety rules for cached-only Lite evaluations."""

from algorithms.bayesian_dp import DEFAULT_REWARD_PRIOR_STD, DEFAULT_ZERO_REWARD_PROBABILITY
from evaluation.cache import get_evaluation_cache
from evaluation.paper_evaluation import PAPER_PHASES, PAPER_RUN_COUNT, _cache_key, reset_paper_evaluation
from training.session import (
    DEFAULT_OCEAN_SWIM_OPTIONS, DEFAULT_RIVER_SWIM_OPTIONS, DEFAULT_TASK_PRESET,
    DEFAULT_TRAINING_PROPER_REWARD_PRIOR, DEFAULT_TRAINING_STOCHASTIC_REWARD,
    ENVIRONMENT_OCEANSWIM, ENVIRONMENT_RIVERSWIM, TASK_PRESETS, environment_default_gamma,
)


DEFAULT_EVALUATION_MODELS = ("tabular", "boss_tabular", "rmax", "double_q")
NO_LITE_RUNS = (
    "No precomputed evaluation runs are available for these settings in Gradio Lite. "
    "Choose a named task and default method settings; new evaluation runs are disabled."
)
BIG_MAZE_LITE = "Big Maze is unavailable in Gradio Lite. Choose another task; native Gradio still supports it."


def available_paper_runs(options: dict, cache=None) -> int:
    if options.get("big_maze") and not options.get("river_swim") and options.get("ocean_swim") is None:
        return 0
    models = options.get("models", ())
    if not models:
        return 0
    cache = get_evaluation_cache() if cache is None else cache
    if not cache.enabled:
        return 0
    evaluation, _ = reset_paper_evaluation(**{**options, "run_count": 1}, cache=False)
    keys = {model: _cache_key(evaluation["config"], model) for model in evaluation["config"]["models"]}
    if any(key is None for key in keys.values()):
        return 0
    for run in range(PAPER_RUN_COUNT):
        if any(cache.get(key, model, run, phase) is None
               for model, key in keys.items() for phase in PAPER_PHASES):
            return run
    return PAPER_RUN_COUNT


def default_lite_runs(preset: str = DEFAULT_TASK_PRESET) -> int:
    task = TASK_PRESETS[preset]
    environment = task["environment"]
    options = {
        "gamma": environment_default_gamma(environment), "neighbors_only": True,
        "include_wall_states": False, "reward_prior_std": DEFAULT_REWARD_PRIOR_STD,
        "zero_reward_probability": DEFAULT_ZERO_REWARD_PROBABILITY, "episode_step_limit": 0,
        "run_count": 1, "proper_reward_prior": DEFAULT_TRAINING_PROPER_REWARD_PRIOR,
        "big_maze": False, "stochastic_reward": DEFAULT_TRAINING_STOCHASTIC_REWARD,
        "models": DEFAULT_EVALUATION_MODELS,
    }
    if environment == ENVIRONMENT_RIVERSWIM:
        options["river_swim"] = {**DEFAULT_RIVER_SWIM_OPTIONS, "n_states": task["n_states"]}
    elif environment == ENVIRONMENT_OCEANSWIM:
        options["ocean_swim"] = {**DEFAULT_OCEAN_SWIM_OPTIONS, "size": task["size"]}
    return available_paper_runs(options)


def lite_run_limit(available: int, requested: int | None = None) -> int:
    if not available:
        return 0
    return min(available, max(1, int(requested))) if requested is not None else available


def lite_message(options: dict) -> str:
    if options.get("big_maze") and not options.get("river_swim") and options.get("ocean_swim") is None:
        return BIG_MAZE_LITE
    return NO_LITE_RUNS
