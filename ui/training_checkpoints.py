"""Portable, independently restorable training checkpoints for evaluation algorithms."""

from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from functools import lru_cache
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from algorithms.modelfree import ModelFreeAgent
from algorithms.pooled_mdp import PooledStrensBayesianDP
from algorithms.ucbvi import UCBVIAgent, resolve_bonus_scale
from evaluation.cache import cache_revision
from evaluation.paper_evaluation import (
    BOSS_MODELS, CACHE_PHASE_STEPS, MODEL_FREE_LABELS, PAPER_MODELS, PAPER_PHASES, UCBVI_MODEL_SCALES,
)
from training.loop import _advance_training_step
from training.session import (
    ALGORITHM_PSRL, ALGORITHM_UCBVI, AUTO_COUNT, AUTO_MAX_POSTERIOR_SAMPLES, AUTO_MAX_RESAMPLING_THRESHOLD,
    DEFAULT_OCEAN_SWIM_OPTIONS, DEFAULT_POSTERIOR_SAMPLES, DEFAULT_RESAMPLING_THRESHOLD,
    DEFAULT_REWARD_PRIOR_KAPPA, DEFAULT_REWARD_PRIOR_STD, DEFAULT_TRAINING_PROPER_REWARD_PRIOR,
    DEFAULT_TRAINING_STOCHASTIC_REWARD, DEFAULT_TRANSITION_CONCENTRATION, DEFAULT_ZERO_REWARD_PROBABILITY,
    ENVIRONMENT_OCEANSWIM, RESAMPLING_BOSS_ORIGINAL, RESAMPLING_FIXED_INTERVAL, TASK_PRESETS,
    environment_default_gamma, init_session,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "lite" / "training_checkpoints.json"
MODELS = PAPER_MODELS
INTERVAL = 100
DEFAULT_STEPS = CACHE_PHASE_STEPS[ENVIRONMENT_OCEANSWIM] * len(PAPER_PHASES)
FORMAT = 3
AGENT_ARRAYS = ("effect_counts", "r_counts", "r_sums", "r_sums_sq", "_last_value_estimate")
ALGORITHM_ARRAYS = ("Q", "visits", "table_a", "table_b", "accumulated", "batch_count",
                    "learn_flag", "last_attempt")
SESSION_ARRAYS = ("hypothesis_q_table", "hypothesis_value_table", "training_sampled_rewards",
                  "reward_hypothesis_rewards", "resampling_count_baseline")
HISTORY_ARRAYS = {"episode_returns": np.float64, "episode_expected_returns": np.float64,
                  "episode_lengths": np.int64}
SESSION_SCALARS = (
    "total_steps", "training_reward", "completed_episode_steps_total", "goals_reached", "episode_steps", "episode_reward_sum",
    "episode_expected_sum", "steps_since_hypothesis", "active_trajectory", "boss_resample_pending",
    "boss_ignored_observations",
)
AGENT_SCALARS = ("last_update", "t")


def checkpoint_steps(steps: int = DEFAULT_STEPS, interval: int = INTERVAL) -> list[int]:
    if steps < 0 or interval < 1:
        raise ValueError("steps must be nonnegative and interval must be positive.")
    first = 1_000
    second = 10_000
    values = {0, steps}
    for step in range(interval, steps + 1, interval):
        if step <= first or step <= second and step % (interval * 10) == 0:
            values.add(step)
        elif step > second and step % (interval * 100) == 0:
            values.add(step)
    return sorted(values)


def checkpoint_options(model: str) -> dict:
    if model not in MODELS:
        raise ValueError(f"Unsupported checkpoint posterior: {model}")
    options = {
        "seed": 7, "environment": ENVIRONMENT_OCEANSWIM, "posterior_model": "tabular",
        "algorithm": ALGORITHM_PSRL, "posterior_samples": DEFAULT_POSTERIOR_SAMPLES,
        "resampling_strategy": RESAMPLING_FIXED_INTERVAL,
        "resampling_threshold": DEFAULT_RESAMPLING_THRESHOLD,
        "gamma": environment_default_gamma(ENVIRONMENT_OCEANSWIM),
        "neighbors_only": True, "include_wall_states": False, "big_maze": False,
        "reward_prior_std": DEFAULT_REWARD_PRIOR_STD,
        "zero_reward_probability": DEFAULT_ZERO_REWARD_PROBABILITY,
        "episode_step_limit": 0, "proper_reward_prior": DEFAULT_TRAINING_PROPER_REWARD_PRIOR,
        "stochastic_reward": DEFAULT_TRAINING_STOCHASTIC_REWARD,
        "transition_concentration": DEFAULT_TRANSITION_CONCENTRATION,
        "alpha_shared": 1.0, "alpha_specific": DEFAULT_TRANSITION_CONCENTRATION,
        "reward_prior_kappa": DEFAULT_REWARD_PRIOR_KAPPA,
        "ocean_swim": {**DEFAULT_OCEAN_SWIM_OPTIONS, "size": TASK_PRESETS["oceanswim_big"]["size"]},
    }
    if model in ("tabular", "pooled"):
        options["posterior_model"] = model
    elif model in BOSS_MODELS:
        options.update(posterior_model=BOSS_MODELS[model], posterior_samples=AUTO_COUNT,
                       resampling_strategy=RESAMPLING_BOSS_ORIGINAL, resampling_threshold=AUTO_COUNT)
    elif model in UCBVI_MODEL_SCALES:
        options.update(algorithm=ALGORITHM_UCBVI, ucbvi_bonus_scale=UCBVI_MODEL_SCALES[model])
    else:
        options["algorithm"] = model
    return options


def checkpoint_model(config) -> str | None:
    if config.algorithm == ALGORITHM_PSRL:
        if config.posterior_model not in ("tabular", "pooled"):
            return None
        if config.resampling_strategy == RESAMPLING_BOSS_ORIGINAL:
            return f"boss_{config.posterior_model}"
        if config.resampling_strategy == RESAMPLING_FIXED_INTERVAL and int(config.posterior_samples) == 1:
            return config.posterior_model
    elif config.algorithm == ALGORITHM_UCBVI:
        scale = resolve_bonus_scale(config.ucbvi_bonus_scale)
        return next((model for model, value in UCBVI_MODEL_SCALES.items() if scale == value), None)
    elif config.algorithm in MODELS:
        return config.algorithm
    return None


def checkpoint_label(model: str) -> str:
    if model in ("tabular", "pooled"):
        return f"{model} PSRL"
    if model in BOSS_MODELS:
        return f"{BOSS_MODELS[model]} BOSS"
    if model in UCBVI_MODEL_SCALES:
        return f"UCBVI ({model.removeprefix('ucbvi_')})"
    return MODEL_FREE_LABELS.get(model, model)


def options_for_config(config, settings) -> dict | None:
    if settings is None or settings.environment != ENVIRONMENT_OCEANSWIM:
        return None
    model = checkpoint_model(config)
    if model is None:
        return None
    options = checkpoint_options(model)
    actual = {
        **options, "gamma": float(config.gamma), "neighbors_only": bool(config.neighbors_only),
        "include_wall_states": bool(config.include_wall_states),
        "reward_prior_std": float(config.reward_prior_std),
        "zero_reward_probability": float(config.zero_reward_probability),
        "episode_step_limit": int(config.episode_step_limit),
        "transition_concentration": float(config.transition_concentration),
        "alpha_shared": float(config.alpha_shared), "alpha_specific": float(config.alpha_specific),
        "proper_reward_prior": bool(config.proper_reward_prior),
        "reward_prior_kappa": float(config.reward_prior_kappa),
        "ocean_swim": dict(settings.ocean_swim),
        "posterior_samples": int(config.posterior_samples),
        "resampling_strategy": config.resampling_strategy,
        "resampling_threshold": int(config.resampling_threshold),
    }
    if config.algorithm != ALGORITHM_PSRL:
        for key in ("posterior_model", "alpha_shared", "alpha_specific", "posterior_samples",
                    "resampling_strategy", "resampling_threshold"):
            actual[key] = options[key]
    elif config.resampling_strategy == RESAMPLING_FIXED_INTERVAL:
        actual["resampling_threshold"] = options["resampling_threshold"]
    elif model in BOSS_MODELS:
        auto = 2 + TASK_PRESETS["oceanswim_big"]["size"] ** 2 + 4
        if actual["posterior_samples"] in (AUTO_COUNT, min(auto, AUTO_MAX_POSTERIOR_SAMPLES)):
            actual["posterior_samples"] = options["posterior_samples"]
        if actual["resampling_threshold"] in (AUTO_COUNT, min(auto, AUTO_MAX_RESAMPLING_THRESHOLD)):
            actual["resampling_threshold"] = options["resampling_threshold"]
    if config.algorithm != ALGORITHM_UCBVI:
        actual.pop("ucbvi_bonus_scale", None)
    elif "ucbvi_bonus_scale" in options:
        actual["ucbvi_bonus_scale"] = resolve_bonus_scale(config.ucbvi_bonus_scale)
    return options if actual == options else None


def _rng_state(rng):
    if rng is None:
        return None
    return _json(rng.bit_generator.state)


def _restore_rng(rng, state):
    if state is not None:
        state = dict(state, state=dict(state["state"]))
        if "key" in state["state"]:
            state["state"]["key"] = np.asarray(state["state"]["key"], dtype=np.uint32)
        rng.bit_generator.state = state


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json(item) for item in value]
    return value


def snapshot(session: dict) -> bytes:
    agent = session["agent"]
    env = session["env"]
    metadata = {
        "session": {key: _json(session.get(key, 0.0)) for key in SESSION_SCALARS},
        "trajectories": [_json(entry["trajectory"]) for entry in session["trajectory_history"]],
        "rng": {key: _rng_state(session[key]) for key in ("rng", "rollout_rng", "policy_rng")},
        "env": {"pos": _json(env.pos), "steps": int(env.steps), "last_expected_reward": float(env.last_expected_reward),
                "rng": _rng_state(env.rng)},
        "agent": {
            "last_solve_converged": bool(agent.last_solve_converged),
            "last_solve_iterations": int(agent.last_solve_iterations),
            "observed_reset_counts": [agent.observed_reset_counts_by_action[action] for action in range(env.act_dim)],
        },
    }
    if session["posterior_model"] == "pooled":
        if isinstance(agent, PooledStrensBayesianDP):
            metadata["agent"]["exception_assignments_initialized"] = agent._exception_assignments_initialized
    if hasattr(agent, "rng"):
        metadata["agent"]["rng"] = _rng_state(agent.rng)
    for key in AGENT_SCALARS:
        if hasattr(agent, key):
            metadata["agent"][key] = getattr(agent, key)
    arrays = {f"agent_{key}": getattr(agent, key) for key in AGENT_ARRAYS if getattr(agent, key) is not None}
    arrays.update({f"agent_{key}": getattr(agent, key) for key in ALGORITHM_ARRAYS if hasattr(agent, key)})
    arrays.update({f"session_{key}": session[key] for key in SESSION_ARRAYS if session.get(key) is not None})
    if (session.get("training_sampled_rewards") is not None and session.get("reward_hypothesis_rewards") is not None
            and np.array_equal(session["training_sampled_rewards"], session["reward_hypothesis_rewards"])):
        arrays.pop("session_reward_hypothesis_rewards")
        metadata["reward_same"] = True
    if (agent._last_value_estimate is not None and session.get("hypothesis_value_table") is not None
            and np.array_equal(agent._last_value_estimate, session["hypothesis_value_table"])):
        arrays.pop("agent__last_value_estimate")
        metadata["warm_same"] = True
    arrays.update({f"history_{key}": np.asarray(session[key], dtype=dtype)
                   for key, dtype in HISTORY_ARRAYS.items()})
    arrays.update({f"trajectory_value_{index}": np.asarray(entry["value_table"], dtype=np.float32)
                   for index, entry in enumerate(session["trajectory_history"])})
    arrays["agent_movement_counts"] = np.stack([agent.observed_movement_counts_by_action[action]
                                               for action in range(env.act_dim)])
    if isinstance(agent, PooledStrensBayesianDP):
        arrays["agent_exception_assignments"] = agent.exception_assignments
    if session.get("checkpoint_display") is not None:
        arrays["display_value"], arrays["display_q"] = session["checkpoint_display"]
    arrays["metadata"] = np.frombuffer(json.dumps(metadata, separators=(",", ":")).encode("utf-8"), dtype=np.uint8)
    data = io.BytesIO()
    np.savez_compressed(data, **arrays)
    return data.getvalue()


def restore(session: dict, data: bytes) -> dict:
    with np.load(io.BytesIO(data), allow_pickle=False) as saved:
        metadata = json.loads(saved["metadata"].tobytes().decode("utf-8"))
        agent, env = session["agent"], session["env"]
        for key, value in metadata["session"].items():
            if key == "active_trajectory":
                value = [tuple(state) for state in value]
            session[key] = value
        session["trajectory_history"] = [
            {"trajectory": [tuple(state) for state in trajectory],
             "value_table": saved[f"trajectory_value_{index}"].copy()}
            for index, trajectory in enumerate(metadata["trajectories"])
        ]
        for key in SESSION_ARRAYS:
            field = f"session_{key}"
            if field in saved:
                session[key] = saved[field].copy()
        if metadata.get("reward_same"):
            session["reward_hypothesis_rewards"] = session["training_sampled_rewards"].copy()
        for key in HISTORY_ARRAYS:
            session[key] = saved[f"history_{key}"].tolist()
        for key in AGENT_ARRAYS:
            field = f"agent_{key}"
            if field in saved:
                setattr(agent, key, saved[field].copy())
        for key in ALGORITHM_ARRAYS:
            field = f"agent_{key}"
            if field in saved:
                setattr(agent, key, saved[field].copy())
        if isinstance(agent, ModelFreeAgent) and "session_hypothesis_q_table" in saved:
            session["hypothesis_q_table"] = agent.Q
        for key in AGENT_SCALARS:
            if key in metadata["agent"]:
                setattr(agent, key, metadata["agent"][key])
        if "rng" in metadata["agent"]:
            _restore_rng(agent.rng, metadata["agent"]["rng"])
        if metadata.get("warm_same"):
            agent._last_value_estimate = session["hypothesis_value_table"].copy()
        for action, movement in enumerate(saved["agent_movement_counts"]):
            agent.observed_movement_counts_by_action[action] = movement.copy()
            agent.observed_reset_counts_by_action[action] = metadata["agent"]["observed_reset_counts"][action]
        agent.observed_effect_counts_by_action = {action: {} for action in range(env.act_dim)}
        for state, action, slot in zip(*np.nonzero(agent.effect_counts)):
            effect = tuple(int(value) for value in agent.effects[state, action, slot])
            counts = agent.observed_effect_counts_by_action[action]
            counts[effect] = counts.get(effect, 0) + int(agent.effect_counts[state, action, slot])
        agent.last_solve_converged = metadata["agent"]["last_solve_converged"]
        agent.last_solve_iterations = metadata["agent"]["last_solve_iterations"]
        if isinstance(agent, PooledStrensBayesianDP):
            agent.exception_assignments[:] = saved["agent_exception_assignments"]
            agent._exception_assignments_initialized = metadata["agent"]["exception_assignments_initialized"]
        if "display_value" in saved:
            session["checkpoint_display"] = (saved["display_value"].copy(), saved["display_q"].copy())
        for key, state in metadata["rng"].items():
            _restore_rng(session[key], state)
        _restore_rng(env.rng, metadata["env"]["rng"])
        env.pos = tuple(metadata["env"]["pos"])
        env.steps = metadata["env"]["steps"]
        env.last_expected_reward = metadata["env"]["last_expected_reward"]
    return session


def generate(models: tuple[str, ...] = MODELS, steps: int = DEFAULT_STEPS,
             interval: int = INTERVAL, output: Path = DEFAULT_OUTPUT) -> dict:
    checkpoints = set(checkpoint_steps(steps, interval))
    catalog = {"format": FORMAT, "revision": cache_revision(), "interval": interval, "steps": steps,
               "schedule": sorted(checkpoints), "series": {}}
    if output.is_file():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("revision") == catalog["revision"]:
            catalog["series"] = previous.get("series", {})
    for model in models:
        options = checkpoint_options(model)
        session = init_session(**options)
        entries = {}
        for step in range(steps + 1):
            if step:
                _advance_training_step(session)
            if step in checkpoints:
                session["reward_hypothesis_rewards"] = session["training_sampled_rewards"]
                display_agent = deepcopy(session["agent"])
                if isinstance(display_agent, (ModelFreeAgent, UCBVIAgent)):
                    session["checkpoint_display"] = display_agent.optimistic_values()
                else:
                    session["checkpoint_display"] = display_agent.solve_dp(*display_agent.posterior_mean_mdp())
                data = snapshot(session)
                session.pop("checkpoint_display")
                entries[str(step)] = {"data": base64.b64encode(data).decode("ascii"), "bytes": len(data)}
        catalog["series"][model] = {"options": options, "checkpoints": entries}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(catalog, separators=(",", ":")) + "\n", encoding="utf-8")
    return catalog


@lru_cache(maxsize=1)
def load_catalog(path: Path = DEFAULT_OUTPUT) -> dict | None:
    for candidate in (Path("training_checkpoints.json"), path):
        if candidate.is_file():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if data.get("format") != FORMAT or data.get("revision") != cache_revision():
                raise ValueError("Published training checkpoints are stale; regenerate them.")
            return data
    return None


def available_steps(model: str, catalog: dict | None = None) -> list[int]:
    catalog = load_catalog() if catalog is None else catalog
    if not catalog or model not in catalog["series"]:
        return []
    return sorted(int(step) for step in catalog["series"][model]["checkpoints"])


def restore_checkpoint(model: str, step: int, catalog: dict | None = None) -> dict:
    catalog = load_catalog() if catalog is None else catalog
    if not catalog or model not in catalog["series"] or str(step) not in catalog["series"][model]["checkpoints"]:
        raise ValueError(f"No published checkpoint for {model} at step {step}.")
    entry = catalog["series"][model]["checkpoints"][str(step)]
    data = base64.b64decode(entry["data"], validate=True)
    if len(data) != entry["bytes"]:
        raise ValueError(f"Invalid checkpoint size for {model} at step {step}.")
    session = init_session(**catalog["series"][model]["options"])
    restore(session, data)
    session["checkpoint_step"] = int(step)
    return session


def size_report(catalog: dict, path: Path = DEFAULT_OUTPUT) -> str:
    lines = [f"Checkpoint file: {path.stat().st_size:,} bytes"]
    for model, series in catalog["series"].items():
        sizes = [entry["bytes"] for entry in series["checkpoints"].values()]
        raw = 0
        for entry in series["checkpoints"].values():
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(entry["data"]))) as data:
                raw += sum(info.file_size for info in data.infolist())
        lines.append(f"{model}: {len(sizes)} checkpoints; {sum(sizes):,} bytes compressed; "
                     f"mean {sum(sizes) / len(sizes):,.0f}, max {max(sizes):,} bytes per checkpoint; "
                     f"{raw:,} bytes uncompressed")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--interval", type=int, default=INTERVAL, help="Base interval; increases 10x after 1,000 and 100x after 10,000 steps.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    catalog = generate(tuple(args.models.split(",")), args.steps, args.interval, args.output)
    print(size_report(catalog, args.output))
