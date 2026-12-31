"""Generate portable, versioned results for named default evaluation presets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation import paper_evaluation
from evaluation.cache import EvaluationCache, cache_revision
from evaluation.paper_evaluation import (
    BIG_MAZE_RUN_COUNT, MODEL_KEYS, PAPER_MODELS, PAPER_RUN_COUNT,
    _cache_key, reset_paper_evaluation, run_paper_evaluation,
)
from training.session import (
    BIG_MAZE_DEFAULT_REWARD_PRIOR_STD, DEFAULT_OCEAN_SWIM_OPTIONS, DEFAULT_RIVER_SWIM_OPTIONS,
    DEFAULT_TRAINING_PROPER_REWARD_PRIOR, DEFAULT_TRAINING_STOCHASTIC_REWARD,
    ENVIRONMENT_OCEANSWIM, ENVIRONMENT_RIVERSWIM, TASK_PRESETS,
    environment_default_gamma,
)


DEFAULT_MODELS = ("tabular", "boss_tabular", "rmax", "double_q")
DEFAULT_TASKS = ("riverswim", "riverswim_big", "oceanswim", "oceanswim_big")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "lite" / "precomputed.json"


def preset_options(preset: str, models: tuple[str, ...], runs: int | None) -> dict:
    task = TASK_PRESETS[preset]
    environment = task["environment"]
    big = bool(task.get("big_maze", False))
    replication = bool(task.get("replication", False))
    options = {
        "gamma": environment_default_gamma(environment, big),
        "neighbors_only": True,
        "include_wall_states": False,
        "reward_prior_std": BIG_MAZE_DEFAULT_REWARD_PRIOR_STD if big else 0.1,
        "zero_reward_probability": 0.0,
        "episode_step_limit": 0,
        "run_count": runs if runs is not None else BIG_MAZE_RUN_COUNT if big else PAPER_RUN_COUNT,
        "proper_reward_prior": False if replication else DEFAULT_TRAINING_PROPER_REWARD_PRIOR,
        "big_maze": big,
        "stochastic_reward": False if replication else DEFAULT_TRAINING_STOCHASTIC_REWARD,
        "models": models,
    }
    if environment == ENVIRONMENT_RIVERSWIM:
        options["river_swim"] = {**DEFAULT_RIVER_SWIM_OPTIONS, "n_states": task["n_states"]}
    elif environment == ENVIRONMENT_OCEANSWIM:
        options["ocean_swim"] = {**DEFAULT_OCEAN_SWIM_OPTIONS, "size": task["size"]}
    return options


def _load_existing(path: Path, cache: EvaluationCache):
    if not path.is_file():
        return {}, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("revision") != cache_revision():
        return {}, {}
    rows = {}
    for row in data.get("rows", []):
        cache.put(row["key"], row["model"], row["run"], row["phase"], row["reward"],
                  row.get("cpu_time"), row.get("count_summary"), row.get("duration_summary"))
        rows[(row["key"], row["model"], row["run"], row["phase"])] = row
    return data.get("presets", {}), rows


def precompute(tasks: tuple[str, ...], models: tuple[str, ...], runs: int | None,
               output: Path = DEFAULT_OUTPUT, cache_path: Path | None = None) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = EvaluationCache(cache_path or ROOT / ".cache" / "precompute.sqlite3")
    presets, rows = _load_existing(output, cache)
    try:
        for preset in tasks:
            options = preset_options(preset, models, runs)
            evaluation, _ = reset_paper_evaluation(**options, cache=cache)
            keys = {model: _cache_key(evaluation["config"], model, allow_nondefault_schedule=True) for model in models}
            if any(key is None for key in keys.values()):
                raise ValueError(f"Preset {preset} is not cacheable with the selected models.")
            for evaluation, _ in run_paper_evaluation(evaluation=evaluation, **options, cache=cache):
                pass
            for model in models:
                for run in range(options["run_count"]):
                    for phase in paper_evaluation.PAPER_PHASES:
                        row = cache.get(keys[model], model, run, phase)
                        if row is None:
                            raise RuntimeError(f"Missing precomputed result: {preset}/{model}/{run}/{phase}")
                        rows[(keys[model], model, run, phase)] = {
                            "key": keys[model], "model": model, "run": run, "phase": phase,
                            "reward": row["reward"], "cpu_time": None,
                            "count_summary": row.get("count_summary"),
                            "duration_summary": row.get("duration_summary"),
                        }
            previous = presets.get(preset, {"models": [], "runs": 0})
            presets[preset] = {
                "models": sorted(set(previous["models"]) | set(models)),
                "runs": max(previous["runs"], options["run_count"]),
            }
        data = {"revision": cache_revision(), "presets": presets,
                "rows": [rows[key] for key in sorted(rows)]}
        output.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
        return data
    finally:
        cache.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS), help="Comma-separated preset names, or all.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated models, or all.")
    parser.add_argument("--runs", type=int, help="Override the preset's default run count.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    tasks = tuple(TASK_PRESETS) if args.tasks == "all" else tuple(args.tasks.split(","))
    models = PAPER_MODELS if args.models == "all" else tuple(args.models.split(","))
    unknown = set(tasks) - set(TASK_PRESETS)
    if unknown:
        parser.error(f"Unknown task presets: {sorted(unknown)}")
    data = precompute(tasks, models, args.runs, args.output, args.cache)
    print(f"Wrote {len(data['rows'])} precomputed phase results to {args.output}")
