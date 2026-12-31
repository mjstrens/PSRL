"""Generate portable, versioned results for named default evaluation presets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

from evaluation import paper_evaluation
from evaluation.cache import EvaluationCache, cache_revision
from evaluation.paper_evaluation import (
    BIG_MAZE_RUN_COUNT, PAPER_MODELS, PAPER_RUN_COUNT,
    _cache_key, reset_paper_evaluation, run_paper_evaluation,
)
from training.session import (
    BIG_MAZE_DEFAULT_REWARD_PRIOR_STD, DEFAULT_OCEAN_SWIM_OPTIONS, DEFAULT_RIVER_SWIM_OPTIONS,
    DEFAULT_TRAINING_PROPER_REWARD_PRIOR, DEFAULT_TRAINING_STOCHASTIC_REWARD,
    ENVIRONMENT_OCEANSWIM, ENVIRONMENT_RIVERSWIM, TASK_PRESETS,
    environment_default_gamma,
)


DEFAULT_MODELS = PAPER_MODELS
DEFAULT_TASKS = tuple(name for name, task in TASK_PRESETS.items() if not task.get("big_maze"))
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
    previous = {}
    for row in sorted(data.get("rows", []), key=lambda row: (row["key"], row["model"], row["run"], row["phase"])):
        group = (row["key"], row["model"])
        prior = previous.get(group, 0.0) if row["run"] == 0 else previous.get((*group, row["run"] - 1))
        timing = row.get("cpu_time")
        if timing is not None and prior is not None:
            timing -= prior
        row = {**row, "cpu_time": timing}
        cache.put(row["key"], row["model"], row["run"], row["phase"], row["reward"],
                  row.get("cpu_time"), row.get("count_summary"), row.get("duration_summary"))
        rows[(row["key"], row["model"], row["run"], row["phase"])] = row
        if row["phase"] == max(paper_evaluation.PAPER_PHASES):
            previous[(*group, row["run"])] = (
                row["cpu_time"] if row["run"] == 0 else
                prior + row["cpu_time"] if prior is not None and row["cpu_time"] is not None else None
            )
    return data.get("presets", {}), rows


def _aggregate_timings(rows: dict) -> list[dict]:
    previous = {}
    output = []
    for row in (rows[key] for key in sorted(rows)):
        group = (row["key"], row["model"])
        prior = 0.0 if row["run"] == 0 else previous.get((*group, row["run"] - 1))
        timing = row.get("cpu_time")
        total = prior + timing if prior is not None and timing is not None else None
        output.append({**row, "cpu_time": total,
                       "cpu_source": "precompute" if total is not None else None})
        if row["phase"] == max(paper_evaluation.PAPER_PHASES):
            previous[(*group, row["run"])] = total
    return output


def _job_key(preset: str, model: str, run: int) -> str:
    options = preset_options(preset, (model,), run + 1)
    evaluation, _ = reset_paper_evaluation(**options, cache=False)
    key = _cache_key(evaluation["config"], model, allow_nondefault_schedule=True)
    if key is None:
        raise ValueError(f"Preset {preset} is not cacheable with model {model}.")
    return key


def _run_job(job: tuple[str, str, int]) -> list[dict]:
    preset, model, run = job
    options = preset_options(preset, (model,), run + 1)
    cache = EvaluationCache(":memory:")
    try:
        evaluation, _ = reset_paper_evaluation(**options, cache=cache)
        key = _job_key(preset, model, run)
        # The run index is the seed offset; earlier runs are independent jobs.
        evaluation["run_index"] = run
        for evaluation, _ in run_paper_evaluation(evaluation=evaluation, **options, cache=cache):
            pass
        rows = []
        for phase in paper_evaluation.PAPER_PHASES:
            row = cache.get(key, model, run, phase)
            if row is None:
                raise RuntimeError(f"Missing precomputed result: {preset}/{model}/{run}/{phase}")
            rows.append({
                "key": key, "model": model, "run": run, "phase": phase,
                "reward": row["reward"], "cpu_time": row.get("cpu_time"),
                "cpu_source": "precompute" if row.get("cpu_time") is not None else None,
                "count_summary": row.get("count_summary"),
                "duration_summary": row.get("duration_summary"),
            })
        return rows
    finally:
        cache.close()


def precompute(tasks: tuple[str, ...], models: tuple[str, ...], runs: int | None,
               output: Path = DEFAULT_OUTPUT, cache_path: Path | None = None,
               workers: int = 1, progress: bool = False, refresh_timings: bool = False) -> dict:
    if runs is not None and runs < 1:
        raise ValueError("runs must be greater than zero.")
    if workers < 1:
        raise ValueError("workers must be greater than zero.")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = EvaluationCache(cache_path or ROOT / ".cache" / "precompute.sqlite3")
    presets, rows = _load_existing(output, cache)
    try:
        jobs = []
        for preset in tasks:
            options = preset_options(preset, models, runs)
            for model in models:
                key = _job_key(preset, model, 0)
                for run in range(options["run_count"]):
                    existing = [cache.get(key, model, run, phase) for phase in paper_evaluation.PAPER_PHASES]
                    if all(row is not None for row in existing) and (
                        not refresh_timings or all(row["cpu_time"] is not None for row in existing)
                    ):
                        for phase, row in zip(paper_evaluation.PAPER_PHASES, existing):
                            rows[(key, model, run, phase)] = {
                                "key": key, "model": model, "run": run, "phase": phase,
                                "reward": row["reward"], "cpu_time": row.get("cpu_time"),
                                "cpu_source": "precompute" if row.get("cpu_time") is not None else None,
                                "count_summary": row.get("count_summary"),
                                "duration_summary": row.get("duration_summary"),
                            }
                    else:
                        jobs.append((preset, model, run))
            previous = presets.get(preset, {"models": [], "runs": 0})
            presets[preset] = {
                "models": sorted(set(previous["models"]) | set(models)),
                "runs": max(previous["runs"], options["run_count"]),
            }

        def collect(results):
            for row in results:
                cache.put(row["key"], row["model"], row["run"], row["phase"], row["reward"],
                          row["cpu_time"], row["count_summary"], row["duration_summary"])
                rows[(row["key"], row["model"], row["run"], row["phase"])] = row

        if jobs and workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {executor.submit(_run_job, job): job for job in jobs}
                for index, future in enumerate(as_completed(futures), 1):
                    collect(future.result())
                    if progress:
                        print(f"Precomputed {index}/{len(jobs)}: {futures[future]}", file=sys.stderr, flush=True)
        else:
            for index, job in enumerate(jobs, 1):
                collect(_run_job(job))
                if progress:
                    print(f"Precomputed {index}/{len(jobs)}: {job}", file=sys.stderr, flush=True)
        data = {"revision": cache_revision(), "presets": presets,
                "rows": _aggregate_timings(rows)}
        output.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
        return data
    finally:
        cache.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS), help="Comma-separated preset names, or all (excludes Big Maze).")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated models, or all.")
    parser.add_argument("--runs", type=int, help="Override the preset's default run count.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes (default: 1).")
    parser.add_argument("--refresh-timings", action="store_true",
                        help="Rerun selected jobs missing CPU timings; preserve existing rewards when timings are present.")
    args = parser.parse_args()
    tasks = DEFAULT_TASKS if args.tasks == "all" else tuple(args.tasks.split(","))
    models = PAPER_MODELS if args.models == "all" else tuple(args.models.split(","))
    unknown = set(tasks) - set(TASK_PRESETS)
    if unknown:
        parser.error(f"Unknown task presets: {sorted(unknown)}")
    if args.workers < 1 or args.runs is not None and args.runs < 1:
        parser.error("workers and runs must be greater than zero")
    data = precompute(tasks, models, args.runs, args.output, args.cache, args.workers,
                      progress=True, refresh_timings=args.refresh_timings)
    print(f"Wrote {len(data['rows'])} precomputed phase results to {args.output}")
