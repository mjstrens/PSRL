from __future__ import annotations

import math
import numpy as np

from bayesian_dp import (
    DEFAULT_REWARD_PRIOR_STD,
    DP_MAX_ITERATIONS,
    DP_TOLERANCE,
)
from training import (
    _average_episode_duration_statistics,
    _advance_training_step,
    _greedy_wall_attempt_statistics,
    init_session,
)

PAPER_PHASE_STEPS = 20_000
PAPER_PHASES = tuple(range(1, 9))
PAPER_RUN_COUNT = 16
PAPER_PROGRESS_INTERVAL = 5_000


def _state_action_count_summary(session: dict) -> dict[str, int | float]:
    pair_counts = session["agent"].r_counts
    return {
        "pair_count": int(pair_counts.size),
        "min": int(np.min(pair_counts)),
        "mean": float(np.mean(pair_counts)),
        "max": int(np.max(pair_counts)),
    }


def _hypothetical_reward_summary(
    contributions: dict[str, float],
    hypothesis_count: int,
) -> str:
    total = sum(contributions.values())
    categories = (
        ("into wall", "into_wall"),
        ("between wall states", "between_walls"),
        ("out of wall", "out_of_wall"),
        ("non-wall to non-wall", "non_wall_to_non_wall"),
    )
    if abs(total) < 1e-12:
        amounts = "; ".join(
            f"{label}={contributions[key]:.3f}"
            for label, key in categories
        )
        return (
            "Positive hypothetical reward allocation across all state-action pairs "
            f"(P × max(R, 0); n={hypothesis_count:,} sampled models; total≈0, "
            f"proportions undefined): {amounts}."
        )

    amounts = "; ".join(
        f"{label}={contributions[key]:.3f} "
        f"({contributions[key] / total:.1%})"
        for label, key in categories
    )
    return (
        "Positive hypothetical reward allocation across all state-action pairs "
        f"(negative rewards ignored; P × max(R, 0); "
        f"n={hypothesis_count:,} sampled models; total={total:.3f}): "
        f"{amounts}."
    )


def _paper_results_report(evaluation: dict, progress: str = "") -> str:
    config = evaluation["config"]
    results = evaluation["results"]
    settings = (
        f"Settings: γ={config['gamma']:g}, immediate-neighbour support="
        f"{config['neighbors_only']}, wall states={config['include_wall_states']}, "
        f"P(reward=0)={config['zero_reward_probability']:.0%}, "
        f"reward prior σ₀={config['reward_prior_std']:g}, "
        f"episode timeout={config['episode_step_limit'] or 'off'}, "
        f"independent runs={config['run_count']}."
    )
    paper_settings = (
        abs(config["gamma"] - 0.99) <= 1e-9
        and config["neighbors_only"]
        and not config["include_wall_states"]
        and config["zero_reward_probability"] == 0.0
        and config["reward_prior_std"] == DEFAULT_REWARD_PRIOR_STD
        and config["episode_step_limit"] == 0
        and config["run_count"] == PAPER_RUN_COUNT
    )
    comparison_note = (
        "Paper parameter defaults are active."
        if paper_settings
        else "Warning: settings differ from the paper defaults; results are not a direct replication."
    )
    lines = [
        f"Progress: {progress or 'Ready'}",
        settings,
        comparison_note,
        "",
        "Reward earned within each 20,000-step phase (mean ± standard error):",
        f"DP value iteration is capped at {DP_MAX_ITERATIONS} sweeps; if it misses "
        f"the {DP_TOLERANCE:g} tolerance, its last iterate is used as an approximation.",
        "",
        "| Phase | Paper Maze reference | This run (n / mean ± SE) |",
        "|---:|---:|---:|",
    ]
    statistic_lines = []
    session = evaluation.get("session")
    wall_metrics_enabled = bool(config["include_wall_states"])
    if session is not None:
        count_summary = _state_action_count_summary(session)
        if wall_metrics_enabled:
            wall_count = int(session.get("wall_transition_probability_count", 0))
            if wall_count:
                sampled_mean = (
                    session["wall_transition_probability_sampled_sum"] / wall_count
                )
                posterior_mean = (
                    session["wall_transition_probability_posterior_sum"] / wall_count
                )
                statistic_lines.append(
                    "Wall-transition P on policy-selected state-action pairs in this run: "
                    f"sampled-model mean {sampled_mean:.2%}, posterior mean "
                    f"{posterior_mean:.2%} (n={wall_count:,}).",
                )
            reward_contributions = session.get("hypothetical_reward_contributions")
            hypothesis_count = int(
                session.get("hypothetical_reward_hypothesis_count", 0)
            )
            wall_attempt_count, action_count, wall_attempt_proportion = (
                _greedy_wall_attempt_statistics(session)
            )
        else:
            reward_contributions = None
            hypothesis_count = 0
            wall_attempt_proportion = None
        completed_episodes, average_steps = (
            _average_episode_duration_statistics(session)
        )
        if average_steps is None:
            duration = (
                "no completed episodes yet"
                if completed_episodes == 0
                else "unavailable for earlier episodes"
            )
            statistic_lines.append(
                f"Average completed episode duration in this run: {duration}."
            )
        else:
            statistic_lines.append(
                f"Average completed episode duration in this run: "
                f"{average_steps:.1f} steps (n={completed_episodes:,})."
            )
    else:
        count_summary = evaluation.get("state_action_count_summary")
        if wall_metrics_enabled:
            reward_summary = evaluation.get("hypothetical_reward_summary")
            reward_contributions = (
                reward_summary["contributions"] if reward_summary is not None else None
            )
            hypothesis_count = (
                int(reward_summary["hypothesis_count"])
                if reward_summary is not None
                else 0
            )
            wall_attempt_summary = evaluation.get("greedy_wall_attempt_summary")
            wall_attempt_count = (
                int(wall_attempt_summary["attempt_count"])
                if wall_attempt_summary is not None
                else 0
            )
            action_count = (
                int(wall_attempt_summary["action_count"])
                if wall_attempt_summary is not None
                else 0
            )
            wall_attempt_proportion = (
                wall_attempt_count / action_count if action_count else None
            )
        else:
            reward_contributions = None
            hypothesis_count = 0
            wall_attempt_proportion = None
    if count_summary is not None:
        statistic_lines.append(
            "Observed transitions per state-action pair in this run "
            f"(n={count_summary['pair_count']:,} pairs): "
            f"min={count_summary['min']}, mean={count_summary['mean']:.2f}, "
            f"max={count_summary['max']}.",
        )
    if reward_contributions is not None and hypothesis_count:
        statistic_lines.append(
            _hypothetical_reward_summary(reward_contributions, hypothesis_count),
        )
    if wall_attempt_proportion is not None:
        statistic_lines.append(
            "Policy-chosen commands targeting internal wall cells before slip "
            "in this run: "
            f"{wall_attempt_count:,}/{action_count:,} "
            f"({wall_attempt_proportion:.2%}).",
        )
    if session is None:
        duration_summary = evaluation.get("average_episode_duration_summary")
        if duration_summary is not None:
            completed_episodes = duration_summary["completed_episodes"]
            average_steps = duration_summary["average_steps"]
            if average_steps is None:
                duration = (
                    "no completed episodes"
                    if completed_episodes == 0
                    else "unavailable"
                )
                statistic_lines.append(
                    "Average completed episode duration in the last completed run: "
                    f"{duration}."
                )
            else:
                statistic_lines.append(
                    "Average completed episode duration in the last completed run: "
                    f"{average_steps:.1f} steps (n={completed_episodes:,})."
                )
    lines[3:3] = statistic_lines

    paper_values = {1: "750 ± 6", 2: "1763 ± 7", 8: "1864 ± 3"}
    for phase in PAPER_PHASES:
        values = results[phase]
        if not values:
            summary = "—"
        else:
            sample = np.asarray(values, dtype=np.float64)
            mean = float(np.mean(sample))
            standard_error = (
                math.sqrt(
                    float(np.sum((sample - mean) ** 2))
                    / (len(sample) * (len(sample) - 1))
                )
                if len(sample) > 1
                else None
            )
            se_text = f"{standard_error:.1f}" if standard_error is not None else "—"
            summary = f"{len(values)} / {mean:.1f} ± {se_text}"
        lines.append(f"| {phase} | {paper_values.get(phase, '—')} | {summary} |")
    lines.extend(
        [
            "",
            f"The paper reports {PAPER_RUN_COUNT} independent Maze runs. This evaluation "
            "computes SE as sample standard deviation divided by sqrt(n); it is undefined "
            "for n < 2. The paper does not define the statistic behind its ± values. "
            "Reference results are reported for phases 1, 2, and 8; other rows show "
            "additional phase returns.",
        ]
    )
    return "\n".join(lines)

def reset_paper_evaluation(
    gamma: float,
    neighbors_only: bool,
    include_wall_states: bool,
    zero_reward_probability: float,
    reward_prior_std: float,
    episode_step_limit: int,
    run_count: int,
):
    evaluation = {
        "config": {
            "gamma": float(gamma),
            "neighbors_only": bool(neighbors_only),
            "include_wall_states": bool(include_wall_states),
            "zero_reward_probability": float(zero_reward_probability),
            "reward_prior_std": float(reward_prior_std),
            "episode_step_limit": int(episode_step_limit),
            "run_count": int(run_count),
        },
        "run_index": 0,
        "run_count": int(run_count),
        "phase": 1,
        "phase_steps": 0,
        "phase_reward": 0.0,
        "session": None,
        "state_action_count_summary": None,
        "hypothetical_reward_summary": None,
        "greedy_wall_attempt_summary": None,
        "average_episode_duration_summary": None,
        "results": {phase: [] for phase in PAPER_PHASES},
    }
    return evaluation, _paper_results_report(evaluation)

def stop_paper_evaluation(evaluation: dict | None):
    if evaluation is None:
        return None, "No paper evaluation is in progress."
    progress = (
        f"Paused at run {evaluation['run_index'] + 1} of {evaluation['run_count']}, "
        f"phase {evaluation['phase']}, "
        f"{evaluation['phase_steps']:,}/{PAPER_PHASE_STEPS:,} steps, "
        f"phase reward so far {evaluation['phase_reward']:.1f}"
    )
    return evaluation, _paper_results_report(evaluation, progress)

def run_paper_evaluation(
    gamma: float,
    neighbors_only: bool,
    include_wall_states: bool,
    zero_reward_probability: float,
    reward_prior_std: float,
    episode_step_limit: int,
    run_count: int,
    evaluation: dict | None,
):
    config = {
        "gamma": float(gamma),
        "neighbors_only": bool(neighbors_only),
        "include_wall_states": bool(include_wall_states),
        "zero_reward_probability": float(zero_reward_probability),
        "reward_prior_std": float(reward_prior_std),
        "episode_step_limit": int(episode_step_limit),
        "run_count": int(run_count),
    }
    if evaluation is None or evaluation["config"] != config:
        evaluation, _ = reset_paper_evaluation(
            gamma,
            neighbors_only,
            include_wall_states,
            zero_reward_probability,
            reward_prior_std,
            episode_step_limit,
            run_count,
        )

    while evaluation["run_index"] < evaluation["run_count"]:
        if evaluation["session"] is None:
            seed = 7 + evaluation["run_index"]
            evaluation["session"] = init_session(
                gamma,
                seed=seed,
                neighbors_only=neighbors_only,
                include_wall_states=include_wall_states,
                zero_reward_probability=zero_reward_probability,
                episode_step_limit=episode_step_limit,
                reward_prior_std=reward_prior_std,
            )

        phase = evaluation["phase"]
        session = evaluation["session"]
        while evaluation["phase_steps"] < PAPER_PHASE_STEPS:
            step_result = _advance_training_step(session)
            evaluation["phase_reward"] += step_result["reward"]
            evaluation["phase_steps"] += 1
            if (
                evaluation["phase_steps"] % PAPER_PROGRESS_INTERVAL == 0
                and evaluation["phase_steps"] < PAPER_PHASE_STEPS
            ):
                yield evaluation, _paper_results_report(
                    evaluation,
                    f"Run {evaluation['run_index'] + 1} of {evaluation['run_count']}, "
                    f"phase {phase}: {evaluation['phase_steps']:,}/"
                    f"{PAPER_PHASE_STEPS:,} steps, phase reward "
                    f"{evaluation['phase_reward']:.1f}",
                )
        evaluation["phase_steps"] = 0

        evaluation["results"][phase].append(evaluation["phase_reward"])
        evaluation["phase_reward"] = 0.0
        evaluation["state_action_count_summary"] = _state_action_count_summary(
            session
        )
        evaluation["hypothetical_reward_summary"] = {
            "contributions": session["hypothetical_reward_contributions"].copy(),
            "hypothesis_count": session["hypothetical_reward_hypothesis_count"],
        }
        wall_attempt_count, action_count, _ = _greedy_wall_attempt_statistics(
            session
        )
        evaluation["greedy_wall_attempt_summary"] = {
            "attempt_count": wall_attempt_count,
            "action_count": action_count,
        }
        completed_episodes, average_steps = (
            _average_episode_duration_statistics(session)
        )
        evaluation["average_episode_duration_summary"] = {
            "completed_episodes": completed_episodes,
            "average_steps": average_steps,
        }

        if phase == max(PAPER_PHASES):
            evaluation["run_index"] += 1
            evaluation["phase"] = 1
            evaluation["session"] = None
            progress = (
                f"Completed run {evaluation['run_index']} of {evaluation['run_count']}"
            )
        else:
            evaluation["phase"] += 1
            progress = (
                f"Run {evaluation['run_index'] + 1} of {evaluation['run_count']}, "
                f"phase {phase} complete"
            )

        yield evaluation, _paper_results_report(evaluation, progress)

    yield evaluation, _paper_results_report(
        evaluation,
        f"Completed all {evaluation['run_count']} independent runs",
    )
