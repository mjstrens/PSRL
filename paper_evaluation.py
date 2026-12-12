from __future__ import annotations

import math
import numpy as np

from bayesian_dp import (
    DEFAULT_REWARD_PRIOR_KAPPA,
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_TRANSITION_CONCENTRATION,
    DEFAULT_ZERO_REWARD_PROBABILITY,
    DP_MAX_ITERATIONS,
    DP_TOLERANCE,
)
from environment import DeardenMazeEnv
from pooled_mdp import PooledStrensBayesianDP
from training import (
    _average_episode_duration_statistics,
    _advance_training_step,
    _greedy_wall_attempt_statistics,
    init_session,
)

PAPER_PHASE_STEPS = 20_000
PAPER_PHASES = tuple(range(1, 9))
PAPER_RUN_COUNT = 16
BIG_MAZE_RUN_COUNT = 4
PAPER_PROGRESS_INTERVAL = 5_000


def _phase_length(big_maze: bool) -> int:
    return PAPER_PHASE_STEPS * (DeardenMazeEnv.BIG_MAZE_SCALE if big_maze else 1)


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
            "Tabular positive hypothetical reward allocation across all state-action pairs "
            f"(P × max(R, 0); n={hypothesis_count:,} sampled models; total≈0, "
            f"proportions undefined): {amounts}."
        )

    amounts = "; ".join(
        f"{label}={contributions[key]:.3f} "
        f"({contributions[key] / total:.1%})"
        for label, key in categories
    )
    return (
        "Tabular positive hypothetical reward allocation across all state-action pairs "
        f"(negative rewards ignored; P × max(R, 0); "
        f"n={hypothesis_count:,} sampled models; total={total:.3f}): "
        f"{amounts}."
    )


def _paper_results_report(evaluation: dict, progress: str = "") -> str:
    config = evaluation["config"]
    results = evaluation["results"]
    pooled_results = evaluation["pooled_results"]
    settings = (
        f"Settings: γ={config['gamma']:g}, immediate-neighbour support="
        f"{config['neighbors_only']}, wall states={config['include_wall_states']}, "
        f"maze={'big' if config['big_maze'] else 'standard'}, "
        f"reward prior σ₀={config['reward_prior_std']:g}, "
        f"P(reward=0)={config['zero_reward_probability']:.0%}, "
        f"reward model={'proper' if config['proper_reward_prior'] else 'legacy'}, "
        f"κ₀={config['reward_prior_kappa']:g}, "
        f"tabular α={config['transition_concentration']:g}, "
        f"pooled shared α={config['alpha_shared']:g}, "
        f"pooled local α={config['alpha_specific']:g}, "
        f"episode timeout={config['episode_step_limit'] or 'off'}, "
        f"independent runs={config['run_count']}."
    )
    paper_settings = (
        abs(config["gamma"] - 0.99) <= 1e-9
        and config["neighbors_only"]
        and not config["include_wall_states"]
        and not config["big_maze"]
        and config["reward_prior_std"] == DEFAULT_REWARD_PRIOR_STD
        and config["zero_reward_probability"] == DEFAULT_ZERO_REWARD_PROBABILITY
        and not config["proper_reward_prior"]
        and config["transition_concentration"] == DEFAULT_TRANSITION_CONCENTRATION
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
        f"Reward earned by each model within each {config.get('phase_length', PAPER_PHASE_STEPS):,}-step phase "
        "(mean ± standard error):",
        f"DP value iteration is capped at {DP_MAX_ITERATIONS} sweeps; if it misses "
        f"the {DP_TOLERANCE:g} tolerance, its last iterate is used as an approximation.",
        "",
    ]
    if config["big_maze"]:
        lines.extend([
            "| Phase | Tabular (n / mean ± SE) | Pooled (n / mean ± SE) |",
            "|---:|---:|---:|",
        ])
    else:
        lines.extend([
            "| Phase | Paper Maze reference | Tabular (n / mean ± SE) | Pooled (n / mean ± SE) |",
            "|---:|---:|---:|---:|",
        ])
    statistic_lines = []
    session = evaluation.get("session")
    pooled_session = evaluation.get("pooled_session")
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
                    "Tabular wall-transition P on policy-selected state-action pairs "
                    "in this run: "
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
                f"Tabular average completed episode duration in this run: {duration}."
            )
        else:
            statistic_lines.append(
                "Tabular average completed episode duration in this run: "
                f"{average_steps:.1f} steps (n={completed_episodes:,})."
            )
        if pooled_session is not None:
            pooled_count_summary = _state_action_count_summary(pooled_session)
            statistic_lines.append(
                "Pooled observed transitions per state-action pair in this run "
                f"(n={pooled_count_summary['pair_count']:,} pairs): "
                f"min={pooled_count_summary['min']}, "
                f"mean={pooled_count_summary['mean']:.2f}, "
                f"max={pooled_count_summary['max']}."
            )
            pooled_episodes, pooled_average_steps = (
                _average_episode_duration_statistics(pooled_session)
            )
            if pooled_average_steps is None:
                pooled_duration = (
                    "no completed episodes yet"
                    if pooled_episodes == 0
                    else "unavailable for earlier episodes"
                )
                statistic_lines.append(
                    f"Pooled average completed episode duration in this run: "
                    f"{pooled_duration}."
                )
            else:
                statistic_lines.append(
                    "Pooled average completed episode duration in this run: "
                    f"{pooled_average_steps:.1f} steps "
                    f"(n={pooled_episodes:,})."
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
            "Tabular observed transitions per state-action pair in this run "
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
            "Tabular policy-chosen commands targeting internal wall cells before slip "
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
                    "Tabular average completed episode duration in the last completed run: "
                    f"{duration}."
                )
            else:
                statistic_lines.append(
                    "Tabular average completed episode duration in the last completed run: "
                    f"{average_steps:.1f} steps (n={completed_episodes:,})."
                )
        pooled_count_summary = evaluation.get(
            "pooled_state_action_count_summary"
        )
        if pooled_count_summary is not None:
            statistic_lines.append(
                "Pooled observed transitions per state-action pair in the last "
                f"completed run (n={pooled_count_summary['pair_count']:,} pairs): "
                f"min={pooled_count_summary['min']}, "
                f"mean={pooled_count_summary['mean']:.2f}, "
                f"max={pooled_count_summary['max']}."
            )
        pooled_duration_summary = evaluation.get(
            "pooled_average_episode_duration_summary"
        )
        if pooled_duration_summary is not None:
            completed_episodes = pooled_duration_summary["completed_episodes"]
            average_steps = pooled_duration_summary["average_steps"]
            if average_steps is None:
                duration = (
                    "no completed episodes"
                    if completed_episodes == 0
                    else "unavailable"
                )
                statistic_lines.append(
                    "Pooled average completed episode duration in the last "
                    f"completed run: {duration}."
                )
            else:
                statistic_lines.append(
                    "Pooled average completed episode duration in the last "
                    f"completed run: {average_steps:.1f} steps "
                    f"(n={completed_episodes:,})."
                )
    lines[3:3] = statistic_lines

    paper_values = {1: "750 ± 6", 2: "1763 ± 7", 8: "1864 ± 3"}

    def phase_summary(values: list[float]) -> str:
        if not values:
            return "—"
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
        return f"{len(values)} / {mean:.1f} ± {se_text}"

    for phase in PAPER_PHASES:
        reference = "" if config["big_maze"] else f"{paper_values.get(phase, '—')} | "
        lines.append(
            f"| {phase} | {reference}"
            f"{phase_summary(results[phase])} | "
            f"{phase_summary(pooled_results[phase])} |"
        )
    note = (
        "Both model columns use the same run seeds. This evaluation computes SE as "
        "sample standard deviation divided by sqrt(n); it is undefined for n < 2."
    )
    if not config["big_maze"]:
        note = (
            f"The paper reports {PAPER_RUN_COUNT} independent Maze runs. {note} "
            "The paper does not define the statistic behind its ± values. "
            "Reference results are reported for phases 1, 2, and 8; other rows show "
            "additional phase returns."
        )
    lines.extend(["", note])
    return "\n".join(lines)

def reset_paper_evaluation(
    gamma: float,
    neighbors_only: bool,
    include_wall_states: bool,
    reward_prior_std: float,
    zero_reward_probability: float,
    episode_step_limit: int,
    run_count: int,
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
    alpha_shared: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
    alpha_specific: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
    proper_reward_prior: bool = False,
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    big_maze: bool = False,
):
    for name, value in (
        ("transition_concentration", transition_concentration),
        ("alpha_shared", alpha_shared),
        ("alpha_specific", alpha_specific),
        ("reward_prior_kappa", reward_prior_kappa),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be greater than 0.")
    if proper_reward_prior and zero_reward_probability != 0.0:
        raise ValueError("The proper reward prior requires zero_reward_probability=0.")
    if big_maze and not neighbors_only:
        raise ValueError("Big Maze requires immediate-neighbour successors.")
    evaluation = {
        "config": {
            "gamma": float(gamma),
            "neighbors_only": bool(neighbors_only),
            "include_wall_states": bool(include_wall_states),
            "big_maze": bool(big_maze),
            "reward_prior_std": float(reward_prior_std),
            "zero_reward_probability": float(zero_reward_probability),
            "proper_reward_prior": bool(proper_reward_prior),
            "reward_prior_kappa": float(reward_prior_kappa),
            "episode_step_limit": int(episode_step_limit),
            "run_count": int(run_count),
            "phase_length": _phase_length(big_maze),
            "transition_concentration": float(transition_concentration),
            "alpha_shared": float(alpha_shared),
            "alpha_specific": float(alpha_specific),
        },
        "run_index": 0,
        "run_count": int(run_count),
        "phase": 1,
        "phase_steps": 0,
        "phase_reward": 0.0,
        "pooled_phase_reward": 0.0,
        "session": None,
        "pooled_session": None,
        "state_action_count_summary": None,
        "pooled_state_action_count_summary": None,
        "hypothetical_reward_summary": None,
        "greedy_wall_attempt_summary": None,
        "average_episode_duration_summary": None,
        "pooled_average_episode_duration_summary": None,
        "results": {phase: [] for phase in PAPER_PHASES},
        "pooled_results": {phase: [] for phase in PAPER_PHASES},
    }
    return evaluation, _paper_results_report(evaluation)

def stop_paper_evaluation(evaluation: dict | None):
    if evaluation is None:
        return None, "No paper evaluation is in progress."
    progress = (
        f"Paused at run {evaluation['run_index'] + 1} of {evaluation['run_count']}, "
        f"phase {evaluation['phase']}, "
        f"{evaluation['phase_steps']:,}/"
        f"{evaluation['config'].get('phase_length', PAPER_PHASE_STEPS):,} steps, "
        f"tabular reward {evaluation['phase_reward']:.1f}, "
        f"pooled reward {evaluation['pooled_phase_reward']:.1f}"
    )
    return evaluation, _paper_results_report(evaluation, progress)

def run_paper_evaluation(
    gamma: float,
    neighbors_only: bool,
    include_wall_states: bool,
    reward_prior_std: float,
    zero_reward_probability: float,
    episode_step_limit: int,
    run_count: int,
    evaluation: dict | None,
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION,
    alpha_shared: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED,
    alpha_specific: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC,
    proper_reward_prior: bool = False,
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA,
    big_maze: bool = False,
):
    config = {
        "gamma": float(gamma),
        "neighbors_only": bool(neighbors_only),
        "include_wall_states": bool(include_wall_states),
        "big_maze": bool(big_maze),
        "reward_prior_std": float(reward_prior_std),
        "zero_reward_probability": float(zero_reward_probability),
        "proper_reward_prior": bool(proper_reward_prior),
        "reward_prior_kappa": float(reward_prior_kappa),
        "episode_step_limit": int(episode_step_limit),
        "run_count": int(run_count),
        "phase_length": _phase_length(big_maze),
        "transition_concentration": float(transition_concentration),
        "alpha_shared": float(alpha_shared),
        "alpha_specific": float(alpha_specific),
    }
    previous_config = None if evaluation is None else dict(evaluation["config"])
    if previous_config is not None:
        previous_config.setdefault("phase_length", PAPER_PHASE_STEPS)
    if previous_config != config:
        evaluation, _ = reset_paper_evaluation(
            gamma,
            neighbors_only,
            include_wall_states,
            reward_prior_std,
            zero_reward_probability,
            episode_step_limit,
            run_count,
            transition_concentration,
            alpha_shared,
            alpha_specific,
            proper_reward_prior,
            reward_prior_kappa,
            big_maze,
        )
    else:
        evaluation["config"]["phase_length"] = config["phase_length"]

    while evaluation["run_index"] < evaluation["run_count"]:
        if evaluation["session"] is None:
            seed = 7 + evaluation["run_index"]
            evaluation["session"] = init_session(
                gamma,
                seed=seed,
                neighbors_only=neighbors_only,
                include_wall_states=include_wall_states,
                episode_step_limit=episode_step_limit,
                reward_prior_std=reward_prior_std,
                zero_reward_probability=zero_reward_probability,
                transition_concentration=transition_concentration,
                alpha_shared=alpha_shared,
                alpha_specific=alpha_specific,
                proper_reward_prior=proper_reward_prior,
                reward_prior_kappa=reward_prior_kappa,
                big_maze=big_maze,
            )
            evaluation["pooled_session"] = init_session(
                gamma,
                seed=seed,
                neighbors_only=neighbors_only,
                include_wall_states=include_wall_states,
                episode_step_limit=episode_step_limit,
                reward_prior_std=reward_prior_std,
                zero_reward_probability=zero_reward_probability,
                posterior_model="pooled",
                transition_concentration=transition_concentration,
                alpha_shared=alpha_shared,
                alpha_specific=alpha_specific,
                proper_reward_prior=proper_reward_prior,
                reward_prior_kappa=reward_prior_kappa,
                big_maze=big_maze,
            )

        phase = evaluation["phase"]
        session = evaluation["session"]
        pooled_session = evaluation["pooled_session"]
        while evaluation["phase_steps"] < config["phase_length"]:
            tabular_step = _advance_training_step(session)
            pooled_step = _advance_training_step(pooled_session)
            evaluation["phase_reward"] += tabular_step["reward"]
            evaluation["pooled_phase_reward"] += pooled_step["reward"]
            evaluation["phase_steps"] += 1
            if (
                evaluation["phase_steps"] % PAPER_PROGRESS_INTERVAL == 0
                and evaluation["phase_steps"] < config["phase_length"]
            ):
                yield evaluation, _paper_results_report(
                    evaluation,
                    f"Run {evaluation['run_index'] + 1} of {evaluation['run_count']}, "
                    f"phase {phase}: {evaluation['phase_steps']:,}/"
                    f"{config['phase_length']:,} steps, tabular reward "
                    f"{evaluation['phase_reward']:.1f}, pooled reward "
                    f"{evaluation['pooled_phase_reward']:.1f}",
                )
        evaluation["phase_steps"] = 0

        evaluation["results"][phase].append(evaluation["phase_reward"])
        evaluation["pooled_results"][phase].append(
            evaluation["pooled_phase_reward"]
        )
        evaluation["phase_reward"] = 0.0
        evaluation["pooled_phase_reward"] = 0.0
        evaluation["state_action_count_summary"] = _state_action_count_summary(
            session
        )
        evaluation["pooled_state_action_count_summary"] = (
            _state_action_count_summary(pooled_session)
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
        pooled_completed_episodes, pooled_average_steps = (
            _average_episode_duration_statistics(pooled_session)
        )
        evaluation["pooled_average_episode_duration_summary"] = {
            "completed_episodes": pooled_completed_episodes,
            "average_steps": pooled_average_steps,
        }

        if phase == max(PAPER_PHASES):
            evaluation["run_index"] += 1
            evaluation["phase"] = 1
            evaluation["session"] = None
            evaluation["pooled_session"] = None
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
