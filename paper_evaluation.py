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
    ENVIRONMENT_RIVERSWIM,
    _average_episode_duration_statistics,
    _advance_training_step,
    _greedy_wall_attempt_statistics,
    init_session,
)
from ucbvi import GREEDY_BONUS_SCALE, THEORY_BONUS_SCALE

PAPER_PHASE_STEPS = 20_000
PAPER_PHASES = tuple(range(1, 9))
PAPER_RUN_COUNT = 16
BIG_MAZE_RUN_COUNT = 4
PAPER_PROGRESS_INTERVAL = 5_000
# fixed bonus scale per UCBVI variant
UCBVI_MODEL_SCALES = {
    "ucbvi_theory": THEORY_BONUS_SCALE,
    "ucbvi_greedy": GREEDY_BONUS_SCALE,
}
MODEL_FREE_LABELS = {
    "qlearning": "Q-learning",
    "double_q": "Double Q-learning",
    "delayed_q": "Delayed Q-learning",
    "rmax": "R-Max",
}
# columns follow the UI order: model-free then model-based, oldest first
PAPER_MODELS = (
    "qlearning", "delayed_q", "double_q",
    "tabular", "rmax", *UCBVI_MODEL_SCALES, "pooled",
)
EXTRA_MODELS = (*UCBVI_MODEL_SCALES, *MODEL_FREE_LABELS)
DEFAULT_PAPER_MODELS = ("tabular", "pooled")
MODEL_YEARS = {
    "qlearning": 1989,
    "delayed_q": 2006,
    "double_q": 2010,
    "tabular": 2000,
    "rmax": 2002,
    "ucbvi_theory": 2017,
    "ucbvi_greedy": 2017,
    "pooled": 2026,
}
_MODEL_NAMES = {
    "tabular": "Tabular PSRL",
    "pooled": "Pooled PSRL",
    "ucbvi_theory": "UCBVI-BF theory",
    "ucbvi_greedy": "UCBVI-BF greedy",
    **MODEL_FREE_LABELS,
}
MODEL_COLUMN_LABELS = {
    model: f"{name} ({MODEL_YEARS[model]})" for model, name in _MODEL_NAMES.items()
}
MODEL_PROGRESS_LABELS = {
    "tabular": "tabular",
    "pooled": "pooled",
    "ucbvi_theory": "UCBVI-BF theory",
    "ucbvi_greedy": "UCBVI-BF greedy",
    **MODEL_FREE_LABELS,
}
# evaluation-dict keys holding each model's live session, per-phase results,
# and in-progress phase reward
MODEL_KEYS = {
    "tabular": ("session", "results", "phase_reward"),
    "pooled": ("pooled_session", "pooled_results", "pooled_phase_reward"),
    **{
        model: (f"{model}_session", f"{model}_results", f"{model}_phase_reward")
        for model in EXTRA_MODELS
    },
}


def _normalize_models(models) -> tuple[str, ...]:
    selected = {str(model) for model in models}
    unknown = selected - set(PAPER_MODELS)
    if unknown:
        raise ValueError(f"Unknown paper-evaluation model(s): {sorted(unknown)}")
    if not selected:
        raise ValueError("Select at least one model to evaluate.")
    return tuple(model for model in PAPER_MODELS if model in selected)


def _phase_reward_text(evaluation: dict) -> str:
    return ", ".join(
        f"{MODEL_PROGRESS_LABELS[model]} reward {evaluation[MODEL_KEYS[model][2]]:.1f}"
        for model in evaluation["config"].get("models", DEFAULT_PAPER_MODELS)
    )


def _ucbvi_statistic_lines(evaluation: dict, model: str) -> list[str]:
    label = MODEL_PROGRESS_LABELS[model]
    lines = []
    session = evaluation.get(f"{model}_session")
    if session is not None:
        scope = "in this run"
        count_summary = _state_action_count_summary(session)
        completed, average = _average_episode_duration_statistics(session)
    else:
        scope = "in the last completed run"
        count_summary = evaluation.get(f"{model}_state_action_count_summary")
        duration = evaluation.get(f"{model}_average_episode_duration_summary")
        completed, average = (
            (duration["completed_episodes"], duration["average_steps"])
            if duration is not None
            else (0, None)
        )
    if count_summary is not None:
        lines.append(
            f"{label} observed transitions per state-action pair {scope} "
            f"(n={count_summary['pair_count']:,} pairs): "
            f"min={count_summary['min']}, mean={count_summary['mean']:.2f}, "
            f"max={count_summary['max']}."
        )
    if average is not None:
        lines.append(
            f"{label} average completed episode duration {scope}: "
            f"{average:.1f} steps (n={completed:,})."
        )
    return lines


RIVERSWIM_PHASE_STEPS = 1250


def _phase_length(big_maze: bool, river_swim: dict | None = None) -> int:
    if river_swim:
        return RIVERSWIM_PHASE_STEPS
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
    models = config.get("models", DEFAULT_PAPER_MODELS)
    settings = (
        f"Settings: γ={config['gamma']:g}, immediate-neighbour support="
        f"{config['neighbors_only']}, wall states={config['include_wall_states']}, "
        f"maze={'big' if config['big_maze'] else 'standard'}, "
        + (
            "environment=RiverSwim "
            f"({', '.join(f'{k}={v:g}' for k, v in config['river_swim'].items())}), "
            if config.get("river_swim") else ""
        ) +
        f"stochastic reward={config.get('stochastic_reward', False)}, "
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
    ucbvi_models = [model for model in models if model in UCBVI_MODEL_SCALES]
    if ucbvi_models:
        settings += " " + ", ".join(
            f"{MODEL_PROGRESS_LABELS[model]} bonus scale={UCBVI_MODEL_SCALES[model]:g}"
            for model in ucbvi_models
        ) + "."
    paper_settings = (
        abs(config["gamma"] - 0.99) <= 1e-9
        and config["neighbors_only"]
        and not config["include_wall_states"]
        and not config["big_maze"]
        and not config.get("river_swim")
        and not config.get("stochastic_reward", False)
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
    model_headers = " | ".join(
        MODEL_COLUMN_LABELS[model] for model in models
    )
    separator = "|---:|---:|" + "---:|" * len(models)
    show_reference = (
        not config["big_maze"]
        and not config.get("stochastic_reward", False)
        and not config.get("river_swim")
    )
    if not show_reference:
        lines.extend([f"| Phase | Runs | {model_headers} |", separator])
    else:
        lines.extend([
            f"| Phase | Runs | Strens 2000 published | {model_headers} |",
            "|---:|---:|" + "---:|" * (len(models) + 1),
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
    for model in models:
        if model in EXTRA_MODELS:
            statistic_lines.extend(_ucbvi_statistic_lines(evaluation, model))

    paper_values = {1: "750 ± 6", 2: "1763 ± 7", 8: "1864 ± 3"}

    def phase_summary(values: list[float], bold: bool = False) -> str:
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
        text = f"{mean:.1f} ± {se_text}"
        return f"**{text}**" if bold else text

    for phase in PAPER_PHASES:
        reference = f"{paper_values.get(phase, '—')} | " if show_reference else ""
        run_count = len(evaluation[MODEL_KEYS[models[0]][1]][phase])
        phase_values = [evaluation[MODEL_KEYS[model][1]][phase] for model in models]
        means = [float(np.mean(values)) if values else None for values in phase_values]
        observed_means = [mean for mean in means if mean is not None]
        # bold the best displayed mean in the row (ties included), unless all are equal
        rounded = {round(mean, 1) for mean in observed_means}
        best = max(rounded) if len(rounded) > 1 else None
        lines.append(
            f"| {phase} | {run_count or '—'} | {reference}"
            + " | ".join(
                phase_summary(
                    values,
                    bold=best is not None and mean is not None and round(mean, 1) == best,
                )
                for values, mean in zip(phase_values, means)
            )
            + " |"
        )
    note = (
        "The best mean in each row is bold. All model columns use the same run seeds. This evaluation computes SE as "
        "sample standard deviation divided by sqrt(n); it is undefined for n < 2. "
        "Reported reward is the expected reward at each goal (the number of flags held), "
        "not the stochastic reward the agent observes."
    )
    if show_reference:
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
    stochastic_reward: bool | None = None,
    models: tuple[str, ...] | list[str] = DEFAULT_PAPER_MODELS,
    river_swim: dict | None = None,
):
    models = _normalize_models(models)
    stochastic_reward = big_maze if stochastic_reward is None else bool(stochastic_reward)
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
            "stochastic_reward": stochastic_reward,
            "river_swim": dict(river_swim) if river_swim else None,
            "reward_prior_std": float(reward_prior_std),
            "zero_reward_probability": float(zero_reward_probability),
            "proper_reward_prior": bool(proper_reward_prior),
            "reward_prior_kappa": float(reward_prior_kappa),
            "episode_step_limit": int(episode_step_limit),
            "run_count": int(run_count),
            "phase_length": _phase_length(big_maze, river_swim),
            "transition_concentration": float(transition_concentration),
            "alpha_shared": float(alpha_shared),
            "alpha_specific": float(alpha_specific),
            "models": models,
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
        **{
            key: value
            for model in EXTRA_MODELS
            for key, value in (
                (f"{model}_phase_reward", 0.0),
                (f"{model}_session", None),
                (f"{model}_results", {phase: [] for phase in PAPER_PHASES}),
                (f"{model}_state_action_count_summary", None),
                (f"{model}_average_episode_duration_summary", None),
            )
        },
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
        f"{_phase_reward_text(evaluation)}"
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
    stochastic_reward: bool | None = None,
    models: tuple[str, ...] | list[str] = DEFAULT_PAPER_MODELS,
    river_swim: dict | None = None,
):
    models = _normalize_models(models)
    stochastic_reward = big_maze if stochastic_reward is None else bool(stochastic_reward)
    config = {
        "gamma": float(gamma),
        "neighbors_only": bool(neighbors_only),
        "include_wall_states": bool(include_wall_states),
        "big_maze": bool(big_maze),
        "stochastic_reward": stochastic_reward,
        "river_swim": dict(river_swim) if river_swim else None,
        "reward_prior_std": float(reward_prior_std),
        "zero_reward_probability": float(zero_reward_probability),
        "proper_reward_prior": bool(proper_reward_prior),
        "reward_prior_kappa": float(reward_prior_kappa),
        "episode_step_limit": int(episode_step_limit),
        "run_count": int(run_count),
        "phase_length": _phase_length(big_maze, river_swim),
        "transition_concentration": float(transition_concentration),
        "alpha_shared": float(alpha_shared),
        "alpha_specific": float(alpha_specific),
        "models": models,
    }
    previous_config = None if evaluation is None else dict(evaluation["config"])
    if previous_config is not None:
        previous_config.setdefault("phase_length", PAPER_PHASE_STEPS)
        previous_config.setdefault("models", DEFAULT_PAPER_MODELS)
        previous_config.setdefault("river_swim", None)
        previous_config.setdefault("stochastic_reward", previous_config["big_maze"])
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
            stochastic_reward,
            models,
            river_swim,
        )
    else:
        evaluation["config"]["phase_length"] = config["phase_length"]

    session_options = dict(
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
        stochastic_reward=stochastic_reward,
        **(
            {"environment": ENVIRONMENT_RIVERSWIM, "river_swim": river_swim}
            if river_swim else {}
        ),
    )
    model_options = {
        "tabular": {},
        "pooled": {"posterior_model": "pooled"},
        **{
            model: {"algorithm": "ucbvi", "ucbvi_bonus_scale": scale}
            for model, scale in UCBVI_MODEL_SCALES.items()
        },
        **{model: {"algorithm": model} for model in MODEL_FREE_LABELS},
    }

    while evaluation["run_index"] < evaluation["run_count"]:
        if evaluation[MODEL_KEYS[models[0]][0]] is None:
            seed = 7 + evaluation["run_index"]
            for model in models:
                evaluation[MODEL_KEYS[model][0]] = init_session(
                    gamma, seed=seed, **session_options, **model_options[model]
                )

        phase = evaluation["phase"]
        sessions = {model: evaluation[MODEL_KEYS[model][0]] for model in models}
        while evaluation["phase_steps"] < config["phase_length"]:
            for model in models:
                step = _advance_training_step(sessions[model])
                evaluation[MODEL_KEYS[model][2]] += step.get("expected_reward", step["reward"])
            evaluation["phase_steps"] += 1
            if (
                evaluation["phase_steps"] % PAPER_PROGRESS_INTERVAL == 0
                and evaluation["phase_steps"] < config["phase_length"]
            ):
                yield evaluation, _paper_results_report(
                    evaluation,
                    f"Run {evaluation['run_index'] + 1} of {evaluation['run_count']}, "
                    f"phase {phase}: {evaluation['phase_steps']:,}/"
                    f"{config['phase_length']:,} steps, "
                    f"{_phase_reward_text(evaluation)}",
                )
        evaluation["phase_steps"] = 0

        for model in models:
            _, results_key, reward_key = MODEL_KEYS[model]
            evaluation[results_key][phase].append(evaluation[reward_key])
            evaluation[reward_key] = 0.0
        for model, prefix in (
            ("pooled", "pooled_"),
            *((name, f"{name}_") for name in EXTRA_MODELS),
        ):
            if model in sessions:
                evaluation[f"{prefix}state_action_count_summary"] = (
                    _state_action_count_summary(sessions[model])
                )
                completed_episodes, average_steps = (
                    _average_episode_duration_statistics(sessions[model])
                )
                evaluation[f"{prefix}average_episode_duration_summary"] = {
                    "completed_episodes": completed_episodes,
                    "average_steps": average_steps,
                }
        if "tabular" in sessions:
            session = sessions["tabular"]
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
            for model in models:
                evaluation[MODEL_KEYS[model][0]] = None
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
