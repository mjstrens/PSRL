from __future__ import annotations

import math
from time import thread_time
import numpy as np

from algorithms.bayesian_dp import (
    DEFAULT_REWARD_PRIOR_KAPPA,
    DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_TRANSITION_CONCENTRATION,
    DEFAULT_ZERO_REWARD_PROBABILITY,
)
from environments.dearden_maze import DeardenMazeEnv
from algorithms.pooled_mdp import PooledStrensBayesianDP
from planning.value_iteration import DP_MAX_ITERATIONS, DP_TOLERANCE
from training.loop import _average_episode_duration_statistics, _advance_training_step
from training.session import (
    BIG_MAZE_DEFAULT_REWARD_PRIOR_STD,
    DEFAULT_BOSS_POSTERIOR_SAMPLES,
    DEFAULT_POSTERIOR_SAMPLES,
    DEFAULT_RESAMPLING_THRESHOLD,
    DEFAULT_RIVER_SWIM_OPTIONS,
    DEFAULT_TRAINING_PROPER_REWARD_PRIOR,
    DEFAULT_TRAINING_STOCHASTIC_REWARD,
    ENVIRONMENT_DEARDEN,
    ENVIRONMENT_RIVERSWIM,
    RESAMPLING_COUNT_THRESHOLD,
    RESAMPLING_FIXED_INTERVAL,
    environment_default_gamma,
    init_session,
    posterior_sampling_variant_name,
    riverswim_episode_steps,
    validate_resampling_options,
)
from algorithms.ucbvi import GREEDY_BONUS_SCALE, THEORY_BONUS_SCALE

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
BOSS_MODELS = {"boss_tabular": "tabular", "boss_pooled": "pooled"}
# Columns follow the evaluation selection tree.
PAPER_MODELS = (
    "tabular", "pooled", *BOSS_MODELS, *UCBVI_MODEL_SCALES, "rmax",
    "qlearning", "delayed_q", "double_q",
)
EXTRA_MODELS = (*BOSS_MODELS, *UCBVI_MODEL_SCALES, *MODEL_FREE_LABELS)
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
    "boss_tabular": 2009,
    "boss_pooled": 2009,
}
MODEL_COLUMN_LABELS = {
    "tabular": "PSRL [Tabular]",
    "pooled": "PSRL [Pooled]",
    "boss_tabular": "BOSS [Tabular]",
    "boss_pooled": "BOSS [Pooled]",
    "ucbvi_theory": "UCBVI [Theory: bonus=1]",
    "ucbvi_greedy": "UCBVI [Greedy limit: bonus=1e-6]",
    **MODEL_FREE_LABELS,
}
MODEL_CITATIONS = {
    "tabular": "Strens, 2000",
    "pooled": "N/A, 2026",
    "boss_tabular": "Asmuth et al., 2009",
    "boss_pooled": "N/A, 2026",
    "ucbvi_theory": "Azar et al., 2017",
    "ucbvi_greedy": "Azar et al., 2017",
    "rmax": "Brafman & Tennenholtz, 2002",
    "qlearning": "Watkins, 1989",
    "delayed_q": "Strehl et al., 2006",
    "double_q": "van Hasselt, 2010",
}
MODEL_PROGRESS_LABELS = {
    "tabular": "tabular",
    "pooled": "pooled",
    "ucbvi_theory": "UCBVI-BF theory",
    "ucbvi_greedy": "UCBVI-BF greedy",
    **{model: MODEL_COLUMN_LABELS[model] for model in BOSS_MODELS},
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


def _model_column_label(model: str, config: dict) -> str:
    if model in ("tabular", "pooled"):
        variant = posterior_sampling_variant_name(
            config.get("posterior_samples", DEFAULT_POSTERIOR_SAMPLES),
            config.get("resampling_strategy", RESAMPLING_FIXED_INTERVAL),
        )
        if variant != "Strens PSRL":
            prefix = "Tabular" if model == "tabular" else "Pooled"
            return f"{variant} [{prefix}]"
    return MODEL_COLUMN_LABELS[model]


def _model_citation(model: str, config: dict) -> str:
    if model == "tabular" and _model_column_label(model, config).startswith("BOSS ["):
        return "Asmuth et al., 2009"
    return MODEL_CITATIONS[model]


def _model_custom_settings(model: str, config: dict) -> str:
    changes = []

    def add(label, value, default):
        same = (
            math.isclose(value, default, rel_tol=1e-9, abs_tol=1e-12)
            if isinstance(value, (int, float)) and isinstance(default, (int, float))
            else value == default
        )
        if not same:
            text = (
                ("on" if value else "off") if isinstance(value, bool)
                else f"{value:.3g}" if isinstance(value, (int, float))
                else str(value)
            )
            changes.append(f"{label}={text}")

    river = config.get("river_swim")
    big_maze = bool(config["big_maze"]) and not river
    posterior = BOSS_MODELS.get(model, model)
    bayesian = posterior in ("tabular", "pooled")
    model_based = bayesian or model in UCBVI_MODEL_SCALES or model == "rmax"
    environment = ENVIRONMENT_RIVERSWIM if river else ENVIRONMENT_DEARDEN
    add("γ", config["gamma"], environment_default_gamma(environment, big_maze))
    if river:
        for key, label in (
            ("n_states", "states"), ("p_right", "p_right"),
            ("reward_left", "left reward"), ("reward_right", "right reward"),
        ):
            default = DEFAULT_RIVER_SWIM_OPTIONS[key]
            add(label, river.get(key, default), default)
        episodic = bool(river.get("episodic", False))
        add("task", "episodic" if episodic else "continuing", "continuing")
        if episodic:
            add(
                "timeout", config["episode_step_limit"],
                riverswim_episode_steps(river.get("n_states", DEFAULT_RIVER_SWIM_OPTIONS["n_states"])),
            )
        if model_based:
            add("neighbour-only successors", bool(river.get("neighbors_only", False)), False)
    else:
        add("timeout", config["episode_step_limit"], 0)
        add("wall states", config["include_wall_states"], False)
        add(
            "stochastic rewards", config["stochastic_reward"],
            DEFAULT_TRAINING_STOCHASTIC_REWARD,
        )
        if model_based:
            add("neighbour-only successors", config["neighbors_only"], True)
    if bayesian:
        proper = config["proper_reward_prior"]
        add(
            "reward prior", "proper" if proper else "legacy",
            "proper" if DEFAULT_TRAINING_PROPER_REWARD_PRIOR else "legacy",
        )
        add(
            "σ₀", config["reward_prior_std"],
            BIG_MAZE_DEFAULT_REWARD_PRIOR_STD if big_maze else DEFAULT_REWARD_PRIOR_STD,
        )
        if proper:
            add("κ₀", config["reward_prior_kappa"], DEFAULT_REWARD_PRIOR_KAPPA)
        else:
            add("P(reward=0)", config["zero_reward_probability"], DEFAULT_ZERO_REWARD_PROBABILITY)
        if posterior == "tabular":
            add("tabular α", config["transition_concentration"], DEFAULT_TRANSITION_CONCENTRATION)
        else:
            add("shared α", config["alpha_shared"], PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED)
            add("local α", config["alpha_specific"], PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC)
    return "<br>".join(changes) or "—"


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


def _paper_results_report(evaluation: dict, progress: str = "") -> str:
    config = evaluation["config"]
    models = config.get("models", DEFAULT_PAPER_MODELS)
    ready = (
        f"Ready: Run {evaluation['run_index'] + 1} of {evaluation['run_count']}, "
        f"phase {evaluation['phase']}: {evaluation['phase_steps']:,}/"
        f"{config.get('phase_length', PAPER_PHASE_STEPS):,} steps"
        if evaluation["run_index"] < evaluation["run_count"]
        else f"Completed all {evaluation['run_count']} independent runs"
    )
    task = "RiverSwim" if config.get("river_swim") else "Big Maze" if config["big_maze"] else "Dearden Maze"
    lines = [
        f"Progress: {progress or ready}",
        "",
        f"{task}: reward earned by each model within each {config.get('phase_length', PAPER_PHASE_STEPS):,}-step phase "
        "(mean ± standard error):",
        "",
    ]
    model_headers = " | ".join(
        _model_column_label(model, config) for model in models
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
    citations = " | ".join(_model_citation(model, config) for model in models)
    reference_citation = "Strens, 2000 | " if show_reference else ""
    lines.append(f"| Author, year | | {reference_citation}{citations} |")
    custom = " | ".join(_model_custom_settings(model, config) for model in models)
    reference_custom = "— | " if show_reference else ""
    lines.append(f"| Custom | | {reference_custom}{custom} |")
    statistic_lines = []
    session = evaluation.get("session")
    pooled_session = evaluation.get("pooled_session")
    if session is not None:
        count_summary = _state_action_count_summary(session)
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
    if count_summary is not None:
        statistic_lines.append(
            "Tabular observed transitions per state-action pair in this run "
            f"(n={count_summary['pair_count']:,} pairs): "
            f"min={count_summary['min']}, mean={count_summary['mean']:.2f}, "
            f"max={count_summary['max']}.",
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
    cpu_times = evaluation.get("cpu_times", {})
    timing_cells = " | ".join(
        "—" if cpu_times.get(model) is None else f"{cpu_times[model]:.1f}"
        for model in models
    )
    reference_cpu = "— | " if show_reference else ""
    lines.append(f"| Total CPU time (s) | | {reference_cpu}{timing_cells} |")
    note = (
        "Custom lists relevant overrides from the initial Training defaults for the selected environment; "
        "numeric values use 3 significant figures; — means none. "
        "CPU time totals evaluation-worker-thread seconds across all phases and runs, including "
        "initialization and planning but excluding plotting and pauses; — means unavailable. "
        "The best mean in each row is bold. All model columns use the same run seeds. This evaluation computes SE as "
        "sample standard deviation divided by sqrt(n); it is undefined for n < 2. "
        "Reported reward sums the true expected reward for each visited state-action pair "
        "(to reduce variance); "
        "agents still learn from the rewards they observe. "
        f"DP value iteration is capped at {DP_MAX_ITERATIONS} sweeps; if it misses "
        f"the {DP_TOLERANCE:g} tolerance, its last iterate is used as an approximation."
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
    posterior_samples: int = DEFAULT_POSTERIOR_SAMPLES,
    resampling_strategy: str = RESAMPLING_FIXED_INTERVAL,
    resampling_threshold: int = DEFAULT_RESAMPLING_THRESHOLD,
    boss_posterior_samples: int = DEFAULT_BOSS_POSTERIOR_SAMPLES,
    boss_resampling_strategy: str = RESAMPLING_COUNT_THRESHOLD,
    boss_resampling_threshold: int = DEFAULT_RESAMPLING_THRESHOLD,
):
    models = _normalize_models(models)
    posterior_samples, resampling_strategy, resampling_threshold = (
        validate_resampling_options(
            posterior_samples, resampling_strategy, resampling_threshold
        )
    )
    if not any(model in ("tabular", "pooled") for model in models):
        posterior_samples = DEFAULT_POSTERIOR_SAMPLES
        resampling_strategy = RESAMPLING_FIXED_INTERVAL
        resampling_threshold = DEFAULT_RESAMPLING_THRESHOLD
    boss_posterior_samples, boss_resampling_strategy, boss_resampling_threshold = (
        validate_resampling_options(
            boss_posterior_samples, boss_resampling_strategy, boss_resampling_threshold
        )
    )
    if not any(model in BOSS_MODELS for model in models):
        boss_posterior_samples = DEFAULT_BOSS_POSTERIOR_SAMPLES
        boss_resampling_strategy = RESAMPLING_COUNT_THRESHOLD
        boss_resampling_threshold = DEFAULT_RESAMPLING_THRESHOLD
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
            "posterior_samples": posterior_samples,
            "resampling_strategy": resampling_strategy,
            "resampling_threshold": resampling_threshold,
            "boss_posterior_samples": boss_posterior_samples,
            "boss_resampling_strategy": boss_resampling_strategy,
            "boss_resampling_threshold": boss_resampling_threshold,
        },
        "run_index": 0,
        "run_count": int(run_count),
        "phase": 1,
        "phase_steps": 0,
        "cpu_times": {model: 0.0 for model in models},
        "phase_reward": 0.0,
        "pooled_phase_reward": 0.0,
        "session": None,
        "pooled_session": None,
        "state_action_count_summary": None,
        "pooled_state_action_count_summary": None,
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
        f"{evaluation['config'].get('phase_length', PAPER_PHASE_STEPS):,} steps"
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
    posterior_samples: int = DEFAULT_POSTERIOR_SAMPLES,
    resampling_strategy: str = RESAMPLING_FIXED_INTERVAL,
    resampling_threshold: int = DEFAULT_RESAMPLING_THRESHOLD,
    boss_posterior_samples: int = DEFAULT_BOSS_POSTERIOR_SAMPLES,
    boss_resampling_strategy: str = RESAMPLING_COUNT_THRESHOLD,
    boss_resampling_threshold: int = DEFAULT_RESAMPLING_THRESHOLD,
):
    models = _normalize_models(models)
    posterior_samples, resampling_strategy, resampling_threshold = (
        validate_resampling_options(
            posterior_samples, resampling_strategy, resampling_threshold
        )
    )
    if not any(model in ("tabular", "pooled") for model in models):
        posterior_samples = DEFAULT_POSTERIOR_SAMPLES
        resampling_strategy = RESAMPLING_FIXED_INTERVAL
        resampling_threshold = DEFAULT_RESAMPLING_THRESHOLD
    boss_posterior_samples, boss_resampling_strategy, boss_resampling_threshold = (
        validate_resampling_options(
            boss_posterior_samples, boss_resampling_strategy, boss_resampling_threshold
        )
    )
    if not any(model in BOSS_MODELS for model in models):
        boss_posterior_samples = DEFAULT_BOSS_POSTERIOR_SAMPLES
        boss_resampling_strategy = RESAMPLING_COUNT_THRESHOLD
        boss_resampling_threshold = DEFAULT_RESAMPLING_THRESHOLD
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
        "posterior_samples": posterior_samples,
        "resampling_strategy": resampling_strategy,
        "resampling_threshold": resampling_threshold,
        "boss_posterior_samples": boss_posterior_samples,
        "boss_resampling_strategy": boss_resampling_strategy,
        "boss_resampling_threshold": boss_resampling_threshold,
    }
    previous_config = None if evaluation is None else dict(evaluation["config"])
    if previous_config is not None:
        previous_config.setdefault("phase_length", PAPER_PHASE_STEPS)
        previous_config.setdefault("models", DEFAULT_PAPER_MODELS)
        previous_config.setdefault("river_swim", None)
        previous_config.setdefault("stochastic_reward", previous_config["big_maze"])
        previous_config.setdefault("posterior_samples", DEFAULT_POSTERIOR_SAMPLES)
        previous_config.setdefault(
            "resampling_strategy", RESAMPLING_FIXED_INTERVAL
        )
        previous_config.setdefault(
            "resampling_threshold", DEFAULT_RESAMPLING_THRESHOLD
        )
        previous_config.setdefault("boss_posterior_samples", DEFAULT_BOSS_POSTERIOR_SAMPLES)
        previous_config.setdefault("boss_resampling_strategy", RESAMPLING_COUNT_THRESHOLD)
        previous_config.setdefault("boss_resampling_threshold", DEFAULT_RESAMPLING_THRESHOLD)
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
            posterior_samples,
            resampling_strategy,
            resampling_threshold,
            boss_posterior_samples,
            boss_resampling_strategy,
            boss_resampling_threshold,
        )
    else:
        evaluation["config"]["phase_length"] = config["phase_length"]

    cpu_times = evaluation.setdefault("cpu_times", {model: None for model in models})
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
        posterior_samples=posterior_samples,
        resampling_strategy=resampling_strategy,
        resampling_threshold=resampling_threshold,
        **(
            {"environment": ENVIRONMENT_RIVERSWIM, "river_swim": river_swim}
            if river_swim else {}
        ),
    )
    model_options = {
        "tabular": {},
        "pooled": {"posterior_model": "pooled"},
        **{
            model: {
                "posterior_model": posterior,
                "posterior_samples": boss_posterior_samples,
                "resampling_strategy": boss_resampling_strategy,
                "resampling_threshold": boss_resampling_threshold,
            }
            for model, posterior in BOSS_MODELS.items()
        },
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
                started = thread_time()
                evaluation[MODEL_KEYS[model][0]] = init_session(
                    gamma, seed=seed, **{**session_options, **model_options[model]}
                )
                elapsed = thread_time() - started
                if cpu_times[model] is not None:
                    cpu_times[model] += elapsed

        phase = evaluation["phase"]
        sessions = {model: evaluation[MODEL_KEYS[model][0]] for model in models}
        while evaluation["phase_steps"] < config["phase_length"]:
            for model in models:
                started = thread_time()
                step = _advance_training_step(sessions[model])
                elapsed = thread_time() - started
                if cpu_times[model] is not None:
                    cpu_times[model] += elapsed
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
                    f"{config['phase_length']:,} steps",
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
