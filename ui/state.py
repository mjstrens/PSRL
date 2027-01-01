from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, fields
import inspect
from threading import RLock

from algorithms.bayesian_dp import (
    DEFAULT_REWARD_PRIOR_KAPPA,
    DEFAULT_TRANSITION_CONCENTRATION,
)
from algorithms.pooled_mdp import PooledStrensBayesianDP
from algorithms.ucbvi import DEFAULT_BONUS_SCALE
from training.session import (
    ALGORITHM_PSRL,
    DEFAULT_OCEAN_SWIM_OPTIONS,
    DEFAULT_POSTERIOR_SAMPLES,
    DEFAULT_RESAMPLING_THRESHOLD,
    ENVIRONMENT_DEARDEN,
    RESAMPLING_FIXED_INTERVAL,
)
from visualization.rendering import MOST_VISITED_FLAG_STATES

FLAG_STATE_CHOICES = [
    ("Most visited (displayed-policy occupancy)", MOST_VISITED_FLAG_STATES),
    ("No flags (000)", 0),
    ("South flag (001)", 1),
    ("North flag (010)", 2),
    ("North + South (011)", 3),
    ("East flag (100)", 4),
    ("East + South (101)", 5),
    ("North + East (110)", 6),
    ("All flags (111)", 7),
]


class ChartSettings:
    """Per-browser-session UI settings shared by every handler (charts and environment choice)."""

    def __init__(
        self, reward: bool = True, movement: bool = False, interval: int = 10,
        expected: bool = False, trajectory: bool = False,
        environment: str = ENVIRONMENT_DEARDEN, river_swim: dict | None = None,
        ocean_swim: dict | None = None,
    ):
        self.reward = reward
        self.movement = movement
        self.interval = interval
        self.expected = expected
        self.trajectory = trajectory
        self.environment = environment
        self.river_swim = dict(river_swim or {})
        self.ocean_swim = dict(
            DEFAULT_OCEAN_SWIM_OPTIONS if ocean_swim is None else ocean_swim
        )
        self.lock = RLock()

    def __deepcopy__(self, memo):
        copied = ChartSettings(
            self.reward, self.movement, self.interval, self.expected, self.trajectory,
            self.environment, self.river_swim, self.ocean_swim,
        )
        memo[id(self)] = copied
        return copied


def _chart_lock(settings: ChartSettings | None):
    return settings.lock if settings is not None else nullcontext()


@dataclass
class ModelConfig:
    """Model, agent and display settings read from the Gradio controls.

    Field order is the order of the controls passed to `with_config`.
    """

    gamma: float
    posterior_model: str
    flag_state: int
    neighbors_only: bool
    include_wall_states: bool
    reward_prior_std: float
    zero_reward_probability: float
    episode_step_limit: int
    transition_concentration: float = DEFAULT_TRANSITION_CONCENTRATION
    alpha_shared: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SHARED
    alpha_specific: float = PooledStrensBayesianDP.DEFAULT_ALPHA_SPECIFIC
    proper_reward_prior: bool = False
    reward_prior_kappa: float = DEFAULT_REWARD_PRIOR_KAPPA
    big_maze: bool = False
    algorithm: str = ALGORITHM_PSRL
    ucbvi_bonus_scale: float = DEFAULT_BONUS_SCALE
    stochastic_reward: bool | None = None
    posterior_samples: int = DEFAULT_POSTERIOR_SAMPLES
    resampling_strategy: str = RESAMPLING_FIXED_INTERVAL
    resampling_threshold: int = DEFAULT_RESAMPLING_THRESHOLD


def with_config(callback):
    """Adapt a `callback(config, *rest)` to Gradio's flat positional inputs.

    The leading inputs are the ModelConfig controls, in field order; the
    remaining inputs are passed through unchanged.
    """
    count = len(fields(ModelConfig))

    if inspect.isasyncgenfunction(callback):
        async def adapted(*values):
            async for output in callback(ModelConfig(*values[:count]), *values[count:]):
                yield output
    elif inspect.isgeneratorfunction(callback):
        def adapted(*values):
            yield from callback(ModelConfig(*values[:count]), *values[count:])
    else:
        def adapted(*values):
            return callback(ModelConfig(*values[:count]), *values[count:])

    adapted.__name__ = callback.__name__
    adapted.callback = callback
    return adapted
