from __future__ import annotations

from collections.abc import Iterable, Sequence
from numbers import Integral


class IntegerVectorSpace:
    """Finite set of integer vectors inside inclusive per-coordinate bounds.

    With ``periodic=True`` effects are offsets modulo each dimension's size
    (for example -10..10 for 21 positions) and applying one wraps around.
    """

    def __init__(
        self,
        dimensions: Sequence[tuple[str, int, int]],
        states: Iterable[Sequence[int]],
        periodic: bool = False,
    ):
        self.periodic = bool(periodic)
        if not dimensions:
            raise ValueError("An integer vector space needs at least one dimension.")
        if any(
            not isinstance(bound, Integral)
            for _, lower, upper in dimensions
            for bound in (lower, upper)
        ):
            raise TypeError("Dimension bounds must be integers.")

        self.dimension_names = tuple(name for name, _, _ in dimensions)
        if any(not name for name in self.dimension_names):
            raise ValueError("Dimension names must not be empty.")
        if len(set(self.dimension_names)) != len(self.dimension_names):
            raise ValueError("Dimension names must be unique.")
        self.lower_bounds = tuple(int(lower) for _, lower, _ in dimensions)
        self.upper_bounds = tuple(int(upper) for _, _, upper in dimensions)
        if any(
            lower > upper
            for lower, upper in zip(self.lower_bounds, self.upper_bounds)
        ):
            raise ValueError(
                "Each dimension's lower bound must not exceed its upper bound."
            )

        self.effect_lower_bounds = tuple(
            lower - upper
            for lower, upper in zip(self.lower_bounds, self.upper_bounds)
        )
        self.effect_upper_bounds = tuple(
            upper - lower
            for lower, upper in zip(self.lower_bounds, self.upper_bounds)
        )
        self.states = tuple(self._normalize_vector(state) for state in states)
        if not self.states:
            raise ValueError("An integer vector space needs at least one valid state.")
        if len(set(self.states)) != len(self.states):
            raise ValueError("Valid states must be unique.")
        self.state_indices = {state: index for index, state in enumerate(self.states)}

    @property
    def n_dimensions(self) -> int:
        return len(self.dimension_names)

    def _normalize_vector(self, vector: Sequence[int]) -> tuple[int, ...]:
        if len(vector) != len(self.dimension_names):
            raise ValueError(
                f"Expected a vector with {len(self.dimension_names)} dimensions, "
                f"received {len(vector)}."
            )
        if any(not isinstance(value, Integral) for value in vector):
            raise TypeError("Integer vectors must contain only integers.")
        normalized = tuple(int(value) for value in vector)
        if any(
            value < lower or value > upper
            for value, lower, upper in zip(
                normalized,
                self.lower_bounds,
                self.upper_bounds,
            )
        ):
            raise ValueError(f"Vector {normalized} is outside the configured bounds.")
        return normalized

    def index_of(self, state: Sequence[int]) -> int:
        vector = self._normalize_vector(state)
        try:
            return self.state_indices[vector]
        except KeyError as error:
            raise ValueError(f"Vector {vector} is not a valid state.") from error

    def apply_effect(
        self,
        state: Sequence[int],
        effect: Sequence[int],
    ) -> tuple[int, ...]:
        source = self._normalize_vector(state)
        delta = self._normalize_effect(effect)
        successor = tuple(value + change for value, change in zip(source, delta))
        if self.periodic:
            successor = tuple(
                lower + (value - lower) % (upper - lower + 1)
                for value, lower, upper in zip(
                    successor, self.lower_bounds, self.upper_bounds
                )
            )
        self.index_of(successor)
        return successor

    def effect_between(
        self,
        source: Sequence[int],
        target: Sequence[int],
    ) -> tuple[int, ...]:
        """Effect taking ``source`` to ``target`` (the shortest signed offset if periodic)."""
        delta = tuple(t - s for s, t in zip(source, target))
        if not self.periodic:
            return delta
        sizes = tuple(
            upper - lower + 1
            for lower, upper in zip(self.lower_bounds, self.upper_bounds)
        )
        return tuple(
            (d + size // 2) % size - size // 2 for d, size in zip(delta, sizes)
        )

    def _normalize_effect(self, effect: Sequence[int]) -> tuple[int, ...]:
        if len(effect) != self.n_dimensions:
            raise ValueError(
                f"Expected an effect with {self.n_dimensions} dimensions, "
                f"received {len(effect)}."
            )
        if any(not isinstance(value, Integral) for value in effect):
            raise TypeError("Integer effects must contain only integers.")
        normalized = tuple(int(value) for value in effect)
        if any(
            value < lower or value > upper
            for value, lower, upper in zip(
                normalized,
                self.effect_lower_bounds,
                self.effect_upper_bounds,
            )
        ):
            raise ValueError(
                f"Effect {normalized} is outside the configured effect bounds."
            )
        return normalized
