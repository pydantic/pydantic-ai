"""Lightweight Hypothesis/pytest oracle testing primitives (ORC-001..ORC-006, ORC-015).

Separates four responsibilities for behavioral testing:
- `Law`: promised behavior, its authoritative source, and its explicit limits (ORC-001).
- `model`: pure reference derivation from a `Plan`, independent of production internals (ORC-002).
- `driver`: executes a `Plan` against the real production entry point and records data in `Trace` (ORC-005).
- `check`: compares `Trace` against the `model` output and attributes violations to a `Law` (ORC-003).

Includes `calibrate` to prove each `Law` rejects a deliberately corrupted observation (ORC-006) and
`ReachTracker` / `assert_reach` to fail loudly if generated histories never enter declared boundary states.
"""

from __future__ import annotations as _annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Generic, TypeVar

PlanT = TypeVar('PlanT')
ModelStateT = TypeVar('ModelStateT')
ObsT = TypeVar('ObsT')
ItemT = TypeVar('ItemT')


@dataclass(frozen=True, kw_only=True)
class Law:
    """A promised behavioral contract with its authority and explicit scope limits (ORC-001)."""

    id: str
    statement: str
    authority: str
    limits: str

    def __post_init__(self) -> None:
        for field_name, value in (
            ('id', self.id),
            ('statement', self.statement),
            ('authority', self.authority),
            ('limits', self.limits),
        ):
            if not value.strip():
                raise ValueError(f'Law.{field_name} must be a non-empty string')

    def format_failure(self, *, checkpoint: str, detail: str, counterexample: str | None = None) -> str:
        """Render a human-readable violation report naming the law, authority, limits, and witness."""
        lines = [
            f'[{self.id}] {self.statement}',
            f'  Authority: {self.authority}',
            f'  Limits: {self.limits}',
            f'  Checkpoint: {checkpoint}',
            f'  Detail: {detail}',
        ]
        if counterexample is not None:
            lines.append(f'  Counterexample: {counterexample}')
        return '\n'.join(lines)


class OracleViolation(AssertionError):
    """Assertion failure attributed to a specific `Law` and checkpoint."""

    def __init__(
        self,
        law: Law,
        *,
        checkpoint: str,
        detail: str,
        counterexample: str | None = None,
    ) -> None:
        self.law = law
        self.checkpoint = checkpoint
        self.detail = detail
        self.counterexample = counterexample
        super().__init__(law.format_failure(checkpoint=checkpoint, detail=detail, counterexample=counterexample))


@dataclass(frozen=True)
class Observation(Generic[ObsT]):
    """One recorded public observation at a named checkpoint (ORC-005)."""

    checkpoint: str
    value: ObsT


class Trace(Generic[ObsT]):
    """Ordered sequence of public observations recorded by a driver."""

    def __init__(self, initial: Iterable[Observation[ObsT]] = ()) -> None:
        self._observations: list[Observation[ObsT]] = list(initial)

    def observe(self, checkpoint: str, value: ObsT) -> None:
        """Append an observation at `checkpoint`."""
        self._observations.append(Observation(checkpoint=checkpoint, value=value))

    @property
    def observations(self) -> tuple[Observation[ObsT], ...]:
        """All recorded observations in emission order."""
        return tuple(self._observations)

    def at(self, checkpoint: str) -> tuple[ObsT, ...]:
        """All observation values recorded at `checkpoint`, in order."""
        return tuple(obs.value for obs in self._observations if obs.checkpoint == checkpoint)

    def last(self, checkpoint: str) -> ObsT:
        """Most recent observation value recorded at `checkpoint`."""
        for obs in reversed(self._observations):
            if obs.checkpoint == checkpoint:
                return obs.value
        raise KeyError(f'No observation recorded at checkpoint {checkpoint!r}')

    def with_replaced(self, index: int, value: ObsT) -> Trace[ObsT]:
        """Return a copy of this trace with the observation at `index` replaced (for calibration)."""
        items = list(self._observations)
        original = items[index]
        items[index] = Observation(checkpoint=original.checkpoint, value=value)
        return Trace(items)


def fail_law(
    law: Law,
    *,
    checkpoint: str,
    detail: str,
    counterexample: object = None,
) -> OracleViolation:
    """Construct an `OracleViolation` with an optional formatted counterexample."""
    summary = None if counterexample is None else repr(counterexample)
    return OracleViolation(law, checkpoint=checkpoint, detail=detail, counterexample=summary)


def check_law(
    condition: bool,
    law: Law,
    *,
    checkpoint: str,
    detail: str,
    counterexample: object = None,
) -> None:
    """Assert `condition`, raising `OracleViolation` attributed to `law` when false."""
    if not condition:
        raise fail_law(law, checkpoint=checkpoint, detail=detail, counterexample=counterexample)


@dataclass(frozen=True, kw_only=True)
class Oracle(Generic[PlanT, ModelStateT, ObsT]):
    """Combines laws, an independent reference model, a production driver, and a checker."""

    laws: tuple[Law, ...]
    model: Callable[[PlanT], ModelStateT]
    driver: Callable[[PlanT, Trace[ObsT]], None]
    check: Callable[[PlanT, ModelStateT, Trace[ObsT]], None]

    def __post_init__(self) -> None:
        if not self.laws:
            raise ValueError('Oracle.laws must contain at least one Law')
        seen: set[str] = set()
        for law in self.laws:
            if law.id in seen:
                raise ValueError(f'Duplicate law id: {law.id!r}')
            seen.add(law.id)

    def law(self, law_id: str) -> Law:
        """Look up a declared `Law` by `id`."""
        for item in self.laws:
            if item.id == law_id:
                return item
        raise KeyError(f'Unknown law id: {law_id!r}')

    def verify(self, plan: PlanT) -> tuple[ModelStateT, Trace[ObsT]]:
        """Derive expected state from `model`, run `driver`, and verify with `check`."""
        expected = self.model(plan)
        trace: Trace[ObsT] = Trace()
        self.driver(plan, trace)
        self.check(plan, expected, trace)
        return expected, trace


def calibrate(
    oracle: Oracle[PlanT, ModelStateT, ObsT],
    plan: PlanT,
    *,
    expected_law: Law,
    corrupt: Callable[[Trace[ObsT]], Trace[ObsT]],
) -> OracleViolation:
    """Verify `plan` passes unmodified, then prove `expected_law` rejects `corrupt(trace)` (ORC-006)."""
    if expected_law not in oracle.laws:
        raise ValueError(f'expected_law {expected_law.id!r} is not registered on this oracle')

    expected, clean_trace = oracle.verify(plan)
    corrupted_trace = corrupt(clean_trace)
    try:
        oracle.check(plan, expected, corrupted_trace)
    except OracleViolation as exc:
        if exc.law.id != expected_law.id:
            raise AssertionError(
                f'Calibration expected law {expected_law.id!r}, but checker raised {exc.law.id!r}: {exc}'
            ) from exc
        return exc
    raise AssertionError(f'Calibration failed: {expected_law.id!r} accepted the corrupted trace')


@dataclass
class ReachTracker:
    """Counts entered boundary states and asserts every declared state was reached (ORC-015)."""

    required: frozenset[str] = frozenset()
    counts: dict[str, int] = field(default_factory=dict[str, int])

    def record(self, state: str, condition: bool = True) -> None:
        """Increment the hit count for `state` when `condition` holds."""
        if condition:
            self.counts[state] = self.counts.get(state, 0) + 1

    def assert_reached(self, *, min_hits: int = 1) -> dict[str, int]:
        """Fail if any declared boundary state was reached fewer than `min_hits` times."""
        missing = [state for state in sorted(self.required) if self.counts.get(state, 0) < min_hits]
        if missing:
            raise AssertionError(
                f'Unreached boundary states (need >= {min_hits} hits each): {missing}; '
                f'counts={dict(sorted(self.counts.items()))}'
            )
        return dict(sorted(self.counts.items()))


def assert_reach(
    items: Iterable[ItemT],
    predicates: Mapping[str, Callable[[ItemT], bool]],
    *,
    min_hits: int = 1,
) -> dict[str, int]:
    """Assert that each named predicate holds on at least `min_hits` items."""
    tracker = ReachTracker(required=frozenset(predicates))
    for item in items:
        for state, predicate in predicates.items():
            tracker.record(state, predicate(item))
    return tracker.assert_reached(min_hits=min_hits)
