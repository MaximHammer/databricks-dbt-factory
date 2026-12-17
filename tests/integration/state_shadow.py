"""Validate proposed skips against a real native build on small, isolated test tables."""

from collections import Counter
from collections.abc import Callable
from contextlib import suppress
from time import perf_counter_ns
from typing import TypeVar

_Result = TypeVar("_Result")
_Snapshot = tuple[object, Counter]


def _capture(snapshot: Callable[[], _Snapshot | None]) -> _Snapshot | None:
    """A missing or incomplete observation is not evidence, even if both reads failed."""
    with suppress(Exception):
        observed = snapshot()
        if observed is not None:
            schema, rows = observed
            if schema and isinstance(rows, Counter):
                return schema, rows
    return None


def run_shadow(
    native: Callable[[], _Result], snapshot: Callable[[], _Snapshot | None], metrics: dict, *, proposed: bool
) -> _Result:
    """Call native exactly once, preserving its result or exception. Never log rows or schema."""
    started = perf_counter_ns()
    before = _capture(snapshot) if proposed else None
    building = perf_counter_ns()
    metrics.update(proposed=proposed, comparison="native_failed", validation_ms=(building - started) // 1_000_000)
    try:
        result = native()
    finally:
        built = perf_counter_ns()
        metrics["native_ms"] = (built - building) // 1_000_000
    outcome = "unverified" if proposed else "not_proposed"
    if before is not None:
        after = _capture(snapshot)
        if after is not None:
            if before[0] != after[0]:
                outcome = "schema_differs"
            elif before[1] != after[1]:
                outcome = "rows_differ"
            else:
                outcome = "match"
    metrics["comparison"] = outcome
    metrics["validation_ms"] = (building - started + perf_counter_ns() - built) // 1_000_000
    return result
