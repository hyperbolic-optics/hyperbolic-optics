"""Host-side Fourier refinement for 1D and 2D RCWA."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral

import numpy as np

Order = int | tuple[int, int]


@dataclass(frozen=True)
class Refinement:
    """One solve and the largest absolute changes over the last three solves."""

    order: Order
    values: dict[str, np.ndarray]
    changes: dict[str, float]


@dataclass(frozen=True)
class ConvergenceReport:
    """The final solve is history[-1], even if the order budget ran out."""

    converged: bool
    history: tuple[Refinement, ...]


def refine(
    evaluate: Callable[[Order], Mapping[str, object]],
    orders: Sequence[Order],
    *,
    atol: Mapping[str, float],
) -> ConvergenceReport:
    """Increase max_order until all observables agree over three successive solves.

    Pass a strictly increasing schedule of integers or componentwise increasing
    pairs. Return fixed-shape named arrays from evaluate, such as selected
    diffraction efficiencies and design gradients. Each has its own absolute
    tolerance in the same units. All entries must pass every pairwise comparison.

    Run outside JIT. Each result is copied to the host. Agreement estimates
    truncation sensitivity and cannot guarantee accuracy against a reference.
    """
    if len(orders) < 3:
        raise ValueError("Supply at least three orders")
    previous = None
    for order in orders:
        axes = order if isinstance(order, tuple) else (order,)
        if (isinstance(order, tuple) and len(order) != 2) or any(
            not isinstance(x, Integral) or isinstance(x, bool) or x < 0 for x in axes
        ):
            raise ValueError("Each order must be a nonnegative integer or pair")
        if previous is not None and (
            len(axes) != len(previous)
            or axes == previous
            or any(x < y for x, y in zip(axes, previous, strict=True))
        ):
            raise ValueError("Orders must increase without decreasing either axis")
        previous = axes
    if not atol or any(not np.isfinite(t) or t < 0 for t in atol.values()):
        raise ValueError("Supply finite, nonnegative absolute tolerances")

    history: list[Refinement] = []
    for order in orders:
        raw = evaluate(order)
        if raw.keys() != atol.keys():
            raise ValueError("Provide exactly one tolerance for each observable")
        values = {}
        for name, value in raw.items():
            a = np.asarray(value)
            if a.dtype.kind not in "iufc" or not a.size:
                raise ValueError(f"{name} must be a nonempty numeric array")
            if not np.isfinite(a).all():
                raise FloatingPointError(f"Nonfinite {name} at order {order}")
            if history and a.shape != history[-1].values[name].shape:
                raise ValueError(f"{name} changed shape at order {order}")
            values[name] = a.astype(np.result_type(a.dtype, np.float64))
        changes = {}
        if len(history) >= 2:
            window = [history[-2].values, history[-1].values, values]
            changes = {
                name: max(
                    float(np.max(np.abs(a[name] - b[name]))) for a, b in combinations(window, 2)
                )
                for name in atol
            }
        history.append(Refinement(order, values, changes))
        if changes and all(changes[k] <= atol[k] for k in atol):
            return ConvergenceReport(True, tuple(history))
    return ConvergenceReport(False, tuple(history))
