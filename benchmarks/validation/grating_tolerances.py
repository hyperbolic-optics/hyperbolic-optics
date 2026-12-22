"""Discrete, assumed process corners for the six-ridge TE example."""

import argparse
import json
from itertools import product

from hyperbolic_optics.coupling import FiniteGrating, fiber_slice, solve


def evaluate(step, padding=4.0, pml=1.0):
    """Assume independent, device-wide width and depth errors at fixed pitch."""
    errors = [(-0.025, 0.25), (0.0, 0.5), (0.025, 0.25)]
    cases = []
    for (dw, pw), (dd, pd) in product(errors, repeat=2):
        g = FiniteGrating(0.8, (0.4 + dw) / 0.8, 6, 0.4, 0.1 + dd, 2.0, 1.45)
        s = solve(g, 1.55, "te", step=step, padding=padding, pml=pml)
        if abs(s.balance_error) > 1e-8:
            raise ArithmeticError("Power balance failed")
        target = fiber_slice(s.x, 1.55, 1.0, 1.52, 1.44, center=g.length / 2)
        power = float(abs(s.overlap(target)) ** 2)
        through = float(abs(s.transmission) ** 2)
        cases.append(
            dict(
                width_um=g.period * g.fill,
                depth_um=g.etch,
                weight=pw * pd,
                slice_power=power,
                through=through,
                passed=power >= 0.01 and through >= 0.90,
            )
        )
    return dict(
        step_um=step,
        padding_um=padding,
        pml_um=pml,
        cases=cases,
        pass_fraction=sum(c["weight"] for c in cases if c["passed"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=float, nargs="+", default=[0.025, 0.0125])
    parser.add_argument("--padding", type=float, default=4.0)
    parser.add_argument("--pml", type=float, default=1.0)
    args = parser.parse_args()
    for step in args.steps:
        print(json.dumps(evaluate(step, args.padding, args.pml), allow_nan=False), flush=True)
