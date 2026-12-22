"""Static push-pull response of the central section of an LNOI400 MZM."""

import argparse
import json
from pathlib import Path

import gdsfactory as gf
import lnoi400
import numpy as np

from examples.lnoi_phase_shifter import ElectricalData, run
from examples.optimize_lnoi import round_trip


def spans(component, layer, x):
    """Intersect polygons with a transverse cut through a uniform straight."""
    intervals = []
    for polygon in component.get_polygons_points(layers=[layer])[gf.get_layer(layer)]:
        other = np.roll(polygon, -1, axis=0)
        cross = (polygon[:, 0] <= x) != (other[:, 0] <= x)
        a, b = polygon[cross], other[cross]
        if not np.allclose(a[:, 1], b[:, 1], rtol=0, atol=1e-9):
            raise ValueError("Cut crosses a bend or taper")
        intervals.extend(np.sort(a[:, 1]).reshape(-1, 2))
    merged = []
    for a, b in sorted(map(tuple, intervals)):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def extract(component):
    x = component.dbbox().center().x
    straight = gf.Component()
    bounds = {}
    for layer in ("LN_SLAB", "LN_RIDGE", "TL"):
        bounds[layer] = spans(component, layer, x)
        for a, b in bounds[layer]:
            straight.add_polygon([(-1, a), (1, a), (1, b), (-1, b)], layer=layer)
    rails = bounds["TL"]
    ridges = bounds["LN_RIDGE"]
    if len(rails) != 3 or len(ridges) != 2:
        raise ValueError("Expected two ridges in a ground-signal-ground line")
    conductors = [(a, b, float(i == 1)) for i, (a, b) in enumerate(rails)]
    arms = []
    for i, (a, b) in enumerate(ridges):
        low, high = rails[i][1], rails[i + 1][0]
        if not low < a < b < high:
            raise ValueError("Each ridge must lie inside its electrode gap")
        arms.append(((0.0, (a + b) / 2), b - a, high - low, conductors))
    return straight, arms, bounds


def main(output, step=0.05, dc_half_width=20.0, electrical=None, gap=4.0, sidewall_slices=0):
    lnoi400.PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    layout = round_trip(lnoi400.PDK.get_component("mzm_unbalanced", rf_gap=gap), output / "mzm.gds")
    straight, arms, bounds = extract(layout)
    cache = {}
    lower, upper = [
        run(
            component=straight,
            gsg_arm=arm,
            sidewall_slices=sidewall_slices,
            step=step,
            mode_cache=cache,
            dc_half_width=dc_half_width,
            optical_half_width=3.0,
            electrical=electrical,
        )
        for arm in arms
    ]
    delta = upper["dn_dV"] - lower["dn_dV"]
    weights = {
        key: value - lower["dn_dV_per_pm_per_V"][key]
        for key, value in upper["dn_dV_per_pm_per_V"].items()
    }
    if upper["dn_dV"] * lower["dn_dV"] >= 0:
        raise ArithmeticError("Expected opposite voltage responses")
    report = dict(
        intervals_um=bounds,
        lower=lower,
        upper=upper,
        delta_dn_dV=delta,
        delta_dn_dV_per_pm_per_V=weights,
        push_pull_VpiL_V_cm=1.55e-4 / (2 * abs(delta)),
    )
    (output / "push_pull.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--dc-half-width", type=float, default=20.0)
    parser.add_argument("--gap", type=float, default=4.0)
    parser.add_argument("--sidewall-slices", type=int, default=0)
    parser.add_argument("--electrical", type=ElectricalData.load)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "output" / "lnoi_mzm"
    )
    print(main(**vars(parser.parse_args())))
