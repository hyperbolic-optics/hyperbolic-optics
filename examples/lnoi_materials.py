"""Propagate published reference-sample variations through the LNOI400 MZM."""

import argparse
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import lnoi400
import numpy as np

from examples.lnoi_mzm import extract
from examples.lnoi_phase_shifter import ILLUSTRATIVE, ElectricalData, run
from examples.optimize_lnoi import round_trip

REFERENCE = Path(__file__).parent / "data" / "ln_1550_low_frequency.json"
# Reported ± values, treated as independent endpoint choices, without
# assuming a probability distribution or a common sample population.
DC_SPANS = {"dc_xy": 0.8, "dc_z": 0.3}  # Kushibiki et al., Table IV
EO_SPANS = {"r13": 0.82, "r33": 3.22}  # Greenlee et al., 1 kHz


def endpoints(data, spans):
    for signs in product((-1, 1), repeat=len(spans)):
        yield replace(
            data,
            **{
                key: getattr(data, key) + sign * spans[key]
                for key, sign in zip(spans, signs, strict=True)
            },
        )


def scenario(data, weights):
    delta = sum(weights[name] * getattr(data, name) for name in weights)
    if not np.isfinite(delta) or delta == 0:
        raise ArithmeticError("Expected a finite nonzero differential slope")
    return dict(
        electrical=asdict(data), delta_dn_dV=delta, push_pull_VpiL_V_cm=1.55e-4 / (2 * abs(delta))
    )


def main(output, step=0.05):
    """Re-solve the static field at every dielectric corner for the same GDS cut."""
    if step not in (0.05, 0.025):
        raise ValueError("Use a 50 or 25 nm grid")
    lnoi400.PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    data = ElectricalData.load(REFERENCE)
    layout = round_trip(lnoi400.PDK.get_component("mzm_unbalanced", rf_gap=4.0), output / "mzm.gds")
    straight, arms, bounds = extract(layout)
    cache = {}

    def responses(sample, verify):
        lower, upper = [
            run(
                component=straight,
                gsg_arm=arm,
                sidewall_slices=round(0.2 / step),
                step=step,
                mode_cache=cache,
                dc_half_width=20.0,
                optical_half_width=3.0,
                electrical=sample,
                verify=verify,
            )
            for arm in arms
        ]
        weights = {
            k: w - lower["dn_dV_per_pm_per_V"][k] for k, w in upper["dn_dV_per_pm_per_V"].items()
        }
        if verify:
            np.testing.assert_allclose(
                scenario(sample, weights)["delta_dn_dV"],
                upper["direct_dn_dV"] - lower["direct_dn_dV"],
                rtol=1e-4,
                atol=0,
            )
        return weights

    weights = responses(data, True)
    nominal = scenario(data, weights)
    rows = []
    for dc in endpoints(data, DC_SPANS):
        w = responses(dc, False)
        rows.extend(scenario(eo, w) for eo in endpoints(dc, EO_SPANS))
    rows.sort(key=lambda row: row["push_pull_VpiL_V_cm"])
    report = dict(
        intervals_um=bounds,
        step_um=step,
        sidewall_slices=round(0.2 / step),
        spans={**DC_SPANS, **EO_SPANS},
        nominal=nominal,
        delta_dn_dV_per_pm_per_V=weights,
        omitted_terms_probe_dn_dV=sum(
            weights[k] * getattr(ILLUSTRATIVE, k) for k in ("r22", "r51")
        ),
        corners=rows,
    )
    (output / "materials.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "output" / "lnoi_materials"
    )
    parser.add_argument("--step", type=float, default=0.05)
    result = main(**vars(parser.parse_args()))
    for row in [result["nominal"], result["corners"][0], result["corners"][-1]]:
        print(row["push_pull_VpiL_V_cm"], "V cm")
