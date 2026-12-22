"""Rank LNOI400 layouts by worst single-arm VπL over assumed geometry corners."""

import argparse
import json
from itertools import product
from pathlib import Path

import gdsfactory as gf
import lnoi400
import numpy as np

from examples.lnoi_phase_shifter import ElectricalData, dimensions, phase_shifter, run

# Illustrative design space and process excursions in micrometres.
WIDTHS = (0.8, 1.0, 1.2)
GAPS = (2.4, 3.0, 3.6)
CLEARANCE = 0.6
BIASES = ((0.0, 0.0), *product((-0.1, 0.1), repeat=2))


def corners(width, gap):
    return [(round(width + dw, 3), round(gap + dg, 3)) for dw, dg in BIASES]


def candidates():
    for width, gap in product(WIDTHS, GAPS):
        if all(g - w >= 2 * CLEARANCE - 1e-9 for w, g in corners(width, gap)):
            yield width, gap


def round_trip(component, path):
    """Read a flattened copy after deleting the export cell from memory."""
    export = gf.Component()
    export << component
    export.flatten()
    export.write_gds(path)
    export.delete()
    return gf.import_gds(path)


def optimize(output, *, electrical=None):
    lnoi400.PDK.activate()
    output.mkdir(exist_ok=True, parents=True)
    cache = {}
    samples = {}
    rankings = []
    for width, gap in candidates():
        points = corners(width, gap)
        for point in points:
            if point not in samples:
                samples[point] = run(
                    width=point[0],
                    gap=point[1],
                    verify=False,
                    mode_cache=cache,
                    electrical=electrical,
                )
        worst = max(samples[p]["VpiL_V_cm"] for p in points)
        rankings.append(dict(width_um=width, gap_um=gap, worst_VpiL_V_cm=worst))
        print(rankings[-1], flush=True)
    best = min(rankings, key=lambda r: r["worst_VpiL_V_cm"])
    verified = []
    for width, gap in corners(best["width_um"], best["gap_um"]):
        component = phase_shifter(width, gap)
        path = output / f"phase_w{round(width * 1000)}_g{round(gap * 1000)}.gds"
        layout = round_trip(component, path)
        _, w, g, rail = dimensions(layout)
        np.testing.assert_allclose([w, g, rail], [width, gap, 2.0], atol=1e-9, rtol=0)
        # Re-solve from the imported layout without the optical cache.
        check = run(component=layout, electrical=electrical)
        for key in ("neff", "dn_dwidth_per_um", "dn_dV", "VpiL_V_cm"):
            np.testing.assert_allclose(check[key], samples[width, gap][key], rtol=1e-7, atol=1e-12)
        verified.append(dict(file=path.name, **check))
        print(path.name, check["VpiL_V_cm"], flush=True)
    report = dict(
        wavelength_um=1.55,
        assumed_clearance_um=CLEARANCE,
        biases_um=BIASES,
        widths_um=WIDTHS,
        gaps_um=GAPS,
        ranking=sorted(rankings, key=lambda r: r["worst_VpiL_V_cm"]),
        samples=list(samples.values()),
        selected=best,
        verified=verified,
    )
    (output / "optimization.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "lnoi")
    parser.add_argument("--electrical", type=ElectricalData.load)
    args = parser.parse_args()
    print(optimize(args.output, electrical=args.electrical)["selected"])
