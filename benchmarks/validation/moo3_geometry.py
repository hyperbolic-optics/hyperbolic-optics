"""Separate polygon sampling, mask-grid rounding and unit-cell translation."""

import argparse
import json
from pathlib import Path

import numpy as np

from examples import moo3_metasurface_gdsfactory as demo


def compare(design, wavenumbers, order, directory):
    period = (demo.PERIOD, demo.PERIOD)
    rows = []
    for count in (48, 64):
        vertices = np.asarray(demo.ellipse(design, count))
        component = demo.hog.periodic_array(
            period, (tuple(map(tuple, vertices.tolist())),), (3, 3), layer=demo.LAYER
        )
        dbu = component.kcl.dbu
        path = directory / f"ellipse-{count}.gds"
        component.write_gds(path)
        component.delete()
        layout = demo.gf.import_gds(path)
        cell = demo.hog.extract_unit_cell(layout, demo.LAYER)
        snapped = np.round(vertices / dbu) * dbu
        restored = np.asarray(cell.polygons[0]) + cell.origin_um
        # Polygon winding and the starting vertex may change during GDS import.
        assert set(map(tuple, np.rint(restored / dbu))) == set(map(tuple, np.rint(snapped / dbu)))
        row = dict(vertices=count, dbu_um=dbu, origin_um=cell.origin_um)
        for name, points in (
            ("design", vertices),
            ("snapped", snapped),
            ("extracted", np.asarray(cell.polygons[0])),
            ("restored", restored),
        ):
            powers = demo.reflectance(
                design, wavenumbers, (order, order), demo.hog.UnitCell(period, (points,))
            )
            row[name] = np.asarray(powers[:, 1, 0]).tolist()
        rows.append(row)
    return dict(design=design, order=order, wavenumbers=wavenumbers, runs=rows)


if __name__ == "__main__":
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--wavenumbers", type=float, nargs="+", default=[855.0, 907.5, 910.0])
    args = parser.parse_args()
    demo.gf.gpdk.PDK.activate()
    with tempfile.TemporaryDirectory() as directory:
        result = compare(
            json.loads(args.report.read_text())["design"],
            args.wavenumbers,
            args.order,
            Path(directory),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
