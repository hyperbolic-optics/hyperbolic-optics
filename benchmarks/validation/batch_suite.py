"""Run the documented JAX workloads in fresh interpreters, rejecting fallback."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def fixtures():
    yield "planar_batch", ["bcm"]
    for flags in ([], ["--chunk", "256"], ["--chunk", "256", "--remat"]):
        yield "planar_batch", ["bcm", "--stack", "bilayer", *flags]
    for name, size, chunk in (("bcm", 4096, 256), ("rcwa", 128, 16)):
        for flags in (None, [], ["--remat"], ["--accumulate"]):
            args = [name, "--size", str(size)]
            if flags is not None:
                args.extend(["--chunk", str(chunk), *flags])
            yield "matched_batch", args


def validate(row, backend):
    if row["backend"] != backend or row["dtype"] != "float64":
        raise ValueError("Unexpected backend or precision")
    for label, threshold in (("forward", 1e-5), ("gradient", 1e-4)):
        stats = row[label]
        if not 0 <= stats["error"] < threshold:
            raise ValueError(f"{label} failed independent accuracy check")
        if any(
            not math.isfinite(stats[key]) or stats[key] <= 0
            for key in ("first_s", "warm_s", "samples_s")
        ):
            raise ValueError("Invalid synchronized timings")
        if backend == "gpu" and not (stats["peak_device_bytes"] or 0) > 0:
            raise ValueError("Missing peak device allocation")


def main(output, backend, repeats):
    if repeats < 1:
        raise ValueError("Expected positive repeat count")
    rows = []
    for module, args in fixtures():
        command = [
            sys.executable,
            "-m",
            f"benchmarks.validation.{module}",
            *args,
            "--repeats",
            str(repeats),
        ]
        result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
        row = json.loads(result.stdout)
        validate(row, backend)
        if rows and row["device"] != rows[0]["device"]:
            raise ValueError("Device changed across workloads")
        rows.append(row)
        print(module, *args, row["device"], row["gradient"]["warm_s"], flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--repeats", type=int, default=5)
    main(**vars(parser.parse_args()))
