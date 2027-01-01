#!/usr/bin/env python3
"""Run independent correctness checks and retain every case and thread count."""

import argparse
from pathlib import Path

from result_common import execute_driver, host_metadata, load_manifest, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--flags", required=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--abs-tol", type=float, default=1e-10)
    parser.add_argument("--rel-tol", type=float, default=1e-10)
    args = parser.parse_args()

    metadata = host_metadata(args.compiler, args.flags)
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    executable = str(args.executable.resolve())
    rows = []
    for case in manifest["matrices"]:
        matrix = str(manifest_path.parent / case["matrix"])
        vector = str(manifest_path.parent / case["vector"])
        configurations = [("serial", 1)] + [("openmp", n) for n in args.threads]
        for mode, threads in configurations:
            command = [
                executable, matrix, vector, mode,
                "--abs-tol", str(args.abs_tol), "--rel-tol", str(args.rel_tol),
            ]
            for result in execute_driver(command, threads, allow_failure=True):
                result.update(metadata)
                result.update({
                    "matrix": case["name"], "seed": case["seed"],
                    "matrix_sha256": case["matrix_sha256"],
                    "vector_sha256": case["vector_sha256"],
                    "requested_threads": threads,
                })
                rows.append(result)
    write_csv(args.output, rows)
    failed = [row for row in rows if row["passed"] != "true"]
    if failed:
        print(f"Correctness failed for {len(failed)} configurations; raw results retained.")
        raise SystemExit(1)
    print(f"All {len(rows)} correctness configurations passed.")


if __name__ == "__main__":
    main()
