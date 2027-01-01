#!/usr/bin/env python3
"""Benchmark A's real CSR kernels and save every measured repetition as CSV."""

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
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()

    metadata = host_metadata(args.compiler, args.flags)
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    executable = str(args.executable.resolve())
    rows = []
    cases = [case for case in manifest["matrices"] if case.get("performance")]
    if not cases:
        raise RuntimeError("Manifest contains no performance matrices")
    for case in cases:
        matrix = str(manifest_path.parent / case["matrix"])
        vector = str(manifest_path.parent / case["vector"])
        configurations = [("serial", 1)] + [("openmp", n) for n in args.threads]
        for mode, threads in configurations:
            command = [
                executable, matrix, vector, mode,
                "--warmup", str(args.warmup),
                "--repeats", str(args.repeats),
                "--iterations", str(args.iterations),
            ]
            for result in execute_driver(command, threads):
                result.update(metadata)
                result.update({
                    "matrix": case["name"], "seed": case["seed"],
                    "matrix_sha256": case["matrix_sha256"],
                    "vector_sha256": case["vector_sha256"],
                    "requested_threads": threads,
                })
                rows.append(result)
    write_csv(args.output, rows)
    print("No timing rows were removed or selectively filtered.")


if __name__ == "__main__":
    main()
