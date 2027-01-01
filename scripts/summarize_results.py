#!/usr/bin/env python3
"""Summarize all raw benchmark repetitions without deleting outliers."""

import argparse
import csv
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8", newline="") as handle:
        raw = list(csv.DictReader(handle))
    groups = {}
    for row in raw:
        key = (row["matrix"], row["mode"], int(row["requested_threads"]))
        groups.setdefault(key, []).append(row)

    serial_medians = {}
    for (matrix, mode, threads), rows in groups.items():
        if mode == "serial":
            serial_medians[matrix] = statistics.median(
                float(row["seconds_per_spmv"]) for row in rows)

    output = []
    for (matrix, mode, threads), rows in sorted(groups.items()):
        times = [float(row["seconds_per_spmv"]) for row in rows]
        nnz = int(rows[0]["nnz"])
        median = statistics.median(times)
        if median <= 0.0:
            raise RuntimeError(f"Non-positive median time in group {matrix}/{mode}/{threads}")
        output.append({
            "matrix": matrix,
            "rows": rows[0]["rows"],
            "columns": rows[0]["columns"],
            "nnz": nnz,
            "seed": rows[0]["seed"],
            "mode": mode,
            "threads": threads,
            "omp_max_threads": rows[0]["omp_max_threads"],
            "repetitions": len(times),
            "iterations_per_repetition": rows[0]["iterations"],
            "median_seconds_per_spmv": format(median, ".17g"),
            "min_seconds_per_spmv": format(min(times), ".17g"),
            "max_seconds_per_spmv": format(max(times), ".17g"),
            "stdev_seconds_per_spmv": format(statistics.stdev(times), ".17g") if len(times) > 1 else "0",
            "speedup_vs_serial": format(serial_medians[matrix] / median, ".10g"),
            "gflops": format((2.0 * nnz / median) / 1e9, ".10g"),
            "nanoseconds_per_nnz": format(median * 1e9 / nnz, ".10g"),
            "core_commit": rows[0]["core_commit"],
            "raw_csv": str(args.input),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"Wrote {len(output)} groups to {args.output}")


if __name__ == "__main__":
    main()
