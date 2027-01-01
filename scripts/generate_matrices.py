#!/usr/bin/env python3
"""Generate deterministic CSR2-compatible test matrices without external data."""

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

GENERATOR_VERSION = "1.0"
BASE_SEED = 20270101


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_case(output_dir, name, rows, columns, nnz, entries, x, seed, family,
               description, performance=False, expected=None):
    matrix_path = output_dir / f"{name}.mtx"
    vector_path = output_dir / f"{name}.vec"
    count = 0
    with matrix_path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write(f"{rows} {columns} {nnz}\n")
        for row, column, value in entries:
            handle.write(f"{column + 1} {row + 1} {value:.17g}\n")
            count += 1
    if count != nnz:
        raise RuntimeError(f"{name}: generated {count} entries, expected {nnz}")
    if len(x) != columns:
        raise RuntimeError(f"{name}: vector length does not match columns")
    with vector_path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write(f"{columns}\n")
        for value in x:
            handle.write(f"{value:.17g}\n")
    record = {
        "name": name,
        "family": family,
        "description": description,
        "seed": seed,
        "rows": rows,
        "columns": columns,
        "nnz": nnz,
        "matrix": matrix_path.name,
        "vector": vector_path.name,
        "matrix_sha256": sha256(matrix_path),
        "vector_sha256": sha256(vector_path),
        "performance": performance,
    }
    if expected is not None:
        record["hand_checked_reference"] = expected
    return record


def random_vector(columns, seed):
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(columns)]


def random_entries(rows, columns, per_row, rng):
    for row in range(rows):
        for column in sorted(rng.sample(range(columns), per_row)):
            yield row, column, rng.uniform(-1.0, 1.0)


def banded_entries(rows, columns, bandwidth, rng):
    half = bandwidth // 2
    for row in range(rows):
        start = max(0, row - half)
        stop = min(columns, row + half + 1)
        for column in range(start, stop):
            yield row, column, rng.uniform(-1.0, 1.0)


def uneven_entries(rows, columns, heavy_rows, heavy_length, light_length, rng):
    for row in range(rows):
        length = heavy_length if row < heavy_rows else light_length
        # A coprime step gives unique columns while retaining deterministic order.
        start = (row * 37) % columns
        columns_in_row = sorted((start + offset * 17) % columns for offset in range(length))
        for column in columns_in_row:
            yield row, column, rng.uniform(-1.0, 1.0)


def generate(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []

    dense_values = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    dense_entries = (
        (row, column, float(value))
        for row, values in enumerate(dense_values)
        for column, value in enumerate(values)
    )
    records.append(write_case(
        output_dir, "small_dense", 3, 3, 9, dense_entries, [1.0, -1.0, 0.5],
        BASE_SEED, "small_dense",
        "Fully dense 3x3 matrix; x=[1,-1,0.5], hand-checked y=[0.5,2,3.5].",
        expected=[0.5, 2.0, 3.5]))

    rows, columns = 50, 60
    rng = random.Random(BASE_SEED + 1)
    records.append(write_case(
        output_dir, "random_sparse", rows, columns, rows * 4,
        random_entries(rows, columns, 4, rng), random_vector(columns, BASE_SEED + 1001),
        BASE_SEED + 1, "random_sparse", "Four randomly selected columns per row."))

    rows, columns, bandwidth = 101, 97, 5
    rng = random.Random(BASE_SEED + 2)
    entries = list(banded_entries(rows, columns, bandwidth, rng))
    records.append(write_case(
        output_dir, "banded", rows, columns, len(entries), iter(entries),
        random_vector(columns, BASE_SEED + 1002), BASE_SEED + 2, "banded",
        "Contiguous five-diagonal band truncated at matrix boundaries."))

    empty_rows = 6
    empty_columns = 5
    empty_entries = [(0, 0, 2.0), (0, 4, -1.0), (3, 1, 3.0), (3, 2, 0.5)]
    records.append(write_case(
        output_dir, "empty_rows", empty_rows, empty_columns, len(empty_entries),
        iter(empty_entries), [1.0, 2.0, 4.0, 8.0, 16.0], BASE_SEED + 3,
        "empty_rows", "Rows 1, 2, 4 and 5 are empty; nonzero rows are separated."))

    records.append(write_case(
        output_dir, "zero_nnz", 4, 7, 0, iter(()), random_vector(7, BASE_SEED + 1004),
        BASE_SEED + 4, "zero_nnz", "No nonzero entries; every output must be zero."))

    row_lengths = [0, 1, 2, 3, 7, 12, 20, 1, 0, 19, 4, 8]
    rng = random.Random(BASE_SEED + 5)
    small_uneven = []
    for row, length in enumerate(row_lengths):
        for column in sorted(rng.sample(range(20), length)):
            small_uneven.append((row, column, rng.uniform(-1.0, 1.0)))
    records.append(write_case(
        output_dir, "uneven_small", len(row_lengths), 20, len(small_uneven),
        iter(small_uneven), random_vector(20, BASE_SEED + 1005), BASE_SEED + 5,
        "uneven", "Row lengths vary from zero to full width."))

    rows, columns, per_row = 100000, 100000, 20
    rng = random.Random(BASE_SEED + 101)
    records.append(write_case(
        output_dir, "perf_random", rows, columns, rows * per_row,
        random_entries(rows, columns, per_row, rng),
        random_vector(columns, BASE_SEED + 1101), BASE_SEED + 101, "random_sparse",
        "Balanced random matrix with exactly 20 nonzeros per row (density 0.0002).",
        performance=True))

    rows, columns, bandwidth = 200000, 200000, 9
    rng = random.Random(BASE_SEED + 102)
    band_nnz = sum(min(columns, row + 5) - max(0, row - 4) for row in range(rows))
    records.append(write_case(
        output_dir, "perf_banded", rows, columns, band_nnz,
        banded_entries(rows, columns, bandwidth, rng),
        random_vector(columns, BASE_SEED + 1102), BASE_SEED + 102, "banded",
        "Nine contiguous diagonals per interior row, truncated at both boundaries.",
        performance=True))

    rows, columns, heavy_rows = 8192, 4096, 512
    heavy_length, light_length = 2048, 128
    nnz = heavy_rows * heavy_length + (rows - heavy_rows) * light_length
    rng = random.Random(BASE_SEED + 103)
    records.append(write_case(
        output_dir, "perf_uneven", rows, columns, nnz,
        uneven_entries(rows, columns, heavy_rows, heavy_length, light_length, rng),
        random_vector(columns, BASE_SEED + 1103), BASE_SEED + 103, "uneven",
        "First 512 rows have 2048 entries; remaining 7680 rows have 128 entries.",
        performance=True))

    manifest = {
        "generator": "scripts/generate_matrices.py",
        "generator_version": GENERATOR_VERSION,
        "base_seed": BASE_SEED,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "executor": "F1ves3ven",
        "format": "row_count column_count nnz; then one-based column row value, ordered by row",
        "external_data": False,
        "license": "MIT (same as the containing CSR2 project); no third-party matrix data",
        "matrices": records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(records)} matrices in {output_dir}")
    for record in records:
        print(f"{record['name']}: {record['rows']}x{record['columns']}, nnz={record['nnz']}")
    print(f"Manifest: {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    generate(args.output_dir.resolve())


if __name__ == "__main__":
    main()
