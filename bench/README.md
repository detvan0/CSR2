# Member B: correctness and benchmark harness

This harness tests and times the reusable kernels from member A's commit
`13ba4ed077e47905e67389a32b5a9e32ec6d545e`. It does not modify either kernel.
Generated matrices use only deterministic pseudo-random values; no external
matrix collection is required.

## One-command reproduction

Run from the repository root with Python 3 and a GCC-compatible OpenMP compiler:

```sh
python scripts/reproduce.py --compiler g++
```

On this Windows host, where `g++` is not on the global `PATH`:

```powershell
python scripts/reproduce.py --compiler D:\mingw64\bin\g++.exe
```

Defaults: OpenMP threads `1 2 4 8 16`, ten warmup calls, 15 measured
repetitions, and 50 kernel calls per timed repetition. The serial baseline is
measured separately in the same executable and with the same build flags.
Products are written to `build/b-reproduction/` and `artifacts/b-results/`.
Both paths are ignored by Git. To retain raw results in the materials repository,
pass an explicit `--output-dir`.

Use `--skip-generate` to rerun against the existing `build/b-reproduction/data`
without regenerating inputs. Do not change input files between baseline and
OpenMP measurements.

## Correctness

`tests/csr_correctness.cpp` builds an independent reference by iterating the
original coordinate entries and accumulating in `long double`. It does not use
the CSR kernel as its own reference. Both implementations are checked with:

```text
abs(actual - reference) <= 1e-10 + 1e-10 * abs(reference)
```

The test suite covers a hand-checkable dense matrix, random sparsity, a band,
empty rows, zero nonzeros, uneven row lengths, and all three performance
matrices. OpenMP correctness is run at every benchmark thread count. The 3x3
case has `x = [1, -1, 0.5]` and hand-checked `y = [0.5, 2, 3.5]`.

`scripts/run_correctness.py` retains failing configurations and their row-level
diagnostics in `correctness_raw.csv`; it exits nonzero after all cases have run.

## Timing boundary and statistics

`bench/csr_benchmark.cpp` calls A's `spmv_serial` or `spmv_openmp` directly.
Only repeated kernel calls are inside `omp_get_wtime()` intervals. This OpenMP
wall timer is used because the available MinGW 8 `steady_clock` was observed
to return zero for short batches. File parsing, allocation, warmup and checksum
calculation are excluded. Each raw row is one measured repetition and stores
both the total interval and the per-call time; no slow rows are removed.
`OMP_DYNAMIC=FALSE` is set alongside each requested `OMP_NUM_THREADS`.

`benchmark_raw.csv` records every repetition. `benchmark_summary.csv` reports
median, minimum, maximum, sample standard deviation, GFLOP/s, nanoseconds per
nonzero, and speedup relative to the median serial time for the same matrix.
GFLOP/s uses the conventional `2 * nnz` operation count; it is not a hardware
counter measurement. `matrix_manifest.json` fixes seeds, dimensions, nnz and
SHA-256 input hashes. `run_metadata.json` records the executor, core and kernel
commits, host, compiler, flags, full build commands and reproduction command.

## Individual stages

```sh
python scripts/generate_matrices.py --output-dir build/b-reproduction/data
python scripts/run_correctness.py --help
python scripts/run_benchmark.py --help
python scripts/summarize_results.py --help
```

The benchmark reports performance only on this host. Process startup and file
I/O are not represented as kernel time, and no cross-machine comparison with
member A's development host is implied.
