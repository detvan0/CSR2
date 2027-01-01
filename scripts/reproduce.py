#!/usr/bin/env python3
"""One-command build, data generation, correctness and benchmark reproduction."""

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from result_common import ROOT, host_metadata

FLAGS = ["-std=c++17", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra", "-Wpedantic"]


def run(command, env=None):
    print("+", shlex.join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=os.environ.get("CXX", "g++"))
    parser.add_argument("--work-dir", type=Path, default=ROOT / "build" / "b-reproduction")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "b-results")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--skip-generate", action="store_true")
    args = parser.parse_args()

    work = args.work_dir.resolve()
    output = args.output_dir.resolve()
    data = work / "data"
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if os.name == "nt" else ""
    correctness_exe = work / f"csr_correctness{suffix}"
    benchmark_exe = work / f"csr_benchmark{suffix}"
    env = os.environ.copy()
    compiler_bin = str(Path(args.compiler).resolve().parent)
    env["PATH"] = compiler_bin + os.pathsep + env.get("PATH", "")

    correctness_build = [
        args.compiler, *FLAGS, f"-I{ROOT / 'CPU'}", ROOT / "tests" / "csr_correctness.cpp",
        ROOT / "CPU" / "csr_spmv_kernels.cpp", "-o", correctness_exe,
    ]
    benchmark_build = [
        args.compiler, *FLAGS, f"-I{ROOT / 'CPU'}", ROOT / "bench" / "csr_benchmark.cpp",
        ROOT / "CPU" / "csr_spmv_kernels.cpp", "-o", benchmark_exe,
    ]
    run(correctness_build, env)
    run(benchmark_build, env)

    manifest = data / "manifest.json"
    if not args.skip_generate:
        run([sys.executable, ROOT / "scripts" / "generate_matrices.py", "--output-dir", data])
    if not manifest.exists():
        raise FileNotFoundError(f"Missing generated manifest: {manifest}")

    common = ["--compiler", args.compiler, "--flags", " ".join(FLAGS),
              "--threads", *[str(n) for n in args.threads]]
    run([
        sys.executable, ROOT / "scripts" / "run_correctness.py",
        "--executable", correctness_exe, "--manifest", manifest,
        "--output", output / "correctness_raw.csv", *common,
    ], env)
    run([
        sys.executable, ROOT / "scripts" / "run_benchmark.py",
        "--executable", benchmark_exe, "--manifest", manifest,
        "--output", output / "benchmark_raw.csv", *common,
        "--warmup", str(args.warmup), "--repeats", str(args.repeats),
        "--iterations", str(args.iterations),
    ], env)
    run([
        sys.executable, ROOT / "scripts" / "summarize_results.py",
        "--input", output / "benchmark_raw.csv", "--output", output / "benchmark_summary.csv",
    ])
    shutil.copy2(manifest, output / "matrix_manifest.json")

    metadata = host_metadata(args.compiler, " ".join(FLAGS))
    metadata.update({
        "executed_at": datetime.now().astimezone().isoformat(),
        "work_dir": str(work),
        "output_dir": str(output),
        "data_dir": str(data),
        "threads": args.threads,
        "warmup": args.warmup,
        "repetitions": args.repeats,
        "iterations_per_repetition": args.iterations,
        "abs_tolerance": 1e-10,
        "rel_tolerance": 1e-10,
        "correctness_build_command": shlex.join(str(part) for part in correctness_build),
        "benchmark_build_command": shlex.join(str(part) for part in benchmark_build),
        "reproduce_command": shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "platform": platform.platform(),
    })
    (output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Reproduction complete. Results: {output}")


if __name__ == "__main__":
    main()
