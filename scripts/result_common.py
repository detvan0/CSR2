"""Shared metadata and subprocess helpers for member B's experiments."""

import csv
import io
import json
import os
import platform
import shlex
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL_COMMIT = "13ba4ed077e47905e67389a32b5a9e32ec6d545e"


def core_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def host_metadata(compiler, flags):
    version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    cpu = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown")
    return {
        "executor": "F1ves3ven",
        "core_commit": core_commit(),
        "kernel_commit": KERNEL_COMMIT,
        "cpu": cpu,
        "os": f"{platform.system()} {platform.release()} {platform.version()}",
        "compiler": version,
        "flags": flags,
        "python": platform.python_version(),
    }


def load_manifest(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def execute_driver(command, threads, allow_failure=False):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_DYNAMIC"] = "FALSE"
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    try:
        rows = list(csv.DictReader(io.StringIO(result.stdout)))
    except csv.Error as error:
        raise RuntimeError(f"Cannot parse driver CSV: {error}\n{result.stdout}\n{result.stderr}")
    if result.returncode != 0 and not (allow_failure and result.returncode == 1):
        raise RuntimeError(
            f"Driver failed with exit code {result.returncode}: {shlex.join(command)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
    if not rows:
        raise RuntimeError(f"Driver produced no CSV rows: {shlex.join(command)}\n{result.stderr}")
    for row in rows:
        row["exit_code"] = str(result.returncode)
        row["stderr"] = result.stderr.strip().replace("\r\n", "\n").replace("\n", " | ")
        row["omp_num_threads"] = str(threads)
        row["omp_dynamic"] = "FALSE"
        row["full_command"] = (
            f"OMP_NUM_THREADS={threads} OMP_DYNAMIC=FALSE {shlex.join(command)}")
        row["executed_at"] = datetime.now().astimezone().isoformat()
    return rows


def write_csv(path, rows):
    if not rows:
        raise RuntimeError("Refusing to write an empty result CSV")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")
