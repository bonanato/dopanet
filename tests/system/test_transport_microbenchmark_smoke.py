from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def _build_pythonpath_env(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{root / 'src'}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(root / "src")
    )
    return env


def test_transport_microbenchmark_writes_in_memory_csv(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    output_path = tmp_path / "transport-microbenchmark.csv"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "dopenet.experiments.transport_microbenchmark",
            "--transports",
            "in-memory",
            "--shard-counts",
            "1,2",
            "--seeds",
            "0",
            "--latency-probes",
            "2",
            "--spikes-per-worker",
            "3",
            "--output-csv",
            str(output_path),
        ],
        cwd=root,
        env=_build_pythonpath_env(root),
        capture_output=True,
        text=True,
        check=True,
    )

    assert output_path.exists()
    with output_path.open(newline="") as output_file:
        rows = list(csv.DictReader(output_file))

    assert len(rows) == 2
    assert rows[0].keys() == {
        "transport",
        "shard_count",
        "seed",
        "latency_probes",
        "spikes_per_worker",
        "total_spikes",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "elapsed_seconds",
        "spikes_per_second",
        "cost_per_spike_seconds",
    }
    assert [row["transport"] for row in rows] == ["in-memory", "in-memory"]


def test_transport_microbenchmark_writes_nats_csv_when_available(tmp_path: Path) -> None:
    if shutil.which("nats-server") is None:
        pytest.skip("nats-server is not installed")
    pytest.importorskip("nats")

    root = Path(__file__).resolve().parents[2]
    output_path = tmp_path / "transport-microbenchmark-nats.csv"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "dopenet.experiments.transport_microbenchmark",
            "--transports",
            "nats",
            "--shard-counts",
            "1",
            "--seeds",
            "0",
            "--latency-probes",
            "2",
            "--spikes-per-worker",
            "3",
            "--output-csv",
            str(output_path),
        ],
        cwd=root,
        env=_build_pythonpath_env(root),
        capture_output=True,
        text=True,
        check=True,
    )

    assert output_path.exists()
    with output_path.open(newline="") as output_file:
        rows = list(csv.DictReader(output_file))

    assert len(rows) == 1
    assert rows[0]["transport"] == "nats"
    assert rows[0]["shard_count"] == "1"
