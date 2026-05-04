from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_export_thesis_assets_writes_transport_outputs(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")

    root = Path(__file__).resolve().parents[2]
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "analysis" / "generated"
    results_dir.mkdir(parents=True)

    _write_csv(
        results_dir / "benchmark_scale_inmemory.csv",
        [
            "transport",
            "shard_count",
            "seed",
            "epochs",
            "max_iterations",
            "elapsed_seconds",
            "total_samples",
            "total_spikes",
            "spikes_per_second",
            "selected_evaluation_accuracy",
            "selected_epoch_index",
        ],
        [
            {
                "transport": "in-memory",
                "shard_count": "1",
                "seed": "0",
                "epochs": "2",
                "max_iterations": "20",
                "elapsed_seconds": "1.0",
                "total_samples": "40",
                "total_spikes": "1000",
                "spikes_per_second": "1000.0",
                "selected_evaluation_accuracy": "0.80",
                "selected_epoch_index": "1",
            },
            {
                "transport": "in-memory",
                "shard_count": "2",
                "seed": "0",
                "epochs": "2",
                "max_iterations": "20",
                "elapsed_seconds": "1.6",
                "total_samples": "40",
                "total_spikes": "1400",
                "spikes_per_second": "875.0",
                "selected_evaluation_accuracy": "0.78",
                "selected_epoch_index": "1",
            },
        ],
    )
    _write_csv(
        results_dir / "benchmark_scale_nats.csv",
        [
            "transport",
            "shard_count",
            "seed",
            "epochs",
            "max_iterations",
            "elapsed_seconds",
            "total_samples",
            "total_spikes",
            "spikes_per_second",
            "selected_evaluation_accuracy",
            "selected_epoch_index",
        ],
        [
            {
                "transport": "nats",
                "shard_count": "1",
                "seed": "0",
                "epochs": "2",
                "max_iterations": "20",
                "elapsed_seconds": "2.0",
                "total_samples": "40",
                "total_spikes": "900",
                "spikes_per_second": "450.0",
                "selected_evaluation_accuracy": "0.76",
                "selected_epoch_index": "1",
            },
            {
                "transport": "nats",
                "shard_count": "2",
                "seed": "0",
                "epochs": "2",
                "max_iterations": "20",
                "elapsed_seconds": "2.4",
                "total_samples": "40",
                "total_spikes": "1300",
                "spikes_per_second": "541.6667",
                "selected_evaluation_accuracy": "0.74",
                "selected_epoch_index": "1",
            },
        ],
    )
    _write_csv(
        results_dir / "transport_microbenchmark.csv",
        [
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
        ],
        [
            {
                "transport": "in-memory",
                "shard_count": "1",
                "seed": "0",
                "latency_probes": "10",
                "spikes_per_worker": "20",
                "total_spikes": "20",
                "mean_latency_ms": "0.10",
                "p50_latency_ms": "0.09",
                "p95_latency_ms": "0.15",
                "elapsed_seconds": "0.01",
                "spikes_per_second": "2000.0",
                "cost_per_spike_seconds": "0.0005",
            },
            {
                "transport": "nats",
                "shard_count": "1",
                "seed": "0",
                "latency_probes": "10",
                "spikes_per_worker": "20",
                "total_spikes": "20",
                "mean_latency_ms": "1.20",
                "p50_latency_ms": "1.10",
                "p95_latency_ms": "1.50",
                "elapsed_seconds": "0.04",
                "spikes_per_second": "500.0",
                "cost_per_spike_seconds": "0.0020",
            },
            {
                "transport": "in-memory",
                "shard_count": "2",
                "seed": "0",
                "latency_probes": "10",
                "spikes_per_worker": "20",
                "total_spikes": "40",
                "mean_latency_ms": "0.12",
                "p50_latency_ms": "0.10",
                "p95_latency_ms": "0.18",
                "elapsed_seconds": "0.02",
                "spikes_per_second": "2000.0",
                "cost_per_spike_seconds": "0.0005",
            },
            {
                "transport": "nats",
                "shard_count": "2",
                "seed": "0",
                "latency_probes": "10",
                "spikes_per_worker": "20",
                "total_spikes": "40",
                "mean_latency_ms": "1.00",
                "p50_latency_ms": "0.95",
                "p95_latency_ms": "1.40",
                "elapsed_seconds": "0.06",
                "spikes_per_second": "666.7",
                "cost_per_spike_seconds": "0.0015",
            },
        ],
    )

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{root / 'src'}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(root / "src")
    )

    subprocess.run(
        [
            sys.executable,
            str(root / "analysis" / "export_thesis_assets.py"),
            "--results-dir",
            str(results_dir),
            "--output-dir",
            str(output_dir),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert (output_dir / "table_transport_scaling_summary.csv").exists()
    assert (output_dir / "table_transport_scaling_summary.tex").exists()
    assert (output_dir / "figure_transport_scaling_accuracy.png").exists()
    assert (output_dir / "figure_transport_scaling_elapsed.png").exists()
    assert (output_dir / "figure_transport_scaling_throughput.png").exists()
    assert (output_dir / "figure_transport_scaling_cost_per_spike.png").exists()
    assert (output_dir / "figure_transport_micro_latency.png").exists()
    assert (output_dir / "figure_transport_penalty_ratio.png").exists()
