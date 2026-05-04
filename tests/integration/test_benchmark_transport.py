from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path


def test_benchmark_transport_writes_csv_results(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    output_path = tmp_path / "benchmark.csv"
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
            "-m",
            "dopenet.experiments.benchmark_transport",
            "--output",
            str(output_path),
            "--transports",
            "in-memory",
            "--shard-counts",
            "1,2,4",
            "--epochs",
            "1",
            "--max-iterations",
            "1",
            "--seeds",
            "0",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert output_path.exists()

    with output_path.open(newline="") as output_file:
        rows = list(csv.reader(output_file))

    assert rows[0] == [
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
    ]
    assert len(rows) == 4
    assert [row[1] for row in rows[1:]] == ["1", "2", "4"]
