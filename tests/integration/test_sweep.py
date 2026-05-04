from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path


def test_sweep_writes_csv_results(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    output_path = tmp_path / "sweep.csv"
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
            "dopenet.experiments.sweep",
            "--output",
            str(output_path),
            "--max-iterations",
            "1",
            "--patch-sizes",
            "4",
            "--strides",
            "4",
            "--learning-rates",
            "0.1",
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
        "patch_size",
        "stride",
        "shard_count",
        "learning_rate",
        "seed",
        "total_samples",
        "correct_predictions",
        "evaluation_accuracy",
    ]
    assert len(rows) >= 2
