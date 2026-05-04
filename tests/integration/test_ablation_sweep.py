from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path


def test_ablation_sweep_writes_raw_and_summary_metrics(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    output_path = tmp_path / "sweep.csv"
    summary_output_path = tmp_path / "sweep.summary.csv"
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
            "--epochs",
            "2",
            "--patch-sizes",
            "4",
            "--strides",
            "4",
            "--learning-rates",
            "0.1",
            "--vote-thresholds",
            "0.8",
            "--max-weights",
            "3.0",
            "--seeds",
            "0,1",
            "--model-selection",
            "best",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert output_path.exists()
    assert summary_output_path.exists()

    with output_path.open(newline="") as output_file:
        raw_rows = list(csv.reader(output_file))
    with summary_output_path.open(newline="") as summary_file:
        summary_rows = list(csv.reader(summary_file))

    assert "vote_threshold" in raw_rows[0]
    assert "max_weight" in raw_rows[0]
    assert "selected_epoch_index" in raw_rows[0]
    assert "selected_evaluation_accuracy" in raw_rows[0]
    assert "class_0_accuracy" in raw_rows[0]
    assert "class_1_accuracy" in raw_rows[0]
    assert len(raw_rows) == 3

    assert "mean_selected_evaluation_accuracy" in summary_rows[0]
    assert "mean_class_0_accuracy" in summary_rows[0]
    assert "mean_class_1_accuracy" in summary_rows[0]
    assert len(summary_rows) >= 2
