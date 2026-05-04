from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def test_train_binary_can_export_json_results(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    output_path = tmp_path / "run.json"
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
            "dopenet.experiments.train_binary",
            "--transport",
            "in-memory",
            "--max-iterations",
            "1",
            "--epochs",
            "2",
            "--seed",
            "0",
            "--max-train-samples",
            "8",
            "--max-eval-samples",
            "4",
            "--output-json",
            str(output_path),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert output_path.exists()

    payload = json.loads(output_path.read_text())

    assert set(payload) == {
        "transport",
        "seed",
        "epochs",
        "max_iterations",
        "train_samples",
        "eval_samples",
        "train_class_counts",
        "eval_class_counts",
        "correct_predictions",
        "total_samples",
        "total_spikes",
        "total_reward_events",
        "evaluation_accuracy",
        "evaluation_per_class_counts",
        "evaluation_per_class_accuracy",
        "evaluation_confusion_matrix",
        "vote_weight_min",
        "vote_weight_max",
        "epoch_metrics",
        "reward_ablation_mode",
        "trace_ablation_mode",
    }


def test_sweep_can_export_detailed_csv_results(tmp_path: Path) -> None:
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
            "--epochs",
            "2",
            "--patch-sizes",
            "4",
            "--strides",
            "4",
            "--learning-rates",
            "0.1",
            "--seeds",
            "0",
            "--detailed-output",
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
        "epochs",
        "train_samples",
        "eval_samples",
        "total_samples",
        "correct_predictions",
        "evaluation_accuracy",
    ]
    assert len(rows) >= 2
