from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_export_thesis_assets_writes_learning_curve_outputs(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")

    root = Path(__file__).resolve().parents[2]
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "analysis" / "generated"
    results_dir.mkdir(parents=True)

    learning_curve_rows = [
        {
            "model": "dope_mvp",
            "seed": "0",
            "budget": "2",
            "train_samples_used": "2",
            "eval_samples": "4",
            "accuracy": "0.50",
            "class_0_accuracy": "0.50",
            "class_1_accuracy": "0.50",
            "fit_time_seconds": "0.10",
            "eval_time_seconds": "0.05",
            "total_time_seconds": "0.15",
        },
        {
            "model": "dope_mvp",
            "seed": "0",
            "budget": "4",
            "train_samples_used": "4",
            "eval_samples": "4",
            "accuracy": "0.80",
            "class_0_accuracy": "0.90",
            "class_1_accuracy": "0.70",
            "fit_time_seconds": "0.12",
            "eval_time_seconds": "0.05",
            "total_time_seconds": "0.17",
        },
        {
            "model": "dummy",
            "seed": "0",
            "budget": "2",
            "train_samples_used": "2",
            "eval_samples": "4",
            "accuracy": "0.50",
            "class_0_accuracy": "1.00",
            "class_1_accuracy": "0.00",
            "fit_time_seconds": "0.01",
            "eval_time_seconds": "0.01",
            "total_time_seconds": "0.02",
        },
        {
            "model": "dummy",
            "seed": "0",
            "budget": "4",
            "train_samples_used": "4",
            "eval_samples": "4",
            "accuracy": "0.50",
            "class_0_accuracy": "1.00",
            "class_1_accuracy": "0.00",
            "fit_time_seconds": "0.01",
            "eval_time_seconds": "0.01",
            "total_time_seconds": "0.02",
        },
    ]

    with (results_dir / "learning_curves.csv").open("w", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "model",
                "seed",
                "budget",
                "train_samples_used",
                "eval_samples",
                "accuracy",
                "class_0_accuracy",
                "class_1_accuracy",
                "fit_time_seconds",
                "eval_time_seconds",
                "total_time_seconds",
            ],
        )
        writer.writeheader()
        writer.writerows(learning_curve_rows)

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

    assert (output_dir / "table_learning_curve_raw.csv").exists()
    assert (output_dir / "table_learning_curve_summary.csv").exists()
    assert (output_dir / "table_learning_curve_summary.tex").exists()
    assert (output_dir / "figure_learning_curve_presentations.png").exists()
    assert (output_dir / "figure_learning_curve_time.png").exists()
    assert (output_dir / "figure_learning_curve_auc.png").exists()
