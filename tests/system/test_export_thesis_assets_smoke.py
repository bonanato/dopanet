from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload))


def test_export_thesis_assets_writes_tables_and_figures(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")

    root = Path(__file__).resolve().parents[2]
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "analysis" / "generated"
    results_dir.mkdir(parents=True)

    _write_json(
        results_dir / "inmemory_seed0.json",
        {
            "seed": 0,
            "evaluation_accuracy": 0.80,
            "evaluation_per_class_accuracy": {"0": 0.90, "1": 0.70},
            "evaluation_confusion_matrix": {
                "0": {"0": 9, "1": 1, "None": 0},
                "1": {"0": 3, "1": 7, "None": 0},
            },
            "epoch_metrics": {"selected_epoch_index": 2},
        },
    )
    _write_json(
        results_dir / "v2_confidence_0p25_seed0.json",
        {
            "seed": 0,
            "evaluation_accuracy": 0.85,
            "evaluation_per_class_accuracy": {"0": 0.80, "1": 0.90},
            "evaluation_confusion_matrix": {
                "0": {"0": 8, "1": 2, "None": 0},
                "1": {"0": 1, "1": 9, "None": 0},
            },
            "epoch_metrics": {"selected_epoch_index": 1},
        },
    )
    _write_json(
        results_dir / "v2_confidence_0p25_long_seed0.json",
        {
            "seed": 0,
            "evaluation_accuracy": 0.88,
            "evaluation_per_class_accuracy": {"0": 0.86, "1": 0.90},
            "evaluation_confusion_matrix": {
                "0": {"0": 9, "1": 1, "None": 0},
                "1": {"0": 1, "1": 9, "None": 0},
            },
            "epoch_metrics": {"selected_epoch_index": 0},
        },
    )
    _write_json(
        results_dir / "baselines_seed0.json",
        {
            "seed": 0,
            "train_samples": 8,
            "eval_samples": 4,
            "train_class_counts": {"0": 4, "1": 4},
            "eval_class_counts": {"0": 2, "1": 2},
            "dummy": {
                "accuracy": 0.5,
                "per_class_counts": {"0": {"correct": 2, "total": 2}, "1": {"correct": 0, "total": 2}},
                "per_class_accuracy": {"0": 1.0, "1": 0.0},
                "confusion_matrix": {"0": {"0": 2, "1": 0, "None": 0}, "1": {"0": 2, "1": 0, "None": 0}},
            },
            "logreg": {
                "accuracy": 0.75,
                "per_class_counts": {"0": {"correct": 2, "total": 2}, "1": {"correct": 1, "total": 2}},
                "per_class_accuracy": {"0": 1.0, "1": 0.5},
                "confusion_matrix": {"0": {"0": 2, "1": 0, "None": 0}, "1": {"0": 1, "1": 1, "None": 0}},
            },
            "mlp": {
                "accuracy": 1.0,
                "per_class_counts": {"0": {"correct": 2, "total": 2}, "1": {"correct": 2, "total": 2}},
                "per_class_accuracy": {"0": 1.0, "1": 1.0},
                "confusion_matrix": {"0": {"0": 2, "1": 0, "None": 0}, "1": {"0": 0, "1": 2, "None": 0}},
            },
        },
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

    assert (output_dir / "table_short.csv").exists()
    assert (output_dir / "table_long.csv").exists()
    assert (output_dir / "figure_accuracy_by_seed.png").exists()
    assert (output_dir / "figure_per_class_accuracy_short.png").exists()
