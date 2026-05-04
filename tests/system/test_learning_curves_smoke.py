from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_learning_curves_writes_matched_outputs(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")

    root = Path(__file__).resolve().parents[2]
    output_csv = tmp_path / "learning_curves.csv"
    output_json = tmp_path / "learning_curves.json"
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
            "dopenet.experiments.learning_curves",
            "--seeds",
            "0",
            "--budgets",
            "2,4",
            "--models",
            "dope_mvp,dope_confidence,dummy,sgd_logreg,mlp_incremental",
            "--patch-size",
            "2",
            "--stride",
            "4",
            "--learning-rate",
            "0.2",
            "--vote-threshold",
            "1.0",
            "--max-weight",
            "1.5",
            "--confidence-reward-mode",
            "margin",
            "--confidence-strength",
            "0.25",
            "--max-train-samples",
            "8",
            "--max-eval-samples",
            "4",
            "--output-csv",
            str(output_csv),
            "--output-json",
            str(output_json),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert output_csv.exists()
    assert output_json.exists()

    with output_csv.open(newline="") as output_file:
        rows = list(csv.DictReader(output_file))

    assert len(rows) == 10
    assert {row["model"] for row in rows} == {
        "dope_mvp",
        "dope_confidence",
        "dummy",
        "sgd_logreg",
        "mlp_incremental",
    }
    assert set(rows[0]) == {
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
    }

    payload = json.loads(output_json.read_text())
    assert isinstance(payload, list)
    assert len(payload) == 10
    assert {row["model"] for row in payload} == {
        "dope_mvp",
        "dope_confidence",
        "dummy",
        "sgd_logreg",
        "mlp_incremental",
    }
    for row in payload:
        assert "budget" in row
        assert "accuracy" in row
        assert "class_0_accuracy" in row
        assert "class_1_accuracy" in row
        assert "fit_time_seconds" in row
        assert "eval_time_seconds" in row
        assert "total_time_seconds" in row
