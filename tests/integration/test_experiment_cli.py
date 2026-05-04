from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_train_binary_cli_accepts_non_default_configuration() -> None:
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{root / 'src'}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(root / "src")
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dopenet.experiments.train_binary",
            "--transport",
            "in-memory",
            "--max-iterations",
            "3",
            "--patch-size",
            "2",
            "--stride",
            "2",
            "--shard-count",
            "2",
            "--hidden-threshold",
            "1.0",
            "--vote-threshold",
            "0.4",
            "--learning-rate",
            "0.2",
            "--train-ratio",
            "0.5",
            "--seed",
            "7",
            "--class-ids",
            "7,9",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "correct_predictions" in result.stdout
    assert "evaluation_accuracy" in result.stdout
    assert "evaluation_confusion_matrix" in result.stdout
