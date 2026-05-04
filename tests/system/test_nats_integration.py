from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_train_binary_with_nats_prints_summary() -> None:
    if shutil.which("nats-server") is None:
        pytest.skip("nats-server is not installed")

    pytest.importorskip("nats")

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
            "nats",
            "--max-iterations",
            "10",
            "--epochs",
            "2",
            "--shard-count",
            "2",
            "--seed",
            "0",
            "--config",
            str(root / "config" / "nats.yaml"),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "epochs=" in result.stdout
    assert "correct_predictions" in result.stdout
    assert "evaluation_accuracy=" in result.stdout
    assert "evaluation_accuracy=None" not in result.stdout
    assert "NoRespondersError" not in result.stdout
    assert "NoRespondersError" not in result.stderr
