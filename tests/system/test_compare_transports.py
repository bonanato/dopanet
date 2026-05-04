from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_compare_transports_prints_parity_metrics() -> None:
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
            "dopenet.experiments.compare_transports",
            "--max-iterations",
            "2",
            "--epochs",
            "1",
            "--seed",
            "0",
            "--max-train-samples",
            "8",
            "--max-eval-samples",
            "4",
            "--config",
            str(root / "config" / "nats.yaml"),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "in_memory_selected_evaluation_accuracy=" in result.stdout
    assert "nats_selected_evaluation_accuracy=" in result.stdout
    assert "accuracy_delta=" in result.stdout
