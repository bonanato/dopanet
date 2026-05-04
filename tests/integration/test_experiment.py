from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_train_binary_experiment_prints_summary() -> None:
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{root / 'src'}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(root / "src")
    )

    result = subprocess.run(
        [sys.executable, "-m", "dopenet.experiments.train_binary"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "correct_predictions" in result.stdout
