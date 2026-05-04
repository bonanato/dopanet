from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_baselines_script_writes_json_metrics(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")

    root = Path(__file__).resolve().parents[2]
    output_path = tmp_path / "baselines.json"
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
            "dopenet.experiments.baselines",
            "--seed",
            "0",
            "--max-train-samples",
            "8",
            "--max-eval-samples",
            "4",
            "--models",
            "dummy,logreg,mlp",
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
    assert payload["seed"] == 0
    assert "train_samples" in payload
    assert "eval_samples" in payload
    assert "train_class_counts" in payload
    assert "eval_class_counts" in payload

    for model_name in ("dummy", "logreg", "mlp"):
        assert model_name in payload
        assert "accuracy" in payload[model_name]
        assert "per_class_counts" in payload[model_name]
        assert "per_class_accuracy" in payload[model_name]
        assert "confusion_matrix" in payload[model_name]
