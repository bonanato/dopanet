from __future__ import annotations

from pathlib import Path

from dopenet.experiments import train_binary


def test_train_binary_prints_real_dataset_summary(tmp_path: Path, capsys) -> None:
    experiment_config = train_binary.ExperimentConfig(
        transport="in-memory",
        max_iterations=1,
        data_dir=tmp_path / "fashion-mnist",
        seed=0,
        max_train_samples=8,
        max_eval_samples=4,
    )

    train_binary.main(experiment_config=experiment_config)

    output = capsys.readouterr().out

    assert "train_samples=" in output
    assert "eval_samples=" in output
    assert "train_class_counts=" in output
    assert "eval_class_counts=" in output
