import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from dopenet.experiments._config_io import parse_class_ids_argument
from dopenet.experiments._types import (
    DEFAULT_EPOCHS,
    DEFAULT_HIDDEN_THRESHOLD,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_EVAL_SAMPLES,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_TRAIN_SAMPLES,
    DEFAULT_MAX_WEIGHT,
    DEFAULT_MIN_WEIGHT,
    DEFAULT_PATCH_SIZE,
    DEFAULT_SHARD_COUNT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_STRIDE,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VOTE_THRESHOLD,
    ExperimentConfig,
    MODEL_SELECTION_CHOICES,
)
from dopenet.experiments.train_binary import run_experiment


@dataclass(frozen=True, slots=True)
class TransportComparisonConfig:
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    epochs: int = DEFAULT_EPOCHS
    output_json: Path | None = None
    data_dir: Path | None = None
    config_path: Path | None = None
    patch_size: int = DEFAULT_PATCH_SIZE
    stride: int = DEFAULT_STRIDE
    shard_count: int = DEFAULT_SHARD_COUNT
    hidden_threshold: float = DEFAULT_HIDDEN_THRESHOLD
    vote_threshold: float = DEFAULT_VOTE_THRESHOLD
    learning_rate: float = DEFAULT_LEARNING_RATE
    min_weight: float = DEFAULT_MIN_WEIGHT
    max_weight: float = DEFAULT_MAX_WEIGHT
    model_selection: str = "best"
    patience: int | None = None
    train_ratio: float = DEFAULT_TRAIN_RATIO
    seed: int = DEFAULT_SPLIT_SEED
    max_train_samples: int | None = DEFAULT_MAX_TRAIN_SAMPLES
    max_eval_samples: int | None = DEFAULT_MAX_EVAL_SAMPLES
    class_ids: tuple[int, ...] | None = None


def main(*, comparison_config: TransportComparisonConfig | None = None) -> None:
    config = comparison_config or _parse_args()
    comparison = run_transport_comparison(config)
    _print_comparison(comparison)
    if config.output_json is not None:
        _write_output_json(config.output_json, comparison)


def run_transport_comparison(
    comparison_config: TransportComparisonConfig,
) -> dict[str, object]:
    in_memory_result = run_experiment(
        _build_experiment_config(
            comparison_config=comparison_config,
            transport="in-memory",
        )
    )
    nats_result = run_experiment(
        _build_experiment_config(
            comparison_config=comparison_config,
            transport="nats",
        )
    )

    in_memory_accuracy = float(in_memory_result.metrics["selected_evaluation_accuracy"])
    nats_accuracy = float(nats_result.metrics["selected_evaluation_accuracy"])
    return {
        "in_memory_selected_evaluation_accuracy": in_memory_accuracy,
        "nats_selected_evaluation_accuracy": nats_accuracy,
        "accuracy_delta": nats_accuracy - in_memory_accuracy,
        "in_memory_selected_epoch_index": in_memory_result.metrics["selected_epoch_index"],
        "nats_selected_epoch_index": nats_result.metrics["selected_epoch_index"],
        "in_memory_vote_weight_min": in_memory_result.vote_weight_min,
        "in_memory_vote_weight_max": in_memory_result.vote_weight_max,
        "nats_vote_weight_min": nats_result.vote_weight_min,
        "nats_vote_weight_max": nats_result.vote_weight_max,
    }


def _build_experiment_config(
    *,
    comparison_config: TransportComparisonConfig,
    transport: str,
) -> ExperimentConfig:
    return ExperimentConfig(
        transport=transport,
        max_iterations=comparison_config.max_iterations,
        epochs=comparison_config.epochs,
        data_dir=comparison_config.data_dir,
        config_path=comparison_config.config_path,
        patch_size=comparison_config.patch_size,
        stride=comparison_config.stride,
        shard_count=comparison_config.shard_count,
        hidden_threshold=comparison_config.hidden_threshold,
        vote_threshold=comparison_config.vote_threshold,
        learning_rate=comparison_config.learning_rate,
        min_weight=comparison_config.min_weight,
        max_weight=comparison_config.max_weight,
        model_selection=comparison_config.model_selection,
        patience=comparison_config.patience,
        train_ratio=comparison_config.train_ratio,
        seed=comparison_config.seed,
        max_train_samples=comparison_config.max_train_samples,
        max_eval_samples=comparison_config.max_eval_samples,
        class_ids=comparison_config.class_ids,
    )


def _print_comparison(comparison: dict[str, object]) -> None:
    print(
        "in_memory_selected_evaluation_accuracy="
        f"{comparison['in_memory_selected_evaluation_accuracy']} "
        f"nats_selected_evaluation_accuracy={comparison['nats_selected_evaluation_accuracy']} "
        f"accuracy_delta={comparison['accuracy_delta']} "
        f"in_memory_selected_epoch_index={comparison['in_memory_selected_epoch_index']} "
        f"nats_selected_epoch_index={comparison['nats_selected_epoch_index']}"
    )
    print(
        "in_memory_vote_weight_min="
        f"{comparison['in_memory_vote_weight_min']:.3f} "
        f"in_memory_vote_weight_max={comparison['in_memory_vote_weight_max']:.3f} "
        f"nats_vote_weight_min={comparison['nats_vote_weight_min']:.3f} "
        f"nats_vote_weight_max={comparison['nats_vote_weight_max']:.3f}"
    )


def _write_output_json(output_path: Path, comparison: dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n"
    )


def _parse_args() -> TransportComparisonConfig:
    parser = argparse.ArgumentParser(
        description="Compare DopaNet in-memory and NATS experiment results"
    )
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--shard-count", type=int, default=DEFAULT_SHARD_COUNT)
    parser.add_argument(
        "--hidden-threshold",
        type=float,
        default=DEFAULT_HIDDEN_THRESHOLD,
    )
    parser.add_argument(
        "--vote-threshold",
        type=float,
        default=DEFAULT_VOTE_THRESHOLD,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
    )
    parser.add_argument("--min-weight", type=float, default=DEFAULT_MIN_WEIGHT)
    parser.add_argument("--max-weight", type=float, default=DEFAULT_MAX_WEIGHT)
    parser.add_argument(
        "--model-selection",
        choices=MODEL_SELECTION_CHOICES,
        default="best",
    )
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=DEFAULT_MAX_TRAIN_SAMPLES,
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=DEFAULT_MAX_EVAL_SAMPLES,
    )
    parser.add_argument("--class-ids", default=None)
    args = parser.parse_args()

    parsed_class_ids: tuple[int, ...] | None = None
    try:
        if args.class_ids is not None:
            parsed_class_ids = parse_class_ids_argument(args.class_ids)

        return TransportComparisonConfig(
            max_iterations=args.max_iterations,
            epochs=args.epochs,
            output_json=args.output_json,
            data_dir=args.data_dir,
            config_path=args.config,
            patch_size=args.patch_size,
            stride=args.stride,
            shard_count=args.shard_count,
            hidden_threshold=args.hidden_threshold,
            vote_threshold=args.vote_threshold,
            learning_rate=args.learning_rate,
            min_weight=args.min_weight,
            max_weight=args.max_weight,
            model_selection=args.model_selection,
            patience=args.patience,
            train_ratio=args.train_ratio,
            seed=args.seed,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
            class_ids=parsed_class_ids,
        )
    except ValueError as error:
        parser.error(str(error))
if __name__ == "__main__":
    main()
