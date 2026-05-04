import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from dopenet.experiments import train_binary


@dataclass(frozen=True, slots=True)
class SweepConfig:
    output: Path
    max_iterations: int = train_binary.DEFAULT_MAX_ITERATIONS
    epochs: int = train_binary.DEFAULT_EPOCHS
    transport: str = "in-memory"
    patch_sizes: tuple[int, ...] = (train_binary.DEFAULT_PATCH_SIZE,)
    strides: tuple[int, ...] = (train_binary.DEFAULT_STRIDE,)
    learning_rates: tuple[float, ...] = (train_binary.DEFAULT_LEARNING_RATE,)
    vote_thresholds: tuple[float, ...] = (train_binary.DEFAULT_VOTE_THRESHOLD,)
    max_weights: tuple[float, ...] = (train_binary.DEFAULT_MAX_WEIGHT,)
    seeds: tuple[int, ...] = (0,)
    model_selection: str = "best"
    patience: int | None = None
    detailed_output: bool = False
    include_ablation_fields: bool = False


def main(
    *,
    sweep_config: SweepConfig | None = None,
) -> None:
    config = sweep_config or _parse_args()
    results = run_sweep(config)
    write_sweep_results(
        config.output,
        results,
        detailed_output=config.detailed_output,
        include_ablation_fields=config.include_ablation_fields,
    )
    summary_output_path = _summary_output_path(config.output)
    write_sweep_summary(
        summary_output_path,
        results,
    )
    print(
        f"wrote_rows={len(results)} output={config.output} "
        f"summary_output={summary_output_path}"
    )


def run_sweep(sweep_config: SweepConfig) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for patch_size in sweep_config.patch_sizes:
        for stride in sweep_config.strides:
            for learning_rate in sweep_config.learning_rates:
                for vote_threshold in sweep_config.vote_thresholds:
                    for max_weight in sweep_config.max_weights:
                        for seed in sweep_config.seeds:
                            experiment_config = train_binary.ExperimentConfig(
                                transport=sweep_config.transport,
                                max_iterations=sweep_config.max_iterations,
                                epochs=sweep_config.epochs,
                                patch_size=patch_size,
                                stride=stride,
                                shard_count=train_binary.DEFAULT_SHARD_COUNT,
                                learning_rate=learning_rate,
                                vote_threshold=vote_threshold,
                                max_weight=max_weight,
                                model_selection=sweep_config.model_selection,
                                patience=sweep_config.patience,
                                seed=seed,
                            )
                            experiment_result = train_binary.run_experiment(experiment_config)
                            per_class_accuracy = experiment_result.evaluation_metrics[
                                "per_class_accuracy"
                            ]
                            selected_evaluation_accuracy = _as_optional_float(
                                experiment_result.metrics["selected_evaluation_accuracy"]
                            )
                            results.append(
                                {
                                    "transport": experiment_config.transport,
                                    "patch_size": experiment_config.patch_size,
                                    "stride": experiment_config.stride,
                                    "shard_count": experiment_config.shard_count,
                                    "learning_rate": experiment_config.learning_rate,
                                    "vote_threshold": experiment_config.vote_threshold,
                                    "max_weight": experiment_config.max_weight,
                                    "seed": experiment_config.seed,
                                    "epochs": experiment_config.epochs,
                                    "model_selection": experiment_config.model_selection,
                                    "patience": experiment_config.patience,
                                    "train_samples": experiment_result.dataset_summary.train_samples,
                                    "eval_samples": experiment_result.dataset_summary.eval_samples,
                                    "total_samples": experiment_result.metrics["total_samples"],
                                    "correct_predictions": experiment_result.metrics[
                                        "correct_predictions"
                                    ],
                                    "final_training_accuracy": experiment_result.metrics[
                                        "final_training_accuracy"
                                    ],
                                    "evaluation_accuracy": (
                                        selected_evaluation_accuracy
                                        if selected_evaluation_accuracy is not None
                                        else float(
                                            experiment_result.evaluation_metrics["accuracy"]
                                        )
                                    ),
                                    "selected_epoch_index": experiment_result.metrics[
                                        "selected_epoch_index"
                                    ],
                                    "selected_evaluation_accuracy": selected_evaluation_accuracy,
                                    "class_0_accuracy": _lookup_class_accuracy(
                                        per_class_accuracy,
                                        class_id=0,
                                    ),
                                    "class_1_accuracy": _lookup_class_accuracy(
                                        per_class_accuracy,
                                        class_id=1,
                                    ),
                                }
                            )
    return results


def write_sweep_results(
    output_path: Path,
    results: list[dict[str, object]],
    *,
    detailed_output: bool = False,
    include_ablation_fields: bool = False,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "transport",
        "patch_size",
        "stride",
        "shard_count",
        "learning_rate",
        "seed",
        "total_samples",
        "correct_predictions",
        "evaluation_accuracy",
    ]
    if detailed_output:
        fieldnames = [
            "transport",
            "patch_size",
            "stride",
            "shard_count",
            "learning_rate",
            "seed",
            "epochs",
            "train_samples",
            "eval_samples",
            "total_samples",
            "correct_predictions",
            "evaluation_accuracy",
        ]
    if include_ablation_fields:
        fieldnames = [
            "transport",
            "patch_size",
            "stride",
            "shard_count",
            "learning_rate",
            "vote_threshold",
            "max_weight",
            "seed",
            "epochs",
            "model_selection",
            "patience",
            "train_samples",
            "eval_samples",
            "total_samples",
            "correct_predictions",
            "evaluation_accuracy",
            "selected_epoch_index",
            "selected_evaluation_accuracy",
            "final_training_accuracy",
            "class_0_accuracy",
            "class_1_accuracy",
        ]
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(results)


def write_sweep_summary(
    output_path: Path,
    results: list[dict[str, object]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "patch_size",
        "stride",
        "learning_rate",
        "epochs",
        "run_count",
        "vote_threshold",
        "max_weight",
        "mean_evaluation_accuracy",
        "min_evaluation_accuracy",
        "max_evaluation_accuracy",
        "mean_selected_evaluation_accuracy",
        "min_selected_evaluation_accuracy",
        "max_selected_evaluation_accuracy",
        "mean_final_training_accuracy",
        "mean_class_0_accuracy",
        "mean_class_1_accuracy",
    ]
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(_build_summary_rows(results))


def _build_summary_rows(results: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped_runs: dict[tuple[int, int, float, int, float, float], list[dict[str, object]]] = {}
    for result in results:
        key = (
            int(result["patch_size"]),
            int(result["stride"]),
            float(result["learning_rate"]),
            int(result["epochs"]),
            float(result["vote_threshold"]),
            float(result["max_weight"]),
        )
        grouped_runs.setdefault(key, []).append(result)

    summary_rows: list[dict[str, object]] = []
    for key in sorted(grouped_runs):
        runs = grouped_runs[key]
        evaluation_accuracies = [float(run["evaluation_accuracy"]) for run in runs]
        selected_evaluation_accuracies = [
            _as_float(run["selected_evaluation_accuracy"])
            for run in runs
            if run["selected_evaluation_accuracy"] is not None
        ]
        final_training_accuracies = [
            float(run["final_training_accuracy"])
            for run in runs
        ]
        class_0_accuracies = [
            _as_float(run["class_0_accuracy"])
            for run in runs
            if run["class_0_accuracy"] is not None
        ]
        class_1_accuracies = [
            _as_float(run["class_1_accuracy"])
            for run in runs
            if run["class_1_accuracy"] is not None
        ]
        patch_size, stride, learning_rate, epochs, vote_threshold, max_weight = key
        summary_rows.append(
            {
                "patch_size": patch_size,
                "stride": stride,
                "learning_rate": learning_rate,
                "epochs": epochs,
                "run_count": len(runs),
                "vote_threshold": vote_threshold,
                "max_weight": max_weight,
                "mean_evaluation_accuracy": sum(evaluation_accuracies) / len(evaluation_accuracies),
                "min_evaluation_accuracy": min(evaluation_accuracies),
                "max_evaluation_accuracy": max(evaluation_accuracies),
                "mean_selected_evaluation_accuracy": (
                    sum(selected_evaluation_accuracies) / len(selected_evaluation_accuracies)
                    if selected_evaluation_accuracies
                    else None
                ),
                "min_selected_evaluation_accuracy": (
                    min(selected_evaluation_accuracies)
                    if selected_evaluation_accuracies
                    else None
                ),
                "max_selected_evaluation_accuracy": (
                    max(selected_evaluation_accuracies)
                    if selected_evaluation_accuracies
                    else None
                ),
                "mean_final_training_accuracy": (
                    sum(final_training_accuracies) / len(final_training_accuracies)
                ),
                "mean_class_0_accuracy": _mean_or_none(class_0_accuracies),
                "mean_class_1_accuracy": _mean_or_none(class_1_accuracies),
            }
        )
    return summary_rows


def _summary_output_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.summary{output_path.suffix}")


def _parse_args() -> SweepConfig:
    parser = argparse.ArgumentParser(description="Run a small DopaNet experiment sweep")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-iterations", type=int, default=train_binary.DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--epochs", type=int, default=train_binary.DEFAULT_EPOCHS)
    parser.add_argument("--transport", choices=train_binary.TRANSPORT_CHOICES, default="in-memory")
    parser.add_argument("--patch-sizes", required=True)
    parser.add_argument("--strides", required=True)
    parser.add_argument("--learning-rates", required=True)
    parser.add_argument("--vote-thresholds")
    parser.add_argument("--max-weights")
    parser.add_argument(
        "--model-selection",
        choices=train_binary.MODEL_SELECTION_CHOICES,
        default="best",
    )
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--detailed-output", action="store_true")
    args = parser.parse_args()

    try:
        return SweepConfig(
            output=args.output,
            max_iterations=args.max_iterations,
            epochs=args.epochs,
            transport=args.transport,
            patch_sizes=_parse_int_list(args.patch_sizes, "patch sizes"),
            strides=_parse_int_list(args.strides, "strides"),
            learning_rates=_parse_float_list(args.learning_rates, "learning rates"),
            vote_thresholds=(
                _parse_float_list(args.vote_thresholds, "vote thresholds")
                if args.vote_thresholds is not None
                else (train_binary.DEFAULT_VOTE_THRESHOLD,)
            ),
            max_weights=(
                _parse_float_list(args.max_weights, "max weights")
                if args.max_weights is not None
                else (train_binary.DEFAULT_MAX_WEIGHT,)
            ),
            seeds=_parse_int_list(args.seeds, "seeds"),
            model_selection=args.model_selection,
            patience=args.patience,
            detailed_output=args.detailed_output,
            include_ablation_fields=(
                args.vote_thresholds is not None
                or args.max_weights is not None
                or args.model_selection != "best"
                or args.patience is not None
            ),
        )
    except ValueError as error:
        parser.error(str(error))


def _parse_int_list(value: str, field_name: str) -> tuple[int, ...]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"{field_name} must be a comma-separated list of integers")
    try:
        return tuple(int(part) for part in parts)
    except ValueError as error:
        raise ValueError(f"{field_name} must be a comma-separated list of integers") from error


def _parse_float_list(value: str, field_name: str) -> tuple[float, ...]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"{field_name} must be a comma-separated list of numbers")
    try:
        return tuple(float(part) for part in parts)
    except ValueError as error:
        raise ValueError(f"{field_name} must be a comma-separated list of numbers") from error


def _lookup_class_accuracy(
    per_class_accuracy: object,
    *,
    class_id: int,
) -> float | None:
    if not isinstance(per_class_accuracy, dict):
        return None
    return _as_optional_float(per_class_accuracy.get(class_id))


def _as_optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _as_float(value: object) -> float:
    return float(value)


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


if __name__ == "__main__":
    main()
