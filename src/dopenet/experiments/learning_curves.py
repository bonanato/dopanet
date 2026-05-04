import argparse
import csv
import json
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier

from dopenet.app.trainer import evaluate, train
from dopenet.data.encoding import IMAGE_SIZE
from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.experiments._config_io import parse_class_ids_argument
from dopenet.experiments._runtime import build_runtime as _build_runtime
from dopenet.experiments._types import (
    CONFIDENCE_REWARD_MODE_CHOICES,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_EVAL_SAMPLES,
    DEFAULT_MAX_TRAIN_SAMPLES,
    DEFAULT_MAX_WEIGHT,
    DEFAULT_PATCH_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VOTE_THRESHOLD,
    ExperimentConfig,
)
from dopenet.experiments.train_binary import build_dataset_split as _build_dataset_split

MODEL_CHOICES = (
    "dope_mvp",
    "dope_confidence",
    "dummy",
    "sgd_logreg",
    "mlp_incremental",
)

Row = dict[str, object]
Label = int | str


@dataclass(slots=True)
class LearningCurveConfig:
    seeds: tuple[int, ...]
    budgets: tuple[int, ...]
    models: tuple[str, ...]
    output_csv: Path | None = None
    output_json: Path | None = None
    class_ids: tuple[int, ...] | None = None
    train_ratio: float = DEFAULT_TRAIN_RATIO
    max_train_samples: int | None = DEFAULT_MAX_TRAIN_SAMPLES
    max_eval_samples: int | None = DEFAULT_MAX_EVAL_SAMPLES
    data_dir: Path | None = None
    patch_size: int = DEFAULT_PATCH_SIZE
    stride: int = DEFAULT_STRIDE
    learning_rate: float = DEFAULT_LEARNING_RATE
    vote_threshold: float = DEFAULT_VOTE_THRESHOLD
    max_weight: float = DEFAULT_MAX_WEIGHT
    confidence_reward_mode: str = "none"
    confidence_strength: float = 0.0

    def __post_init__(self) -> None:
        if not self.seeds:
            raise ValueError("seeds must not be empty")
        if not self.budgets:
            raise ValueError("budgets must not be empty")
        if not self.models:
            raise ValueError("models must not be empty")
        if any(budget <= 0 for budget in self.budgets):
            raise ValueError("budgets must contain only positive integers")
        invalid_models = [
            model_name for model_name in self.models if model_name not in MODEL_CHOICES
        ]
        if invalid_models:
            raise ValueError(
                "models must be chosen from " + ", ".join(MODEL_CHOICES)
            )
        if not 0.0 < self.train_ratio < 1.0:
            raise ValueError("train_ratio must be between 0 and 1")
        if self.max_train_samples is not None and self.max_train_samples <= 0:
            raise ValueError("max_train_samples must be greater than 0")
        if self.max_eval_samples is not None and self.max_eval_samples <= 0:
            raise ValueError("max_eval_samples must be greater than 0")
        if self.patch_size <= 0:
            raise ValueError("patch_size must be greater than 0")
        if self.stride <= 0:
            raise ValueError("stride must be greater than 0")
        if self.learning_rate < 0.0:
            raise ValueError("learning_rate must be greater than or equal to 0")
        if self.max_weight < 0.0:
            raise ValueError("max_weight must be greater than or equal to 0")
        if self.confidence_reward_mode not in CONFIDENCE_REWARD_MODE_CHOICES:
            raise ValueError(
                "confidence_reward_mode must be one of "
                f"{CONFIDENCE_REWARD_MODE_CHOICES}"
            )
        if not 0.0 <= self.confidence_strength <= 1.0:
            raise ValueError("confidence_strength must be between 0.0 and 1.0")
        if self.class_ids is not None:
            unique_class_ids = tuple(dict.fromkeys(self.class_ids))
            if len(unique_class_ids) < 2:
                raise ValueError("class_ids must contain at least two unique values")
            self.class_ids = unique_class_ids
        self.seeds = tuple(dict.fromkeys(self.seeds))
        self.budgets = tuple(dict.fromkeys(self.budgets))
        self.models = tuple(dict.fromkeys(self.models))


def main(*, learning_curve_config: LearningCurveConfig | None = None) -> None:
    config = learning_curve_config or _parse_args()
    rows = run_learning_curves(config)
    _print_summary(rows)
    if config.output_csv is not None:
        _write_csv(config.output_csv, rows)
    if config.output_json is not None:
        _write_json(config.output_json, rows)


def run_learning_curves(learning_curve_config: LearningCurveConfig) -> list[Row]:
    rows: list[Row] = []
    for seed in learning_curve_config.seeds:
        training_samples, evaluation_samples = _build_dataset_split_for_seed(
            learning_curve_config,
            seed=seed,
        )
        class_ids = _resolve_class_ids(training_samples, evaluation_samples)
        evaluation_features = _samples_to_dense_features(evaluation_samples)
        evaluation_labels = [_coerce_label(sample.label) for sample in evaluation_samples]

        for budget in learning_curve_config.budgets:
            budgeted_training_samples = _budget_training_samples(
                training_samples,
                budget=budget,
                seed=seed,
            )
            budgeted_train_features = _samples_to_dense_features(budgeted_training_samples)
            budgeted_train_labels = [
                _coerce_label(sample.label) for sample in budgeted_training_samples
            ]

            for model_name in learning_curve_config.models:
                if model_name.startswith("dope_"):
                    row = _run_dopenet_budget(
                        learning_curve_config=learning_curve_config,
                        model_name=model_name,
                        seed=seed,
                        budget=budget,
                        training_samples=training_samples,
                        evaluation_samples=evaluation_samples,
                        class_ids=class_ids,
                    )
                else:
                    row = _run_sklearn_budget(
                        model_name=model_name,
                        seed=seed,
                        budget=budget,
                        train_features=budgeted_train_features,
                        train_labels=budgeted_train_labels,
                        evaluation_features=evaluation_features,
                        evaluation_labels=evaluation_labels,
                        class_ids=class_ids,
                    )
                rows.append(row)

    rows.sort(key=lambda row: (str(row["model"]), int(row["seed"]), int(row["budget"])))
    return rows


def _build_dataset_split_for_seed(
    learning_curve_config: LearningCurveConfig,
    *,
    seed: int,
) -> tuple[tuple[BinaryFashionMnistSample, ...], tuple[BinaryFashionMnistSample, ...]]:
    experiment_config = ExperimentConfig(
        seed=seed,
        class_ids=learning_curve_config.class_ids,
        train_ratio=learning_curve_config.train_ratio,
        max_train_samples=learning_curve_config.max_train_samples,
        max_eval_samples=learning_curve_config.max_eval_samples,
        data_dir=learning_curve_config.data_dir,
    )
    training_samples, evaluation_samples, _ = _build_dataset_split(
        experiment_config
    )
    return training_samples, evaluation_samples


def _budget_training_samples(
    training_samples: tuple[BinaryFashionMnistSample, ...],
    *,
    budget: int,
    seed: int,
) -> tuple[BinaryFashionMnistSample, ...]:
    ordered_samples = list(training_samples)
    random_state = random.Random(seed)
    random_state.shuffle(ordered_samples)
    return tuple(ordered_samples[: min(budget, len(ordered_samples))])


def _run_dopenet_budget(
    *,
    learning_curve_config: LearningCurveConfig,
    model_name: str,
    seed: int,
    budget: int,
    training_samples: tuple[BinaryFashionMnistSample, ...],
    evaluation_samples: tuple[BinaryFashionMnistSample, ...],
    class_ids: tuple[Label, ...],
) -> Row:
    confidence_reward_mode = "none"
    confidence_strength = 0.0
    if model_name == "dope_confidence":
        confidence_reward_mode = learning_curve_config.confidence_reward_mode
        confidence_strength = learning_curve_config.confidence_strength

    experiment_config = ExperimentConfig(
        transport="in-memory",
        max_iterations=budget,
        epochs=1,
        seed=seed,
        class_ids=learning_curve_config.class_ids,
        train_ratio=learning_curve_config.train_ratio,
        max_train_samples=learning_curve_config.max_train_samples,
        max_eval_samples=learning_curve_config.max_eval_samples,
        data_dir=learning_curve_config.data_dir,
        patch_size=learning_curve_config.patch_size,
        stride=learning_curve_config.stride,
        learning_rate=learning_curve_config.learning_rate,
        vote_threshold=learning_curve_config.vote_threshold,
        max_weight=learning_curve_config.max_weight,
        model_selection="final",
        confidence_reward_mode=confidence_reward_mode,
        confidence_strength=confidence_strength,
    )

    brainstem, _ = _build_runtime(
        experiment_config=experiment_config,
        class_ids=class_ids,
    )

    fit_start = time.perf_counter()
    train(
        brainstem=brainstem,
        samples=training_samples,
        max_iterations=budget,
        epochs=1,
        seed=seed,
        evaluation_samples=None,
        model_selection="final",
        patience=None,
    )
    fit_time_seconds = time.perf_counter() - fit_start

    evaluation_start = time.perf_counter()
    evaluation_metrics = evaluate(brainstem=brainstem, samples=evaluation_samples)
    eval_time_seconds = time.perf_counter() - evaluation_start

    return _build_row(
        model_name=model_name,
        seed=seed,
        budget=budget,
        train_samples_used=min(budget, len(training_samples)),
        eval_samples=len(evaluation_samples),
        accuracy=float(evaluation_metrics["accuracy"]),
        class_0_accuracy=_lookup_class_accuracy(
            evaluation_metrics["per_class_accuracy"], 0
        ),
        class_1_accuracy=_lookup_class_accuracy(
            evaluation_metrics["per_class_accuracy"], 1
        ),
        fit_time_seconds=fit_time_seconds,
        eval_time_seconds=eval_time_seconds,
    )


def _run_sklearn_budget(
    *,
    model_name: str,
    seed: int,
    budget: int,
    train_features: list[list[float]],
    train_labels: list[Label],
    evaluation_features: list[list[float]],
    evaluation_labels: list[Label],
    class_ids: tuple[Label, ...],
) -> Row:
    fit_start = time.perf_counter()
    model = _fit_incremental_model(
        model_name=model_name,
        seed=seed,
        train_features=train_features,
        train_labels=train_labels,
        class_ids=class_ids,
    )
    fit_time_seconds = time.perf_counter() - fit_start

    evaluation_start = time.perf_counter()
    predicted_labels = [_coerce_label(prediction) for prediction in model.predict(evaluation_features)]
    metrics = _build_metrics(
        actual_labels=evaluation_labels,
        predicted_labels=predicted_labels,
        class_ids=class_ids,
    )
    eval_time_seconds = time.perf_counter() - evaluation_start

    return _build_row(
        model_name=model_name,
        seed=seed,
        budget=budget,
        train_samples_used=len(train_features),
        eval_samples=len(evaluation_labels),
        accuracy=float(metrics["accuracy"]),
        class_0_accuracy=_lookup_class_accuracy(metrics["per_class_accuracy"], 0),
        class_1_accuracy=_lookup_class_accuracy(metrics["per_class_accuracy"], 1),
        fit_time_seconds=fit_time_seconds,
        eval_time_seconds=eval_time_seconds,
    )


def _fit_incremental_model(
    *,
    model_name: str,
    seed: int,
    train_features: list[list[float]],
    train_labels: list[Label],
    class_ids: tuple[Label, ...],
) -> object:
    if model_name == "dummy":
        model = DummyClassifier(strategy="most_frequent")
        model.fit(train_features, train_labels)
        return model

    if model_name == "sgd_logreg":
        model = SGDClassifier(
            loss="log_loss",
            random_state=seed,
            shuffle=False,
        )
    elif model_name == "mlp_incremental":
        model = MLPClassifier(
            hidden_layer_sizes=(64,),
            solver="sgd",
            shuffle=False,
            random_state=seed,
            learning_rate_init=0.01,
            max_iter=1,
        )
    else:
        raise ValueError(
            "model_name must be one of dummy, sgd_logreg, mlp_incremental"
        )

    classes = list(class_ids)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        for feature_row, label in zip(train_features, train_labels, strict=True):
            model.partial_fit([feature_row], [label], classes=classes)

    return model


def _samples_to_dense_features(
    samples: tuple[BinaryFashionMnistSample, ...],
) -> list[list[float]]:
    features: list[list[float]] = []
    for sample in samples:
        dense_values = [0.0] * IMAGE_SIZE
        for activation in sample.activations:
            dense_values[activation.index] = activation.value
        features.append(dense_values)
    return features


def _build_metrics(
    *,
    actual_labels: list[Label],
    predicted_labels: list[Label],
    class_ids: tuple[Label, ...],
) -> dict[str, object]:
    correct_predictions = 0
    per_class_counts = {
        class_id: {"total": 0, "correct": 0} for class_id in class_ids
    }
    confusion_matrix = {
        actual_class: {
            predicted_class: 0 for predicted_class in (*class_ids, None)
        }
        for actual_class in class_ids
    }

    for actual_label, predicted_label in zip(
        actual_labels, predicted_labels, strict=True
    ):
        if predicted_label == actual_label:
            correct_predictions += 1

        per_class_counts[actual_label]["total"] += 1
        if predicted_label == actual_label:
            per_class_counts[actual_label]["correct"] += 1
        confusion_matrix[actual_label][predicted_label] += 1

    total_samples = len(actual_labels)
    per_class_accuracy = {
        class_id: (
            counts["correct"] / counts["total"]
            if counts["total"] > 0
            else None
        )
        for class_id, counts in per_class_counts.items()
    }
    return {
        "accuracy": (correct_predictions / total_samples if total_samples else 0.0),
        "per_class_counts": per_class_counts,
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": confusion_matrix,
    }


def _build_row(
    *,
    model_name: str,
    seed: int,
    budget: int,
    train_samples_used: int,
    eval_samples: int,
    accuracy: float,
    class_0_accuracy: float | None,
    class_1_accuracy: float | None,
    fit_time_seconds: float,
    eval_time_seconds: float,
) -> Row:
    total_time_seconds = fit_time_seconds + eval_time_seconds
    return {
        "model": model_name,
        "seed": seed,
        "budget": budget,
        "train_samples_used": train_samples_used,
        "eval_samples": eval_samples,
        "accuracy": accuracy,
        "class_0_accuracy": class_0_accuracy,
        "class_1_accuracy": class_1_accuracy,
        "fit_time_seconds": fit_time_seconds,
        "eval_time_seconds": eval_time_seconds,
        "total_time_seconds": total_time_seconds,
    }


def _lookup_class_accuracy(
    per_class_accuracy: object,
    class_label: int,
) -> float | None:
    if not isinstance(per_class_accuracy, dict):
        return None
    if class_label in per_class_accuracy:
        value = per_class_accuracy[class_label]
    else:
        value = per_class_accuracy.get(str(class_label))
    if value is None:
        return None
    return float(value)


def _resolve_class_ids(
    training_samples: tuple[BinaryFashionMnistSample, ...],
    evaluation_samples: tuple[BinaryFashionMnistSample, ...],
) -> tuple[Label, ...]:
    return tuple(
        sorted(
            {sample.label for sample in (*training_samples, *evaluation_samples)},
            key=str,
        )
    )


def _coerce_label(value: object) -> Label:
    if isinstance(value, str):
        return value
    return int(value)


def _write_csv(output_path: Path, rows: list[Row]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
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
    ]
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(output_path: Path, rows: list[Row]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(_normalise_json_value(rows), indent=2, sort_keys=True) + "\n"
    )


def _normalise_json_value(value: object) -> object:
    if isinstance(value, dict):
        return {
            _normalise_json_key(key): _normalise_json_value(nested_value)
            for key, nested_value in value.items()
        }
    if isinstance(value, list):
        return [_normalise_json_value(item) for item in value]
    return value


def _normalise_json_key(key: object) -> str:
    if key is None:
        return "None"
    return str(key)


def _print_summary(rows: list[Row]) -> None:
    print(
        "rows="
        f"{len(rows)} "
        f"models={sorted({str(row['model']) for row in rows})} "
        f"seeds={sorted({int(row['seed']) for row in rows})} "
        f"budgets={sorted({int(row['budget']) for row in rows})}"
    )


def _parse_args() -> LearningCurveConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Run matched DopaNet and incremental sklearn learning-curve experiments "
            "on the binary Fashion-MNIST protocol"
        )
    )
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--budgets", default="20,40,60,100,200")
    parser.add_argument(
        "--models",
        default="dope_mvp,dope_confidence,dummy,sgd_logreg,mlp_incremental",
    )
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--class-ids", default=None)
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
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
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
    )
    parser.add_argument(
        "--vote-threshold",
        type=float,
        default=DEFAULT_VOTE_THRESHOLD,
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=DEFAULT_MAX_WEIGHT,
    )
    parser.add_argument(
        "--confidence-reward-mode",
        choices=CONFIDENCE_REWARD_MODE_CHOICES,
        default="none",
    )
    parser.add_argument(
        "--confidence-strength",
        type=float,
        default=0.0,
    )
    arguments = parser.parse_args()

    parsed_class_ids: tuple[int, ...] | None = None
    if arguments.class_ids is not None:
        try:
            parsed_class_ids = parse_class_ids_argument(arguments.class_ids)
        except ValueError as error:
            parser.error(str(error))

    try:
        return LearningCurveConfig(
            seeds=_parse_int_tuple(arguments.seeds, name="seeds"),
            budgets=_parse_int_tuple(arguments.budgets, name="budgets"),
            models=_parse_model_names(arguments.models),
            output_csv=arguments.output_csv,
            output_json=arguments.output_json,
            class_ids=parsed_class_ids,
            train_ratio=arguments.train_ratio,
            max_train_samples=arguments.max_train_samples,
            max_eval_samples=arguments.max_eval_samples,
            data_dir=arguments.data_dir,
            patch_size=arguments.patch_size,
            stride=arguments.stride,
            learning_rate=arguments.learning_rate,
            vote_threshold=arguments.vote_threshold,
            max_weight=arguments.max_weight,
            confidence_reward_mode=arguments.confidence_reward_mode,
            confidence_strength=arguments.confidence_strength,
        )
    except ValueError as error:
        parser.error(str(error))


def _parse_int_tuple(value: str, *, name: str) -> tuple[int, ...]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"{name} must be a comma-separated list of integers")
    try:
        return tuple(int(part) for part in parts)
    except ValueError as error:
        raise ValueError(f"{name} must be a comma-separated list of integers") from error


def _parse_model_names(value: str) -> tuple[str, ...]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("models must be a comma-separated list")
    return tuple(parts)


if __name__ == "__main__":
    main()
