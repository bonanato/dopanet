import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from dopenet.data.encoding import IMAGE_SIZE
from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.experiments._config_io import parse_class_ids_argument
from dopenet.experiments._types import (
    DEFAULT_MAX_EVAL_SAMPLES,
    DEFAULT_MAX_TRAIN_SAMPLES,
    DEFAULT_SPLIT_SEED,
    DEFAULT_TRAIN_RATIO,
    ExperimentConfig,
)
from dopenet.experiments.train_binary import build_dataset_split

BASELINE_MODEL_CHOICES = ("dummy", "logreg", "mlp")
Label = int | str


@dataclass(slots=True)
class BaselineConfig:
    output_json: Path | None = None
    seed: int = DEFAULT_SPLIT_SEED
    class_ids: tuple[int, ...] | None = None
    max_train_samples: int | None = DEFAULT_MAX_TRAIN_SAMPLES
    max_eval_samples: int | None = DEFAULT_MAX_EVAL_SAMPLES
    train_ratio: float = DEFAULT_TRAIN_RATIO
    models: tuple[str, ...] = BASELINE_MODEL_CHOICES

    def __post_init__(self) -> None:
        invalid_models = [
            model_name
            for model_name in self.models
            if model_name not in BASELINE_MODEL_CHOICES
        ]
        if invalid_models:
            raise ValueError(
                "models must be chosen from " + ", ".join(BASELINE_MODEL_CHOICES)
            )
        if not 0.0 < self.train_ratio < 1.0:
            raise ValueError("train_ratio must be between 0 and 1")
        if self.max_train_samples is not None and self.max_train_samples <= 0:
            raise ValueError("max_train_samples must be greater than 0")
        if self.max_eval_samples is not None and self.max_eval_samples <= 0:
            raise ValueError("max_eval_samples must be greater than 0")
        if self.class_ids is not None:
            unique_class_ids = tuple(dict.fromkeys(self.class_ids))
            if len(unique_class_ids) < 2:
                raise ValueError("class_ids must contain at least two unique values")
            self.class_ids = unique_class_ids
        self.models = tuple(dict.fromkeys(self.models))


def main(*, baseline_config: BaselineConfig | None = None) -> None:
    config = baseline_config or _parse_args()
    results = run_baselines(config)
    _print_results(config, results)
    if config.output_json is not None:
        _write_output_json(config.output_json, results)


def run_baselines(baseline_config: BaselineConfig) -> dict[str, object]:
    experiment_config = ExperimentConfig(
        seed=baseline_config.seed,
        class_ids=baseline_config.class_ids,
        train_ratio=baseline_config.train_ratio,
        max_train_samples=baseline_config.max_train_samples,
        max_eval_samples=baseline_config.max_eval_samples,
    )
    training_samples, evaluation_samples, dataset_summary = build_dataset_split(
        experiment_config
    )
    train_features = _samples_to_dense_features(training_samples)
    eval_features = _samples_to_dense_features(evaluation_samples)
    train_labels = [_coerce_label(sample.label) for sample in training_samples]
    eval_labels = [_coerce_label(sample.label) for sample in evaluation_samples]
    class_ids = tuple(sorted({*train_labels, *eval_labels}, key=str))

    results: dict[str, object] = {
        "seed": baseline_config.seed,
        "train_samples": dataset_summary.train_samples,
        "eval_samples": dataset_summary.eval_samples,
        "train_class_counts": dataset_summary.train_class_counts,
        "eval_class_counts": dataset_summary.eval_class_counts,
    }
    for model_name in baseline_config.models:
        predicted_labels = _predict_with_model(
            model_name=model_name,
            train_features=train_features,
            train_labels=train_labels,
            eval_features=eval_features,
            seed=baseline_config.seed,
        )
        results[model_name] = _build_metrics(
            actual_labels=eval_labels,
            predicted_labels=predicted_labels,
            class_ids=class_ids,
        )
    return results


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


def _predict_with_model(
    *,
    model_name: str,
    train_features: list[list[float]],
    train_labels: list[Label],
    eval_features: list[list[float]],
    seed: int,
) -> list[Label]:
    if model_name == "dummy":
        model = DummyClassifier(strategy="most_frequent")
    elif model_name == "logreg":
        model = LogisticRegression(
            solver="liblinear",
            max_iter=1000,
            random_state=seed,
        )
    else:
        model = MLPClassifier(
            hidden_layer_sizes=(64,),
            solver="lbfgs",
            max_iter=300,
            random_state=seed,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        model.fit(train_features, train_labels)
    return [_coerce_label(prediction) for prediction in model.predict(eval_features)]


def _build_metrics(
    *,
    actual_labels: list[Label],
    predicted_labels: list[Label],
    class_ids: tuple[Label, ...],
) -> dict[str, object]:
    correct_predictions = 0
    per_class_counts = {
        class_id: {"total": 0, "correct": 0}
        for class_id in class_ids
    }
    confusion_matrix = {
        actual_class: {
            predicted_class: 0
            for predicted_class in (*class_ids, None)
        }
        for actual_class in class_ids
    }

    for actual_label, predicted_label in zip(actual_labels, predicted_labels, strict=True):
        if predicted_label == actual_label:
            correct_predictions += 1

        class_counts = per_class_counts[actual_label]
        class_counts["total"] += 1
        if predicted_label == actual_label:
            class_counts["correct"] += 1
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
        "accuracy": (
            correct_predictions / total_samples
            if total_samples
            else 0.0
        ),
        "per_class_counts": per_class_counts,
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": confusion_matrix,
    }


def _print_results(config: BaselineConfig, results: dict[str, object]) -> None:
    print(
        "seed="
        f"{config.seed} "
        f"train_samples={results['train_samples']} "
        f"eval_samples={results['eval_samples']} "
        f"train_class_counts={results['train_class_counts']} "
        f"eval_class_counts={results['eval_class_counts']}"
    )
    for model_name in config.models:
        model_metrics = results[model_name]
        print(
            f"{model_name}_accuracy={model_metrics['accuracy']} "
            f"{model_name}_per_class_accuracy={model_metrics['per_class_accuracy']} "
            f"{model_name}_confusion_matrix={model_metrics['confusion_matrix']}"
        )


def _write_output_json(output_path: Path, results: dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(_normalise_json_value(results), indent=2, sort_keys=True) + "\n"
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


def _coerce_label(value: object) -> Label:
    if isinstance(value, str):
        return value
    return int(value)


def _parse_args() -> BaselineConfig:
    parser = argparse.ArgumentParser(
        description="Run matched sklearn baselines on the DopaNet binary Fashion-MNIST protocol"
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--class-ids", default=None)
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
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--models", default="dummy,logreg,mlp")
    args = parser.parse_args()

    parsed_class_ids: tuple[int, ...] | None = None
    if args.class_ids is not None:
        try:
            parsed_class_ids = parse_class_ids_argument(args.class_ids)
        except ValueError as error:
            parser.error(str(error))

    try:
        return BaselineConfig(
            output_json=args.output_json,
            seed=args.seed,
            class_ids=parsed_class_ids,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
            train_ratio=args.train_ratio,
            models=_parse_models_argument(args.models),
        )
    except ValueError as error:
        parser.error(str(error))


def _parse_models_argument(value: str) -> tuple[str, ...]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("models must be a comma-separated list")
    models = tuple(parts)
    invalid_models = [
        model_name
        for model_name in models
        if model_name not in BASELINE_MODEL_CHOICES
    ]
    if invalid_models:
        raise ValueError(
            "models must be chosen from " + ", ".join(BASELINE_MODEL_CHOICES)
        )
    return models


if __name__ == "__main__":
    main()
