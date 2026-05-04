import json
from pathlib import Path

from dopenet.experiments._types import ExperimentResult


def print_experiment_result(result: ExperimentResult) -> None:
    print(
        "epochs="
        f"{result.metrics['epochs']} "
        f"final_training_accuracy={result.metrics['final_training_accuracy']} "
        f"best_epoch_index={result.metrics['best_epoch_index']} "
        f"best_evaluation_accuracy={result.metrics['best_evaluation_accuracy']} "
        f"selected_model={result.metrics['selected_model']} "
        f"selected_epoch_index={result.metrics['selected_epoch_index']} "
        f"selected_evaluation_accuracy={result.metrics['selected_evaluation_accuracy']} "
        f"stopped_early={result.metrics['stopped_early']} "
        f"stop_reason={result.metrics['stop_reason']} "
        f"epoch_metrics={result.metrics['epoch_metrics']}"
    )
    print(
        "train_samples="
        f"{result.dataset_summary.train_samples} "
        f"eval_samples={result.dataset_summary.eval_samples} "
        f"train_class_counts={result.dataset_summary.train_class_counts} "
        f"eval_class_counts={result.dataset_summary.eval_class_counts}"
    )
    print(
        "correct_predictions="
        f"{result.metrics['correct_predictions']} total_samples={result.metrics['total_samples']} "
        f"total_spikes={result.metrics['total_spikes']} "
        f"total_reward_events={result.metrics['total_reward_events']} "
        f"min_weight={result.experiment_config.min_weight:.3f} "
        f"max_weight={result.experiment_config.max_weight:.3f} "
        f"confidence_reward_mode={result.experiment_config.confidence_reward_mode} "
        f"confidence_strength={result.experiment_config.confidence_strength:.3f} "
        f"confidence_support_bias={result.experiment_config.confidence_support_bias:.3f} "
        f"vote_weight_min={result.vote_weight_min:.3f} "
        f"vote_weight_max={result.vote_weight_max:.3f}"
    )
    print(
        "evaluation_accuracy="
        f"{result.evaluation_metrics['accuracy']} "
        f"evaluation_per_class_counts={result.evaluation_metrics['per_class_counts']} "
        f"evaluation_per_class_accuracy={result.evaluation_metrics['per_class_accuracy']} "
        f"evaluation_confusion_matrix={result.evaluation_metrics['confusion_matrix']}"
    )


def write_result_export_json(
    result: ExperimentResult,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            normalise_json_value(build_result_export_payload(result)),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def build_result_export_payload(result: ExperimentResult) -> dict[str, object]:
    return {
        "transport": result.experiment_config.transport,
        "seed": result.experiment_config.seed,
        "epochs": result.metrics["epochs"],
        "max_iterations": result.experiment_config.max_iterations,
        "train_samples": result.dataset_summary.train_samples,
        "eval_samples": result.dataset_summary.eval_samples,
        "train_class_counts": result.dataset_summary.train_class_counts,
        "eval_class_counts": result.dataset_summary.eval_class_counts,
        "correct_predictions": result.metrics["correct_predictions"],
        "total_samples": result.metrics["total_samples"],
        "total_spikes": result.metrics["total_spikes"],
        "total_reward_events": result.metrics["total_reward_events"],
        "evaluation_accuracy": result.evaluation_metrics["accuracy"],
        "evaluation_per_class_counts": result.evaluation_metrics["per_class_counts"],
        "evaluation_per_class_accuracy": result.evaluation_metrics["per_class_accuracy"],
        "evaluation_confusion_matrix": result.evaluation_metrics["confusion_matrix"],
        "vote_weight_min": result.vote_weight_min,
        "vote_weight_max": result.vote_weight_max,
        "reward_ablation_mode": result.experiment_config.reward_ablation_mode,
        "trace_ablation_mode": result.experiment_config.trace_ablation_mode,
        "epoch_metrics": {
            "epochs": result.metrics["epoch_metrics"],
            "confidence_reward_mode": result.experiment_config.confidence_reward_mode,
            "confidence_strength": result.experiment_config.confidence_strength,
            "confidence_support_bias": result.experiment_config.confidence_support_bias,
            "best_epoch_index": result.metrics["best_epoch_index"],
            "best_evaluation_accuracy": result.metrics["best_evaluation_accuracy"],
            "selected_model": result.metrics["selected_model"],
            "selected_epoch_index": result.metrics["selected_epoch_index"],
            "selected_evaluation_accuracy": result.metrics["selected_evaluation_accuracy"],
            "stopped_early": result.metrics["stopped_early"],
            "stop_reason": result.metrics["stop_reason"],
        },
    }


def normalise_json_value(value: object) -> object:
    if isinstance(value, dict):
        return {
            normalise_json_key(key): normalise_json_value(nested_value)
            for key, nested_value in value.items()
        }
    if isinstance(value, list):
        return [normalise_json_value(item) for item in value]
    return value


def normalise_json_key(key: object) -> str:
    if key is None:
        return "None"
    return str(key)
