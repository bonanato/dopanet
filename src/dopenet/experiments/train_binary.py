import argparse
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

from dopenet.app.brainstem import Brainstem
from dopenet.app.trainer import apply_reward_ablation, evaluate, train
from dopenet.data.download import download_fashion_mnist
from dopenet.domain.neuron import Neuron
from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.data.fashion_mnist import load_binary_fashion_mnist
from dopenet.experiments._config_io import load_runtime_config as _load_config
from dopenet.experiments._config_io import parse_class_ids_argument as _parse_class_ids_argument
from dopenet.experiments._config_io import resolve_data_dir as _resolve_data_dir
from dopenet.experiments._config_io import write_runtime_config as _write_runtime_config
from dopenet.experiments._dataset import build_dataset_split as _build_dataset_split
from dopenet.experiments._dataset import load_selected_fashion_mnist as _load_selected_fashion_mnist
from dopenet.experiments._dataset import resolve_class_ids as _resolve_class_ids
from dopenet.experiments._dataset import resolve_runtime_class_ids as _resolve_runtime_class_ids
from dopenet.experiments._result_io import print_experiment_result as _print_experiment_result
from dopenet.experiments._result_io import write_result_export_json as _write_result_export_json
from dopenet.experiments._runtime import build_nats_brainstem as _build_nats_brainstem
from dopenet.experiments._runtime import build_runtime as _build_runtime
from dopenet.experiments._runtime import build_runtime_from_snapshots as _build_runtime_from_snapshots
from dopenet.experiments._runtime import build_worker_environment as _build_worker_environment
from dopenet.experiments._runtime import build_worker_ids as _build_worker_ids
from dopenet.experiments._runtime import build_worker_runtime
from dopenet.experiments._runtime import load_worker_experiment_config_from_environment as _load_worker_experiment_config_from_environment
from dopenet.experiments._runtime import nats_worker_ids as _nats_worker_ids
from dopenet.experiments._runtime import request_worker_snapshots as _request_worker_snapshots
from dopenet.experiments._runtime import reset_runtime_state as _reset_runtime_state
from dopenet.experiments._runtime import vote_weight_stats as _vote_weight_stats
from dopenet.experiments._types import CONFIDENCE_REWARD_MODE_CHOICES
from dopenet.experiments._types import DatasetSummary
from dopenet.experiments._types import DEFAULT_ACTIVATION_THRESHOLD
from dopenet.experiments._types import DEFAULT_DATASET_CLASS_IDS
from dopenet.experiments._types import DEFAULT_EPOCHS
from dopenet.experiments._types import DEFAULT_HIDDEN_THRESHOLD
from dopenet.experiments._types import DEFAULT_LEARNING_RATE
from dopenet.experiments._types import DEFAULT_MAX_EVAL_SAMPLES
from dopenet.experiments._types import DEFAULT_MAX_ITERATIONS
from dopenet.experiments._types import DEFAULT_MAX_TRAIN_SAMPLES
from dopenet.experiments._types import DEFAULT_MAX_WEIGHT
from dopenet.experiments._types import DEFAULT_MIN_WEIGHT
from dopenet.experiments._types import DEFAULT_PATCH_SIZE
from dopenet.experiments._types import DEFAULT_SHARD_COUNT
from dopenet.experiments._types import DEFAULT_SPLIT_SEED
from dopenet.experiments._types import DEFAULT_STRIDE
from dopenet.experiments._types import DEFAULT_TRAIN_RATIO
from dopenet.experiments._types import DEFAULT_VOTE_HIGH_WEIGHT
from dopenet.experiments._types import DEFAULT_VOTE_LOW_WEIGHT
from dopenet.experiments._types import DEFAULT_VOTE_THRESHOLD
from dopenet.experiments._types import ExperimentConfig
from dopenet.experiments._types import ExperimentResult
from dopenet.experiments._types import MODEL_SELECTION_CHOICES
from dopenet.experiments._types import REWARD_ABLATION_MODE_CHOICES
from dopenet.experiments._types import TRACE_ABLATION_MODE_CHOICES
from dopenet.experiments._types import TRANSPORT_CHOICES
from dopenet.transport.nats import IterationCompletion, NatsTransport


_ACTIVE_EXPERIMENT_CONFIG = ExperimentConfig()


def main(
    *,
    experiment_config: ExperimentConfig | None = None,
    data_dir: Path | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    epochs: int = DEFAULT_EPOCHS,
    output_json: Path | None = None,
    transport: str = "in-memory",
    config_path: Path | None = None,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = DEFAULT_STRIDE,
    shard_count: int = DEFAULT_SHARD_COUNT,
    hidden_threshold: float = DEFAULT_HIDDEN_THRESHOLD,
    vote_threshold: float = DEFAULT_VOTE_THRESHOLD,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    confidence_reward_mode: str = "none",
    confidence_strength: float = 0.0,
    confidence_support_bias: float = 2.0,
    model_selection: str = "best",
    patience: int | None = None,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    seed: int = DEFAULT_SPLIT_SEED,
    max_train_samples: int | None = DEFAULT_MAX_TRAIN_SAMPLES,
    max_eval_samples: int | None = DEFAULT_MAX_EVAL_SAMPLES,
    class_ids: tuple[int, ...] | None = None,
    reward_ablation_mode: str = "none",
    trace_ablation_mode: str = "none",
) -> None:
    config = experiment_config or ExperimentConfig(
        transport=transport,
        max_iterations=max_iterations,
        epochs=epochs,
        output_json=output_json,
        data_dir=data_dir,
        config_path=config_path,
        patch_size=patch_size,
        stride=stride,
        shard_count=shard_count,
        hidden_threshold=hidden_threshold,
        vote_threshold=vote_threshold,
        learning_rate=learning_rate,
        min_weight=min_weight,
        max_weight=max_weight,
        confidence_reward_mode=confidence_reward_mode,
        confidence_strength=confidence_strength,
        confidence_support_bias=confidence_support_bias,
        model_selection=model_selection,
        patience=patience,
        train_ratio=train_ratio,
        seed=seed,
        max_train_samples=max_train_samples,
        max_eval_samples=max_eval_samples,
        class_ids=class_ids,
        reward_ablation_mode=reward_ablation_mode,
        trace_ablation_mode=trace_ablation_mode,
    )
    result = run_experiment(config)
    _print_experiment_result(result)
    if config.output_json is not None:
        _write_result_export_json(result, config.output_json)


def run_experiment(experiment_config: ExperimentConfig) -> ExperimentResult:
    config = experiment_config

    global _ACTIVE_EXPERIMENT_CONFIG
    previous_config = _ACTIVE_EXPERIMENT_CONFIG
    _ACTIVE_EXPERIMENT_CONFIG = config
    try:
        training_samples, evaluation_samples, dataset_summary = build_dataset_split(
            config
        )
        samples = tuple((*training_samples, *evaluation_samples))
        runtime_class_ids = _resolve_runtime_class_ids(samples, config)
        if config.transport == "nats":
            metrics, evaluation_metrics, weight_min, weight_max = _run_nats_experiment(
                experiment_config=config,
                samples=training_samples,
                evaluation_samples=evaluation_samples,
                class_ids=runtime_class_ids,
            )
        else:
            brainstem, vote_neurons = _build_runtime(
                experiment_config=config,
                class_ids=runtime_class_ids,
            )
            metrics = train(
                brainstem=brainstem,
                samples=training_samples,
                max_iterations=config.max_iterations,
                epochs=config.epochs,
                seed=config.seed,
                evaluation_samples=evaluation_samples,
                model_selection=config.model_selection,
                patience=config.patience,
                reward_ablation_mode=config.reward_ablation_mode,
            )
            evaluation_metrics = evaluate(
                brainstem=brainstem,
                samples=evaluation_samples,
            )
            weight_min, weight_max = _vote_weight_stats(vote_neurons)
    finally:
        _ACTIVE_EXPERIMENT_CONFIG = previous_config

    return ExperimentResult(
        experiment_config=config,
        dataset_summary=dataset_summary,
        metrics=metrics,
        evaluation_metrics=evaluation_metrics,
        vote_weight_min=weight_min,
        vote_weight_max=weight_max,
    )


def build_dataset_split(
    experiment_config: ExperimentConfig,
) -> tuple[
    tuple[BinaryFashionMnistSample, ...],
    tuple[BinaryFashionMnistSample, ...],
    DatasetSummary,
]:
    global _ACTIVE_EXPERIMENT_CONFIG
    previous_config = _ACTIVE_EXPERIMENT_CONFIG
    _ACTIVE_EXPERIMENT_CONFIG = experiment_config
    try:
        return _build_dataset_split(
            experiment_config,
            build_samples=_build_samples,
        )
    finally:
        _ACTIVE_EXPERIMENT_CONFIG = previous_config


def _build_samples(*, data_dir: Path | None = None) -> tuple[BinaryFashionMnistSample, ...]:
    experiment_config = _ACTIVE_EXPERIMENT_CONFIG
    image_bytes, label_bytes = download_fashion_mnist(_resolve_data_dir(data_dir))
    if experiment_config.class_ids is None:
        return load_binary_fashion_mnist(
            image_bytes=image_bytes,
            label_bytes=label_bytes,
            negative_label=DEFAULT_DATASET_CLASS_IDS[0],
            positive_label=DEFAULT_DATASET_CLASS_IDS[1],
            threshold=experiment_config.activation_threshold,
        )
    return _load_selected_fashion_mnist(
        image_bytes=image_bytes,
        label_bytes=label_bytes,
        class_ids=experiment_config.class_ids,
        threshold=experiment_config.activation_threshold,
    )
def _run_nats_experiment(
    *,
    experiment_config: ExperimentConfig,
    samples: tuple[BinaryFashionMnistSample, ...],
    evaluation_samples: tuple[BinaryFashionMnistSample, ...],
    class_ids: tuple[int | str, ...],
) -> tuple[dict[str, object], dict[str, object], float, float]:
    resolved_config = experiment_config.config_path or (Path.cwd() / "config" / "nats.yaml")
    config = _load_config(resolved_config)
    nats_process: subprocess.Popen[str] | None = None
    worker_processes: list[subprocess.Popen[str]] = []
    created_transport: NatsTransport | None = None

    try:
        nats_url = os.environ.get("DOPENET_NATS_URL")
        if nats_url is None:
            nats_url, nats_process = _start_nats_server()

        runtime_config_path = _write_runtime_config(
            nats_url=nats_url,
            vote_subject=config.get("vote_subject", "brainstem"),
            poll_interval_ms=config.get("poll_interval_ms", "50"),
        )
        created_transport = NatsTransport(
            nats_url=nats_url,
            vote_subject=config.get("vote_subject", "brainstem"),
        )
        worker_processes = _start_worker_processes(
            runtime_config_path,
            experiment_config=experiment_config,
            class_ids=class_ids,
        )
        _wait_for_nats_workers_ready(
            transport=created_transport,
            worker_ids=_build_worker_ids(experiment_config.shard_count),
        )
        brainstem, vote_neurons = _build_nats_brainstem(
            created_transport,
            experiment_config=experiment_config,
            class_ids=class_ids,
        )
        metrics, best_snapshots_by_worker = _train_with_nats(
            brainstem=brainstem,
            transport=created_transport,
            samples=samples,
            evaluation_samples=evaluation_samples,
            experiment_config=experiment_config,
            class_ids=class_ids,
            epochs=experiment_config.epochs,
            seed=experiment_config.seed,
            max_iterations=experiment_config.max_iterations,
        )
        del vote_neurons

        if metrics["selected_model"] == "best" and best_snapshots_by_worker is not None:
            trained_brainstem, trained_vote_neurons = _build_runtime_from_snapshots(
                experiment_config=experiment_config,
                class_ids=class_ids,
                snapshots_by_worker=best_snapshots_by_worker,
            )
            _reset_runtime_state(trained_brainstem)
        else:
            trained_brainstem, trained_vote_neurons = _rebuild_trained_nats_runtime(
                transport=created_transport,
                worker_ids=tuple(brainstem.workers),
                experiment_config=experiment_config,
                class_ids=class_ids,
            )
        evaluation_metrics = evaluate(
            brainstem=trained_brainstem,
            samples=evaluation_samples,
        )
        weight_min, weight_max = _vote_weight_stats(trained_vote_neurons)
        return metrics, evaluation_metrics, weight_min, weight_max
    finally:
        if created_transport is not None:
            created_transport.close()
        for process in worker_processes:
            process.terminate()
            process.wait(timeout=5)
        if nats_process is not None:
            nats_process.terminate()
            nats_process.wait(timeout=5)


def _train_with_nats(
    *,
    brainstem: Brainstem,
    transport: NatsTransport,
    samples: tuple[BinaryFashionMnistSample, ...],
    evaluation_samples: tuple[BinaryFashionMnistSample, ...],
    experiment_config: ExperimentConfig,
    class_ids: tuple[int | str, ...],
    epochs: int,
    seed: int,
    max_iterations: int,
) -> tuple[dict[str, object], dict[str, dict[str, object]] | None]:
    correct_predictions = 0
    predictions: list[tuple[str, int | str | None, int]] = []
    running_accuracy: list[float] = []
    epoch_metrics: list[dict[str, object]] = []
    processed_samples = 0
    total_spikes = 0
    total_reward_events = 0
    best_epoch_index: int | None = None
    best_evaluation_accuracy: float | None = None
    best_snapshots_by_worker: dict[str, dict[str, object]] | None = None
    epochs_without_improvement = 0
    stopped_early = False
    stop_reason: str | None = None

    for epoch_index in range(epochs):
        epoch_samples = _prepare_nats_epoch_samples(
            samples,
            max_iterations=max_iterations,
            seed=seed,
            epoch_index=epoch_index,
        )
        epoch_correct_predictions = 0
        epoch_spikes = 0
        epoch_reward_events = 0

        for sample_index, sample in enumerate(epoch_samples):
            iteration_id = _build_nats_training_iteration_id(
                epoch_index=epoch_index,
                sample_index=sample_index,
                epochs=epochs,
            )
            brainstem.inject_stimulus(
                load_binary_stimulus(
                    iteration_id=iteration_id,
                    sample=sample,
                )
            )
            _, spike_count, _ = _wait_for_nats_iteration_completion(
                brainstem=brainstem,
                transport=transport,
                iteration_id=iteration_id,
            )
            total_spikes += spike_count
            epoch_spikes += spike_count

            reward = brainstem.compute_reward(iteration_id)
            reward = apply_reward_ablation(
                reward,
                ablation_mode=experiment_config.reward_ablation_mode,
                seed=seed,
                iteration_id=iteration_id,
            )
            brainstem.broadcast_reward(reward)
            _, _, reward_event_count = _wait_for_nats_iteration_completion(
                brainstem=brainstem,
                transport=transport,
                iteration_id=iteration_id,
            )
            total_reward_events += reward_event_count
            epoch_reward_events += reward_event_count

            predicted_class = _get_predicted_class(
                brainstem.votes_by_iteration.get(iteration_id, [])
            )
            if predicted_class == sample.label:
                correct_predictions += 1
                epoch_correct_predictions += 1
            predictions.append((iteration_id, predicted_class, sample.label))
            processed_samples += 1
            running_accuracy.append(correct_predictions / processed_samples)
            brainstem.stimuli_by_iteration.pop(iteration_id, None)
            brainstem.votes_by_iteration.pop(iteration_id, None)

        epoch_total_samples = len(epoch_samples)
        epoch_metric = {
            "epoch_index": epoch_index,
            "total_samples": epoch_total_samples,
            "correct_predictions": epoch_correct_predictions,
            "training_accuracy": (
                epoch_correct_predictions / epoch_total_samples
                if epoch_total_samples
                else 0.0
            ),
            "total_spikes": epoch_spikes,
            "total_reward_events": epoch_reward_events,
        }
        epoch_evaluation_metrics, epoch_snapshots_by_worker = _evaluate_nats_epoch_state(
            transport=transport,
            brainstem=brainstem,
            experiment_config=experiment_config,
            class_ids=class_ids,
            evaluation_samples=evaluation_samples,
        )
        evaluation_accuracy = float(epoch_evaluation_metrics["accuracy"])
        epoch_metric["evaluation_accuracy"] = evaluation_accuracy
        epoch_metric["evaluation_per_class_accuracy"] = epoch_evaluation_metrics[
            "per_class_accuracy"
        ]
        improved = (
            best_evaluation_accuracy is None
            or evaluation_accuracy > best_evaluation_accuracy
        )
        if improved:
            best_epoch_index = epoch_index
            best_evaluation_accuracy = evaluation_accuracy
            best_snapshots_by_worker = epoch_snapshots_by_worker
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        epoch_metrics.append(epoch_metric)
        if (
            experiment_config.patience is not None
            and epochs_without_improvement >= experiment_config.patience
        ):
            stopped_early = True
            stop_reason = (
                "no evaluation improvement for "
                f"{experiment_config.patience} consecutive epochs"
            )
            break

    effective_model_selection = (
        experiment_config.model_selection
        if best_snapshots_by_worker is not None
        else "final"
    )
    selected_epoch_index = epoch_metrics[-1]["epoch_index"] if epoch_metrics else None
    selected_evaluation_accuracy = (
        epoch_metrics[-1].get("evaluation_accuracy")
        if epoch_metrics
        else None
    )
    if effective_model_selection == "best":
        selected_epoch_index = best_epoch_index
        selected_evaluation_accuracy = best_evaluation_accuracy

    return {
        "correct_predictions": correct_predictions,
        "total_samples": processed_samples,
        "training_accuracy": (
            correct_predictions / processed_samples
            if processed_samples
            else 0.0
        ),
        "total_spikes": total_spikes,
        "total_reward_events": total_reward_events,
        "running_accuracy": running_accuracy,
        "epoch_metrics": epoch_metrics,
        "epochs": len(epoch_metrics),
        "final_training_accuracy": (
            epoch_metrics[-1]["training_accuracy"]
            if epoch_metrics
            else 0.0
        ),
        "best_epoch_index": best_epoch_index,
        "best_evaluation_accuracy": best_evaluation_accuracy,
        "selected_model": effective_model_selection,
        "selected_epoch_index": selected_epoch_index,
        "selected_evaluation_accuracy": selected_evaluation_accuracy,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "predictions": predictions,
    }, best_snapshots_by_worker


def _evaluate_nats_epoch_state(
    *,
    transport: NatsTransport,
    brainstem: Brainstem,
    experiment_config: ExperimentConfig,
    class_ids: tuple[int | str, ...],
    evaluation_samples: tuple[BinaryFashionMnistSample, ...],
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    snapshots_by_worker = _request_worker_snapshots(
        transport=transport,
        worker_ids=tuple(brainstem.workers),
    )
    epoch_brainstem, _ = _build_runtime_from_snapshots(
        experiment_config=experiment_config,
        class_ids=class_ids,
        snapshots_by_worker=snapshots_by_worker,
    )
    _reset_runtime_state(epoch_brainstem)
    return evaluate(
        brainstem=epoch_brainstem,
        samples=evaluation_samples,
    ), snapshots_by_worker


def _rebuild_trained_nats_runtime(
    *,
    transport: NatsTransport,
    worker_ids: tuple[str, ...],
    experiment_config: ExperimentConfig,
    class_ids: tuple[int | str, ...],
) -> tuple[Brainstem, tuple[Neuron, ...]]:
    trained_snapshots = _request_worker_snapshots(
        transport=transport,
        worker_ids=worker_ids,
    )
    trained_brainstem, trained_vote_neurons = _build_runtime_from_snapshots(
        experiment_config=experiment_config,
        class_ids=class_ids,
        snapshots_by_worker=trained_snapshots,
    )
    _reset_runtime_state(trained_brainstem)
    return trained_brainstem, trained_vote_neurons


def _prepare_nats_epoch_samples(
    samples: tuple[BinaryFashionMnistSample, ...],
    *,
    max_iterations: int,
    seed: int,
    epoch_index: int,
) -> tuple[BinaryFashionMnistSample, ...]:
    epoch_samples = list(samples)
    random.Random(seed + epoch_index).shuffle(epoch_samples)
    return tuple(epoch_samples[:max_iterations])


def _build_nats_training_iteration_id(
    *,
    epoch_index: int,
    sample_index: int,
    epochs: int,
) -> str:
    if epochs == 1:
        return f"iter-{sample_index}"
    return f"iter-{epoch_index}-{sample_index}"


def load_binary_stimulus(
    *,
    iteration_id: str,
    sample: BinaryFashionMnistSample,
):
    from dopenet.domain.events import StimulusEvent

    return StimulusEvent(
        iteration_id=iteration_id,
        sample_id=sample.sample_id,
        label=sample.label,
        activations=sample.activations,
    )


def _wait_for_nats_iteration_completion(
    *,
    brainstem: Brainstem,
    transport: NatsTransport,
    iteration_id: str,
) -> tuple[tuple[IterationCompletion, ...], int, int]:
    worker_ids = tuple(sorted(brainstem.workers))
    max_rounds = max(
        2,
        sum(len(worker.neurons) for worker in brainstem.workers.values()) + 1,
    )
    total_spike_count = 0
    total_reward_count = 0

    for _ in range(max_rounds):
        round_completions = [
            transport.request_iteration_completion(
                worker_id=worker_id,
                iteration_id=iteration_id,
                timeout_seconds=5.0,
            )
            for worker_id in worker_ids
        ]
        round_vote_count = sum(
            completion.emitted_vote_count
            for completion in round_completions
        )
        if round_vote_count > 0:
            _collect_expected_votes(
                brainstem=brainstem,
                transport=transport,
                expected_vote_count=round_vote_count,
            )
        else:
            _collect_available_votes(brainstem=brainstem, transport=transport)

        round_spike_count = sum(
            completion.processed_spike_count
            for completion in round_completions
        )
        round_reward_count = sum(
            completion.processed_reward_count
            for completion in round_completions
        )
        total_spike_count += round_spike_count
        total_reward_count += round_reward_count

        if round_spike_count == 0 and round_reward_count == 0:
            _collect_available_votes(brainstem=brainstem, transport=transport)
            return tuple(round_completions), total_spike_count, total_reward_count

    raise RuntimeError(f"NATS iteration {iteration_id} did not reach a quiet state")


def _wait_for_nats_workers_ready(
    *,
    transport: NatsTransport,
    worker_ids: tuple[str, ...],
    timeout_seconds: float = 5.0,
) -> tuple[str, ...]:
    return transport.wait_for_ready_workers(
        expected_worker_ids=worker_ids,
        timeout_seconds=timeout_seconds,
    )


def _collect_expected_votes(
    *,
    brainstem: Brainstem,
    transport: NatsTransport,
    expected_vote_count: int,
) -> None:
    for vote in transport.wait_for_votes(expected_vote_count, timeout_seconds=5.0):
        brainstem.collect_vote(vote)


def _collect_available_votes(*, brainstem: Brainstem, transport: NatsTransport) -> None:
    for vote in transport.poll_votes():
        brainstem.collect_vote(vote)


def _get_predicted_class(votes: list[object]) -> int | str | None:
    if not votes:
        return None

    vote_totals_by_class: dict[int | str, float] = {}
    for vote in votes:
        vote_totals_by_class[vote.class_id] = (
            vote_totals_by_class.get(vote.class_id, 0.0) + vote.value
        )
    return max(vote_totals_by_class.items(), key=lambda item: item[1])[0]


def _start_worker_processes(
    config_path: Path,
    *,
    experiment_config: ExperimentConfig,
    class_ids: tuple[int | str, ...],
) -> list[subprocess.Popen[str]]:
    env = os.environ.copy()
    env.update(_build_worker_environment(experiment_config, class_ids))
    worker_ids = _build_worker_ids(experiment_config.shard_count)
    return [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dopenet.app.worker_process",
                "--worker-id",
                worker_id,
                "--config",
                str(config_path),
            ],
            env=env,
        )
        for worker_id in worker_ids
    ]


def _start_nats_server() -> tuple[str, subprocess.Popen[str]]:
    port = _find_free_port()
    url = f"nats://127.0.0.1:{port}"
    process = subprocess.Popen(
        ["nats-server", "-a", "127.0.0.1", "-p", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    time.sleep(0.5)
    if process.poll() is not None:
        raise RuntimeError("Unable to start nats-server")
    return url, process


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(description="Train DopaNet on Fashion-MNIST")
    parser.add_argument("--transport", choices=TRANSPORT_CHOICES, default="in-memory")
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--shard-count", type=int, default=DEFAULT_SHARD_COUNT)
    parser.add_argument("--hidden-threshold", type=float, default=DEFAULT_HIDDEN_THRESHOLD)
    parser.add_argument("--vote-threshold", type=float, default=DEFAULT_VOTE_THRESHOLD)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--min-weight", type=float, default=DEFAULT_MIN_WEIGHT)
    parser.add_argument("--max-weight", type=float, default=DEFAULT_MAX_WEIGHT)
    parser.add_argument(
        "--confidence-reward-mode",
        choices=CONFIDENCE_REWARD_MODE_CHOICES,
        default="none",
    )
    parser.add_argument("--confidence-strength", type=float, default=0.0)
    parser.add_argument("--confidence-support-bias", type=float, default=2.0)
    parser.add_argument(
        "--model-selection",
        choices=MODEL_SELECTION_CHOICES,
        default="best",
    )
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--max-train-samples", type=int, default=DEFAULT_MAX_TRAIN_SAMPLES)
    parser.add_argument("--max-eval-samples", type=int, default=DEFAULT_MAX_EVAL_SAMPLES)
    parser.add_argument("--class-ids", default=None)
    parser.add_argument(
        "--reward-ablation-mode",
        choices=REWARD_ABLATION_MODE_CHOICES,
        default="none",
    )
    parser.add_argument(
        "--trace-ablation-mode",
        choices=TRACE_ABLATION_MODE_CHOICES,
        default="none",
    )
    args = parser.parse_args()

    parsed_class_ids: tuple[int, ...] | None = None
    if args.class_ids is not None:
        try:
            parsed_class_ids = _parse_class_ids_argument(args.class_ids)
        except ValueError as error:
            parser.error(str(error))

    try:
        return ExperimentConfig(
            transport=args.transport,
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
            confidence_reward_mode=args.confidence_reward_mode,
            confidence_strength=args.confidence_strength,
            confidence_support_bias=args.confidence_support_bias,
            model_selection=args.model_selection,
            patience=args.patience,
            train_ratio=args.train_ratio,
            seed=args.seed,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
            class_ids=parsed_class_ids,
            reward_ablation_mode=args.reward_ablation_mode,
            trace_ablation_mode=args.trace_ablation_mode,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main(experiment_config=_parse_args())
