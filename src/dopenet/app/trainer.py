import hashlib
import random
from collections.abc import Sequence
from typing import TypeAlias

from dopenet.app.brainstem import Brainstem
from dopenet.app.worker import RoutedReward, RoutedSpike
from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import RewardEvent, StimulusEvent, VoteEvent

ClassId: TypeAlias = int | str
PredictedClassId: TypeAlias = ClassId | None
Prediction: TypeAlias = tuple[str, PredictedClassId, ClassId]
TrainingMetrics: TypeAlias = dict[str, object]
EvaluationMetrics: TypeAlias = dict[str, object]


def train(
    brainstem: Brainstem,
    samples: Sequence[BinaryFashionMnistSample],
    max_iterations: int | None = None,
    *,
    epochs: int = 1,
    seed: int = 0,
    evaluation_samples: Sequence[BinaryFashionMnistSample] | None = None,
    model_selection: str = "best",
    patience: int | None = None,
    reward_ablation_mode: str = "none",
) -> TrainingMetrics:
    predictions: list[Prediction] = []
    running_accuracy: list[float] = []
    epoch_metrics: list[dict[str, object]] = []
    correct_predictions = 0
    processed_samples = 0
    total_spikes = 0
    total_reward_events = 0
    best_epoch_index: int | None = None
    best_evaluation_accuracy: float | None = None
    best_snapshot: dict[str, dict[str, dict[str, object]]] | None = None
    epochs_without_improvement = 0
    stopped_early = False
    stop_reason: str | None = None

    if epochs <= 0:
        raise ValueError("epochs must be greater than 0")
    if model_selection not in {"final", "best"}:
        raise ValueError("model_selection must be 'final' or 'best'")
    if patience is not None and patience <= 0:
        raise ValueError("patience must be greater than 0")

    for epoch_index in range(epochs):
        epoch_samples = _prepare_epoch_samples(
            samples,
            max_iterations=max_iterations,
            seed=seed,
            epoch_index=epoch_index,
        )
        epoch_correct_predictions = 0
        epoch_spikes = 0
        epoch_reward_events = 0

        for sample_index, sample in enumerate(epoch_samples):
            iteration_id = _build_training_iteration_id(
                epoch_index=epoch_index,
                sample_index=sample_index,
                epochs=epochs,
            )
            brainstem.inject_stimulus(
                StimulusEvent(
                    iteration_id=iteration_id,
                    sample_id=sample.sample_id,
                    label=sample.label,
                    activations=sample.activations,
                )
            )
            spike_count = _drain_until_quiet(brainstem)
            total_spikes += spike_count
            epoch_spikes += spike_count

            reward = brainstem.compute_reward(iteration_id)
            reward = apply_reward_ablation(
                reward,
                ablation_mode=reward_ablation_mode,
                seed=seed,
                iteration_id=iteration_id,
            )
            brainstem.broadcast_reward(reward)
            reward_event_count = _count_pending_messages(brainstem, RoutedReward)
            total_reward_events += reward_event_count
            epoch_reward_events += reward_event_count
            for worker in brainstem.workers.values():
                worker.drain_inbound()

            predicted_class = _get_predicted_class(brainstem.votes_by_iteration.get(iteration_id, []))
            if predicted_class == sample.label:
                correct_predictions += 1
                epoch_correct_predictions += 1

            predictions.append((iteration_id, predicted_class, sample.label))
            processed_samples += 1
            running_accuracy.append(correct_predictions / processed_samples)

            _reset_transient_state(brainstem)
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
        if evaluation_samples is not None:
            evaluation_metrics = evaluate(
                brainstem=brainstem,
                samples=evaluation_samples,
            )
            evaluation_accuracy = float(evaluation_metrics["accuracy"])
            epoch_metric["evaluation_accuracy"] = evaluation_accuracy
            epoch_metric["evaluation_per_class_accuracy"] = evaluation_metrics[
                "per_class_accuracy"
            ]
            improved = (
                best_evaluation_accuracy is None
                or evaluation_accuracy > best_evaluation_accuracy
            )
            if improved:
                best_epoch_index = epoch_index
                best_evaluation_accuracy = evaluation_accuracy
                best_snapshot = _snapshot_brainstem_state(brainstem)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        epoch_metrics.append(epoch_metric)
        if (
            evaluation_samples is not None
            and patience is not None
            and epochs_without_improvement >= patience
        ):
            stopped_early = True
            stop_reason = (
                f"no evaluation improvement for {patience} consecutive epochs"
            )
            break

    effective_model_selection = (
        model_selection
        if evaluation_samples is not None and best_snapshot is not None
        else "final"
    )
    selected_epoch_index = epoch_metrics[-1]["epoch_index"] if epoch_metrics else None
    selected_evaluation_accuracy = (
        epoch_metrics[-1].get("evaluation_accuracy")
        if epoch_metrics
        else None
    )
    if effective_model_selection == "best" and best_snapshot is not None:
        _restore_brainstem_state(brainstem, best_snapshot)
        selected_epoch_index = best_epoch_index
        selected_evaluation_accuracy = best_evaluation_accuracy

    return {
        "total_samples": processed_samples,
        "correct_predictions": correct_predictions,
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
    }


def evaluate(
    brainstem: Brainstem,
    samples: Sequence[BinaryFashionMnistSample],
) -> EvaluationMetrics:
    correct_predictions = 0
    predictions: list[Prediction] = []
    known_classes = _get_known_classes(brainstem, samples)
    per_class_counts = {
        class_id: {"total": 0, "correct": 0}
        for class_id in known_classes
    }
    confusion_matrix = {
        actual_class: {
            predicted_class: 0
            for predicted_class in (*known_classes, None)
        }
        for actual_class in known_classes
    }

    saved_rates = {
        neuron_id: neuron.learning_rate
        for worker in brainstem.workers.values()
        for neuron_id, neuron in worker.neurons.items()
    }
    try:
        for worker in brainstem.workers.values():
            for neuron in worker.neurons.values():
                neuron.learning_rate = 0.0

        for sample_index, sample in enumerate(samples):
            iteration_id = f"eval-{sample_index}"
            brainstem.inject_stimulus(
                StimulusEvent(
                    iteration_id=iteration_id,
                    sample_id=sample.sample_id,
                    label=sample.label,
                    activations=sample.activations,
                )
            )
            _drain_until_quiet(brainstem)

            predicted_class = _get_predicted_class(
                brainstem.votes_by_iteration.get(iteration_id, [])
            )
            if predicted_class == sample.label:
                correct_predictions += 1

            class_counts = per_class_counts[sample.label]
            class_counts["total"] += 1
            if predicted_class == sample.label:
                class_counts["correct"] += 1
            confusion_matrix[sample.label][predicted_class] += 1

            predictions.append((iteration_id, predicted_class, sample.label))
            _reset_transient_state(brainstem)
            brainstem.stimuli_by_iteration.pop(iteration_id, None)
            brainstem.votes_by_iteration.pop(iteration_id, None)
    finally:
        for worker in brainstem.workers.values():
            for neuron_id, neuron in worker.neurons.items():
                neuron.learning_rate = saved_rates[neuron_id]

    total_samples = len(samples)
    accuracy = correct_predictions / total_samples if total_samples else 0.0
    per_class_accuracy = {
        class_id: (
            counts["correct"] / counts["total"]
            if counts["total"] > 0
            else None
        )
        for class_id, counts in per_class_counts.items()
    }
    return {
        "accuracy": accuracy,
        "per_class_counts": per_class_counts,
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": confusion_matrix,
        "predictions": predictions,
    }


def _drain_until_quiet(brainstem: Brainstem) -> int:
    max_passes = max(
        1,
        sum(len(worker.neurons) for worker in brainstem.workers.values()) + 1,
    )
    total_spikes = 0
    for _ in range(max_passes):
        pending_spikes = _count_pending_messages(brainstem, RoutedSpike)
        if pending_spikes == 0:
            return total_spikes

        total_spikes += pending_spikes
        for worker in brainstem.workers.values():
            worker.drain_inbound()
        pending_after = _count_pending_messages(brainstem, RoutedSpike)
        if pending_after == 0:
            return total_spikes

    raise RuntimeError("training iteration did not reach a quiet state")


def _count_pending_messages(brainstem: Brainstem, message_type: type[object]) -> int:
    total = 0
    seen_transports: set[int] = set()
    for worker in brainstem.workers.values():
        transport = worker.transport
        transport_id = id(transport)
        if transport_id in seen_transports:
            continue
        seen_transports.add(transport_id)

        queues_by_worker = getattr(transport, "queues_by_worker", None)
        if isinstance(queues_by_worker, dict):
            total += sum(
                1
                for queue in queues_by_worker.values()
                for message in queue
                if isinstance(message, message_type)
            )
    return total


def _prepare_epoch_samples(
    samples: Sequence[BinaryFashionMnistSample],
    *,
    max_iterations: int | None,
    seed: int,
    epoch_index: int,
) -> tuple[BinaryFashionMnistSample, ...]:
    epoch_samples = list(samples)
    random.Random(seed + epoch_index).shuffle(epoch_samples)
    if max_iterations is not None:
        return tuple(epoch_samples[:max_iterations])
    return tuple(epoch_samples)


def _build_training_iteration_id(
    *,
    epoch_index: int,
    sample_index: int,
    epochs: int,
) -> str:
    if epochs == 1:
        return f"iter-{sample_index}"
    return f"iter-{epoch_index}-{sample_index}"


def _get_predicted_class(votes: list[VoteEvent]) -> int | str | None:
    if not votes:
        return None

    totals_by_class: dict[int | str, float] = {}
    for vote in votes:
        totals_by_class[vote.class_id] = totals_by_class.get(vote.class_id, 0.0) + vote.value
    return max(totals_by_class.items(), key=lambda item: item[1])[0]


def _reset_transient_state(brainstem: Brainstem) -> None:
    for worker in brainstem.workers.values():
        for neuron in worker.neurons.values():
            neuron.membrane = 0.0
            neuron.eligibility.clear()


def _snapshot_brainstem_state(
    brainstem: Brainstem,
) -> dict[str, dict[str, dict[str, object]]]:
    return {
        worker_id: {
            neuron_id: _snapshot_neuron_state(neuron)
            for neuron_id, neuron in worker.neurons.items()
        }
        for worker_id, worker in brainstem.workers.items()
    }


def _snapshot_neuron_state(neuron) -> dict[str, object]:
    return {
        "threshold": neuron.threshold,
        "learning_rate": neuron.learning_rate,
        "membrane": neuron.membrane,
        "min_weight": neuron.min_weight,
        "max_weight": neuron.max_weight,
        "incoming_weights": dict(neuron.incoming_weights),
    }


def _restore_brainstem_state(
    brainstem: Brainstem,
    snapshot_by_worker: dict[str, dict[str, dict[str, object]]],
) -> None:
    for worker_id, neurons_by_id in snapshot_by_worker.items():
        worker = brainstem.workers[worker_id]
        for neuron_id, neuron_snapshot in neurons_by_id.items():
            neuron = worker.neurons[neuron_id]
            neuron.threshold = float(neuron_snapshot["threshold"])
            neuron.learning_rate = float(neuron_snapshot["learning_rate"])
            neuron.membrane = float(neuron_snapshot["membrane"])
            neuron.min_weight = float(neuron_snapshot["min_weight"])
            neuron.max_weight = float(neuron_snapshot["max_weight"])
            neuron.incoming_weights.clear()
            neuron.incoming_weights.update(
                {
                    str(source_id): float(weight)
                    for source_id, weight in dict(
                        neuron_snapshot["incoming_weights"]
                    ).items()
                }
            )
            neuron.eligibility.clear()


def _get_known_classes(
    brainstem: Brainstem,
    samples: Sequence[BinaryFashionMnistSample],
) -> tuple[ClassId, ...]:
    class_ids = {sample.label for sample in samples}
    for worker in brainstem.workers.values():
        for neuron in worker.neurons.values():
            if neuron.neuron_id.startswith("vote:"):
                class_ids.add(_parse_vote_class_id(neuron.neuron_id))
    return tuple(sorted(class_ids, key=str))


def _parse_vote_class_id(neuron_id: str) -> ClassId:
    # Vote neuron ids are expected to be vote:<class_id>.
    class_id = neuron_id.split(":", maxsplit=1)[1]
    if class_id.isdigit():
        return int(class_id)
    return class_id


def apply_reward_ablation(
    reward: RewardEvent,
    *,
    ablation_mode: str,
    seed: int,
    iteration_id: str,
) -> RewardEvent:
    if ablation_mode == "none" or not reward.reward:
        return reward
    digest = hashlib.sha256(f"{seed}:{iteration_id}".encode()).digest()
    sign = 1 if digest[0] < 128 else -1
    return RewardEvent(iteration_id=reward.iteration_id, reward=sign * abs(reward.reward))
