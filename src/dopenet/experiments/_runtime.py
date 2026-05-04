import os

from dopenet.app.brainstem import Brainstem
from dopenet.app.worker import WorkerRuntime
from dopenet.domain.neuron import Neuron
from dopenet.domain.plasticity import clip_weight
from dopenet.domain.routing import RemoteTarget, RoutingTable
from dopenet.domain.topology import NeuronShard, build_receptive_field_topology
from dopenet.experiments._config_io import parse_class_ids_argument
from dopenet.experiments._dataset import resolve_runtime_class_ids
from dopenet.experiments._types import DEFAULT_HIDDEN_THRESHOLD
from dopenet.experiments._types import DEFAULT_LEARNING_RATE
from dopenet.experiments._types import DEFAULT_MAX_WEIGHT
from dopenet.experiments._types import DEFAULT_MIN_WEIGHT
from dopenet.experiments._types import DEFAULT_PATCH_SIZE
from dopenet.experiments._types import DEFAULT_SHARD_COUNT
from dopenet.experiments._types import DEFAULT_STRIDE
from dopenet.experiments._types import DEFAULT_VOTE_HIGH_WEIGHT
from dopenet.experiments._types import DEFAULT_VOTE_LOW_WEIGHT
from dopenet.experiments._types import DEFAULT_VOTE_THRESHOLD
from dopenet.experiments._types import ExperimentConfig
from dopenet.experiments._types import WORKER_ENV_KEYS
from dopenet.transport.in_memory import InMemoryTransport
from dopenet.transport.nats import NatsTransport


def build_runtime(
    *,
    experiment_config: ExperimentConfig | None = None,
    class_ids: tuple[int | str, ...] = (0, 1),
    hidden_threshold: float = DEFAULT_HIDDEN_THRESHOLD,
    vote_threshold: float = DEFAULT_VOTE_THRESHOLD,
    vote_high_weight: float = DEFAULT_VOTE_HIGH_WEIGHT,
    vote_low_weight: float = DEFAULT_VOTE_LOW_WEIGHT,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = DEFAULT_STRIDE,
    shard_count: int = DEFAULT_SHARD_COUNT,
) -> tuple[Brainstem, tuple[Neuron, ...]]:
    worker_neurons, worker_routing, vote_neurons = build_worker_layout(
        experiment_config=experiment_config,
        class_ids=class_ids,
        hidden_threshold=hidden_threshold,
        vote_threshold=vote_threshold,
        vote_high_weight=vote_high_weight,
        vote_low_weight=vote_low_weight,
        learning_rate=learning_rate,
        min_weight=min_weight,
        max_weight=max_weight,
        patch_size=patch_size,
        stride=stride,
        shard_count=shard_count,
    )
    transport = InMemoryTransport()
    brainstem = Brainstem(
        workers={
            worker_id: WorkerRuntime(
                worker_id=worker_id,
                neurons=worker_neurons[worker_id],
                routing=worker_routing[worker_id],
                transport=transport,
            )
            for worker_id in worker_neurons
        },
        confidence_reward_mode=(
            experiment_config.confidence_reward_mode
            if experiment_config is not None
            else "none"
        ),
        confidence_strength=(
            experiment_config.confidence_strength
            if experiment_config is not None
            else 0.0
        ),
        confidence_support_bias=(
            experiment_config.confidence_support_bias
            if experiment_config is not None
            else 2.0
        ),
    )
    return brainstem, vote_neurons


def build_worker_runtime(
    worker_id: str,
    transport: object,
    *,
    class_ids: tuple[int | str, ...] | None = None,
    experiment_config: ExperimentConfig | None = None,
) -> WorkerRuntime:
    resolved_config = experiment_config or load_worker_experiment_config_from_environment()
    resolved_class_ids = class_ids or resolve_runtime_class_ids((), resolved_config)
    worker_neurons, worker_routing, _ = build_worker_layout(
        experiment_config=resolved_config,
        class_ids=resolved_class_ids,
    )
    if worker_id not in worker_neurons:
        raise ValueError(f"worker_id must be one of {tuple(worker_neurons)}")
    return WorkerRuntime(
        worker_id=worker_id,
        neurons=worker_neurons[worker_id],
        routing=worker_routing[worker_id],
        transport=transport,
    )


def build_worker_layout(
    *,
    experiment_config: ExperimentConfig | None = None,
    class_ids: tuple[int | str, ...] = (0, 1),
    hidden_threshold: float = DEFAULT_HIDDEN_THRESHOLD,
    vote_threshold: float = DEFAULT_VOTE_THRESHOLD,
    vote_high_weight: float = DEFAULT_VOTE_HIGH_WEIGHT,
    vote_low_weight: float = DEFAULT_VOTE_LOW_WEIGHT,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = DEFAULT_STRIDE,
    shard_count: int = DEFAULT_SHARD_COUNT,
) -> tuple[
    dict[str, dict[str, Neuron]],
    dict[str, RoutingTable],
    tuple[Neuron, ...],
]:
    trace_ablation_mode = "none"
    if experiment_config is not None:
        hidden_threshold = experiment_config.hidden_threshold
        vote_threshold = experiment_config.vote_threshold
        vote_high_weight = experiment_config.vote_high_weight
        vote_low_weight = experiment_config.vote_low_weight
        learning_rate = experiment_config.learning_rate
        min_weight = experiment_config.min_weight
        max_weight = experiment_config.max_weight
        patch_size = experiment_config.patch_size
        stride = experiment_config.stride
        shard_count = experiment_config.shard_count
        trace_ablation_mode = experiment_config.trace_ablation_mode

    shards = build_receptive_field_topology(
        patch_size=patch_size,
        stride=stride,
        shard_count=shard_count,
        threshold=hidden_threshold,
        learning_rate=learning_rate,
    )
    worker_ids = build_worker_ids(len(shards))
    vote_worker_id = worker_ids[-1]

    for shard in shards:
        apply_weight_bounds_to_neurons(
            shard.neurons,
            min_weight=min_weight,
            max_weight=max_weight,
        )
        if trace_ablation_mode != "none":
            for neuron in shard.neurons.values():
                neuron.trace_ablation_mode = trace_ablation_mode

    feature_neuron_ids = ordered_feature_neuron_ids(shards)
    vote_neurons = tuple(
        Neuron(
            neuron_id=f"vote:{class_id}",
            threshold=vote_threshold,
            learning_rate=learning_rate,
            min_weight=min_weight,
            max_weight=max_weight,
            trace_ablation_mode=trace_ablation_mode,
            incoming_weights=build_vote_weights(
                feature_neuron_ids=feature_neuron_ids,
                vote_class_index=class_index,
                class_count=len(class_ids),
                high_weight=vote_high_weight,
                low_weight=vote_low_weight,
            ),
        )
        for class_index, class_id in enumerate(class_ids)
    )

    worker_neurons = {
        worker_id: dict(shard.neurons)
        for worker_id, shard in zip(worker_ids, shards, strict=True)
    }
    for vote_neuron in vote_neurons:
        worker_neurons[vote_worker_id][vote_neuron.neuron_id] = vote_neuron

    vote_neuron_ids = tuple(vote_neuron.neuron_id for vote_neuron in vote_neurons)
    worker_routing = {
        worker_id: build_worker_routing(
            worker_id=worker_id,
            local_shard=shard,
            vote_worker_id=vote_worker_id,
            vote_neuron_ids=vote_neuron_ids,
        )
        for worker_id, shard in zip(worker_ids, shards, strict=True)
    }
    return worker_neurons, worker_routing, vote_neurons


def build_worker_ids(shard_count: int) -> tuple[str, ...]:
    if shard_count <= 0:
        raise ValueError("shard_count must be greater than 0")

    worker_ids: list[str] = []
    if shard_count >= 1:
        worker_ids.append("worker-a")
    if shard_count >= 2:
        worker_ids.append("worker-b")
    for worker_index in range(2, shard_count):
        worker_ids.append(f"worker-{worker_index}")
    return tuple(worker_ids)


def nats_worker_ids(shard_count: int = DEFAULT_SHARD_COUNT) -> tuple[str, ...]:
    return build_worker_ids(shard_count)


def build_worker_routing(
    *,
    worker_id: str,
    local_shard: NeuronShard,
    vote_worker_id: str,
    vote_neuron_ids: tuple[str, ...],
) -> RoutingTable:
    targets_by_source: dict[str, tuple[RemoteTarget, ...]] = {}
    input_targets: dict[str, list[str]] = {}
    for neuron in local_shard.neurons.values():
        for source_id in neuron.incoming_weights:
            input_targets.setdefault(source_id, []).append(neuron.neuron_id)

    for source_id, neuron_ids in input_targets.items():
        targets_by_source[source_id] = (
            RemoteTarget(worker_id=worker_id, neuron_ids=tuple(neuron_ids)),
        )

    vote_target = RemoteTarget(worker_id=vote_worker_id, neuron_ids=vote_neuron_ids)
    for neuron_id in local_shard.neurons:
        targets_by_source[neuron_id] = (vote_target,)
    return RoutingTable(targets_by_source=targets_by_source)


def ordered_feature_neuron_ids(shards: tuple[NeuronShard, ...]) -> tuple[str, ...]:
    return tuple(
        sorted(
            neuron_id
            for shard in shards
            for neuron_id in shard.neurons
        )
    )


def build_vote_weights(
    *,
    feature_neuron_ids: tuple[str, ...],
    vote_class_index: int,
    class_count: int,
    high_weight: float,
    low_weight: float,
) -> dict[str, float]:
    incoming_weights: dict[str, float] = {}
    for feature_index, feature_neuron_id in enumerate(feature_neuron_ids):
        preferred_class_index = feature_index % class_count
        incoming_weights[feature_neuron_id] = (
            high_weight
            if preferred_class_index == vote_class_index
            else low_weight
        )
    return incoming_weights


def vote_weight_stats(vote_neurons: tuple[Neuron, ...]) -> tuple[float, float]:
    weights = [
        weight
        for neuron in vote_neurons
        for weight in neuron.incoming_weights.values()
    ]
    return min(weights), max(weights)


def apply_weight_bounds_to_neurons(
    neurons: dict[str, Neuron],
    *,
    min_weight: float,
    max_weight: float,
) -> None:
    for neuron in neurons.values():
        neuron.min_weight = min_weight
        neuron.max_weight = max_weight
        for source_id, weight in tuple(neuron.incoming_weights.items()):
            neuron.incoming_weights[source_id] = clip_weight(
                weight,
                min_weight=min_weight,
                max_weight=max_weight,
            )


def build_nats_brainstem(
    transport: NatsTransport,
    *,
    experiment_config: ExperimentConfig,
    class_ids: tuple[int | str, ...],
) -> tuple[Brainstem, tuple[Neuron, ...]]:
    worker_neurons, worker_routing, vote_neurons = build_worker_layout(
        experiment_config=experiment_config,
        class_ids=class_ids,
    )
    brainstem = Brainstem(
        workers={
            worker_id: WorkerRuntime(
                worker_id=worker_id,
                neurons=worker_neurons[worker_id],
                routing=worker_routing[worker_id],
                transport=transport,
            )
            for worker_id in worker_neurons
        },
        confidence_reward_mode=experiment_config.confidence_reward_mode,
        confidence_strength=experiment_config.confidence_strength,
        confidence_support_bias=experiment_config.confidence_support_bias,
    )
    return brainstem, vote_neurons


def request_worker_snapshots(
    *,
    transport: NatsTransport,
    worker_ids: tuple[str, ...],
) -> dict[str, dict[str, object]]:
    for worker_id in worker_ids:
        transport.publish_snapshot_request(worker_id)
    return {
        worker_id: transport.poll_snapshot(worker_id, timeout_seconds=5.0)
        for worker_id in worker_ids
    }


def build_runtime_from_snapshots(
    *,
    experiment_config: ExperimentConfig,
    class_ids: tuple[int | str, ...],
    snapshots_by_worker: dict[str, dict[str, object]],
) -> tuple[Brainstem, tuple[Neuron, ...]]:
    _, worker_routing, _ = build_worker_layout(
        experiment_config=experiment_config,
        class_ids=class_ids,
    )
    transport = InMemoryTransport()
    workers: dict[str, WorkerRuntime] = {}
    vote_neurons: list[Neuron] = []

    for worker_id, snapshot in snapshots_by_worker.items():
        neurons = {
            neuron.neuron_id: neuron
            for neuron in deserialise_snapshot_neurons(
                snapshot,
                experiment_config=experiment_config,
            )
        }
        for neuron in neurons.values():
            if neuron.neuron_id.startswith("vote:"):
                vote_neurons.append(neuron)
        workers[worker_id] = WorkerRuntime(
            worker_id=worker_id,
            neurons=neurons,
            routing=worker_routing[worker_id],
            transport=transport,
        )

    brainstem = Brainstem(
        workers=workers,
        confidence_reward_mode=experiment_config.confidence_reward_mode,
        confidence_strength=experiment_config.confidence_strength,
        confidence_support_bias=experiment_config.confidence_support_bias,
    )
    ordered_vote_neurons = tuple(sorted(vote_neurons, key=lambda neuron: neuron.neuron_id))
    return brainstem, ordered_vote_neurons


def deserialise_snapshot_neurons(
    snapshot: dict[str, object],
    *,
    experiment_config: ExperimentConfig,
) -> tuple[Neuron, ...]:
    neurons_payload = snapshot.get("neurons", [])
    if not isinstance(neurons_payload, list):
        raise ValueError("Worker snapshot is missing a valid neurons list")

    return tuple(
        Neuron(
            neuron_id=str(neuron_payload["neuron_id"]),
            threshold=float(neuron_payload["threshold"]),
            membrane=float(neuron_payload["membrane"]),
            learning_rate=float(neuron_payload["learning_rate"]),
            min_weight=experiment_config.min_weight,
            max_weight=experiment_config.max_weight,
            trace_ablation_mode=experiment_config.trace_ablation_mode,
            incoming_weights={
                str(source_id): float(weight)
                for source_id, weight in dict(neuron_payload["incoming_weights"]).items()
            },
        )
        for neuron_payload in neurons_payload
    )


def reset_runtime_state(brainstem: Brainstem) -> None:
    for worker in brainstem.workers.values():
        for neuron in worker.neurons.values():
            neuron.membrane = 0.0
            neuron.eligibility.clear()


def build_worker_environment(
    experiment_config: ExperimentConfig,
    class_ids: tuple[int | str, ...],
) -> dict[str, str]:
    return {
        WORKER_ENV_KEYS["patch_size"]: str(experiment_config.patch_size),
        WORKER_ENV_KEYS["stride"]: str(experiment_config.stride),
        WORKER_ENV_KEYS["shard_count"]: str(experiment_config.shard_count),
        WORKER_ENV_KEYS["hidden_threshold"]: str(experiment_config.hidden_threshold),
        WORKER_ENV_KEYS["vote_threshold"]: str(experiment_config.vote_threshold),
        WORKER_ENV_KEYS["learning_rate"]: str(experiment_config.learning_rate),
        WORKER_ENV_KEYS["min_weight"]: str(experiment_config.min_weight),
        WORKER_ENV_KEYS["max_weight"]: str(experiment_config.max_weight),
        WORKER_ENV_KEYS["class_ids"]: ",".join(str(class_id) for class_id in class_ids),
        WORKER_ENV_KEYS["trace_ablation_mode"]: experiment_config.trace_ablation_mode,
    }


def load_worker_experiment_config_from_environment() -> ExperimentConfig:
    class_ids_value = os.environ.get(WORKER_ENV_KEYS["class_ids"])
    return ExperimentConfig(
        patch_size=int(os.environ.get(WORKER_ENV_KEYS["patch_size"], DEFAULT_PATCH_SIZE)),
        stride=int(os.environ.get(WORKER_ENV_KEYS["stride"], DEFAULT_STRIDE)),
        shard_count=int(os.environ.get(WORKER_ENV_KEYS["shard_count"], DEFAULT_SHARD_COUNT)),
        hidden_threshold=float(
            os.environ.get(WORKER_ENV_KEYS["hidden_threshold"], DEFAULT_HIDDEN_THRESHOLD)
        ),
        vote_threshold=float(
            os.environ.get(WORKER_ENV_KEYS["vote_threshold"], DEFAULT_VOTE_THRESHOLD)
        ),
        learning_rate=float(
            os.environ.get(WORKER_ENV_KEYS["learning_rate"], DEFAULT_LEARNING_RATE)
        ),
        min_weight=float(
            os.environ.get(WORKER_ENV_KEYS["min_weight"], DEFAULT_MIN_WEIGHT)
        ),
        max_weight=float(
            os.environ.get(WORKER_ENV_KEYS["max_weight"], DEFAULT_MAX_WEIGHT)
        ),
        class_ids=(
            parse_class_ids_argument(class_ids_value)
            if class_ids_value
            else None
        ),
        trace_ablation_mode=os.environ.get(WORKER_ENV_KEYS["trace_ablation_mode"], "none"),
    )
