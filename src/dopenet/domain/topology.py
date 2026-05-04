from dataclasses import dataclass, field

from dopenet.domain.neuron import Neuron

INPUT_HEIGHT = 28
INPUT_WIDTH = 28
ClassId = int | str


@dataclass(slots=True)
class NeuronShard:
    shard_id: str
    neurons: dict[str, Neuron] = field(default_factory=dict)


def build_receptive_field_topology(
    patch_size: int,
    stride: int,
    shard_count: int,
    *,
    threshold: float = 1.0,
    learning_rate: float = 0.1,
    initial_weight: float = 1.0,
) -> tuple[NeuronShard, ...]:
    if patch_size <= 0:
        raise ValueError("patch_size must be greater than 0")
    if stride <= 0:
        raise ValueError("stride must be greater than 0")
    if shard_count <= 0:
        raise ValueError("shard_count must be greater than 0")
    if patch_size > INPUT_HEIGHT or patch_size > INPUT_WIDTH:
        raise ValueError("patch_size must fit within a 28x28 input")

    row_starts = range(0, INPUT_HEIGHT - patch_size + 1, stride)
    col_starts = range(0, INPUT_WIDTH - patch_size + 1, stride)
    shards = tuple(
        NeuronShard(shard_id=f"shard-{shard_index}")
        for shard_index in range(shard_count)
    )

    neuron_index = 0
    for row_start in row_starts:
        for col_start in col_starts:
            neuron_id = f"rf-{row_start}-{col_start}"
            incoming_weights = _build_patch_weights(
                row_start=row_start,
                col_start=col_start,
                patch_size=patch_size,
                initial_weight=initial_weight,
            )
            neuron = Neuron(
                neuron_id=neuron_id,
                threshold=threshold,
                learning_rate=learning_rate,
                incoming_weights=incoming_weights,
            )
            shard = shards[neuron_index % shard_count]
            shard.neurons[neuron_id] = neuron
            neuron_index += 1

    return shards


def build_vote_neurons(
    class_ids: tuple[ClassId, ...] | list[ClassId],
    source_neuron_ids: tuple[str, ...] | list[str],
    *,
    threshold: float = 1.0,
    learning_rate: float = 0.1,
    initial_weight: float = 0.0,
) -> dict[str, Neuron]:
    vote_neurons: dict[str, Neuron] = {}
    for class_id in class_ids:
        vote_neurons[f"vote:{class_id}"] = Neuron(
            neuron_id=f"vote:{class_id}",
            threshold=threshold,
            learning_rate=learning_rate,
            incoming_weights={
                source_neuron_id: initial_weight
                for source_neuron_id in source_neuron_ids
            },
        )
    return vote_neurons


def _build_patch_weights(
    *,
    row_start: int,
    col_start: int,
    patch_size: int,
    initial_weight: float,
) -> dict[str, float]:
    incoming_weights: dict[str, float] = {}
    for row in range(row_start, row_start + patch_size):
        for col in range(col_start, col_start + patch_size):
            flat_index = (row * INPUT_WIDTH) + col
            incoming_weights[f"input:{flat_index}"] = initial_weight
    return incoming_weights
