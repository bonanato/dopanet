from __future__ import annotations

import pytest

from dopenet.experiments import train_binary


@pytest.mark.parametrize(
    ("shard_count", "expected_worker_ids"),
    (
        (1, ("worker-a",)),
        (2, ("worker-a", "worker-b")),
        (4, ("worker-a", "worker-b", "worker-2", "worker-3")),
    ),
)
def test_runtime_construction_supports_multiple_shard_counts(
    shard_count: int,
    expected_worker_ids: tuple[str, ...],
) -> None:
    experiment_config = train_binary.ExperimentConfig(shard_count=shard_count)

    brainstem, vote_neurons = train_binary._build_runtime(
        experiment_config=experiment_config,
        class_ids=(0, 1),
    )

    assert tuple(brainstem.workers) == expected_worker_ids
    assert len(brainstem.workers) == shard_count
    assert len(vote_neurons) == 2

    vote_owner_ids = [
        worker_id
        for worker_id, worker in brainstem.workers.items()
        if any(neuron_id.startswith("vote:") for neuron_id in worker.neurons)
    ]
    assert vote_owner_ids == [expected_worker_ids[-1]]

    for worker_id in expected_worker_ids:
        runtime = train_binary.build_worker_runtime(
            worker_id=worker_id,
            transport=object(),
            experiment_config=experiment_config,
            class_ids=(0, 1),
        )
        assert runtime.worker_id == worker_id
