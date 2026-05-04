from __future__ import annotations

from dopenet.app.brainstem import Brainstem
from dopenet.app.trainer import evaluate
from dopenet.app.worker import WorkerRuntime
from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import InputActivation
from dopenet.domain.neuron import Neuron
from dopenet.domain.routing import RemoteTarget, RoutingTable
from dopenet.transport.in_memory import InMemoryTransport


def test_evaluate_multiclass_confusion_matrix_totals_match_sample_count() -> None:
    transport = InMemoryTransport()
    worker_a = WorkerRuntime(
        worker_id="worker-a",
        neurons={},
        routing=RoutingTable(
            targets_by_source={
                "input:0": (RemoteTarget(worker_id="worker-b", neuron_ids=("h0",)),),
                "input:1": (RemoteTarget(worker_id="worker-b", neuron_ids=("h1",)),),
                "input:2": (RemoteTarget(worker_id="worker-b", neuron_ids=("h2",)),),
            }
        ),
        transport=transport,
    )
    worker_b = WorkerRuntime(
        worker_id="worker-b",
        neurons={
            "h0": Neuron(
                neuron_id="h0",
                threshold=1.0,
                incoming_weights={"input:0": 1.0},
            ),
            "h1": Neuron(
                neuron_id="h1",
                threshold=1.0,
                incoming_weights={"input:1": 1.0},
            ),
            "h2": Neuron(
                neuron_id="h2",
                threshold=1.0,
                incoming_weights={"input:2": 1.0},
            ),
            "vote:0": Neuron(
                neuron_id="vote:0",
                threshold=1.0,
                incoming_weights={"h0": 1.0},
            ),
            "vote:1": Neuron(
                neuron_id="vote:1",
                threshold=1.0,
                incoming_weights={"h1": 1.0, "h2": 1.0},
            ),
            "vote:2": Neuron(
                neuron_id="vote:2",
                threshold=2.0,
                incoming_weights={"h2": 1.0},
            ),
        },
        routing=RoutingTable(
            targets_by_source={
                "h0": (RemoteTarget(worker_id="worker-b", neuron_ids=("vote:0",)),),
                "h1": (RemoteTarget(worker_id="worker-b", neuron_ids=("vote:1",)),),
                "h2": (
                    RemoteTarget(worker_id="worker-b", neuron_ids=("vote:1", "vote:2")),
                ),
            }
        ),
        transport=transport,
    )
    brainstem = Brainstem(
        workers={
            "worker-a": worker_a,
            "worker-b": worker_b,
        }
    )
    samples = (
        BinaryFashionMnistSample(
            sample_id="sample-0",
            label=0,
            activations=(InputActivation(index=0, value=1.0),),
        ),
        BinaryFashionMnistSample(
            sample_id="sample-1",
            label=1,
            activations=(InputActivation(index=1, value=1.0),),
        ),
        BinaryFashionMnistSample(
            sample_id="sample-2",
            label=2,
            activations=(InputActivation(index=2, value=1.0),),
        ),
    )

    evaluation_metrics = evaluate(brainstem=brainstem, samples=samples)
    confusion_total = sum(
        count
        for predicted_counts in evaluation_metrics["confusion_matrix"].values()
        for count in predicted_counts.values()
    )

    assert confusion_total == len(samples)
    assert evaluation_metrics["per_class_accuracy"] == {
        0: 1.0,
        1: 1.0,
        2: 0.0,
    }
    assert evaluation_metrics["confusion_matrix"][0][0] == 1
    assert evaluation_metrics["confusion_matrix"][1][1] == 1
    assert evaluation_metrics["confusion_matrix"][2][1] == 1
