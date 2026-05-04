from dopenet.app.brainstem import Brainstem
from dopenet.app.trainer import train
from dopenet.app.worker import WorkerRuntime
from dopenet.data.fashion_mnist import BinaryFashionMnistSample
from dopenet.domain.events import InputActivation
from dopenet.domain.neuron import Neuron
from dopenet.domain.routing import RemoteTarget, RoutingTable
from dopenet.transport.in_memory import InMemoryTransport


def test_trainer_runs_one_sample_in_flight_and_applies_positive_reward() -> None:
    transport = InMemoryTransport()
    worker_a = WorkerRuntime(
        worker_id="worker-a",
        neurons={},
        routing=RoutingTable(
            targets_by_source={
                "input:0": (RemoteTarget(worker_id="worker-b", neuron_ids=("h1",)),),
                "input:7": (RemoteTarget(worker_id="worker-b", neuron_ids=("h1",)),),
            }
        ),
        transport=transport,
    )
    worker_b = WorkerRuntime(
        worker_id="worker-b",
        neurons={
            "h1": Neuron(
                neuron_id="h1",
                threshold=1.0,
                incoming_weights={
                    "input:0": 0.6,
                    "input:7": 0.6,
                },
            ),
            "vote:1": Neuron(
                neuron_id="vote:1",
                threshold=1.0,
                incoming_weights={"h1": 1.0},
            ),
        },
        routing=RoutingTable(
            targets_by_source={
                "h1": (RemoteTarget(worker_id="worker-b", neuron_ids=("vote:1",)),),
            }
        ),
        transport=transport,
    )
    brainstem = Brainstem(
        workers={
            worker_a.worker_id: worker_a,
            worker_b.worker_id: worker_b,
        }
    )
    sample = BinaryFashionMnistSample(
        sample_id="fashion-0",
        label=1,
        activations=(
            InputActivation(index=0, value=1.0),
            InputActivation(index=7, value=1.0),
        ),
    )

    metrics = train(brainstem=brainstem, samples=[sample], max_iterations=1)

    assert metrics["total_samples"] == 1
    assert metrics["correct_predictions"] == 1
    assert metrics["predictions"][0][1:] == (1, 1)
    assert isinstance(metrics["predictions"][0][0], str)
    assert worker_b.neurons["h1"].incoming_weights["input:0"] > 0.6
    assert worker_b.neurons["h1"].incoming_weights["input:7"] > 0.6
    assert worker_b.neurons["h1"].eligibility == {}
    assert worker_b.neurons["vote:1"].eligibility == {}
    assert brainstem.stimuli_by_iteration == {}
    assert brainstem.votes_by_iteration == {}
