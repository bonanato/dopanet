from dopenet.app.brainstem import Brainstem
from dopenet.app.worker import WorkerRuntime
from dopenet.domain.events import InputActivation, StimulusEvent, VoteEvent
from dopenet.domain.neuron import Neuron
from dopenet.domain.routing import RemoteTarget, RoutingTable
from dopenet.transport.in_memory import InMemoryTransport


def test_brainstem_injects_stimulus_and_collects_output_vote() -> None:
    transport = InMemoryTransport()
    worker_a = WorkerRuntime(
        worker_id="worker-a",
        neurons={},
        routing=RoutingTable(
            targets_by_source={
                "input:0": (RemoteTarget(worker_id="worker-b", neuron_ids=("h1",)),),
                "input:7": (
                    RemoteTarget(worker_id="worker-b", neuron_ids=("h2", "vote:3")),
                ),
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
                incoming_weights={"input:0": 0.5},
            ),
            "h2": Neuron(
                neuron_id="h2",
                threshold=1.0,
                incoming_weights={"input:7": 0.25},
            ),
            "vote:3": Neuron(
                neuron_id="vote:3",
                threshold=1.0,
                incoming_weights={"input:7": 1.0},
            ),
        },
        routing=RoutingTable(),
        transport=transport,
    )
    brainstem = Brainstem(
        workers={
            worker_a.worker_id: worker_a,
            worker_b.worker_id: worker_b,
        }
    )

    brainstem.inject_stimulus(
        StimulusEvent(
            iteration_id="iter-1",
            sample_id="sample-1",
            label=3,
            activations=(
                InputActivation(index=0, value=0.5),
                InputActivation(index=7, value=1.0),
            ),
        )
    )
    worker_a.drain_inbound()
    worker_b.drain_inbound()

    assert worker_b.neurons["h1"].membrane == 0.25
    assert worker_b.neurons["h2"].membrane == 0.25
    assert brainstem.votes_by_iteration["iter-1"] == [
        VoteEvent(
            iteration_id="iter-1",
            neuron_id="vote:3",
            class_id=3,
            value=1.0,
        )
    ]
