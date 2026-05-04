from dopenet.app.worker import WorkerRuntime
from dopenet.domain.events import SpikeEvent
from dopenet.domain.neuron import Neuron
from dopenet.domain.routing import RemoteTarget, RoutingTable
from dopenet.transport.in_memory import InMemoryTransport


def test_worker_forwards_spike_to_remote_worker_neuron() -> None:
    transport = InMemoryTransport()
    worker_a = WorkerRuntime(
        worker_id="worker-a",
        neurons={
            "a1": Neuron(
                neuron_id="a1",
                threshold=1.0,
                incoming_weights={},
            )
        },
        routing=RoutingTable(
            targets_by_source={
                "a1": (RemoteTarget(worker_id="worker-b", neuron_ids=("b1",)),)
            }
        ),
        transport=transport,
    )
    worker_b = WorkerRuntime(
        worker_id="worker-b",
        neurons={
            "b1": Neuron(
                neuron_id="b1",
                threshold=1.0,
                incoming_weights={"a1": 0.5},
            )
        },
        routing=RoutingTable(),
        transport=transport,
    )

    worker_a.forward_spike(SpikeEvent(iteration_id="iter-1", source_id="a1", value=1.0))
    worker_b.drain_inbound()

    assert worker_b.neurons["b1"].membrane == 0.5
