from dopenet.app.brainstem import Brainstem
from dopenet.app.worker import WorkerRuntime
from dopenet.domain.events import InputActivation, SpikeEvent, StimulusEvent, VoteEvent
from dopenet.domain.neuron import Neuron
from dopenet.domain.routing import RoutingTable
from dopenet.transport.in_memory import InMemoryTransport


def test_brainstem_broadcasts_reward_to_all_workers() -> None:
    transport = InMemoryTransport()
    worker_a = WorkerRuntime(
        worker_id="worker-a",
        neurons={
            "a1": Neuron(
                neuron_id="a1",
                threshold=1.0,
                incoming_weights={"input-a": 1.0},
            )
        },
        routing=RoutingTable(),
        transport=transport,
    )
    worker_b = WorkerRuntime(
        worker_id="worker-b",
        neurons={
            "b1": Neuron(
                neuron_id="b1",
                threshold=1.0,
                incoming_weights={"input-b": 0.5},
            )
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

    worker_a.neurons["a1"].on_spike(
        SpikeEvent(iteration_id="iter-1", source_id="input-a", value=1.0)
    )
    worker_b.neurons["b1"].on_spike(
        SpikeEvent(iteration_id="iter-1", source_id="input-b", value=2.0)
    )

    brainstem.inject_stimulus(
        StimulusEvent(
            iteration_id="iter-1",
            sample_id="sample-1",
            label=1,
            activations=(InputActivation(index=0, value=1.0),),
        )
    )
    brainstem.collect_vote(
        VoteEvent(
            iteration_id="iter-1",
            neuron_id="vote-1",
            class_id=1,
            value=0.9,
        )
    )

    reward = brainstem.compute_reward("iter-1")
    brainstem.broadcast_reward(reward)
    worker_a.drain_inbound()
    worker_b.drain_inbound()

    assert reward.reward == 1.0
    assert worker_a.neurons["a1"].incoming_weights["input-a"] == 1.1
    assert worker_b.neurons["b1"].incoming_weights["input-b"] == 0.7
    assert worker_a.neurons["a1"].eligibility == {}
    assert worker_b.neurons["b1"].eligibility == {}
