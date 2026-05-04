from dopenet.app.brainstem import Brainstem
from dopenet.app.worker import WorkerRuntime
from dopenet.domain.events import InputActivation, StimulusEvent
from dopenet.domain.neuron import Neuron
from dopenet.domain.routing import RemoteTarget, RoutingTable
from dopenet.domain.topology import build_vote_neurons
from dopenet.transport.in_memory import InMemoryTransport


def test_build_vote_neurons_creates_one_output_neuron_per_class() -> None:
    vote_neurons = build_vote_neurons(
        class_ids=[0, 1, 2],
        source_neuron_ids=["rf-a", "rf-b"],
    )

    assert tuple(vote_neurons) == ("vote:0", "vote:1", "vote:2")
    assert vote_neurons["vote:0"].incoming_weights == {
        "rf-a": 0.0,
        "rf-b": 0.0,
    }
    assert vote_neurons["vote:1"].incoming_weights == {
        "rf-a": 0.0,
        "rf-b": 0.0,
    }


def test_multiclass_votes_use_aggregate_reward_and_update_weights() -> None:
    transport = InMemoryTransport()
    hidden_neurons = {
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
    }
    vote_neurons = build_vote_neurons(
        class_ids=[0, 1, 2],
        source_neuron_ids=tuple(hidden_neurons),
        threshold=1.0,
        initial_weight=1.0,
    )
    vote_neurons["vote:0"].incoming_weights["h1"] = 0.0
    vote_neurons["vote:2"].threshold = 2.0

    worker_a = WorkerRuntime(
        worker_id="worker-a",
        neurons={},
        routing=RoutingTable(
            targets_by_source={
                "input:0": (RemoteTarget(worker_id="worker-b", neuron_ids=("h0",)),),
                "input:1": (RemoteTarget(worker_id="worker-b", neuron_ids=("h1",)),),
            }
        ),
        transport=transport,
    )
    worker_b_routing = RoutingTable()
    worker_b_routing.add_fanout(
        source_ids=tuple(hidden_neurons),
        target=RemoteTarget(worker_id="worker-b", neuron_ids=tuple(vote_neurons)),
    )
    worker_b = WorkerRuntime(
        worker_id="worker-b",
        neurons=hidden_neurons | vote_neurons,
        routing=worker_b_routing,
        transport=transport,
    )
    brainstem = Brainstem(
        workers={
            "worker-a": worker_a,
            "worker-b": worker_b,
        }
    )

    brainstem.inject_stimulus(
        StimulusEvent(
            iteration_id="iter-1",
            sample_id="sample-1",
            label=1,
            activations=(
                InputActivation(index=0, value=1.0),
                InputActivation(index=1, value=1.0),
            ),
        )
    )
    worker_b.drain_inbound()
    worker_b.drain_inbound()

    votes = brainstem.votes_by_iteration["iter-1"]
    assert [vote.class_id for vote in votes] == [0, 1, 1, 2]

    reward = brainstem.compute_reward("iter-1")
    assert reward.reward == 1.0

    brainstem.broadcast_reward(reward)
    worker_b.drain_inbound()

    assert hidden_neurons["h0"].incoming_weights["input:0"] > 1.0
    assert hidden_neurons["h1"].incoming_weights["input:1"] > 1.0
    assert vote_neurons["vote:0"].incoming_weights["h0"] > 1.0
    assert vote_neurons["vote:1"].incoming_weights["h1"] > 1.0
    assert vote_neurons["vote:2"].incoming_weights["h0"] > 1.0
    assert all(neuron.eligibility == {} for neuron in (hidden_neurons | vote_neurons).values())
