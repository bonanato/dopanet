from dopenet.app.worker import RoutedSpike
from dopenet.transport.in_memory import InMemoryTransport


def test_publish_and_poll_clears_worker_queue() -> None:
    transport = InMemoryTransport()
    message = RoutedSpike(
        iteration_id="iter-1",
        source_id="a1",
        target_ids=("b1",),
        value=1.0,
    )

    transport.publish("worker-b", message)

    assert transport.poll("worker-b") == [message]
    assert transport.poll("worker-b") == []
