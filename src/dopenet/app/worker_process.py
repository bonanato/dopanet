import argparse
from dataclasses import dataclass, field
import threading
from pathlib import Path

from dopenet.app.worker import RoutedReward, RoutedSpike, WorkerRuntime
from dopenet.experiments._config_io import load_runtime_config
from dopenet.experiments import train_binary
from dopenet.domain.neuron import Neuron
from dopenet.domain.events import VoteEvent
from dopenet.transport.nats import IterationCompletion, NatsTransport


def main() -> None:
    args = _parse_args()
    config = load_runtime_config(args.config)

    transport = NatsTransport(
        nats_url=config["nats_url"],
        subscribed_worker_ids=(args.worker_id,),
    )
    try:
        runtime = train_binary.build_worker_runtime(
            worker_id=args.worker_id,
            transport=transport,
        )
        runtime_lock = threading.Lock()
        barrier_controller = IterationBarrierController(
            transport=transport,
            vote_subject=config["vote_subject"],
        )
        runtime.vote_sink = barrier_controller.publish_vote
        transport.register_snapshot_provider(
            args.worker_id,
            lambda: _build_locked_worker_snapshot(
                worker_id=args.worker_id,
                neurons=runtime.neurons,
                runtime_lock=runtime_lock,
            ),
        )
        transport.register_iteration_completion_provider(
            args.worker_id,
            lambda iteration_id: barrier_controller.request_completion(iteration_id),
        )
        transport.publish_worker_ready(args.worker_id)

        while True:
            iteration_id = barrier_controller.wait_for_request()
            with runtime_lock:
                completion = _process_iteration_completion(
                    worker_id=args.worker_id,
                    runtime=runtime,
                    iteration_id=iteration_id,
                    barrier_controller=barrier_controller,
                )
            barrier_controller.finish_completion(completion)
    finally:
        transport.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a DopaNet worker process")
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()
def _build_worker_snapshot(
    worker_id: str,
    neurons: dict[str, Neuron],
) -> dict[str, object]:
    return {
        "worker_id": worker_id,
        "neurons": [
            _serialise_neuron_snapshot(neurons[neuron_id])
            for neuron_id in sorted(neurons)
        ],
    }


def _build_locked_worker_snapshot(
    *,
    worker_id: str,
    neurons: dict[str, Neuron],
    runtime_lock: threading.Lock,
) -> dict[str, object]:
    with runtime_lock:
        return _build_worker_snapshot(worker_id, neurons)


def _serialise_neuron_snapshot(neuron: Neuron) -> dict[str, object]:
    return {
        "neuron_id": neuron.neuron_id,
        "threshold": neuron.threshold,
        "learning_rate": neuron.learning_rate,
        "membrane": neuron.membrane,
        "incoming_weights": {
            source_id: weight
            for source_id, weight in sorted(neuron.incoming_weights.items())
        },
    }


@dataclass(slots=True)
class IterationBarrierController:
    transport: NatsTransport
    vote_subject: str
    _condition: threading.Condition = field(init=False, default_factory=threading.Condition)
    _pending_iteration_id: str | None = field(init=False, default=None)
    _pending_completion: IterationCompletion | None = field(init=False, default=None)
    _active_iteration_id: str | None = field(init=False, default=None)
    _active_vote_count: int = field(init=False, default=0)

    def request_completion(self, iteration_id: str) -> IterationCompletion:
        with self._condition:
            if self._pending_iteration_id is not None:
                raise RuntimeError("An iteration completion request is already pending")

            self._pending_iteration_id = iteration_id
            self._pending_completion = None
            self._condition.notify_all()
            completed = self._condition.wait_for(
                lambda: self._pending_completion is not None,
                timeout=5.0,
            )
            if not completed or self._pending_completion is None:
                self._pending_iteration_id = None
                raise TimeoutError(
                    f"Timed out waiting for worker completion on iteration {iteration_id}"
                )

            completion = self._pending_completion
            self._pending_completion = None
            return completion

    def wait_for_request(self) -> str:
        with self._condition:
            self._condition.wait_for(lambda: self._pending_iteration_id is not None)
            assert self._pending_iteration_id is not None
            return self._pending_iteration_id

    def start_processing(self, iteration_id: str) -> None:
        with self._condition:
            self._active_iteration_id = iteration_id
            self._active_vote_count = 0

    def finish_completion(self, completion: IterationCompletion) -> None:
        with self._condition:
            self._active_iteration_id = None
            self._active_vote_count = 0
            self._pending_iteration_id = None
            self._pending_completion = completion
            self._condition.notify_all()

    def publish_vote(self, event: VoteEvent) -> None:
        self.transport.publish_vote(self.vote_subject, event)
        with self._condition:
            if self._active_iteration_id == event.iteration_id:
                self._active_vote_count += 1

    def current_vote_count(self) -> int:
        with self._condition:
            return self._active_vote_count


def _process_iteration_completion(
    *,
    worker_id: str,
    runtime: WorkerRuntime,
    iteration_id: str,
    barrier_controller: IterationBarrierController,
) -> IterationCompletion:
    barrier_controller.start_processing(iteration_id)
    processed_spike_count = 0
    processed_reward_count = 0

    while True:
        messages = runtime.transport.poll(runtime.worker_id)
        if not messages:
            break

        for message in messages:
            if isinstance(message, RoutedSpike):
                runtime._deliver_spike(message)
                processed_spike_count += 1
                continue
            runtime._deliver_reward(message)
            processed_reward_count += 1

    return IterationCompletion(
        worker_id=worker_id,
        iteration_id=iteration_id,
        processed_spike_count=processed_spike_count,
        processed_reward_count=processed_reward_count,
        emitted_vote_count=barrier_controller.current_vote_count(),
    )


if __name__ == "__main__":
    main()
