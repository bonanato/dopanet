from dataclasses import dataclass, field

from dopenet.app.worker import WorkerMessage
from dopenet.transport.base import Transport


@dataclass(slots=True)
class InMemoryTransport(Transport):
    queues_by_worker: dict[str, list[WorkerMessage]] = field(default_factory=dict)

    def publish(self, target_worker_id: str, event: WorkerMessage) -> None:
        queue = self.queues_by_worker.setdefault(target_worker_id, [])
        queue.append(event)

    def poll(self, worker_id: str) -> list[WorkerMessage]:
        queue = self.queues_by_worker.get(worker_id)
        if queue is None:
            return []

        queued = list(queue)
        queue.clear()
        return queued
