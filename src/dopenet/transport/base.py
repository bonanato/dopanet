from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from dopenet.app.worker import WorkerMessage


class Transport(Protocol):
    def publish(self, target_worker_id: str, event: "WorkerMessage") -> None:
        ...

    def poll(self, worker_id: str) -> list["WorkerMessage"]:
        ...
