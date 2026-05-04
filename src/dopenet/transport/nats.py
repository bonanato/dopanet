from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Coroutine
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, TypeVar

from dopenet.app.worker import RoutedReward, RoutedSpike
from dopenet.domain.events import VoteEvent

if TYPE_CHECKING:
    from dopenet.app.worker import WorkerMessage

SnapshotPayload = dict[str, object]
SubmitResult = TypeVar("SubmitResult")


@dataclass(frozen=True, slots=True)
class IterationCompletion:
    worker_id: str
    iteration_id: str
    processed_spike_count: int
    processed_reward_count: int
    emitted_vote_count: int

try:
    import nats
    from nats.errors import NoRespondersError
except ImportError:  # pragma: no cover - exercised by skip logic instead
    nats = None
    NoRespondersError = RuntimeError


@dataclass(slots=True)
class NatsTransport:
    nats_url: str
    subscribed_worker_ids: tuple[str, ...] = ()
    vote_subject: str | None = None
    _worker_queues: dict[str, list["WorkerMessage"]] = field(init=False, default_factory=dict)
    _vote_queue: list[VoteEvent] = field(init=False, default_factory=list)
    _ready_worker_queue: list[str] = field(init=False, default_factory=list)
    _ready_worker_ids: set[str] = field(init=False, default_factory=set)
    _lock: threading.Lock = field(init=False, default_factory=threading.Lock)
    _vote_condition: threading.Condition = field(init=False)
    _ready_worker_condition: threading.Condition = field(init=False)
    _ready: threading.Event = field(init=False, default_factory=threading.Event)
    _loop: asyncio.AbstractEventLoop | None = field(init=False, default=None)
    _client: object | None = field(init=False, default=None)
    _thread: threading.Thread | None = field(init=False, default=None)
    _startup_error: BaseException | None = field(init=False, default=None)
    _pending_snapshot_requests: dict[str, Future[SnapshotPayload]] = field(
        init=False,
        default_factory=dict,
    )

    def __post_init__(self) -> None:
        if nats is None:
            raise RuntimeError("nats-py is required for NatsTransport")

        self._worker_queues = {
            worker_id: []
            for worker_id in self.subscribed_worker_ids
        }
        self._vote_condition = threading.Condition(self._lock)
        self._ready_worker_condition = threading.Condition(self._lock)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5):
            raise RuntimeError("Timed out connecting to NATS")
        if self._startup_error is not None:
            raise RuntimeError("Unable to connect to NATS") from self._startup_error

    def publish(self, target_worker_id: str, event: "WorkerMessage") -> None:
        self._submit(self._publish(target_worker_id, _serialise_worker_message(event)))

    def poll(self, worker_id: str) -> list["WorkerMessage"]:
        with self._lock:
            queued = list(self._worker_queues.get(worker_id, []))
            self._worker_queues[worker_id] = []
        return queued

    def publish_worker_ready(self, worker_id: str) -> None:
        self._submit(
            self._publish(
                _worker_ready_subject(),
                {"worker_id": worker_id},
            )
        )

    def poll_ready_workers(self) -> list[str]:
        with self._ready_worker_condition:
            queued = list(self._ready_worker_queue)
            self._ready_worker_queue.clear()
        return queued

    def wait_for_ready_workers(
        self,
        expected_worker_ids: tuple[str, ...],
        timeout_seconds: float = 5.0,
    ) -> tuple[str, ...]:
        expected = set(expected_worker_ids)
        deadline = time.monotonic() + timeout_seconds
        with self._ready_worker_condition:
            while not expected.issubset(self._ready_worker_ids):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    missing = sorted(expected - self._ready_worker_ids)
                    raise TimeoutError(
                        "Timed out waiting for NATS workers to become ready: "
                        + ", ".join(missing)
                    )
                self._ready_worker_condition.wait(timeout=remaining)
            return tuple(
                worker_id
                for worker_id in expected_worker_ids
                if worker_id in self._ready_worker_ids
            )

    def publish_vote(self, target_subject: str, event: VoteEvent) -> None:
        self._submit(self._publish(target_subject, _serialise_vote(event)))

    def poll_votes(self) -> list[VoteEvent]:
        with self._vote_condition:
            queued = list(self._vote_queue)
            self._vote_queue.clear()
        return queued

    def wait_for_votes(
        self,
        expected_count: int,
        timeout_seconds: float = 5.0,
    ) -> list[VoteEvent]:
        if expected_count <= 0:
            return self.poll_votes()

        deadline = time.monotonic() + timeout_seconds
        with self._vote_condition:
            while len(self._vote_queue) < expected_count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for {expected_count} votes from NATS"
                    )
                self._vote_condition.wait(timeout=remaining)

            queued = list(self._vote_queue)
            self._vote_queue.clear()
        return queued

    def register_snapshot_provider(
        self,
        worker_id: str,
        snapshot_provider: Callable[[], SnapshotPayload],
    ) -> None:
        self._submit(self._register_snapshot_provider(worker_id, snapshot_provider))

    def register_iteration_completion_provider(
        self,
        worker_id: str,
        completion_provider: Callable[[str], IterationCompletion],
    ) -> None:
        self._submit(
            self._register_iteration_completion_provider(
                worker_id,
                completion_provider,
            )
        )

    def publish_snapshot_request(
        self,
        worker_id: str,
        timeout_seconds: float = 5.0,
    ) -> None:
        with self._lock:
            existing_request = self._pending_snapshot_requests.get(worker_id)
            if existing_request is not None and not existing_request.done():
                raise RuntimeError(f"Snapshot request already pending for {worker_id}")

            assert self._loop is not None
            self._pending_snapshot_requests[worker_id] = asyncio.run_coroutine_threadsafe(
                self._request_snapshot(worker_id, timeout_seconds=timeout_seconds),
                self._loop,
            )

    def poll_snapshot(
        self,
        worker_id: str,
        timeout_seconds: float = 5.0,
    ) -> SnapshotPayload:
        with self._lock:
            request = self._pending_snapshot_requests.get(worker_id)
        if request is None:
            raise RuntimeError(f"No pending snapshot request for {worker_id}")

        try:
            return request.result(timeout=timeout_seconds)
        except TimeoutError as error:
            raise TimeoutError(f"Timed out waiting for snapshot from {worker_id}") from error
        finally:
            with self._lock:
                self._pending_snapshot_requests.pop(worker_id, None)

    def request_snapshot(
        self,
        worker_id: str,
        timeout_seconds: float = 5.0,
    ) -> SnapshotPayload:
        self.publish_snapshot_request(worker_id, timeout_seconds=timeout_seconds)
        return self.poll_snapshot(worker_id, timeout_seconds)

    def request_iteration_completion(
        self,
        worker_id: str,
        iteration_id: str,
        timeout_seconds: float = 5.0,
    ) -> IterationCompletion:
        deadline = time.monotonic() + timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for iteration completion from {worker_id}"
                )

            try:
                return self._submit(
                    self._request_iteration_completion(
                        worker_id=worker_id,
                        iteration_id=iteration_id,
                        timeout_seconds=remaining,
                    )
                )
            except NoRespondersError as error:
                if self._has_ready_worker(worker_id):
                    raise RuntimeError(
                        f"No iteration completion responder for ready worker {worker_id}"
                    ) from error
                self._wait_for_ready_worker(worker_id, remaining)

    def close(self) -> None:
        if self._loop is None or self._thread is None:
            return

        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        self._loop = None
        self._thread = None

    def _run_loop(self) -> None:
        assert self._loop is not None
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._connect())
        except BaseException as error:  # pragma: no cover - exercised on connection failure
            self._startup_error = error
            self._ready.set()
            return

        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            self._loop.run_until_complete(self._close())
            self._loop.close()

    async def _connect(self) -> None:
        assert nats is not None
        client = await nats.connect(servers=[self.nats_url])
        self._client = client

        for worker_id in self.subscribed_worker_ids:
            await client.subscribe(worker_id, cb=self._make_worker_callback(worker_id))
        await client.subscribe(_worker_ready_subject(), cb=self._on_worker_ready)
        if self.vote_subject is not None:
            await client.subscribe(self.vote_subject, cb=self._on_vote)

    async def _register_snapshot_provider(
        self,
        worker_id: str,
        snapshot_provider: Callable[[], SnapshotPayload],
    ) -> None:
        assert self._client is not None
        await self._client.subscribe(
            _snapshot_request_subject(worker_id),
            cb=self._make_snapshot_callback(snapshot_provider),
        )

    async def _register_iteration_completion_provider(
        self,
        worker_id: str,
        completion_provider: Callable[[str], IterationCompletion],
    ) -> None:
        assert self._client is not None
        await self._client.subscribe(
            _iteration_completion_request_subject(worker_id),
            cb=self._make_iteration_completion_callback(completion_provider),
        )

    def _make_worker_callback(self, worker_id: str):
        async def _callback(message) -> None:
            payload = json.loads(message.data.decode("utf-8"))
            worker_message = _deserialise_worker_message(payload)
            with self._lock:
                self._worker_queues.setdefault(worker_id, []).append(worker_message)

        return _callback

    def _make_snapshot_callback(self, snapshot_provider: Callable[[], SnapshotPayload]):
        async def _callback(message) -> None:
            assert self._client is not None
            snapshot = snapshot_provider()
            if message.reply:
                await self._client.publish(
                    message.reply,
                    json.dumps(snapshot).encode("utf-8"),
                )
                await self._client.flush()

        return _callback

    def _make_iteration_completion_callback(
        self,
        completion_provider: Callable[[str], IterationCompletion],
    ):
        async def _callback(message) -> None:
            assert self._client is not None
            payload = json.loads(message.data.decode("utf-8"))
            iteration_id = str(payload["iteration_id"])
            completion = await asyncio.to_thread(completion_provider, iteration_id)
            if message.reply:
                await self._client.publish(
                    message.reply,
                    json.dumps(_serialise_iteration_completion(completion)).encode("utf-8"),
                )
                await self._client.flush()

        return _callback

    async def _on_vote(self, message) -> None:
        payload = json.loads(message.data.decode("utf-8"))
        vote = _deserialise_vote(payload)
        with self._vote_condition:
            self._vote_queue.append(vote)
            self._vote_condition.notify_all()

    async def _on_worker_ready(self, message) -> None:
        payload = json.loads(message.data.decode("utf-8"))
        worker_id = str(payload["worker_id"])
        with self._ready_worker_condition:
            self._ready_worker_ids.add(worker_id)
            self._ready_worker_queue.append(worker_id)
            self._ready_worker_condition.notify_all()

    async def _publish(self, subject: str, payload: dict[str, object]) -> None:
        assert self._client is not None
        await self._client.publish(subject, json.dumps(payload).encode("utf-8"))
        await self._client.flush()

    async def _request_snapshot(
        self,
        worker_id: str,
        timeout_seconds: float,
    ) -> SnapshotPayload:
        assert self._client is not None
        response = await self._client.request(
            _snapshot_request_subject(worker_id),
            b"{}",
            timeout=timeout_seconds,
        )
        payload = json.loads(response.data.decode("utf-8"))
        return dict(payload)

    async def _request_iteration_completion(
        self,
        *,
        worker_id: str,
        iteration_id: str,
        timeout_seconds: float,
    ) -> IterationCompletion:
        assert self._client is not None
        response = await self._client.request(
            _iteration_completion_request_subject(worker_id),
            json.dumps({"iteration_id": iteration_id}).encode("utf-8"),
            timeout=timeout_seconds,
        )
        payload = json.loads(response.data.decode("utf-8"))
        return _deserialise_iteration_completion(payload)

    async def _close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    def _submit(self, coroutine: Coroutine[object, object, SubmitResult]) -> SubmitResult:
        assert self._loop is not None
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        return future.result(timeout=5)

    def _has_ready_worker(self, worker_id: str) -> bool:
        with self._ready_worker_condition:
            return worker_id in self._ready_worker_ids

    def _wait_for_ready_worker(
        self,
        worker_id: str,
        timeout_seconds: float,
    ) -> None:
        deadline = time.monotonic() + timeout_seconds
        with self._ready_worker_condition:
            while worker_id not in self._ready_worker_ids:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._ready_worker_condition.wait(timeout=remaining)


def _snapshot_request_subject(worker_id: str) -> str:
    return f"dopenet.snapshot.request.{worker_id}"


def _worker_ready_subject() -> str:
    return "dopenet.worker.ready"


def _iteration_completion_request_subject(worker_id: str) -> str:
    return f"dopenet.iteration.complete.request.{worker_id}"


def _serialise_worker_message(event: "WorkerMessage") -> dict[str, object]:
    if isinstance(event, RoutedSpike):
        return {
            "kind": "routed_spike",
            "iteration_id": event.iteration_id,
            "source_id": event.source_id,
            "target_ids": list(event.target_ids),
            "value": event.value,
        }
    return {
        "kind": "routed_reward",
        "iteration_id": event.iteration_id,
        "target_ids": list(event.target_ids),
        "reward": event.reward,
    }


def _deserialise_worker_message(payload: dict[str, object]) -> "WorkerMessage":
    kind = payload["kind"]
    if kind == "routed_spike":
        return RoutedSpike(
            iteration_id=str(payload["iteration_id"]),
            source_id=str(payload["source_id"]),
            target_ids=tuple(str(target_id) for target_id in payload["target_ids"]),
            value=float(payload["value"]),
        )
    return RoutedReward(
        iteration_id=str(payload["iteration_id"]),
        target_ids=tuple(str(target_id) for target_id in payload["target_ids"]),
        reward=float(payload["reward"]),
    )


def _serialise_vote(event: VoteEvent) -> dict[str, object]:
    return {
        "kind": "vote",
        "iteration_id": event.iteration_id,
        "neuron_id": event.neuron_id,
        "class_id": event.class_id,
        "value": event.value,
    }


def _deserialise_vote(payload: dict[str, object]) -> VoteEvent:
    return VoteEvent(
        iteration_id=str(payload["iteration_id"]),
        neuron_id=str(payload["neuron_id"]),
        class_id=payload["class_id"],
        value=float(payload["value"]),
    )


def _serialise_iteration_completion(
    completion: IterationCompletion,
) -> dict[str, object]:
    return {
        "worker_id": completion.worker_id,
        "iteration_id": completion.iteration_id,
        "processed_spike_count": completion.processed_spike_count,
        "processed_reward_count": completion.processed_reward_count,
        "emitted_vote_count": completion.emitted_vote_count,
    }


def _deserialise_iteration_completion(
    payload: dict[str, object],
) -> IterationCompletion:
    return IterationCompletion(
        worker_id=str(payload["worker_id"]),
        iteration_id=str(payload["iteration_id"]),
        processed_spike_count=int(payload["processed_spike_count"]),
        processed_reward_count=int(payload["processed_reward_count"]),
        emitted_vote_count=int(payload["emitted_vote_count"]),
    )
