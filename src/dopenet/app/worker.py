from dataclasses import dataclass
from typing import Callable, TypeAlias

from dopenet.domain.events import RewardEvent, SpikeEvent, VoteEvent
from dopenet.domain.neuron import Neuron
from dopenet.domain.routing import RoutingTable
from dopenet.transport.base import Transport


@dataclass(frozen=True, slots=True)
class RoutedSpike:
    iteration_id: str
    source_id: str
    target_ids: tuple[str, ...]
    value: float


@dataclass(frozen=True, slots=True)
class RoutedReward:
    iteration_id: str
    target_ids: tuple[str, ...]
    reward: float


WorkerMessage: TypeAlias = RoutedSpike | RoutedReward


@dataclass(slots=True)
class WorkerRuntime:
    worker_id: str
    neurons: dict[str, Neuron]
    routing: RoutingTable
    transport: Transport
    vote_sink: Callable[[VoteEvent], None] | None = None

    def forward_spike(self, event: SpikeEvent) -> None:
        for target in self.routing.get_targets(event.source_id):
            self.transport.publish(
                target.worker_id,
                RoutedSpike(
                    iteration_id=event.iteration_id,
                    source_id=event.source_id,
                    target_ids=target.neuron_ids,
                    value=event.value,
                ),
            )

    def forward_reward(self, event: RewardEvent) -> None:
        self.transport.publish(
            self.worker_id,
            RoutedReward(
                iteration_id=event.iteration_id,
                target_ids=tuple(self.neurons),
                reward=event.reward,
            ),
        )

    def drain_inbound(self) -> None:
        for message in self.transport.poll(self.worker_id):
            if isinstance(message, RoutedSpike):
                self._deliver_spike(message)
                continue
            self._deliver_reward(message)

    def _deliver_spike(self, event: RoutedSpike) -> None:
        for neuron_id in event.target_ids:
            neuron = self.neurons.get(neuron_id)
            if neuron is None:
                continue
            emitted = neuron.on_spike(
                SpikeEvent(
                    iteration_id=event.iteration_id,
                    source_id=event.source_id,
                    value=event.value,
                )
            )
            if isinstance(emitted, SpikeEvent):
                self.forward_spike(emitted)
            elif isinstance(emitted, VoteEvent) and self.vote_sink is not None:
                self.vote_sink(emitted)

    def _deliver_reward(self, event: RoutedReward) -> None:
        for neuron_id in event.target_ids:
            neuron = self.neurons.get(neuron_id)
            if neuron is None:
                continue
            neuron.on_reward(
                RewardEvent(
                    iteration_id=event.iteration_id,
                    reward=event.reward,
                )
            )
