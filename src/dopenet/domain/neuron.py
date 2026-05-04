from dataclasses import dataclass, field

from dopenet.domain.events import RewardEvent, SpikeEvent, VoteEvent
from dopenet.domain.plasticity import (
    EligibilityTrace,
    clip_weight,
    is_trace_ready_for_reward,
)


_TRACE_ABLATION_MODE_VALUES = frozenset({"none", "no_post_gate"})


@dataclass(slots=True)
class Neuron:
    neuron_id: str
    threshold: float
    incoming_weights: dict[str, float]
    membrane: float = 0.0
    learning_rate: float = 0.1
    min_weight: float = 0.0
    max_weight: float = 3.0
    eligibility: dict[str, EligibilityTrace] = field(default_factory=dict)
    trace_ablation_mode: str = "none"

    def __post_init__(self) -> None:
        if self.threshold <= 0:
            raise ValueError("threshold must be greater than 0")
        if self.learning_rate < 0:
            raise ValueError("learning_rate must be greater than or equal to 0")
        if self.min_weight < 0:
            raise ValueError("min_weight must be greater than or equal to 0")
        if self.max_weight < self.min_weight:
            raise ValueError("max_weight must be greater than or equal to min_weight")
        if self.trace_ablation_mode not in _TRACE_ABLATION_MODE_VALUES:
            raise ValueError(
                f"trace_ablation_mode must be one of {sorted(_TRACE_ABLATION_MODE_VALUES)}"
            )
        for source_id, weight in tuple(self.incoming_weights.items()):
            self.incoming_weights[source_id] = clip_weight(
                weight,
                min_weight=self.min_weight,
                max_weight=self.max_weight,
            )

    def on_spike(self, event: SpikeEvent) -> SpikeEvent | VoteEvent | None:
        if event.source_id not in self.incoming_weights:
            return None

        self.membrane += self.incoming_weights[event.source_id] * event.value
        self.eligibility[event.source_id] = EligibilityTrace(
            iteration_id=event.iteration_id,
            pre_value=event.value,
            post_fired=False,
        )

        if self.membrane < self.threshold:
            return None

        for trace in self.eligibility.values():
            if trace.iteration_id == event.iteration_id:
                trace.post_fired = True
        self.membrane = 0.0
        if self.neuron_id.startswith("vote:"):
            return VoteEvent(
                iteration_id=event.iteration_id,
                neuron_id=self.neuron_id,
                class_id=_parse_vote_class_id(self.neuron_id),
                value=1.0,
            )
        return SpikeEvent(
            iteration_id=event.iteration_id,
            source_id=self.neuron_id,
            value=1.0,
        )

    def on_reward(self, event: RewardEvent) -> None:
        done: list[str] = []
        for source_id, trace in self.eligibility.items():
            if trace.iteration_id != event.iteration_id:
                continue

            gate_open = (
                self.trace_ablation_mode == "no_post_gate"
                or is_trace_ready_for_reward(trace, event.iteration_id)
            )
            if gate_open:
                delta = self.learning_rate * event.reward * trace.pre_value
                self.incoming_weights[source_id] = clip_weight(
                    self.incoming_weights[source_id] + delta,
                    min_weight=self.min_weight,
                    max_weight=self.max_weight,
                )
            done.append(source_id)

        for source_id in done:
            del self.eligibility[source_id]


def _parse_vote_class_id(neuron_id: str) -> int | str:
    # format: vote:<class_id>
    class_id = neuron_id.split(":", 1)[1]
    return int(class_id) if class_id.isdigit() else class_id
