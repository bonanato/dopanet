from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeAlias

Label: TypeAlias = int | str
EventPayload: TypeAlias = dict[str, object]


def _require_str(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value:
        raise ValueError(f"{field_name} must not be empty")
    return value


def _require_number(value: object, field_name: str) -> float:
    # bool is an int at runtime, but not a numeric event value here.
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be a number")
    return float(value)


def _require_int(value: object, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    return value


def _require_label(value: object, field_name: str) -> Label:
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise TypeError(f"{field_name} must be an int or str")
    return value


@dataclass(slots=True)
class InputActivation:
    index: int
    value: float

    def __post_init__(self) -> None:
        self.index = _require_int(self.index, "index")
        self.value = _require_number(self.value, "value")


@dataclass(slots=True)
class StimulusEvent:
    iteration_id: str
    sample_id: str
    label: Label
    activations: tuple[InputActivation, ...]

    def __post_init__(self) -> None:
        self.iteration_id = _require_str(self.iteration_id, "iteration_id")
        self.sample_id = _require_str(self.sample_id, "sample_id")
        self.label = _require_label(self.label, "label")
        self.activations = _normalise_activations(self.activations)


@dataclass(slots=True)
class SpikeEvent:
    iteration_id: str
    source_id: str
    value: float

    def __post_init__(self) -> None:
        self.iteration_id = _require_str(self.iteration_id, "iteration_id")
        self.source_id = _require_str(self.source_id, "source_id")
        self.value = _require_number(self.value, "value")


@dataclass(slots=True)
class VoteEvent:
    iteration_id: str
    neuron_id: str
    class_id: Label
    value: float

    def __post_init__(self) -> None:
        self.iteration_id = _require_str(self.iteration_id, "iteration_id")
        self.neuron_id = _require_str(self.neuron_id, "neuron_id")
        self.class_id = _require_label(self.class_id, "class_id")
        self.value = _require_number(self.value, "value")


@dataclass(slots=True)
class RewardEvent:
    iteration_id: str
    reward: float

    def __post_init__(self) -> None:
        self.iteration_id = _require_str(self.iteration_id, "iteration_id")
        self.reward = _require_number(self.reward, "reward")


DomainEvent: TypeAlias = StimulusEvent | SpikeEvent | VoteEvent | RewardEvent


def _normalise_activations(activations: Iterable[InputActivation]) -> tuple[InputActivation, ...]:
    result = tuple(activations)
    for a in result:
        if not isinstance(a, InputActivation):
            raise TypeError("activations must contain InputActivation values")
    return result


def _deserialise_activations(value: object) -> tuple[InputActivation, ...]:
    if not isinstance(value, list):
        raise TypeError("activations must be a list")
    return tuple(_deserialise_activation(item) for item in value)


def _deserialise_activation(item: object) -> InputActivation:
    if not isinstance(item, dict):
        raise TypeError("activation payloads must be dictionaries")
    return InputActivation(
        index=_require_int(item.get("index"), "index"),
        value=_require_number(item.get("value"), "value"),
    )


_SERIALISERS = {
    StimulusEvent: lambda e: {
        "type": "stimulus",
        "iteration_id": e.iteration_id,
        "sample_id": e.sample_id,
        "label": e.label,
        "activations": [{"index": a.index, "value": a.value} for a in e.activations],
    },
    SpikeEvent: lambda e: {
        "type": "spike",
        "iteration_id": e.iteration_id,
        "source_id": e.source_id,
        "value": e.value,
    },
    VoteEvent: lambda e: {
        "type": "vote",
        "iteration_id": e.iteration_id,
        "neuron_id": e.neuron_id,
        "class_id": e.class_id,
        "value": e.value,
    },
    RewardEvent: lambda e: {
        "type": "reward",
        "iteration_id": e.iteration_id,
        "reward": e.reward,
    },
}

_DESERIALISERS = {
    "stimulus": lambda p: StimulusEvent(
        iteration_id=_require_str(p.get("iteration_id"), "iteration_id"),
        sample_id=_require_str(p.get("sample_id"), "sample_id"),
        label=_require_label(p.get("label"), "label"),
        activations=_deserialise_activations(p.get("activations")),
    ),
    "spike": lambda p: SpikeEvent(
        iteration_id=_require_str(p.get("iteration_id"), "iteration_id"),
        source_id=_require_str(p.get("source_id"), "source_id"),
        value=_require_number(p.get("value"), "value"),
    ),
    "vote": lambda p: VoteEvent(
        iteration_id=_require_str(p.get("iteration_id"), "iteration_id"),
        neuron_id=_require_str(p.get("neuron_id"), "neuron_id"),
        class_id=_require_label(p.get("class_id"), "class_id"),
        value=_require_number(p.get("value"), "value"),
    ),
    "reward": lambda p: RewardEvent(
        iteration_id=_require_str(p.get("iteration_id"), "iteration_id"),
        reward=_require_number(p.get("reward"), "reward"),
    ),
}


def serialise_event(event: DomainEvent) -> EventPayload:
    fn = _SERIALISERS.get(type(event))
    if fn is None:
        raise TypeError(f"Unsupported event type: {type(event)!r}")
    return fn(event)


def deserialise_event(payload: dict[str, object]) -> DomainEvent:
    event_type = payload.get("type")
    if not isinstance(event_type, str) or not event_type:
        raise ValueError("payload type must be a non-empty string")
    fn = _DESERIALISERS.get(event_type)
    if fn is None:
        raise ValueError(f"Unknown event type: {event_type}")
    return fn(payload)
