from dataclasses import dataclass


@dataclass(slots=True)
class EligibilityTrace:
    iteration_id: str | None
    pre_value: float
    post_fired: bool

    @classmethod
    def empty(cls) -> "EligibilityTrace":
        return cls(iteration_id=None, pre_value=0.0, post_fired=False)


def is_trace_ready_for_reward(trace: EligibilityTrace, iteration_id: str) -> bool:
    return trace.iteration_id == iteration_id and trace.post_fired


def clip_weight(
    weight: float,
    *,
    min_weight: float,
    max_weight: float,
) -> float:
    if weight < min_weight:
        return min_weight
    if weight > max_weight:
        return max_weight
    return weight
