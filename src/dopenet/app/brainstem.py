from dataclasses import dataclass, field

from dopenet.app.worker import WorkerRuntime
from dopenet.domain.events import RewardEvent, SpikeEvent, StimulusEvent, VoteEvent


@dataclass(slots=True)
class Brainstem:
    workers: dict[str, WorkerRuntime]
    confidence_reward_mode: str = "none"
    confidence_strength: float = 0.0
    confidence_support_bias: float = 2.0
    stimuli_by_iteration: dict[str, StimulusEvent] = field(default_factory=dict)
    votes_by_iteration: dict[str, list[VoteEvent]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.confidence_reward_mode not in {"none", "margin", "margin_support"}:
            raise ValueError(
                "confidence_reward_mode must be 'none', 'margin', or 'margin_support'"
            )
        if not 0.0 <= self.confidence_strength <= 1.0:
            raise ValueError("confidence_strength must be between 0.0 and 1.0")
        if self.confidence_support_bias <= 0.0:
            raise ValueError("confidence_support_bias must be greater than 0.0")
        for worker in self.workers.values():
            worker.vote_sink = self.collect_vote

    def inject_stimulus(self, event: StimulusEvent) -> None:
        self.stimuli_by_iteration[event.iteration_id] = event
        for activation in event.activations:
            spike = SpikeEvent(
                iteration_id=event.iteration_id,
                source_id=f"input:{activation.index}",
                value=activation.value,
            )
            for worker in self.workers.values():
                worker.forward_spike(spike)

    def collect_vote(self, event: VoteEvent) -> None:
        self.votes_by_iteration.setdefault(event.iteration_id, []).append(event)

    def compute_reward(self, iteration_id: str) -> RewardEvent:
        stimulus = self.stimuli_by_iteration.get(iteration_id)
        if stimulus is None:
            raise ValueError(f"Missing stimulus for iteration {iteration_id}")

        votes = self.votes_by_iteration.get(iteration_id, [])
        if not votes:
            return RewardEvent(iteration_id=iteration_id, reward=0.0)

        vote_totals_by_class = _get_vote_totals_by_class(votes)
        winning_class = max(vote_totals_by_class.items(), key=lambda item: item[1])[0]
        base_reward = 1.0 if winning_class == stimulus.label else -1.0
        if self.confidence_reward_mode == "none":
            return RewardEvent(iteration_id=iteration_id, reward=base_reward)

        sorted_totals = sorted(vote_totals_by_class.values(), reverse=True)
        top1 = sorted_totals[0]
        top2 = sorted_totals[1] if len(sorted_totals) > 1 else 0.0
        total_votes = sum(sorted_totals)
        margin_confidence = (top1 - top2) / max(total_votes, 1.0)
        if self.confidence_reward_mode == "margin":
            reward_scale = (
                (1.0 - self.confidence_strength)
                + self.confidence_strength * margin_confidence
            )
            reward = base_reward * reward_scale
            return RewardEvent(iteration_id=iteration_id, reward=reward)

        support = total_votes / (total_votes + self.confidence_support_bias)
        effective_confidence = margin_confidence * support
        reward_scale = (
            (1.0 - self.confidence_strength)
            + self.confidence_strength * effective_confidence
        )
        reward = base_reward * reward_scale
        return RewardEvent(iteration_id=iteration_id, reward=reward)

    def broadcast_reward(self, event: RewardEvent) -> None:
        for worker in self.workers.values():
            worker.forward_reward(event)


def _get_vote_totals_by_class(votes: list[VoteEvent]) -> dict[int | str, float]:
    totals_by_class: dict[int | str, float] = {}
    for vote in votes:
        totals_by_class[vote.class_id] = totals_by_class.get(vote.class_id, 0.0) + vote.value
    return totals_by_class
