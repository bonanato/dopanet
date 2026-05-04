import pytest

from dopenet.app.brainstem import Brainstem
from dopenet.domain.events import RewardEvent, StimulusEvent, VoteEvent


def test_disabled_confidence_reward_mode_preserves_base_reward_values() -> None:
    brainstem = Brainstem(workers={})

    brainstem.inject_stimulus(
        StimulusEvent(
            iteration_id="iter-correct",
            sample_id="sample-correct",
            label=1,
            activations=(),
        )
    )
    brainstem.collect_vote(
        VoteEvent(
            iteration_id="iter-correct",
            neuron_id="vote:1",
            class_id=1,
            value=2.0,
        )
    )

    brainstem.inject_stimulus(
        StimulusEvent(
            iteration_id="iter-wrong",
            sample_id="sample-wrong",
            label=1,
            activations=(),
        )
    )
    brainstem.collect_vote(
        VoteEvent(
            iteration_id="iter-wrong",
            neuron_id="vote:0",
            class_id=0,
            value=2.0,
        )
    )

    assert brainstem.compute_reward("iter-correct") == RewardEvent(
        iteration_id="iter-correct",
        reward=1.0,
    )
    assert brainstem.compute_reward("iter-wrong") == RewardEvent(
        iteration_id="iter-wrong",
        reward=-1.0,
    )


def test_margin_confidence_scales_uncertain_reward_more_than_decisive_reward() -> None:
    brainstem = Brainstem(
        workers={},
        confidence_reward_mode="margin",
        confidence_strength=1.0,
    )

    brainstem.inject_stimulus(
        StimulusEvent(
            iteration_id="iter-decisive",
            sample_id="sample-decisive",
            label=1,
            activations=(),
        )
    )
    brainstem.collect_vote(
        VoteEvent(
            iteration_id="iter-decisive",
            neuron_id="vote:1",
            class_id=1,
            value=3.0,
        )
    )

    brainstem.inject_stimulus(
        StimulusEvent(
            iteration_id="iter-uncertain",
            sample_id="sample-uncertain",
            label=1,
            activations=(),
        )
    )
    brainstem.collect_vote(
        VoteEvent(
            iteration_id="iter-uncertain",
            neuron_id="vote:1",
            class_id=1,
            value=2.0,
        )
    )
    brainstem.collect_vote(
        VoteEvent(
            iteration_id="iter-uncertain",
            neuron_id="vote:0",
            class_id=0,
            value=1.8,
        )
    )

    decisive_reward = brainstem.compute_reward("iter-decisive")
    uncertain_reward = brainstem.compute_reward("iter-uncertain")

    assert decisive_reward.reward == pytest.approx(1.0)
    assert uncertain_reward.reward == pytest.approx((2.0 - 1.8) / 3.8)
    assert abs(uncertain_reward.reward) < abs(decisive_reward.reward)


def test_margin_support_scales_sparse_vote_support_more_than_margin() -> None:
    margin_brainstem = Brainstem(
        workers={},
        confidence_reward_mode="margin",
        confidence_strength=1.0,
    )
    margin_support_brainstem = Brainstem(
        workers={},
        confidence_reward_mode="margin_support",
        confidence_strength=1.0,
        confidence_support_bias=2.0,
    )

    for brainstem in (margin_brainstem, margin_support_brainstem):
        brainstem.inject_stimulus(
            StimulusEvent(
                iteration_id="iter-sparse",
                sample_id="sample-sparse",
                label=1,
                activations=(),
            )
        )
        brainstem.collect_vote(
            VoteEvent(
                iteration_id="iter-sparse",
                neuron_id="vote:1",
                class_id=1,
                value=1.0,
            )
        )

    margin_reward = margin_brainstem.compute_reward("iter-sparse")
    margin_support_reward = margin_support_brainstem.compute_reward("iter-sparse")

    assert margin_reward.reward == pytest.approx(1.0)
    assert margin_support_reward.reward == pytest.approx(1.0 / 3.0)
    assert abs(margin_support_reward.reward) < abs(margin_reward.reward)


def test_margin_support_approaches_margin_when_vote_support_is_large() -> None:
    margin_brainstem = Brainstem(
        workers={},
        confidence_reward_mode="margin",
        confidence_strength=1.0,
    )
    margin_support_brainstem = Brainstem(
        workers={},
        confidence_reward_mode="margin_support",
        confidence_strength=1.0,
        confidence_support_bias=2.0,
    )

    for brainstem in (margin_brainstem, margin_support_brainstem):
        brainstem.inject_stimulus(
            StimulusEvent(
                iteration_id="iter-strong-support",
                sample_id="sample-strong-support",
                label=1,
                activations=(),
            )
        )
        brainstem.collect_vote(
            VoteEvent(
                iteration_id="iter-strong-support",
                neuron_id="vote:1",
                class_id=1,
                value=90.0,
            )
        )
        brainstem.collect_vote(
            VoteEvent(
                iteration_id="iter-strong-support",
                neuron_id="vote:0",
                class_id=0,
                value=10.0,
            )
        )

    margin_reward = margin_brainstem.compute_reward("iter-strong-support")
    margin_support_reward = margin_support_brainstem.compute_reward(
        "iter-strong-support"
    )

    assert margin_reward.reward == pytest.approx(0.8)
    assert margin_support_reward.reward == pytest.approx(0.8 * (100.0 / 102.0))
    assert margin_support_reward.reward < margin_reward.reward
    assert margin_support_reward.reward == pytest.approx(
        margin_reward.reward,
        rel=0.03,
    )


@pytest.mark.parametrize("invalid_strength", (-0.1, 1.1))
def test_invalid_confidence_strength_is_rejected(invalid_strength: float) -> None:
    with pytest.raises(
        ValueError,
        match="confidence_strength must be between 0.0 and 1.0",
    ):
        Brainstem(
            workers={},
            confidence_strength=invalid_strength,
        )


@pytest.mark.parametrize("invalid_support_bias", (0.0, -0.1))
def test_invalid_confidence_support_bias_is_rejected(
    invalid_support_bias: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="confidence_support_bias must be greater than 0.0",
    ):
        Brainstem(
            workers={},
            confidence_reward_mode="margin_support",
            confidence_support_bias=invalid_support_bias,
        )
