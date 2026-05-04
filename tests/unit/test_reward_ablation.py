from __future__ import annotations

from dopenet.app.trainer import apply_reward_ablation
from dopenet.domain.events import RewardEvent


def _make(reward: float, iteration_id: str = "iter-0") -> RewardEvent:
    return RewardEvent(iteration_id=iteration_id, reward=reward)


def test_none_mode_leaves_reward_unchanged() -> None:
    event = _make(1.0)
    result = apply_reward_ablation(event, ablation_mode="none", seed=0, iteration_id="iter-0")
    assert result.reward == 1.0
    assert result is event


def test_none_mode_leaves_negative_reward_unchanged() -> None:
    event = _make(-1.0)
    result = apply_reward_ablation(event, ablation_mode="none", seed=0, iteration_id="iter-0")
    assert result.reward == -1.0


def test_zero_reward_is_always_unchanged() -> None:
    event = _make(0.0)
    result = apply_reward_ablation(event, ablation_mode="random_sign", seed=0, iteration_id="iter-0")
    assert result.reward == 0.0
    assert result is event


def test_random_sign_produces_reward_with_same_magnitude() -> None:
    event = _make(1.0)
    result = apply_reward_ablation(event, ablation_mode="random_sign", seed=0, iteration_id="iter-0")
    assert abs(result.reward) == 1.0


def test_random_sign_result_is_plus_or_minus_one() -> None:
    event = _make(1.0)
    result = apply_reward_ablation(event, ablation_mode="random_sign", seed=0, iteration_id="iter-0")
    assert result.reward in (1.0, -1.0)


def test_random_sign_is_deterministic_for_same_inputs() -> None:
    event = _make(1.0)
    r1 = apply_reward_ablation(event, ablation_mode="random_sign", seed=42, iteration_id="iter-5")
    r2 = apply_reward_ablation(event, ablation_mode="random_sign", seed=42, iteration_id="iter-5")
    assert r1.reward == r2.reward


def test_random_sign_differs_across_iteration_ids() -> None:
    results = set()
    event = _make(1.0)
    for i in range(20):
        r = apply_reward_ablation(event, ablation_mode="random_sign", seed=0, iteration_id=f"iter-{i}")
        results.add(r.reward)
    assert len(results) == 2, "expected both +1 and -1 to appear across 20 iterations"


def test_random_sign_differs_across_seeds() -> None:
    results_s0 = set()
    results_s1 = set()
    event = _make(1.0)
    for i in range(20):
        iid = f"iter-{i}"
        results_s0.add(apply_reward_ablation(event, ablation_mode="random_sign", seed=0, iteration_id=iid).reward)
        results_s1.add(apply_reward_ablation(event, ablation_mode="random_sign", seed=1, iteration_id=iid).reward)
    assert len(results_s0) == 2
    assert len(results_s1) == 2


def test_random_sign_preserves_iteration_id() -> None:
    event = _make(1.0, iteration_id="my-iter")
    result = apply_reward_ablation(event, ablation_mode="random_sign", seed=0, iteration_id="my-iter")
    assert result.iteration_id == "my-iter"


import math

def test_random_sign_works_with_fractional_reward() -> None:
    event = _make(0.75)
    result = apply_reward_ablation(event, ablation_mode="random_sign", seed=0, iteration_id="iter-0")
    assert math.isclose(abs(result.reward), 0.75, rel_tol=1e-9)
