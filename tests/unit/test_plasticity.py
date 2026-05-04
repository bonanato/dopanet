import pytest

from dopenet.domain.neuron import Neuron


def test_invalid_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="threshold must be greater than 0"):
        Neuron(neuron_id="n1", threshold=0.0, incoming_weights={"s1": 1.0})


def test_negative_learning_rate_is_rejected() -> None:
    with pytest.raises(ValueError, match="learning_rate must be greater than or equal to 0"):
        Neuron(
            neuron_id="n1",
            threshold=1.0,
            learning_rate=-0.1,
            incoming_weights={"s1": 1.0},
        )
