import pytest
import numpy as np

from neurocircuit_ai.analysis import _bootstrap_accuracy_interval, recovery_index


def test_recovery_index_endpoints():
    assert recovery_index(0.9, 0.5, 0.5) == 0.0
    assert recovery_index(0.9, 0.5, 0.9) == 1.0
    assert recovery_index(0.9, 0.5, 0.7) == pytest.approx(0.5)


def test_recovery_index_handles_no_initial_loss():
    assert recovery_index(0.9, 0.9, 0.95) == 0.0


def test_bootstrap_accuracy_interval_contains_observed_accuracy():
    correct = np.array([True] * 80 + [False] * 20)
    low, high = _bootstrap_accuracy_interval(correct, samples=500, seed=9)
    assert low < 0.8 < high
