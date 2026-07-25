from dataclasses import replace

import pytest

from neurocircuit_ai.config import ExperimentConfig, validate_config


def test_quick_configuration_returns_design_warnings():
    warnings = validate_config(ExperimentConfig())
    assert any("10 independent" in warning for warning in warnings)


def test_duplicate_seeds_are_rejected():
    config = replace(ExperimentConfig(), seeds=(1, 1))
    with pytest.raises(ValueError, match="unique"):
        validate_config(config)
