import torch

from neurocircuit_ai.config import TaskConfig
from neurocircuit_ai.task import DelayedMatchTask


def test_periods_are_contiguous_and_decision_mask_is_probe():
    task = DelayedMatchTask(TaskConfig(input_noise=0.0))
    previous_stop = 0
    for period in task.periods.values():
        assert period.start == previous_stop
        previous_stop = period.stop
    batch = task.generate(128, seed=17)
    assert batch.inputs.shape == (128, task.total_steps, 3)
    assert torch.equal(batch.decision_mask.nonzero().flatten(), torch.arange(*task.periods["probe"].indices(task.total_steps)))


def test_labels_match_cue_and_probe_and_distractor_is_irrelevant():
    task = DelayedMatchTask(TaskConfig(input_noise=0.0, distractor_probability=1.0))
    batch = task.generate(256, seed=23)
    assert torch.equal(batch.targets, (batch.cue == batch.probe).long())
    assert bool(batch.has_distractor.all())
    cue_slice = batch.inputs[:, task.periods["cue"], 1:]
    for row, category in zip(cue_slice, batch.cue, strict=True):
        assert bool((row[:, int(category)] == 1.0).all())


def test_invalid_timing_is_rejected():
    try:
        DelayedMatchTask(TaskConfig(dt_ms=30, cue_ms=200))
    except ValueError as error:
        assert "not divisible" in str(error)
    else:
        raise AssertionError("Expected incompatible timing to fail")

