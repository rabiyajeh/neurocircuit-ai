from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from .config import TaskConfig


@dataclass
class TrialBatch:
    inputs: torch.Tensor
    targets: torch.Tensor
    decision_mask: torch.Tensor
    periods: dict[str, slice]
    cue: torch.Tensor
    probe: torch.Tensor
    has_distractor: torch.Tensor

    def to(self, device: str | torch.device) -> "TrialBatch":
        return TrialBatch(
            inputs=self.inputs.to(device),
            targets=self.targets.to(device),
            decision_mask=self.decision_mask.to(device),
            periods=self.periods,
            cue=self.cue.to(device),
            probe=self.probe.to(device),
            has_distractor=self.has_distractor.to(device),
        )


class DelayedMatchTask:
    """Synthetic delayed match-to-sample task with optional categorical distractors.

    Input channels are fixation, category A, and category B. Labels are binary:
    1 when the probe matches the cue and 0 otherwise.
    """

    input_size = 3
    output_size = 2

    def __init__(self, config: TaskConfig):
        self.config = config
        self.periods = self._build_periods()
        self.total_steps = max(part.stop for part in self.periods.values())

    def with_delay(self, delay_ms: int) -> "DelayedMatchTask":
        """Create an evaluation task with identical settings except memory duration."""
        return DelayedMatchTask(replace(self.config, delay_ms=delay_ms))

    def _steps(self, milliseconds: int) -> int:
        if milliseconds % self.config.dt_ms:
            raise ValueError(f"Period {milliseconds} ms is not divisible by dt={self.config.dt_ms} ms")
        return milliseconds // self.config.dt_ms

    def _build_periods(self) -> dict[str, slice]:
        durations = {
            "fixation": self.config.fixation_ms,
            "cue": self.config.cue_ms,
            "delay_1": self.config.delay_ms,
            "distractor": self.config.distractor_ms,
            "delay_2": self.config.post_distractor_delay_ms,
            "probe": self.config.probe_ms,
        }
        periods: dict[str, slice] = {}
        start = 0
        for name, duration in durations.items():
            stop = start + self._steps(duration)
            periods[name] = slice(start, stop)
            start = stop
        return periods

    def generate(self, batch_size: int, seed: int, device: str = "cpu") -> TrialBatch:
        rng = np.random.default_rng(seed)
        cue = rng.integers(0, 2, size=batch_size)
        is_match = rng.integers(0, 2, size=batch_size)
        probe = np.where(is_match == 1, cue, 1 - cue)
        has_distractor = rng.random(batch_size) < self.config.distractor_probability
        distractor = 1 - cue

        x = np.zeros((batch_size, self.total_steps, self.input_size), dtype=np.float32)
        fixation_end = self.periods["delay_2"].stop
        x[:, :fixation_end, 0] = 1.0

        for category in (0, 1):
            x[cue == category, self.periods["cue"], 1 + category] = 1.0
            x[probe == category, self.periods["probe"], 1 + category] = 1.0
            selected = has_distractor & (distractor == category)
            x[selected, self.periods["distractor"], 1 + category] = 1.0

        if self.config.input_noise:
            x += rng.normal(0.0, self.config.input_noise, x.shape).astype(np.float32)

        decision_mask = np.zeros(self.total_steps, dtype=bool)
        decision_mask[self.periods["probe"]] = True
        return TrialBatch(
            inputs=torch.as_tensor(x, device=device),
            targets=torch.as_tensor(is_match, dtype=torch.long, device=device),
            decision_mask=torch.as_tensor(decision_mask, device=device),
            periods=self.periods,
            cue=torch.as_tensor(cue, dtype=torch.long, device=device),
            probe=torch.as_tensor(probe, dtype=torch.long, device=device),
            has_distractor=torch.as_tensor(has_distractor, dtype=torch.bool, device=device),
        )
