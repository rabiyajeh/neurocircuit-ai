from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .config import TrainingConfig
from .model import EIRateRNN
from .task import DelayedMatchTask
from .utils import set_seed


@dataclass
class TrainingResult:
    model: EIRateRNN
    history: list[dict[str, float]]
    best_validation_accuracy: float
    best_epoch: int


def decision_logits(logits: torch.Tensor, decision_mask: torch.Tensor) -> torch.Tensor:
    return logits[:, decision_mask].mean(dim=1)


@torch.no_grad()
def accuracy(model: EIRateRNN, batch) -> float:
    logits, _ = model(batch.inputs)
    predictions = decision_logits(logits, batch.decision_mask).argmax(dim=-1)
    return float((predictions == batch.targets).float().mean().item())


def train_healthy_model(
    model: EIRateRNN,
    task: DelayedMatchTask,
    config: TrainingConfig,
    seed: int,
    device: str = "cpu",
) -> TrainingResult:
    set_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    curriculum_delays = config.delay_curriculum_ms or (task.config.delay_ms,)
    training_tasks = [task.with_delay(delay) for delay in curriculum_delays]
    validation_batches = [
        training_task.generate(
            config.validation_trials,
            seed=seed + 10_000 + delay,
            device=device,
        )
        for training_task, delay in zip(training_tasks, curriculum_delays, strict=True)
    ]
    history: list[dict[str, float]] = []
    best_state = deepcopy(model.state_dict())
    best_accuracy = -np.inf
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        losses = []
        train_correct = 0
        train_total = 0
        for batch_index in range(config.batches_per_epoch):
            batch_seed = seed * 1_000_000 + epoch * 10_000 + batch_index
            batch_task = training_tasks[(epoch + batch_index) % len(training_tasks)]
            batch = batch_task.generate(config.batch_size, seed=batch_seed, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits, hidden = model(batch.inputs)
            summary_logits = decision_logits(logits, batch.decision_mask)
            loss = criterion(summary_logits, batch.targets)
            loss = loss + config.activity_regularization * hidden.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if not model.sign_constraints_valid():
                raise RuntimeError("Dale sign constraint violated after optimizer update")
            losses.append(float(loss.item()))
            train_correct += int((summary_logits.argmax(-1) == batch.targets).sum().item())
            train_total += config.batch_size

        model.eval()
        validation_accuracy = float(
            np.mean([accuracy(model, validation) for validation in validation_batches])
        )
        record = {
            "epoch": float(epoch),
            "loss": float(np.mean(losses)),
            "train_accuracy": train_correct / train_total,
            "validation_accuracy": validation_accuracy,
        }
        history.append(record)
        if validation_accuracy > best_accuracy + 1e-4:
            best_accuracy = validation_accuracy
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= config.patience:
            break

    model.load_state_dict(best_state)
    return TrainingResult(model, history, float(best_accuracy), best_epoch)
