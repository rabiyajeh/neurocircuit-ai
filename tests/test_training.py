from neurocircuit_ai.config import ModelConfig, TaskConfig, TrainingConfig
from neurocircuit_ai.model import EIRateRNN
from neurocircuit_ai.task import DelayedMatchTask
from neurocircuit_ai.training import train_healthy_model


def test_one_epoch_training_smoke_test():
    task = DelayedMatchTask(
        TaskConfig(
            fixation_ms=40,
            cue_ms=40,
            delay_ms=40,
            distractor_ms=40,
            post_distractor_delay_ms=40,
            probe_ms=40,
        )
    )
    model = EIRateRNN(3, 2, 20, ModelConfig(hidden_units=16))
    result = train_healthy_model(
        model,
        task,
        TrainingConfig(
            epochs=1,
            batches_per_epoch=2,
            batch_size=16,
            validation_trials=32,
            patience=1,
        ),
        seed=7,
    )
    assert len(result.history) == 1
    assert result.model.sign_constraints_valid()

