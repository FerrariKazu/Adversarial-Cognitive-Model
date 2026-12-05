"""Training-ready detector head, loss, gate and calibration guard."""

from rhan_atlas.training.detector import (  # noqa: F401
    QUERIES,
    QueryDetectorHead,
    TrainingGate,
    assert_training_gate,
    fit_validation_temperature,
    l_det,
)
