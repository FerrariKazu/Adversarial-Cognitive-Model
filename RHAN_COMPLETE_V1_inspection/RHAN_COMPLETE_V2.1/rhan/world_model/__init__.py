from .action import (ActionAuditReport, ActionSpec, SimObservation, SimulatorInterface, audit_action_dataset)  # noqa: F401
from .baselines import Persistence, RidgeAction, RidgePose, TemporalAverage  # noqa: F401
from .data import Windows, assert_no_future_leakage, make_windows  # noqa: F401
from .predictor import PredictorConfig, WorldModel, world_loss  # noqa: F401
from .state import ObjectTrajectory, PredictedObservation, Step, trajectory_from_arrays  # noqa: F401
from .training import evaluate_world_model, gaussian_nll, train_world_model  # noqa: F401
from .uncertainty import ResidualScale, WorldEnsemble, train_world_ensemble, uncertainty_validity  # noqa: F401
from .eig import EIGHead, eig_features, fit_eig_head  # noqa: F401
from .rollout import (belief_entropy, hypothetical_record, mc_expected_entropy_reduction,  # noqa: F401
                      realised_entropy_reduction, what_if_belief)
from .modelset import ModelSet  # noqa: F401
from .looped import (FixedDepthExit, LoopedPredictor, LoopedPredictorConfig, UncertaintyExit, ExitPolicy,  # noqa: F401
                     looped_world_loss, train_looped_predictor)
from .play_data import PlayDataSampler, PlayWindows, make_play_windows  # noqa: F401


def __getattr__(name):
    # Lazy: latent_planner imports active_perception, which imports world_model.annotate helpers.  Deferring this avoids a package cycle.
    if name == "LatentPlanningPolicy":
        from .latent_planner import LatentPlanningPolicy
        return LatentPlanningPolicy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
