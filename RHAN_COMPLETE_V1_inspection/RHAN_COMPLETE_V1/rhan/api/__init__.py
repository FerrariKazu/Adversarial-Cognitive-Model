"""Public inference API: ``RHANSystem`` / ``Session`` (single entry point over a finished run) and ``RecordFactory`` (provenance-bound evidence).

``RHANSystem`` is imported lazily so that the stage modules, which only need ``RecordFactory``, do not pull the whole inference stack."""
from .records import RecordFactory  # noqa: F401

__all__ = ["RecordFactory", "RHANSystem", "Session", "ViewSpec", "Perceiver", "SessionDecision", "Forecast", "PlanResult",
           "ReplayWorld", "DriveResult", "Revealed", "drive"]

_PIPELINE = {"RHANSystem", "Session", "ViewSpec", "Perceiver", "SessionDecision", "Forecast", "PlanResult"}
_REPLAY = {"ReplayWorld", "DriveResult", "Revealed", "drive"}


def __getattr__(name):
    if name in _PIPELINE:
        from . import pipeline
        return getattr(pipeline, name)
    if name in _REPLAY:
        from . import replay
        return getattr(replay, name)
    raise AttributeError(name)
