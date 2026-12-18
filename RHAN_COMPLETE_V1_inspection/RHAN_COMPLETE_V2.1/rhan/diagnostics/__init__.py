"""Diagnostics and environment checks (WP04)."""

from .doctor import (  # noqa: F401
    run_doctor,
    run_checks,
    collect_checks,
    doctor_main,
)

__all__ = ["run_doctor", "run_checks", "collect_checks", "doctor_main"]
