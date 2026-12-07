"""Wall-clock/session management for finite-runtime environments (Kaggle sessions, Colab).

The trainer polls ``should_stop()``; when it returns True the trainer writes a checkpoint at the next
optimizer-step boundary and exits with ``EXIT_PAUSED`` so that an orchestrator/notebook can re-launch
with ``resume``.  SIGTERM/SIGINT also request a graceful stop; a SECOND signal aborts at once (``KeyboardInterrupt``) for a job that does not reach its
next step boundary.  ``restore_signal_handlers`` puts the previous handlers back (a CLI run inside a test process or a notebook must not leave
its handlers behind).
"""
from __future__ import annotations

import signal
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

EXIT_DONE = 0
EXIT_FAILED = 1
EXIT_PAUSED = 75    # EX_TEMPFAIL: "run me again with resume"


@dataclass
class SessionManager:
    max_seconds: Optional[float] = None          # e.g. 12h*3600 for a Kaggle GPU session
    safety_margin_s: float = 20 * 60             # stop this long before the wall (final checkpoint + upload time)
    clock: Callable[[], float] = time.monotonic
    start: float = field(default=0.0)
    _flag: bool = False
    _stop_reason: str = ""
    _previous: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        self.start = self.clock()

    def install_signal_handlers(self) -> None:
        def _h(signum, _frame):
            if self._flag and self._stop_reason.startswith("signal"):
                self.restore_signal_handlers()                                  # the second signal means "now": no more waiting for a step boundary
                raise KeyboardInterrupt(f"second signal {signum}: aborting without a clean pause (the last checkpoint is intact)")
            self._flag = True
            self._stop_reason = f"signal {signum}"
        for s in (signal.SIGTERM, signal.SIGINT):
            try:
                old = signal.signal(s, _h)
                self._previous.setdefault(s, old)
            except ValueError:   # not in main thread (notebooks) — ignore
                pass

    def restore_signal_handlers(self) -> None:
        for s, old in list(self._previous.items()):
            try:
                signal.signal(s, old if old is not None else signal.SIG_DFL)
            except (ValueError, TypeError):
                pass
        self._previous.clear()

    def request_stop(self, reason: str = "requested") -> None:
        self._flag, self._stop_reason = True, reason

    @property
    def elapsed(self) -> float:
        return self.clock() - self.start

    def remaining(self) -> Optional[float]:
        return None if self.max_seconds is None else self.max_seconds - self.elapsed

    def should_stop(self) -> bool:
        if self._flag:
            return True
        if self.max_seconds is not None and self.elapsed >= self.max_seconds - self.safety_margin_s:
            self._stop_reason = "session time budget reached"
            return True
        return False

    @property
    def reason(self) -> str:
        return self._stop_reason
