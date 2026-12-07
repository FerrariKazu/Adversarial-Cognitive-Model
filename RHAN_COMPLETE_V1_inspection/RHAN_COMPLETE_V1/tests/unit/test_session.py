"""Session management for finite-runtime environments: the time budget, stop requests, and signal handling that must not leak out of the run."""
from __future__ import annotations

import signal
import threading

import pytest

from rhan.training.session import EXIT_DONE, EXIT_FAILED, EXIT_PAUSED, SessionManager


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_exit_codes_are_the_documented_ones():
    assert (EXIT_DONE, EXIT_FAILED, EXIT_PAUSED) == (0, 1, 75)


def test_without_a_budget_nothing_stops_the_session_until_asked():
    clock = FakeClock()
    s = SessionManager(clock=clock)
    clock.t += 10 ** 9
    assert not s.should_stop() and s.remaining() is None
    s.request_stop("because I said so")
    assert s.should_stop() and s.reason == "because I said so"


def test_the_budget_stops_the_session_one_safety_margin_before_the_wall():
    clock = FakeClock()
    s = SessionManager(max_seconds=5 * 3600, safety_margin_s=1200, clock=clock)
    assert s.elapsed == 0 and s.remaining() == 5 * 3600
    clock.t += 5 * 3600 - 1201
    assert not s.should_stop()
    clock.t += 1
    assert s.should_stop() and s.reason == "session time budget reached"
    assert s.remaining() == 1200, "it stops with exactly the safety margin left"


def test_a_margin_longer_than_the_budget_stops_immediately():
    s = SessionManager(max_seconds=60, safety_margin_s=1200, clock=FakeClock())
    assert s.should_stop(), "a 60 s session with a 20 min margin has no time to start anything"


def test_a_stop_request_is_sticky():
    s = SessionManager(clock=FakeClock())
    s.request_stop("first")
    assert s.should_stop() and s.should_stop()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_requests_a_clean_stop_and_the_previous_handler_comes_back(sig):
    before = signal.getsignal(sig)
    s = SessionManager(clock=FakeClock())
    s.install_signal_handlers()
    try:
        assert signal.getsignal(sig) not in (before, signal.SIG_DFL) or before is None
        assert not s.should_stop()
        signal.raise_signal(sig)
        assert s.should_stop() and s.reason == f"signal {int(sig)}"
    finally:
        s.restore_signal_handlers()
    assert signal.getsignal(sig) == before and signal.getsignal(signal.SIGTERM) is not None


def test_a_second_signal_aborts_instead_of_waiting_for_a_step_boundary_and_leaves_no_handler_behind():
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    s = SessionManager(clock=FakeClock())
    s.install_signal_handlers()
    try:
        signal.raise_signal(signal.SIGINT)
        assert s.should_stop()
        with pytest.raises(KeyboardInterrupt, match="second signal"):
            signal.raise_signal(signal.SIGTERM)
    finally:
        s.restore_signal_handlers()
    assert {sig: signal.getsignal(sig) for sig in before} == before, "handlers must be restored even when the second signal restored them already"


def test_a_stop_requested_by_the_program_is_not_mistaken_for_a_first_signal():
    s = SessionManager(clock=FakeClock())
    s.install_signal_handlers()
    try:
        s.request_stop("time budget")
        signal.raise_signal(signal.SIGTERM)                                             # the FIRST signal: flagged, not fatal
        assert s.reason == f"signal {int(signal.SIGTERM)}"
    finally:
        s.restore_signal_handlers()


def test_installing_twice_still_restores_the_original_handler():
    before = signal.getsignal(signal.SIGTERM)
    s = SessionManager(clock=FakeClock())
    s.install_signal_handlers()
    s.install_signal_handlers()
    s.restore_signal_handlers()
    assert signal.getsignal(signal.SIGTERM) == before


def test_installing_from_a_worker_thread_is_harmless():
    """Notebook kernels and DDP workers do not always run in the main thread: signal.signal() raises ValueError there and must be ignored."""
    s = SessionManager(clock=FakeClock())
    errors = []

    def work():
        try:
            s.install_signal_handlers()
            s.restore_signal_handlers()
        except BaseException as e:                                                          # noqa: BLE001 - the point is that nothing escapes
            errors.append(e)

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert not errors and not s._previous
