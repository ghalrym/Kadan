"""Unit tests for how long the Work sidecar outlives the Kadan app."""

from __future__ import annotations

from kadan.work.lifetime import SidecarLifetime


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make():
    clock = Clock()
    return clock, SidecarLifetime("instance", clock=clock)


def test_owned_sidecar_stays_while_the_app_renews():
    clock, lifetime = make()
    for _ in range(100):
        clock.now += SidecarLifetime.LEASE_SECONDS - 1
        lifetime.renew()
        assert lifetime.should_exit(0) is False
        assert lifetime.state == "owned"
        assert lifetime.accepting_runs is True


def test_idle_sidecar_exits_after_the_grace_period_without_the_app():
    clock, lifetime = make()
    clock.now += SidecarLifetime.LEASE_SECONDS
    assert lifetime.should_exit(0) is False
    assert lifetime.state == "unowned"
    assert lifetime.accepting_runs is False
    clock.now += SidecarLifetime.IDLE_GRACE_SECONDS - 1
    assert lifetime.should_exit(0) is False
    clock.now += 1
    assert lifetime.should_exit(0) is True


def test_running_turn_finishes_before_an_unowned_sidecar_exits():
    clock, lifetime = make()
    clock.now += SidecarLifetime.LEASE_SECONDS
    assert lifetime.should_exit(1) is False
    clock.now += SidecarLifetime.IDLE_GRACE_SECONDS * 5
    assert lifetime.should_exit(1) is False
    # The turn finished well past the idle grace period, so nothing is left to wait for.
    assert lifetime.should_exit(0) is True


def test_stuck_turn_cannot_keep_an_unowned_sidecar_alive():
    clock, lifetime = make()
    clock.now += SidecarLifetime.LEASE_SECONDS
    assert lifetime.should_exit(1) is False
    clock.now += SidecarLifetime.TURN_LIMIT_SECONDS - 1
    assert lifetime.should_exit(1) is False
    clock.now += 1
    assert lifetime.should_exit(1) is True


def test_returning_app_takes_the_sidecar_back():
    clock, lifetime = make()
    clock.now += SidecarLifetime.LEASE_SECONDS + 20
    assert lifetime.should_exit(1) is False
    assert lifetime.accepting_runs is False
    lifetime.renew()
    assert lifetime.should_exit(1) is False
    assert lifetime.state == "owned"
    assert lifetime.accepting_runs is True
    # A later lapse gets a full grace period of its own.
    clock.now += SidecarLifetime.LEASE_SECONDS
    assert lifetime.should_exit(0) is False
    clock.now += SidecarLifetime.IDLE_GRACE_SECONDS - 1
    assert lifetime.should_exit(0) is False


def test_clock_jump_while_asleep_still_gives_the_app_time_to_renew():
    clock, lifetime = make()
    clock.now += 8 * 60 * 60
    assert lifetime.should_exit(0) is False
    clock.now += 5
    lifetime.renew()
    assert lifetime.should_exit(0) is False
    assert lifetime.state == "owned"


def test_retiring_sidecar_exits_as_soon_as_it_is_idle_even_with_an_owner():
    clock, lifetime = make()
    lifetime.retire()
    assert lifetime.state == "retiring"
    assert lifetime.accepting_runs is False
    lifetime.renew()
    assert lifetime.accepting_runs is False
    assert lifetime.should_exit(1) is False
    clock.now += SidecarLifetime.TURN_LIMIT_SECONDS - 1
    lifetime.renew()
    assert lifetime.should_exit(1) is False
    assert lifetime.should_exit(0) is True


def test_retiring_sidecar_stops_a_turn_that_passes_the_limit():
    clock, lifetime = make()
    lifetime.retire()
    clock.now += SidecarLifetime.TURN_LIMIT_SECONDS
    lifetime.renew()
    assert lifetime.should_exit(1) is True


def test_quitting_stops_the_sidecar_at_once():
    _, lifetime = make()
    lifetime.stop()
    assert lifetime.state == "stopping"
    assert lifetime.accepting_runs is False
    assert lifetime.should_exit(3) is True
