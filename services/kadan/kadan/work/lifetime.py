"""How long the local Work sidecar stays alive without the Kadan app.

The app renews a lease while it runs. When the lease lapses the sidecar is
unowned: it takes no new turns, lets a running turn finish, and then exits.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

LifetimeState = Literal["owned", "unowned", "retiring", "stopping"]


class SidecarLifetime:
    LEASE_SECONDS = 30.0
    IDLE_GRACE_SECONDS = 60.0
    TURN_LIMIT_SECONDS = 30 * 60.0
    CHECK_SECONDS = 2.0

    def __init__(
        self, instance_id: str, *, clock: Callable[[], float] = time.monotonic
    ):
        self.instance_id = instance_id
        self.clock = clock
        # Starting counts as a renewal so the app has time to send its first one.
        self.renewed_at = clock()
        self.unowned_since: float | None = None
        self.retiring_since: float | None = None
        self.stopping = False

    @property
    def state(self) -> LifetimeState:
        if self.stopping:
            return "stopping"
        if self.retiring_since is not None:
            return "retiring"
        if self.unowned_since is not None:
            return "unowned"
        return "owned"

    @property
    def accepting_runs(self) -> bool:
        return self.state == "owned"

    def renew(self) -> None:
        """The app is running. A sidecar that was left alone is owned again."""
        self.renewed_at = self.clock()
        self.unowned_since = None

    def retire(self) -> None:
        """A newer app wants a fresh sidecar once the running turn is done."""
        if self.retiring_since is None:
            self.retiring_since = self.clock()

    def stop(self) -> None:
        """The person quit Kadan."""
        self.stopping = True

    def should_exit(self, active_runs: int) -> bool:
        now = self.clock()
        if self.stopping:
            return True
        if now - self.renewed_at < self.LEASE_SECONDS:
            self.unowned_since = None
        elif self.unowned_since is None:
            # Count from when the lapse is noticed, so a clock that jumped while
            # the computer slept gives the app a full grace period to renew.
            self.unowned_since = now
        waits = [
            since
            for since in (self.retiring_since, self.unowned_since)
            if since is not None
        ]
        if not waits:
            return False
        waited = now - min(waits)
        if active_runs > 0:
            return waited >= self.TURN_LIMIT_SECONDS
        if self.retiring_since is not None:
            return True
        return waited >= self.IDLE_GRACE_SECONDS
