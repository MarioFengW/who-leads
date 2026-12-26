"""GUI-free helpers of demo app v2: key state and real-time pacing. The game itself (keyboard
driver, session, policies, maps) is `demo3d.py`, shared with v1 and unchanged."""

from __future__ import annotations

from collections.abc import Callable

STEP_S = 0.04  # one policy decision


class KeyTracker:
    """Which keys are down, without X11's auto-repeat.

    A held key arrives as release + press pairs with the same time stamp. A release therefore
    counts only when no such press follows within `wait_ms`, and `on_press` runs once per real key
    press. `t` is the event's time stamp (ms): real taps that queued up while a map was loading are
    apart in it, although they are handled together. `after(ms, f)` and `cancel(id)` are tkinter's
    timers.
    """

    def __init__(self, after: Callable, cancel: Callable, on_press: Callable[[str], None],
                 wait_ms: int = 8):
        self.after, self.cancel, self.on_press, self.wait_ms = after, cancel, on_press, wait_ms
        self.held: set[str] = set()
        self._pending: dict[str, object] = {}
        self._released: dict[str, int] = {}

    def press(self, key: str, t: int) -> None:
        if key in self._pending:
            self.cancel(self._pending.pop(key))
            if t - self._released[key] >= self.wait_ms:  # a new press, not a repeat
                self.on_press(key)
        elif key not in self.held:
            self.held.add(key)
            self.on_press(key)

    def release(self, key: str, t: int) -> None:
        if key in self.held and key not in self._pending:
            self._released[key] = t
            # two timers in a row: after a slow frame a press that already waits in the queue is
            # handled between them
            self._pending[key] = self.after(self.wait_ms, lambda: self._confirm(key))

    def _confirm(self, key: str) -> None:
        self._pending[key] = self.after(self.wait_ms, lambda: self._drop(key))

    def _drop(self, key: str) -> None:
        self._pending.pop(key, None)
        self.held.discard(key)

    def release_all(self) -> None:
        """The window lost the focus: the releases will not arrive."""
        for timer in self._pending.values():
            self.cancel(timer)
        self._pending.clear()
        self.held.clear()

    def down(self, *names: str) -> float:
        return float(any(n in self.held for n in names))


class Pacer:
    """How many 40 ms steps are due, so that game time follows the wall clock however long a frame
    takes to draw. More than `max_steps` behind, the game slows down instead of jumping."""

    def __init__(self, clock: Callable[[], float], max_steps: int = 5):
        self.clock, self.max_steps = clock, max_steps
        self.restart()

    def restart(self) -> None:
        """After a pause (loading a map or a policy): do not catch up."""
        self._last, self._owed = self.clock(), 0.0

    def due(self) -> int:
        now = self.clock()
        self._owed += now - self._last
        self._last = now
        n = int(self._owed / STEP_S + 1e-6)
        if n > self.max_steps:
            self._owed = 0.0
            return self.max_steps
        self._owed -= n * STEP_S
        return n

    def wait_ms(self) -> int:
        """Until the next step is due (at least 1, so that key events are handled)."""
        left = STEP_S - self._owed - (self.clock() - self._last)
        return max(1, round(1000 * left))
