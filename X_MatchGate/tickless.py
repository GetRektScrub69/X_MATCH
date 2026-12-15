from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from .state_engine import WORMBlockStore

@dataclass(frozen=True)
class WakeEventResult:
    timestamp: float
    dt_slept: float
    gate: int
    salience: float
    next_cool_at: float | None

class TicklessXMatchScheduler:
    """Zero-polling event-driven X_MATCH gate using closed-form exponential decay."""

    def __init__(
        self,
        fade_per_tick: float = 0.85,
        tick_duration: float = 0.001,
        capacity: float = 0.35,
        discharge_on_fire: bool = True,
        worm_path: str | Path | None = None,
        worm_fsync: bool = True,
    ):
        if not (0.0 < fade_per_tick < 1.0):
            raise ValueError("Require 0.0 < fade_per_tick < 1.0")
        if tick_duration <= 0.0:
            raise ValueError("Require tick_duration > 0.0")

        self.fade = float(fade_per_tick)
        self.tick_duration = float(tick_duration)
        self.capacity = float(capacity)
        self.discharge_on_fire = bool(discharge_on_fire)

        self._salience = 0.0
        self._last_ts: float | None = None
        self.wakeups = 0
        self.fires = 0
        self.worm_store = WORMBlockStore(path=worm_path, fsync=worm_fsync)

    def peek_salience(self, timestamp: float) -> float:
        """Evaluates exact current salience at `timestamp` in O(1) without mutating state."""
        if self._last_ts is None or self._salience <= 0.0:
            return 0.0
        dt = max(0.0, float(timestamp) - self._last_ts)
        ticks_elapsed = dt / self.tick_duration
        return self._salience * (self.fade ** ticks_elapsed)

    def predict_cooldown_timestamp(self, from_ts: float, current_salience: float) -> float | None:
        """Analytical inverse decay: exact future timestamp when salience drops <= capacity."""
        if current_salience <= self.capacity:
            return None
        ticks_to_cool = math.log(self.capacity / current_salience) / math.log(self.fade)
        return float(from_ts) + ticks_to_cool * self.tick_duration

    def on_event(self, timestamp: float, signal: float, key: str = "") -> WakeEventResult:
        ts = float(timestamp)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError(f"Non-monotonic timestamp {ts} < {self._last_ts}")

        self.wakeups += 1
        dt_slept = 0.0 if self._last_ts is None else (ts - self._last_ts)
        decayed = self.peek_salience(ts)

        blended = self.fade * decayed + (1.0 - self.fade) * float(signal)
        eff = max(decayed, blended, float(signal))
        self._last_ts = ts

        if eff > self.capacity:
            self.fires += 1
            if key:
                self.worm_store.append_extent(
                    event_type="TICKLESS_WAKE_FIRE",
                    prime_modulus=31,
                    payload={"ts": round(ts, 6), "key": key, "salience": round(eff, 4)},
                )
            if self.discharge_on_fire:
                self._salience = 0.0
                cool_at = None
            else:
                self._salience = eff
                cool_at = self.predict_cooldown_timestamp(ts, eff)
            return WakeEventResult(ts, dt_slept, 1, eff, cool_at)

        self._salience = eff
        cool_at = self.predict_cooldown_timestamp(ts, eff)
        return WakeEventResult(ts, dt_slept, 0, eff, cool_at)

    def reset(self) -> None:
        self._salience = 0.0
        self._last_ts = None
        self.wakeups = 0
        self.fires = 0
