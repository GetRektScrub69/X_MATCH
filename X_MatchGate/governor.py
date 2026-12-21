from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from .state_engine import WORMBlockStore

@dataclass(frozen=True)
class GovernorDecision:
    tick: int
    admitted: bool
    refracted: bool
    horizon_locked: bool
    strain_mass: float
    dilation_factor: float
    recommended_delay_ms: float

class GravitationalRateGovernor:
    """Smooth carrier clock-dilation backpressure & refractive load governor."""

    def __init__(
        self,
        base_delay_ms: float = 5.0,
        fade: float = 0.90,
        capacity_mass: float = 10.0,
        g_coupling: float = 0.45,
        worm_path: str | Path | None = None,
        worm_fsync: bool = True,
    ):
        if base_delay_ms <= 0.0 or capacity_mass <= 0.0:
            raise ValueError("Require base_delay_ms > 0 and capacity_mass > 0")
        self.base_delay_ms = float(base_delay_ms)
        self.fade = float(fade)
        self.capacity_mass = float(capacity_mass)
        self.g_coupling = float(g_coupling)

        self._tick = 0
        self._strain_mass = 0.0
        self.admitted_count = 0
        self.refracted_count = 0
        self.horizon_wraps = 0
        self.worm_store = WORMBlockStore(path=worm_path, fsync=worm_fsync)

    @property
    def strain_mass(self) -> float:
        return self._strain_mass

    def _gravitational_potential_ratio(self) -> float:
        raw_ratio = (2.0 * self.g_coupling * self._strain_mass) / self.capacity_mass
        return min(0.96, max(0.0, raw_ratio))

    def step(
        self,
        load_units: float = 1.0,
        priority: float = 0.5,
        drain_units: float = 0.85,
    ) -> GovernorDecision:
        t = self._tick
        self._tick += 1

        self._strain_mass = max(0.0, self.fade * self._strain_mass - float(drain_units))

        pot = self._gravitational_potential_ratio()
        dilation = 1.0 / math.sqrt(1.0 - pot)
        delay_ms = round(self.base_delay_ms * dilation, 3)

        if pot >= 0.92:
            self.horizon_wraps += 1
            self.worm_store.append_extent(
                event_type="GRAV_HORIZON_WRAP",
                prime_modulus=47,
                payload={"tick": t, "mass": round(self._strain_mass, 3), "dilation": round(dilation, 2)},
            )
            return GovernorDecision(
                tick=t,
                admitted=False,
                refracted=False,
                horizon_locked=True,
                strain_mass=round(self._strain_mass, 4),
                dilation_factor=round(dilation, 4),
                recommended_delay_ms=delay_ms,
            )

        refractive_barrier = 0.35 + 0.55 * pot
        if float(priority) < refractive_barrier and pot > 0.25:
            self.refracted_count += 1
            return GovernorDecision(
                tick=t,
                admitted=False,
                refracted=True,
                horizon_locked=False,
                strain_mass=round(self._strain_mass, 4),
                dilation_factor=round(dilation, 4),
                recommended_delay_ms=delay_ms,
            )

        self._strain_mass += max(0.0, float(load_units))
        self.admitted_count += 1
        new_pot = self._gravitational_potential_ratio()
        new_dilation = 1.0 / math.sqrt(1.0 - new_pot)

        return GovernorDecision(
            tick=t,
            admitted=True,
            refracted=False,
            horizon_locked=False,
            strain_mass=round(self._strain_mass, 4),
            dilation_factor=round(new_dilation, 4),
            recommended_delay_ms=round(self.base_delay_ms * new_dilation, 3),
        )

    def reset(self) -> None:
        self._tick = 0
        self._strain_mass = 0.0
        self.admitted_count = 0
        self.refracted_count = 0
        self.horizon_wraps = 0
