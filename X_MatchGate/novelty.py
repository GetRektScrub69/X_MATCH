from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from .state_engine import WORMBlockStore

class InverseXMatchGate:
    """Zero-shot novelty detector: suppresses learned RAM prototypes (Gate=0), fires on surprise (Gate=1)."""

    def __init__(
        self,
        dim: int,
        fade: float = 0.85,
        energy_thresh: float = 0.25,
        novelty_tol: float = 0.22,
        max_prototypes: int = 16,
        proj_dim: int = 4,
        worm_path: str | Path | None = None,
        worm_fsync: bool = True,
        seed: int = 42,
    ):
        if proj_dim < 2:
            raise ValueError("Require proj_dim >= 2")
        self.dim = int(dim)
        self.fade = float(fade)
        self.energy_thresh = float(energy_thresh)
        self.novelty_tol = float(novelty_tol)
        self.max_prototypes = max(1, int(max_prototypes))
        self.proj_dim = int(proj_dim)

        rng = np.random.default_rng(seed)
        proj = rng.standard_normal((self.dim, self.proj_dim)).astype(np.float32)
        self._proj = proj / np.maximum(np.linalg.norm(proj, axis=0, keepdims=True), 1e-8)

        self._salience = 0.0
        self._prototypes: list[np.ndarray] = []
        self.worm_store = WORMBlockStore(path=worm_path, fsync=worm_fsync)

    @property
    def prototype_count(self) -> int:
        return len(self._prototypes)

    def _signature(self, vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        unit = arr / max(norm, 1e-8)
        return unit @ self._proj

    def observe(
        self,
        vec: np.ndarray,
        label: str = "",
        learn_if_warmup: bool = False,
    ) -> tuple[int, float]:
        arr = np.asarray(vec, dtype=np.float32)
        if arr.shape[-1] != self.dim:
            raise ValueError(f"Expected vector dim {self.dim}, got {arr.shape[-1]}")

        energy = min(1.0, float(np.linalg.norm(arr)) / math.sqrt(self.dim))
        self._salience = self.fade * self._salience + (1.0 - self.fade) * energy
        eff_energy = max(self._salience, energy)
        sig = self._signature(arr)

        if learn_if_warmup:
            if not any(np.max(np.abs(sig - p)) < self.novelty_tol for p in self._prototypes):
                if len(self._prototypes) >= self.max_prototypes:
                    self._prototypes.pop(0)
                self._prototypes.append(sig)
            return 0, 0.0

        if eff_energy < self.energy_thresh:
            return 0, 0.0

        if not self._prototypes:
            min_dist = 1.0
        else:
            min_dist = min(float(np.max(np.abs(sig - p))) for p in self._prototypes)

        is_novel = int(min_dist >= self.novelty_tol)
        if is_novel == 1:
            self.worm_store.append_extent(
                event_type="NOVELTY_SURPRISE",
                prime_modulus=29,
                payload={
                    "label": label,
                    "energy": round(eff_energy, 4),
                    "dist": round(min_dist, 4),
                },
            )
        return is_novel, min_dist

    def reset(self) -> None:
        self._salience = 0.0
        self._prototypes.clear()
