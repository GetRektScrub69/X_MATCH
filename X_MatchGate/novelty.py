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
        energy_thresh: float = 0.02,
        novelty_tol: float = 0.82,
        max_prototypes: int = 32,
        metric: str = "cosine",
        proj_dim: int = 8,
        worm_path: str | Path | None = None,
        worm_fsync: bool = True,
        seed: int = 42,
    ):
        if metric not in ("cosine", "proj"):
            raise ValueError("Require metric in ('cosine', 'proj')")
        if proj_dim < 2:
            raise ValueError("Require proj_dim >= 2")
        self.dim = int(dim)
        self.fade = float(fade)
        self.energy_thresh = float(energy_thresh)
        self.novelty_tol = float(novelty_tol)
        self.max_prototypes = max(1, int(max_prototypes))
        self.metric = metric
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

    def _encode(self, vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        unit = arr / max(norm, 1e-8)
        return unit if self.metric == "cosine" else (unit @ self._proj)

    def _min_distance(self, rep: np.ndarray) -> float:
        if not self._prototypes:
            return 1.0
        proto_mat = np.vstack(self._prototypes)
        if self.metric == "cosine":
            max_sim = float(np.max(proto_mat @ rep))
            return max(0.0, 1.0 - max_sim)
        return float(np.min(np.max(np.abs(proto_mat - rep), axis=1)))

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
        rep = self._encode(arr)

        if learn_if_warmup:
            dist = self._min_distance(rep)
            if dist >= (self.novelty_tol * 0.25) or not self._prototypes:
                if len(self._prototypes) >= self.max_prototypes:
                    self._prototypes.pop(0)
                self._prototypes.append(rep)
            return 0, 0.0

        if eff_energy < self.energy_thresh:
            return 0, 0.0

        min_dist = self._min_distance(rep)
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
