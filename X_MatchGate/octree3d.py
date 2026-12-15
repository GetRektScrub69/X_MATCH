from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class OctreeStepResult:
    tick: int
    coarse_blocks_checked: int
    coarse_blocks_active: int
    fine_voxels_evaluated: int
    active_voxels: int
    eval_reduction_pct: float

class SparseOctreeXMatchGate:
    """Two-tier coarse-to-fine Octree 3D phase-strain gate with 1:1 co-moving carrier."""

    def __init__(
        self,
        grid_size: int = 32,
        block_size: int = 8,
        omega: float = 0.25,
        fade: float = 0.85,
        coarse_tol: float = 0.14,
        fine_tol: float = 0.18,
    ):
        if grid_size < 2 or block_size < 1 or grid_size % block_size != 0:
            raise ValueError("Require grid_size divisible by block_size >= 1")
        self.grid_size = int(grid_size)
        self.block_size = int(block_size)
        self.coarse_dim = self.grid_size // self.block_size
        self.omega = float(omega)
        self.fade = float(fade)
        self.coarse_tol = float(coarse_tol)
        self.fine_tol = float(fine_tol)

        self._tick = 0
        self._coarse_salience = np.zeros(
            (self.coarse_dim, self.coarse_dim, self.coarse_dim), dtype=np.float32
        )

    @staticmethod
    def _wrap_diff(field_phase: np.ndarray, carrier_phase: float) -> np.ndarray:
        diff = (field_phase - carrier_phase + math.pi) % (2.0 * math.pi) - math.pi
        return np.abs(diff)

    def step(self, field_phase: np.ndarray) -> tuple[np.ndarray, OctreeStepResult]:
        arr = np.asarray(field_phase, dtype=np.float32)
        expected_shape = (self.grid_size, self.grid_size, self.grid_size)
        if arr.shape != expected_shape:
            raise ValueError(f"Expected shape {expected_shape}, got {arr.shape}")

        t = self._tick
        self._tick += 1
        carrier = (self.omega * t) % (2.0 * math.pi)
        total_voxels = self.grid_size ** 3
        b = self.block_size
        c = self.coarse_dim

        # Level 0: coarse macro-block peak strain evaluation
        reshaped = arr.reshape(c, b, c, b, c, b)
        block_diff = self._wrap_diff(reshaped, carrier)
        coarse_peak = block_diff.max(axis=(1, 3, 5))

        self._coarse_salience = self.fade * self._coarse_salience + (1.0 - self.fade) * coarse_peak
        eff_coarse = np.maximum(self._coarse_salience, coarse_peak)

        active_block_coords = np.argwhere(eff_coarse > self.coarse_tol)
        coarse_active_count = int(len(active_block_coords))

        # Level 1: fine voxel evaluation only inside active macro-blocks
        fine_mask = np.zeros(expected_shape, dtype=bool)
        fine_evals = 0

        for bx, by, bz in active_block_coords:
            xs, xe = int(bx) * b, (int(bx) + 1) * b
            ys, ye = int(by) * b, (int(by) + 1) * b
            zs, ze = int(bz) * b, (int(bz) + 1) * b
            sub_diff = self._wrap_diff(arr[xs:xe, ys:ye, zs:ze], carrier)
            fine_mask[xs:xe, ys:ye, zs:ze] = sub_diff > self.fine_tol
            fine_evals += b ** 3

        total_ops = (c ** 3) + fine_evals
        reduction_pct = (1.0 - total_ops / total_voxels) * 100.0

        res = OctreeStepResult(
            tick=t,
            coarse_blocks_checked=c ** 3,
            coarse_blocks_active=coarse_active_count,
            fine_voxels_evaluated=fine_evals,
            active_voxels=int(np.sum(fine_mask)),
            eval_reduction_pct=round(reduction_pct, 2),
        )
        return fine_mask, res

    def reset(self) -> None:
        self._tick = 0
        self._coarse_salience.fill(0.0)
