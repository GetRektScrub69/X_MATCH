from __future__ import annotations

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class SphericalSearchResult:
    indices: list[int]
    scores: list[float]
    active_caps: int
    total_caps: int
    vectors_evaluated: int
    ops_saved_pct: float

class SphericalXMatchGate:
    """Isotropic geodesic spherical-cap pruner for L2-normalized embeddings on S^(d-1)."""

    def __init__(
        self,
        dim: int,
        num_caps: int = 64,
        fade: float = 0.85,
        seed: int = 42,
    ):
        if dim < 2 or num_caps < 2:
            raise ValueError("Require dim >= 2 and num_caps >= 2")
        self.dim = int(dim)
        self.num_caps = int(num_caps)
        self.fade = float(fade)
        self._seed = int(seed)

        rng = np.random.default_rng(self._seed)
        raw = rng.standard_normal((self.num_caps, self.dim)).astype(np.float32)
        self.anchors = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-8)

        self._cap_buckets: list[np.ndarray] = []
        self._cap_vecs: list[np.ndarray] = []
        self._cap_radii: np.ndarray = np.zeros(self.num_caps, dtype=np.float32)
        self._cap_salience: np.ndarray = np.zeros(self.num_caps, dtype=np.float32)
        self._total_vectors: int = 0

    @staticmethod
    def _normalize(vecs: np.ndarray) -> np.ndarray:
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)

    def index(self, corpus_vecs: np.ndarray, fit_iters: int = 3) -> None:
        """Fits geodesic Voronoi poles onto S^(d-1) and partitions corpus vectors into spherical caps."""
        V = self._normalize(corpus_vecs)
        if V.ndim != 2 or V.shape[1] != self.dim:
            raise ValueError(f"Expected shape (N, {self.dim}), got {V.shape}")
        self._total_vectors = V.shape[0]
        if self._total_vectors == 0:
            return

        if fit_iters > 0:
            rng = np.random.default_rng(self._seed)
            n_poles = min(self.num_caps, self._total_vectors)
            init_idx = rng.choice(self._total_vectors, size=n_poles, replace=False)
            poles = V[init_idx].copy()
            for _ in range(int(fit_iters)):
                owner = np.argmax(V @ poles.T, axis=1)
                for c in range(n_poles):
                    members = V[owner == c]
                    if len(members) > 0:
                        mean_dir = members.mean(axis=0)
                        norm = float(np.linalg.norm(mean_dir))
                        if norm > 1e-8:
                            poles[c] = mean_dir / norm
            self.anchors = poles

        n_active_poles = len(self.anchors)
        sims = V @ self.anchors.T
        owner = np.argmax(sims, axis=1)
        owner_cos = np.clip(sims[np.arange(self._total_vectors), owner], -1.0, 1.0)
        owner_angles = np.arccos(owner_cos)

        self._cap_buckets = []
        self._cap_vecs = []
        self._cap_radii = np.zeros(n_active_poles, dtype=np.float32)
        self._cap_salience = np.zeros(n_active_poles, dtype=np.float32)

        for c in range(n_active_poles):
            idx = np.where(owner == c)[0]
            self._cap_buckets.append(idx)
            if len(idx) > 0:
                self._cap_vecs.append(np.ascontiguousarray(V[idx]))
                self._cap_radii[c] = float(np.max(owner_angles[idx]))
            else:
                self._cap_vecs.append(np.empty((0, self.dim), dtype=np.float32))
                self._cap_radii[c] = 0.0

    def query(
        self,
        query_vec: np.ndarray,
        top_k: int = 10,
        probe_caps: int = 12,
        salience_boost: float = 0.05,
    ) -> SphericalSearchResult:
        total_poles = len(self.anchors)
        if self._total_vectors == 0 or total_poles == 0:
            return SphericalSearchResult([], [], 0, total_poles, 0, 0.0)

        q = self._normalize(query_vec).reshape(self.dim)
        anchor_cos = np.clip(self.anchors @ q, -1.0, 1.0)

        self._cap_salience *= self.fade
        effective_score = anchor_cos + float(salience_boost) * self._cap_salience

        n_probe = min(max(1, int(probe_caps)), total_poles)
        active_cap_ids = np.argsort(effective_score)[::-1][:n_probe]
        self._cap_salience[active_cap_ids] = np.minimum(1.0, self._cap_salience[active_cap_ids] + 0.35)

        cand_indices_list = []
        cand_scores_list = []
        evals = 0

        for cid in active_cap_ids:
            c_vecs = self._cap_vecs[cid]
            if len(c_vecs) == 0:
                continue
            evals += len(c_vecs)
            cand_indices_list.append(self._cap_buckets[cid])
            cand_scores_list.append(c_vecs @ q)

        if not cand_indices_list:
            return SphericalSearchResult([], [], int(n_probe), total_poles, 0, 100.0)

        all_idx = np.concatenate(cand_indices_list)
        all_scores = np.concatenate(cand_scores_list)

        k = min(int(top_k), len(all_scores))
        top_local = np.argsort(all_scores)[::-1][:k]
        best_idx = [int(all_idx[i]) for i in top_local]
        best_scores = [float(all_scores[i]) for i in top_local]

        ops_saved = (1.0 - (evals + total_poles) / self._total_vectors) * 100.0
        return SphericalSearchResult(
            indices=best_idx,
            scores=best_scores,
            active_caps=int(n_probe),
            total_caps=total_poles,
            vectors_evaluated=evals,
            ops_saved_pct=round(max(0.0, ops_saved), 2),
        )

    def reset_salience(self) -> None:
        self._cap_salience.fill(0.0)
