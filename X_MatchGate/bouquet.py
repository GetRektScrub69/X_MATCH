from __future__ import annotations

from dataclasses import dataclass
import numpy as np

__all__ = [
    "BouquetQueryResult",
    "BouquetShardRouter",
    "ElasticQueryResult",
    "ElasticCapManager",
]


@dataclass(frozen=True)
class BouquetQueryResult:
    """Result from routing a query through the central X_MATCH bouquet nexus O."""

    lobe_ids: list[str]
    indices: np.ndarray
    scores: np.ndarray
    nexus_ops: int
    lobe_ops: int
    total_ops: int
    ops_saved_pct: float
    bridged_lobe_id: str | None = None


class BouquetShardRouter:
    """Pinched Hourglass Bouquet Router (V_{k=1}^N S^2_k) anchored at central nexus O.

    Derived from Section 3.3 (Pinched Clade Bouquet & Central Nexus Topology):
    - Keeps N tenant/domain shards strictly isolated in separate spherical lobes.
    - Routes queries through a single central O(1) nexus hub O, probing only
      the top resonant lobe(s) with 0.00% leakage into unprobed shards.
    - Supports antipodal hourglass pairing (`pair_hourglass`) so querying Lobe A
      can optionally retrieve its entangled partner Lobe B across waist O.
    """

    def __init__(self, dim: int, coprime_primes: tuple[int, ...] = (17, 19, 23, 29, 31)):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.primes = tuple(int(p) for p in coprime_primes)
        self._lobes: dict[str, np.ndarray] = {}
        self._centroids: dict[str, np.ndarray] = {}
        self._residues: dict[str, tuple[int, ...]] = {}
        self._pairs: dict[str, str] = {}

    @property
    def num_lobes(self) -> int:
        return len(self._lobes)

    @property
    def total_vectors(self) -> int:
        return sum(v.shape[0] for v in self._lobes.values())

    @staticmethod
    def _normalize(vecs: np.ndarray) -> np.ndarray:
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            n = float(np.linalg.norm(arr))
            return arr / (n if n > 1e-12 else 1.0)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return arr / norms

    def register_lobe(self, lobe_id: str, vectors: np.ndarray) -> tuple[int, ...]:
        """Attaches an isolated spherical shard lobe to the central X_MATCH nexus O."""
        normed = self._normalize(vectors)
        if normed.ndim != 2 or normed.shape[1] != self.dim:
            raise ValueError(f"Expected shape (M, {self.dim}), got {normed.shape}")
        idx = len(self._lobes)
        residue = tuple((idx + 1) % p for p in self.primes)
        centroid = self._normalize(np.mean(normed, axis=0))

        self._lobes[lobe_id] = normed
        self._centroids[lobe_id] = centroid
        self._residues[lobe_id] = residue
        return residue

    def pair_hourglass(self, lobe_a: str, lobe_b: str) -> None:
        """Links two antipodal lobes into a symmetric hourglass across nexus O."""
        if lobe_a not in self._lobes or lobe_b not in self._lobes:
            raise KeyError("Both lobes must be registered before pairing")
        self._pairs[lobe_a] = lobe_b
        self._pairs[lobe_b] = lobe_a

    def query(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        probe_lobes: int = 1,
        allowed_lobes: set[str] | None = None,
        include_paired: bool = False,
    ) -> BouquetQueryResult:
        """Routes query through central nexus O into resonant lobe(s) with zero cross-talk."""
        if not self._lobes:
            raise RuntimeError("No lobes attached to BouquetShardRouter")

        q = self._normalize(query_vec)
        candidates = [
            lid
            for lid in self._lobes.keys()
            if allowed_lobes is None or lid in allowed_lobes
        ]
        if not candidates:
            raise ValueError("No eligible lobes match allowed_lobes filter")

        centroid_mat = np.stack([self._centroids[lid] for lid in candidates], axis=0)
        nexus_scores = centroid_mat @ q
        nexus_ops = len(candidates)

        k_probe = max(1, min(int(probe_lobes), len(candidates)))
        top_lobe_idx = np.argsort(nexus_scores)[::-1][:k_probe]
        selected_lobes = [candidates[int(i)] for i in top_lobe_idx]

        bridged_id: str | None = None
        if include_paired and len(selected_lobes) == 1:
            partner = self._pairs.get(selected_lobes[0])
            if partner is not None and (allowed_lobes is None or partner in allowed_lobes):
                if partner not in selected_lobes:
                    selected_lobes.append(partner)
                    bridged_id = partner

        all_lobe_labels: list[str] = []
        all_indices: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        lobe_ops = 0

        for lid in selected_lobes:
            shard = self._lobes[lid]
            scores = shard @ q
            lobe_ops += shard.shape[0]
            k_local = min(int(top_k), shard.shape[0])
            local_top = np.argsort(scores)[::-1][:k_local]
            all_lobe_labels.extend([lid] * k_local)
            all_indices.append(local_top)
            all_scores.append(scores[local_top])

        cat_idx = np.concatenate(all_indices)
        cat_scores = np.concatenate(all_scores)
        order = np.argsort(cat_scores)[::-1][: int(top_k)]

        total_ops = nexus_ops + lobe_ops
        dense_ops = self.total_vectors
        saved_pct = max(0.0, (1.0 - total_ops / max(1, dense_ops)) * 100.0)

        return BouquetQueryResult(
            lobe_ids=[all_lobe_labels[int(i)] for i in order],
            indices=cat_idx[order],
            scores=cat_scores[order],
            nexus_ops=nexus_ops,
            lobe_ops=lobe_ops,
            total_ops=total_ops,
            ops_saved_pct=round(saved_pct, 2),
            bridged_lobe_id=bridged_id,
        )


@dataclass(frozen=True)
class ElasticQueryResult:
    """Result from querying an auto-expanding spherical cap manifold."""

    indices: np.ndarray
    scores: np.ndarray
    active_caps: int
    probed_caps: int
    evaluated_vectors: int
    ops_saved_pct: float
    nucleation_events: int


class ElasticCapManager:
    """Dynamic Clade-Nucleating Spherical Index (Derived from Section 3.4).

    Maintains a bounded unit cap capacity `a0` (max vectors per spherical cap).
    Whenever streaming insertions push a cap over `a0`, the central nexus O
    nucleates a new geodesic lobe and bisects the overloaded cap locally via
    2-means spherical splitting—expanding the enveloping horizon R(t) ~ sqrt(N(t))
    without full-corpus re-indexing.
    """

    def __init__(self, dim: int, cap_capacity_a0: int = 256):
        if dim <= 0 or cap_capacity_a0 < 8:
            raise ValueError("dim must be positive and cap_capacity_a0 >= 8")
        self.dim = int(dim)
        self.a0 = int(cap_capacity_a0)
        self._buf = np.empty((4096, self.dim), dtype=np.float32)
        self._count = 0
        self._cap_centroids: np.ndarray = np.empty((0, self.dim), dtype=np.float32)
        self._cap_members: list[np.ndarray] = []
        self._nucleation_events = 0

    @property
    def num_caps(self) -> int:
        return len(self._cap_members)

    @property
    def total_vectors(self) -> int:
        return self._count

    @property
    def nucleation_events(self) -> int:
        return self._nucleation_events

    @staticmethod
    def _normalize(vecs: np.ndarray) -> np.ndarray:
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            n = float(np.linalg.norm(arr))
            return arr / (n if n > 1e-12 else 1.0)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return arr / norms

    def _append_vec(self, vec: np.ndarray) -> int:
        if self._count >= self._buf.shape[0]:
            new_buf = np.empty((self._buf.shape[0] * 2, self.dim), dtype=np.float32)
            new_buf[: self._count] = self._buf
            self._buf = new_buf
        vid = self._count
        self._buf[vid] = vec
        self._count += 1
        return vid

    def _nucleate_split(self, cap_idx: int) -> None:
        member_ids = self._cap_members[cap_idx]
        if member_ids.shape[0] < 2:
            return
        mat = self._buf[member_ids]

        c0 = mat[0]
        c1 = mat[int(np.argmin(mat @ c0))]
        c0 = mat[int(np.argmin(mat @ c1))]

        for _ in range(3):
            mask0 = (mat @ c0) >= (mat @ c1)
            if np.all(mask0) or not np.any(mask0):
                mask0 = np.zeros(member_ids.shape[0], dtype=bool)
                mask0[: member_ids.shape[0] // 2] = True
            c0 = self._normalize(np.mean(mat[mask0], axis=0))
            c1 = self._normalize(np.mean(mat[~mask0], axis=0))

        mask0 = (mat @ c0) >= (mat @ c1)
        if np.all(mask0) or not np.any(mask0):
            mask0 = np.zeros(member_ids.shape[0], dtype=bool)
            mask0[: member_ids.shape[0] // 2] = True

        self._cap_centroids[cap_idx] = c0
        self._cap_members[cap_idx] = member_ids[mask0]
        self._cap_centroids = np.vstack([self._cap_centroids, c1[None, :]])
        self._cap_members.append(member_ids[~mask0])
        self._nucleation_events += 1

    def ingest(self, vectors: np.ndarray) -> int:
        """Streams new vectors into the expanding sphere, nucleating caps as density > a0."""
        normed = self._normalize(vectors)
        if normed.ndim == 1:
            normed = normed[None, :]
        if normed.shape[1] != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {normed.shape[1]}")

        for vec in normed:
            vid = self._append_vec(vec)
            if self.num_caps == 0:
                self._cap_centroids = vec[None, :].copy()
                self._cap_members.append(np.array([vid], dtype=np.int64))
                continue

            best_cap = int(np.argmax(self._cap_centroids @ vec))
             self._cap_members[best_cap] = np.append(self._cap_members[best_cap], vid)

            m_count = self._cap_members[best_cap].shape[0]
            updated = (
                self._cap_centroids[best_cap] * ((m_count - 1) / m_count)
                + vec * (1.0 / m_count)
            )
            self._cap_centroids[best_cap] = self._normalize(updated)

            if m_count > self.a0:
                self._nucleate_split(best_cap)

        return self.num_caps

    def query(
        self, query_vec: np.ndarray, top_k: int = 10, probe_caps: int = 8
    ) -> ElasticQueryResult:
        if self._count == 0:
            raise RuntimeError("Index is empty")
        q = self._normalize(query_vec)
        cap_scores = self._cap_centroids @ q
        k_caps = max(1, min(int(probe_caps), self.num_caps))
        chosen_caps = np.argpartition(cap_scores, -k_caps)[-k_caps:]

        cand_ids = np.concatenate([self._cap_members[int(c)] for c in chosen_caps])
        scores = self._buf[cand_ids] @ q
        k_out = min(int(top_k), cand_ids.shape[0])
        top_local = np.argpartition(scores, -k_out)[-k_out:]
        top_local = top_local[np.argsort(scores[top_local])[::-1]]

        total_evals = self.num_caps + cand_ids.shape[0]
        saved_pct = max(0.0, (1.0 - total_evals / max(1, self._count)) * 100.0)

        return ElasticQueryResult(
            indices=cand_ids[top_local],
            scores=scores[top_local],
            active_caps=self.num_caps,
            probed_caps=k_caps,
            evaluated_vectors=int(cand_ids.shape[0]),
            ops_saved_pct=round(saved_pct, 2),
            nucleation_events=self._nucleation_events,
        )
