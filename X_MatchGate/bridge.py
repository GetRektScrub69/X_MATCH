from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .state_engine import WORMBlockStore

@dataclass(frozen=True)
class StraddlingPacket:
    source_clade: str
    target_clade: str
    coprime_residue: tuple[int, int, int]
    invariant_coords: np.ndarray
    integrity_tag: str
    slot_id: str

@dataclass(frozen=True)
class BridgeMatchResult:
    matched_indices: list[int]
    scores: list[float]
    bytes_transferred: int
    bandwidth_saved_pct: float

class BoundaryBridge:
    """Translates context & query vectors across mismatched embedding spaces via shared anchors."""

    def __init__(
        self,
        clade_a_name: str = "Clade_A",
        clade_b_name: str = "Clade_B",
        primes: tuple[int, int, int] = (17, 19, 23),
        seed: int = 2026,
        worm_path: str | Path | None = None,
        worm_fsync: bool = True,
    ):
        self.clade_a = str(clade_a_name)
        self.clade_b = str(clade_b_name)
        self.primes = (int(primes[0]), int(primes[1]), int(primes[2]))
        self.seed = int(seed)

        self._anchors_a: np.ndarray | None = None
        self._anchors_b: np.ndarray | None = None
        self._tick = 0
        self.worm_store = WORMBlockStore(path=worm_path, fsync=worm_fsync)

    @staticmethod
    def _normalize(vecs: np.ndarray) -> np.ndarray:
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)

    def calibrate(self, parallel_vecs_a: np.ndarray, parallel_vecs_b: np.ndarray) -> int:
        A = self._normalize(parallel_vecs_a)
        B = self._normalize(parallel_vecs_b)
        if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[0] or A.shape[0] < 4:
            raise ValueError("Require matching 2D anchor matrices with K >= 4 rows")
        self._anchors_a = np.ascontiguousarray(A)
        self._anchors_b = np.ascontiguousarray(B)
        return A.shape[0]

    def _relational_invariant(self, vec: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        u = self._normalize(vec).reshape(-1)
        if u.shape[0] != anchors.shape[1]:
            raise ValueError(f"Expected dim {anchors.shape[1]}, got {u.shape[0]}")
        coords = anchors @ u
        return self._normalize(coords)

    def _tag(self, residue: tuple[int, int, int], slot_id: str, coords: np.ndarray) -> str:
        raw = f"{self.seed}|{residue}|{slot_id}|{np.round(coords, 4).tobytes().hex()}".encode("utf-8")
        return hashlib.blake2b(raw, digest_size=8).hexdigest()

    def emit_straddling_packet(
        self,
        vec: np.ndarray,
        from_clade: str,
        slot_id: str = "query",
    ) -> StraddlingPacket:
        if self._anchors_a is None or self._anchors_b is None:
            raise RuntimeError("Call calibrate(parallel_vecs_a, parallel_vecs_b) first")

        if from_clade == self.clade_a:
            anchors = self._anchors_a
            target = self.clade_b
        elif from_clade == self.clade_b:
            anchors = self._anchors_b
            target = self.clade_a
        else:
            raise ValueError(f"Unknown clade '{from_clade}'")

        t = self._tick
        self._tick += 1
        residue = (t % self.primes[0], t % self.primes[1], t % self.primes[2])
        inv = self._relational_invariant(vec, anchors)
        tag = self._tag(residue, slot_id, inv)

        self.worm_store.append_extent(
            event_type="BOUNDARY_STRADDLE_EMIT",
            prime_modulus=self.primes[2],
            payload={"from": from_clade, "to": target, "slot": slot_id, "k": int(len(inv))},
        )
        return StraddlingPacket(
            source_clade=from_clade,
            target_clade=target,
            coprime_residue=residue,
            invariant_coords=inv,
            integrity_tag=tag,
            slot_id=slot_id,
        )

    def receive_and_match(
        self,
        packet: StraddlingPacket,
        target_corpus_vecs: np.ndarray,
        top_k: int = 5,
        raw_text_bytes_est: int = 1024,
    ) -> BridgeMatchResult:
        if self._anchors_a is None or self._anchors_b is None:
            raise RuntimeError("Call calibrate() first")
        if packet.integrity_tag != self._tag(packet.coprime_residue, packet.slot_id, packet.invariant_coords):
            raise ValueError("Boundary packet integrity tag mismatch")

        target_anchors = self._anchors_b if packet.target_clade == self.clade_b else self._anchors_a
        V_target = self._normalize(target_corpus_vecs)

        target_invariants = self._normalize(V_target @ target_anchors.T)
        scores = target_invariants @ packet.invariant_coords

        k = min(max(1, int(top_k)), len(scores))
        top_idx = [int(i) for i in np.argsort(scores)[::-1][:k]]
        top_scores = [float(scores[i]) for i in top_idx]

        pkt_bytes = packet.invariant_coords.nbytes + 32
        saved_pct = max(0.0, (1.0 - pkt_bytes / max(1, int(raw_text_bytes_est))) * 100.0)
        return BridgeMatchResult(
            matched_indices=top_idx,
            scores=top_scores,
            bytes_transferred=pkt_bytes,
            bandwidth_saved_pct=round(saved_pct, 2),
        )
