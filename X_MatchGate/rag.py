from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np

EmbedFn = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class RAGFilterResult:
    chunks: list[str]
    indices: list[int]
    pruned_pct: float
    used_fallback: bool


class XMatchRAGFilter:
    """Stateful pre-prefill chunk gate using L1 fade, L3 capacity, and L2 signatures."""

    def __init__(
        self,
        embed_fn: EmbedFn | None = None,
        fade: float = 0.85,
        capacity: float = 0.35,
        tol: float = 0.25,
        alpha: float = 0.35,
        min_keep: int = 2,
        max_keep: int = 8,
        max_state: int = 256,
        seed: int = 42,
    ):
        if min_keep < 1 or max_keep < min_keep:
            raise ValueError("Require 1 <= min_keep <= max_keep")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("Require 0.0 <= alpha <= 1.0")
        self.embed_fn = embed_fn
        self.fade = float(fade)
        self.capacity = float(capacity)
        self.tol = float(tol)
        self.alpha = float(alpha)
        self.min_keep = int(min_keep)
        self.max_keep = int(max_keep)
        self.max_state = max(1, int(max_state))
        self._seed = int(seed)
        self._proj: np.ndarray | None = None
        self._salience: dict[str, float] = {}

    def _normalize(self, vecs: np.ndarray) -> np.ndarray:
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)

    def _project(self, vecs: np.ndarray) -> np.ndarray:
        dim = vecs.shape[-1]
        if self._proj is None or self._proj.shape[0] != dim:
            rng = np.random.default_rng(self._seed)
            proj = rng.standard_normal((dim, 2)).astype(np.float32)
            proj /= np.maximum(np.linalg.norm(proj, axis=0, keepdims=True), 1e-8)
            self._proj = proj
        return vecs @ self._proj

    def _trim_state(self) -> None:
        if len(self._salience) <= self.max_state:
            return
        overflow = len(self._salience) - self.max_state
        coldest = sorted(self._salience, key=self._salience.__getitem__)[:overflow]
        for cid in coldest:
            del self._salience[cid]

    def select(
        self,
        query: str | None,
        chunks: Sequence[str],
        chunk_ids: Sequence[str] | None = None,
        query_vec: np.ndarray | None = None,
        chunk_vecs: np.ndarray | None = None,
    ) -> RAGFilterResult:
        total = len(chunks)
        if total == 0:
            return RAGFilterResult([], [], 0.0, False)

        ids = list(chunk_ids) if chunk_ids is not None else [str(i) for i in range(total)]
        if len(ids) != total:
            raise ValueError("chunk_ids length must match chunks length")

        if query_vec is None:
            if self.embed_fn is None or query is None:
                raise ValueError("Pass query_vec or provide query + embed_fn")
            q_vec = self._normalize(self.embed_fn([query]))[0]
        else:
            q_vec = self._normalize(query_vec)

        if chunk_vecs is None:
            if self.embed_fn is None:
                raise ValueError("Pass chunk_vecs or provide embed_fn")
            c_vecs = self._normalize(self.embed_fn(chunks))
        else:
            c_vecs = self._normalize(chunk_vecs)

        if c_vecs.shape[0] != total:
            raise ValueError("chunk_vecs rows must match chunks length")

        for cid in list(self._salience):
            self._salience[cid] *= self.fade

        raw_align = np.clip(c_vecs @ q_vec, 0.0, 1.0)
        sal = np.empty(total, dtype=np.float32)
        for i, cid in enumerate(ids):
            prev = self._salience.get(cid, 0.0)
            blended = self.fade * prev + (1.0 - self.fade) * float(raw_align[i])
            eff = max(blended, float(raw_align[i]))
            self._salience[cid] = eff
            sal[i] = eff

        target_min = min(self.min_keep, total)
        l3_idx = np.where(sal > self.capacity)[0]
        used_fallback = False
        if len(l3_idx) < target_min:
            l3_idx = np.arange(total)
            used_fallback = True

        q_sig = self._project(q_vec)
        c_sigs = self._project(c_vecs[l3_idx])
        l2_mask = (
            (np.abs(c_sigs[:, 0] - q_sig[0]) < self.tol)
            & (np.abs(c_sigs[:, 1] - q_sig[1]) < self.tol)
        )
        cand_idx = l3_idx[l2_mask]

        if len(cand_idx) < target_min:
            used_fallback = True
            cand_idx = l3_idx

        rank_scores = (
            (1.0 - self.alpha) * raw_align[cand_idx] + self.alpha * sal[cand_idx]
        )
        top_local = np.argsort(rank_scores)[::-1][: min(self.max_keep, len(cand_idx))]
        chosen = sorted(int(cand_idx[i]) for i in top_local)

        for idx in chosen:
            self._salience[ids[idx]] = min(1.0, self._salience[ids[idx]] + 0.15)
        self._trim_state()

        pruned_pct = (1.0 - len(chosen) / total) * 100.0
        return RAGFilterResult(
            chunks=[chunks[i] for i in chosen],
            indices=chosen,
            pruned_pct=pruned_pct,
            used_fallback=used_fallback,
        )

    def reset(self) -> None:
        self._salience.clear()
