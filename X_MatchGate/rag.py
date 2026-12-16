from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Callable, Sequence
import numpy as np

EmbedFn = Callable[[Sequence[str]], np.ndarray]

@dataclass(frozen=True)
class RAGFilterResult:
    chunks: list[str]
    indices: list[int]
    pruned_pct: float
    used_fallback: bool
    active_group: str | None = None

class XMatchRAGFilter:
    """Stateful pre-prefill chunk gate with Layer-4 RAM group coupling & lateral inhibition."""

    def __init__(
        self,
        embed_fn: EmbedFn | None = None,
        fade: float = 0.85,
        capacity: float = 0.35,
        tol: float = 0.35,
        alpha: float = 0.40,
        group_boost: float = 0.35,
        shift_decay: float = 0.30,
        switch_sim_thresh: float = 0.55,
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
        self.group_boost = float(group_boost)
        self.shift_decay = float(shift_decay)
        self.switch_sim_thresh = float(switch_sim_thresh)
        self.min_keep = int(min_keep)
        self.max_keep = int(max_keep)
        self.max_state = max(1, int(max_state))
        self._seed = int(seed)
        self._proj: np.ndarray | None = None
        self._salience: dict[str, float] = {}
        self._active_group: str | None = None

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
        overflow = len(self._salience) - self.max_state
        if overflow <= 0:
            return
        coldest = heapq.nsmallest(overflow, self._salience.items(), key=lambda kv: kv[1])
        for cid, _ in coldest:
            del self._salience[cid]

    def select(
        self,
        query: str | None,
        chunks: Sequence[str],
        chunk_ids: Sequence[str] | None = None,
        group_ids: Sequence[str] | None = None,
        query_vec: np.ndarray | None = None,
        chunk_vecs: np.ndarray | None = None,
    ) -> RAGFilterResult:
        total = len(chunks)
        if total == 0:
            return RAGFilterResult([], [], 0.0, False, self._active_group)

        ids = list(chunk_ids) if chunk_ids is not None else [str(i) for i in range(total)]
        if len(ids) != total:
            raise ValueError("chunk_ids length must match chunks length")
        if group_ids is not None and len(group_ids) != total:
            raise ValueError("group_ids length must match chunks length")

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

        raw_align = np.clip(c_vecs @ q_vec, 0.0, 1.0)

        eff_alpha = self.alpha
        if group_ids is not None and self._active_group is not None:
            top_raw_idx = int(np.argmax(raw_align))
            if (
                group_ids[top_raw_idx] != self._active_group
                and float(raw_align[top_raw_idx]) > self.switch_sim_thresh
            ):
                eff_alpha = min(self.alpha, 0.25)

        for cid in list(self._salience):
            decayed = self._salience[cid] * self.fade
            if decayed < 0.02:
                del self._salience[cid]
            else:
                self._salience[cid] = decayed

        sal = raw_align.copy()
        if self._salience:
            for i, cid in enumerate(ids):
                prev = self._salience.get(cid)
                if prev is not None:
                    blended = self.fade * prev + (1.0 - self.fade) * float(raw_align[i])
                    if blended > sal[i]:
                        sal[i] = blended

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
            (1.0 - eff_alpha) * raw_align[cand_idx] + eff_alpha * sal[cand_idx]
        )
        top_local = np.argsort(rank_scores)[::-1][: min(self.max_keep, len(cand_idx))]
        top_scored_idx = int(cand_idx[top_local[0]])
        chosen = sorted(int(cand_idx[i]) for i in top_local)

        # Persist only warm/selected items into bounded _salience (avoids O(N log N) cold churn)
        for idx in chosen:
            self._salience[ids[idx]] = float(sal[idx])

        win_group = group_ids[top_scored_idx] if group_ids is not None else None
        if group_ids is not None and win_group is not None:
            if self._active_group is not None and win_group != self._active_group:
                for i, cid in enumerate(ids):
                    if group_ids[i] != win_group and cid in self._salience:
                        self._salience[cid] *= self.shift_decay
            for i, cid in enumerate(ids):
                if group_ids[i] == win_group:
                    base = self._salience.get(cid, float(sal[i]))
                    self._salience[cid] = min(1.0, base + self.group_boost)
            self._active_group = win_group
        else:
            for idx in chosen:
                self._salience[ids[idx]] = min(1.0, self._salience[ids[idx]] + 0.15)

        self._trim_state()
        pruned_pct = (1.0 - len(chosen) / total) * 100.0
        return RAGFilterResult(
            chunks=[chunks[i] for i in chosen],
            indices=chosen,
            pruned_pct=pruned_pct,
            used_fallback=used_fallback,
            active_group=self._active_group,
        )

    def reset(self) -> None:
        self._salience.clear()
        self._active_group = None
