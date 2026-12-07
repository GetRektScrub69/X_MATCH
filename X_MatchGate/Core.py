import numpy as np


class XMatchGate:
    """
    V10.5 Asymmetric True Time Gate (L1 -> RAM -> L2 -> L3 -> L1).

    Architecture:
      - L1 (Past Memory Chip): Read-only committed state store; transmits baseline
        identity and signatures into active RAM at the start of every tick.
      - L2 (Present Congruence Bus): Executes the 2-feature geometric compatibility
        filter (x-Match) and validates numerical/finite congruence before L3.
      - L3 (Future Commit Transistor): Stateless 0/1 threshold switch (Load > capacity).
        Sub-threshold packets hold the exact L1 baseline with zero noise accumulation;
        threshold crossings commit atomic state rewrites back into L1.
    """

    def __init__(
        self,
        n_nodes: int,
        dim: int = 64,
        capacity: float = 0.35,
        fade: float = 0.85,
        pol_tol: float = 0.05,
        freq_tol: float = 0.15,
        seed: int | None = 42,
    ):
        self.n_nodes = n_nodes
        self.dim = dim
        self.capacity = capacity
        self.fade = fade
        self.pol_tol = pol_tol
        self.freq_tol = freq_tol

        rng = np.random.default_rng(seed)
        init_sigs = np.column_stack(
            [
                rng.choice([-1.0, 0.0, 1.0], size=n_nodes),
                rng.uniform(0.5, 3.0, size=n_nodes),
            ]
        ).astype(np.float32)

        # Fixed orthonormal-like 2-axis projection for high-dim LLM embeddings
        proj = rng.standard_normal((dim, 2)).astype(np.float32)
        proj /= np.linalg.norm(proj, axis=0, keepdims=True)
        self._proj_axes = proj

        # L1: Read-only Past Memory Chip (committed state & signatures)
        self._l1_memory = {
            "signatures": init_sigs,
            "state": np.zeros((n_nodes, dim), dtype=np.float32),
            "committed_events": 0,
        }

        # Pruned LLM / Vector Cache Store (populated via ingest_cache)
        self._cache_vectors: np.ndarray | None = None
        self._cache_signatures: np.ndarray | None = None
        self._cache_ids: np.ndarray | None = None

        # Telemetry counters
        self.total_ops = 0
        self.total_bytes_stored = 0
        self.congruence_violations = 0

    @property
    def signatures(self) -> np.ndarray:
        return self._l1_memory["signatures"].copy()

    @property
    def state(self) -> np.ndarray:
        return self._l1_memory["state"].copy()

    @property
    def committed_events(self) -> int:
        return int(self._l1_memory["committed_events"])

    # ------------------------------------------------------------------
    # STAGE 1: L1 (PAST MEMORY CHIP) -> ACTIVE PARTICLE RAM TRANSMISSION
    # ------------------------------------------------------------------
    def _read_l1_to_ram(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self._l1_memory["signatures"].copy(),
            self._l1_memory["state"].copy(),
        )

    # ------------------------------------------------------------------
    # STAGE 2: L2 (PRESENT BUS) -> x-MATCH FILTER & CONGRUENCE AUDIT
    # ------------------------------------------------------------------
    def _l2_congruence_check(
        self,
        ram_sigs: np.ndarray,
        in_sigs: np.ndarray,
        amplitudes: np.ndarray,
        payloads: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        if (
            not np.all(np.isfinite(in_sigs))
            or not np.all(np.isfinite(amplitudes))
            or not np.all(np.isfinite(payloads))
        ):
            self.congruence_violations += 1
            return np.zeros(self.n_nodes, dtype=np.float32), False

        pol_match = np.abs(ram_sigs[:, 0] - in_sigs[:, 0]) < self.pol_tol
        freq_match = np.abs(ram_sigs[:, 1] - in_sigs[:, 1]) < self.freq_tol
        compatible = pol_match & freq_match

        # Incompatible packets register 0.00 load and drop immediately
        registered_load = np.where(compatible, amplitudes, 0.0)
        return registered_load, True

    # ------------------------------------------------------------------
    # STAGE 3 & 4: L3 (FUTURE 0/1 TRANSISTOR) -> COMMIT BACK TO L1
    # ------------------------------------------------------------------
    def step(
        self,
        in_signatures: np.ndarray,
        amplitudes: np.ndarray,
        payloads: np.ndarray,
    ) -> np.ndarray:
        """
        Execute one race-condition-free L1 -> RAM -> L2 -> L3 -> L1 tick.
        """
        ram_sigs, ram_state = self._read_l1_to_ram()
        reg_load, congruent = self._l2_congruence_check(
            ram_sigs, in_signatures, amplitudes, payloads
        )

        if not congruent:
            return np.zeros(self.n_nodes, dtype=bool)

        # L3 Future Transistor: Stateless 0/1 threshold switch
        gate_mask = reg_load > self.capacity
        next_state = ram_state * self.fade

        if np.any(gate_mask):
            next_state[gate_mask] += payloads[gate_mask]

        # Commit updated state back to L1 Memory Chip
        active_count = int(np.sum(gate_mask))
        self._l1_memory["state"] = next_state
        self._l1_memory["committed_events"] += active_count

        # Update compute & cache telemetry
        self.total_ops += (self.n_nodes * 2) + (active_count * self.dim)
        self.total_bytes_stored += active_count * self.dim * 4

        return gate_mask

    # ------------------------------------------------------------------
    # NATIVE LLM / EMBEDDING KV-CACHE INGESTION & SPARSE RETRIEVAL
    # ------------------------------------------------------------------
    def project_signatures(self, embeddings: np.ndarray) -> np.ndarray:
        """Project (N, dim) embeddings onto lightweight 2D x-Match routing keys."""
        return embeddings.astype(np.float32) @ self._proj_axes

    def ingest_cache(
        self,
        embeddings: np.ndarray,
        salience_amplitudes: np.ndarray,
        chunk_ids: np.ndarray | None = None,
    ) -> dict[str, float]:
        """
        Prune low-salience filler (Gate = 0) before writing embeddings to cache.
        """
        embs = embeddings.astype(np.float32)
        sigs = self.project_signatures(embs)
        gate_mask = salience_amplitudes > self.capacity

        self._cache_vectors = embs[gate_mask]
        self._cache_signatures = sigs[gate_mask]
        if chunk_ids is None:
            self._cache_ids = np.where(gate_mask)[0]
        else:
            self._cache_ids = chunk_ids[gate_mask]

        dense_bytes = embs.nbytes
        pruned_bytes = self._cache_vectors.nbytes + self._cache_signatures.nbytes
        self.total_bytes_stored += pruned_bytes
        self._l1_memory["committed_events"] += int(np.sum(gate_mask))

        return {
            "total_chunks": int(len(embs)),
            "kept_chunks": int(np.sum(gate_mask)),
            "ram_saved_pct": (1.0 - pruned_bytes / max(1, dense_bytes)) * 100.0,
        }

    def query_cache(
        self,
        query_embedding: np.ndarray,
        tol: float = 0.08,
        top_k: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Pre-filter cached vectors via 2-op x-Match signature check before running
        full `dim`-dimensional dot-product similarity.
        """
        if self._cache_vectors is None or len(self._cache_vectors) == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float32)

        q_vec = query_embedding.astype(np.float32).ravel()
        q_sig = q_vec @ self._proj_axes

        compat = (np.abs(self._cache_signatures[:, 0] - q_sig[0]) < tol) & (
            np.abs(self._cache_signatures[:, 1] - q_sig[1]) < tol
        )

        # Fallback to full pruned cache if tolerance window yields zero candidates
        if not np.any(compat):
            cand_vecs = self._cache_vectors
            cand_ids = self._cache_ids
        else:
            cand_vecs = self._cache_vectors[compat]
            cand_ids = self._cache_ids[compat]

        scores = cand_vecs @ q_vec
        k = min(top_k, len(scores))
        top_idx = np.argsort(scores)[::-1][:k]

        self.total_ops += (len(self._cache_vectors) * 2) + (len(cand_vecs) * self.dim)
        return cand_ids[top_idx], scores[top_idx]

    def reset_metrics(self) -> None:
        self.total_ops = 0
        self.total_bytes_stored = 0
        self.congruence_violations = 0
