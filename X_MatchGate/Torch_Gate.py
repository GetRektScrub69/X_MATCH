import torch
import torch.nn as nn


class TorchXMatchGate(nn.Module):
    """
    PyTorch GPU/CPU port of the V10.5 Asymmetric True Time Gate
    (L1 Past Memory -> Active RAM -> L2 Congruence Bus -> L3 0/1 Transistor -> L1).

    Designed for real LLM KV-cache pruning, sparse attention routing, and
    batched GPU tensor streams with float16/bfloat16/float32 support.
    """

    def __init__(
        self,
        n_nodes: int,
        dim: int = 384,
        capacity: float = 0.35,
        fade: float = 0.85,
        pol_tol: float = 0.08,
        freq_tol: float = 0.08,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        seed: int = 42,
    ):
        super().__init__()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = dtype

        self.n_nodes = n_nodes
        self.dim = dim
        self.capacity = capacity
        self.fade = fade
        self.pol_tol = pol_tol
        self.freq_tol = freq_tol

        gen = torch.Generator(device="cpu").manual_seed(seed)

        # Initial L1 node signatures [polarity, frequency]
        pol = torch.tensor([-1.0, 0.0, 1.0])[
            torch.randint(0, 3, (n_nodes,), generator=gen)
        ]
        freq = torch.empty(n_nodes).uniform_(0.5, 3.0, generator=gen)
        init_sigs = torch.stack([pol, freq], dim=1).to(device=self.device, dtype=dtype)

        # Fixed orthonormal-like 2-axis routing projection for high-dim LLM embeddings
        proj = torch.randn((dim, 2), generator=gen)
        proj = proj / torch.norm(proj, dim=0, keepdim=True)

        # L1 Past Memory Chip (registered as non-trainable buffers so .to(device) works)
        self.register_buffer("_l1_signatures", init_sigs)
        self.register_buffer(
            "_l1_state", torch.zeros((n_nodes, dim), device=self.device, dtype=dtype)
        )
        self.register_buffer("_proj_axes", proj.to(device=self.device, dtype=dtype))

        # Pruned KV / Vector Cache buffers
        self._cache_keys: torch.Tensor | None = None
        self._cache_values: torch.Tensor | None = None
        self._cache_sigs: torch.Tensor | None = None
        self._cache_ids: torch.Tensor | None = None

        # Telemetry
        self.committed_events: int = 0
        self.total_ops: int = 0
        self.total_bytes_stored: int = 0
        self.congruence_violations: int = 0

    @torch.no_grad()
    def step(
        self,
        in_signatures: torch.Tensor,
        amplitudes: torch.Tensor,
        payloads: torch.Tensor,
    ) -> torch.Tensor:
        """
        Execute one GPU-accelerated L1 -> RAM -> L2 -> L3 -> L1 tick.

        Args:
            in_signatures: Tensor of shape (n_nodes, 2)
            amplitudes:    Tensor of shape (n_nodes,)
            payloads:      Tensor of shape (n_nodes, dim)

        Returns:
            gate_mask: Boolean tensor of shape (n_nodes,)
        """
        # 1. L1 (Past Memory) -> Active RAM read
        ram_sigs = self._l1_signatures
        ram_state = self._l1_state

        # 2. L2 (Present Bus): Congruence audit & 2-feature x-Match filter
        if (
            not torch.isfinite(in_signatures).all()
            or not torch.isfinite(amplitudes).all()
            or not torch.isfinite(payloads).all()
        ):
            self.congruence_violations += 1
            return torch.zeros(self.n_nodes, dtype=torch.bool, device=self.device)

        pol_match = torch.abs(ram_sigs[:, 0] - in_signatures[:, 0]) < self.pol_tol
        freq_match = torch.abs(ram_sigs[:, 1] - in_signatures[:, 1]) < self.freq_tol
        compatible = pol_match & freq_match

        # Incompatible packets register 0.00 load
        reg_load = torch.where(
            compatible, amplitudes, torch.zeros_like(amplitudes)
        )

        # 3. L3 (Future Transistor): Stateless 0/1 threshold switch
        gate_mask = reg_load > self.capacity
        next_state = ram_state * self.fade

        if gate_mask.any():
            next_state[gate_mask] += payloads[gate_mask]

        # 4. Commit updated state back into L1 Memory Chip
        self._l1_state.copy_(next_state)

        active_count = int(gate_mask.sum().item())
        elem_bytes = payloads.element_size()
        self.committed_events += active_count
        self.total_ops += (self.n_nodes * 2) + (active_count * self.dim)
        self.total_bytes_stored += active_count * self.dim * elem_bytes

        return gate_mask

    @torch.no_grad()
    def project_signatures(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Project (N, dim) embeddings onto lightweight 2D x-Match routing keys."""
        return embeddings.to(device=self.device, dtype=self.dtype) @ self._proj_axes

    @torch.no_grad()
    def ingest_kv_cache(
        self,
        keys: torch.Tensor,
        salience_scores: torch.Tensor,
        values: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """
        Prune low-salience tokens (Gate = 0) before writing Keys/Values to GPU VRAM.
        """
        k = keys.to(device=self.device, dtype=self.dtype)
        v = k if values is None else values.to(device=self.device, dtype=self.dtype)
        sal = salience_scores.to(device=self.device, dtype=self.dtype)

        sigs = self.project_signatures(k)
        gate_mask = sal > self.capacity

        self._cache_keys = k[gate_mask]
        self._cache_values = v[gate_mask]
        self._cache_sigs = sigs[gate_mask]
        self._cache_ids = torch.where(gate_mask)[0]

        dense_bytes = k.numel() * k.element_size() + (
            0 if values is None else v.numel() * v.element_size()
        )
        pruned_bytes = (
            self._cache_keys.numel() * self._cache_keys.element_size()
            + self._cache_sigs.numel() * self._cache_sigs.element_size()
            + (
                0
                if values is None
                else self._cache_values.numel() * self._cache_values.element_size()
            )
        )

        kept = int(gate_mask.sum().item())
        self.committed_events += kept
        self.total_bytes_stored += pruned_bytes

        return {
            "total_tokens": int(len(k)),
            "kept_tokens": kept,
            "vram_saved_pct": (1.0 - pruned_bytes / max(1, dense_bytes)) * 100.0,
        }

    @torch.no_grad()
    def forward(
        self,
        query: torch.Tensor,
        tol: float = 0.08,
        top_k: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sparse GPU attention / retrieval pass:
          1. Filters cached tokens via 2-op x-Match signature check.
          2. Computes full `dim`-dimensional dot product ONLY on compatible tokens.
        Returns: (top_ids, top_scores, attended_value)
        """
        if self._cache_keys is None or len(self._cache_keys) == 0:
            empty = torch.empty(0, device=self.device)
            return empty.long(), empty, empty

        q = query.to(device=self.device, dtype=self.dtype).view(-1)
        q_sig = q @ self._proj_axes

        compat = (torch.abs(self._cache_sigs[:, 0] - q_sig[0]) < tol) & (
            torch.abs(self._cache_sigs[:, 1] - q_sig[1]) < tol
        )

        if not compat.any():
            cand_k = self._cache_keys
            cand_v = self._cache_values
            cand_ids = self._cache_ids
        else:
            cand_k = self._cache_keys[compat]
            cand_v = self._cache_values[compat]
            cand_ids = self._cache_ids[compat]

        scores = cand_k @ q
        k_top = min(top_k, len(scores))
        top_scores, local_idx = torch.topk(scores, k=k_top)

        # Softmax-weighted value readout over compatible candidates
        weights = torch.softmax(scores / (self.dim**0.5), dim=0)
        attended_value = weights @ cand_v

        self.total_ops += (len(self._cache_keys) * 2) + (len(cand_k) * self.dim)
        return cand_ids[local_idx], top_scores, attended_value
