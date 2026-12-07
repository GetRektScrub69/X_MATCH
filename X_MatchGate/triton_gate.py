import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_xmatch_dot_kernel(
    keys_ptr,       # [N, D] float16
    sigs_ptr,       # [N, 2] float16
    q_ptr,          # [D]    float16
    q_sig0,         # scalar float32
    q_sig1,         # scalar float32
    out_ptr,        # [N]    float32
    tol,            # scalar float32
    N,              # number of cached tokens
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Fused Triton SRAM kernel: loads 2-feature x-Match routing signature into
    on-chip SRAM first and skips reading the D-dimensional vector from VRAM
    whenever signature difference exceeds `tol`.
    """
    token_idx = tl.program_id(0)
    if token_idx >= N:
        return

    s0 = tl.load(sigs_ptr + token_idx * 2 + 0).to(tl.float32)
    s1 = tl.load(sigs_ptr + token_idx * 2 + 1).to(tl.float32)

    is_compat = (tl.abs(s0 - q_sig0) < tol) & (tl.abs(s1 - q_sig1) < tol)
    if not is_compat:
        tl.store(out_ptr + token_idx, -1e9)
        return

    acc = 0.0
    for off in range(0, D, BLOCK_D):
        cols = off + tl.arange(0, BLOCK_D)
        mask = cols < D
        k_vec = tl.load(keys_ptr + token_idx * D + cols, mask=mask, other=0.0).to(tl.float32)
        q_vec = tl.load(q_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(k_vec * q_vec, axis=0)

    tl.store(out_ptr + token_idx, acc)


class TritonXMatchGate(nn.Module):
    """
    Commercial-grade CUDA/Triton GPU implementation of the V10.5 Asymmetric
    True Time Gate (L1 Past Memory -> L2 x-Match SRAM Filter -> L3 0/1 Gate).
    """

    def __init__(
        self,
        dim: int = 4096,
        capacity: float = 0.35,
        tol: float = 0.10,
        block_d: int = 1024,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        seed: int = 42,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.dim = dim
        self.capacity = capacity
        self.tol = tol
        self.block_d = block_d

        gen = torch.Generator(device="cpu").manual_seed(seed)
        proj = torch.randn((dim, 2), generator=gen)
        proj = proj / torch.norm(proj, dim=0, keepdim=True)
        self.register_buffer("_proj_axes", proj.to(device=self.device, dtype=dtype))

        self._cache_keys: torch.Tensor | None = None
        self._cache_sigs: torch.Tensor | None = None
        self._cache_ids: torch.Tensor | None = None

    @torch.no_grad()
    def ingest_kv_cache(
        self,
        keys: torch.Tensor,
        salience_scores: torch.Tensor,
    ) -> dict[str, float]:
        """Prune low-salience tokens (Gate = 0) before writing contiguous VRAM."""
        k = keys.to(device=self.device, dtype=self.dtype).contiguous()
        sal = salience_scores.to(device=self.device, dtype=self.dtype)

        keep = sal > self.capacity
        self._cache_keys = k[keep].contiguous()
        self._cache_sigs = (self._cache_keys @ self._proj_axes).contiguous()
        self._cache_ids = torch.where(keep)[0]

        dense_bytes = k.numel() * k.element_size()
        pruned_bytes = (
            self._cache_keys.numel() * self._cache_keys.element_size()
            + self._cache_sigs.numel() * self._cache_sigs.element_size()
        )
        return {
            "total_tokens": int(len(k)),
            "kept_tokens": int(keep.sum().item()),
            "vram_saved_pct": (1.0 - pruned_bytes / max(1, dense_bytes)) * 100.0,
        }

    @torch.no_grad()
    def forward(
        self,
        query: torch.Tensor,
        tol: float | None = None,
        top_k: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Execute fused SRAM x-Match filtering + D-dim dot product in one kernel.
        Returns original token IDs and similarity scores for the top-k matches.
        """
        if self._cache_keys is None or len(self._cache_keys) == 0:
            empty = torch.empty(0, device=self.device)
            return empty.long(), empty

        active_tol = self.tol if tol is None else tol
        q = query.to(device=self.device, dtype=self.dtype).view(-1).contiguous()
        q_sig = q @ self._proj_axes

        N, D = self._cache_keys.shape
        out_scores = torch.empty((N,), device=self.device, dtype=torch.float32)

        fused_xmatch_dot_kernel[(N,)](
            self._cache_keys,
            self._cache_sigs,
            q,
            float(q_sig[0].item()),
            float(q_sig[1].item()),
            out_scores,
            float(active_tol),
            N,
            D=D,
            BLOCK_D=self.block_d,
        )

        k_top = min(top_k, N)
        top_scores, local_idx = torch.topk(out_scores, k=k_top)
        return self._cache_ids[local_idx], top_scores
