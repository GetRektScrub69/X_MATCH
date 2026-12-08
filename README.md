# X_MATCH (`xmatch-gate`)

A lightweight, race-condition-free sparse routing gate across **NumPy**, **PyTorch**, and **Fused Triton CUDA Kernels** that prunes LLM context and KV-cache VRAM by **85.0%–94.9%**, delivers up to an **8.6× real T4 GPU speedup** (`11.840 ms → 1.376 ms`) and **6.2× end-to-end LLM speedup** (`Qwen2.5-1.5B-Instruct`), and achieves **100% Needle-in-a-Haystack recall** on live Hugging Face models.

Originated from the *Data-Fade Vortex-Mesh Model (Edition V10.5)*, `X_MATCH` replaces dense every-tick vector updates and exhaustive VRAM scans with a closed hardware-style switching loop (`L1 → RAM → L2 → L3 → L1`).

## Repository Modules (`X_MatchGate`)

- **`X_MatchGate/core.py`** — Pure NumPy `XMatchGate` (`L1 → RAM → L2 → L3 → L1`) for CPU node pruning and RAG retrieval.
- **`X_MatchGate/torch_gate.py`** — PyTorch `nn.Module` port (`TorchXMatchGate`) with `float16`/`bfloat16` VRAM cache pruning.
- **`X_MatchGate/triton_gate.py`** — Fused Triton SRAM GPU kernel (`TritonXMatchGate`) that checks 2-feature `x-Match` signatures inside on-chip SRAM and skips `D`-dimensional VRAM reads in-place with zero temporary allocations.
- **`Benchmark_Triton.py`** — Standalone CUDA T4 GPU benchmark suite.

## Verified Benchmarks

### 1. Live End-to-End LLM Benchmark (`Qwen/Qwen2.5-1.5B-Instruct` + `all-MiniLM-L6-v2`)
Tested on a multi-paragraph operational haystack (`1,326` tokens) with a buried override passphrase (`CRIMSON-PHOENIX-774`), measuring full dense LLM prefill against `X_MATCH` 2-feature routing + pruned generation:

| Metric | Standard Dense LLM | `X_MATCH` Pruned LLM | Improvement |
| :--- | :---: | :---: | :---: |
| **Context Tokens Processed** | `1,326 tokens` | `68 tokens` | **`-94.9%` Context Pruned** |
| **End-to-End Runtime** | `88,691.4 ms` | `14,206.4 ms` | **`6.2×` Faster (`-84.0%` Time)** |
| **Needle Recall (`CRIMSON-PHOENIX-774`)** | `100%` | **`100%` (`Exact Recall: True`)** | **Zero Accuracy Loss** |

### 2. Multi-Depth Needle-in-a-Haystack (`TinyLlama-1.1B` + Fused Triton SRAM on T4 GPU)
Tested by burying a secret override code (`BLUE-FALCON-942`) at `15%`, `50%`, and `85%` haystack depths (`903` tokens) and pruning context via the **Fused Triton SRAM Kernel** before LLM generation:

| Haystack Depth | Full Context | Triton-Pruned Context | Context Pruned | Needle Recall (`BLUE-FALCON-942`) |
| :--- | :---: | :---: | :---: | :---: |
| **15% Depth (Early)** | `903 tokens` | `86 tokens` | **`-90.5%`** | **Exact Match (`100%`)** |
| **50% Depth (Middle)** | `903 tokens` | `86 tokens` | **`-90.5%`** | **Exact Match (`100%`)** |
| **85% Depth (Deep)** | `903 tokens` | `86 tokens` | **`-90.5%`** | **Exact Match (`100%`)** |

### 3. CUDA T4 GPU KV-Cache Benchmark (`250,000` Tokens × `4,096`-Dim, `float16`)
Tested on NVIDIA T4 GPU (`85%` low-salience filler tokens, `15%` key tokens) across `100` semantic queries:

| Engine / Kernel | Latency / Query | VRAM Footprint | Top-1 Recall | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Dense GPU Scan (`250k × 4,096d`)** | `11.840 ms` | `1,953.1 MB` | `100.0%` | `1.0×` (Baseline) |
| **PyTorch Boolean Slice (`torch_gate.py`)** | `8.314 ms` | `289.8 MB` (`-85.2%`) | `100.0%` | `1.2×` Faster |
| **Fused Triton SRAM Kernel (`triton_gate.py`)** | **`1.376 ms`** | **`289.8 MB` (`-85.2%`)** | **`100.0%`** | **`8.6×` Faster** |

### 4. Real Transformer Embeddings (`all-MiniLM-L6-v2`, `384`-Dim × `12,000` Chunks, CPU)

| Metric | Standard Dense Search | `XMatchGate` (NumPy) | Improvement |
| :--- | :---: | :---: | :---: |
| **Wall-Clock Query Latency** | `0.786 ms / query` | `0.451 ms / query` | **`1.7×` Faster (`-42.6%`)** |
| **KV / Vector Cache RAM** | `17.58 MB` | `2.63 MB` | **`-85.0%` Cache RAM** |
| **Top-1 Retrieval Accuracy** | `100.0%` | `100.0%` | **Zero Accuracy Loss** |

## Installation & Quick Start

```bash
pip install git+https://github.com
```

```python
import torch
from X_MatchGate import XMatchGate, TorchXMatchGate, TritonXMatchGate

# Fused Triton SRAM GPU Kernel (1.376 ms / query on T4 GPU)
gate = TritonXMatchGate(dim=4096, capacity=0.35, tol=0.10, device="cuda")
stats = gate.ingest_kv_cache(keys, salience_scores)
top_ids, scores = gate(query_vec, top_k=1)
```

## Licensing

Dual-licensed under **GNU AGPLv3** (`LICENSE`) for open-source/research use and a **Commercial Proprietary License** (`COMMERCIAL.md`) for closed-source production deployments and cloud APIs.
