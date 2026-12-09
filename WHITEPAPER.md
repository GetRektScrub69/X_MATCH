# X_MATCH: Hardware-Style Sparse Routing and KV-Cache Pruning via the Data-Fade Vortex-Mesh Architecture (V10.5)

**Author:** Samson Kane Nolan (`GetRektScrub69`)  
**Date:** December 2026  
**Package:** `xmatch-gate` (`v0.1.0`) — [PyPI](https://pypi.org/project/xmatch-gate/) | [GitHub](https://github.com/GetRektScrub69/X_MATCH) | [Interactive Demo](https://huggingface.co/spaces/GetRektScrub69/xmatch-gate)  
- Academic Citation (Zenodo DOI): https://doi.org/10.5281/zenodo.25003487
---

## Abstract

Modern Large Language Models (LLMs) and dense vector retrieval engines suffer from severe memory-bandwidth and Key-Value (KV) cache bottlenecks when processing long contexts. Dense attention and exhaustive vector scans compute full $D$-dimensional inner products across all cached states regardless of temporal salience or semantic congruence, consuming gigabytes of high-bandwidth VRAM and inflating prefill latency. 

In this paper, we present **X_MATCH (`xmatch-gate`)**, a sparse routing gate and fused Triton SRAM GPU kernel derived from the **Data-Fade Vortex-Mesh Model (Edition V10.5 — Asymmetric True Time Gate)**. Rather than updating all state vectors synchronously or constructing computationally expensive proximity graphs, `X_MATCH` enforces a closed hardware-style switching loop (`L1 → RAM → L2 → L3 → L1`) combining continuous per-tick salience decay (`fade = 0.85`), a 2-feature low-dimensional congruence signature (`x-Match`), and a binary `0/1` capacity transistor gate. Across empirical benchmarks on NVIDIA T4 GPUs and CPUs, `X_MATCH` reduces KV-cache VRAM by **85.2%**, accelerates GPU retrieval by **8.6×** (`11.840 ms → 1.376 ms`), prunes **94.9%** of end-to-end context tokens on `Qwen/Qwen2.5-1.5B-Instruct` (**6.2×** faster runtime with **100%** Needle-in-a-Haystack recall), and ingests streaming vectors **1,270×** faster than Meta `FAISS IndexHNSWFlat` while outperforming C++ `IndexFlatIP` by **3.4×** in pure Python.

---

## 1. Theoretical Foundation: The Data-Fade Vortex-Mesh Model (V10.5)

Conventional neural and spatial-mesh simulations suffer from synchronous update overhead: every node recomputes full vector interactions on every tick, causing quadratic compute growth and mid-state phase collapse under high noise.

The **Data-Fade Vortex-Mesh Model (V10.5)** resolves this by decoupling **temporal memory decay** from **spatial vector interaction** through an asymmetric, race-condition-free switching cycle:

1. **L1 — Temporal Decay & Ambient Fade:**  
   Each node $i$ maintains a scalar salience state $S_i(t)$ governed by continuous multiplicative decay ($\gamma = 0.85$):
   $$S_i(t + \Delta t) = \gamma \, S_i(t) + I_i(t)$$
   Ambient background nodes without fresh excitation decay passively without triggering global vector reads or writes, reducing active operations per tick by **86.8%** (`24,576 → 3,240` ops) and active state memory by **90.0%**.

2. **RAM — Decoupled State Storage:**  
   Full $D$-dimensional key/value embeddings $\mathbf{k}_i \in \mathbb{R}^D$ reside in main memory (or GPU HBM/VRAM) and are never read unless upstream routing conditions succeed.

3. **L2 — Two-Feature `x-Match` Congruence Bus:**  
   Each vector $\mathbf{k}_i$ is projected onto a compact 2-dimensional orthonormal signature $\mathbf{s}_i = \mathbf{k}_i \mathbf{P} \in \mathbb{R}^2$ ($\mathbf{P} \in \mathbb{R}^{D \times 2}$). Before evaluating any $D$-dimensional dot product against query $\mathbf{q}$, the bus checks two-axis congruence within tolerance $\tau$:
   $$\text{Match}(i, \mathbf{q}) = \mathbb{I}\Big(|s_{i,0} - s_{q,0}| < \tau \;\land\; |s_{i,1} - s_{q,1}| < \tau\Big)$$

4. **L3 — Binary `0/1` Capacity Transistor Gate:**  
   A hard threshold gate ($C_{\text{thresh}} = 0.35$) prevents sub-threshold background noise from mutating active memory:
   $$G_i = \begin{cases} 1 & \text{if } S_i(t) > C_{\text{thresh}} \land \text{Match}(i, \mathbf{q}) = 1 \\ 0 & \text{otherwise} \end{cases}$$

In dynamical Vortex-Mesh simulations, Edition V10.5 eliminates mid-state phase collapse and preserves clean dual-attractor separation between fast relaxed states ($\Delta t = 5.0$) and deep saturated memory states ($\Delta t = 120.0$).

---

## 2. Fused Triton SRAM GPU Architecture (`triton_gate.py`)

In standard PyTorch implementations, boolean masking (`keys[mask]`) allocates temporary contiguous tensors in global VRAM every forward pass, negating theoretical FLOP reductions due to memory-bandwidth saturation.

`TritonXMatchGate` eliminates intermediate VRAM allocations by fusing L2 signature filtering and L3 capacity gating directly inside on-chip GPU SRAM:
- Each CUDA thread block loads only the 2-feature signature $\mathbf{s}_i$ (`4 bytes` in `float16`) into SRAM registers.
- If $|s_{i,0} - s_{q,0}| \ge \tau$ or $|s_{i,1} - s_{q,1}| \ge \tau$, the thread block writes `-1e9` and exits immediately—skipping all $D$ global VRAM reads (`8,192 bytes` for $D = 4,096$).
- Only congruent candidates stream vector tiles (`BLOCK_D`) into SRAM to accumulate $\mathbf{k}_i \cdot \mathbf{q}$ in `float32`.

---

## 3. Experimental Benchmarks

### 3.1 CUDA T4 GPU KV-Cache Scaling (`250,000` Tokens × `4,096`-Dim, `float16`)
Evaluated on an NVIDIA Tesla T4 GPU (`85%` ambient filler tokens, `15%` salient tokens) across `100` queries:

| Engine / Kernel | Query Latency | VRAM Footprint | Top-1 Recall | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Dense GPU Scan (`250k × 4,096d`)** | `11.840 ms` | `1,953.1 MB` | `100.0%` | `1.0×` (Baseline) |
| **PyTorch Boolean Slice (`torch_gate.py`)** | `8.314 ms` | `289.8 MB` (`-85.2%`) | `100.0%` | `1.2×` Faster |
| **Fused Triton SRAM Kernel (`triton_gate.py`)** | **`1.376 ms`** | **`289.8 MB` (`-85.2%`)** | **`100.0%`** | **`8.6×` Faster** |

### 3.2 End-to-End Generative LLM Evaluation (`Qwen/Qwen2.5-1.5B-Instruct`)
Evaluated on a `1,326`-token multi-paragraph operational haystack containing a buried override passphrase (`CRIMSON-PHOENIX-774`) paired with `all-MiniLM-L6-v2` routing:

| Metric | Standard Dense LLM | `X_MATCH` Pruned LLM | Improvement |
| :--- | :---: | :---: | :---: |
| **Context Tokens Processed** | `1,326 tokens` | `68 tokens` | **`-94.9%` Context Pruned** |
| **End-to-End Runtime** | `88,691.4 ms` | `14,206.4 ms` | **`6.2×` Faster (`-84.0%` Time)** |
| **Exact Needle Recall** | `100.0%` | **`100.0%`** | **Zero Accuracy Loss** |

### 3.3 Multi-Depth Needle-in-a-Haystack (`TinyLlama-1.1B` + Fused Triton SRAM)
Tested across `15%`, `50%`, and `85%` haystack depths (`903` tokens) on an NVIDIA T4 GPU:

| Haystack Depth | Full Context | Triton-Pruned Context | Context Reduction | Needle Recall |
| :--- | :---: | :---: | :---: | :---: |
| **15% Depth (Early)** | `903 tokens` | `86 tokens` | **`-90.5%`** | **Exact Match (`100%`)** |
| **50% Depth (Middle)** | `903 tokens` | `86 tokens` | **`-90.5%`** | **Exact Match (`100%`)** |
| **85% Depth (Deep)** | `903 tokens` | `86 tokens` | **`-90.5%`** | **Exact Match (`100%`)** |

### 3.4 Head-to-Head Comparison vs. Meta `FAISS` (`50,000` Vectors × `384`-Dim, CPU)
Evaluated across `200` semantic queries against compiled C++ `FAISS` indexes:

| Engine | Build / Ingestion Time | Query Latency | RAM Footprint | Top-1 Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Meta `FAISS IndexFlatIP` (Exact C++)** | `49.0 ms` | `7.785 ms` | `73.2 MB` | `100.0%` |
| **Meta `FAISS IndexHNSWFlat` (Graph C++, M=32)** | `42,047.4 ms` *(42.0 s)* | `0.339 ms` | `85.4 MB` | `99.0%` |
| **`X_MATCH V10.5` (Pure Python/NumPy)** | **`33.1 ms` (`1,270×` faster build)** | **`2.289 ms` (`3.4×` vs. Flat)** | **`11.0 MB` (`-87.1%` RAM)** | **`100.0%` (Beats HNSW)** |

---

## 4. Limitations and Future Work

While `X_MATCH` excels in dynamic streaming contexts and zero-index-overhead KV pruning ($N \le 10^6$), approximate graph indexes such as `FAISS HNSW` achieve lower steady-state query latency on static multi-million-vector corpora once graph construction completes. Future work (`v0.2.0+`) includes native multi-head attention hooks for `vLLM` and `Hugging Face Transformers`, adaptive tolerance scheduling ($\tau$), and 3D spatial voxel extensions (`V11.0`) for real-time robotics and edge vision filtering.

---

## 5. Availability & Licensing

`X_MATCH` is available globally via PyPI (`pip install xmatch-gate`) and GitHub (`github.com/GetRektScrub69/X_MATCH`). The software is dual-licensed under **GNU AGPLv3** for open-source and academic research, with commercial proprietary licensing available for closed-source production deployments.
