# X_MATCH (`xmatch-gate`)
- Live Browser Demo: https://huggingface.co/spaces/GetRektScrub69/xmatch-gate
- PyPI Package: https://pypi.org/project/xmatch-gate/
- Academic Citation (Zenodo DOI): https://doi.org/10.5281/zenodo.25003487
- Theoretical Physics Preprint (Geodesic S² Formulation PDF): [docs/Unitary_Phase_Strain_S2.pdf](docs/Unitary_Phase_Strain_S2.pdf)

### Verified Benchmarks (`Edition V12.2` Suite — `v2.0.0`)

| Module | `Edition V12.2` Rule | Benchmark & Dataset | Verified Result |
| :--- | :--- | :--- | :--- |
| **`XMatchRAGFilter`** | `L1` fade + Layer-4 `RAM` group coupling | Public **Stanford `CoQA`** (`150` real multi-turn queries, `478` chunks) | **`62.4%` vs. `39.2%`** follow-up Top-1 (**`+23.2` pts**); **`72.7%` vs. `54.0%`** Top-3 |
| **`XMatchRAGFilter`** | Lateral inhibition on topic pivots | `500`-chunk multi-subsystem ambiguity (`10` services, `all-MiniLM-L6-v2`) | **`100.0%` (`18/18`) vs. `11.1%` (`2/18`)** follow-up Top-1; **`100.0%`** post-switch |
| **`MultiAgentContextMerger`** | Bounded `RAM` + Dump Ring spillover | Multi-agent context merge under strict `max_tokens=200` budget | **`150/200` tokens** held (`-25%` overhead) + zero-loss Dump Ring recovery |
| **`WORMBlockStore`** | Quiet-window `Recycle` + Merkle horizon | `5,000` events + `10,000`-extent `BLAKE2b` binary Merkle tree | **`-99.92%` disk writes** (`4` vs. `5,000`); **`750 B`** `O(log₂ N)` inclusion proofs |
| **`InverseXMatchGate`** | Inverted `L2` congruence novelty gate | `500`-event anomaly stream (`480` routine + `20` zero-day spikes) | **`100.0%` (`20/20`)** zero-day recall; **`0.00%` (`0/480`)** false positives |
| **`CoprimeSyncNode`** | Shared coprime seed (`P = 7,429`) `0-RTT` | `1,000`-tick distributed edge sync (`Edge_Sydney` $\leftrightarrow$ `Edge_Tokyo`) | **`-99.41%` packets** (`6` vs. `1,018`); **`-99.06%` bandwidth**; `0` silent drift |
| **`TicklessXMatchScheduler`** | Closed-form exponential decay jump | `1,000,000` virtual ticks (`1,000s` @ `1 kHz`) with sparse bursts | **`-99.9993%` wakeups** (`7` vs. `1,000,000`); **`1,198x` faster** (`0.42 ms` vs. `508.3 ms`) |
| **`SparseOctreeXMatchGate`** | `4³ -> 32³` coarse-to-fine carrier pruning | `32³` (`32,768`-voxel) volumetric field (`native/rust` `xmatch_native`) | **`-88.87%` voxel ops**; **`2.57x` faster** than flat vectorized NumPy (`100%` parity) |
| **`AgentLivelockGuard`** | `Appendix B` Attractor 2 spiral breaker | `20` agent trajectories (`10` healthy workflows + `10` retry/ping-pong loops) | **`100.0%` (`10/10`)** spirals caught in avg `4.0` steps (`55,000` tokens saved); `0%` FP |
| **`SphericalXMatchGate`** | Geodesic Voronoi caps on $S^{d-1}$ | `10,000` unit-normalized `384`-dim vectors (`64` geodesic caps) | **`-87.02%` dot products**; **`4.33x` faster** than brute-force cosine |
| **`RelationalMergeEngine`** | `{0, 1, 2, 3}` relational collision algebra | `all-MiniLM-L6-v2` contradiction, duplicate, orthogonal & causal pairs | Deterministic **`0` (Annihilate), `1` (Fuse), `2` (Coexist), `3` (Entangle)** resolution |
| **`GravitationalRateGovernor`** | Carrier clock-dilation & refractive deflection | `200`-tick traffic storm (`100` critical + `262` background requests) | **`100.0%` (`100/100`)** critical requests saved vs. `85.0%` FIFO (`0` OOM locks) |
| **`BoundaryBridge`** | `Appendix B.2` boundary-straddling invariants | Cross-space `384d` Edge $\leftrightarrow$ `1536d` Cloud retrieval (`500` docs, `25` topics) | **`100.0%` (`100/100`)** Top-1 & Top-5 recall with **zero corpus re-embedding** (`-81.2%` bytes) | **`BouquetShardRouter`** | Section 3.3 pinched bouquet & central nexus O | `32` isolated tenant shards (`32,000` × `384d` vectors) | **`11.28x` faster** (`0.383 ms` vs. `4.323 ms`); **`-96.78%` ops**; **`100.0%`** tenant accuracy (`0%` leak) |
| **`ElasticCapManager`** | Section 3.4 dynamic clade nucleation (a₀ = 250) | Streaming `1 -> 20,000` × `384d` vectors (`40` clusters) | **`4.84x` faster** (`0.949 ms` vs. `4.596 ms`); **`-92.26%` ops**; **`99.5%`** Top-5 recall (`1 -> 112` caps) |



A lightweight, race-condition-free sparse routing gate across **NumPy**, **PyTorch**, and **Fused Triton CUDA Kernels** that prunes LLM context and KV-cache VRAM by **85.0%–94.9%**, builds indexes **1,270× faster than Meta `FAISS HNSW`**, delivers up to an **8.6× real T4 GPU speedup** (`11.840 ms → 1.376 ms`) and **6.2× end-to-end LLM speedup** (`Qwen2.5-1.5B-Instruct`), and achieves **100% Needle-in-a-Haystack recall** on live Hugging Face models.

Originated from the *Data-Fade Vortex-Mesh Model (Edition V12.2 / Geodesic S² Formulation)*, `X_MATCH` replaces dense every-tick vector updates and exhaustive VRAM scans with a closed hardware-style switching loop (`L1 → RAM → L2 → L3 → L1`).

## Production Primitives (`2.0.0`)

### 1. Multi-Turn RAG Pre-Filter with Document Group Coupling (`XMatchRAGFilter`)
Pass optional `group_ids` (source document or subsystem IDs) so Turn 1 warmth spreads across sibling chunks while competitive lateral inhibition releases old topics cleanly on mid-thread pivots:

```python
from X_MatchGate import XMatchRAGFilter

gate = XMatchRAGFilter(
    alpha=0.40,
    group_boost=0.35,
    shift_decay=0.30,
    min_keep=2,
    max_keep=6,
    max_state=256,
)
res = gate.select(
    query=None,
    chunks=chunks,
    chunk_ids=chunk_ids,
    group_ids=group_ids,
    query_vec=query_vec,
    chunk_vecs=chunk_vecs,
)
# res.chunks preserves ascending document order; inspect res.active_group and res.used_fallback
```
**Public Stanford `CoQA` Benchmark (`stanfordnlp/coqa` — `150` real human multi-turn queries across `478` chunks, `all-MiniLM-L6-v2`):**
* **Follow-Up Turns (`T2–T6`) Top-1 recall (`125` turns):** **`62.4%` (`78/125`)** vs. **`39.2%` (`49/125`)** for stateless Cosine Top-1 (**`+23.2` pts**).
* **Overall Document Top-1 recall (`150` turns):** **`62.7%` (`94/150`)** vs. **`43.3%` (`65/150`)** (**`+19.4` pts**).
* **Overall Document Top-3 recall (`150` turns):** **`72.7%` (`109/150`)** vs. **`54.0%` (`81/150`)** (**`+18.7` pts**, `0/150` fallbacks, `2.45 ms`/turn).

**500-Chunk Multi-Subsystem Ambiguity Benchmark (`10` competing services, `all-MiniLM-L6-v2`):**
* **Ambiguous pronoun-only follow-up Top-1 recall (`18` turns):** **`100.0%` (`18/18`)** vs. **`11.1%` (`2/18`)** for stateless Cosine Top-1.
* **Mid-thread topic switch + post-switch follow-ups (`15` turns):** **`100.0%` (`15/15`)** without manual `gate.reset()`.
* **Trade-offs:** `group_boost` requires meaningful `group_ids` (document/section IDs); without `group_ids`, `XMatchRAGFilter` falls back to per-chunk salience. On small candidate sets, `res.used_fallback` fires frequently—measure it rather than hiding it.

### 2. Multi-Agent Relational Context Merger (`MultiAgentContextMerger`)
Deduplicates shared facts across collaborating agents, enforces strict `max_tokens` budgets by wrapping cold slots into a `Dump Ring` + `WORMBlockStore`, and recovers evicted context on follow-up turns:

```python
from X_MatchGate import AgentMemoryNode, MultiAgentContextMerger

auth_agent = AgentMemoryNode("AuthAgent")
db_agent = AgentMemoryNode("DBAgent")
auth_agent.ingest("inc_1", "sec", "401 burst from 10.4.8.19", tokens=45, salience=0.90)
db_agent.ingest("inc_1", "sec", "401 burst from 10.4.8.19", tokens=45, salience=0.88)

merger = MultiAgentContextMerger(max_tokens=200)
joint, report = merger.merge(auth_agent, db_agent)
recovered_id = merger.recycle_followup(joint, query_group="db")
```

### 3. Bounded O(1) State Engine & Merkle WORM Block Store (`XMatchStateEngine`)

Crash-safe NDJSON disk persistence (`worm_path`), quiet-window coprime critical-patch recycling (`-99.92%` IOPS saved across 5,000 events), and O(log₂ N) stateless Merkle inclusion proofs (`750 bytes` across `10,000` records). See [`examples/siem_worm_audit.py`](examples/siem_worm_audit.py):

```python
from X_MatchGate import WORMBlockStore, XMatchStateEngine

engine = XMatchStateEngine(fade=0.85, beta=0.06, worm_path="audit_worm.ndjson")
engine.step(live_signal=0.92, key="alert_1", wrap_record={"event": "VELOCITY_BREACH"})

proof = engine.worm_store.prove_extent(0)
assert WORMBlockStore.verify_inclusion_proof(proof, engine.worm_store.merkle_root)
```
### 4. Zero-Shot Novelty & Surprise Gate (`InverseXMatchGate`)
Learns compact baseline prototypes during warmup (`Gate = 0` on known traffic) and fires `Gate = 1` strictly on high-energy out-of-distribution surprises (`100.0%` zero-day recall, `0.00%` false positives across 500 events):

```python
from X_MatchGate import InverseXMatchGate

gate = InverseXMatchGate(dim=32, proj_dim=4, worm_path="novelty_worm.ndjson")
gate.observe(normal_vec, learn_if_warmup=True)
fired, dist = gate.observe(incoming_vec, label="probe_1")
```

### 5. Zero-Handshake Distributed Sync (`CoprimeSyncNode`)
Keeps isolated edge nodes or agent workers aligned via a shared coprime seed (`0` idle heartbeats; `-99.41%` packets and `-99.06%` bandwidth across 1,000 ticks) and authenticates `Gate = 1` spikes in `0-RTT`:

```python
from X_MatchGate import CoprimeSyncNode

node_a = CoprimeSyncNode("Edge_Sydney", primes=(17, 19, 23), seed=9001)
node_b = CoprimeSyncNode("Edge_Tokyo", primes=(17, 19, 23), seed=9001)
pkt = node_a.step_local(100, signal=0.92, key="alert_100", value=0.88)
if pkt is not None:
    node_b.receive_sync(pkt, current_tick=100)
```

### 6. Tickless Event-Driven Wake Scheduler (`TicklessXMatchScheduler`)
Replaces O(T) polling loops with O(1) closed-form exponential decay jumps (`-99.9993%` CPU wakeups and `1,198x` faster than polling across 1,000,000 virtual ticks) and analytical cooldown wakeup prediction:

```python
from X_MatchGate import TicklessXMatchScheduler

sched = TicklessXMatchScheduler(fade_per_tick=0.85, tick_duration=0.001, capacity=0.35)
res = sched.on_event(timestamp=12.001, signal=0.42, key="sensor_spike")
# res.gate == 1; inspect res.next_cool_at for sleep-until-cooldown scheduling
```

### 7. Sparse Multi-Resolution Octree 3D Gate (`SparseOctreeXMatchGate`)
Evaluates coarse `4³` macro-blocks against the `1:1` co-moving carrier first and subdivides into fine `32³` voxels only where phase strain concentrates (`-88.87%` voxel evaluations with `100%` detection parity):

```python
import numpy as np
from X_MatchGate import SparseOctreeXMatchGate

gate = SparseOctreeXMatchGate(grid_size=32, block_size=8, omega=0.25)
mask, res = gate.step(np.zeros((32, 32, 32), dtype=np.float32))
# inspect res.eval_reduction_pct and res.active_voxels
```

### Optional Native Rust Acceleration (`native/rust`)
Building `native/rust` via `maturin` enables automatic Rust delegation in `SparseOctreeXMatchGate` (`0.298 ms` vs. `0.766 ms` flat vectorized NumPy on `32³` grids — **`2.57x` faster**, `100%` parity) and `RustWORMStore` (`134.5 ms` for `10,000` BLAKE2b Merkle extents + inclusion proofs):

```bash
cd native/rust && maturin build --release && pip install target/wheels/*.whl
```

### 8. Agent Livelock & Runaway Spiral Guard (`AgentLivelockGuard`)
Detects direct tool-retry loops and alternating `A <-> B` ping-pong spirals in O(1) memory (`100.0%` spirals caught in avg `4.0` steps, `0.0%` false halts, `55,000` wasted tokens saved across 10 runaway runs):

```python
from X_MatchGate import AgentLivelockGuard

guard = AgentLivelockGuard(fade=0.80, capacity=0.48, max_exact_repeats=2, avg_step_tokens=500)
res = guard.observe_step("sql_query", "SELECT * FROM missing", status="error", remaining_budget_steps=7)
# res.gate == 1 on livelock; inspect res.break_reason and res.tokens_saved_est
```

### 9. Geodesic Spherical Embedding Gate (`SphericalXMatchGate`)
Partitions L₂-normalized embeddings onto manifold-fitted geodesic Voronoi caps on S^(d-1) (`-87.02%` dot products and `4.33x` faster than brute-force cosine across 10,000 384-dim vectors):

```python
from X_MatchGate import SphericalXMatchGate

gate = SphericalXMatchGate(dim=384, num_caps=64)
gate.index(corpus_vecs, fit_iters=3)
res = gate.query(query_vec, top_k=10, probe_caps=12)
# inspect res.indices, res.scores, and res.ops_saved_pct
```

### 10. Four-Mode Relational Collision Resolver (`RelationalMergeEngine`)
Resolves colliding agent beliefs and context slots into deterministic `{0, 1, 2, 3}` outcomes—canceling contradictions (`0`), fusing duplicates (`1`), keeping orthogonal facts separate (`2`), and binding cause-effect pairs under shared invariants (`3`):

```python
from X_MatchGate import RelationalMergeEngine, RelationalSlot

engine = RelationalMergeEngine(sim_thresh=0.72)
outcome = engine.resolve_pair(slot_a, slot_b)
# outcome.mode -> MergeMode.ANNIHILATE (0), FUSE (1), COEXIST (2), or ENTANGLE (3)
```

### 11. Gravitational Clock-Dilation Rate Governor (`GravitationalRateGovernor`)
Applies smooth carrier clock-dilation backpressure and refractive low-priority traffic shedding under load bursts (`100.0%` critical requests preserved vs. `85.0%` FIFO with `0` OOM locks):

```python
from X_MatchGate import GravitationalRateGovernor

gov = GravitationalRateGovernor(base_delay_ms=5.0, fade=0.92, capacity_mass=12.0)
dec = gov.step(load_units=1.4, priority=0.90, drain_units=0.65)
# inspect dec.admitted, dec.refracted, and dec.recommended_delay_ms
```

### 12. Boundary-Straddling Cross-Dimension Translator (`BoundaryBridge`)
Translates queries and context slots across mismatched embedding spaces (`384d` Edge ↔ `1536d` Cloud) using calibrated parallel anchors and coprime residue tags with zero corpus re-embedding (`100.0%` cross-space Top-1 recall, `-81.2%` wire bytes):

```python
from X_MatchGate import BoundaryBridge

bridge = BoundaryBridge("Edge_384d", "Cloud_1536d")
bridge.calibrate(anchors_384d, anchors_1536d)
pkt = bridge.emit_straddling_packet(query_384d, from_clade="Edge_384d")
res = bridge.receive_and_match(pkt, cloud_corpus_1536d, top_k=5)
# inspect res.matched_indices, res.scores, and res.bandwidth_saved_pct
```

### 13. Pinched Bouquet Multi-Tenant Shard Router (`BouquetShardRouter`)
Routes queries across isolated tenant or domain vector shards through a single central `O(1)` nexus hub `O` (`11.28x` faster than flat all-shard scans, `-96.78%` dot products, `100.0%` tenant routing accuracy, `0.00%` cross-tenant leakage) with optional antipodal hourglass pairing:

```python
from X_MatchGate import BouquetShardRouter

router = BouquetShardRouter(dim=384)
router.register_lobe("tenant_00", tenant0_vecs)
router.register_lobe("tenant_01", tenant1_vecs)
router.pair_hourglass("tenant_00", "tenant_01")
res = router.query(query_vec, top_k=5, probe_lobes=1, include_paired=True)
```

### 14. Dynamic Clade-Nucleating Spherical Index (`ElasticCapManager`)
Automatically splits overloaded spherical caps at the central nexus `O` as streaming corpora grow from `1` to `20,000+` vectors without full-corpus re-indexing (`4.84x` faster than brute-force cosine, `-92.26%` dot products, `99.5%` Top-5 recall):

```python
from X_MatchGate import ElasticCapManager

index = ElasticCapManager(dim=384, cap_capacity_a0=250)
index.ingest(streaming_vecs)
res = index.query(query_vec, top_k=5, probe_caps=8)
# inspect res.active_caps, res.nucleation_events, and res.ops_saved_pct
```

## Verified Benchmarks

### 1. Head-to-Head vs. Meta `FAISS` (`50,000` Vectors × `384`-Dim, CPU)
Tested on `50,000` normalized `384`-dim vectors (`85%` ambient filler, `15%` knowledge vectors) across `200` semantic queries:

| Engine | Build / Ingestion Time | Query Latency | RAM Used | Top-1 Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Meta `FAISS IndexFlatIP` (Exact C++)** | `49.0 ms` | `7.785 ms` | `73.2 MB` | `100.0%` |
| **Meta `FAISS IndexHNSWFlat` (Graph C++, M=32)** | `42,047.4 ms` *(42.0 s)* | `0.339 ms` | `85.4 MB` | `99.0%` |
| **`X_MATCH V10.5` (Pure Python/NumPy)** | **`33.1 ms` (`1,270×` faster build)** | **`2.289 ms` (`3.4×` vs. Flat)** | **`11.0 MB` (`-87.1%` RAM)** | **`100.0%` (Beats HNSW)** |

*Key takeaway: `FAISS HNSW` requires 42.0 seconds of graph construction, making it unsuitable for dynamic streaming LLM sessions. `X_MATCH` ingests in `33.1 ms`, beats compiled C++ `IndexFlatIP` by `3.4×` in pure Python, and cuts RAM by `87.1%`.*

### 2. Live End-to-End LLM Benchmark (`Qwen/Qwen2.5-1.5B-Instruct` + `all-MiniLM-L6-v2`)
Tested on a multi-paragraph operational haystack (`1,326` tokens) with a buried override passphrase (`CRIMSON-PHOENIX-774`), measuring full dense LLM prefill against `X_MATCH` 2-feature routing + pruned generation:

| Metric | Standard Dense LLM | `X_MATCH` Pruned LLM | Improvement |
| :--- | :---: | :---: | :---: |
| **Context Tokens Processed** | `1,326 tokens` | `68 tokens` | **`-94.9%` Context Pruned** |
| **End-to-End Runtime** | `88,691.4 ms` | `14,206.4 ms` | **`6.2×` Faster (`-84.0%` Time)** |
| **Needle Recall (`CRIMSON-PHOENIX-774`)** | `100%` | **`100%` (`Exact Recall: True`)** | **Zero Accuracy Loss** |

### 3. Multi-Depth Needle-in-a-Haystack (`TinyLlama-1.1B` + Fused Triton SRAM on T4 GPU)
Tested by burying a secret override code (`BLUE-FALCON-942`) at `15%`, `50%`, and `85%` haystack depths (`903` tokens) and pruning context via the **Fused Triton SRAM Kernel** before LLM generation:

| Haystack Depth | Full Context | Triton-Pruned Context | Context Pruned | Needle Recall (`BLUE-FALCON-942`) |
| :--- | :---: | :---: | :---: | :---: |
| **15% Depth (Early)** | `903 tokens` | `86 tokens` | **`-90.5%`** | **Exact Match (`100%`)** |
| **50% Depth (Middle)** | `903 tokens` | `86 tokens` | **`-90.5%`** | **Exact Match (`100%`)** |
| **85% Depth (Deep)** | `903 tokens` | `86 tokens` | **`-90.5%`** | **Exact Match (`100%`)** |

### 4. CUDA T4 GPU KV-Cache Benchmark (`250,000` Tokens × `4,096`-Dim, `float16`)
Tested on NVIDIA T4 GPU (`85%` low-salience filler tokens, `15%` key tokens) across `100` semantic queries:

| Engine / Kernel | Latency / Query | VRAM Footprint | Top-1 Recall | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Dense GPU Scan (`250k × 4,096d`)** | `11.840 ms` | `1,953.1 MB` | `100.0%` | `1.0×` (Baseline) |
| **PyTorch Boolean Slice (`torch_gate.py`)** | `8.314 ms` | `289.8 MB` (`-85.2%`) | `100.0%` | `1.2×` Faster |
| **Fused Triton SRAM Kernel (`triton_gate.py`)** | **`1.376 ms`** | **`289.8 MB` (`-85.2%`)** | **`100.0%`** | **`8.6×` Faster** |

### 5. Real Transformer Embeddings (`all-MiniLM-L6-v2`, `384`-Dim × `12,000` Chunks, CPU)

| Metric | Standard Dense Search | `XMatchGate` (NumPy) | Improvement |
| :--- | :---: | :---: | :---: |
| **Wall-Clock Query Latency** | `0.786 ms / query` | `0.451 ms / query` | **`1.7×` Faster (`-42.6%`)** |
| **KV / Vector Cache RAM** | `17.58 MB` | `2.63 MB` | **`-85.0%` Cache RAM** |
| **Top-1 Retrieval Accuracy** | `100.0%` | `100.0%` | **Zero Accuracy Loss** |

## Multi-Domain Sparse Routing Engines (`v0.5.0`)

Beyond LLM KV-cache and RAG pruning (`XMatchGate`, `TorchXMatchGate`, `TritonXMatchGate`), `xmatch-gate` ships four specialized V10.5/V11.0 routing gates for real-time spatial, security, gaming, and financial telemetry streams:

| Engine Class | Domain | Workload Tested | Throughput / Latency | Volume Pruned | Recall |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`Voxel3DXMatchGate`** | 3D Spatial / LiDAR (`V11.0`) | `32 × 32 × 32` (`32,768` voxels) | **`3.84 ms / frame`** (`~260 FPS` CPU) | **`-99.9%`** | **`100.0%`** |
| **`SIEMXMatchGate`** | Cybersecurity Telemetry | `100,000` host log events | **`2,408,203 events/sec`** (`41.5 ms`) | **`-99.9%`** | **`100.0%`** |
| **`NPCXMatchGate`** | Open-World Game AI | `10,000` NPCs × `60` frames | **`0.25 ms / frame`** (`2.3×` speedup) | **`-99.8%`** | **`100.0%`** |
| **`MarketXMatchGate`** | High-Frequency Market Ticks | `100,000` order-book ticks | **`1,634,562 ticks/sec`** (`61.2 ms`) | **`-99.9%`** | **`100.0%`** |

## Installation & Quick Start

```bash
# Install globally from PyPI
pip install xmatch-gate

# Or install directly from GitHub source
pip install git+https://github.com/GetRektScrub69/X_MATCH.git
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
