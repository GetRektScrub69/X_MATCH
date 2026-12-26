from __future__ import annotations

from .bouquet import (
    BouquetQueryResult,
    BouquetShardRouter,
    ElasticCapManager,
    ElasticQueryResult,
)
from .bridge import BoundaryBridge, BoundaryBridgeResult, StraddlingPacket
from .coprime_sync import CoprimeSyncNode, CoprimeSyncPacket
from .governor import GovernorDecision, GravitationalRateGovernor
from .livelock import AgentLivelockGuard, LivelockStepResult
from .novelty import InverseXMatchGate
from .numpy_gate import XMatchGate
from .octree3d import OctreeStepResult, SparseOctreeXMatchGate
from .rag_filter import RAGFilterResult, XMatchRAGFilter
from .relational_agents import (
    AgentMemoryNode,
    MergeReport,
    MultiAgentContextMerger,
    SlotEntry,
)
from .relational_merge import (
    MergeMode,
    MergeOutcome,
    RelationalMergeEngine,
    RelationalSlot,
)
from .scheduler import ScheduledEventResult, TicklessXMatchScheduler
from .spherical import SphericalQueryResult, SphericalXMatchGate
from .state_engine import StepResult, WORMBlockStore, XMatchStateEngine
from .telemetry import (
    MarketXMatchGate,
    NPCXMatchGate,
    SIEMXMatchGate,
    Voxel3DXMatchGate,
)

try:
    from .torch_gate import TorchXMatchGate
except Exception:  # pragma: no cover - optional torch dependency
    TorchXMatchGate = None  # type: ignore[assignment]

try:
    from .triton_gate import TritonXMatchGate
except Exception:  # pragma: no cover - optional triton/cuda dependency
    TritonXMatchGate = None  # type: ignore[assignment]

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "XMatchGate",
    "TorchXMatchGate",
    "TritonXMatchGate",
    "XMatchRAGFilter",
    "RAGFilterResult",
    "SlotEntry",
    "AgentMemoryNode",
    "MergeReport",
    "MultiAgentContextMerger",
    "StepResult",
    "WORMBlockStore",
    "XMatchStateEngine",
    "InverseXMatchGate",
    "CoprimeSyncPacket",
    "CoprimeSyncNode",
    "ScheduledEventResult",
    "TicklessXMatchScheduler",
    "OctreeStepResult",
    "SparseOctreeXMatchGate",
    "LivelockStepResult",
    "AgentLivelockGuard",
    "SphericalQueryResult",
    "SphericalXMatchGate",
    "MergeMode",
    "RelationalSlot",
    "MergeOutcome",
    "RelationalMergeEngine",
    "GovernorDecision",
    "GravitationalRateGovernor",
    "StraddlingPacket",
    "BoundaryBridgeResult",
    "BoundaryBridge",
    "BouquetQueryResult",
    "BouquetShardRouter",
    "ElasticQueryResult",
    "ElasticCapManager",
    "Voxel3DXMatchGate",
    "SIEMXMatchGate",
    "NPCXMatchGate",
    "MarketXMatchGate",
]
