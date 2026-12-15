from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from .state_engine import WORMBlockStore


@dataclass
class MemorySlot:
    slot_id: str
    group_id: str
    text: str
    tokens: int
    salience: float
    source_agent: str


@dataclass(frozen=True)
class MergeReport:
    naive_tokens: int
    merged_tokens: int
    max_tokens: int
    kept_ids: list[str]
    wrapped_ids: list[str]
    worm_extents: int


class AgentMemoryNode:
    """Bounded O(1) agent memory node with Dump Ring & Merkle-verified WORM archive."""

    def __init__(
        self,
        name: str,
        fade: float = 0.85,
        dump_cap: int = 16,
        worm_path: str | Path | None = None,
        worm_fsync: bool = True,
    ):
        self.name = name
        self.fade = float(fade)
        self.dump_cap = max(1, int(dump_cap))
        self.ram: dict[str, MemorySlot] = {}
        self.dump_ring: dict[str, MemorySlot] = {}
        self.worm_store = WORMBlockStore(path=worm_path, fsync=worm_fsync)

    @property
    def active_tokens(self) -> int:
        return sum(s.tokens for s in self.ram.values())

    def ingest(
        self,
        slot_id: str,
        group_id: str,
        text: str,
        tokens: int,
        salience: float,
    ) -> None:
        for s in self.ram.values():
            s.salience *= self.fade

        if slot_id in self.ram:
            existing = self.ram[slot_id]
            existing.salience = min(1.0, max(existing.salience, float(salience)) + 0.15)
            existing.text = text
            existing.tokens = int(tokens)
        else:
            self.ram[slot_id] = MemorySlot(
                slot_id=slot_id,
                group_id=group_id,
                text=text,
                tokens=int(tokens),
                salience=float(salience),
                source_agent=self.name,
            )

    def render_context(self) -> list[MemorySlot]:
        return list(self.ram.values())


class MultiAgentContextMerger:
    """Relational observer-merge & token-cap capacity-wrap controller for multi-agent handoffs."""

    def __init__(self, max_tokens: int = 2048, congruence_boost: float = 0.25):
        if max_tokens < 1:
            raise ValueError("Require max_tokens >= 1")
        self.max_tokens = int(max_tokens)
        self.congruence_boost = float(congruence_boost)

    def merge(
        self,
        agent_a: AgentMemoryNode,
        agent_b: AgentMemoryNode,
        joint_name: str = "JointAgent",
        worm_path: str | Path | None = None,
    ) -> tuple[AgentMemoryNode, MergeReport]:
        joint = AgentMemoryNode(
            name=joint_name,
            fade=min(agent_a.fade, agent_b.fade),
            dump_cap=max(agent_a.dump_cap, agent_b.dump_cap),
            worm_path=worm_path,
        )
        merged_pool: dict[str, MemorySlot] = {}

        for src in (agent_a, agent_b):
            for sid, slot in src.ram.items():
                if sid in merged_pool:
                    merged_pool[sid].salience = min(
                        1.0, max(merged_pool[sid].salience, slot.salience) + self.congruence_boost
                    )
                    merged_pool[sid].source_agent = f"{merged_pool[sid].source_agent}+{slot.source_agent}"
                else:
                    merged_pool[sid] = MemorySlot(
                        slot_id=slot.slot_id,
                        group_id=slot.group_id,
                        text=slot.text,
                        tokens=slot.tokens,
                        salience=slot.salience,
                        source_agent=slot.source_agent,
                    )

        ranked = sorted(merged_pool.values(), key=lambda s: s.salience, reverse=True)
        used_tokens = 0
        wrapped_ids: list[str] = []

        for slot in ranked:
            if used_tokens + slot.tokens <= self.max_tokens:
                joint.ram[slot.slot_id] = slot
                used_tokens += slot.tokens
            else:
                wrapped_ids.append(slot.slot_id)
                if len(joint.dump_ring) >= joint.dump_cap:
                    coldest = min(joint.dump_ring, key=lambda k: joint.dump_ring[k].salience)
                    del joint.dump_ring[coldest]
                joint.dump_ring[slot.slot_id] = slot
                joint.worm_store.append_extent(
                    event_type="TOKEN_WRAP_EVICTION",
                    prime_modulus=17,
                    payload={"slot_id": slot.slot_id, "group_id": slot.group_id, "tokens": slot.tokens},
                )

        report = MergeReport(
            naive_tokens=agent_a.active_tokens + agent_b.active_tokens,
            merged_tokens=joint.active_tokens,
            max_tokens=self.max_tokens,
            kept_ids=list(joint.ram.keys()),
            wrapped_ids=wrapped_ids,
            worm_extents=joint.worm_store.count,
        )
        return joint, report

    def recycle_followup(self, joint: AgentMemoryNode, query_group: str) -> str | None:
        """Promotes the warmest Dump Ring slot matching `query_group` back into active RAM under `max_tokens`."""
        candidates = [s for s in joint.dump_ring.values() if s.group_id == query_group]
        if not candidates:
            return None
        target = max(candidates, key=lambda s: s.salience)

        while joint.active_tokens + target.tokens > self.max_tokens and joint.ram:
            coldest_id = min(joint.ram, key=lambda k: joint.ram[k].salience)
            evicted = joint.ram.pop(coldest_id)
            joint.worm_store.append_extent(
                event_type="RECYCLE_SWAP_OUT",
                prime_modulus=23,
                payload={"slot_id": evicted.slot_id, "tokens": evicted.tokens},
            )

        if joint.active_tokens + target.tokens <= self.max_tokens:
            del joint.dump_ring[target.slot_id]
            target.salience = min(1.0, target.salience + 0.30)
            joint.ram[target.slot_id] = target
            return target.slot_id
        return None
