from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import numpy as np
from .state_engine import WORMBlockStore

class MergeMode(IntEnum):
    ANNIHILATE = 0   # 1 + 1 -> 0 (Contradictory / superseded claims cancel out)
    FUSE = 1         # 1 + 1 -> 1 (Congruent claims merge into 1 reinforced slot)
    COEXIST = 2      # 1 + 1 -> 2 (Independent orthogonal claims remain separate)
    ENTANGLE = 3     # 1 + 1 -> 3 (Distinct claims bound under shared relational link_key)

@dataclass
class RelationalSlot:
    slot_id: str
    group_id: str
    text: str
    vec: np.ndarray
    polarity: int = 1
    salience: float = 0.80
    link_key: str | None = None
    entangled_with: tuple[str, ...] = ()

@dataclass(frozen=True)
class CollisionOutcome:
    mode: MergeMode
    cos_sim: float
    surviving_slots: list[RelationalSlot]
    invariant_id: str | None = None

class RelationalMergeEngine:
    """Deterministic 4-mode ({0, 1, 2, 3}) semantic collision resolver for agent memory."""

    def __init__(
        self,
        sim_thresh: float = 0.72,
        worm_path: str | Path | None = None,
        worm_fsync: bool = True,
    ):
        self.sim_thresh = float(sim_thresh)
        self.worm_store = WORMBlockStore(path=worm_path, fsync=worm_fsync)

    @staticmethod
    def _unit(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        return arr / max(float(np.linalg.norm(arr)), 1e-8)

    def resolve_pair(self, a: RelationalSlot, b: RelationalSlot) -> CollisionOutcome:
        va = self._unit(a.vec)
        vb = self._unit(b.vec)
        cos_sim = float(np.clip(va @ vb, -1.0, 1.0))

        if cos_sim >= self.sim_thresh:
            if (a.polarity * b.polarity) < 0:
                self.worm_store.append_extent(
                    event_type="MODE_0_ANNIHILATE",
                    prime_modulus=41,
                    payload={"slot_a": a.slot_id, "slot_b": b.slot_id, "cos": round(cos_sim, 4)},
                )
                return CollisionOutcome(
                    mode=MergeMode.ANNIHILATE,
                    cos_sim=round(cos_sim, 4),
                    surviving_slots=[],
                )

            fused_vec = self._unit(va + vb)
            winner_text = a.text if a.salience >= b.salience else b.text
            fused = RelationalSlot(
                slot_id=f"{a.slot_id}+{b.slot_id}",
                group_id=a.group_id,
                text=winner_text,
                vec=fused_vec,
                polarity=a.polarity,
                salience=min(1.0, max(a.salience, b.salience) + 0.12),
                link_key=a.link_key or b.link_key,
                entangled_with=tuple(sorted(set(a.entangled_with + b.entangled_with))),
            )
            return CollisionOutcome(
                mode=MergeMode.FUSE,
                cos_sim=round(cos_sim, 4),
                surviving_slots=[fused],
            )

        if a.link_key is not None and a.link_key == b.link_key:
            inv_id = f"omega_{a.link_key}"
            sa = RelationalSlot(
                slot_id=a.slot_id,
                group_id=a.group_id,
                text=a.text,
                vec=va,
                polarity=a.polarity,
                salience=a.salience,
                link_key=a.link_key,
                entangled_with=tuple(sorted(set(a.entangled_with + (b.slot_id,)))),
            )
            sb = RelationalSlot(
                slot_id=b.slot_id,
                group_id=b.group_id,
                text=b.text,
                vec=vb,
                polarity=b.polarity,
                salience=b.salience,
                link_key=b.link_key,
                entangled_with=tuple(sorted(set(b.entangled_with + (a.slot_id,)))),
            )
            self.worm_store.append_extent(
                event_type="MODE_3_ENTANGLE",
                prime_modulus=43,
                payload={"invariant": inv_id, "slot_a": a.slot_id, "slot_b": b.slot_id},
            )
            return CollisionOutcome(
                mode=MergeMode.ENTANGLE,
                cos_sim=round(cos_sim, 4),
                surviving_slots=[sa, sb],
                invariant_id=inv_id,
            )

        return CollisionOutcome(
            mode=MergeMode.COEXIST,
            cos_sim=round(cos_sim, 4),
            surviving_slots=[a, b],
        )
