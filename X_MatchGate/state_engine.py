from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

@dataclass(frozen=True)
class EngineStepResult:
    tick: int
    top_gate: int
    recycle_gate: int
    bus_load: float
    ram_size: int
    dump_size: int
    worm_extents: int

class WORMBlockStore:
    """Append-only (WORM) external store with Merkle-linked coprime extent headers."""

    def __init__(self):
        self._extents: list[dict] = []
        self._log_prime_sum: float = 0.0

    @property
    def count(self) -> int:
        return len(self._extents)

    @property
    def chebyshev_index(self) -> float:
        return self._log_prime_sum

    def append_extent(self, event_type: str, prime_modulus: int, payload: dict) -> str:
        prev_hash = self._extents[-1]["hash"] if self._extents else "GENESIS_00000000"
        raw_blob = f"{prev_hash}|{event_type}|{prime_modulus}|{sorted(payload.items())}"
        extent_hash = hashlib.blake2b(raw_blob.encode(), digest_size=12).hexdigest()
        self._extents.append({
            "idx": len(self._extents),
            "prev_hash": prev_hash,
            "hash": extent_hash,
            "type": event_type,
            "prime": int(prime_modulus),
            "payload": dict(payload),
        })
        self._log_prime_sum += math.log(max(2, int(prime_modulus)))
        return extent_hash

    def page_in(self, idx: int) -> dict | None:
        if 0 <= idx < len(self._extents):
            return dict(self._extents[idx]["payload"])
        return None

    def verify_integrity(self) -> bool:
        prev = "GENESIS_00000000"
        for ext in self._extents:
            raw = f"{prev}|{ext['type']}|{ext['prime']}|{sorted(ext['payload'].items())}"
            expected = hashlib.blake2b(raw.encode(), digest_size=12).hexdigest()
            if ext["prev_hash"] != prev or ext["hash"] != expected:
                return False
            prev = ext["hash"]
        return True

class XMatchStateEngine:
    """DAG-booted V12.1 state engine with O(1) core bounds, Recycle sub-gate & WORM store."""

    def __init__(
        self,
        fade: float = 0.85,
        beta: float = 0.06,
        top_thresh: float = 0.35,
        patch_thresh: float = 0.50,
        bus_quiet_thresh: float = 0.25,
        coprime_stride: int = 7,
        ram_cap: int = 32,
        dump_cap: int = 16,
    ):
        self.fade = float(fade)
        self.beta = float(beta)
        self.top_thresh = float(top_thresh)
        self.patch_thresh = float(patch_thresh)
        self.bus_quiet_thresh = float(bus_quiet_thresh)
        self.coprime_stride = max(2, int(coprime_stride))
        self.ram_cap = max(1, int(ram_cap))
        self.dump_cap = max(1, int(dump_cap))

        # Phase 0-2: Meta DAG Boot Guard (blocks resonant feedback saturation)
        max_safe_beta = 0.5 * (1.0 - self.fade)
        if self.beta >= max_safe_beta:
            raise ValueError(f"BOOT_REJECTED: beta={self.beta} >= stability ceiling {max_safe_beta:.4f}")

        self._tick = 0
        self.top_salience = 0.0
        self.bus_load = 0.0
        self.main_ram: dict[str, float] = {}
        self.dump_ring: dict[str, dict] = {}
        self.worm_store = WORMBlockStore()

    def step(
        self,
        live_signal: float,
        key: str | None = None,
        near_miss: tuple[str, float] | None = None,
        wrap_record: dict | None = None,
    ) -> EngineStepResult:
        t = self._tick
        self._tick += 1

        ram_prior = min(1.0, sum(self.main_ram.values()) * self.beta) if live_signal > 0.05 else 0.0
        raw_top = min(1.0, live_signal + ram_prior)
        self.top_salience = self.fade * self.top_salience + (1.0 - self.fade) * raw_top
        eff_top = max(self.top_salience, raw_top)

        top_gate = 1 if (live_signal > 0.05 and eff_top > self.top_thresh) else 0
        if top_gate == 1:
            slot_key = key if key is not None else f"slot_{t % self.ram_cap}"
            if len(self.main_ram) >= self.ram_cap and slot_key not in self.main_ram:
                del self.main_ram[next(iter(self.main_ram))]
            self.main_ram[slot_key] = round(eff_top, 4)
            self.bus_load = min(1.0, self.fade * self.bus_load + 0.45)
        else:
            self.bus_load *= self.fade

        if wrap_record is not None:
            self.worm_store.append_extent("DECOHERENCE_WRAP", prime_modulus=17, payload=wrap_record)

        if near_miss is not None and top_gate == 0:
            nk, nval = near_miss
            if nk in self.dump_ring:
                self.dump_ring[nk]["salience"] = min(1.0, self.dump_ring[nk]["salience"] + 0.28)
                self.dump_ring[nk]["val"] = nval
            else:
                if len(self.dump_ring) >= self.dump_cap:
                    coldest = min(self.dump_ring, key=lambda x: self.dump_ring[x]["salience"])
                    del self.dump_ring[coldest]
                self.dump_ring[nk] = {"salience": 0.32, "val": nval}

        recycle_gate = 0
        if self.bus_load < self.bus_quiet_thresh and (t % self.coprime_stride) == 0 and self.dump_ring:
            best_k = max(self.dump_ring, key=lambda x: self.dump_ring[x]["salience"])
            if self.dump_ring[best_k]["salience"] >= self.patch_thresh:
                recycle_gate = 1
                if len(self.main_ram) >= self.ram_cap and best_k not in self.main_ram:
                    del self.main_ram[next(iter(self.main_ram))]
                val = self.dump_ring.pop(best_k)["val"]
                self.main_ram[best_k] = val
                self.worm_store.append_extent("RECYCLE_CHECKPOINT", prime_modulus=23, payload={best_k: val})

        for k in self.dump_ring:
            self.dump_ring[k]["salience"] *= 0.99

        return EngineStepResult(
            tick=t,
            top_gate=top_gate,
            recycle_gate=recycle_gate,
            bus_load=round(self.bus_load, 4),
            ram_size=len(self.main_ram),
            dump_size=len(self.dump_ring),
            worm_extents=self.worm_store.count,
        )

    def erase_core(self) -> None:
        """Flushes volatile core registers without altering WORM external storage."""
        self.top_salience = 0.0
        self.bus_load = 0.0
        self.main_ram.clear()
        self.dump_ring.clear()
