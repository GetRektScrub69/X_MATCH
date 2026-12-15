from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EngineStepResult:
    tick: int
    top_gate: int
    recycle_gate: int
    bus_load: float
    ram_size: int
    dump_size: int
    worm_extents: int


@dataclass(frozen=True)
class MerkleInclusionProof:
    idx: int
    total_extents: int
    leaf_hash: str
    merkle_root: str
    siblings: list[tuple[str, str]]  # (direction: 'L'|'R', sibling_hash)
    record: dict


class WORMBlockStore:
    """Append-only (WORM) store with sequential BLAKE2b chain + O(log N) Merkle inclusion proofs."""

    def __init__(
        self,
        path: str | Path | None = None,
        fsync: bool = True,
        keep_in_memory: bool | None = None,
    ):
        self._path = Path(path) if path is not None else None
        self._fsync = bool(fsync)
        self._keep_in_memory = (self._path is None) if keep_in_memory is None else bool(keep_in_memory)

        self._extents: list[dict] = []
        self._offsets: list[tuple[int, int]] = []
        self._leaf_hashes: list[str] = []
        self._tip_hash: str = "GENESIS_00000000"
        self._count: int = 0
        self._log_prime_sum: float = 0.0

        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if self._path.exists() and self._path.stat().st_size > 0:
                self._recover_and_verify_disk()

    @property
    def count(self) -> int:
        return self._count

    @property
    def chebyshev_index(self) -> float:
        return self._log_prime_sum

    @property
    def tip_hash(self) -> str:
        return self._tip_hash

    @property
    def merkle_root(self) -> str:
        if not self._leaf_hashes:
            return "EMPTY_MERKLE_00000000"
        return self._build_tree_levels()[-1][0]

    @staticmethod
    def _compute_hash(prev_hash: str, event_type: str, prime_modulus: int, payload: dict) -> str:
        raw_blob = f"{prev_hash}|{event_type}|{int(prime_modulus)}|{sorted(payload.items())}"
        return hashlib.blake2b(raw_blob.encode("utf-8"), digest_size=12).hexdigest()

    @staticmethod
    def _hash_pair(left_hash: str, right_hash: str) -> str:
        pair_blob = f"NODE|{left_hash}|{right_hash}".encode("utf-8")
        return hashlib.blake2b(pair_blob, digest_size=12).hexdigest()

    def _build_tree_levels(self) -> list[list[str]]:
        levels: list[list[str]] = [list(self._leaf_hashes)]
        while len(levels[-1]) > 1:
            curr = levels[-1]
            nxt: list[str] = []
            for i in range(0, len(curr), 2):
                left = curr[i]
                right = curr[i + 1] if (i + 1) < len(curr) else left
                nxt.append(self._hash_pair(left, right))
            levels.append(nxt)
        return levels

    def _recover_and_verify_disk(self) -> None:
        assert self._path is not None
        prev = "GENESIS_00000000"
        with self._path.open("rb") as fh:
            while True:
                offset = fh.tell()
                raw_line = fh.readline()
                if not raw_line:
                    break
                ext = json.loads(raw_line.decode("utf-8"))
                expected = self._compute_hash(prev, ext["type"], ext["prime"], ext["payload"])
                if ext.get("prev_hash") != prev or ext.get("hash") != expected:
                    raise ValueError(f"WORM_TAMPER_DETECTED at extent index {ext.get('idx')}")
                prev = ext["hash"]
                self._offsets.append((offset, len(raw_line)))
                self._leaf_hashes.append(prev)
                self._log_prime_sum += math.log(max(2, int(ext["prime"])))
                self._count += 1
                if self._keep_in_memory:
                    self._extents.append(ext)
        self._tip_hash = prev

    def append_extent(self, event_type: str, prime_modulus: int, payload: dict) -> str:
        pm = int(prime_modulus)
        clean_payload = dict(payload)
        extent_hash = self._compute_hash(self._tip_hash, event_type, pm, clean_payload)
        record = {
            "idx": self._count,
            "prev_hash": self._tip_hash,
            "hash": extent_hash,
            "type": event_type,
            "prime": pm,
            "payload": clean_payload,
        }

        if self._path is not None:
            encoded = (json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
            with self._path.open("ab") as fh:
                offset = fh.tell()
                fh.write(encoded)
                fh.flush()
                if self._fsync:
                    os.fsync(fh.fileno())
            self._offsets.append((offset, len(encoded)))

        if self._keep_in_memory:
            self._extents.append(record)

        self._leaf_hashes.append(extent_hash)
        self._tip_hash = extent_hash
        self._count += 1
        self._log_prime_sum += math.log(max(2, pm))
        return extent_hash

    def _read_record(self, idx: int) -> dict | None:
        if not (0 <= idx < self._count):
            return None
        if self._keep_in_memory:
            return dict(self._extents[idx])
        if self._path is not None:
            offset, length = self._offsets[idx]
            with self._path.open("rb") as fh:
                fh.seek(offset)
                return json.loads(fh.read(length).decode("utf-8"))
        return None

    def page_in(self, idx: int) -> dict | None:
        rec = self._read_record(idx)
        return dict(rec["payload"]) if rec is not None else None

    def prove_extent(self, idx: int) -> MerkleInclusionProof:
        """Generates a compact O(log2 N) Merkle inclusion proof for extent `idx`."""
        rec = self._read_record(idx)
        if rec is None:
            raise IndexError(f"Extent index {idx} out of range [0, {self._count})")

        levels = self._build_tree_levels()
        siblings: list[tuple[str, str]] = []
        pos = idx
        for level in levels[:-1]:
            if pos % 2 == 0:
                sib_hash = level[pos + 1] if (pos + 1) < len(level) else level[pos]
                siblings.append(("R", sib_hash))
            else:
                siblings.append(("L", level[pos - 1]))
            pos //= 2

        return MerkleInclusionProof(
            idx=idx,
            total_extents=self._count,
            leaf_hash=rec["hash"],
            merkle_root=levels[-1][0],
            siblings=siblings,
            record=rec,
        )

    @classmethod
    def verify_inclusion_proof(cls, proof: MerkleInclusionProof, trusted_root: str) -> bool:
        """Stateless auditor check: verifies an extent against `trusted_root` in O(log2 N) hashes."""
        rec = proof.record
        recomputed_leaf = cls._compute_hash(
            rec["prev_hash"], rec["type"], rec["prime"], rec["payload"]
        )
        if recomputed_leaf != proof.leaf_hash or rec.get("hash") != recomputed_leaf:
            return False

        acc = recomputed_leaf
        for direction, sib_hash in proof.siblings:
            if direction == "R":
                acc = cls._hash_pair(acc, sib_hash)
            elif direction == "L":
                acc = cls._hash_pair(sib_hash, acc)
            else:
                return False
        return acc == trusted_root and proof.merkle_root == trusted_root

    def verify_integrity(self) -> bool:
        prev = "GENESIS_00000000"
        if self._path is not None:
            if not self._path.exists():
                return self._count == 0
            seen = 0
            with self._path.open("rb") as fh:
                for raw_line in fh:
                    ext = json.loads(raw_line.decode("utf-8"))
                    expected = self._compute_hash(prev, ext["type"], ext["prime"], ext["payload"])
                    if ext.get("prev_hash") != prev or ext.get("hash") != expected:
                        return False
                    prev = ext["hash"]
                    seen += 1
            return seen == self._count and prev == self._tip_hash

        for ext in self._extents:
            expected = self._compute_hash(prev, ext["type"], ext["prime"], ext["payload"])
            if ext["prev_hash"] != prev or ext["hash"] != expected:
                return False
            prev = ext["hash"]
        return prev == self._tip_hash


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
        worm_path: str | Path | None = None,
        worm_fsync: bool = True,
    ):
        self.fade = float(fade)
        self.beta = float(beta)
        self.top_thresh = float(top_thresh)
        self.patch_thresh = float(patch_thresh)
        self.bus_quiet_thresh = float(bus_quiet_thresh)
        self.coprime_stride = max(2, int(coprime_stride))
        self.ram_cap = max(1, int(ram_cap))
        self.dump_cap = max(1, int(dump_cap))

        max_safe_beta = 0.5 * (1.0 - self.fade)
        if self.beta >= max_safe_beta:
            raise ValueError(f"BOOT_REJECTED: beta={self.beta} >= stability ceiling {max_safe_beta:.4f}")

        self._tick = 0
        self.top_salience = 0.0
        self.bus_load = 0.0
        self.main_ram: dict[str, float] = {}
        self.dump_ring: dict[str, dict] = {}
        self.worm_store = WORMBlockStore(path=worm_path, fsync=worm_fsync)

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
        self.top_salience = 0.0
        self.bus_load = 0.0
        self.main_ram.clear()
        self.dump_ring.clear()
