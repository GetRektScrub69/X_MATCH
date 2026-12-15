from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from .state_engine import WORMBlockStore

@dataclass(frozen=True)
class SyncPacket:
    sender_id: str
    tick: int
    residues: tuple[int, int, int]
    auth_tag: str
    key: str
    value: float

class CoprimeSyncNode:
    """Zero-handshake distributed sync node staying aligned via shared coprime seed."""

    def __init__(
        self,
        node_id: str,
        primes: tuple[int, int, int] = (17, 19, 23),
        seed: int = 2026,
        fade: float = 0.85,
        capacity: float = 0.35,
        discharge_on_emit: bool = True,
        worm_path: str | Path | None = None,
        worm_fsync: bool = True,
    ):
        p0, p1, p2 = int(primes[0]), int(primes[1]), int(primes[2])
        if p0 < 2 or p1 < 2 or p2 < 2:
            raise ValueError("Primes must be >= 2")
        if math.gcd(p0, p1) != 1 or math.gcd(p1, p2) != 1 or math.gcd(p0, p2) != 1:
            raise ValueError("Primes must be pairwise coprime")

        self.node_id = str(node_id)
        self.primes = (p0, p1, p2)
        self.period = p0 * p1 * p2
        self.seed = int(seed)
        self.fade = float(fade)
        self.capacity = float(capacity)
        self.discharge_on_emit = bool(discharge_on_emit)

        self.salience = 0.0
        self.shared_ram: dict[str, float] = {}
        self.last_verified_tick = -1
        self.packets_sent = 0
        self.bytes_sent = 0
        self.spoofs_rejected = 0
        self.worm_store = WORMBlockStore(path=worm_path, fsync=worm_fsync)

    def coprime_residues(self, tick: int) -> tuple[int, int, int]:
        t_mod = int(tick) % self.period
        return (t_mod % self.primes[0], t_mod % self.primes[1], t_mod % self.primes[2])

    def _compute_tag(self, tick: int, residues: tuple[int, int, int], key: str, value: float) -> str:
        raw = f"{self.seed}|{int(tick)}|{residues}|{key}|{value:.6f}".encode("utf-8")
        return hashlib.blake2b(raw, digest_size=8).hexdigest()

    def expected_baseline_slot(self, tick: int, num_slots: int = 64) -> int:
        """Computes deterministic shared routing slot at `tick` with zero network traffic."""
        r0, r1, r2 = self.coprime_residues(tick)
        return (r0 * 31 + r1 * 17 + r2 * 13 + self.seed) % max(1, int(num_slots))

    def step_local(self, tick: int, signal: float, key: str, value: float) -> SyncPacket | None:
        self.salience = self.fade * self.salience + (1.0 - self.fade) * float(signal)
        eff = max(self.salience, float(signal))

        if eff <= self.capacity:
            return None

        clean_val = round(float(value), 6)
        self.shared_ram[key] = clean_val
        residues = self.coprime_residues(tick)
        tag = self._compute_tag(tick, residues, key, clean_val)
        pkt = SyncPacket(
            sender_id=self.node_id,
            tick=int(tick),
            residues=residues,
            auth_tag=tag,
            key=str(key),
            value=clean_val,
        )

        wire_bytes = len(
            json.dumps(
                {
                    "s": pkt.sender_id,
                    "t": pkt.tick,
                    "r": pkt.residues,
                    "a": pkt.auth_tag,
                    "k": pkt.key,
                    "v": pkt.value,
                },
                separators=(",", ":"),
            ).encode("utf-8")
        )
        self.packets_sent += 1
        self.bytes_sent += wire_bytes

        if self.discharge_on_emit:
            self.salience = 0.0

        self.worm_store.append_extent(
            event_type="COPRIME_SYNC_EMIT",
            prime_modulus=self.primes[0],
            payload={"tick": pkt.tick, "key": pkt.key, "value": pkt.value},
        )
        return pkt

    def receive_sync(self, pkt: SyncPacket, current_tick: int, max_skew: int = 1) -> bool:
        """0-RTT verification against local coprime clock and anti-replay window."""
        if pkt.tick <= self.last_verified_tick or abs(int(current_tick) - pkt.tick) > int(max_skew):
            self.spoofs_rejected += 1
            return False
        if pkt.residues != self.coprime_residues(pkt.tick):
            self.spoofs_rejected += 1
            return False
        expected_tag = self._compute_tag(pkt.tick, pkt.residues, pkt.key, pkt.value)
        if pkt.auth_tag != expected_tag:
            self.spoofs_rejected += 1
            return False

        self.shared_ram[pkt.key] = pkt.value
        self.last_verified_tick = pkt.tick
        self.worm_store.append_extent(
            event_type="COPRIME_SYNC_RECV",
            prime_modulus=self.primes[1],
            payload={"sender": pkt.sender_id, "tick": pkt.tick, "key": pkt.key, "value": pkt.value},
        )
        return True
