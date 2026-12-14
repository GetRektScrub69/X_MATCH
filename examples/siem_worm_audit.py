from __future__ import annotations

import pathlib
import tempfile
from X_MatchGate import WORMBlockStore, XMatchStateEngine


def run_siem_worm_demo() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        audit_log = pathlib.Path(tmpdir) / "fintech_compliance_worm.ndjson"

        engine = XMatchStateEngine(
            fade=0.85,
            beta=0.06,
            ram_cap=16,
            dump_cap=16,
            worm_path=audit_log,
            worm_fsync=True,
        )

        # Stream 5,000 events: routine traffic + urgent alerts + recurring slow-burn probe
        for t in range(5_000):
            if t in (120, 2450):
                engine.step(
                    live_signal=0.92,
                    key=f"fraud_spike_{t}",
                    wrap_record={"alert": "VELOCITY_BREACH", "tick": t, "acct": "AU-9041"},
                )
            elif 400 <= t <= 425 and t % 5 == 0:
                engine.step(
                    live_signal=0.0,
                    near_miss=("slow_enum_ip_10_4_8_19", 0.88),
                )
            else:
                engine.step(live_signal=0.02)

        disk_bytes = audit_log.stat().st_size
        extents_written = engine.worm_store.count
        tip_before = engine.worm_store.tip_hash

        # Simulate process restart: reopen WORM file & verify BLAKE2b Merkle chain
        recovered_store = WORMBlockStore(path=audit_log)
        assert recovered_store.count == extents_written
        assert recovered_store.tip_hash == tip_before
        assert recovered_store.verify_integrity() is True
        first_record = recovered_store.page_in(0)

        # Simulate insider tampering: flip 1 byte on disk and verify detection
        raw = audit_log.read_text(encoding="utf-8")
        audit_log.write_text(raw.replace("AU-9041", "AU-9042", 1), encoding="utf-8")

        tamper_caught = False
        try:
            WORMBlockStore(path=audit_log)
        except ValueError as exc:
            tamper_caught = "WORM_TAMPER_DETECTED" in str(exc)

        print(f"Events: 5,000 | Disk Writes: {extents_written} (-{(1 - extents_written / 5000) * 100:.2f}% IOPS Saved)")
        print(f"Footprint: {disk_bytes} bytes | Core RAM Slots: {len(engine.main_ram)}")
        print(f"Recovered: {recovered_store.count} extents | PageIn[0]: {first_record}")
        print(f"1-Byte Tamper Caught: {tamper_caught}")


if __name__ == "__main__":
    run_siem_worm_demo()
