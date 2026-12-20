from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from .state_engine import WORMBlockStore

@dataclass(frozen=True)
class GuardStepResult:
    step: int
    signature: str
    is_repeat: bool
    spiral_salience: float
    gate: int
    tokens_saved_est: int
    break_reason: str | None

class AgentLivelockGuard:
    """Detects and halts runaway LLM agent tool-call & reasoning spirals in O(1) memory."""

    def __init__(
        self,
        fade: float = 0.80,
        capacity: float = 0.48,
        max_exact_repeats: int = 2,
        window_size: int = 16,
        avg_step_tokens: int = 450,
        worm_path: str | Path | None = None,
        worm_fsync: bool = True,
    ):
        if max_exact_repeats < 1:
            raise ValueError("Require max_exact_repeats >= 1")
        self.fade = float(fade)
        self.capacity = float(capacity)
        self.max_exact_repeats = int(max_exact_repeats)
        self.window_size = max(2, int(window_size))
        self.avg_step_tokens = int(avg_step_tokens)

        self._step = 0
        self._salience = 0.0
        self._recent_sigs: list[str] = []
        self._sig_counts: dict[str, int] = {}
        self.worm_store = WORMBlockStore(path=worm_path, fsync=worm_fsync)

    @staticmethod
    def _compute_signature(tool_name: str, args_summary: str, status: str) -> str:
        canonical = f"{tool_name.strip().lower()}|{args_summary.strip()}|{status.strip().lower()}"
        return hashlib.blake2b(canonical.encode("utf-8"), digest_size=8).hexdigest()

    def observe_step(
        self,
        tool_name: str,
        args_summary: str = "",
        status: str = "ok",
        remaining_budget_steps: int = 10,
    ) -> GuardStepResult:
        t = self._step
        self._step += 1

        sig = self._compute_signature(tool_name, args_summary, status)
        prior_hits = self._sig_counts.get(sig, 0)
        is_repeat = prior_hits > 0

        strain_input = 1.0 if is_repeat else 0.0
        self._salience = self.fade * self._salience + (1.0 - self.fade) * strain_input

        self._recent_sigs.append(sig)
        self._sig_counts[sig] = prior_hits + 1
        if len(self._recent_sigs) > self.window_size:
            evicted = self._recent_sigs.pop(0)
            new_cnt = self._sig_counts[evicted] - 1
            if new_cnt <= 0:
                del self._sig_counts[evicted]
            else:
                self._sig_counts[evicted] = new_cnt

        current_repeats = self._sig_counts[sig] - 1
        tripped = (current_repeats >= self.max_exact_repeats) or (self._salience >= self.capacity)

        if tripped:
            reason = (
                f"EXACT_REPEAT_STREAK({current_repeats})"
                if current_repeats >= self.max_exact_repeats
                else f"SPIRAL_SALIENCE_OVERFLOW({self._salience:.3f}>={self.capacity})"
            )
            saved_tokens = max(0, int(remaining_budget_steps)) * self.avg_step_tokens
            self.worm_store.append_extent(
                event_type="LIVELOCK_BREAK",
                prime_modulus=37,
                payload={
                    "step": t,
                    "tool": tool_name,
                    "sig": sig,
                    "reason": reason,
                    "saved_tokens": saved_tokens,
                },
            )
            return GuardStepResult(
                step=t,
                signature=sig,
                is_repeat=is_repeat,
                spiral_salience=round(self._salience, 4),
                gate=1,
                tokens_saved_est=saved_tokens,
                break_reason=reason,
            )

        return GuardStepResult(
            step=t,
            signature=sig,
            is_repeat=is_repeat,
            spiral_salience=round(self._salience, 4),
            gate=0,
            tokens_saved_est=0,
            break_reason=None,
        )

    def reset(self) -> None:
        self._step = 0
        self._salience = 0.0
        self._recent_sigs.clear()
        self._sig_counts.clear()
