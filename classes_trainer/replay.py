"""StratifiedReplayBuffer: Equal-Share Continual Memory Manager (IGCT v0.3.0).

Copyright 2026 Petros Petrakis (Πέτρος Πετράκης)
Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).

Prevents intermediate-grade dilution (observed in 3-seed validation when multiple
graduated grades shared a single pooled tensor) by:
  1. Assigning dedicated per-grade sub-batch slots whenever `total_replay_slots >= num_graduated`.
  2. Falling back automatically to a deterministic Stratified Round-Robin pool selector when
     `num_graduated > total_replay_slots`, guaranteeing exact `1 / num_graduated` representation
     for every past Grade regardless of pool token length!
  3. Also supporting General-Language Anchor Replay during standalone Reasoning SFT.
"""

from typing import Any

from classes_trainer.core import PoolType


class StratifiedReplayBuffer:
    """Manages graduated Grade pools and builds balanced replay mixes."""

    def __init__(self) -> None:
        self._graduated: dict[str, PoolType] = {}
        self._order: list[str] = []
        self._rr_cursor: int = 0

    @property
    def graduated_keys(self) -> list[str]:
        return list(self._order)

    def register_grade(self, pool_key: str, pool: PoolType) -> None:
        """Registers a graduated Grade pool (or general-language anchor pool) into memory."""
        if pool_key not in self._graduated:
            self._order.append(pool_key)
        self._graduated[pool_key] = pool

    def export_pools(self, round_robin_key: str = "__stratified_rr__") -> dict[str, Any]:
        """Exports registered pools plus a dynamic round-robin callable selector."""
        out: dict[str, Any] = dict(self._graduated)
        if self._order:
            out[round_robin_key] = self._next_round_robin_pool
        return out

    def _next_round_robin_pool(self) -> PoolType:
        if not self._order:
            raise RuntimeError("No graduated pools registered in StratifiedReplayBuffer.")
        key = self._order[self._rr_cursor % len(self._order)]
        self._rr_cursor += 1
        return self._graduated[key]

    def build_replay_mix(
        self,
        total_replay_slots: int,
        round_robin_key: str = "__stratified_rr__",
    ) -> list[tuple[str, int, bool]]:
        """Allocates `total_replay_slots` evenly across all registered past Grades.

        - If `total_replay_slots >= len(graduated)`: gives every past Grade explicit dedicated slots.
        - If `0 < total_replay_slots < len(graduated)`: emits `total_replay_slots` calls of `round_robin_key`
          (`1` slot per entry) so each call advances the round-robin cursor across distinct past Grades!
        """
        n_past = len(self._order)
        if n_past == 0 or total_replay_slots <= 0:
            return []

        if total_replay_slots >= n_past:
            base = total_replay_slots // n_past
            rem = total_replay_slots % n_past
            mix: list[tuple[str, int, bool]] = []
            for idx, key in enumerate(self._order):
                slots = base + (1 if idx < rem else 0)
                if slots > 0:
                    mix.append((key, slots, False))
            return mix

        # More past grades than slots: emit 1-slot round-robin entries so a single step
        # still draws from `total_replay_slots` distinct past grades!
        return [(round_robin_key, 1, False) for _ in range(total_replay_slots)]
