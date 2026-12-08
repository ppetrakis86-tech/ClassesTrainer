"""ClassesCore: Model- & Data-Agnostic Grade-by-Grade Cyclic WSD Trainer (IGCT v0.3.0).

Copyright 2026 Petros Petrakis (Πέτρος Πετράκης)
Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).

Supports:
  1. Pure Continual Pre-Training (1D contiguous token tensors `torch.Tensor`).
  2. Masked SFT / Reasoning Fine-Tuning (`dict` or `MaskedDataset` with `input_ids` and `labels`
     where prompt positions carry `ignore_index = -100`).
  3. Hybrid Co-Training or Two-Step Grades (`Study -> Exam` via sequential GradeSpecs) mixing
     pretrain pools and masked SFT reasoning pools inside the exact same batch!
  4. Pluggable `TrainerHook` callbacks (auto-attaches `TopIcElasticHook` when SOM hooks exist).
"""

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn

from classes_trainer.hooks import TopIcElasticHook, TrainerHook

PoolType = torch.Tensor | dict[str, torch.Tensor]


@dataclass
class GradeSpec:
    """Defines one sequential Grade (Τάξη) or Fine-Tuning Stage in the curriculum."""

    name: str
    steps: int
    peak_lr: float
    end_lr: float
    warmup_steps: int = 80
    cooldown_steps: int = 200
    # List of (pool_key, sub_batch_size, progressive_window)
    mix: list[tuple[str, int, bool]] = field(default_factory=list)
    # Optional SOM topographic elasticity parameters (used only if TopIcElasticHook is active)
    som_start_sigma: float = 1.25
    som_floor_sigma: float = 0.85
    som_start_eta: float = 0.03
    som_floor_eta: float = 0.012
    som_pulse_steps: int = 300


def sample_subbatch(
    pool: PoolType,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    progressive_frac: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples `(x, y)` from either a 1D contiguous token stream OR a pre-padded masked SFT dict.

    Supported pool formats:
      - `torch.Tensor` (1D `[N]`): Contiguous stream for causal LM pretraining (`y = x_shifted`).
      - `dict` with `{"input_ids": Tensor[M, seq_len], "labels": Tensor[M, seq_len]}`:
        Pre-built SFT examples where prompt/padding tokens in `labels` are set to `-100`.
    """
    if batch_size <= 0:
        empty = torch.empty((0, seq_len), dtype=torch.long, device=device)
        return empty, empty

    if isinstance(pool, dict):
        input_ids = pool["input_ids"]
        labels = pool["labels"]
        if input_ids.ndim != 2 or input_ids.size(1) != seq_len:
            raise ValueError(
                f"Masked SFT pool 'input_ids' must have shape (N, {seq_len}), got {tuple(input_ids.shape)}."
            )
        n_items = input_ids.size(0)
        if n_items == 0:
            raise ValueError("Masked SFT pool cannot be empty.")
        upper = (
            max(1, min(int(n_items * (0.30 + 0.70 * progressive_frac)), n_items))
            if progressive_frac is not None
            else n_items
        )
        ix = torch.randint(0, upper, (batch_size,))
        return input_ids[ix].to(device, dtype=torch.long), labels[ix].to(device, dtype=torch.long)

    max_start = len(pool) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Token pool length ({len(pool)}) must exceed seq_len + 1 ({seq_len + 1}).")
    if progressive_frac is not None:
        window = max(int(max_start * (0.30 + 0.70 * progressive_frac)), seq_len + 1)
        upper = min(window, max_start)
    else:
        upper = max_start
    ix = torch.randint(0, upper, (batch_size,))
    x = torch.stack([pool[i : i + seq_len] for i in ix]).to(device, dtype=torch.long)
    y = torch.stack([pool[i + 1 : i + seq_len + 1] for i in ix]).to(device, dtype=torch.long)
    return x, y


class ClassesTrainer:
    """Executes sequential Grade-by-Grade or SFT training with per-grade Cyclic WSD consolidation."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        grades: list[GradeSpec],
        seq_len: int = 256,
        grad_clip: float = 1.0,
        device: torch.device | None = None,
        use_amp: bool | None = None,
        hooks: list[TrainerHook] | None = None,
        auto_som_hook: bool = True,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.grades = grades
        self.seq_len = seq_len
        self.grad_clip = grad_clip
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = (self.device.type == "cuda") if use_amp is None else use_amp

        self.hooks: list[TrainerHook] = list(hooks) if hooks is not None else []
        has_som = hasattr(self.model, "set_som_schedule") and hasattr(self.model, "som_step")
        if auto_som_hook and has_som and not any(isinstance(h, TopIcElasticHook) for h in self.hooks):
            self.hooks.append(TopIcElasticHook())

    @staticmethod
    def grade_lr(local_step: int, g: GradeSpec, prev_end_lr: float) -> float:
        """Computes the Cyclic Warmup-Stable-Decay (WSD) learning rate within a Grade."""
        if local_step <= g.warmup_steps:
            t = local_step / max(1, g.warmup_steps)
            return prev_end_lr + (g.peak_lr - prev_end_lr) * t
        stable_end = g.steps - g.cooldown_steps
        if local_step <= stable_end:
            return g.peak_lr
        t = (local_step - stable_end) / max(1, g.cooldown_steps)
        return g.end_lr + 0.5 * (g.peak_lr - g.end_lr) * (1.0 + math.cos(math.pi * t))

    @staticmethod
    def grade_som(local_step: int, g: GradeSpec) -> tuple[float, float]:
        """Backward-compatible helper delegating to `TopIcElasticHook.compute_schedule`."""
        return TopIcElasticHook.compute_schedule(local_step, g)

    def fit(
        self,
        pools: dict[str, Any],
        eval_every: int = 600,
        on_checkpoint: Callable[[int, str, float, float], None] | None = None,
    ) -> float:
        """Runs sequential training across all GradeSpecs and returns total elapsed seconds."""
        self.model.train()
        global_step = 0
        prev_lr = 4e-5
        t0 = time.perf_counter()
        amp_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        for g_idx, g in enumerate(self.grades):
            for h in self.hooks:
                h.on_grade_start(self.model, self.optimizer, g_idx, g)

            for local_step in range(1, g.steps + 1):
                global_step += 1
                cur_lr = self.grade_lr(local_step, g, prev_lr)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = cur_lr

                for h in self.hooks:
                    h.on_step_start(self.model, global_step, local_step, g)

                prog_frac = local_step / max(1, g.steps)
                xs, ys = [], []
                for entry in g.mix:
                    key, count, is_prog = entry
                    pool_obj = pools[key]() if callable(pools[key]) else pools[key]
                    xb, yb = sample_subbatch(
                        pool_obj,
                        count,
                        self.seq_len,
                        self.device,
                        progressive_frac=prog_frac if is_prog else None,
                    )
                    if xb.size(0) > 0:
                        xs.append(xb)
                        ys.append(yb)

                x = torch.cat(xs, dim=0)
                y = torch.cat(ys, dim=0)
                perm = torch.randperm(x.size(0), device=self.device)
                x, y = x[perm], y[perm]

                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=self.use_amp):
                    _, loss = self.model(x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

                loss_val = float(loss.detach().item())
                for h in self.hooks:
                    h.on_step_end(self.model, global_step, local_step, loss_val, g)

                if on_checkpoint is not None and (global_step % eval_every == 0 or local_step == g.steps):
                    elapsed = time.perf_counter() - t0
                    on_checkpoint(global_step, g.name, cur_lr, elapsed)
                    self.model.train()

            for h in self.hooks:
                h.on_grade_end(self.model, global_step, g_idx, g)

            prev_lr = g.end_lr

        return time.perf_counter() - t0
