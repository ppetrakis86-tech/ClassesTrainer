"""ClassesTrainer: Reusable Grade-by-Grade (Ταξική Εκπαίδευση) PyTorch Trainer.

Author: Petros Petrakis (Πέτρος Πετράκης)

Trains a causal language model across sequential 'Grades' (Classes), where each Grade has:
  1. Its own Cyclic Warmup-Stable-Decay (WSD) learning rate envelope (consolidation before promotion).
  2. Automatic Experience Replay mixing (~10-20% drawn from already-graduated Grades).
  3. Optional Stage-Elastic Top.Ic SOM radius pulse (sigma_start -> sigma_floor) at the start of each Grade.
"""

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn


@dataclass
class GradeSpec:
    """Defines one sequential Grade (Τάξη) in a continual curriculum."""

    name: str
    steps: int
    peak_lr: float
    end_lr: float
    warmup_steps: int = 80
    cooldown_steps: int = 200
    # List of (pool_key, sub_batch_size, progressive_window) for this Grade's NEW + replay mix
    mix: list[tuple[str, int, bool]] = field(default_factory=list)
    # Optional SOM topographic elasticity (som_start_sigma -> som_floor_sigma across som_pulse_steps)
    som_start_sigma: float = 1.25
    som_floor_sigma: float = 0.85
    som_start_eta: float = 0.03
    som_floor_eta: float = 0.012
    som_pulse_steps: int = 300


def sample_subbatch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    progressive_frac: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples random or progressive (short/simple -> full corpus) contiguous token windows."""
    if batch_size <= 0:
        empty = torch.empty((0, seq_len), dtype=torch.long, device=device)
        return empty, empty
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Token pool length ({len(data)}) must exceed seq_len + 1 ({seq_len + 1}).")
    if progressive_frac is not None:
        window = max(int(max_start * (0.30 + 0.70 * progressive_frac)), seq_len + 1)
        upper = min(window, max_start)
    else:
        upper = max_start
    ix = torch.randint(0, upper, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(device, dtype=torch.long)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device, dtype=torch.long)
    return x, y


class ClassesTrainer:
    """Executes sequential Grade-by-Grade training with per-grade WSD consolidation & replay."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        grades: list[GradeSpec],
        seq_len: int = 256,
        grad_clip: float = 1.0,
        device: torch.device | None = None,
        use_amp: bool | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.grades = grades
        self.seq_len = seq_len
        self.grad_clip = grad_clip
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = (self.device.type == "cuda") if use_amp is None else use_amp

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
        """Computes Stage-Elastic SOM neighborhood radius (sigma) and key step size (eta)."""
        if local_step <= g.som_pulse_steps:
            p = local_step / max(1, g.som_pulse_steps)
            sigma = g.som_start_sigma + (g.som_floor_sigma - g.som_start_sigma) * p
            eta = g.som_start_eta + (g.som_floor_eta - g.som_start_eta) * p
            return sigma, eta
        return g.som_floor_sigma, g.som_floor_eta

    def fit(
        self,
        pools: dict[str, torch.Tensor],
        eval_every: int = 600,
        on_checkpoint: Callable[[int, str, float, float], None] | None = None,
    ) -> float:
        """Runs sequential training across all GradeSpecs and returns total elapsed seconds."""
        self.model.train()
        global_step = 0
        prev_lr = 4e-5
        t0 = time.perf_counter()
        has_som = hasattr(self.model, "set_som_schedule") and hasattr(self.model, "som_step")
        amp_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        for g in self.grades:
            for local_step in range(1, g.steps + 1):
                global_step += 1
                cur_lr = self.grade_lr(local_step, g, prev_lr)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = cur_lr

                if has_som:
                    sigma, eta = self.grade_som(local_step, g)
                    self.model.set_som_schedule(sigma, eta)  # type: ignore[operator]

                prog_frac = local_step / max(1, g.steps)
                xs, ys = [], []
                for key, count, is_prog in g.mix:
                    xb, yb = sample_subbatch(
                        pools[key],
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

                if has_som:
                    self.model.som_step()  # type: ignore[operator]

                if on_checkpoint is not None and (global_step % eval_every == 0 or local_step == g.steps):
                    elapsed = time.perf_counter() - t0
                    on_checkpoint(global_step, g.name, cur_lr, elapsed)
                    self.model.train()

            prev_lr = g.end_lr

        return time.perf_counter() - t0
