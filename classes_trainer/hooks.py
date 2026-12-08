"""Modular Hooks Protocol & Built-in Callbacks for ClassesTrainer (IGCT v0.3.0).

Copyright 2026 Petros Petrakis (Πέτρος Πετράκης)
Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).

Keeps model-specific mechanics (such as Top.Ic SOM elasticity, dynamic vocabulary
expansion, or grade promotion gates) completely decoupled from the core WSD trainer.
"""

from typing import Callable

import torch
import torch.nn as nn


class TrainerHook:
    """Base callback interface for extending ClassesTrainer without modifying core logic."""

    def on_grade_start(self, model: nn.Module, optimizer: torch.optim.Optimizer, grade_idx: int, grade_spec) -> None:
        pass

    def on_step_start(
        self,
        model: nn.Module,
        global_step: int,
        local_step: int,
        grade_spec,
    ) -> None:
        pass

    def on_step_end(
        self,
        model: nn.Module,
        global_step: int,
        local_step: int,
        loss: float,
        grade_spec,
    ) -> None:
        pass

    def on_grade_end(
        self,
        model: nn.Module,
        global_step: int,
        grade_idx: int,
        grade_spec,
    ) -> None:
        pass


class TopIcElasticHook(TrainerHook):
    """Pulses SOM neighborhood radius (sigma) and learning step (eta) per Grade.

    Works dynamically on any model exposing `set_som_schedule(sigma, eta)` and `som_step()`,
    keeping proprietary Top.Ic / HyDreaT model implementations completely external.
    """

    @staticmethod
    def compute_schedule(local_step: int, grade_spec) -> tuple[float, float]:
        if local_step <= grade_spec.som_pulse_steps:
            p = local_step / max(1, grade_spec.som_pulse_steps)
            sigma = grade_spec.som_start_sigma + (grade_spec.som_floor_sigma - grade_spec.som_start_sigma) * p
            eta = grade_spec.som_start_eta + (grade_spec.som_floor_eta - grade_spec.som_start_eta) * p
            return sigma, eta
        return grade_spec.som_floor_sigma, grade_spec.som_floor_eta

    def on_step_start(self, model: nn.Module, global_step: int, local_step: int, grade_spec) -> None:
        if hasattr(model, "set_som_schedule"):
            sigma, eta = self.compute_schedule(local_step, grade_spec)
            model.set_som_schedule(sigma, eta)  # type: ignore[operator]

    def on_step_end(self, model: nn.Module, global_step: int, local_step: int, loss: float, grade_spec) -> None:
        if hasattr(model, "som_step"):
            model.som_step()  # type: ignore[operator]


class DynamicVocabHook(TrainerHook):
    """Resizes token embeddings & tied/untied output head when a new Grade introduces new tokens."""

    def __init__(self, grade_to_vocab_size: dict[str, int]) -> None:
        self.grade_to_vocab_size = grade_to_vocab_size

    def on_grade_start(self, model: nn.Module, optimizer: torch.optim.Optimizer, grade_idx: int, grade_spec) -> None:
        target_vocab = self.grade_to_vocab_size.get(grade_spec.name)
        if target_vocab is not None:
            resize_model_vocab_safe(model, target_vocab)


class PromotionGateHook(TrainerHook):
    """Evaluates a custom metric at the end of each Grade and records/verifies promotion readiness."""

    def __init__(
        self,
        eval_fn: Callable[[nn.Module, str], float],
        min_score: float = 0.90,
        strict: bool = False,
    ) -> None:
        self.eval_fn = eval_fn
        self.min_score = min_score
        self.strict = strict
        self.history: list[tuple[str, float, bool]] = []

    def on_grade_end(self, model: nn.Module, global_step: int, grade_idx: int, grade_spec) -> None:
        was_training = model.training
        model.eval()
        with torch.no_grad():
            score = float(self.eval_fn(model, grade_spec.name))
        if was_training:
            model.train()
        passed = score >= self.min_score
        self.history.append((grade_spec.name, score, passed))
        if self.strict and not passed:
            raise RuntimeError(
                f"Grade {grade_spec.name!r} failed promotion gate: score={score:.3f} < min_score={self.min_score:.3f}"
            )


def resize_model_vocab_safe(
    model: nn.Module,
    new_vocab_size: int,
    emb_attr: str = "tok_emb",
    head_attr: str = "lm_head",
) -> bool:
    """Safely expands an Embedding layer (and Linear LM head) in-place, preserving learned weights.

    New token rows are initialized around the mean of existing embeddings with small noise
    so they integrate smoothly without gradient spikes.
    Returns True if resized, False if current size already >= new_vocab_size.
    """
    emb: nn.Embedding | None = getattr(model, emb_attr, None)
    if emb is None:
        for mod in model.modules():
            if isinstance(mod, nn.Embedding):
                emb = mod
                break
    if emb is None or emb.num_embeddings >= new_vocab_size:
        return False

    old_n, dim = emb.num_embeddings, emb.embedding_dim
    device, dtype = emb.weight.device, emb.weight.dtype
    head: nn.Linear | None = getattr(model, head_attr, None)
    is_tied = head is not None and head.weight.data_ptr() == emb.weight.data_ptr()

    with torch.no_grad():
        mean_vec = emb.weight.mean(dim=0, keepdim=True)
        std_val = float(emb.weight.std().item()) * 0.25
        extra = mean_vec + torch.randn(new_vocab_size - old_n, dim, device=device, dtype=dtype) * std_val
        new_emb_weight = nn.Parameter(torch.cat([emb.weight.detach(), extra], dim=0))
        emb.weight = new_emb_weight
        emb.num_embeddings = new_vocab_size

        if head is not None and isinstance(head, nn.Linear):
            if is_tied:
                head.weight = emb.weight
                head.out_features = new_vocab_size
            elif head.out_features < new_vocab_size:
                h_mean = head.weight.mean(dim=0, keepdim=True)
                h_extra = h_mean + torch.randn(new_vocab_size - head.out_features, dim, device=device, dtype=dtype) * std_val
                head.weight = nn.Parameter(torch.cat([head.weight.detach(), h_extra], dim=0))
                head.out_features = new_vocab_size

    return True
