"""TeachersInsight: Pluggable Reasoning Fine-Tuning & Verbal/Numerical Abacus Engine (IGCT v0.3.0).

Copyright 2026 Petros Petrakis (Πέτρος Πετράκης)
Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).

Can operate in TWO decoupled modes:
  1. `loss_mode="sft"` (Standalone Reasoning Fine-Tuning / Post-Training):
     Masks all prompt tokens (the question) and padding tokens with `ignore_index = -100`,
     updating weights ONLY on `<think> ... </think> Απάντηση: ...` (or `<no_think> Απάντηση: ...`).
     Ideal for adding Verbal/Numerical Abacus reasoning onto an already pre-trained LLM,
     or as the 'Exam' sub-phase of a Two-Step Grade (`Study -> Exam`).
  2. `loss_mode="pretrain"` (Unified IGCT Co-Training):
     Encodes examples into a 1D contiguous `<|bos|> ... <|eos|>` token stream so reasoning
     and knowledge co-train seamlessly inside `ClassesTrainer`.

Enforces three empirically proven laws from Experiments #05-#17:
  - Strict 50/50 Yes/No polarity balancing (including Partial Traps).
  - Dual System-1 (`<no_think>`) & System-2 (`<think>`) pairing on the same model weights.
  - Developmental Ordering Guard: blocks 2-entity Multi-Hop in Grade 1 (`grade_index == 1`)
    unless explicitly overridden, introducing bidirectional Cross-Grade Bridges from Grade 2+.
"""

from dataclasses import dataclass
import random
from typing import Callable, Literal

import torch

from classes_trainer.abacus import (
    ISOLATED_SYMBOL_REGEX,
    format_numerical_abacus,
    format_verbal_abacus_qa,
)
from classes_trainer.core import GradeSpec, PoolType

LossMode = Literal["sft", "pretrain"]


@dataclass
class ReasoningExample:
    """Structured prompt + target completion pair supporting both SFT masking and pretraining."""

    prompt: str       # e.g. "Ερώτηση: Είναι τα αχλάδια μπλε;"
    completion: str   # e.g. " <think> Τα αχλάδια είναι πράσινα, κίτρινα και κόκκινα. </think> Απάντηση: Όχι..."
    polarity: Literal["yes", "no", "neutral"] = "neutral"
    is_think: bool = True

    @property
    def full_text(self) -> str:
        p = self.prompt.rstrip()
        c = self.completion.lstrip()
        return f"{p} {c}"


class TeachersInsight:
    """Modular Verbal & Numerical Abacus dataset builder, SFT masker, and GradeSpec factory."""

    def __init__(
        self,
        loss_mode: LossMode = "sft",
        ignore_index: int = -100,
        allow_grade1_multihop: bool = False,
        seed: int = 42,
    ) -> None:
        if loss_mode not in ("sft", "pretrain"):
            raise ValueError(f"Unsupported loss_mode {loss_mode!r}; expected 'sft' or 'pretrain'.")
        self.loss_mode: LossMode = loss_mode
        self.ignore_index = ignore_index
        self.allow_grade1_multihop = allow_grade1_multihop
        self.seed = seed

    @staticmethod
    def balance_polarity(examples: list[ReasoningExample], seed: int = 42) -> list[ReasoningExample]:
        """Enforces exact 50/50 parity between 'yes' and 'no' examples while preserving 'neutral' items."""
        rng = random.Random(seed)
        yes_ex = [e for e in examples if e.polarity == "yes"]
        no_ex = [e for e in examples if e.polarity == "no"]
        neutral_ex = [e for e in examples if e.polarity == "neutral"]

        if yes_ex and no_ex:
            rng.shuffle(yes_ex)
            rng.shuffle(no_ex)
            k = min(len(yes_ex), len(no_ex))
            balanced = yes_ex[:k] + no_ex[:k] + neutral_ex
        else:
            balanced = yes_ex + no_ex + neutral_ex

        rng.shuffle(balanced)
        return balanced

    def make_dual_qa_pair(
        self,
        question: str,
        thought_recall: str,
        answer: str,
        polarity: Literal["yes", "no", "neutral"] = "neutral",
    ) -> list[ReasoningExample]:
        """Creates paired System-2 (`<think>`) and System-1 (`<no_think>`) ReasoningExamples."""
        q = f"Ερώτηση: {question.strip()}"
        c_think = f"<think> {thought_recall.strip()} </think> Απάντηση: {answer.strip()}"
        c_nothink = f"<no_think> Απάντηση: {answer.strip()}"
        return [
            ReasoningExample(prompt=q, completion=c_think, polarity=polarity, is_think=True),
            ReasoningExample(prompt=q, completion=c_nothink, polarity=polarity, is_think=False),
        ]

    def build_entity_single_hop(
        self,
        entities: dict[str, list[str]],
        palette: list[str],
    ) -> list[ReasoningExample]:
        """Generates 50/50 polarity-balanced Single-Hop Verbal Abacus examples (including Partial Traps)."""
        rng = random.Random(self.seed)
        raw: list[ReasoningExample] = []

        for noun, valid_props in entities.items():
            if len(valid_props) < 2:
                continue
            invalid_props = [p for p in palette if p not in valid_props]
            if len(invalid_props) < 2:
                continue
            rng.shuffle(invalid_props)
            v_str = ", ".join(valid_props[:-1]) + f" και {valid_props[-1]}"

            # Positive queries (single + compound)
            for prop in valid_props[:2]:
                q = f"Υπάρχουν {prop} {noun};"
                recall = f"Ξέρω ότι τα {noun} είναι {v_str}. Το {prop} υπάρχει στη λίστα."
                ans = f"Ναι, υπάρχουν {prop} {noun}."
                raw.extend(self.make_dual_qa_pair(q, recall, ans, polarity="yes"))

            # Negative query + Partial Trap (1 valid + 1 invalid property)
            inv0, inv1 = invalid_props[0], invalid_props[1]
            q_neg = f"Τα {noun} είναι {inv0};"
            rec_neg = f"Ξέρω ότι τα {noun} είναι {v_str}. Το {inv0} δεν υπάρχει στη λίστα."
            ans_neg = f"Όχι, τα {noun} δεν είναι {inv0}."
            raw.extend(self.make_dual_qa_pair(q_neg, rec_neg, ans_neg, polarity="no"))

            q_trap = f"Τα {noun} είναι {valid_props[0]} και {inv1};"
            rec_trap = f"Ξέρω ότι τα {noun} είναι {v_str}. Το {inv1} δεν υπάρχει στη λίστα."
            ans_trap = f"Όχι, τα {noun} δεν είναι {valid_props[0]} και {inv1}."
            raw.extend(self.make_dual_qa_pair(q_trap, rec_trap, ans_trap, polarity="no"))

        return self.balance_polarity(raw, seed=self.seed)

    def build_cross_grade_bridges(
        self,
        new_entities: dict[str, list[str]],
        past_entities: dict[str, list[str]],
        palette: list[str],
        grade_index: int,
    ) -> list[ReasoningExample]:
        """Builds bidirectional 2-entity Multi-Hop bridges (`New <-> Past`) ONLY for `grade_index >= 2`.

        Automatically enforces the Developmental Ordering Law from Experiment #17:
        Grade 1 (`grade_index == 1`) returns an empty list unless `allow_grade1_multihop=True`.
        """
        if grade_index < 2 and not self.allow_grade1_multihop:
            return []
        if not new_entities or not past_entities:
            return []

        rng = random.Random(self.seed + grade_index * 97)
        past_items = list(past_entities.items())
        raw: list[ReasoningExample] = []

        for noun_new, props_new in new_entities.items():
            noun_old, props_old = rng.choice(past_items)
            for (na, pa), (nb, pb) in (((noun_new, props_new), (noun_old, props_old)), ((noun_old, props_old), (noun_new, props_new))):
                va_str = ", ".join(pa[:-1]) + f" και {pa[-1]}"
                vb_str = ", ".join(pb[:-1]) + f" και {pb[-1]}"
                shared = [c for c in pa if c in pb]
                diff_only_a = [c for c in pa if c not in pb]
                absent_both = [c for c in palette if c not in pa and c not in pb]

                if diff_only_a:
                    c = diff_only_a[0]
                    q = f"Τα {na} είναι {c} ενώ τα {nb} δεν είναι {c};"
                    rec = f"Ξέρω ότι τα {na} είναι {va_str}. Ξέρω ότι τα {nb} είναι {vb_str}. Το {c} υπάρχει στα {na} και δεν υπάρχει στα {nb}."
                    ans = f"Ναι, τα {na} είναι {c} ενώ τα {nb} δεν είναι {c}."
                    raw.extend(self.make_dual_qa_pair(q, rec, ans, polarity="yes"))

                if shared:
                    c = shared[0]
                    q = f"Τα {na} είναι {c} ενώ τα {nb} δεν είναι {c};"
                    rec = f"Ξέρω ότι τα {na} είναι {va_str}. Ξέρω ότι τα {nb} είναι {vb_str}. Το {c} υπάρχει και στα {nb}."
                    ans = f"Όχι, δεν ισχύει ότι τα {na} είναι {c} και τα {nb} δεν είναι."
                    raw.extend(self.make_dual_qa_pair(q, rec, ans, polarity="no"))
                elif absent_both:
                    c = absent_both[0]
                    q = f"Τα {na} και τα {nb} έχουν κοινό χρώμα το {c};"
                    rec = f"Ξέρω ότι τα {na} είναι {va_str}. Ξέρω ότι τα {nb} είναι {vb_str}. Το {c} δεν υπάρχει σε κανένα από τα δύο."
                    ans = f"Όχι, τα {na} και τα {nb} δεν έχουν κοινό χρώμα το {c}."
                    raw.extend(self.make_dual_qa_pair(q, rec, ans, polarity="no"))

        return self.balance_polarity(raw, seed=self.seed + grade_index)

    def encode_pool(
        self,
        examples: list[ReasoningExample],
        encode_fn: Callable[[str], list[int]],
        seq_len: int = 256,
        bos_id: int | None = None,
        eos_id: int | None = None,
        pad_id: int = 0,
    ) -> PoolType:
        """Encodes `ReasoningExample` items according to `self.loss_mode`:

        - `loss_mode == "pretrain"`: returns a 1D `torch.Tensor` stream (`[N_tokens]`) for standard next-token LM.
        - `loss_mode == "sft"`: returns `{"input_ids": Tensor[M, seq_len], "labels": Tensor[M, seq_len]}`
          with `labels = ignore_index (-100)` on all prompt tokens and padding tokens!
        """
        if not examples:
            raise ValueError("Cannot encode an empty list of ReasoningExamples.")

        if self.loss_mode == "pretrain":
            flat: list[int] = []
            for ex in examples:
                ids = encode_fn(ex.full_text)
                if bos_id is not None:
                    flat.append(bos_id)
                flat.extend(ids)
                if eos_id is not None:
                    flat.append(eos_id)
            return torch.tensor(flat, dtype=torch.long)

        # SFT mode: build fixed-length (seq_len) input_ids and shifted next-token labels with prompt masking
        in_rows: list[list[int]] = []
        lbl_rows: list[list[int]] = []

        for ex in examples:
            p_ids = ([bos_id] if bos_id is not None else []) + encode_fn(ex.prompt.rstrip())
            c_ids = encode_fn(" " + ex.completion.lstrip()) + ([eos_id] if eos_id is not None else [])
            full = p_ids + c_ids
            if len(full) < 2:
                continue
            # Truncate to seq_len + 1 so x = full[:-1], y = full[1:] has length <= seq_len
            full = full[: seq_len + 1]
            x = full[:-1]
            y = full[1:]

            # Prompt tokens in `x` are positions 0 .. len(p_ids)-1.
            # Position `len(p_ids) - 1` predicts `c_ids[0]` (the `<think>` or `<no_think>` control token!),
            # so we unmask starting at index `max(0, len(p_ids) - 1)` and mask all earlier prompt predictions!
            mask_until = min(max(0, len(p_ids) - 1), len(y))
            for i in range(mask_until):
                y[i] = self.ignore_index

            pad_len = seq_len - len(x)
            if pad_len > 0:
                x = x + [pad_id] * pad_len
                y = y + [self.ignore_index] * pad_len

            in_rows.append(x)
            lbl_rows.append(y)

        return {
            "input_ids": torch.tensor(in_rows, dtype=torch.long),
            "labels": torch.tensor(lbl_rows, dtype=torch.long),
        }

    @staticmethod
    def build_sft_grade(
        pool_key: str = "insight_sft",
        steps: int = 600,
        batch_size: int = 16,
        peak_lr: float = 1.5e-4,
        end_lr: float = 1.5e-5,
        anchor_replay_key: str | None = None,
        anchor_replay_slots: int = 2,
        name: str = "TeachersInsight_Reasoning_SFT",
    ) -> GradeSpec:
        """Creates a standalone Reasoning Fine-Tuning GradeSpec for any pre-trained model."""
        sft_slots = max(1, batch_size - (anchor_replay_slots if anchor_replay_key else 0))
        mix: list[tuple[str, int, bool]] = [(pool_key, sft_slots, False)]
        if anchor_replay_key and anchor_replay_slots > 0:
            mix.append((anchor_replay_key, anchor_replay_slots, False))
        return GradeSpec(
            name=name,
            steps=steps,
            peak_lr=peak_lr,
            end_lr=end_lr,
            warmup_steps=max(20, int(steps * 0.10)),
            cooldown_steps=max(40, int(steps * 0.25)),
            mix=mix,
        )

    @staticmethod
    def build_two_step_grade(
        grade_name: str,
        study_mix: list[tuple[str, int, bool]],
        exam_mix: list[tuple[str, int, bool]],
        total_steps: int = 1200,
        study_ratio: float = 0.70,
        peak_lr: float = 3.5e-4,
        exam_lr: float = 1.5e-4,
        end_lr: float = 4.0e-5,
    ) -> list[GradeSpec]:
        """Builds a Two-Step Grade (`Study -> Exam`): absorb declarative knowledge first, then SFT reasoning."""
        study_steps = max(10, int(total_steps * study_ratio))
        exam_steps = max(10, total_steps - study_steps)
        study_spec = GradeSpec(
            name=f"{grade_name}_Study",
            steps=study_steps,
            peak_lr=peak_lr,
            end_lr=exam_lr,
            warmup_steps=max(10, int(study_steps * 0.10)),
            cooldown_steps=max(20, int(study_steps * 0.15)),
            mix=study_mix,
        )
        exam_spec = GradeSpec(
            name=f"{grade_name}_Exam_Insight",
            steps=exam_steps,
            peak_lr=exam_lr,
            end_lr=end_lr,
            warmup_steps=max(5, int(exam_steps * 0.08)),
            cooldown_steps=max(15, int(exam_steps * 0.30)),
            mix=exam_mix,
        )
        return [study_spec, exam_spec]


__all__ = [
    "LossMode",
    "ReasoningExample",
    "TeachersInsight",
    "ISOLATED_SYMBOL_REGEX",
    "format_numerical_abacus",
    "format_verbal_abacus_qa",
]
