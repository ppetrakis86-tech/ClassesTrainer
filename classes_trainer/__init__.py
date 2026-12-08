"""ClassesTrainer (v0.3.0): Modular IGCT, Stratified Replay & Teacher's Insight Reasoning SFT.

Copyright 2026 Petros Petrakis (Πέτρος Πετράκης)
Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).

Four Decoupled Modules:
  1. `core`    : `ClassesTrainer`, `GradeSpec`, `sample_subbatch` (Cyclic WSD trainer).
  2. `replay`  : `StratifiedReplayBuffer` (equal-share continual memory + round-robin).
  3. `insight` : `TeachersInsight`, `ReasoningExample` (standalone SFT `-100` prompt masking OR co-training).
  4. `hooks`   : `TrainerHook`, `TopIcElasticHook`, `DynamicVocabHook`, `PromotionGateHook`, `resize_model_vocab_safe`.
"""

from classes_trainer.abacus import (
    ISOLATED_SYMBOL_REGEX,
    format_numerical_abacus,
    format_verbal_abacus_qa,
)
from classes_trainer.core import ClassesTrainer, GradeSpec, PoolType, sample_subbatch
from classes_trainer.hooks import (
    DynamicVocabHook,
    PromotionGateHook,
    TopIcElasticHook,
    TrainerHook,
    resize_model_vocab_safe,
)
from classes_trainer.insight import LossMode, ReasoningExample, TeachersInsight
from classes_trainer.replay import StratifiedReplayBuffer

__all__ = [
    # Core trainer
    "ClassesTrainer",
    "GradeSpec",
    "PoolType",
    "sample_subbatch",
    # Continual memory
    "StratifiedReplayBuffer",
    # Reasoning SFT & Verbal/Numerical Abacus
    "TeachersInsight",
    "ReasoningExample",
    "LossMode",
    "ISOLATED_SYMBOL_REGEX",
    "format_numerical_abacus",
    "format_verbal_abacus_qa",
    # Modular callbacks & utilities
    "TrainerHook",
    "TopIcElasticHook",
    "DynamicVocabHook",
    "PromotionGateHook",
    "resize_model_vocab_safe",
]

__version__ = "0.3.0"
