"""Backward-compatible re-export of ClassesCore (`core.py`)."""

from classes_trainer.core import ClassesTrainer, GradeSpec, PoolType, sample_subbatch

__all__ = ["ClassesTrainer", "GradeSpec", "PoolType", "sample_subbatch"]
