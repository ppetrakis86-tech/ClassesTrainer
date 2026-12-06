import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from classes_trainer import (
    ClassesTrainer,
    GradeSpec,
    format_numerical_abacus,
    format_verbal_abacus_qa,
)


class DummyCausalLM(nn.Module):
    """Minimal model-agnostic causal LM for testing ClassesTrainer."""

    def __init__(self, vocab_size: int = 128, d_model: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.som_sigmas: list[float] = []
        self.som_steps: int = 0

    def set_som_schedule(self, sigma: float, eta: float) -> None:
        self.som_sigmas.append(sigma)

    def som_step(self) -> None:
        self.som_steps += 1

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        logits = self.head(self.emb(idx))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


class TestClassesTrainer(unittest.TestCase):
    def test_numerical_abacus(self) -> None:
        self.assertEqual(format_numerical_abacus(3, "+", 4), "3 + 4 = ||| + |||| = ||||||| = 7")
        self.assertEqual(format_numerical_abacus(5, "-", 2), "5 - 2 = ||||| - || = ||| = 3")
        self.assertEqual(format_numerical_abacus(3, "-", 3), "3 - 3 = ||| - ||| = 0 = 0")

    def test_verbal_abacus_qa(self) -> None:
        think_str = format_verbal_abacus_qa(
            "Είναι τα αχλάδια μπλε;",
            "Τα αχλάδια είναι πράσινα, κίτρινα και κόκκινα.",
            "Όχι, τα αχλάδια δεν είναι μπλε.",
            think=True,
        )
        nothink_str = format_verbal_abacus_qa(
            "Είναι τα αχλάδια μπλε;",
            "Τα αχλάδια είναι πράσινα, κίτρινα και κόκκινα.",
            "Όχι, τα αχλάδια δεν είναι μπλε.",
            think=False,
        )
        self.assertIn("<think>", think_str)
        self.assertIn("</think>", think_str)
        self.assertIn("<no_think>", nothink_str)
        self.assertNotIn("<think>", nothink_str)

    def test_cyclic_wsd_and_som_schedule(self) -> None:
        g = GradeSpec(
            name="Grade1",
            steps=100,
            peak_lr=4e-4,
            end_lr=4e-5,
            warmup_steps=20,
            cooldown_steps=20,
            som_start_sigma=1.25,
            som_floor_sigma=0.85,
            som_pulse_steps=50,
        )
        self.assertAlmostEqual(ClassesTrainer.grade_lr(20, g, 4e-5), 4e-4)
        self.assertAlmostEqual(ClassesTrainer.grade_lr(60, g, 4e-5), 4e-4)
        self.assertAlmostEqual(ClassesTrainer.grade_lr(100, g, 4e-5), 4e-5)

        s0, _ = ClassesTrainer.grade_som(0, g)
        s50, _ = ClassesTrainer.grade_som(50, g)
        s90, _ = ClassesTrainer.grade_som(90, g)
        self.assertAlmostEqual(s0, 1.25)
        self.assertAlmostEqual(s50, 0.85)
        self.assertAlmostEqual(s90, 0.85)

    def test_end_to_end_two_grades_fit(self) -> None:
        torch.manual_seed(42)
        model = DummyCausalLM(vocab_size=128, d_model=32)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-4)
        pools = {
            "grade1": torch.randint(0, 128, (512,)),
            "grade2": torch.randint(0, 128, (512,)),
        }
        grades = [
            GradeSpec(name="G1", steps=6, peak_lr=4e-4, end_lr=8e-5, warmup_steps=2, cooldown_steps=2, mix=[("grade1", 4, True)]),
            GradeSpec(name="G2", steps=6, peak_lr=3e-4, end_lr=6e-5, warmup_steps=2, cooldown_steps=2, mix=[("grade2", 3, True), ("grade1", 1, False)]),
        ]
        checkpoints: list[tuple[int, str]] = []
        trainer = ClassesTrainer(model, opt, grades, seq_len=32, device=torch.device("cpu"), use_amp=False)
        elapsed = trainer.fit(pools, eval_every=6, on_checkpoint=lambda step, name, lr, sec: checkpoints.append((step, name)))
        self.assertGreater(elapsed, 0.0)
        self.assertEqual(checkpoints, [(6, "G1"), (12, "G2")])
        self.assertEqual(model.som_steps, 12)


if __name__ == "__main__":
    unittest.main()
