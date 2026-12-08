import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from classes_trainer import (
    ClassesTrainer,
    DynamicVocabHook,
    GradeSpec,
    PromotionGateHook,
    StratifiedReplayBuffer,
    TeachersInsight,
    format_numerical_abacus,
    format_verbal_abacus_qa,
    resize_model_vocab_safe,
)


class DummyCausalLM(nn.Module):
    """Minimal causal LM supporting ignore_index=-100, tied weights, and optional SOM hooks."""

    def __init__(self, vocab_size: int = 128, d_model: int = 32, tie_weights: bool = True) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.som_sigmas: list[float] = []
        self.som_steps: int = 0

    def set_som_schedule(self, sigma: float, eta: float) -> None:
        self.som_sigmas.append(sigma)

    def som_step(self) -> None:
        self.som_steps += 1

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        logits = self.lm_head(self.tok_emb(idx))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss


def word_encode(text: str) -> list[int]:
    """Simple deterministic word-level encoder mapped into ids [4..123] for unit tests."""
    return [4 + (sum(w.encode("utf-8")) % 120) for w in text.split()]


class TestModularIGCT(unittest.TestCase):
    def test_abacus_formatters(self) -> None:
        self.assertEqual(format_numerical_abacus(3, "+", 4), "3 + 4 = ||| + |||| = ||||||| = 7")
        self.assertEqual(format_numerical_abacus(5, "-", 2), "5 - 2 = ||||| - || = ||| = 3")
        think_str = format_verbal_abacus_qa(
            "Είναι τα αχλάδια μπλε;",
            "Τα αχλάδια είναι πράσινα, κίτρινα και κόκκινα.",
            "Όχι, τα αχλάδια δεν είναι μπλε.",
            think=True,
        )
        self.assertIn("<think>", think_str)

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
        self.assertAlmostEqual(ClassesTrainer.grade_lr(100, g, 4e-5), 4e-5)
        s0, _ = ClassesTrainer.grade_som(0, g)
        s60, _ = ClassesTrainer.grade_som(60, g)
        self.assertAlmostEqual(s0, 1.25)
        self.assertAlmostEqual(s60, 0.85)

    def test_scenario_a_pure_continual_with_stratified_replay(self) -> None:
        """Scenario A: Pure continual pre-training + StratifiedReplayBuffer (dedicated & round-robin)."""
        replay = StratifiedReplayBuffer()
        pools: dict = {}
        for k in range(1, 5):
            t = torch.randint(4, 120, (256,))
            pools[f"g{k}"] = t
            replay.register_grade(f"g{k}", t)

        # 4 past grades into 4 slots -> 1 dedicated slot each
        dedicated_mix = replay.build_replay_mix(total_replay_slots=4)
        self.assertEqual(dedicated_mix, [("g1", 1, False), ("g2", 1, False), ("g3", 1, False), ("g4", 1, False)])

        # 4 past grades into 2 slots -> 2 round-robin calls advancing across all 4 grades equally
        rr_mix = replay.build_replay_mix(total_replay_slots=2)
        self.assertEqual(len(rr_mix), 2)
        pools.update(replay.export_pools())
        pools["g5_new"] = torch.randint(4, 120, (256,))

        model = DummyCausalLM(vocab_size=128, d_model=24)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        g5 = GradeSpec(name="G5", steps=4, peak_lr=3e-4, end_lr=5e-5, warmup_steps=1, cooldown_steps=1, mix=[("g5_new", 2, True)] + rr_mix)
        trainer = ClassesTrainer(model, opt, [g5], seq_len=32, device=torch.device("cpu"), use_amp=False)
        elapsed = trainer.fit(pools, eval_every=4)
        self.assertGreater(elapsed, 0.0)
        self.assertEqual(model.som_steps, 4)

    def test_scenario_b_standalone_reasoning_sft_masking(self) -> None:
        """Scenario B: TeachersInsight in standalone SFT mode (`labels = -100` on prompt & pad)."""
        insight = TeachersInsight(loss_mode="sft", seed=42)
        entities = {
            "αχλάδια": ["πράσινα", "κίτρινα", "κόκκινα"],
            "αυτοκίνητα": ["κόκκινα", "μπλε", "μαύρα"],
        }
        palette = ["κόκκινα", "πράσινα", "κίτρινα", "μπλε", "μαύρα", "άσπρα"]
        examples = insight.build_entity_single_hop(entities, palette)

        # Verify strict 50/50 yes/no polarity parity
        n_yes = sum(1 for e in examples if e.polarity == "yes")
        n_no = sum(1 for e in examples if e.polarity == "no")
        self.assertGreater(n_yes, 0)
        self.assertEqual(n_yes, n_no)

        sft_pool = insight.encode_pool(examples, encode_fn=word_encode, seq_len=128, bos_id=1, eos_id=2, pad_id=0)
        self.assertIsInstance(sft_pool, dict)
        assert isinstance(sft_pool, dict)
        self.assertEqual(tuple(sft_pool["input_ids"].shape), (len(examples), 128))
        # First positions (prompt) and trailing positions (padding) MUST be masked with -100,
        # while middle completion tokens MUST have valid targets >= 0!
        first_labels = sft_pool["labels"][0].tolist()
        self.assertEqual(first_labels[0], -100)
        self.assertEqual(first_labels[-1], -100)
        self.assertTrue(any(lbl >= 0 for lbl in first_labels))

        # Train standalone SFT with 10% language anchor replay
        pools = {
            "insight_sft": sft_pool,
            "lang_anchor": torch.randint(4, 120, (512,)),
        }
        sft_grade = TeachersInsight.build_sft_grade(
            pool_key="insight_sft",
            steps=5,
            batch_size=8,
            anchor_replay_key="lang_anchor",
            anchor_replay_slots=1,
        )
        model = DummyCausalLM(vocab_size=128, d_model=24)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4)
        trainer = ClassesTrainer(model, opt, [sft_grade], seq_len=128, device=torch.device("cpu"), use_amp=False)
        trainer.fit(pools, eval_every=5)

    def test_scenario_c_developmental_ordering_multihop_guard(self) -> None:
        """Scenario C: Grade 1 Multi-Hop is automatically blocked; Grade 2+ generates balanced bridges."""
        insight = TeachersInsight(loss_mode="pretrain", seed=42)
        g1 = {"μήλα": ["κόκκινα", "πράσινα", "κίτρινα"]}
        g2 = {"καρότα": ["πορτοκαλί", "κίτρινα", "μωβ"]}
        palette = ["κόκκινα", "πράσινα", "κίτρινα", "πορτοκαλί", "μωβ", "μπλε"]

        # Grade 1 MUST return empty list (Exp #17 Developmental Ordering Law)
        self.assertEqual(insight.build_cross_grade_bridges(g1, g2, palette, grade_index=1), [])

        # Grade 2 produces balanced bidirectional bridges
        bridges_g2 = insight.build_cross_grade_bridges(g2, g1, palette, grade_index=2)
        self.assertGreater(len(bridges_g2), 0)
        n_yes = sum(1 for e in bridges_g2 if e.polarity == "yes")
        n_no = sum(1 for e in bridges_g2 if e.polarity == "no")
        self.assertEqual(n_yes, n_no)

    def test_scenario_d_two_step_grade_and_dynamic_vocab_hooks(self) -> None:
        """Scenario D: Two-Step Grade (`Study -> Exam`) + DynamicVocabHook + PromotionGateHook."""
        model = DummyCausalLM(vocab_size=128, d_model=24, tie_weights=True)
        old_row0 = model.tok_emb.weight[0].detach().clone()

        # Verify safe vocab expansion preserves existing rows & weight tying
        resized = resize_model_vocab_safe(model, 132)
        self.assertTrue(resized)
        self.assertEqual(model.tok_emb.num_embeddings, 132)
        self.assertEqual(model.lm_head.out_features, 132)
        self.assertEqual(model.tok_emb.weight.data_ptr(), model.lm_head.weight.data_ptr())
        self.assertTrue(torch.allclose(old_row0, model.tok_emb.weight[0]))

        insight = TeachersInsight(loss_mode="sft", seed=7)
        ex = insight.make_dual_qa_pair("Τα μήλα είναι κόκκινα;", "Τα μήλα είναι κόκκινα.", "Ναι.", polarity="yes")
        pools = {
            "study_know": torch.randint(4, 130, (512,)),
            "exam_sft": insight.encode_pool(ex, encode_fn=word_encode, seq_len=64, bos_id=1, eos_id=2),
        }
        two_step = TeachersInsight.build_two_step_grade(
            grade_name="Grade_2",
            study_mix=[("study_know", 4, True)],
            exam_mix=[("exam_sft", 3, False), ("study_know", 1, False)],
            total_steps=10,
            study_ratio=0.6,
        )
        vocab_hook = DynamicVocabHook({"Grade_2_Exam_Insight": 140})
        gate_hook = PromotionGateHook(eval_fn=lambda m, name: 0.95, min_score=0.90, strict=True)

        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        trainer = ClassesTrainer(
            model,
            opt,
            two_step,
            seq_len=64,
            device=torch.device("cpu"),
            use_amp=False,
            hooks=[vocab_hook, gate_hook],
        )
        trainer.fit(pools, eval_every=5)
        self.assertEqual(model.tok_emb.num_embeddings, 140)
        self.assertEqual(len(gate_hook.history), 2)


if __name__ == "__main__":
    unittest.main()
