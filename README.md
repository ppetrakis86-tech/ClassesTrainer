# ClassesTrainer

> **Model-Agnostic Incremental Grade-by-Grade Continual LLM Training (IGCT) with Cyclic WSD Consolidation and Verbal & Numerical Abacus (*Teacher's Expectation* `<think>`).**  
> **Author:** Petros Petrakis (Πέτρος Πετράκης) · **Date:** December 2026 · **Detailed Empirical Report:** [`REPORT.md`](REPORT.md) · **IGCT Data Blueprint:** [`IGCT_DATA_TEMPLATE.md`](IGCT_DATA_TEMPLATE.md)

---

## Overview (English)

**`ClassesTrainer`** is a PyTorch training framework and methodology for teaching small-to-medium language models **incrementally in sequential school-like "Grades" (Τάξεις)** instead of retraining from scratch over a monolithic dataset every time new knowledge arrives.

Across 16 controlled experiments (`5.7M` → `43.5M` parameters on a single consumer **NVIDIA RTX 3060 12 GB**), this repository establishes and packages four synergistic mechanisms:

1. **Grade-by-Grade Continual Training (`ClassesTrainer` + Cyclic WSD + ~15% Replay):**
   Splits knowledge into sequential Grades (e.g., 60 entities per Grade), running a dedicated **Warmup–Stable–Decay (WSD)** learning rate consolidation cycle per Grade before promotion, paired with lightweight (~10–15%) replay from graduated Grades.
2. **Numerical & Verbal Abacus (*Teacher's Expectation* `<think>` / `<no_think>`):**
   - **Isolated-Symbol Pre-Tokenization (`r"[|+*=•0-9]"`):** Prevents BPE from merging unary tally bars (`|||`) or digits into opaque tokens, unlocking **100% digit arithmetic accuracy** via Chain-of-Thought unary reduction (`3 + 4 = ||| + |||| = ||||||| = 7`).
   - **Verbal Abacus (`<think>`):** Trains the model on 50/50 polarity-balanced contrastive queries to explicitly recall declarative Stage-1 properties inside `<think>...</think>` before answering, lifting unseen negative & partial-trap reasoning from `33–56%` (`<no_think>`) to **`89–100%`** on the exact same weights.
3. **Optional Topographic Elasticity Hooks (tested with `HyDreaT` in [`Top.Ic`](https://github.com/ppetrakis86-tech/Top.Ic)):**
   `ClassesTrainer` is **100% model-agnostic** and works out of the box with any standard PyTorch `nn.Module` (`(idx, targets) -> (logits, loss)`). When paired with a model exposing `set_som_schedule(sigma, eta)` and `som_step()` (such as the proprietary `HyDreaT` architecture maintained separately in [`Top.Ic`](https://github.com/ppetrakis86-tech/Top.Ic), *All Rights Reserved*):
   - Prevents catastrophic overfitting in **data-scarce regimes** (`71%` vs. `4%` Zero-QA accuracy at `43.5M` parameters on 54 training entities).
   - Achieves **0% catastrophic forgetting** and **backward positive transfer** (`93.8% → 100.0% → 100.0%` on Grade 1) during incremental Grade-by-Grade training, matching/exceeding monolithic Softmax MoE (`48/48 = 100%` vs. `47/48 = 98%` Single-Hop `<think>` Zero-QA) in **less wall-clock time (`-67s`) and lower GPU energy (`35.08 Wh` vs. `35.98 Wh`)**.

---

## Ελληνική Σύνοψη

Το **`ClassesTrainer`** υλοποιεί **Ταξική Συνεχή Εκπαίδευση (Grade-by-Grade Continual Training)** για γλωσσικά μοντέλα σε PyTorch, συνδυάζοντας:
- **Κυκλικό Warmup–Stable–Decay (WSD) ανά Τάξη** + **~10–15% Replay** προηγούμενων τάξεων ώστε κάθε «τάξη» γνώσης να παγιώνεται πριν την προαγωγή στην επόμενη, χωρίς επανεκπαίδευση όλου του corpus από το μηδέν.
- **Αριθμητικό & Λεκτικό Άβακα (*Teacher's Expectation* `<think>` / `<no_think>`):** Απομόνωση συμβόλων/ψηφίων στον tokenizer (`[|+*=•0-9]`), αναγωγή πράξεων σε ράβδους (`100%` ακρίβεια σε πράξεις ψηφίων) και ρητή ανάκληση δηλωτικών ιδιοτήτων μέσα σε `<think>...</think>` με ζύγιση 50/50 θετικών/αρνητικών παραδειγμάτων.
- **Συμβατότητα με κάθε PyTorch μοντέλο & σύνδεση με `HyDreaT` ([`Top.Ic`](https://github.com/ppetrakis86-tech/Top.Ic)):** Ο `ClassesTrainer` είναι 100% ανεξάρτητος μοντέλου. Στα πειράματα δοκιμάστηκε επίσης μαζί με την υβριδική αρχιτεκτονική `HyDreaT` (που φυλάσσεται ξεχωριστά στο αποθετήριο [`Top.Ic`](https://github.com/ppetrakis86-tech/Top.Ic) με *All Rights Reserved*), πετυχαίνοντας προστασία από overfitting σε λίγα δεδομένα (**`71%` έναντι `4%`** Zero-QA) και **`100%` διατήρηση μνήμης** στις προηγούμενες τάξεις.

Αναλυτική καταγραφή και των 16 πειραμάτων υπάρχει στο [`REPORT.md`](REPORT.md).

---

## Key Empirical Results (`43.5M` Parameters, RTX 3060 12 GB)

| Regime / Experiment | Classic Softmax MoE (`43.6M`) | `HyDreaT` / `ClassesTrainer` (`43.5M`) | Key Finding |
|---|---|---|---|
| **Data-Scarce Scale-Up (Exp #13)**<br>60 entities (54 Train-QA, 6 Zero-QA) | `4%` `<no_think>`<br>`12%` `<think>` | **`71%` `<no_think>`**<br>**`58%` `<think>`** | Softmax MoE overfits small Q&A sets; SOM neighborhood sharing acts as a strong structural regularizer. |
| **Monolithic Corpus + WSD (Exp #14b / #15)**<br>180 entities all-at-once (`36.2M` tokens) | **`2.669` val loss**<br>`98%` Zero-QA (`42.68 Wh`) | `2.776` val loss (`#14b`: `100%` Zero-QA) | Confirms [`Top.Ic`](https://github.com/ppetrakis86-tech/Top.Ic): on static monolithic data, Softmax MoE holds a `~0.10` raw loss edge. |
| **Incremental Continual Grades (Exp #16, 3 seeds `42, 123, 2026`)**<br>3 Grades × 60 entities vs. Monolithic 180 | `1632.3 ± 64.3 s` · `35.00 ± 0.85 Wh`<br>Grade 1 retention: `100.0 ± 0.0%`<br>Single-Hop `<think>` Zero-QA: `99.3 ± 1.2%`<br>Wiki loss: `3.208 ± 0.017` | **`1604.6 ± 30.8 s` · `34.38 ± 0.61 Wh`** (`3/3`)<br>**Grade 1 retention: `100.0 ± 0.0%` (`0%` forgetting)**<br>Single-Hop `<think>` Zero-QA: `95.8 ± 5.5%` *(up to `100%`)*<br>**Wiki loss: `3.126 ± 0.016`** (`3/3`) | Incremental 60-entity Grades achieve **0% Grade-1 forgetting (`3/3`)**, **lower Wh (`3/3`)**, and **better Wikipedia loss (`3/3`)** without full-dataset retraining. |

---

## Quickstart

```bash
pip install -e .
python -m unittest -v
```

### Minimal Example

```python
import torch
from classes_trainer import (
    ClassesTrainer,
    GradeSpec,
    format_numerical_abacus,
    format_verbal_abacus_qa,
)

# 1. Abacus data formatting helpers
print(format_numerical_abacus(7, "+", 3))
# -> '7 + 3 = ||||||| + ||| = |||||||||| = 10'

print(format_verbal_abacus_qa(
    question="Είναι τα αχλάδια μπλε;",
    subject_recall="Τα αχλάδια είναι πράσινα, κίτρινα και κόκκινα.",
    answer="Όχι, τα αχλάδια δεν είναι μπλε.",
    think=True,
))

# 2. Pass ANY PyTorch causal LM whose forward(idx, targets) returns (logits, loss)
# model = MyCausalLM(...)
# optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.1)

# 3. Define sequential Grades with Cyclic WSD consolidation + ~15% replay
grades = [
    GradeSpec(
        name="Grade_1",
        steps=1200,
        peak_lr=4e-4,
        end_lr=4e-5,
        mix=[("grade1_tokens", 16, True)],
    ),
    GradeSpec(
        name="Grade_2",
        steps=1200,
        peak_lr=3.5e-4,
        end_lr=4e-5,
        mix=[("grade2_tokens", 13, True), ("grade1_tokens", 3, False)],
    ),
]

# trainer = ClassesTrainer(model, optimizer, grades, seq_len=256)
# trainer.fit(pools={"grade1_tokens": ..., "grade2_tokens": ...})
```

---

## Citation

If you build upon `ClassesTrainer`, the Verbal/Numerical Abacus (*Teacher's Expectation*) method, or `HyDreaT`, please cite this repository (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{petrakis2026classestrainer,
  author       = {Petrakis, Petros},
  title        = {{ClassesTrainer: Grade-by-Grade Continual Training with Cyclic WSD Consolidation, Verbal/Numerical Abacus, and Stage-Elastic Topographic MoE}},
  year         = {2026},
  month        = dec,
  version      = {0.2.0},
  url          = {https://github.com/ppetrakis86-tech/ClassesTrainer}
}
```

## License & Mandatory Attribution

- **Source Code (`classes_trainer/`, `tests/`):** Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)). Pursuant to **Section 4(d)**, any redistribution or derivative work MUST retain and visibly display the attribution notice in [`NOTICE`](NOTICE) crediting **Petros Petrakis (Πέτρος Πετράκης)** as the original creator.
- **Documentation & Empirical Reports (`REPORT.md`, `README.md`):** Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** — any reproduction, translation, or derivative summary must explicitly credit **Petros Petrakis** and link back to this repository.
- **Note on `Top.Ic` / `HyDreaT` Model Code:** The `Top.Ic` and `HyDreaT` model implementations remain proprietary (*All Rights Reserved*) in [`ppetrakis86-tech/Top.Ic`](https://github.com/ppetrakis86-tech/Top.Ic) and are **not** licensed under this repository.
