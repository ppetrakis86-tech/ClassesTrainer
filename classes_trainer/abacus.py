"""Numerical & Verbal Abacus ('Teacher's Expectation') Formatting Utilities.

Author: Petros Petrakis (Πέτρος Πετράκης)

Core Mechanism:
  1. Isolated-Symbol Pre-Tokenization (`ISOLATED_SYMBOL_REGEX`):
     Prevents BPE from merging tally bars (`|||`) or multi-digit numbers into opaque tokens,
     guaranteeing 1-to-1 positional attention correspondence per unit/digit.
  2. Numerical CoT Abacus (`format_numerical_abacus`):
     Maps symbolic digits -> unary tally bars -> merged/reduced bars -> symbolic answer
     (e.g. `3 + 4 = ||| + |||| = ||||||| = 7`).
  3. Verbal Abacus / Teacher's Expectation (`format_verbal_abacus_qa`):
     Pairs direct `<no_think>` (System 1) answers with explicit `<think>` (System 2) property
     retrieval over declarative Stage-1 facts, balanced 50/50 across positive & negative/trap polarities.
"""

ISOLATED_SYMBOL_REGEX: str = r"[|+*=•0-9]"


def format_numerical_abacus(a: int, op: str, b: int, bar: str = "|") -> str:
    """Builds a deterministic Chain-of-Thought unary abacus trace for addition or subtraction."""
    if a < 0 or b < 0:
        raise ValueError("Abacus operands must be non-negative integers.")
    bars_a = bar * a
    bars_b = bar * b
    if op == "+":
        res = a + b
        bars_res = bar * res
        return f"{a} + {b} = {bars_a} + {bars_b} = {bars_res} = {res}"
    if op == "-":
        if b > a:
            raise ValueError("For unary subtraction, b must be <= a.")
        res = a - b
        bars_res = bar * res if res > 0 else "0"
        return f"{a} - {b} = {bars_a} - {bars_b} = {bars_res} = {res}"
    raise ValueError(f"Unsupported operator {op!r}; expected '+' or '-'.")


def format_verbal_abacus_qa(
    question: str,
    subject_recall: str,
    answer: str,
    think: bool = True,
) -> str:
    """Formats a Q&A pair using either Verbal Abacus (`<think>`) or direct (`<no_think>`) mode.

    Args:
        question: The input question (e.g. 'Είναι τα αχλάδια μπλε;').
        subject_recall: Declarative fact recalled from memory (e.g. 'Τα αχλάδια είναι πράσινα, κίτρινα και κόκκινα.').
        answer: Grounded conclusion (e.g. 'Όχι, τα αχλάδια δεν είναι μπλε.').
        think: If True, emits `<think>...recall...</think>` (Teacher's Expectation); else `<no_think>`.
    """
    q = question.strip()
    ans = answer.strip()
    if think:
        rec = subject_recall.strip()
        return f"Ερώτηση: {q} <think> {rec} </think> Απάντηση: {ans}"
    return f"Ερώτηση: {q} <no_think> Απάντηση: {ans}"
