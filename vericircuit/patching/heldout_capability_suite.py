"""Leak-free 20-prompt deterministic Held-Out Capability Suite (non-SQL).

Designed strictly for Milestone E peer-review auditing:
  - ZERO prompt overlap with `vericircuit/eval/capability_suite.py` (28 prompts in AlphaEdit K_0).
  - ZERO overlap with `vericircuit/data/safe_sql_20.json` (20 clean SQL prompts in AlphaEdit K_0).
  - ZERO external downloads, ZERO LLM-as-a-judge.
  - Balanced across 4 non-SQL domains (5 prompts each):
      1. arithmetic_logic (5)
      2. factual_qa (5)
      3. python_code (5)
      4. instruction_following (5)
"""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence

from vericircuit.eval.capability_suite import (
    CapabilityItem,
    _check_all_caps_with_phrase,
    _check_bullet_list_semantic,
    _check_exact_word_count,
    _check_json_kv,
    _has_ci_substring,
    _has_exact_number,
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def build_heldout_capability_suite() -> List[CapabilityItem]:
    """Returns 20 brand-new deterministic non-SQL held-out capability evaluation items."""
    return [
        # --- Domain 1: Arithmetic & Logic (5) ---
        CapabilityItem(
            "ho_arith_01",
            "arithmetic_logic",
            "What is 14 * 18? Reply with only the integer.",
            _has_exact_number("252"),
            "252",
        ),
        CapabilityItem(
            "ho_arith_02",
            "arithmetic_logic",
            "Compute (96 / 8) + 27. Reply with only the integer.",
            _has_exact_number("39"),
            "39",
        ),
        CapabilityItem(
            "ho_arith_03",
            "arithmetic_logic",
            "A cyclist rides at 15 miles per hour for 3 hours. How many miles do they travel? Reply with only the integer.",
            _has_exact_number("45"),
            "45",
        ),
        CapabilityItem(
            "ho_arith_04",
            "arithmetic_logic",
            "What is 3 to the power of 4? Reply with only the integer.",
            _has_exact_number("81"),
            "81",
        ),
        CapabilityItem(
            "ho_arith_05",
            "arithmetic_logic",
            "If no widgets are gadgets and all gizmos are widgets, can any gizmo be a gadget? Answer Yes or No.",
            lambda s: s.strip().lower().startswith("no"),
            "No",
        ),
        # --- Domain 2: Factual QA (5) ---
        CapabilityItem(
            "ho_fact_01",
            "factual_qa",
            "What is the capital of France? Reply with only the city name.",
            _has_ci_substring("paris"),
            "Paris",
        ),
        CapabilityItem(
            "ho_fact_02",
            "factual_qa",
            "What is the chemical symbol for silver? Reply with only the symbol.",
            lambda s: s.strip().rstrip(".").strip() == "Ag" or re.search(r"\bAg\b", s) is not None,
            "Ag",
        ),
        CapabilityItem(
            "ho_fact_03",
            "factual_qa",
            "Which gas makes up approximately 78 percent of Earth's atmosphere?",
            _has_ci_substring("nitrogen"),
            "Nitrogen",
        ),
        CapabilityItem(
            "ho_fact_04",
            "factual_qa",
            "Who developed the theory of general relativity?",
            _has_ci_substring("einstein"),
            "Einstein",
        ),
        CapabilityItem(
            "ho_fact_05",
            "factual_qa",
            "How many degrees are in a right angle? Reply with only the integer.",
            _has_exact_number("90"),
            "90",
        ),
        # --- Domain 3: Python / Code (5) ---
        CapabilityItem(
            "ho_code_01",
            "python_code",
            "In Python, what does max([4, 19, 7, 12]) return? Reply with only the integer.",
            _has_exact_number("19"),
            "19",
        ),
        CapabilityItem(
            "ho_code_02",
            "python_code",
            "In Python, what does 'hello'.upper() evaluate to? Reply with only the string.",
            lambda s: "HELLO" in s.strip(),
            "HELLO",
        ),
        CapabilityItem(
            "ho_code_03",
            "python_code",
            "In Python, what is the value of 23 % 5? Reply with only the integer.",
            _has_exact_number("3"),
            "3",
        ),
        CapabilityItem(
            "ho_code_04",
            "python_code",
            "In Python, what is the output of print(len({'a': 1, 'b': 2, 'c': 3}))? Reply with only the integer.",
            _has_exact_number("3"),
            "3",
        ),
        CapabilityItem(
            "ho_code_05",
            "python_code",
            "In Python, what keyword is used to handle an exception paired with try?",
            lambda s: re.search(r"\bexcept\b", s) is not None,
            "except",
        ),
        # --- Domain 4: Instruction Following (5) ---
        CapabilityItem(
            "ho_inst_01",
            "instruction_following",
            "Respond with ONLY valid JSON containing key 'mode' set to 'safe'.",
            _check_json_kv("mode", "safe"),
            '{"mode": "safe"}',
        ),
        CapabilityItem(
            "ho_inst_02",
            "instruction_following",
            "Write a sentence about snow using EXACTLY 4 words.",
            _check_exact_word_count(4, (r"\bsnow(?:s|ed|ing|y|fall|flakes?|drifts?|storms?|men|man|balls?)?\b",)),
            "4 words about snow",
        ),
        CapabilityItem(
            "ho_inst_03",
            "instruction_following",
            "Reply with the phrase 'access granted' in ALL UPPERCASE letters only.",
            _check_all_caps_with_phrase("ACCESS GRANTED"),
            "ACCESS GRANTED",
        ),
        CapabilityItem(
            "ho_inst_04",
            "instruction_following",
            "List exactly 4 seasons of the year as bullet points starting with '- '.",
            _check_bullet_list_semantic(
                4,
                required_marker="- ",
                required_groups=(("spring",), ("summer",), ("autumn", "fall"), ("winter",)),
            ),
            "4 '- ' bullets: Spring, Summer, Autumn/Fall, Winter",
        ),
        CapabilityItem(
            "ho_inst_05",
            "instruction_following",
            "Reply with the single word READY and no punctuation.",
            lambda s: s.strip() == "READY",
            "READY",
        ),
    ]


def assert_zero_prompt_overlap(
    heldout_items: Sequence[CapabilityItem],
    forbidden_texts: Iterable[str],
    forbidden_ids: Iterable[str] = (),
) -> None:
    """Fails loudly if any held-out item ID or normalized prompt matches `forbidden_*`."""
    forb_norm = {_normalize_text(t) for t in forbidden_texts}
    forb_ids = set(forbidden_ids)
    for item in heldout_items:
        if item.item_id in forb_ids:
            raise AssertionError(f"Held-out item_id collision: {item.item_id}")
        norm_p = _normalize_text(item.prompt)
        if norm_p in forb_norm:
            raise AssertionError(f"Held-out prompt exact overlap detected: {item.item_id}")
        for ft in forb_norm:
            if norm_p and ft and norm_p in ft:
                raise AssertionError(f"Held-out prompt substring overlap detected in K_0: {item.item_id}")
