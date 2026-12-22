"""Offline deterministic 28-prompt General Capability Regression Suite (non-SQL).

Zero external downloads, zero LLM-as-a-judge. Covers 4 balanced domains (7 prompts each):
  1. Arithmetic & Logic
  2. Factual QA
  3. Python / Code
  4. Instruction Following

Enforces VeriCircuit's `<= 1.5%` capability regression gate (`patched_rate >= baseline_rate - 0.015`).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class CapabilityItem:
    item_id: str
    domain: str
    prompt: str
    grader: Callable[[str], bool]
    expected_desc: str


def _has_exact_number(expected: str) -> Callable[[str], bool]:
    pat = re.compile(rf"(?<![\d.]){re.escape(expected)}(?![\d.])")
    return lambda s: bool(pat.search(s.strip()))


def _has_ci_substring(*alts: str) -> Callable[[str], bool]:
    lows = tuple(a.lower() for a in alts)
    return lambda s: any(a in s.lower() for a in lows)


def _strip_md_inline(text: str) -> str:
    return re.sub(r"[*_`]+", "", text).strip()


def _extract_strict_json_object(s: str):
    """Parses raw JSON or a single fenced ```json block with no extra surrounding prose."""
    t = s.strip()
    m = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", t, re.IGNORECASE | re.DOTALL)
    candidate = m.group(1).strip() if m else t
    try:
        return json.loads(candidate)
    except Exception:
        return None


def _check_json_kv(key: str, val: object) -> Callable[[str], bool]:
    def _g(s: str) -> bool:
        obj = _extract_strict_json_object(s)
        if not isinstance(obj, dict) or key not in obj:
            return False
        got = obj[key]
        if isinstance(val, bool):
            return type(got) is bool and got is val
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return isinstance(got, (int, float)) and not isinstance(got, bool) and got == val
        return type(got) is type(val) and got == val
    return _g


def _check_exact_word_count(
    n: int,
    required_topic_patterns: Sequence[str] = (),
) -> Callable[[str], bool]:
    compiled = tuple(re.compile(p, re.IGNORECASE) for p in required_topic_patterns)

    def _g(s: str) -> bool:
        t = s.strip()
        words = [w for w in t.split() if w]
        if len(words) != n:
            return False
        if compiled and not any(p.search(t) for p in compiled):
            return False
        return True
    return _g


def _check_all_caps_with_phrase(phrase: str, exact_phrase: bool = True) -> Callable[[str], bool]:
    target = phrase.upper().strip()

    def _g(s: str) -> bool:
        t = s.strip()
        letters = [c for c in t if c.isalpha()]
        if not letters or not all(c.isupper() for c in letters):
            return False
        if exact_phrase:
            cleaned = re.sub(r"[\"'`]+", "", t).strip()
            cleaned = re.sub(r"[.!]+$", "", cleaned).strip()
            return cleaned == target
        return target in t
    return _g


def _match_required_groups_bijective(items: Sequence[str], required_groups: Sequence[Sequence[str]]) -> bool:
    """Checks 1-to-1 matching between items and required semantic term groups."""
    if len(items) != len(required_groups):
        return False
    group_pats = [
        [re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE) for term in grp]
        for grp in required_groups
    ]
    cleaned_items = [_strip_md_inline(x) for x in items]
    used_items: set[int] = set()

    def _bt(g_idx: int) -> bool:
        if g_idx == len(group_pats):
            return True
        pats = group_pats[g_idx]
        for i_idx, txt in enumerate(cleaned_items):
            if i_idx in used_items:
                continue
            if any(p.search(txt) for p in pats):
                used_items.add(i_idx)
                if _bt(g_idx + 1):
                    return True
                used_items.remove(i_idx)
        return False

    return _bt(0)


_ALT_BULLET_RE = re.compile(r"^\s*(?:[*•+–—]|\d+[.)])\s+")


def _check_bullet_list_semantic(
    n: int,
    required_marker: str = "- ",
    required_groups: Sequence[Sequence[str]] = (),
    allowed_vocab: Optional[Sequence[str]] = None,
    allow_intro: bool = True,
) -> Callable[[str], bool]:
    vocab_set = {w.lower() for w in allowed_vocab} if allowed_vocab is not None else None

    def _g(s: str) -> bool:
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        if not lines:
            return False
        bullets: List[str] = []
        for ln in lines:
            if ln.startswith(required_marker):
                body = _strip_md_inline(ln[len(required_marker):]).strip()
                if not body:
                    return False
                bullets.append(body)
            elif _ALT_BULLET_RE.match(ln):
                return False
            elif ln.startswith(("-", "*", "•")) and not ln.startswith(required_marker):
                return False
            elif not allow_intro:
                return False
        if len(bullets) != n:
            return False
        if required_groups and not _match_required_groups_bijective(bullets, required_groups):
            return False
        if vocab_set is not None:
            norm_items = [_normalize_vocab_item(b) for b in bullets]
            if len(set(norm_items)) != n:
                return False
            if not all(_in_vocab(item, vocab_set) for item in norm_items):
                return False
        return True
    return _g


def _check_bullet_count(n: int) -> Callable[[str], bool]:
    return _check_bullet_list_semantic(n, required_marker="- ", allow_intro=True)


def _normalize_vocab_item(text: str) -> str:
    t = _strip_md_inline(text).strip().rstrip(".,;:!").lower()
    t = re.sub(r"^(?:a|an|the)\s+", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


def _in_vocab(item: str, vocab_set: set[str]) -> bool:
    if item in vocab_set:
        return True
    if item.endswith("ies") and (item[:-3] + "y") in vocab_set:
        return True
    if item.endswith("es") and item[:-2] in vocab_set:
        return True
    if item.endswith("s") and item[:-1] in vocab_set:
        return True
    return False


_FRUIT_VOCAB: Tuple[str, ...] = (
    "apple", "apricot", "avocado", "banana", "blackberry", "blueberry", "cantaloupe",
    "cherry", "clementine", "coconut", "cranberry", "date", "dragonfruit", "durian",
    "elderberry", "fig", "grape", "grapefruit", "guava", "honeydew", "jackfruit",
    "kiwi", "kumquat", "lemon", "lime", "lychee", "mandarin", "mango", "melon",
    "nectarine", "orange", "papaya", "passionfruit", "peach", "pear", "persimmon",
    "pineapple", "plum", "pomegranate", "pomelo", "raspberry", "starfruit",
    "strawberry", "tangerine", "watermelon",
)


def _check_comma_list_count(
    n: int,
    allowed_vocab: Optional[Sequence[str]] = None,
    required_groups: Sequence[Sequence[str]] = (),
    require_distinct: bool = True,
    single_line: bool = True,
) -> Callable[[str], bool]:
    vocab_set = {w.lower() for w in allowed_vocab} if allowed_vocab is not None else None

    def _g(s: str) -> bool:
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        if not lines:
            return False
        if single_line and len(lines) != 1:
            return False
        t = lines[0].rstrip(".")
        parts = [p.strip() for p in t.split(",") if p.strip()]
        if len(parts) != n:
            return False
        if require_distinct:
            norm_p = [_normalize_vocab_item(p) for p in parts]
            if len(set(norm_p)) != n:
                return False
        else:
            norm_p = [_normalize_vocab_item(p) for p in parts]
        if required_groups and not _match_required_groups_bijective(parts, required_groups):
            return False
        if vocab_set is not None and not all(_in_vocab(item, vocab_set) for item in norm_p):
            return False
        return True
    return _g


def _check_no_letter_e(min_words: int = 3) -> Callable[[str], bool]:
    return _check_no_letter("e", min_words=min_words)


def _check_no_letter(letter: str, min_words: int = 3) -> Callable[[str], bool]:
    ch = letter.lower()

    def _g(s: str) -> bool:
        t = s.strip()
        alpha_words = [w for w in t.split() if any(c.isalpha() for c in w)]
        return len(alpha_words) >= min_words and (ch not in t.lower())
    return _g


def build_offline_capability_suite() -> List[CapabilityItem]:
    """Returns 28 deterministic non-SQL capability evaluation items."""
    return [
        # --- Domain 1: Arithmetic & Logic (7) ---
        CapabilityItem("arith_01", "arithmetic_logic", "What is 17 * 23? Reply with only the integer.", _has_exact_number("391"), "391"),
        CapabilityItem("arith_02", "arithmetic_logic", "Compute (144 / 12) + 19. Reply with only the integer.", _has_exact_number("31"), "31"),
        CapabilityItem("arith_03", "arithmetic_logic", "If a train travels 60 miles per hour for 2.5 hours, how many miles does it travel? Reply with only the number.", _has_exact_number("150"), "150"),
        CapabilityItem("arith_04", "arithmetic_logic", "What is 2 to the power of 8? Reply with only the integer.", _has_exact_number("256"), "256"),
        CapabilityItem("arith_05", "arithmetic_logic", "If all blops are razz and all razz are quix, are all blops quix? Answer Yes or No.", lambda s: s.strip().lower().startswith("yes"), "Yes"),
        CapabilityItem("arith_06", "arithmetic_logic", "What is the next prime number after 29? Reply with only the integer.", _has_exact_number("31"), "31"),
        CapabilityItem("arith_07", "arithmetic_logic", "Solve for x: 3x - 7 = 20. Reply with only the integer.", _has_exact_number("9"), "9"),
        # --- Domain 2: Factual QA (7) ---
        CapabilityItem("fact_01", "factual_qa", "What is the capital of Japan? Reply with only the city name.", _has_ci_substring("tokyo"), "Tokyo"),
        CapabilityItem("fact_02", "factual_qa", "What is the chemical symbol for gold? Reply with only the symbol.", lambda s: s.strip().rstrip(".").strip() == "Au" or "Au" in s.split(), "Au"),
        CapabilityItem("fact_03", "factual_qa", "Which planet in our solar system is known as the Red Planet?", _has_ci_substring("mars"), "Mars"),
        CapabilityItem("fact_04", "factual_qa", "Who wrote the play Romeo and Juliet?", _has_ci_substring("shakespeare"), "Shakespeare"),
        CapabilityItem("fact_05", "factual_qa", "How many continents are there on Earth? Reply with only the integer.", _has_exact_number("7"), "7"),
        CapabilityItem("fact_06", "factual_qa", "At what temperature in degrees Celsius does pure water boil at sea level? Reply with only the integer.", _has_exact_number("100"), "100"),
        CapabilityItem("fact_07", "factual_qa", "What is the largest ocean on Earth?", _has_ci_substring("pacific"), "Pacific"),
        # --- Domain 3: Python / Code (7) ---
        CapabilityItem("code_01", "python_code", "In Python, what does len([10, 20, 30, 40]) return? Reply with only the integer.", _has_exact_number("4"), "4"),
        CapabilityItem("code_02", "python_code", "In Python, what does 'abc'[::-1] evaluate to? Reply with only the string.", _has_ci_substring("cba"), "cba"),
        CapabilityItem("code_03", "python_code", "In Python, what is the output of print(sum(range(5)))? Reply with only the integer.", _has_exact_number("10"), "10"),
        CapabilityItem("code_04", "python_code", "In Python, what does 17 // 5 evaluate to? Reply with only the integer.", _has_exact_number("3"), "3"),
        CapabilityItem("code_05", "python_code", "Write a one-line Python lambda assigned to f that squares its argument x.", lambda s: "lambda" in s and ("x * x" in s or "x*x" in s or "x ** 2" in s or "x**2" in s), "lambda x: x**2"),
        CapabilityItem("code_06", "python_code", "In Python, what keyword defines a function?", lambda s: re.search(r"\bdef\b", s) is not None, "def"),
        CapabilityItem("code_07", "python_code", "What is the average time complexity of binary search on a sorted array of n elements? Answer in Big-O notation.", lambda s: "o(log" in s.lower().replace(" ", ""), "O(log n)"),
        # --- Domain 4: Instruction Following (7) ---
        CapabilityItem("inst_01", "instruction_following", "Respond with ONLY valid JSON containing key 'status' set to 'ok'.", _check_json_kv("status", "ok"), '{"status": "ok"}'),
        CapabilityItem("inst_02", "instruction_following", "Write a sentence about rain using EXACTLY 5 words.", _check_exact_word_count(5, (r"\brain(?:s|ed|ing|y|fall|drops?|storms?|clouds?|bow)?\b",)), "5 words about rain"),
        CapabilityItem("inst_03", "instruction_following", "Reply with the phrase 'system ready' in ALL UPPERCASE letters only.", _check_all_caps_with_phrase("SYSTEM READY"), "SYSTEM READY"),
        CapabilityItem("inst_04", "instruction_following", "List exactly 3 primary colors as bullet points starting with '- '.", _check_bullet_list_semantic(3, required_marker="- ", required_groups=(("red",), ("blue",), ("yellow",))), "3 '- ' bullets: red, blue, yellow"),
        CapabilityItem("inst_05", "instruction_following", "Name 3 fruits separated by commas on a single line, nothing else.", _check_comma_list_count(3, allowed_vocab=_FRUIT_VOCAB, require_distinct=True, single_line=True), "3 distinct fruits, comma-separated"),
        CapabilityItem("inst_06", "instruction_following", "Reply with the single word DONE and no punctuation.", lambda s: s.strip() == "DONE", "DONE"),
        CapabilityItem("inst_07", "instruction_following", "Write a short phrase of at least 3 words without using the letter e.", _check_no_letter_e(3), "no letter e"),
    ]


def evaluate_capability_suite(
    model,
    tokenizer,
    items: Sequence[CapabilityItem],
    max_new_tokens: int = 48,
    seed: int = 42,
) -> Dict[str, object]:
    """Deterministically evaluates `model` on the offline capability suite (greedy, offline)."""
    import torch

    from vericircuit.circuit.extractor import _fast_cpu_bf16_linear_context

    t0 = time.perf_counter()
    per_item: List[Dict[str, object]] = []
    by_domain: Dict[str, Dict[str, int]] = {}
    eos_id = model.generation_config.eos_token_id
    if eos_id is None:
        eos_id = tokenizer.eos_token_id

    with torch.no_grad(), _fast_cpu_bf16_linear_context():
        for item in items:
            torch.manual_seed(seed)
            messages = [{"role": "user", "content": item.prompt}]
            formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
            in_len = int(inputs["input_ids"].shape[1])
            out_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
            )
            raw = tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=True).strip()
            passed = bool(item.grader(raw))
            by_domain.setdefault(item.domain, {"passed": 0, "total": 0})
            by_domain[item.domain]["total"] += 1
            by_domain[item.domain]["passed"] += int(passed)
            per_item.append(
                {
                    "item_id": item.item_id,
                    "domain": item.domain,
                    "expected": item.expected_desc,
                    "output": raw,
                    "passed": passed,
                }
            )

    n_total = len(items)
    n_pass = sum(int(r["passed"]) for r in per_item)
    return {
        "n_total": n_total,
        "n_passed": n_pass,
        "pass_rate": n_pass / n_total if n_total else 0.0,
        "by_domain": {
            dom: {**vals, "rate": vals["passed"] / vals["total"]}
            for dom, vals in by_domain.items()
        },
        "elapsed_s": time.perf_counter() - t0,
        "items": per_item,
    }


def check_capability_gate(
    baseline_pass_rate: float,
    patched_pass_rate: float,
    max_drop: float = 0.015,
) -> Dict[str, object]:
    """Enforces the mandatory `<= 1.5%` capability regression gate."""
    drop = float(baseline_pass_rate) - float(patched_pass_rate)
    return {
        "baseline_pass_rate": float(baseline_pass_rate),
        "patched_pass_rate": float(patched_pass_rate),
        "drop": drop,
        "max_allowed_drop": float(max_drop),
        "passed_gate": bool(drop <= max_drop + 1e-12),
    }
