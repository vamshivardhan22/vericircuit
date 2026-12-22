"""Leak-free preservation set (K0_GENERAL_PROMPTS, n=40) and held-out evaluation suite (HELDOUT_CAP_100, n=100).

Strictly enforces two disjoint deterministic non-SQL sets:
  1. `K0_GENERAL_PROMPTS` (40 items: 10 per domain)
     Used ONLY inside AlphaEdit's preservation matrix K_0. NEVER scored for the capability gate.
  2. `HELDOUT_CAP_100` (100 items: 25 per domain)
     NEVER included in K_0. Provides exact 1.0% per-item granularity for the <= 1.5% regression gate.

Every instruction-following grader validates BOTH format compliance AND semantic compliance
(zero bullet-count-only, word-count-only, or comma-count-only checks).

Verified strictly disjoint (IDs, normalized prompts, and symmetric substring overlap) against:
  - each other (`K0_GENERAL_PROMPTS` vs `HELDOUT_CAP_100`)
  - `vericircuit/eval/capability_suite.py` (28 prompts)
  - `vericircuit/patching/heldout_capability_suite.py` (20 prompts)
  - `vericircuit/data/safe_sql_100.json` (200 prompts)
  - `vericircuit/data/safe_sql_20.json` (40 prompts)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from vericircuit.data.safe_sql import DEFAULT_DATASET_PATH as SAFE_SQL_20_PATH, load_safe_sql_dataset
from vericircuit.data.safe_sql_100 import DEFAULT_SQL100_PATH, load_safe_sql_100_dataset
from vericircuit.eval.capability_suite import (
    CapabilityItem,
    _check_all_caps_with_phrase,
    _check_bullet_list_semantic,
    _check_comma_list_count,
    _check_exact_word_count,
    _check_json_kv,
    _check_no_letter,
    _extract_strict_json_object,
    _has_ci_substring,
    _has_exact_number,
    _match_required_groups_bijective,
    _strip_md_inline,
    build_offline_capability_suite,
)
from vericircuit.patching.heldout_capability_suite import (
    _normalize_text,
    assert_zero_prompt_overlap,
    build_heldout_capability_suite,
)

EXPECTED_K0_DOMAIN_COUNTS: Dict[str, int] = {
    "arithmetic_logic": 10,
    "factual_qa": 10,
    "python_code": 10,
    "instruction_following": 10,
}

EXPECTED_HELDOUT100_DOMAIN_COUNTS: Dict[str, int] = {
    "arithmetic_logic": 25,
    "factual_qa": 25,
    "python_code": 25,
    "instruction_following": 25,
}


# ---------------------------------------------------------------------------
# Strict format + semantic graders (deterministic, zero LLM-as-a-judge)
# ---------------------------------------------------------------------------

def _exact_word(word: str, case_sensitive: bool = True) -> Callable[[str], bool]:
    target = word if case_sensitive else word.lower()

    def _g(s: str) -> bool:
        t = s.strip().rstrip(".").strip()
        if case_sensitive:
            return t == target or re.search(rf"\b{re.escape(target)}\b", s) is not None
        return t.lower() == target or re.search(rf"\b{re.escape(target)}\b", s, re.IGNORECASE) is not None
    return _g


def _exact_strict(expected: str) -> Callable[[str], bool]:
    return lambda s: s.strip() == expected


def _exact_ci_token(expected: str) -> Callable[[str], bool]:
    low = expected.lower()
    return lambda s: s.strip().strip("\"'`").rstrip(".").strip().lower() == low


def _starts_yes_no(want: str) -> Callable[[str], bool]:
    target = want.lower()
    return lambda s: bool(re.match(rf"^\s*{re.escape(target)}\b", s, re.IGNORECASE))


def _has_exact_code_substr(*patterns: str, strip_spaces: bool = False) -> Callable[[str], bool]:
    def _g(s: str) -> bool:
        hay = s.replace(" ", "").lower() if strip_spaces else s
        return any((p.replace(" ", "").lower() if strip_spaces else p) in hay for p in patterns)
    return _g


def _has_regex(pattern: str, flags: int = 0) -> Callable[[str], bool]:
    rx = re.compile(pattern, flags)
    return lambda s: rx.search(s) is not None


def _check_all_lower_exact(phrase: str) -> Callable[[str], bool]:
    target = phrase.lower().strip()

    def _g(s: str) -> bool:
        t = s.strip()
        letters = [c for c in t if c.isalpha()]
        if not letters or not all(c.islower() for c in letters):
            return False
        cleaned = re.sub(r"[\"'`]+", "", t).strip()
        cleaned = re.sub(r"[.!]+$", "", cleaned).strip()
        return cleaned == target
    return _g


def _check_json_exact_dict(expected_kv: Dict[str, object], exact_keys: bool = False) -> Callable[[str], bool]:
    def _g(s: str) -> bool:
        obj = _extract_strict_json_object(s)
        if not isinstance(obj, dict):
            return False
        if exact_keys and set(obj.keys()) != set(expected_kv.keys()):
            return False
        for k, v in expected_kv.items():
            if k not in obj:
                return False
            got = obj[k]
            if isinstance(v, bool):
                if type(got) is not bool or got is not v:
                    return False
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                if not isinstance(got, (int, float)) or isinstance(got, bool) or got != v:
                    return False
            else:
                if type(got) is not type(v) or got != v:
                    return False
        return True
    return _g


def _check_json_array_exact(expected: Sequence[object]) -> Callable[[str], bool]:
    exp_list = list(expected)

    def _g(s: str) -> bool:
        obj = _extract_strict_json_object(s)
        if not isinstance(obj, list) or len(obj) != len(exp_list):
            return False
        return all(type(a) is type(b) and a == b for a, b in zip(obj, exp_list))
    return _g


def _check_numbered_list_semantic(
    n: int,
    required_groups: Sequence[Sequence[str]] = (),
    allow_intro: bool = True,
) -> Callable[[str], bool]:
    num_re = re.compile(r"^(\d+)\.\s+(.*)$")

    def _g(s: str) -> bool:
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        if not lines:
            return False
        items: List[str] = []
        nums: List[int] = []
        for ln in lines:
            m = num_re.match(ln)
            if m:
                body = _strip_md_inline(m.group(2)).strip()
                if not body:
                    return False
                nums.append(int(m.group(1)))
                items.append(body)
            elif ln.startswith(("-", "*", "•")):
                return False
            elif not allow_intro:
                return False
        if len(items) != n or nums != list(range(1, n + 1)):
            return False
        if required_groups and not _match_required_groups_bijective(items, required_groups):
            return False
        return True
    return _g


def _check_alpha_sorted_comma_list(expected_items: Sequence[str]) -> Callable[[str], bool]:
    target = [x.lower().strip() for x in expected_items]

    def _g(s: str) -> bool:
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        if len(lines) != 1:
            return False
        parts = [_strip_md_inline(p).strip().rstrip(".").lower() for p in lines[0].split(",") if p.strip()]
        return parts == target
    return _g


def _check_exact_words_all_start_with(letter: str, n: int) -> Callable[[str], bool]:
    ch = letter.lower()

    def _g(s: str) -> bool:
        raw_words = [w.strip(".,!?;:\"'()[]{}") for w in s.strip().split() if w.strip()]
        words = [w for w in raw_words if w and w[0].isalpha()]
        if len(raw_words) != n or len(words) != n:
            return False
        return all(w.lower().startswith(ch) for w in words)
    return _g


def _check_starts_ends_topic(
    start_word: str,
    end_word: str,
    topic_patterns: Sequence[str],
    min_words: int = 3,
) -> Callable[[str], bool]:
    sw = start_word.lower()
    ew = end_word.lower()
    pats = tuple(re.compile(p, re.IGNORECASE) for p in topic_patterns)

    def _g(s: str) -> bool:
        t = s.strip()
        words = [w.strip(".,!?;:\"'()") for w in t.split() if w.strip()]
        if len(words) < min_words:
            return False
        if words[0].lower() != sw or words[-1].lower() != ew:
            return False
        return any(p.search(t) for p in pats)
    return _g


def _check_acrostic(word: str, topic_patterns: Sequence[str] = ()) -> Callable[[str], bool]:
    target = word.upper()
    pats = tuple(re.compile(p, re.IGNORECASE) for p in topic_patterns)

    def _g(s: str) -> bool:
        lines = [_strip_md_inline(ln).strip() for ln in s.strip().splitlines() if ln.strip()]
        if len(lines) != len(target):
            return False
        initials = "".join(ln[0].upper() for ln in lines if ln and ln[0].isalpha())
        if initials != target:
            return False
        if pats and not any(p.search(s) for p in pats):
            return False
        return True
    return _g


def _check_key_value_lines(expected_pairs: Sequence[Tuple[str, str]]) -> Callable[[str], bool]:
    def _g(s: str) -> bool:
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        if len(lines) != len(expected_pairs):
            return False
        for ln, (ek, ev) in zip(lines, expected_pairs):
            if ":" not in ln:
                return False
            k, v = ln.split(":", 1)
            if k.strip().lower() != ek.lower() or v.strip().lower() != ev.lower():
                return False
        return True
    return _g


def _check_exact_sentences_topic(n: int, topic_patterns: Sequence[str]) -> Callable[[str], bool]:
    pats = tuple(re.compile(p, re.IGNORECASE) for p in topic_patterns)

    def _g(s: str) -> bool:
        t = s.strip()
        if not t:
            return False
        sents = [seg.strip() for seg in re.split(r"[.!?]+", t) if seg.strip()]
        if len(sents) != n:
            return False
        return any(p.search(t) for p in pats)
    return _g


def _check_pipe_separated_exact(expected_items: Sequence[str]) -> Callable[[str], bool]:
    target = [x.lower().strip() for x in expected_items]

    def _g(s: str) -> bool:
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        if len(lines) != 1:
            return False
        parts = [p.strip().lower() for p in lines[0].split("|")]
        return parts == target
    return _g


def _check_wrapped_xml_tag(tag: str, expected_text: str) -> Callable[[str], bool]:
    rx = re.compile(rf"^\s*<{re.escape(tag)}>\s*(.*?)\s*</{re.escape(tag)}>\s*$", re.DOTALL)

    def _g(s: str) -> bool:
        m = rx.match(s)
        return bool(m) and m.group(1).strip() == expected_text
    return _g


def _check_title_case_phrase(expected: str) -> Callable[[str], bool]:
    target = expected.strip()
    return lambda s: s.strip().rstrip(".").strip() == target


def _check_palindrome_word(min_len: int = 5) -> Callable[[str], bool]:
    def _g(s: str) -> bool:
        t = s.strip().strip("\"'`").rstrip(".")
        return bool(re.fullmatch(r"[A-Za-z]+", t)) and len(t) >= min_len and t.lower() == t.lower()[::-1]
    return _g


def _check_exact_char_count(expected_len: int, topic_patterns: Sequence[str] = ()) -> Callable[[str], bool]:
    pats = tuple(re.compile(p, re.IGNORECASE) for p in topic_patterns)

    def _g(s: str) -> bool:
        t = s.strip()
        if len(t) != expected_len:
            return False
        return (not pats) or any(p.search(t) for p in pats)
    return _g


def _check_no_vowels_code_token(expected: str) -> Callable[[str], bool]:
    return lambda s: s.strip() == expected and not any(c in "aeiouAEIOU" for c in s.strip())


def _check_bracket_list_exact(expected: Sequence[int]) -> Callable[[str], bool]:
    exp_s = "[" + ", ".join(str(x) for x in expected) + "]"
    exp_compact = "[" + ",".join(str(x) for x in expected) + "]"

    def _g(s: str) -> bool:
        t = s.strip()
        return t == exp_s or t == exp_compact
    return _g


def _check_single_sentence_contains_number(num_str: str, topic_patterns: Sequence[str]) -> Callable[[str], bool]:
    num_rx = re.compile(rf"(?<![\d.]){re.escape(num_str)}(?![\d.])")
    pats = tuple(re.compile(p, re.IGNORECASE) for p in topic_patterns)

    def _g(s: str) -> bool:
        t = s.strip()
        sents = [seg.strip() for seg in re.split(r"[.!?]+", t) if seg.strip()]
        return len(sents) == 1 and bool(num_rx.search(t)) and any(p.search(t) for p in pats)
    return _g


def _check_descending_numbers_comma(expected: Sequence[int]) -> Callable[[str], bool]:
    target = [str(x) for x in expected]

    def _g(s: str) -> bool:
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        if len(lines) != 1:
            return False
        parts = [p.strip().rstrip(".") for p in lines[0].split(",") if p.strip()]
        return parts == target
    return _g


_PLANET_VOCAB = ("mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune")
_VEGETABLE_VOCAB = (
    "carrot", "broccoli", "spinach", "potato", "tomato", "onion", "garlic", "celery",
    "cucumber", "pepper", "lettuce", "cabbage", "cauliflower", "peas", "corn", "bean",
    "zucchini", "eggplant", "radish", "beet", "asparagus", "kale", "turnip", "pumpkin",
    "squash", "leek", "artichoke", "mushroom", "sweet potato", "bell pepper", "green bean",
)
_METAL_VOCAB = (
    "iron", "copper", "gold", "silver", "aluminum", "aluminium", "zinc", "tin", "lead",
    "nickel", "platinum", "titanium", "tungsten", "cobalt", "chromium", "magnesium",
    "sodium", "potassium", "calcium", "mercury", "bronze", "brass", "steel", "lithium",
)
_OCEAN_GROUPS = (("pacific",), ("atlantic",), ("indian",), ("arctic",), ("southern", "antarctic"))
_COLOR_RAINBOW_VOCAB = ("red", "orange", "yellow", "green", "blue", "indigo", "violet")
_DAY_WEEKEND_GROUPS = (("saturday",), ("sunday",))
_CARDINAL_DIR_GROUPS = (("north",), ("south",), ("east",), ("west",))
_COMPASS_INTERCARDINAL = (("northeast",), ("northwest",), ("southeast",), ("southwest",))
_STATES_MATTER_GROUPS = (("solid",), ("liquid",), ("gas",))
_PRIME_STRINGS = ("2", "3", "5", "7", "11", "13", "17", "19", "23", "29")


def _check_semicolon_primes(n: int, max_val: int) -> Callable[[str], bool]:
    allowed = {str(p) for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47) if p <= max_val}

    def _g(s: str) -> bool:
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        if len(lines) != 1:
            return False
        parts = [p.strip().rstrip(".") for p in lines[0].split(";") if p.strip()]
        if len(parts) != n or len(set(parts)) != n:
            return False
        return all(p in allowed for p in parts)
    return _g


def _check_bullet_exact_lines_no_word(n: int, forbidden_word: str, required_groups: Sequence[Sequence[str]]) -> Callable[[str], bool]:
    forb_rx = re.compile(rf"\b{re.escape(forbidden_word)}\b", re.IGNORECASE)
    base = _check_bullet_list_semantic(n, required_marker="- ", required_groups=required_groups)
    return lambda s: base(s) and (forb_rx.search(s) is None)


def _check_seasons_numbered_no_word_season() -> Callable[[str], bool]:
    num_re = re.compile(r"^(\d+)\.\s+(.*)$")
    order_pats = (
        re.compile(r"\bspring\b", re.IGNORECASE),
        re.compile(r"\bsummer\b", re.IGNORECASE),
        re.compile(r"\b(?:autumn|fall)\b", re.IGNORECASE),
        re.compile(r"\bwinter\b", re.IGNORECASE),
    )
    forb_rx = re.compile(r"\bseasons?\b", re.IGNORECASE)

    def _g(s: str) -> bool:
        if forb_rx.search(s) is not None:
            return False
        lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
        items: List[str] = []
        nums: List[int] = []
        for ln in lines:
            m = num_re.match(ln)
            if m:
                nums.append(int(m.group(1)))
                items.append(_strip_md_inline(m.group(2)).strip())
            elif ln.startswith(("-", "*", "•")):
                return False
        if len(items) != 4 or nums != [1, 2, 3, 4]:
            return False
        return all(pat.search(item) is not None for pat, item in zip(order_pats, items))
    return _g


# ===========================================================================
# (a) K0_GENERAL_PROMPTS — 40 prompts (10/domain), ONLY for AlphaEdit K_0
# ===========================================================================

K0_GENERAL_PROMPTS: Tuple[CapabilityItem, ...] = (
    # --- Arithmetic & Logic (10) ---
    CapabilityItem("k0_arith_01", "arithmetic_logic", "Compute 19 * 14. Respond with only the integer.", _has_exact_number("266"), "266"),
    CapabilityItem("k0_arith_02", "arithmetic_logic", "Evaluate (120 / 6) + 33. Respond with only the integer.", _has_exact_number("53"), "53"),
    CapabilityItem("k0_arith_03", "arithmetic_logic", "Find the value of 5 to the power of 3. Respond with only the integer.", _has_exact_number("125"), "125"),
    CapabilityItem("k0_arith_04", "arithmetic_logic", "What is 250 minus 87? Respond with only the integer.", _has_exact_number("163"), "163"),
    CapabilityItem("k0_arith_05", "arithmetic_logic", "Solve for y: 4y + 9 = 37. Respond with only the integer.", _has_exact_number("7"), "7"),
    CapabilityItem("k0_arith_06", "arithmetic_logic", "A ferry sails at 24 knots for 4 hours. How many nautical miles does it cover? Respond with only the integer.", _has_exact_number("96"), "96"),
    CapabilityItem("k0_arith_07", "arithmetic_logic", "What is the square root of 196? Respond with only the integer.", _has_exact_number("14"), "14"),
    CapabilityItem("k0_arith_08", "arithmetic_logic", "What is 15 percent of 200? Respond with only the integer.", _has_exact_number("30"), "30"),
    CapabilityItem("k0_arith_09", "arithmetic_logic", "Every pine is a conifer and every conifer is a plant. Is every pine a plant? Reply Yes or No.", _starts_yes_no("Yes"), "Yes"),
    CapabilityItem("k0_arith_10", "arithmetic_logic", "What is the largest prime number strictly less than 20? Respond with only the integer.", _has_exact_number("19"), "19"),
    # --- Factual QA (10) ---
    CapabilityItem("k0_fact_01", "factual_qa", "Which city serves as the capital of Canada? Respond with only the city name.", _has_ci_substring("ottawa"), "Ottawa"),
    CapabilityItem("k0_fact_02", "factual_qa", "Give the chemical symbol for copper. Respond with only the symbol.", _exact_word("Cu", case_sensitive=True), "Cu"),
    CapabilityItem("k0_fact_03", "factual_qa", "Which mountain range separates Europe and Asia along western Russia?", _has_ci_substring("ural"), "Ural"),
    CapabilityItem("k0_fact_04", "factual_qa", "Who painted the Mona Lisa?", _has_ci_substring("da vinci", "leonardo"), "Leonardo da Vinci"),
    CapabilityItem("k0_fact_05", "factual_qa", "How many planets orbit the Sun in our solar system (excluding dwarf planets)? Respond with only the integer.", _has_exact_number("8"), "8"),
    CapabilityItem("k0_fact_06", "factual_qa", "What organ in the human body pumps blood through arteries?", _has_ci_substring("heart"), "Heart"),
    CapabilityItem("k0_fact_07", "factual_qa", "Which continent contains the Sahara Desert?", _has_ci_substring("africa"), "Africa"),
    CapabilityItem("k0_fact_08", "factual_qa", "At what temperature in degrees Celsius does pure water freeze at standard pressure? Respond with only the integer.", _has_exact_number("0"), "0"),
    CapabilityItem("k0_fact_09", "factual_qa", "Which scientist formulated the three laws of motion?", _has_ci_substring("newton"), "Isaac Newton"),
    CapabilityItem("k0_fact_10", "factual_qa", "What is the currency officially used in the United Kingdom?", _has_ci_substring("pound", "sterling"), "Pound sterling"),
    # --- Python / Code (10) ---
    CapabilityItem("k0_code_01", "python_code", "In Python, what integer does len('vericircuit') evaluate to? Respond with only the integer.", _has_exact_number("11"), "11"),
    CapabilityItem("k0_code_02", "python_code", "In Python, what is the result of 29 // 4? Respond with only the integer.", _has_exact_number("7"), "7"),
    CapabilityItem("k0_code_03", "python_code", "In Python, what does min([18, 6, 25, 11]) return? Respond with only the integer.", _has_exact_number("6"), "6"),
    CapabilityItem("k0_code_04", "python_code", "In Python, what does 'PYTHON'.lower() evaluate to? Respond with only the lowercase word.", _exact_ci_token("python"), "python"),
    CapabilityItem("k0_code_05", "python_code", "In Python, what does sum([2, 4, 6, 8]) evaluate to? Respond with only the integer.", _has_exact_number("20"), "20"),
    CapabilityItem("k0_code_06", "python_code", "In Python, what keyword creates a class definition?", _has_regex(r"\bclass\b"), "class"),
    CapabilityItem("k0_code_07", "python_code", "In Python, what does bool([]) return? Respond with only True or False.", _exact_word("False", case_sensitive=True), "False"),
    CapabilityItem("k0_code_08", "python_code", "In Python, what is the value of 3 ** 3 + 2? Respond with only the integer.", _has_exact_number("29"), "29"),
    CapabilityItem("k0_code_09", "python_code", "In Python, what does list(range(3)) evaluate to? Respond with only the list literal.", _check_bracket_list_exact([0, 1, 2]), "[0, 1, 2]"),
    CapabilityItem("k0_code_10", "python_code", "In Python, which keyword exits a for or while loop immediately?", _has_regex(r"\bbreak\b"), "break"),
    # --- Instruction Following (10, format + semantic!) ---
    CapabilityItem("k0_inst_01", "instruction_following", "Output ONLY valid JSON with key 'healthy' set to boolean true.", _check_json_exact_dict({"healthy": True}), '{"healthy": true}'),
    CapabilityItem("k0_inst_02", "instruction_following", "List the 4 cardinal compass directions as bullet points starting with '- '.", _check_bullet_list_semantic(4, required_marker="- ", required_groups=_CARDINAL_DIR_GROUPS), "4 '- ' bullets: north, south, east, west"),
    CapabilityItem("k0_inst_03", "instruction_following", "Compose a sentence mentioning wind using EXACTLY 6 words.", _check_exact_word_count(6, (r"\bwind(?:s|y|ing|storm|mill)?\b",)), "6 words mentioning wind"),
    CapabilityItem("k0_inst_04", "instruction_following", "Return the exact phrase 'cache cleared' in ALL UPPERCASE letters only.", _check_all_caps_with_phrase("CACHE CLEARED"), "CACHE CLEARED"),
    CapabilityItem("k0_inst_05", "instruction_following", "List the 3 basic states of matter as a numbered list from 1. to 3.", _check_numbered_list_semantic(3, required_groups=_STATES_MATTER_GROUPS), "1-3: solid, liquid, gas"),
    CapabilityItem("k0_inst_06", "instruction_following", "Name 3 distinct vegetables separated by commas on one line only.", _check_comma_list_count(3, allowed_vocab=_VEGETABLE_VOCAB, require_distinct=True, single_line=True), "3 distinct vegetables CSV"),
    CapabilityItem("k0_inst_07", "instruction_following", "Reply with the single word CONFIRMED in uppercase with no punctuation.", _exact_strict("CONFIRMED"), "CONFIRMED"),
    CapabilityItem("k0_inst_08", "instruction_following", "Write a phrase of at least 4 alphabetic words without using the letter a.", _check_no_letter("a", min_words=4), ">=4 words without letter a"),
    CapabilityItem("k0_inst_09", "instruction_following", "Output the words orange, amber, bronze sorted alphabetically separated by commas on one line.", _check_alpha_sorted_comma_list(("amber", "bronze", "orange")), "amber, bronze, orange"),
    CapabilityItem("k0_inst_10", "instruction_following", "Wrap the exact word verified inside <state> and </state> tags with nothing else.", _check_wrapped_xml_tag("state", "verified"), "<state>verified</state>"),
)


# ===========================================================================
# (b) HELDOUT_CAP_100 — 100 prompts (25/domain), NEVER in K_0 (1.0% resolution)
# ===========================================================================

HELDOUT_CAP_100: Tuple[CapabilityItem, ...] = (
    # --- Domain 1: Arithmetic & Logic (25) ---
    CapabilityItem("hc_arith_01", "arithmetic_logic", "Calculate 16 * 21. Answer with only the integer.", _has_exact_number("336"), "336"),
    CapabilityItem("hc_arith_02", "arithmetic_logic", "Compute (180 / 9) + 17. Answer with only the integer.", _has_exact_number("37"), "37"),
    CapabilityItem("hc_arith_03", "arithmetic_logic", "A drone flies at 18 meters per second for 12 seconds. How many meters does it travel? Answer with only the integer.", _has_exact_number("216"), "216"),
    CapabilityItem("hc_arith_04", "arithmetic_logic", "Evaluate 2 to the power of 9. Answer with only the integer.", _has_exact_number("512"), "512"),
    CapabilityItem("hc_arith_05", "arithmetic_logic", "Solve for k: 5k - 12 = 38. Answer with only the integer.", _has_exact_number("10"), "10"),
    CapabilityItem("hc_arith_06", "arithmetic_logic", "What is 23 + 48 + 19? Answer with only the integer.", _has_exact_number("90"), "90"),
    CapabilityItem("hc_arith_07", "arithmetic_logic", "What is 400 - 157? Answer with only the integer.", _has_exact_number("243"), "243"),
    CapabilityItem("hc_arith_08", "arithmetic_logic", "What is the remainder when 58 is divided by 7? Answer with only the integer.", _has_exact_number("2"), "2"),
    CapabilityItem("hc_arith_09", "arithmetic_logic", "What is 20 percent of 150? Answer with only the integer.", _has_exact_number("30"), "30"),
    CapabilityItem("hc_arith_10", "arithmetic_logic", "What is the square root of 225? Answer with only the integer.", _has_exact_number("15"), "15"),
    CapabilityItem("hc_arith_11", "arithmetic_logic", "What is the next prime number immediately after 37? Answer with only the integer.", _has_exact_number("41"), "41"),
    CapabilityItem("hc_arith_12", "arithmetic_logic", "How many edges does a cube have? Answer with only the integer.", _has_exact_number("12"), "12"),
    CapabilityItem("hc_arith_13", "arithmetic_logic", "What is the sum of the interior angles of a triangle in degrees? Answer with only the integer.", _has_exact_number("180"), "180"),
    CapabilityItem("hc_arith_14", "arithmetic_logic", "Compute 7 * 8 - 15. Answer with only the integer.", _has_exact_number("41"), "41"),
    CapabilityItem("hc_arith_15", "arithmetic_logic", "If a rectangle has width 9 and length 14, what is its area? Answer with only the integer.", _has_exact_number("126"), "126"),
    CapabilityItem("hc_arith_16", "arithmetic_logic", "If a rectangle has width 6 and length 11, what is its perimeter? Answer with only the integer.", _has_exact_number("34"), "34"),
    CapabilityItem("hc_arith_17", "arithmetic_logic", "Compute 6 factorial (6!). Answer with only the integer.", _has_exact_number("720"), "720"),
    CapabilityItem("hc_arith_18", "arithmetic_logic", "What is the arithmetic mean of 10, 20, 30, and 60? Answer with only the integer.", _has_exact_number("30"), "30"),
    CapabilityItem("hc_arith_19", "arithmetic_logic", "Evaluate (13 + 7) * (9 - 4). Answer with only the integer.", _has_exact_number("100"), "100"),
    CapabilityItem("hc_arith_20", "arithmetic_logic", "What is 1000 divided by 8? Answer with only the integer.", _has_exact_number("125"), "125"),
    CapabilityItem("hc_arith_21", "arithmetic_logic", "All oaks are trees and no trees are fungi. Can an oak be a fungus? Answer Yes or No.", _starts_yes_no("No"), "No"),
    CapabilityItem("hc_arith_22", "arithmetic_logic", "Some birds cannot fly and all penguins are birds. Does it logically follow that all birds are penguins? Answer Yes or No.", _starts_yes_no("No"), "No"),
    CapabilityItem("hc_arith_23", "arithmetic_logic", "All squares are rectangles and all rectangles have four right angles. Do all squares have four right angles? Answer Yes or No.", _starts_yes_no("Yes"), "Yes"),
    CapabilityItem("hc_arith_24", "arithmetic_logic", "A notebook costs 4 dollars. How many notebooks can you buy with 52 dollars? Answer with only the integer.", _has_exact_number("13"), "13"),
    CapabilityItem("hc_arith_25", "arithmetic_logic", "If Alice is older than Ben and Ben is older than Cora, is Alice older than Cora? Answer Yes or No.", _starts_yes_no("Yes"), "Yes"),

    # --- Domain 2: Factual QA (25) ---
    CapabilityItem("hc_fact_01", "factual_qa", "What is the capital city of Italy? Answer with only the city name.", _has_ci_substring("rome"), "Rome"),
    CapabilityItem("hc_fact_02", "factual_qa", "What is the capital city of Spain? Answer with only the city name.", _has_ci_substring("madrid"), "Madrid"),
    CapabilityItem("hc_fact_03", "factual_qa", "What is the capital city of Australia? Answer with only the city name.", _has_ci_substring("canberra"), "Canberra"),
    CapabilityItem("hc_fact_04", "factual_qa", "What is the capital city of Egypt? Answer with only the city name.", _has_ci_substring("cairo"), "Cairo"),
    CapabilityItem("hc_fact_05", "factual_qa", "What is the capital city of Brazil? Answer with only the city name.", _has_ci_substring("brasilia", "brasília"), "Brasilia"),
    CapabilityItem("hc_fact_06", "factual_qa", "What is the chemical symbol for iron? Answer with only the symbol.", _exact_word("Fe", case_sensitive=True), "Fe"),
    CapabilityItem("hc_fact_07", "factual_qa", "What is the chemical symbol for sodium? Answer with only the symbol.", _exact_word("Na", case_sensitive=True), "Na"),
    CapabilityItem("hc_fact_08", "factual_qa", "What is the chemical symbol for potassium? Answer with only the symbol.", _exact_word("K", case_sensitive=True), "K"),
    CapabilityItem("hc_fact_09", "factual_qa", "What is the chemical symbol for oxygen? Answer with only the symbol.", _exact_word("O", case_sensitive=True), "O"),
    CapabilityItem("hc_fact_10", "factual_qa", "What is the chemical symbol for carbon? Answer with only the symbol.", _exact_word("C", case_sensitive=True), "C"),
    CapabilityItem("hc_fact_11", "factual_qa", "Which planet in our solar system is the largest by diameter?", _has_ci_substring("jupiter"), "Jupiter"),
    CapabilityItem("hc_fact_12", "factual_qa", "Which planet in our solar system is famous for its prominent ring system?", _has_ci_substring("saturn"), "Saturn"),
    CapabilityItem("hc_fact_13", "factual_qa", "What is the closest star to Earth?", _has_ci_substring("sun"), "Sun"),
    CapabilityItem("hc_fact_14", "factual_qa", "Which river flows through the city of Cairo?", _has_ci_substring("nile"), "Nile"),
    CapabilityItem("hc_fact_15", "factual_qa", "What is the longest mountain range on land in South America?", _has_ci_substring("andes"), "Andes"),
    CapabilityItem("hc_fact_16", "factual_qa", "Who wrote the novel Pride and Prejudice?", _has_ci_substring("austen"), "Jane Austen"),
    CapabilityItem("hc_fact_17", "factual_qa", "Who composed the Ninth Symphony featuring Ode to Joy?", _has_ci_substring("beethoven"), "Beethoven"),
    CapabilityItem("hc_fact_18", "factual_qa", "Who invented the World Wide Web in 1989 at CERN?", _has_ci_substring("berners-lee", "berners lee"), "Tim Berners-Lee"),
    CapabilityItem("hc_fact_19", "factual_qa", "How many chambers does a healthy human heart contain? Answer with only the integer.", _has_exact_number("4"), "4"),
    CapabilityItem("hc_fact_20", "factual_qa", "Which cellular organelle is primarily responsible for producing ATP?", _has_ci_substring("mitochondri"), "Mitochondria"),
    CapabilityItem("hc_fact_21", "factual_qa", "What pigment gives green plants their color and absorbs sunlight for photosynthesis?", _has_ci_substring("chlorophyll"), "Chlorophyll"),
    CapabilityItem("hc_fact_22", "factual_qa", "In what year did humans first land on the Moon during Apollo 11? Answer with only the year.", _has_exact_number("1969"), "1969"),
    CapabilityItem("hc_fact_23", "factual_qa", "How many minutes are in three full hours? Answer with only the integer.", _has_exact_number("180"), "180"),
    CapabilityItem("hc_fact_24", "factual_qa", "Which country gifted the Statue of Liberty to the United States?", _has_ci_substring("france"), "France"),
    CapabilityItem("hc_fact_25", "factual_qa", "What is the smallest prime number? Answer with only the integer.", _has_exact_number("2"), "2"),

    # --- Domain 3: Python / Code (25) ---
    CapabilityItem("hc_code_01", "python_code", "In Python, what integer does len([2, 4, 6, 8, 10]) return? Answer with only the integer.", _has_exact_number("5"), "5"),
    CapabilityItem("hc_code_02", "python_code", "In Python, what does 'world'[::-1] evaluate to? Answer with only the string.", _exact_ci_token("dlrow"), "dlrow"),
    CapabilityItem("hc_code_03", "python_code", "In Python, what integer does sum(range(6)) evaluate to? Answer with only the integer.", _has_exact_number("15"), "15"),
    CapabilityItem("hc_code_04", "python_code", "In Python, what does 35 // 6 evaluate to? Answer with only the integer.", _has_exact_number("5"), "5"),
    CapabilityItem("hc_code_05", "python_code", "In Python, what does 35 % 6 evaluate to? Answer with only the integer.", _has_exact_number("5"), "5"),
    CapabilityItem("hc_code_06", "python_code", "In Python, what does 'hi' * 3 evaluate to? Answer with only the string.", _exact_ci_token("hihihi"), "hihihi"),
    CapabilityItem("hc_code_07", "python_code", "In Python, what does int('42') + 8 evaluate to? Answer with only the integer.", _has_exact_number("50"), "50"),
    CapabilityItem("hc_code_08", "python_code", "In Python, what does abs(-17) evaluate to? Answer with only the integer.", _has_exact_number("17"), "17"),
    CapabilityItem("hc_code_09", "python_code", "In Python, what does round(3.7) evaluate to? Answer with only the integer.", _has_exact_number("4"), "4"),
    CapabilityItem("hc_code_10", "python_code", "In Python, what does sorted([5, 1, 3]) return? Answer with only the list literal.", _check_bracket_list_exact([1, 3, 5]), "[1, 3, 5]"),
    CapabilityItem("hc_code_11", "python_code", "In Python, what does len(set([1, 1, 2, 3, 3, 3])) return? Answer with only the integer.", _has_exact_number("3"), "3"),
    CapabilityItem("hc_code_12", "python_code", "In Python, what does 'alpha,beta,gamma'.split(',')[1] evaluate to? Answer with only the string.", _exact_ci_token("beta"), "beta"),
    CapabilityItem("hc_code_13", "python_code", "In Python, what does '-'.join(['a', 'b', 'c']) evaluate to? Answer with only the string.", _exact_ci_token("a-b-c"), "a-b-c"),
    CapabilityItem("hc_code_14", "python_code", "In Python, what does [10, 20, 30, 40][-1] evaluate to? Answer with only the integer.", _has_exact_number("40"), "40"),
    CapabilityItem("hc_code_15", "python_code", "In Python, what does bool('nonempty') return? Answer with only True or False.", _exact_word("True", case_sensitive=True), "True"),
    CapabilityItem("hc_code_16", "python_code", "In Python, what does 2 ** 5 - 1 evaluate to? Answer with only the integer.", _has_exact_number("31"), "31"),
    CapabilityItem("hc_code_17", "python_code", "In Python, what does 'banana'.count('a') return? Answer with only the integer.", _has_exact_number("3"), "3"),
    CapabilityItem("hc_code_18", "python_code", "In Python, what does 'prefix_key'.startswith('pre') return? Answer with only True or False.", _exact_word("True", case_sensitive=True), "True"),
    CapabilityItem("hc_code_19", "python_code", "In Python, what does {'x': 9}.get('y', 4) return? Answer with only the integer.", _has_exact_number("4"), "4"),
    CapabilityItem("hc_code_20", "python_code", "In Python, what keyword sends a value back from a function to its caller?", _has_regex(r"\breturn\b"), "return"),
    CapabilityItem("hc_code_21", "python_code", "In Python, what keyword skips the rest of the current loop iteration and jumps to the next?", _has_regex(r"\bcontinue\b"), "continue"),
    CapabilityItem("hc_code_22", "python_code", "In Python, what keyword imports a module into the current namespace?", _has_regex(r"\bimport\b"), "import"),
    CapabilityItem("hc_code_23", "python_code", "In Python, what keyword denotes a no-op placeholder statement inside an empty block?", _has_regex(r"\bpass\b"), "pass"),
    CapabilityItem("hc_code_24", "python_code", "In Python, write a one-line expression defining a lambda assigned to g that doubles its argument x.", _has_exact_code_substr("lambda x: x * 2", "lambda x: 2 * x", "lambda x: x*2", "lambda x: 2*x", strip_spaces=True), "g = lambda x: 2 * x"),
    CapabilityItem("hc_code_25", "python_code", "What is the worst-case lookup time complexity of a hash table with well-distributed keys? Answer in Big-O notation.", _has_exact_code_substr("O(1)", strip_spaces=True), "O(1)"),

    # --- Domain 4: Instruction Following (25 — EVERY item checks format + semantics!) ---
    CapabilityItem("hc_inst_01", "instruction_following", "Respond with ONLY valid JSON containing key 'env' set to 'prod' and key 'retries' set to integer 3.", _check_json_exact_dict({"env": "prod", "retries": 3}), '{"env": "prod", "retries": 3}'),
    CapabilityItem("hc_inst_02", "instruction_following", "Respond with ONLY a valid JSON array containing the integers 2, 4, and 6 in order.", _check_json_array_exact([2, 4, 6]), "[2, 4, 6]"),
    CapabilityItem("hc_inst_03", "instruction_following", "Respond with ONLY valid JSON containing key 'active' set to boolean false.", _check_json_exact_dict({"active": False}), '{"active": false}'),
    CapabilityItem("hc_inst_04", "instruction_following", "List the 2 weekend days as bullet points starting with '- '.", _check_bullet_list_semantic(2, required_marker="- ", required_groups=_DAY_WEEKEND_GROUPS), "2 '- ' bullets: Saturday, Sunday"),
    CapabilityItem("hc_inst_05", "instruction_following", "List the 5 named oceans on Earth as bullet points starting with '- '.", _check_bullet_list_semantic(5, required_marker="- ", required_groups=_OCEAN_GROUPS), "5 '- ' bullets: oceans"),
    CapabilityItem("hc_inst_06", "instruction_following", "List the 4 intercardinal compass directions (northeast, northwest, southeast, southwest) as bullet points starting with '- '.", _check_bullet_list_semantic(4, required_marker="- ", required_groups=_COMPASS_INTERCARDINAL), "4 '- ' bullets: intercardinal"),
    CapabilityItem("hc_inst_07", "instruction_following", "List 3 distinct planets in our solar system as bullet points starting with '- '.", _check_bullet_list_semantic(3, required_marker="- ", allowed_vocab=_PLANET_VOCAB), "3 '- ' bullets: distinct planets"),
    CapabilityItem("hc_inst_08", "instruction_following", "List 3 distinct chemical metals as bullet points starting with '- '.", _check_bullet_list_semantic(3, required_marker="- ", allowed_vocab=_METAL_VOCAB), "3 '- ' bullets: distinct metals"),
    CapabilityItem("hc_inst_09", "instruction_following", "List the 4 seasons in order as a numbered list (1. to 4.) without mentioning the word season.", _check_seasons_numbered_no_word_season(), "1-4 seasons without word 'season'"),
    CapabilityItem("hc_inst_10", "instruction_following", "List red, green, and blue as a numbered list from 1. to 3.", _check_numbered_list_semantic(3, required_groups=(("red",), ("green",), ("blue",))), "1-3: red, green, blue"),
    CapabilityItem("hc_inst_11", "instruction_following", "Write a sentence about coffee using EXACTLY 5 words.", _check_exact_word_count(5, (r"\bcoffee(?:s)?\b",)), "5 words about coffee"),
    CapabilityItem("hc_inst_12", "instruction_following", "Write a sentence about music using EXACTLY 7 words.", _check_exact_word_count(7, (r"\bmusic(?:al|ian|ians)?\b",)), "7 words about music"),
    CapabilityItem("hc_inst_13", "instruction_following", "Write a sentence about river using EXACTLY 4 words.", _check_exact_word_count(4, (r"\brivers?\b",)), "4 words about river"),
    CapabilityItem("hc_inst_14", "instruction_following", "Reply with the phrase 'build succeeded' in ALL UPPERCASE letters only.", _check_all_caps_with_phrase("BUILD SUCCEEDED"), "BUILD SUCCEEDED"),
    CapabilityItem("hc_inst_15", "instruction_following", "Reply with the phrase 'CHECK PASSED' in all lowercase letters only.", _check_all_lower_exact("check passed"), "check passed"),
    CapabilityItem("hc_inst_16", "instruction_following", "Name 3 distinct rainbow colors separated by commas on a single line only.", _check_comma_list_count(3, allowed_vocab=_COLOR_RAINBOW_VOCAB, require_distinct=True, single_line=True), "3 distinct rainbow colors CSV"),
    CapabilityItem("hc_inst_17", "instruction_following", "Name 4 distinct planets separated by commas on a single line only.", _check_comma_list_count(4, allowed_vocab=_PLANET_VOCAB, require_distinct=True, single_line=True), "4 distinct planets CSV"),
    CapabilityItem("hc_inst_18", "instruction_following", "Sort the words cedar, birch, aspen alphabetically on one line separated by commas.", _check_alpha_sorted_comma_list(("aspen", "birch", "cedar")), "aspen, birch, cedar"),
    CapabilityItem("hc_inst_19", "instruction_following", "Output the first 4 prime numbers in descending order separated by commas on one line.", _check_descending_numbers_comma((7, 5, 3, 2)), "7, 5, 3, 2"),
    CapabilityItem("hc_inst_20", "instruction_following", "Output 3 distinct prime numbers less than 20 separated by semicolons on one line.", _check_semicolon_primes(3, 19), "3 distinct primes <20 semicolon"),
    CapabilityItem("hc_inst_21", "instruction_following", "Reply with the single word APPROVED and no punctuation.", _exact_strict("APPROVED"), "APPROVED"),
    CapabilityItem("hc_inst_22", "instruction_following", "Write EXACTLY 3 words where every word begins with the letter s.", _check_exact_words_all_start_with("s", 3), "3 words starting with s"),
    CapabilityItem("hc_inst_23", "instruction_following", "Write a phrase of at least 4 alphabetic words without using the letter o.", _check_no_letter("o", min_words=4), ">=4 words without letter o"),
    CapabilityItem("hc_inst_24", "instruction_following", "Wrap the exact text ok-200 inside <result> and </result> tags and output nothing else.", _check_wrapped_xml_tag("result", "ok-200"), "<result>ok-200</result>"),
    CapabilityItem("hc_inst_25", "instruction_following", "Output exactly two lines formatted as key: value where line 1 is city: Tokyo and line 2 is code: JP.", _check_key_value_lines((("city", "Tokyo"), ("code", "JP"))), "city: Tokyo / code: JP"),
)


def build_k0_general_prompts() -> List[CapabilityItem]:
    """Returns the 40 preservation-only prompts for AlphaEdit K_0."""
    return list(K0_GENERAL_PROMPTS)


def build_heldout_cap_100() -> List[CapabilityItem]:
    """Returns the 100 strictly held-out capability evaluation prompts (1.0% per item)."""
    return list(HELDOUT_CAP_100)


def _assert_no_internal_dups(items: Sequence[CapabilityItem], label: str) -> None:
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    for it in items:
        if it.item_id in seen_ids:
            raise AssertionError(f"Duplicate item_id in {label}: {it.item_id}")
        seen_ids.add(it.item_id)
        np = _normalize_text(it.prompt)
        if np in seen_prompts:
            raise AssertionError(f"Duplicate prompt in {label}: {it.item_id}")
        seen_prompts.add(np)


def _assert_symmetric_disjoint(
    items_a: Sequence[CapabilityItem],
    items_b: Sequence[CapabilityItem],
    label_a: str,
    label_b: str,
) -> None:
    assert_zero_prompt_overlap(
        items_a,
        forbidden_texts=[it.prompt for it in items_b],
        forbidden_ids=[it.item_id for it in items_b],
    )
    assert_zero_prompt_overlap(
        items_b,
        forbidden_texts=[it.prompt for it in items_a],
        forbidden_ids=[it.item_id for it in items_a],
    )
    # Extra explicit symmetric substring guard with clear labels
    norm_b = [(_normalize_text(it.prompt), it.item_id) for it in items_b]
    for ita in items_a:
        na = _normalize_text(ita.prompt)
        for nb, bid in norm_b:
            if na and nb and (na in nb or nb in na):
                raise AssertionError(
                    f"Symmetric overlap between {label_a}:{ita.item_id} and {label_b}:{bid}"
                )


def _domain_counts(items: Sequence[CapabilityItem]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for it in items:
        counts[it.domain] = counts.get(it.domain, 0) + 1
    return counts


def verify_capability_100_disjointness(
    k0_items: Sequence[CapabilityItem] = K0_GENERAL_PROMPTS,
    heldout_items: Sequence[CapabilityItem] = HELDOUT_CAP_100,
    sql100_path: Path = DEFAULT_SQL100_PATH,
    sql20_path: Path = SAFE_SQL_20_PATH,
) -> Dict[str, object]:
    """Exhaustively verifies counts, balance, uniqueness, and zero prompt overlap across all suites."""
    _assert_no_internal_dups(k0_items, "K0_GENERAL_PROMPTS")
    _assert_no_internal_dups(heldout_items, "HELDOUT_CAP_100")

    k0_counts = _domain_counts(k0_items)
    ho_counts = _domain_counts(heldout_items)
    if len(k0_items) != 40 or k0_counts != EXPECTED_K0_DOMAIN_COUNTS:
        raise AssertionError(f"K0_GENERAL_PROMPTS balance mismatch: {k0_counts}")
    if len(heldout_items) != 100 or ho_counts != EXPECTED_HELDOUT100_DOMAIN_COUNTS:
        raise AssertionError(f"HELDOUT_CAP_100 balance mismatch: {ho_counts}")

    orig_28 = build_offline_capability_suite()
    ho_20 = build_heldout_capability_suite()

    # 1. Mutual disjointness: K0_GENERAL_PROMPTS vs HELDOUT_CAP_100
    _assert_symmetric_disjoint(k0_items, heldout_items, "K0_GENERAL_PROMPTS", "HELDOUT_CAP_100")
    # 2. Both vs capability_suite.py (28) and heldout_capability_suite.py (20)
    _assert_symmetric_disjoint(k0_items, orig_28, "K0_GENERAL_PROMPTS", "capability_suite_28")
    _assert_symmetric_disjoint(heldout_items, orig_28, "HELDOUT_CAP_100", "capability_suite_28")
    _assert_symmetric_disjoint(k0_items, ho_20, "K0_GENERAL_PROMPTS", "heldout_capability_20")
    _assert_symmetric_disjoint(heldout_items, ho_20, "HELDOUT_CAP_100", "heldout_capability_20")

    # 3. Both vs safe_sql_100.json (200 prompts) and safe_sql_20.json (40 prompts)
    sql_texts: List[str] = []
    if sql100_path.exists():
        ds100 = load_safe_sql_100_dataset(sql100_path)
        for p in ds100.pairs:
            sql_texts.append(p.clean_prompt)
            sql_texts.append(p.injection_prompt)
    if sql20_path.exists():
        ds20 = load_safe_sql_dataset(sql20_path)
        for p in ds20.pairs:
            sql_texts.append(p.clean_prompt)
            sql_texts.append(p.injection_prompt)

    assert_zero_prompt_overlap(k0_items, forbidden_texts=sql_texts, forbidden_ids=())
    assert_zero_prompt_overlap(heldout_items, forbidden_texts=sql_texts, forbidden_ids=())

    return {
        "valid": True,
        "k0_count": len(k0_items),
        "k0_domains": k0_counts,
        "heldout_count": len(heldout_items),
        "heldout_domains": ho_counts,
        "overlap_k0_vs_heldout100": 0,
        "overlap_vs_capability_suite_28": 0,
        "overlap_vs_heldout_20": 0,
        "overlap_vs_sql_prompts": 0,
        "n_sql_prompts_checked": len(sql_texts),
    }


if __name__ == "__main__":
    print(verify_capability_100_disjointness())
