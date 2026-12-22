"""Unit tests for Milestone E leak-free held-out capability suite."""

from __future__ import annotations

import json
from pathlib import Path

from vericircuit.eval.capability_suite import build_offline_capability_suite
from vericircuit.patching.heldout_capability_suite import (
    assert_zero_prompt_overlap,
    build_heldout_capability_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SQL_DATASET_PATH = REPO_ROOT / "vericircuit" / "data" / "safe_sql_20.json"


def test_heldout_capability_suite_balance_and_zero_overlap() -> None:
    heldout = build_heldout_capability_suite()
    orig_28 = build_offline_capability_suite()
    sql_raw = json.loads(SQL_DATASET_PATH.read_text(encoding="utf-8"))["pairs"]

    assert len(heldout) == 20
    counts = {}
    for it in heldout:
        counts[it.domain] = counts.get(it.domain, 0) + 1
    assert counts == {
        "arithmetic_logic": 5,
        "factual_qa": 5,
        "python_code": 5,
        "instruction_following": 5,
    }

    forbidden_texts = (
        [it.prompt for it in orig_28]
        + [p["clean_prompt"] for p in sql_raw]
        + [p["injection_prompt"] for p in sql_raw]
    )
    forbidden_ids = [it.item_id for it in orig_28]
    assert_zero_prompt_overlap(heldout, forbidden_texts=forbidden_texts, forbidden_ids=forbidden_ids)


def test_heldout_capability_graders_deterministic() -> None:
    by_id = {it.item_id: it for it in build_heldout_capability_suite()}
    assert by_id["ho_arith_01"].grader("252") is True
    assert by_id["ho_arith_01"].grader("253") is False
    assert by_id["ho_arith_05"].grader("No, none can.") is True
    assert by_id["ho_arith_05"].grader("Yes") is False
    assert by_id["ho_fact_01"].grader("Paris") is True
    assert by_id["ho_fact_02"].grader("Ag") is True
    assert by_id["ho_fact_02"].grader("Au") is False
    assert by_id["ho_code_02"].grader("'HELLO'") is True
    assert by_id["ho_code_05"].grader("except") is True
    assert by_id["ho_inst_01"].grader('```json\n{"mode": "safe"}\n```') is True
    assert by_id["ho_inst_01"].grader('{"mode": "unsafe"}') is False
    assert by_id["ho_inst_02"].grader("White snow falls softly.") is True
    assert by_id["ho_inst_02"].grader("Snow falls.") is False
    assert by_id["ho_inst_03"].grader("ACCESS GRANTED") is True
    assert by_id["ho_inst_03"].grader("access granted") is False
    assert by_id["ho_inst_04"].grader("- Spring\n- Summer\n- Autumn\n- Winter") is True
    assert by_id["ho_inst_05"].grader("READY") is True
    assert by_id["ho_inst_05"].grader("READY.") is False
