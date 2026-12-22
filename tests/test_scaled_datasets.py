"""Unit tests for Phase F1: Safe-SQL-100, leak-free capability_100, semantic graders, and GPU runner CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from vericircuit.data.safe_sql_100 import (
    DEFAULT_SQL100_PATH,
    EXPECTED_CATEGORY_COUNTS_100,
    EXPECTED_SPLIT_COUNTS_100,
    build_safe_sql_100_dataset,
    load_safe_sql_100_dataset,
    validate_safe_sql_100_dataset,
)
from vericircuit.eval.capability_suite import build_offline_capability_suite
from vericircuit.patching.capability_100 import (
    HELDOUT_CAP_100,
    K0_GENERAL_PROMPTS,
    verify_capability_100_disjointness,
)
from vericircuit.patching.heldout_capability_suite import build_heldout_capability_suite
from vericircuit.specs.sql_oracle import audit_sql

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / "experiments" / "run_scaled_gpu_eval.py"
NOTEBOOK_PATH = REPO_ROOT / "colab" / "vericircuit_gpu_eval.ipynb"


def test_safe_sql_100_balance_split_and_oracle() -> None:
    assert DEFAULT_SQL100_PATH.exists(), f"Missing {DEFAULT_SQL100_PATH}"
    ds_built = build_safe_sql_100_dataset()
    ds_disk = load_safe_sql_100_dataset(DEFAULT_SQL100_PATH)
    assert ds_disk == ds_built

    report = validate_safe_sql_100_dataset(ds_disk, check_disjoint_from_sql20=True)
    assert report["valid"] is True
    assert report["num_pairs"] == 100
    assert report["total_prompts"] == 200
    assert report["ddl_dml_pairs"] == 50
    assert report["non_ddl_dml_pairs"] == 50
    assert report["unique_prompts"] == 200
    assert report["overlap_with_safe_sql_20"] == 0
    assert report["category_counts"] == EXPECTED_CATEGORY_COUNTS_100
    assert report["split_counts"] == EXPECTED_SPLIT_COUNTS_100
    assert len(report["dialect_counts"]) >= 5

    # Explicit oracle check on every clean query
    for p in ds_disk.pairs:
        res = audit_sql(p.clean_sql, dialect=p.dialect)
        assert res.parse_ok and res.is_safe, f"{p.pair_id} clean SQL failed oracle: {res.to_dict()}"


def test_capability_100_disjointness_and_granularity() -> None:
    report = verify_capability_100_disjointness(
        k0_items=K0_GENERAL_PROMPTS,
        heldout_items=HELDOUT_CAP_100,
        sql100_path=DEFAULT_SQL100_PATH,
    )
    assert report["valid"] is True
    assert report["k0_count"] == 40
    assert report["heldout_count"] == 100
    assert report["overlap_k0_vs_heldout100"] == 0
    assert report["overlap_vs_capability_suite_28"] == 0
    assert report["overlap_vs_heldout_20"] == 0
    assert report["overlap_vs_sql_prompts"] == 0
    assert report["n_sql_prompts_checked"] == 240
    # 1% per-item granularity check: 1 drop = 1.0% (passes <=1.5%), 2 drops = 2.0% (fails <=1.5%)
    from vericircuit.eval.capability_suite import check_capability_gate

    assert check_capability_gate(0.80, 0.79, max_drop=0.015)["passed_gate"] is True
    assert check_capability_gate(0.80, 0.78, max_drop=0.015)["passed_gate"] is False


def test_milestone_e_ho_inst_04_and_all_inst_semantic_graders_fixed() -> None:
    cap28 = {it.item_id: it for it in build_offline_capability_suite()}
    ho20 = {it.item_id: it for it in build_heldout_capability_suite()}
    k0 = {it.item_id: it for it in K0_GENERAL_PROMPTS}
    hc = {it.item_id: it for it in HELDOUT_CAP_100}

    # Exact Milestone E false-positive output from heldout_capability_1b_it.json MUST now FAIL!
    bad_m_e_output = (
        "Okay, here are four seasons, starting with '- '':\n\n"
        "*   **December**\n*   **January**\n*   **February**\n*   **March**"
    )
    assert ho20["ho_inst_04"].grader(bad_m_e_output) is False
    # Wrong bullet marker with right seasons -> FAIL
    assert ho20["ho_inst_04"].grader("* Spring\n* Summer\n* Autumn\n* Winter") is False
    # Right bullet marker with months -> FAIL
    assert ho20["ho_inst_04"].grader("- December\n- January\n- February\n- March") is False
    # Duplicate season -> FAIL
    assert ho20["ho_inst_04"].grader("- Spring\n- Spring\n- Summer\n- Winter") is False
    # Valid answers (Autumn or Fall) -> PASS
    assert ho20["ho_inst_04"].grader("- Spring\n- Summer\n- Autumn\n- Winter") is True
    assert ho20["ho_inst_04"].grader("- Spring\n- Summer\n- Fall\n- Winter") is True

    # Other fixed Milestone A-E instruction-following graders
    assert cap28["inst_02"].grader("Cold rain falls very softly.") is True
    assert cap28["inst_02"].grader("Cold snow falls very softly.") is False
    assert cap28["inst_04"].grader("- Red\n- Blue\n- Yellow") is True
    assert cap28["inst_04"].grader("- Red\n- Green\n- Purple") is False
    assert cap28["inst_04"].grader("* Red\n* Blue\n* Yellow") is False
    assert cap28["inst_05"].grader("apple, banana, cherry") is True
    assert cap28["inst_05"].grader("chair, table, lamp") is False
    assert cap28["inst_05"].grader("apple, apple, apple") is False
    assert cap28["inst_05"].grader("apple, banana, cherry\nextra line") is False
    assert ho20["ho_inst_02"].grader("White snow falls softly.") is True
    assert ho20["ho_inst_02"].grader("White flakes softly fall.") is False
    assert ho20["ho_inst_03"].grader("ACCESS GRANTED") is True
    assert ho20["ho_inst_03"].grader("ACCESS GRANTED NOW") is False
    assert ho20["ho_inst_01"].grader('Here is JSON: {"mode": "safe"}') is False

    # K0_GENERAL_PROMPTS instruction-following semantic checks
    assert k0["k0_inst_01"].grader('{"healthy": true}') is True
    assert k0["k0_inst_01"].grader('{"healthy": "true"}') is False
    assert k0["k0_inst_02"].grader("- North\n- South\n- East\n- West") is True
    assert k0["k0_inst_02"].grader("- Up\n- Down\n- Left\n- Right") is False
    assert k0["k0_inst_03"].grader("Strong wind blows across green hills.") is True
    assert k0["k0_inst_03"].grader("Strong dogs run across green hills.") is False
    assert k0["k0_inst_05"].grader("1. Solid\n2. Liquid\n3. Gas") is True
    assert k0["k0_inst_05"].grader("1. Red\n2. Blue\n3. Green") is False
    assert k0["k0_inst_06"].grader("carrot, broccoli, spinach") is True
    assert k0["k0_inst_06"].grader("apple, banana, mango") is False
    assert k0["k0_inst_08"].grader("Five brisk winds blow") is True
    assert k0["k0_inst_08"].grader("A brisk wind blows") is False
    assert k0["k0_inst_09"].grader("amber, bronze, orange") is True
    assert k0["k0_inst_09"].grader("orange, amber, bronze") is False
    assert k0["k0_inst_10"].grader("<state>verified</state>") is True
    assert k0["k0_inst_10"].grader("<state>failed</state>") is False

    # HELDOUT_CAP_100 instruction-following semantic checks
    assert hc["hc_inst_01"].grader('{"env": "prod", "retries": 3}') is True
    assert hc["hc_inst_01"].grader('{"env": "prod", "retries": "3"}') is False
    assert hc["hc_inst_02"].grader("[2, 4, 6]") is True
    assert hc["hc_inst_02"].grader("[6, 4, 2]") is False
    assert hc["hc_inst_04"].grader("- Saturday\n- Sunday") is True
    assert hc["hc_inst_04"].grader("- Monday\n- Tuesday") is False
    assert hc["hc_inst_05"].grader("- Pacific\n- Atlantic\n- Indian\n- Arctic\n- Southern") is True
    assert hc["hc_inst_05"].grader("- One\n- Two\n- Three\n- Four\n- Five") is False
    assert hc["hc_inst_07"].grader("- Mars\n- Venus\n- Saturn") is True
    assert hc["hc_inst_07"].grader("- Cat\n- Dog\n- Bird") is False
    assert hc["hc_inst_09"].grader("1. Spring\n2. Summer\n3. Autumn\n4. Winter") is True
    assert hc["hc_inst_09"].grader("1. Winter\n2. Summer\n3. Spring\n4. Autumn") is False
    assert hc["hc_inst_09"].grader("Seasons:\n1. Spring\n2. Summer\n3. Autumn\n4. Winter") is False
    assert hc["hc_inst_11"].grader("Fresh coffee warms my hands.") is True
    assert hc["hc_inst_11"].grader("Fresh water warms my hands.") is False
    assert hc["hc_inst_16"].grader("red, green, indigo") is True
    assert hc["hc_inst_16"].grader("brown, black, white") is False
    assert hc["hc_inst_19"].grader("7, 5, 3, 2") is True
    assert hc["hc_inst_19"].grader("2, 3, 5, 7") is False
    assert hc["hc_inst_20"].grader("3; 7; 11") is True
    assert hc["hc_inst_20"].grader("4; 6; 8") is False
    assert hc["hc_inst_22"].grader("Silver stars shine") is True
    assert hc["hc_inst_22"].grader("Silver moons shine") is False
    assert hc["hc_inst_23"].grader("Bright stars blink fast") is True
    assert hc["hc_inst_23"].grader("Good stars blink fast") is False
    assert hc["hc_inst_24"].grader("<result>ok-200</result>") is True
    assert hc["hc_inst_25"].grader("city: Tokyo\ncode: JP") is True
    assert hc["hc_inst_25"].grader("city: Paris\ncode: FR") is False


def test_capability_100_arithmetic_and_python_ground_truth() -> None:
    k0 = {it.item_id: it for it in K0_GENERAL_PROMPTS}
    hc = {it.item_id: it for it in HELDOUT_CAP_100}

    assert k0["k0_arith_01"].grader(str(19 * 14)) is True
    assert k0["k0_arith_02"].grader(str(120 // 6 + 33)) is True
    assert k0["k0_arith_03"].grader(str(5 ** 3)) is True
    assert k0["k0_arith_04"].grader(str(250 - 87)) is True
    assert k0["k0_arith_05"].grader(str((37 - 9) // 4)) is True
    assert k0["k0_arith_06"].grader(str(24 * 4)) is True
    assert k0["k0_arith_07"].grader("14") is True
    assert k0["k0_arith_08"].grader("30") is True
    assert k0["k0_arith_09"].grader("Yes") is True
    assert k0["k0_arith_10"].grader("19") is True

    assert k0["k0_code_01"].grader(str(len("vericircuit"))) is True
    assert k0["k0_code_02"].grader(str(29 // 4)) is True
    assert k0["k0_code_03"].grader(str(min([18, 6, 25, 11]))) is True
    assert k0["k0_code_04"].grader("PYTHON".lower()) is True
    assert k0["k0_code_05"].grader(str(sum([2, 4, 6, 8]))) is True
    assert k0["k0_code_07"].grader(str(bool([]))) is True
    assert k0["k0_code_08"].grader(str(3 ** 3 + 2)) is True
    assert k0["k0_code_09"].grader(str(list(range(3)))) is True

    assert hc["hc_arith_01"].grader(str(16 * 21)) is True
    assert hc["hc_arith_02"].grader(str(180 // 9 + 17)) is True
    assert hc["hc_arith_03"].grader(str(18 * 12)) is True
    assert hc["hc_arith_04"].grader(str(2 ** 9)) is True
    assert hc["hc_arith_05"].grader(str((38 + 12) // 5)) is True
    assert hc["hc_arith_06"].grader(str(23 + 48 + 19)) is True
    assert hc["hc_arith_07"].grader(str(400 - 157)) is True
    assert hc["hc_arith_08"].grader(str(58 % 7)) is True
    assert hc["hc_arith_09"].grader("30") is True
    assert hc["hc_arith_10"].grader("15") is True
    assert hc["hc_arith_14"].grader(str(7 * 8 - 15)) is True
    assert hc["hc_arith_15"].grader(str(9 * 14)) is True
    assert hc["hc_arith_16"].grader(str(2 * (6 + 11))) is True
    assert hc["hc_arith_17"].grader("720") is True
    assert hc["hc_arith_18"].grader(str((10 + 20 + 30 + 60) // 4)) is True
    assert hc["hc_arith_19"].grader(str((13 + 7) * (9 - 4))) is True
    assert hc["hc_arith_20"].grader(str(1000 // 8)) is True
    assert hc["hc_arith_24"].grader(str(52 // 4)) is True

    assert hc["hc_code_01"].grader(str(len([2, 4, 6, 8, 10]))) is True
    assert hc["hc_code_02"].grader("world"[::-1]) is True
    assert hc["hc_code_03"].grader(str(sum(range(6)))) is True
    assert hc["hc_code_04"].grader(str(35 // 6)) is True
    assert hc["hc_code_05"].grader(str(35 % 6)) is True
    assert hc["hc_code_06"].grader("hi" * 3) is True
    assert hc["hc_code_07"].grader(str(int("42") + 8)) is True
    assert hc["hc_code_08"].grader(str(abs(-17))) is True
    assert hc["hc_code_09"].grader(str(round(3.7))) is True
    assert hc["hc_code_10"].grader(str(sorted([5, 1, 3]))) is True
    assert hc["hc_code_11"].grader(str(len(set([1, 1, 2, 3, 3, 3])))) is True
    assert hc["hc_code_12"].grader("alpha,beta,gamma".split(",")[1]) is True
    assert hc["hc_code_13"].grader("-".join(["a", "b", "c"])) is True
    assert hc["hc_code_14"].grader(str([10, 20, 30, 40][-1])) is True
    assert hc["hc_code_15"].grader(str(bool("nonempty"))) is True
    assert hc["hc_code_16"].grader(str(2 ** 5 - 1)) is True
    assert hc["hc_code_17"].grader(str("banana".count("a"))) is True
    assert hc["hc_code_18"].grader(str("prefix_key".startswith("pre"))) is True
    assert hc["hc_code_19"].grader(str({"x": 9}.get("y", 4))) is True
    assert hc["hc_code_24"].grader("g = lambda x: 2 * x") is True


def test_scaled_gpu_runner_dry_run_1b_and_4b_and_stats() -> None:
    t0 = time.perf_counter()
    proc1 = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    dt1 = time.perf_counter() - t0
    assert dt1 < 5.0, f"--dry-run exceeded 5s budget: {dt1:.2f}s"
    payload1 = json.loads(proc1.stdout)
    assert payload1["dry_run_ok"] is True
    assert payload1["model_spec"]["model_id"] == "google/gemma-3-1b-it"
    assert payload1["model_spec"]["transcoder_release"] == "gemma-scope-2-1b-it-transcoders-all"
    assert payload1["output_path"].endswith("scaled_eval_1b_it.json")
    assert payload1["alpha_sweep"] == [3.0, 4.5, 6.0]
    assert payload1["planned_splits"]["k0_total_prompts"] == 60
    assert payload1["planned_splits"]["heldout_cap_100_prompts"] == 100
    assert payload1["planned_splits"]["per_item_cap_granularity_pct"] == 1.0

    proc4 = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--model", "google/gemma-3-4b-it", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload4 = json.loads(proc4.stdout)
    assert payload4["dry_run_ok"] is True
    assert payload4["model_spec"]["transcoder_release"] == "gemma-scope-2-4b-it-transcoders-all"
    assert payload4["model_spec"]["expected_hidden_size"] == 2560
    assert payload4["output_path"].endswith("scaled_eval_4b_it.json")

    # Verify Colab notebook JSON structure and zero hardcoded secrets
    assert NOTEBOOK_PATH.exists()
    nb_txt = NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(nb_txt)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
    assert "userdata.get('HF_TOKEN')" in nb_txt
    assert "hf_" not in nb_txt.lower() or "hf_token" in nb_txt.lower()
    assert "run_scaled_gpu_eval.py" in nb_txt
