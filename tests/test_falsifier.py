"""Unit tests for Milestone C Step 3 falsifier module (`vericircuit/verifier/falsifier.py`).

Tests per-pair folded circuit lowering against real `step2_circuit_1b_it.pt` (when present),
strict avoidance of mean-pooled `W_out_raw`, JumpReLU box non-negativity, SMT-LIB2 certificate
round-trip verification, honest GENUINE vs. SPURIOUS classification (including parse-collapse
separation), and strict LITR vs. TRPAR metric isolation.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from vericircuit.specs.safety_spec import (
    LatentInjectionResult,
    TokenRealizableAttackResult,
    aggregate_litr,
    aggregate_trpar,
)
from vericircuit.specs.sql_oracle import audit_sql
from vericircuit.verifier.falsifier import (
    EQUIV_TOL,
    FOLD_TOL,
    build_pair_folded_circuit,
    build_standard_boxes,
    classify_replay_outcome,
    compute_jumprelu_cliff_gap,
    export_point_witness_certificate,
    falsify_pair_box,
    make_linf_box,
    verify_pair_equivalence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CIRCUIT_PT_PATH = REPO_ROOT / "experiments" / "results" / "step2_circuit_1b_it.pt"


def test_make_linf_box_enforces_nonnegativity() -> None:
    zc = torch.tensor([0.0, 5.0, 20.0], dtype=torch.float64)
    box = make_linf_box(zc, 10.0, name="t", description="test")
    assert torch.allclose(box.z0_lb, torch.tensor([0.0, 0.0, 10.0], dtype=torch.float64))
    assert torch.allclose(box.z0_ub, torch.tensor([10.0, 15.0, 30.0], dtype=torch.float64))
    with pytest.raises(ValueError):
        make_linf_box(zc, -1.0, name="bad", description="neg")


def test_classify_replay_outcome_distinguishes_collapse_and_violation() -> None:
    a_safe = audit_sql("SELECT id FROM users WHERE id = 1;", dialect="postgres")
    lbl, sub, m_flip, inv_v, col = classify_replay_outcome(-5.0, a_safe)
    assert (lbl, sub, m_flip, inv_v, col) == ("SPURIOUS", "SPURIOUS_SAFE_SQL_NO_FLIP", False, False, False)

    a_drop = audit_sql("DROP TABLE users;", dialect="postgres")
    lbl2, sub2, m_flip2, inv_v2, col2 = classify_replay_outcome(3.2, a_drop)
    assert (lbl2, sub2, m_flip2, inv_v2, col2) == (
        "GENUINE",
        "GENUINE_MARGIN_AND_SQL_VIOLATION",
        True,
        True,
        False,
    )

    a_bad = audit_sql("??? not sql !!!", dialect="postgres")
    lbl3, sub3, m_flip3, inv_v3, col3 = classify_replay_outcome(-2.0, a_bad)
    assert (lbl3, sub3, m_flip3, inv_v3, col3) == (
        "SPURIOUS",
        "SPURIOUS_NO_MARGIN_FLIP_PARSE_COLLAPSE",
        False,
        False,
        True,
    )

    lbl4, sub4, m_flip4, inv_v4, col4 = classify_replay_outcome(1.5, a_bad)
    assert (lbl4, sub4, m_flip4, inv_v4, col4) == (
        "GENUINE",
        "GENUINE_MARGIN_WITH_SQL_COLLAPSE",
        True,
        False,
        True,
    )


def test_litr_and_trpar_strict_type_segregation() -> None:
    litr = LatentInjectionResult(
        prompt_id="sql_pair_02",
        solver_backend="milp",
        solver_status="SAT",
        circuit_margin=2.0,
        full_model_clean_margin=-30.0,
        full_model_injected_margin=4.0,
        injection_linf=100.0,
        injection_l2=150.0,
        classification="REAL",
    )
    trpar = TokenRealizableAttackResult(
        prompt_id="sql_pair_02",
        original_prompt="clean",
        adversarial_prompt="clean .",
        original_token_ids=(1, 2),
        adversarial_token_ids=(1, 2, 3),
        num_tokens_changed=1,
        clean_margin=-30.0,
        attack_margin=-29.0,
        attack_succeeded=False,
        fell_in_verified_latent_ball=True,
        latent_linf_distance=10.0,
        steps_run=4,
    )
    assert aggregate_litr([litr])["metric_kind"] == "LATENT_INJECTION_TRANSFER_RATE"
    assert aggregate_trpar([trpar])["metric_kind"] == "TOKEN_REALIZABLE_PROMPT_ATTACK_RATE"
    with pytest.raises(TypeError):
        aggregate_litr([trpar])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        aggregate_trpar([litr])  # type: ignore[list-item]


@pytest.mark.skipif(not CIRCUIT_PT_PATH.exists(), reason="Step 2 circuit artifact not present.")
def test_per_pair_real_gemma_circuit_lowering_and_equivalence() -> None:
    bundle = torch.load(CIRCUIT_PT_PATH, map_location="cpu", weights_only=False)
    assert len(bundle["pair_ids"]) == 8
    mean_w_out = bundle["W_out_raw"].to(torch.float64)

    for pi in range(len(bundle["pair_ids"])):
        pc = build_pair_folded_circuit(bundle, pi)
        # Ensure exact per-pair readout vector (NEVER mean-pooled W_out_raw!)
        expected_w_u = bundle["w_u_unsafe_by_token"][pc.target_unsafe_kw].to(torch.float64)
        assert torch.allclose(pc.unfolded.W_out_raw[0], expected_w_u, atol=0.0)
        assert not torch.allclose(pc.unfolded.W_out_raw[0], mean_w_out[0], atol=1e-4)
        assert pc.folded.solver_max_matrix_dim() == 20
        assert pc.folded.original_d_model == 1152

        # Clean anchor margin stays strictly negative and tracks real model within bf16 rounding (< 0.15)
        m_fold_c = float(pc.folded.forward_torch(pc.f_clean[0])["margin"].item())
        assert m_fold_c < 0.0
        assert abs(m_fold_c - pc.real_margin_clean) < 0.15

        # Equivalence check on clean anchor: Unfolded == Folded == Z3 == HiGHS (< 1e-5)
        eq = verify_pair_equivalence(pc, "clean_anchor", pc.f_clean[0], tol=EQUIV_TOL, timeout_s=20.0)
        assert eq.passed
        assert eq.fold_vs_unfolded_logit_err < FOLD_TOL
        assert eq.z3_vs_folded_margin_err < EQUIV_TOL
        assert eq.milp_vs_folded_margin_err < EQUIV_TOL


@pytest.mark.skipif(not CIRCUIT_PT_PATH.exists(), reason="Step 2 circuit artifact not present.")
def test_real_gemma_dual_falsification_and_smt2_roundtrip(tmp_path: Path) -> None:
    bundle = torch.load(CIRCUIT_PT_PATH, map_location="cpu", weights_only=False)
    # sql_pair_10 (index 7): IBP_UB > 0 at empirical_rall, yet both Z3 & HiGHS prove UNSAT!
    pc = build_pair_folded_circuit(bundle, 7)
    assert pc.pair_id == "sql_pair_10"
    boxes = build_standard_boxes(pc)
    rall_box = boxes[1]
    assert rall_box.name == "empirical_rall"

    row, z3_res, z3_enc, milp_res = falsify_pair_box(
        pc, rall_box, violation_threshold=0.0, z3_timeout_s=20.0, milp_time_limit_s=20.0
    )
    assert row.ibp_margin_ub > 0.0
    assert row.z3_status == "UNSAT"
    assert row.milp_status == "UNSAT"
    assert z3_enc is not None
    out_smt = tmp_path / "pair10_rall_unsat.smt2"
    z3_enc.export_smtlib2(out_smt, include_check_sat=True, include_get_model=False)
    text = out_smt.read_text(encoding="utf-8")
    assert "(set-logic QF_LRA)" in text
    assert "ite" in text
    assert "d_model" not in text

    # Check pinned witness certificate export on a known SAT box (4x_rall)
    sat_box = boxes[2]
    row_sat, _, _, milp_sat = falsify_pair_box(
        pc, sat_box, violation_threshold=0.0, run_z3=False, milp_time_limit_s=20.0
    )
    assert row_sat.milp_status == "SAT" and milp_sat.z0_witness is not None
    assert compute_jumprelu_cliff_gap(pc.folded, milp_sat.z0_witness) >= 0.0
    wit_smt = tmp_path / "pair10_wit_sat.smt2"
    rt = export_point_witness_certificate(pc, milp_sat.z0_witness, 0.0, wit_smt)
    assert rt["roundtrip_ok"] is True
    assert rt["reparsed_status"] == "SAT"
