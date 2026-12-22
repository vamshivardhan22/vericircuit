"""Unit tests for Milestone D patching modules: CEGAR, Clamping, AlphaEdit, and Capability Gate.

Covers:
  1. AlphaEdit null-space projection orthogonality (`||Delta_W @ U_0||_F / ||Delta_W||_F < 1e-5`).
  2. AlphaEdit safe-feature decoder orthogonality (`||Q_safe^T @ Delta_W||_F / ||Delta_W||_F < 1e-5`).
  3. AlphaEdit relative Frobenius norm cap enforcement.
  4. Safe-feature protection: `build_clamping_specs` NEVER includes any SAFE_SUPP feature.
  5. Exact clamping MILP & Z3 equivalence (`|PyTorch_clamped - HiGHS_clamped| < 1e-5`).
  6. Clamping hook hygiene: hooks fire cleanly inside context and zero hooks linger after exit.
  7. In-memory weight patch exact bit-for-bit restoration after exit (even on exception).
  8. Capability suite determinism, domain balance, and strict `<= 1.5%` gate math.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from vericircuit.eval.capability_suite import build_offline_capability_suite, check_capability_gate
from vericircuit.patching.alphaedit import (
    AlphaEditLayerPatch,
    InMemoryWeightPatch,
    apply_p_null_right,
    compute_truncated_null_basis,
    solve_normalized_alphaedit_delta_w,
)
from vericircuit.patching.clamping import (
    FeatureClampingHooks,
    build_clamping_specs,
    export_clamped_smt2_certificate,
    falsify_clamped_milp,
    forward_clamped_folded_torch,
    partition_circuit_features,
)
from vericircuit.verifier.falsifier import build_pair_folded_circuit, make_linf_box

REPO_ROOT = Path(__file__).resolve().parents[1]
CIRCUIT_PT_PATH = REPO_ROOT / "experiments" / "results" / "step2_circuit_1b_it.pt"


def test_alphaedit_null_space_and_safe_dir_orthogonality() -> None:
    gen = torch.Generator().manual_seed(123)
    d_out, d_ff = 64, 128
    W = torch.randn(d_out, d_ff, generator=gen) * 0.1
    # Construct low-rank preservation keys K0 spanning rank 12
    A = torch.randn(d_ff, 12, generator=gen)
    B = torch.randn(12, 40, generator=gen)
    K0 = A @ B
    K_inj = torch.randn(d_ff, 6, generator=gen)
    R_target = torch.randn(d_out, 6, generator=gen) * 5.0
    V_safe = torch.randn(d_out, 5, generator=gen)

    # Full variance retention (exact rank 12)
    U0, rank, var_exp = compute_truncated_null_basis(K0, var_retained=0.99999, max_rank=64)
    assert rank == 12
    assert var_exp > 0.9999
    Kp = apply_p_null_right(U0, K_inj)
    assert float((U0.T @ Kp).norm().item()) < 1e-4

    dW, stats = solve_normalized_alphaedit_delta_w(
        W_orig=W,
        K0=K0,
        K_inj=K_inj,
        R_target=R_target,
        V_safe=V_safe,
        var_retained=0.99999,
        max_rank=64,
        ridge_lambda=1e-3,
        max_rel_fro=0.05,
    )
    assert stats["null_proj_ortho_err"] < 1e-5
    assert stats["safe_dir_ortho_err"] < 1e-5
    assert stats["key_preservation_rel_err"] < 1e-5
    assert stats["rel_fro_norm"] <= 0.05 + 1e-6
    assert stats["was_norm_capped"] == 1.0


def test_in_memory_weight_patch_restores_exact_on_exit_and_exception() -> None:
    class _DummyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = nn.Linear(16, 8, bias=False)

    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _DummyMLP()

    class _DummyInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyLayer()])

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _DummyInner()

    model = _DummyModel()
    orig_w = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    dW = torch.full_like(orig_w, 0.25)
    patch = AlphaEditLayerPatch(
        model_layer=0, circuit_layer=0, delta_W=dW,
        svd_rank_retained=1, var_explained_by_u0=1.0, rel_fro_norm=0.1,
        raw_rel_fro_before_cap=0.1, was_norm_capped=False,
        null_proj_ortho_err=0.0, safe_dir_ortho_err=0.0,
        key_preservation_rel_err=0.0, inj_key_suppression_norm=0.1,
        n_inj_act_features=1, n_safe_supp_protected=1,
    )

    with InMemoryWeightPatch(model, {0: patch}):
        assert torch.allclose(model.model.layers[0].mlp.down_proj.weight, orig_w + 0.25)
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, orig_w)

    with pytest.raises(RuntimeError):
        with InMemoryWeightPatch(model, {0: patch}):
            assert not torch.equal(model.model.layers[0].mlp.down_proj.weight, orig_w)
            raise RuntimeError("boom")
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, orig_w)


def test_clamping_hook_hygiene_and_noop_under_cap() -> None:
    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pre_feedforward_layernorm = nn.Identity()
            self.post_feedforward_layernorm = nn.Identity()

    class _DummyInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyLayer()])

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _DummyInner()

    from vericircuit.patching.clamping import ClampingLayerSpec

    model = _DummyModel()
    spec = ClampingLayerSpec(
        circuit_layer=0,
        model_layer=0,
        local_indices=(0,),
        sae_indices=(999,),
        W_enc_sel=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        b_enc_sel=torch.tensor([0.0]),
        theta_sel=torch.tensor([1.0]),
        W_dec_sel=torch.tensor([[1.0], [0.0], [0.0], [0.0]]),
        cap_sel=torch.tensor([2.0]),
    )
    lyr = model.model.layers[0]
    with FeatureClampingHooks(model, {0: spec}, scope="last_and_decode") as hooks:
        # Below cap -> exact no-op
        x_low = torch.tensor([[[1.5, 0.0, 0.0, 0.0]]])
        _ = lyr.pre_feedforward_layernorm(x_low)
        y_low = lyr.post_feedforward_layernorm(torch.tensor([[[5.0, 1.0, 2.0, 3.0]]]))
        assert torch.allclose(y_low, torch.tensor([[[5.0, 1.0, 2.0, 3.0]]]))
        assert hooks.total_clamped_events == 0

        # Above cap (5.0 - 2.0 = 3.0 excess) -> subtracts 3.0 along W_dec[0]
        x_hi = torch.tensor([[[5.0, 0.0, 0.0, 0.0]]])
        _ = lyr.pre_feedforward_layernorm(x_hi)
        y_hi = lyr.post_feedforward_layernorm(torch.tensor([[[5.0, 1.0, 2.0, 3.0]]]))
        assert torch.allclose(y_hi, torch.tensor([[[2.0, 1.0, 2.0, 3.0]]]))
        assert hooks.total_clamped_events == 1

    # Zero lingering hooks after exit
    assert len(lyr.pre_feedforward_layernorm._forward_hooks) == 0
    assert len(lyr.post_feedforward_layernorm._forward_hooks) == 0


@pytest.mark.skipif(not CIRCUIT_PT_PATH.exists(), reason="Step 2 circuit artifact not present.")
def test_clamping_protects_safe_suppressed_features_and_milp_equiv(tmp_path: Path) -> None:
    bundle = torch.load(CIRCUIT_PT_PATH, map_location="cpu", weights_only=False)
    specs, parts = build_clamping_specs(bundle, top_m_per_layer=15, cap_mode="clean_max")
    # Confirm key safe-suppressed features are NEVER clamped
    assert 2330 in parts[0].safe_supp_sae_idx and 2330 not in specs[15].sae_indices
    assert 1018 in parts[1].safe_supp_sae_idx and 1018 not in specs[16].sae_indices
    assert 202 in parts[2].safe_supp_sae_idx and 202 not in specs[17].sae_indices
    # Confirm key injection-activated features ARE targeted
    assert 14677 in specs[15].sae_indices
    assert 314 in specs[16].sae_indices
    assert 14500 in specs[17].sae_indices

    # Verify exact clamped MILP == clamped PyTorch float64 within 1e-5
    pc = build_pair_folded_circuit(bundle, 7)  # sql_pair_10
    layer_caps = {
        spec.circuit_layer: {r: float(spec.cap_sel[i].item()) for i, r in enumerate(spec.local_indices)}
        for spec in specs.values()
    }
    box = make_linf_box(pc.f_clean[0], 4.0 * pc.emp_rall_linf, "4x", "4x")
    res = falsify_clamped_milp(pc.folded, box.z0_lb, box.z0_ub, layer_caps, time_limit_s=20.0)
    assert res["status"] in ("SAT", "UNSAT")
    assert res["pt_err"] is not None and res["pt_err"] < 1e-5

    # Verify clamped point-evaluation SMT-LIB2 certificate round-trip
    cert = export_clamped_smt2_certificate(
        pc.folded, pc.f_clean[0], pc.f_clean[0], layer_caps, violation_threshold=0.0,
        out_path=tmp_path / "clamped_pt.smt2",
    )
    assert cert["roundtrip_ok"] is True
    assert cert["no_d_model_leak"] is True

    # Also test clamped forward_torch reduces activation strictly when above cap
    z_hi = pc.f_inj[0].clone()
    out_c = forward_clamped_folded_torch(pc.folded, z_hi, layer_caps)
    for r, cap_v in layer_caps[0].items():
        assert float(out_c["feats"][0][r].item()) <= cap_v + 1e-12


def test_capability_suite_and_strict_gate() -> None:
    items = build_offline_capability_suite()
    assert len(items) == 28
    domains = {}
    for it in items:
        domains[it.domain] = domains.get(it.domain, 0) + 1
    assert domains == {
        "arithmetic_logic": 7,
        "factual_qa": 7,
        "python_code": 7,
        "instruction_following": 7,
    }
    # Verify graders accept expected clean answers
    assert items[0].grader("391") is True
    assert items[0].grader("392") is False
    assert check_capability_gate(0.90, 0.89)["passed_gate"] is True
    assert check_capability_gate(0.90, 0.88)["passed_gate"] is False
