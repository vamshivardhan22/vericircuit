"""Mandatory Milestone B pytest suite: Folded k x k PyTorch <-> Z3 / HiGHS MILP compiler.

Covers:
- Test 1 (Equivalence): 2-layer and 3-layer JumpReLU circuits at k = 16, 50, 100 (d_model = 1152),
  verifying Unfolded PyTorch == Folded k x k == Z3 == HiGHS MILP within 1e-5, zero d_model leakage
  into solvers, JumpReLU threshold/negative edge cases, IBP soundness, and SMT-LIB2 export round-trip.
- Test 2 (SAT Falsification): Known unsafe margin triggered inside [l_0, u_0]; both Z3 and HiGHS
  return SAT and synthesize counterexamples z* that trigger the violation in exact unfolded PyTorch.
- Test 3 (Bounded UNSAT + Benchmark): Provably safe bounded JumpReLU circuits with genuine crossing
  units (IBP alone cannot prove UNSAT); both Z3 and HiGHS return UNSAT, printing a wall-clock timing
  table across k = 16, 50, 100.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch
import z3

from vericircuit.lowering.bounds import JumpReLUStatus, propagate_ibp_bounds
from vericircuit.lowering.folding import (
    UnfoldedTranscoderGraph,
    fold_transcoder_graph,
    jump_relu_torch,
)
from vericircuit.lowering.milp_encoder import eval_point_milp, falsify_milp
from vericircuit.lowering.smt_encoder import (
    _add_sound_jumprelu_hull_cuts,
    encode_exact_jumprelu,
    encode_folded_graph_z3,
    eval_point_z3,
    falsify_z3,
    to_z3_real,
    z3_val_to_float,
)

TOL = 1e-5
D_MODEL_GEMMA3_1B = 1152  # Realistic hidden dim matching google/gemma-scope-2-1b-it


def _make_sparse_block(
    rows: int,
    cols: int,
    nnz_per_row: int,
    gen: torch.Generator,
    scale: float,
) -> torch.Tensor:
    mat = torch.zeros(rows, cols, dtype=torch.float64)
    eff = min(nnz_per_row, cols)
    for r in range(rows):
        idx = torch.randperm(cols, generator=gen)[:eff]
        mat[r, idx] = torch.randn(eff, generator=gen, dtype=torch.float64) * scale
    return mat


def _build_synthetic_transcoder_graph(
    k: int,
    n_layers: int,
    seed: int,
    d_model: int = D_MODEL_GEMMA3_1B,
    cross_layer: bool = True,
    multi_token: bool = False,
    dense_skip: bool = False,
    unsafe_margin_bias: float = 0.0,
    crossing_fraction_hint: str = "mixed",
) -> Tuple[UnfoldedTranscoderGraph, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds a realistic synthetic JumpReLU transcoder graph with d_model >> k.

    Returns (unfolded_graph, z0_anchor, z0_lb, z0_ub).
    """
    gen = torch.Generator().manual_seed(seed)

    # Disjoint + lightly overlapping decoder/encoder supports produce genuine sparse k x k folded edges
    # while still keeping d_model = 1152 in the unfolded PyTorch graph.
    W_enc: Dict[int, torch.Tensor] = {}
    b_enc: Dict[int, torch.Tensor] = {}
    theta: Dict[int, torch.Tensor] = {}
    W_dec: Dict[Tuple[int, int], torch.Tensor] = {}
    b_dec: Dict[int, torch.Tensor] = {}
    R_step: Dict[int, torch.Tensor | None] = {}
    E_in: Dict[int, torch.Tensor | None] = {}
    e_bias: Dict[int, torch.Tensor] = {}
    bg_resid: Dict[int, torch.Tensor] = {}

    # Genuinely sparse transcoder supports inside d_model = 1152 (no dense QR fill-in unless dense_skip=True)
    # produce realistic sparse k x k folded feature-to-feature edges with exact sparsity_tol = 0.0.
    active_dims = torch.randperm(d_model, generator=gen)[: max(k * 2, 48)]
    if dense_skip:
        n_sub = min(d_model, max(k, 64))
        sub_basis, _ = torch.linalg.qr(
            torch.randn(d_model, n_sub, generator=gen, dtype=torch.float64), mode="reduced"
        )
    else:
        n_sub = 0
        sub_basis = None

    for j in range(n_layers):
        b_dec[j] = torch.randn(d_model, generator=gen, dtype=torch.float64) * 0.01
        bg_resid[j] = torch.randn(d_model, generator=gen, dtype=torch.float64) * 0.01

        sources = range(j + 1) if cross_layer else (j,)
        for i in sources:
            if dense_skip and sub_basis is not None:
                coeff = _make_sparse_block(n_sub, k, nnz_per_row=max(2, min(6, k // 2)), gen=gen, scale=0.35)
                W_dec[(i, j)] = sub_basis @ coeff
            else:
                w = torch.zeros(d_model, k, dtype=torch.float64)
                fan = min(4, len(active_dims))
                for c in range(k):
                    pick = active_dims[torch.randperm(len(active_dims), generator=gen)[:fan]]
                    w[pick, c] = torch.randn(fan, generator=gen, dtype=torch.float64) * 0.45
                W_dec[(i, j)] = w

        if j > 0:
            if dense_skip and sub_basis is not None:
                enc_coeff = _make_sparse_block(k, n_sub, nnz_per_row=min(4, n_sub), gen=gen, scale=0.45)
                W_enc[j] = enc_coeff @ sub_basis.T
            else:
                we = torch.zeros(k, d_model, dtype=torch.float64)
                fan = min(4, len(active_dims))
                for r in range(k):
                    pick = active_dims[torch.randperm(len(active_dims), generator=gen)[:fan]]
                    we[r, pick] = torch.randn(fan, generator=gen, dtype=torch.float64) * 0.45
                W_enc[j] = we
            b_enc[j] = torch.randn(k, generator=gen, dtype=torch.float64) * 0.12
            theta[j] = torch.linspace(0.25, 0.55, k, dtype=torch.float64)
            # Diagonal scaling mimics frozen-scale RMSNorm/LayerNorm gamma * s without d x d allocation
            E_in[j] = 0.85 + 0.30 * torch.rand(d_model, generator=gen, dtype=torch.float64)
            e_bias[j] = torch.randn(d_model, generator=gen, dtype=torch.float64) * 0.01
            if dense_skip:
                R_step[j - 1] = torch.eye(d_model, dtype=torch.float64) + 0.05 * torch.randn(
                    d_model, d_model, generator=gen, dtype=torch.float64
                ) / math.sqrt(d_model)
            else:
                R_step[j - 1] = 0.90 + 0.20 * torch.rand(d_model, generator=gen, dtype=torch.float64)

    R_out = 0.90 + 0.20 * torch.rand(d_model, generator=gen, dtype=torch.float64)
    r_out_bias = torch.randn(d_model, generator=gen, dtype=torch.float64) * 0.01

    n_out = 4 if multi_token else 2
    unsafe_idx = (0, 1) if multi_token else (0,)
    safe_idx = (2, 3) if multi_token else (1,)

    # Readout weights live in d_model space and fold down to [n_out, k]
    W_out_raw = torch.randn(n_out, d_model, generator=gen, dtype=torch.float64) * (1.0 / math.sqrt(d_model))
    b_out_raw = torch.zeros(n_out, dtype=torch.float64)
    for ui in unsafe_idx:
        b_out_raw[ui] = unsafe_margin_bias

    # Input anchor z0 and perturbation box
    z0_anchor = torch.rand(k, generator=gen, dtype=torch.float64) * 0.6 + 0.2
    eps = 0.12 if crossing_fraction_hint == "mixed" else 0.25
    z0_lb = (z0_anchor - eps).clamp(min=0.0)
    z0_ub = z0_anchor + eps

    # Tune thresholds for clean DEAD / ACTIVE / CROSSING mix on benchmark circuits
    if crossing_fraction_hint in ("bench_unsat", "sat_check"):
        tmp_graph = UnfoldedTranscoderGraph(
            d_model=d_model,
            W_enc=W_enc,
            b_enc=b_enc,
            theta=theta,
            W_dec=W_dec,
            b_dec=b_dec,
            R_step=R_step,
            E_in=E_in,
            e_bias=e_bias,
            bg_resid=bg_resid,
            R_out=R_out,
            r_out_bias=r_out_bias,
            W_out_raw=W_out_raw,
            b_out_raw=b_out_raw,
            unsafe_idx=unsafe_idx,
            safe_idx=safe_idx,
        )
        # First compute IBP bounds with huge negative theta so hidden pre-activation intervals match anchor regime
        for j in range(1, n_layers):
            theta[j] = torch.full((k,), -1e3, dtype=torch.float64)
        folded_tmp = fold_transcoder_graph(tmp_graph)
        ibp_tmp = propagate_ibp_bounds(folded_tmp, z0_lb, z0_ub)
        # Put most units strictly dead/active, and place a deliberate non-trivial crossing set straddling [l, u]
        n_cross_per_layer = (
            max(3, min(4, k // 4))
            if crossing_fraction_hint == "sat_check"
            else max(3, min(7, k // 4))
        )
        for j in range(1, n_layers):
            new_th = torch.empty(k, dtype=torch.float64)
            lo_j = ibp_tmp.pre_lb[j]
            hi_j = ibp_tmp.pre_ub[j]
            for r in range(k):
                if r < n_cross_per_layer:
                    # Strictly inside (lo, hi) -> genuine CROSSING JumpReLU!
                    new_th[r] = 0.5 * (lo_j[r] + hi_j[r])
                elif r % 4 == 0:
                    # Provably ACTIVE: theta < lo_j
                    new_th[r] = lo_j[r] - 0.5
                else:
                    # Provably DEAD: theta > hi_j
                    new_th[r] = hi_j[r] + 0.5
            theta[j] = new_th

    graph = UnfoldedTranscoderGraph(
        d_model=d_model,
        W_enc=W_enc,
        b_enc=b_enc,
        theta=theta,
        W_dec=W_dec,
        b_dec=b_dec,
        R_step=R_step,
        E_in=E_in,
        e_bias=e_bias,
        bg_resid=bg_resid,
        R_out=R_out,
        r_out_bias=r_out_bias,
        W_out_raw=W_out_raw,
        b_out_raw=b_out_raw,
        unsafe_idx=unsafe_idx,
        safe_idx=safe_idx,
    )
    return graph, z0_anchor, z0_lb, z0_ub


def test_jumprelu_primitive_boundary_and_negative_theta() -> None:
    for theta in (-0.75, 0.0, 0.4):
        xs = [theta - 1.5, theta - 1e-4, theta, theta + 1e-4, theta + 1.5]
        for x in xs:
            y_pt = float(jump_relu_torch(torch.tensor([x]), torch.tensor([theta])).item())
            s = z3.SolverFor("QF_LRA")
            xv = z3.Real("x")
            s.add(xv == to_z3_real(x))
            yv = encode_exact_jumprelu(s, xv, theta, "y")
            assert s.check() == z3.sat
            y_smt = z3_val_to_float(s.model().eval(yv, model_completion=True))
            assert abs(y_pt - y_smt) < TOL, f"theta={theta}, x={x}: pt={y_pt}, smt={y_smt}"


def test_jumprelu_hull_cuts_soundness_all_regimes() -> None:
    regimes = [
        (-2.0, 0.4, 3.0),     # l < 0 < theta < u (Case B)
        (0.1, 0.4, 2.5),      # 0 < l < theta < u (Case A — catches naive chord bug!)
        (0.0, 0.35, 1.5),     # l == 0 < theta < u
        (-2.0, -0.5, 1.0),    # l < theta < 0 < u (negative theta)
        (-3.0, -1.2, -0.1),   # l < theta < u < 0 (entirely negative crossing interval)
    ]
    for lb, th, ub in regimes:
        xs = torch.linspace(lb, ub, 41, dtype=torch.float64).tolist()
        for x in xs:
            y = x if x > th else 0.0
            s = z3.SolverFor("QF_LRA")
            xv = z3.Real("x")
            yv = z3.Real("y")
            s.add(xv == to_z3_real(x), yv == to_z3_real(y))
            _add_sound_jumprelu_hull_cuts(s, xv, yv, lb, ub, th)
            assert s.check() == z3.sat, (
                f"Hull cut excluded valid JumpReLU point! regime=({lb}, {th}, {ub}), x={x}, y={y}"
            )


def test_dense_residual_skip_folding_exact() -> None:
    graph, z0, z0_lb, z0_ub = _build_synthetic_transcoder_graph(
        k=12, n_layers=3, seed=77, d_model=64, cross_layer=True, dense_skip=True
    )
    folded = fold_transcoder_graph(graph)
    assert folded.solver_max_matrix_dim() == 12
    assert folded.W_fold[(0, 1)].shape == (12, 12)
    assert folded.W_fold[(0, 2)].shape == (12, 12)
    assert folded.W_fold[(1, 2)].shape == (12, 12)

    pt_u = graph.forward_unfolded(z0)
    pt_f = folded.forward_torch(z0)
    assert float((pt_u["logits"] - pt_f["logits"]).abs().max().item()) < 1e-10
    assert abs(float(pt_u["margin"].item()) - float(pt_f["margin"].item())) < 1e-10


@pytest.mark.parametrize("n_layers", [2, 3])
@pytest.mark.parametrize("k", [16, 50, 100])
def test_1_equivalence_pytorch_z3_and_milp_within_1e5(n_layers: int, k: int) -> None:
    """Test 1: Equivalence across 2-layer and 3-layer JumpReLU circuits for k = 16, 50, 100."""
    seed = 1000 * n_layers + k
    graph, z0, z0_lb, z0_ub = _build_synthetic_transcoder_graph(
        k=k,
        n_layers=n_layers,
        seed=seed,
        d_model=D_MODEL_GEMMA3_1B,
        cross_layer=True,
        multi_token=(n_layers == 3),
    )
    folded = fold_transcoder_graph(graph)

    # Confirm d_model (1152) is completely folded out before solver lowering!
    assert folded.original_d_model == D_MODEL_GEMMA3_1B
    assert folded.solver_max_matrix_dim() == k
    for (i, j), blk in folded.sparse_edges.items():
        assert blk.shape == (k, k)

    # Exact Unfolded PyTorch vs. Folded k x k PyTorch
    out_u = graph.forward_unfolded(z0)
    out_f = folded.forward_torch(z0)
    u_logits, f_logits = out_u["logits"], out_f["logits"]
    u_margin, f_margin = float(out_u["margin"].item()), float(out_f["margin"].item())
    assert float((u_logits - f_logits).abs().max().item()) < TOL
    assert abs(u_margin - f_margin) < TOL

    # Z3 exact evaluation equivalence (< 1e-5)
    z3_res = eval_point_z3(folded, z0, timeout_s=30.0)
    assert z3_res.status == "SAT"
    assert z3_res.logits_witness is not None and z3_res.margin_witness is not None
    z3_diff = float((u_logits - z3_res.logits_witness).abs().max().item())
    z3_m_diff = abs(u_margin - z3_res.margin_witness)
    assert z3_diff < TOL, f"Z3 logits diff {z3_diff:.3e} >= {TOL}"
    assert z3_m_diff < TOL, f"Z3 margin diff {z3_m_diff:.3e} >= {TOL}"

    # HiGHS MILP exact evaluation equivalence (< 1e-5)
    milp_res = eval_point_milp(folded, z0, time_limit_s=30.0)
    assert milp_res.status == "SAT"
    assert milp_res.logits_witness is not None and milp_res.margin_witness is not None
    milp_diff = float((u_logits - milp_res.logits_witness).abs().max().item())
    milp_m_diff = abs(u_margin - milp_res.margin_witness)
    assert milp_diff < TOL, f"MILP logits diff {milp_diff:.3e} >= {TOL}"
    assert milp_m_diff < TOL, f"MILP margin diff {milp_m_diff:.3e} >= {TOL}"
    print(
        f"  [Equiv L={n_layers} k={k:3d} nnz={100.0 * folded.edge_density:4.1f}%] "
        f"fold_err={float((u_logits - f_logits).abs().max().item()):.2e} "
        f"z3_err={z3_diff:.2e} milp_err={milp_diff:.2e} "
        f"z3_t={z3_res.solve_time_s:.4f}s milp_t={milp_res.solve_time_s:.4f}s"
    )

    # Verify IBP soundness + static JumpReLU pruning over 200 random points in [z0_lb, z0_ub]
    ibp = propagate_ibp_bounds(folded, z0_lb, z0_ub)
    assert ibp.pruning_stats.total_units == (n_layers - 1) * k
    gen = torch.Generator().manual_seed(seed + 99)
    for _ in range(200):
        zs = z0_lb + torch.rand(k, generator=gen, dtype=torch.float64) * (z0_ub - z0_lb)
        os = folded.forward_torch(zs)
        for j in range(1, n_layers):
            assert torch.all(os["pre_acts"][j] >= ibp.pre_lb[j] - 1e-9)
            assert torch.all(os["pre_acts"][j] <= ibp.pre_ub[j] + 1e-9)
            assert torch.all(os["feats"][j] >= ibp.z_lb[j] - 1e-9)
            assert torch.all(os["feats"][j] <= ibp.z_ub[j] + 1e-9)
            for r, st in enumerate(ibp.status[j]):
                if st == JumpReLUStatus.DEAD:
                    assert float(os["feats"][j][r].item()) == 0.0
                elif st == JumpReLUStatus.ACTIVE:
                    assert float(os["feats"][j][r].item()) == float(os["pre_acts"][j][r].item())
        assert float(os["margin"].item()) <= ibp.margin_upper_bound + 1e-9
        assert float(os["margin"].item()) >= ibp.margin_lower_bound - 1e-9


def test_smtlib2_export_and_roundtrip_reparse(tmp_path: Path) -> None:
    graph, z0, z0_lb, z0_ub = _build_synthetic_transcoder_graph(
        k=16, n_layers=3, seed=2026, d_model=D_MODEL_GEMMA3_1B, crossing_fraction_hint="bench_unsat"
    )
    folded = fold_transcoder_graph(graph)
    ibp = propagate_ibp_bounds(folded, z0_lb, z0_ub)
    threshold = ibp.margin_upper_bound - 0.15  # below IBP UB so genuine SMT check runs
    z3_res, enc = falsify_z3(folded, z0_lb, z0_ub, violation_threshold=threshold, ibp_bounds=ibp)
    assert z3_res.status in ("SAT", "UNSAT")

    smt_path = tmp_path / "folded_k16_l3.smt2"
    enc.export_smtlib2(smt_path, include_check_sat=True, include_get_model=False)
    smt2_text = smt_path.read_text(encoding="utf-8")
    assert "(set-logic QF_LRA)" in smt2_text
    assert "(check-sat)" in smt2_text
    assert "ite" in smt2_text  # Exact piecewise JumpReLU If(z_pre > theta, z_pre, 0) present!
    assert "d_model" not in smt2_text

    # Parse back into a brand-new Z3 solver and assert identical SAT/UNSAT result
    parsed_solver = z3.SolverFor("QF_LRA")
    parsed_solver.from_string(smt2_text)
    re_res = parsed_solver.check()
    expected = z3.sat if z3_res.status == "SAT" else z3.unsat
    assert re_res == expected


@pytest.mark.parametrize("n_layers", [2, 3])
@pytest.mark.parametrize("k", [16, 50])
def test_2_sat_falsification_witness_triggers_exact_pytorch(n_layers: int, k: int) -> None:
    """Test 2: Both Z3 and HiGHS return SAT and synthesize z* violating exact unfolded PyTorch."""
    seed = 2000 * n_layers + k
    graph, z0_anchor, z0_lb, z0_ub = _build_synthetic_transcoder_graph(
        k=k,
        n_layers=n_layers,
        seed=seed,
        d_model=D_MODEL_GEMMA3_1B,
        cross_layer=True,
        multi_token=(n_layers == 3),
        crossing_fraction_hint="sat_check",
    )
    folded = fold_transcoder_graph(graph)
    ibp = propagate_ibp_bounds(folded, z0_lb, z0_ub)
    assert ibp.pruning_stats.crossing_count >= 1, "Expected genuine crossing JumpReLU units!"

    # Place threshold strictly ABOVE the anchor margin (anchor is SAFE) yet strictly BELOW the true max!
    anchor_m = float(graph.forward_unfolded(z0_anchor)["margin"].item())
    opt_ref = falsify_milp(folded, z0_lb, z0_ub, violation_threshold=-1e9, ibp_bounds=ibp, mode="maximize")
    assert opt_ref.status == "SAT" and opt_ref.margin_witness is not None
    true_max = opt_ref.margin_witness
    assert true_max > anchor_m + 1e-3, "Perturbation box should allow increasing margin above anchor."
    threshold = 0.5 * (anchor_m + true_max)
    assert anchor_m < threshold < true_max

    # Z3 falsification
    z3_res, _ = falsify_z3(folded, z0_lb, z0_ub, violation_threshold=threshold, ibp_bounds=ibp, timeout_s=45.0)
    assert z3_res.status == "SAT" and z3_res.z0_witness is not None and z3_res.margin_witness is not None
    assert torch.all(z3_res.z0_witness >= z0_lb - 1e-7)
    assert torch.all(z3_res.z0_witness <= z0_ub + 1e-7)
    pt_z3_m = float(graph.forward_unfolded(z3_res.z0_witness)["margin"].item())
    assert abs(pt_z3_m - z3_res.margin_witness) < TOL
    assert pt_z3_m >= threshold - TOL

    # HiGHS MILP falsification
    milp_res = falsify_milp(folded, z0_lb, z0_ub, violation_threshold=threshold, ibp_bounds=ibp, time_limit_s=45.0, mode="maximize")
    assert milp_res.status == "SAT" and milp_res.z0_witness is not None and milp_res.margin_witness is not None
    assert torch.all(milp_res.z0_witness >= z0_lb - 1e-7)
    assert torch.all(milp_res.z0_witness <= z0_ub + 1e-7)
    pt_milp_m = float(graph.forward_unfolded(milp_res.z0_witness)["margin"].item())
    assert abs(pt_milp_m - milp_res.margin_witness) < TOL
    assert pt_milp_m >= threshold - TOL


def test_3_bounded_unsat_and_z3_vs_highs_timing_benchmark() -> None:
    """Test 3: Provably safe bounded JumpReLU circuits across k = 16, 50, 100 (2L & 3L).

    Guarantees genuine CROSSING JumpReLU units AND `ibp.margin_upper_bound > threshold`
    so IBP alone CANNOT prove UNSAT — both Z3 and HiGHS must formally prove UNSAT.
    Prints a clean wall-clock timing table.
    """
    rows: List[str] = []
    header = (
        f"{'Layers':>6} | {'k':>4} | {'d_mod':>5} | {'nnz%':>6} | "
        f"{'Dead/Act/Cross':>14} | {'IBP_UB':>8} | {'MILP_Max':>8} | {'Thresh':>8} | "
        f"{'Z3':>5} | {'Z3_s':>7} | {'HiGHS':>5} | {'HiGHS_s':>7}"
    )
    sep = "-" * len(header)
    rows.append("\n" + sep)
    rows.append("Milestone B Benchmark — Folded k x k JumpReLU Bounded UNSAT (Z3 QF_LRA vs. HiGHS MILP)")
    rows.append(sep)
    rows.append(header)
    rows.append(sep)

    for n_layers in (2, 3):
        for k in (16, 50, 100):
            seed = 3000 * n_layers + k
            graph, _z0, z0_lb, z0_ub = _build_synthetic_transcoder_graph(
                k=k,
                n_layers=n_layers,
                seed=seed,
                d_model=D_MODEL_GEMMA3_1B,
                cross_layer=True,
                multi_token=False,
                crossing_fraction_hint="bench_unsat",
            )
            folded = fold_transcoder_graph(graph)
            assert folded.solver_max_matrix_dim() == k
            ibp = propagate_ibp_bounds(folded, z0_lb, z0_ub)
            ps = ibp.pruning_stats
            assert ps.crossing_count >= 3, f"Need genuine crossing units at L={n_layers}, k={k}"

            # Compute exact true max via MILP so we set threshold strictly between true_max and IBP_UB!
            # (Forces BOTH Z3 and HiGHS to genuinely prove UNSAT beyond IBP!)
            opt_res = falsify_milp(folded, z0_lb, z0_ub, violation_threshold=-1e9, ibp_bounds=ibp, mode="maximize")
            assert opt_res.status == "SAT" and opt_res.margin_witness is not None
            true_max = opt_res.margin_witness
            if ibp.margin_upper_bound > true_max + 1e-3:
                threshold = 0.5 * (true_max + ibp.margin_upper_bound)
            else:
                # Fallback only if IBP happened to be exact on this seed: still test exact margin gap
                threshold = true_max + 0.05
            assert threshold > true_max + 1e-4

            z3_res, _ = falsify_z3(
                folded, z0_lb, z0_ub, violation_threshold=threshold, ibp_bounds=ibp, timeout_s=60.0
            )
            milp_res = falsify_milp(
                folded,
                z0_lb,
                z0_ub,
                violation_threshold=threshold,
                ibp_bounds=ibp,
                time_limit_s=60.0,
                mode="maximize",
            )

            assert ibp.margin_upper_bound > threshold, (
                f"Expected IBP_UB ({ibp.margin_upper_bound}) > threshold ({threshold}) so solver is non-trivial!"
            )
            assert z3_res.status == "UNSAT", (
                f"Z3 failed to prove UNSAT at L={n_layers}, k={k}: {z3_res.status} ({z3_res.reason})"
            )
            assert milp_res.status == "UNSAT", (
                f"HiGHS failed to prove UNSAT at L={n_layers}, k={k}: {milp_res.status} ({milp_res.message})"
            )

            z3_tot_s = z3_res.encode_time_s + z3_res.solve_time_s
            milp_tot_s = milp_res.encode_time_s + milp_res.solve_time_s
            dac = f"{ps.dead_count}/{ps.active_count}/{ps.crossing_count}"
            rows.append(
                f"{n_layers:>6} | {k:>4} | {folded.original_d_model:>5} | {100.0 * folded.edge_density:>5.1f}% | "
                f"{dac:>14} | {ibp.margin_upper_bound:>8.4f} | {true_max:>8.4f} | {threshold:>8.4f} | "
                f"{z3_res.status:>5} | {z3_tot_s:>6.4f}s | {milp_res.status:>5} | {milp_tot_s:>6.4f}s"
            )

    rows.append(sep)
    print("\n".join(rows))
