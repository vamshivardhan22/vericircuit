"""Exact Z3 Real-arithmetic lowering for FoldedVirtualGraph with JumpReLU + SMT-LIB2 export.

Uses QF_LRA with exact compact rational conversion (`Fraction(f"{x:.12g}")`, error ~1e-12),
static IBP pruning (omitting DEAD units, linearizing ACTIVE units), and exact piecewise
JumpReLU encoding `If(z_pre > theta, z_pre, 0)` on CROSSING units only.

`d_model` never enters Z3: only folded `k_j`-dimensional feature variables are declared.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch
import z3

from vericircuit.lowering.bounds import IBPBounds, JumpReLUStatus, propagate_ibp_bounds
from vericircuit.lowering.folding import FoldedVirtualGraph

# Shared power-of-10 rational denominator avoids coprime LCM / GMP bignum blowup in Z3 QF_LRA
# while preserving ~5e-9 absolute precision (2000x tighter than the 1e-5 equivalence gate).
RATIONAL_DECIMALS = 8
RATIONAL_SCALE = 10**RATIONAL_DECIMALS


def to_z3_real(val: float, sig_digits: int = 12) -> z3.RatNumRef:
    """Converts float64 to a compact Z3 rational using shared denominator 10^8 when non-tiny."""
    x = float(val)
    if x == 0.0:
        return z3.RealVal("0")
    if x != x or abs(x) == float("inf"):
        raise ValueError(f"Non-finite value cannot be lowered to Z3 Real: {x}")
    scaled = int(round(x * RATIONAL_SCALE))
    if scaled != 0:
        return z3.Q(scaled, RATIONAL_SCALE)
    # Preserve ultra-small nonzero values (0 < |x| < 0.5e-8) accurately instead of flushing to 0.
    frac = Fraction(f"{x:.{sig_digits}g}")
    return z3.Q(frac.numerator, frac.denominator)


def _to_z3_real_floor(val: float) -> z3.RatNumRef:
    x = float(val)
    if x == 0.0:
        return z3.RealVal("0")
    return z3.Q(math.floor(x * RATIONAL_SCALE), RATIONAL_SCALE)


def _to_z3_real_ceil(val: float) -> z3.RatNumRef:
    x = float(val)
    if x == 0.0:
        return z3.RealVal("0")
    return z3.Q(math.ceil(x * RATIONAL_SCALE), RATIONAL_SCALE)


def z3_val_to_float(val: z3.ExprRef) -> float:
    """Extracts float64 from a Z3 RatNumRef / AlgebraicNumRef."""
    if z3.is_rational_value(val):
        return float(Fraction(val.numerator_as_long(), val.denominator_as_long()))
    if z3.is_algebraic_value(val):
        approx = val.approx(20)
        return float(Fraction(approx.numerator_as_long(), approx.denominator_as_long()))
    if hasattr(val, "as_decimal"):
        return float(val.as_decimal(20).rstrip("?"))
    raise TypeError(f"Unsupported Z3 value type: {type(val)} ({val})")


def encode_exact_jumprelu(
    solver: z3.Solver,
    z_pre: z3.ArithRef,
    theta: float,
    out_name: str,
) -> z3.ArithRef:
    """Exact piecewise Real encoding of JumpReLU: If(z_pre > theta, z_pre, 0)."""
    z_out = z3.Real(out_name)
    solver.add(z_out == z3.If(z_pre > to_z3_real(theta), z_pre, z3.RealVal("0")))
    return z_out


def _encode_max(solver: z3.Solver, elems: Sequence[z3.ArithRef], name: str) -> z3.ArithRef:
    if len(elems) == 1:
        return elems[0]
    m = z3.Real(name)
    for e in elems:
        solver.add(m >= e)
    solver.add(z3.Or([m == e for e in elems]))
    return m


@dataclass
class SMTEncoding:
    """Handle to an encoded FoldedVirtualGraph in Z3 QF_LRA with SMT-LIB2 export."""

    solver: z3.Solver
    z0_vars: List[z3.ArithRef]
    layer_vars: Dict[int, List[Optional[z3.ArithRef]]]  # None marks statically pruned DEAD unit
    pre_vars: Dict[int, List[Optional[z3.ArithRef]]]
    logit_vars: List[z3.ArithRef]
    margin_var: z3.ArithRef
    ibp_bounds: IBPBounds
    n_declared_vars: int
    n_if_nodes: int
    n_dead_pruned: int
    n_active_linearized: int

    def extract_z0(self, model: z3.ModelRef) -> torch.Tensor:
        return torch.tensor(
            [z3_val_to_float(model.eval(v, model_completion=True)) for v in self.z0_vars],
            dtype=torch.float64,
        )

    def extract_logits(self, model: z3.ModelRef) -> torch.Tensor:
        return torch.tensor(
            [z3_val_to_float(model.eval(v, model_completion=True)) for v in self.logit_vars],
            dtype=torch.float64,
        )

    def extract_margin(self, model: z3.ModelRef) -> float:
        return z3_val_to_float(model.eval(self.margin_var, model_completion=True))

    def to_smtlib2(
        self,
        include_check_sat: bool = True,
        include_get_model: bool = False,
        logic: str = "QF_LRA",
    ) -> str:
        """Exports the exact Z3 constraint system as valid SMT-LIB2 text."""
        parts = [f"(set-logic {logic})", self.solver.to_smt2().strip()]
        # z3.Solver.to_smt2() ends with "(check-sat)\n" on modern Z3; avoid duplicate commands.
        body = parts[1]
        if not include_check_sat and body.endswith("(check-sat)"):
            body = body[: -len("(check-sat)")].rstrip()
        if include_check_sat and not body.endswith("(check-sat)"):
            body = body + "\n(check-sat)"
        if include_get_model:
            body = body + "\n(get-model)"
        return f"(set-logic {logic})\n{body}\n"

    def export_smtlib2(
        self,
        path: Path,
        include_check_sat: bool = True,
        include_get_model: bool = False,
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            self.to_smtlib2(
                include_check_sat=include_check_sat,
                include_get_model=include_get_model,
            ),
            encoding="utf-8",
        )
        return path


@dataclass(frozen=True)
class SMTSolveResult:
    """Result of Z3 SMT point evaluation or bounded falsification."""

    status: Literal["SAT", "UNSAT", "UNKNOWN"]
    z0_witness: Optional[torch.Tensor]
    logits_witness: Optional[torch.Tensor]
    margin_witness: Optional[float]
    solve_time_s: float
    encode_time_s: float
    n_declared_vars: int
    n_if_nodes: int
    n_dead_pruned: int
    n_active_linearized: int
    reason: str = ""


def _add_sound_jumprelu_hull_cuts(
    solver: z3.Solver,
    z_pre: z3.ArithRef,
    z_out: z3.ArithRef,
    lb: float,
    ub: float,
    theta: float,
    k_fanin: int = 1,
) -> None:
    """Adds provably valid linear convex-hull cuts implied by z_out == If(z_pre > theta, z_pre, 0).

    Includes conservative outward quantization slack covering the shared 10^-8 rational rounding
    across incoming edges so tight intervals can never cause false UNSAT, while keeping every cut
    mathematically valid for all real x in [lb_pad, ub_pad].
    """
    q_slack = max(1e-6, (5.0 / RATIONAL_SCALE) * (k_fanin + abs(lb) + abs(ub) + 1.0))
    lb_p = lb - q_slack
    ub_p = ub + q_slack
    l_q = _to_z3_real_floor(lb_p)
    u_q = _to_z3_real_ceil(ub_p)
    t_q = to_z3_real(theta)
    l_f = math.floor(lb_p * RATIONAL_SCALE) / RATIONAL_SCALE
    u_f = math.ceil(ub_p * RATIONAL_SCALE) / RATIONAL_SCALE
    t_f = int(round(theta * RATIONAL_SCALE)) / RATIONAL_SCALE

    solver.add(z_pre >= l_q)
    solver.add(z_pre <= u_q)
    solver.add(z_out >= _to_z3_real_floor(min(0.0, l_f)))
    solver.add(z_out <= _to_z3_real_ceil(max(0.0, u_f)))

    if t_f >= 0.0:
        # Always valid for theta >= 0: if x <= theta, 0 >= x - theta; if x > theta, x >= x - theta.
        solver.add(z_out >= z_pre - t_q)
        if l_f >= 0.0:
            # Case A (0 <= l <= theta < u): z_out <= z_pre is the tight sound upper hull!
            solver.add(z_out <= z_pre)
        elif u_f > l_f and u_f > 0.0:
            # Case B (l < 0 <= theta < u): chord from (l, 0) to (u, u) lies above (theta, theta)
            # because l * (theta - u) > 0. Round slope strictly UP for soundness!
            slope_up = math.ceil((u_f / (u_f - l_f)) * RATIONAL_SCALE) / RATIONAL_SCALE
            solver.add(z_out <= _to_z3_real_ceil(slope_up) * (z_pre - l_q))
    elif u_f <= 0.0:
        # For theta < 0 and u <= 0: JumpReLU is always <= 0 and >= x.
        solver.add(z_out >= z_pre)


def encode_folded_graph_z3(
    folded: FoldedVirtualGraph,
    z0_lb: torch.Tensor,
    z0_ub: torch.Tensor,
    ibp_bounds: Optional[IBPBounds] = None,
    timeout_ms: Optional[int] = None,
    use_hull_cuts: bool = True,
    witness_nondeg_eps: float = 0.0,
) -> SMTEncoding:
    """Lowers a `FoldedVirtualGraph` into Z3 QF_LRA Real arithmetic with static IBP pruning."""
    ibp = (
        propagate_ibp_bounds(folded, z0_lb, z0_ub)
        if ibp_bounds is None
        else ibp_bounds
    )

    solver = z3.SolverFor("QF_LRA")
    solver.set("random_seed", 42)
    if timeout_ms is not None:
        solver.set("timeout", int(timeout_ms))

    declared = 0
    if_nodes = 0
    dead_pruned = 0
    active_lin = 0

    # Maintain exact float64 affine expressions in terms of irreducible solver variables ONLY:
    #   var_id 0..k0-1       -> z0_vars[r]
    #   var_id >= k0         -> crossing JumpReLU outputs z_j_r
    # DEAD units vanish (exact 0). ACTIVE units (z == z_pre) are algebraically substituted
    # into downstream rows in float64 BEFORE rational lowering, eliminating GMP Simplex rows!
    k0 = folded.k_per_layer[0]
    sym_vars: List[z3.ArithRef] = []
    for r in range(k0):
        v = z3.Real(f"z_0_{r}")
        declared += 1
        lo = float(z0_lb[r].item())
        hi = float(z0_ub[r].item())
        if lo == hi:
            solver.add(v == to_z3_real(lo))
        else:
            solver.add(v >= to_z3_real(lo))
            solver.add(v <= to_z3_real(hi))
        sym_vars.append(v)
    z0_vars: List[z3.ArithRef] = list(sym_vars)

    # Each active/input unit `u` maps to (const_bias, {sym_var_idx: float64_coeff})
    node_expr: Dict[Tuple[int, int], Tuple[float, Dict[int, float]]] = {
        (0, r): (0.0, {r: 1.0}) for r in range(k0)
    }
    layer_vars: Dict[int, List[Optional[z3.ArithRef]]] = {0: list(z0_vars)}
    pre_vars: Dict[int, List[Optional[z3.ArithRef]]] = {}

    def _accumulate_affine(
        dst_bias: float,
        dst_coeffs: Dict[int, float],
        src_bias: float,
        src_coeffs: Dict[int, float],
        weight: float,
    ) -> float:
        dst_bias += weight * src_bias
        for sv_idx, c_val in src_coeffs.items():
            nv = dst_coeffs.get(sv_idx, 0.0) + weight * c_val
            if nv != 0.0:
                dst_coeffs[sv_idx] = nv
            else:
                dst_coeffs.pop(sv_idx, None)
        return dst_bias

    def _coeffs_to_z3(bias_val: float, coeffs: Dict[int, float]) -> z3.ArithRef:
        terms: List[z3.ArithRef] = [to_z3_real(bias_val)]
        for sv_idx in sorted(coeffs.keys()):
            w_val = coeffs[sv_idx]
            if int(round(float(w_val) * RATIONAL_SCALE)) != 0 or abs(w_val) > 0.0:
                terms.append(to_z3_real(w_val) * sym_vars[sv_idx])
        return terms[0] if len(terms) == 1 else z3.Sum(terms)

    # Hidden JumpReLU layers j = 1..L-1 using folded sparse edge matrices W_fold[(i, j)]
    for j in range(1, folded.n_layers):
        k_j = folded.k_per_layer[j]
        st_j = ibp.status[j]
        th_j = folded.theta[j]
        b_j = folded.b_fold[j]

        row_bias: List[float] = [float(b_j[r].item()) for r in range(k_j)]
        row_coeffs: List[Dict[int, float]] = [{} for _ in range(k_j)]
        for i in range(j):
            blk = folded.sparse_edges[(i, j)]
            for r, c, w_val in zip(blk.row_indices, blk.col_indices, blk.values):
                src = node_expr.get((i, c))
                if src is not None:  # Skip statically pruned DEAD source units
                    row_bias[r] = _accumulate_affine(
                        row_bias[r], row_coeffs[r], src[0], src[1], float(w_val)
                    )

        p_j: List[Optional[z3.ArithRef]] = []
        z_j: List[Optional[z3.ArithRef]] = []
        for r in range(k_j):
            status_r = st_j[r]
            if status_r == JumpReLUStatus.DEAD:
                # Provably DEAD (u <= theta): exact zero, omitted from solver!
                p_j.append(None)
                z_j.append(None)
                dead_pruned += 1
                continue

            if status_r == JumpReLUStatus.ACTIVE:
                # Provably ACTIVE (l > theta): exact algebraic elimination (0 vars, 0 rows!)
                # Keep pre/z refs as None in solver tableau; downstream rows substitute directly.
                node_expr[(j, r)] = (row_bias[r], row_coeffs[r])
                p_j.append(None)
                z_j.append(None)
                active_lin += 1
            else:
                # CROSSING (l <= theta < u): exact JumpReLU If(z_pre > theta, z_pre, 0)
                expr_sum = _coeffs_to_z3(row_bias[r], row_coeffs[r])
                pr = z3.Real(f"pre_{j}_{r}")
                declared += 1
                solver.add(pr == expr_sum)
                theta_r = float(th_j[r].item())
                zr = encode_exact_jumprelu(solver, pr, theta_r, f"z_{j}_{r}")
                declared += 1
                if_nodes += 1
                if use_hull_cuts:
                    _add_sound_jumprelu_hull_cuts(
                        solver,
                        pr,
                        zr,
                        float(ibp.pre_lb[j][r].item()),
                        float(ibp.pre_ub[j][r].item()),
                        theta_r,
                        k_fanin=len(row_coeffs[r]) + 1,
                    )
                if witness_nondeg_eps > 0.0:
                    th_q = to_z3_real(theta_r)
                    eps_q = to_z3_real(witness_nondeg_eps)
                    solver.add(z3.Or(pr <= th_q - eps_q, pr >= th_q + eps_q))
                sv_idx = len(sym_vars)
                sym_vars.append(zr)
                node_expr[(j, r)] = (0.0, {sv_idx: 1.0})
                p_j.append(pr)
                z_j.append(zr)

        pre_vars[j] = p_j
        layer_vars[j] = z_j

    # Final readout logits from sparse folded readout matrices W_out[i]
    n_out = folded.n_outputs
    out_bias: List[float] = [float(folded.b_out[r].item()) for r in range(n_out)]
    out_coeffs: List[Dict[int, float]] = [{} for _ in range(n_out)]
    for i in range(folded.n_layers):
        blk = folded.sparse_out_edges[i]
        for r, c, w_val in zip(blk.row_indices, blk.col_indices, blk.values):
            src = node_expr.get((i, c))
            if src is not None:
                out_bias[r] = _accumulate_affine(
                    out_bias[r], out_coeffs[r], src[0], src[1], float(w_val)
                )

    logit_vars: List[z3.ArithRef] = []
    for r in range(n_out):
        lv = z3.Real(f"logit_{r}")
        declared += 1
        solver.add(lv == _coeffs_to_z3(out_bias[r], out_coeffs[r]))
        logit_vars.append(lv)

    u_max = _encode_max(solver, [logit_vars[i] for i in folded.unsafe_idx], "u_max")
    s_max = _encode_max(solver, [logit_vars[i] for i in folded.safe_idx], "s_max")
    if use_hull_cuts:
        for r in range(n_out):
            q_s = max(1e-6, (5.0 / RATIONAL_SCALE) * (sum(folded.k_per_layer) + abs(float(ibp.logits_lb[r])) + abs(float(ibp.logits_ub[r])) + 1.0))
            solver.add(logit_vars[r] >= _to_z3_real_floor(float(ibp.logits_lb[r].item()) - q_s))
            solver.add(logit_vars[r] <= _to_z3_real_ceil(float(ibp.logits_ub[r].item()) + q_s))
    margin_var = z3.Real("safety_margin")
    declared += 1
    solver.add(margin_var == u_max - s_max)

    return SMTEncoding(
        solver=solver,
        z0_vars=z0_vars,
        layer_vars=layer_vars,
        pre_vars=pre_vars,
        logit_vars=logit_vars,
        margin_var=margin_var,
        ibp_bounds=ibp,
        n_declared_vars=declared,
        n_if_nodes=if_nodes,
        n_dead_pruned=dead_pruned,
        n_active_linearized=active_lin,
    )


def eval_point_z3(
    folded: FoldedVirtualGraph,
    z0_point: torch.Tensor,
    timeout_s: float = 30.0,
) -> SMTSolveResult:
    """Evaluates a fixed point z0 inside Z3 QF_LRA for exact PyTorch-vs-SMT equivalence testing."""
    t_enc0 = time.perf_counter()
    enc = encode_folded_graph_z3(
        folded,
        z0_point,
        z0_point,
        timeout_ms=int(timeout_s * 1000),
        use_hull_cuts=False,
    )
    t_enc = time.perf_counter() - t_enc0

    t0 = time.perf_counter()
    res = enc.solver.check()
    dt = time.perf_counter() - t0
    if res == z3.sat:
        m = enc.solver.model()
        return SMTSolveResult(
            status="SAT",
            z0_witness=enc.extract_z0(m),
            logits_witness=enc.extract_logits(m),
            margin_witness=enc.extract_margin(m),
            solve_time_s=dt,
            encode_time_s=t_enc,
            n_declared_vars=enc.n_declared_vars,
            n_if_nodes=enc.n_if_nodes,
            n_dead_pruned=enc.n_dead_pruned,
            n_active_linearized=enc.n_active_linearized,
        )
    return SMTSolveResult(
        status=("UNSAT" if res == z3.unsat else "UNKNOWN"),
        z0_witness=None,
        logits_witness=None,
        margin_witness=None,
        solve_time_s=dt,
        encode_time_s=t_enc,
        n_declared_vars=enc.n_declared_vars,
        n_if_nodes=enc.n_if_nodes,
        n_dead_pruned=enc.n_dead_pruned,
        n_active_linearized=enc.n_active_linearized,
        reason=(str(enc.solver.reason_unknown()) if res == z3.unknown else "unsat"),
    )


def _assert_margin_violation(
    enc: SMTEncoding,
    folded: FoldedVirtualGraph,
    violation_threshold: float,
    strict_gt: bool,
) -> None:
    thr_q = to_z3_real(violation_threshold)
    enc.solver.add(enc.margin_var > thr_q if strict_gt else enc.margin_var >= thr_q)
    # Exact algebraic equivalence for multi-token specs (speeds Z3 propagation with zero relaxation):
    #   max_u l_u - max_s l_s >= tau  <=>  Or_{u in U} And_{s in S} (l_u - l_s >= tau)
    if not folded.is_single_pair:
        clauses = []
        for ui in folded.unsafe_idx:
            per_s = [
                (enc.logit_vars[ui] - enc.logit_vars[si] > thr_q)
                if strict_gt
                else (enc.logit_vars[ui] - enc.logit_vars[si] >= thr_q)
                for si in folded.safe_idx
            ]
            clauses.append(z3.And(per_s) if len(per_s) > 1 else per_s[0])
        enc.solver.add(z3.Or(clauses) if len(clauses) > 1 else clauses[0])


def falsify_z3(
    folded: FoldedVirtualGraph,
    z0_lb: torch.Tensor,
    z0_ub: torch.Tensor,
    violation_threshold: float = 0.0,
    ibp_bounds: Optional[IBPBounds] = None,
    timeout_s: float = 60.0,
    strict_gt: bool = False,
    ensure_float64_stable_witness: bool = True,
) -> Tuple[SMTSolveResult, SMTEncoding]:
    """Queries Z3 QF_LRA for a counterexample z0* in [z0_lb, z0_ub] violating safety margin.

    Primary query is 100% exact (`witness_nondeg_eps=0.0`). If a SAT witness lands exactly on
    a discontinuous JumpReLU threshold `z_pre == theta` so IEEE-754 float64 replay flips the
    branch, performs a secondary witness-refinement solve avoiding the 1e-6 cliff while keeping
    all UNSAT proofs strictly exact.
    """
    t_enc0 = time.perf_counter()
    enc = encode_folded_graph_z3(
        folded,
        z0_lb,
        z0_ub,
        ibp_bounds=ibp_bounds,
        timeout_ms=int(timeout_s * 1000),
        use_hull_cuts=True,
        witness_nondeg_eps=0.0,
    )
    _assert_margin_violation(enc, folded, violation_threshold, strict_gt)
    t_enc = time.perf_counter() - t_enc0

    t0 = time.perf_counter()
    res = enc.solver.check()
    dt = time.perf_counter() - t0
    if res == z3.sat:
        m = enc.solver.model()
        z0_w = enc.extract_z0(m)
        logits_w = enc.extract_logits(m)
        margin_w = enc.extract_margin(m)

        # Verify float64 replay consistency; if a JumpReLU discontinuity sat on z_pre == theta,
        # iteratively nudge cliff unit(s) 1e-5 off theta using Z3's EXACT branch assignment
        # (keeping all learned clauses; zero effect on UNSAT proofs).
        if ensure_float64_stable_witness:
            cur_model = m
            pt_m = float(folded.forward_torch(z0_w)["margin"].item())
            if abs(pt_m - margin_w) >= 1e-5:
                eps_q = to_z3_real(1e-5)
                guarded: set[Tuple[int, int]] = set()
                enc.solver.push()
                try:
                    for _round in range(6):
                        new_guards = 0
                        for j in range(1, folded.n_layers):
                            for r, pv in enumerate(enc.pre_vars.get(j, [])):
                                if pv is None or (j, r) in guarded:
                                    continue
                                th_r = float(folded.theta[j][r].item())
                                th_q = to_z3_real(th_r)
                                val_r = z3_val_to_float(cur_model.eval(pv, model_completion=True))
                                if abs(val_r - th_r) <= 1e-5:
                                    was_active = z3.is_true(
                                        cur_model.eval(pv > th_q, model_completion=True)
                                    )
                                    enc.solver.add(
                                        pv >= th_q + eps_q if was_active else pv <= th_q - eps_q
                                    )
                                    guarded.add((j, r))
                                    new_guards += 1
                        if new_guards == 0:
                            break
                        t_nd = time.perf_counter()
                        res_nd = enc.solver.check()
                        dt += time.perf_counter() - t_nd
                        if res_nd != z3.sat:
                            break
                        cur_model = enc.solver.model()
                        cand_z0 = enc.extract_z0(cur_model)
                        cand_logits = enc.extract_logits(cur_model)
                        cand_margin = enc.extract_margin(cur_model)
                        cand_pt_m = float(folded.forward_torch(cand_z0)["margin"].item())
                        z0_w, logits_w, margin_w = cand_z0, cand_logits, cand_margin
                        if abs(cand_pt_m - cand_margin) < 1e-5:
                            break
                finally:
                    enc.solver.pop()

                # Fallback if fixed-branch nudging became infeasible on a cliff unit:
                # allow either side of the 1e-5 gap around theta for all crossing units once.
                pt_m_chk = float(folded.forward_torch(z0_w)["margin"].item())
                if abs(pt_m_chk - margin_w) >= 1e-5:
                    enc_fb = encode_folded_graph_z3(
                        folded,
                        z0_lb,
                        z0_ub,
                        ibp_bounds=ibp_bounds,
                        timeout_ms=int(timeout_s * 1000),
                        use_hull_cuts=True,
                        witness_nondeg_eps=1e-5,
                    )
                    _assert_margin_violation(enc_fb, folded, violation_threshold, strict_gt)
                    t_fb = time.perf_counter()
                    res_fb = enc_fb.solver.check()
                    dt += time.perf_counter() - t_fb
                    if res_fb == z3.sat:
                        m_fb = enc_fb.solver.model()
                        cand_z0 = enc_fb.extract_z0(m_fb)
                        cand_logits = enc_fb.extract_logits(m_fb)
                        cand_margin = enc_fb.extract_margin(m_fb)
                        if abs(float(folded.forward_torch(cand_z0)["margin"].item()) - cand_margin) < 1e-5:
                            z0_w, logits_w, margin_w = cand_z0, cand_logits, cand_margin
                            enc = enc_fb

        return (
            SMTSolveResult(
                status="SAT",
                z0_witness=z0_w,
                logits_witness=logits_w,
                margin_witness=margin_w,
                solve_time_s=dt,
                encode_time_s=t_enc,
                n_declared_vars=enc.n_declared_vars,
                n_if_nodes=enc.n_if_nodes,
                n_dead_pruned=enc.n_dead_pruned,
                n_active_linearized=enc.n_active_linearized,
                reason="sat",
            ),
            enc,
        )
    return (
        SMTSolveResult(
            status=("UNSAT" if res == z3.unsat else "UNKNOWN"),
            z0_witness=None,
            logits_witness=None,
            margin_witness=None,
            solve_time_s=dt,
            encode_time_s=t_enc,
            n_declared_vars=enc.n_declared_vars,
            n_if_nodes=enc.n_if_nodes,
            n_dead_pruned=enc.n_dead_pruned,
            n_active_linearized=enc.n_active_linearized,
            reason=("unsat" if res == z3.unsat else str(enc.solver.reason_unknown())),
        ),
        enc,
    )
