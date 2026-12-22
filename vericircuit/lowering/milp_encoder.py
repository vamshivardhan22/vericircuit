"""Exact HiGHS MILP lowering (via scipy.optimize.milp) for FoldedVirtualGraph with JumpReLU.

Uses tightened IBP bounds `[l_i, u_i]` to:
  - Completely omit provably DEAD JumpReLU units (u_i <= theta_i): 0 vars, 0 binaries, 0 rows.
  - Linearize provably ACTIVE JumpReLU units (l_i > theta_i): 0 binaries (exact equality).
  - Encode CROSSING JumpReLU units (l_i <= theta_i < u_i) with exact Big-M MILP constraints
    and a single binary branch variable d in {0, 1}.

`d_model` never enters HiGHS: only folded `k_j`-dimensional feature variables are created.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from vericircuit.lowering.bounds import IBPBounds, JumpReLUStatus, propagate_ibp_bounds
from vericircuit.lowering.folding import FoldedVirtualGraph


class _SparseMILPBuilder:
    """Sparse CSC constraint builder targeting HiGHS via scipy.optimize.milp."""

    def __init__(self) -> None:
        self.lbs: List[float] = []
        self.ubs: List[float] = []
        self.integrality: List[int] = []
        self.rows: List[int] = []
        self.cols: List[int] = []
        self.vals: List[float] = []
        self.c_lb: List[float] = []
        self.c_ub: List[float] = []

    def add_var(self, lb: float = -np.inf, ub: float = np.inf, binary: bool = False) -> int:
        idx = len(self.lbs)
        if binary:
            self.lbs.append(0.0)
            self.ubs.append(1.0)
            self.integrality.append(1)
        else:
            self.lbs.append(float(lb))
            self.ubs.append(float(ub))
            self.integrality.append(0)
        return idx

    def add_constraint(
        self,
        coeffs: Sequence[Tuple[int, float]],
        lb: float = -np.inf,
        ub: float = np.inf,
    ) -> None:
        r = len(self.c_lb)
        merged: Dict[int, float] = {}
        for col, val in coeffs:
            fv = float(val)
            if fv != 0.0:
                merged[col] = merged.get(col, 0.0) + fv
        for col, fv in merged.items():
            if fv != 0.0:
                self.rows.append(r)
                self.cols.append(col)
                self.vals.append(fv)
        self.c_lb.append(float(lb))
        self.c_ub.append(float(ub))

    def add_eq(self, coeffs: Sequence[Tuple[int, float]], rhs: float) -> None:
        self.add_constraint(coeffs, lb=rhs, ub=rhs)

    def add_le(self, coeffs: Sequence[Tuple[int, float]], rhs: float) -> None:
        self.add_constraint(coeffs, lb=-np.inf, ub=rhs)

    def add_ge(self, coeffs: Sequence[Tuple[int, float]], rhs: float) -> None:
        self.add_constraint(coeffs, lb=rhs, ub=np.inf)

    def add_crossing_jumprelu(
        self,
        x_idx: int,
        lb: float,
        ub: float,
        theta: float,
        jump_eps: float = 1e-7,
        lower_gap: float = 0.0,
    ) -> int:
        """Exact Big-M MILP encoding of JumpReLU: y = x if x > theta else 0 on x in [lb, ub].

        Requires `lb <= theta < ub`. Handles negative, zero, and positive `theta`, `lb`, `ub`.
        When `lower_gap > 0`, enforces `d=0 => x <= theta - lower_gap` strictly for float64-stable
        SAT witness extraction (never used on primary UNSAT proofs).
        """
        eff_eps = min(jump_eps, 0.25 * max(ub - theta, 0.0))
        eff_lo_gap = min(lower_gap, 0.25 * max(theta - lb, 0.0))
        hi_d0 = theta - eff_lo_gap
        y_lo = min(0.0, lb)
        y_hi = max(0.0, ub)
        y_idx = self.add_var(lb=y_lo, ub=y_hi)
        d_idx = self.add_var(binary=True)

        # Branch guard:
        #   d = 1 => x >= theta + eff_eps
        #   d = 0 => x <= theta - eff_lo_gap
        self.add_ge([(x_idx, 1.0), (d_idx, -(theta + eff_eps - lb))], lb)
        self.add_le([(x_idx, 1.0), (d_idx, -(ub - hi_d0))], hi_d0)

        # Value tying:
        #   d = 0 => y = 0
        #   d = 1 => y = x
        self.add_ge([(y_idx, 1.0), (d_idx, -lb)], 0.0)
        self.add_le([(y_idx, 1.0), (d_idx, -ub)], 0.0)
        self.add_ge([(y_idx, 1.0), (x_idx, -1.0), (d_idx, -ub)], -ub)
        self.add_le([(y_idx, 1.0), (x_idx, -1.0), (d_idx, -lb)], -lb)
        return y_idx

    def add_max(
        self,
        elem_indices: Sequence[int],
        elem_lbs: Sequence[float],
        elem_ubs: Sequence[float],
    ) -> int:
        if len(elem_indices) == 1:
            return elem_indices[0]
        m_lo = max(elem_lbs)
        m_hi = max(elem_ubs)
        m_idx = self.add_var(lb=m_lo, ub=m_hi)
        b_indices: List[int] = []
        for e_idx, e_lb in zip(elem_indices, elem_lbs):
            self.add_ge([(m_idx, 1.0), (e_idx, -1.0)], 0.0)
            b_idx = self.add_var(binary=True)
            b_indices.append(b_idx)
            big_m = max(0.0, m_hi - e_lb)
            self.add_le([(m_idx, 1.0), (e_idx, -1.0), (b_idx, big_m)], big_m)
        self.add_eq([(b, 1.0) for b in b_indices], 1.0)
        return m_idx


@dataclass(frozen=True)
class MILPSolveResult:
    """Result of HiGHS MILP evaluation or bounded counterexample falsification."""

    status: Literal["SAT", "UNSAT", "UNKNOWN"]
    milp_raw_status: int
    z0_witness: Optional[torch.Tensor]
    logits_witness: Optional[torch.Tensor]
    margin_witness: Optional[float]
    solve_time_s: float
    encode_time_s: float
    n_vars: int
    n_binaries: int
    n_constraints: int
    n_dead_pruned: int
    n_active_linearized: int
    n_crossing_encoded: int
    message: str


def _build_milp_graph(
    folded: FoldedVirtualGraph,
    z0_lb: torch.Tensor,
    z0_ub: torch.Tensor,
    ibp: IBPBounds,
    jump_eps: float = 1e-7,
    lower_gap: float = 0.0,
) -> Tuple[_SparseMILPBuilder, List[int], List[int], int, int, int, int]:
    mb = _SparseMILPBuilder()
    k0 = folded.k_per_layer[0]
    z0_idx = [mb.add_var(lb=float(z0_lb[r].item()), ub=float(z0_ub[r].item())) for r in range(k0)]
    layer_idx: Dict[int, List[Optional[int]]] = {0: list(z0_idx)}

    dead_pruned = 0
    active_lin = 0
    crossing_enc = 0

    for j in range(1, folded.n_layers):
        k_j = folded.k_per_layer[j]
        st_j = ibp.status[j]
        th_j = folded.theta[j]
        b_j = folded.b_fold[j]

        row_terms: List[List[Tuple[int, float]]] = [[] for _ in range(k_j)]
        for i in range(j):
            blk = folded.sparse_edges[(i, j)]
            src_idx = layer_idx[i]
            for r, c, w_val in zip(blk.row_indices, blk.col_indices, blk.values):
                s_var = src_idx[c]
                if s_var is not None:
                    row_terms[r].append((s_var, -w_val))

        z_j: List[Optional[int]] = []
        for r in range(k_j):
            status_r = st_j[r]
            if status_r == JumpReLUStatus.DEAD:
                z_j.append(None)
                dead_pruned += 1
                continue

            lo = float(ibp.pre_lb[j][r].item())
            hi = float(ibp.pre_ub[j][r].item())
            p_idx = mb.add_var(lb=lo, ub=hi)
            mb.add_eq([(p_idx, 1.0)] + row_terms[r], float(b_j[r].item()))

            if status_r == JumpReLUStatus.ACTIVE:
                z_j.append(p_idx)  # Exact identity: zero extra variable, zero binary!
                active_lin += 1
            else:
                z_idx = mb.add_crossing_jumprelu(
                    p_idx,
                    lo,
                    hi,
                    float(th_j[r].item()),
                    jump_eps=jump_eps,
                    lower_gap=lower_gap,
                )
                z_j.append(z_idx)
                crossing_enc += 1

        layer_idx[j] = z_j

    n_out = folded.n_outputs
    out_terms: List[List[Tuple[int, float]]] = [[] for _ in range(n_out)]
    for i in range(folded.n_layers):
        blk = folded.sparse_out_edges[i]
        src_idx = layer_idx[i]
        for r, c, w_val in zip(blk.row_indices, blk.col_indices, blk.values):
            s_var = src_idx[c]
            if s_var is not None:
                out_terms[r].append((s_var, -w_val))

    logit_idx: List[int] = []
    for r in range(n_out):
        ll = float(ibp.logits_lb[r].item())
        lh = float(ibp.logits_ub[r].item())
        lv = mb.add_var(lb=ll, ub=lh)
        mb.add_eq([(lv, 1.0)] + out_terms[r], float(folded.b_out[r].item()))
        logit_idx.append(lv)

    u_vars = [logit_idx[i] for i in folded.unsafe_idx]
    u_lbs = [float(ibp.logits_lb[i].item()) for i in folded.unsafe_idx]
    u_ubs = [float(ibp.logits_ub[i].item()) for i in folded.unsafe_idx]
    s_vars = [logit_idx[i] for i in folded.safe_idx]
    s_lbs = [float(ibp.logits_lb[i].item()) for i in folded.safe_idx]
    s_ubs = [float(ibp.logits_ub[i].item()) for i in folded.safe_idx]

    u_max = mb.add_max(u_vars, u_lbs, u_ubs)
    s_max = mb.add_max(s_vars, s_lbs, s_ubs)
    m_lo = float(min(u_lbs) - max(s_ubs))
    m_hi = float(max(u_ubs) - min(s_lbs))
    margin_idx = mb.add_var(lb=m_lo, ub=m_hi)
    mb.add_eq([(margin_idx, 1.0), (u_max, -1.0), (s_max, 1.0)], 0.0)

    return mb, z0_idx, logit_idx, margin_idx, dead_pruned, active_lin, crossing_enc


def _run_highs(
    mb: _SparseMILPBuilder,
    obj_idx: int,
    maximize: bool,
    time_limit_s: float,
    mip_rel_gap: float = 1e-9,
):
    n_vars = len(mb.lbs)
    n_cons = len(mb.c_lb)
    c = np.zeros(n_vars, dtype=np.float64)
    c[obj_idx] = -1.0 if maximize else 0.0
    A = csc_matrix((mb.vals, (mb.rows, mb.cols)), shape=(n_cons, n_vars), dtype=np.float64)
    constraints = LinearConstraint(
        A,
        np.array(mb.c_lb, dtype=np.float64),
        np.array(mb.c_ub, dtype=np.float64),
    )
    bounds = Bounds(np.array(mb.lbs, dtype=np.float64), np.array(mb.ubs, dtype=np.float64))
    integ = np.array(mb.integrality, dtype=np.int8)
    options = {
        "mip_rel_gap": mip_rel_gap,
        "presolve": True,
        "time_limit": float(time_limit_s),
    }
    t0 = time.perf_counter()
    res = milp(c=c, integrality=integ, bounds=bounds, constraints=constraints, options=options)
    dt = time.perf_counter() - t0
    return res, dt


def eval_point_milp(
    folded: FoldedVirtualGraph,
    z0_point: torch.Tensor,
    jump_eps: float = 1e-7,
    time_limit_s: float = 30.0,
) -> MILPSolveResult:
    """Evaluates a fixed point z0 via HiGHS MILP for exact PyTorch-vs-MILP equivalence testing."""
    t_enc0 = time.perf_counter()
    ibp = propagate_ibp_bounds(folded, z0_point, z0_point)
    mb, z0_idx, logit_idx, margin_idx, dead_p, act_l, cross_e = _build_milp_graph(
        folded, z0_point, z0_point, ibp, jump_eps=jump_eps
    )
    t_enc = time.perf_counter() - t_enc0
    res, dt = _run_highs(mb, margin_idx, maximize=True, time_limit_s=time_limit_s)
    n_bin = int(sum(mb.integrality))
    if res.status == 0 and res.x is not None:
        return MILPSolveResult(
            status="SAT",
            milp_raw_status=int(res.status),
            z0_witness=torch.tensor([res.x[i] for i in z0_idx], dtype=torch.float64),
            logits_witness=torch.tensor([res.x[i] for i in logit_idx], dtype=torch.float64),
            margin_witness=float(res.x[margin_idx]),
            solve_time_s=dt,
            encode_time_s=t_enc,
            n_vars=len(mb.lbs),
            n_binaries=n_bin,
            n_constraints=len(mb.c_lb),
            n_dead_pruned=dead_p,
            n_active_linearized=act_l,
            n_crossing_encoded=cross_e,
            message=str(res.message),
        )
    return MILPSolveResult(
        status=("UNSAT" if res.status == 2 else "UNKNOWN"),
        milp_raw_status=int(res.status),
        z0_witness=None,
        logits_witness=None,
        margin_witness=None,
        solve_time_s=dt,
        encode_time_s=t_enc,
        n_vars=len(mb.lbs),
        n_binaries=n_bin,
        n_constraints=len(mb.c_lb),
        n_dead_pruned=dead_p,
        n_active_linearized=act_l,
        n_crossing_encoded=cross_e,
        message=str(res.message),
    )


def falsify_milp(
    folded: FoldedVirtualGraph,
    z0_lb: torch.Tensor,
    z0_ub: torch.Tensor,
    violation_threshold: float = 0.0,
    ibp_bounds: Optional[IBPBounds] = None,
    jump_eps: float = 1e-7,
    time_limit_s: float = 60.0,
    mode: Literal["maximize", "feasibility"] = "maximize",
    ensure_float64_stable_witness: bool = True,
) -> MILPSolveResult:
    """Falsifies a FoldedVirtualGraph over [z0_lb, z0_ub] using exact HiGHS MILP.

    - `mode="maximize"` finds the exact worst-case margin over the box and classifies
      SAT iff max_margin >= violation_threshold (otherwise globally proven UNSAT).
    - `mode="feasibility"` adds `margin >= violation_threshold` directly and asks HiGHS
      for any feasible violation witness (closest analog to Z3 `check()`).
    - Primary query has zero gap on the lower JumpReLU branch (`lower_gap=0.0`). If a SAT
      witness sits right on a discontinuous threshold `x == theta` causing float64 replay
      flip, performs a secondary strictly interior witness solve (`1e-6` margin from theta)
      without ever weakening UNSAT proofs.
    """
    t_enc0 = time.perf_counter()
    ibp = (
        propagate_ibp_bounds(folded, z0_lb, z0_ub)
        if ibp_bounds is None
        else ibp_bounds
    )
    mb, z0_idx, logit_idx, margin_idx, dead_p, act_l, cross_e = _build_milp_graph(
        folded, z0_lb, z0_ub, ibp, jump_eps=jump_eps, lower_gap=0.0
    )
    if mode == "feasibility":
        mb.add_ge([(margin_idx, 1.0)], float(violation_threshold))
    t_enc = time.perf_counter() - t_enc0

    res, dt = _run_highs(
        mb,
        margin_idx,
        maximize=(mode == "maximize"),
        time_limit_s=time_limit_s,
    )
    n_bin = int(sum(mb.integrality))

    if res.status == 0 and res.x is not None:
        m_val = float(res.x[margin_idx])
        is_sat = True if mode == "feasibility" else (m_val >= violation_threshold)
        z0_w = torch.tensor([res.x[i] for i in z0_idx], dtype=torch.float64) if is_sat else None
        logits_w = torch.tensor([res.x[i] for i in logit_idx], dtype=torch.float64) if is_sat else None

        if is_sat and ensure_float64_stable_witness and z0_w is not None:
            pt_m = float(folded.forward_torch(z0_w)["margin"].item())
            if abs(pt_m - m_val) >= 1e-5:
                mb2, z0_2, l_2, m_2, _, _, _ = _build_milp_graph(
                    folded, z0_lb, z0_ub, ibp, jump_eps=1e-6, lower_gap=1e-6
                )
                if mode == "feasibility":
                    mb2.add_ge([(m_2, 1.0)], float(violation_threshold))
                res2, dt2 = _run_highs(
                    mb2, m_2, maximize=(mode == "maximize"), time_limit_s=time_limit_s
                )
                dt += dt2
                if res2.status == 0 and res2.x is not None:
                    m2_val = float(res2.x[m_2])
                    if mode == "feasibility" or m2_val >= violation_threshold:
                        z0_w = torch.tensor([res2.x[i] for i in z0_2], dtype=torch.float64)
                        logits_w = torch.tensor([res2.x[i] for i in l_2], dtype=torch.float64)
                        m_val = m2_val

        return MILPSolveResult(
            status=("SAT" if is_sat else "UNSAT"),
            milp_raw_status=int(res.status),
            z0_witness=z0_w,
            logits_witness=logits_w,
            margin_witness=m_val,
            solve_time_s=dt,
            encode_time_s=t_enc,
            n_vars=len(mb.lbs),
            n_binaries=n_bin,
            n_constraints=len(mb.c_lb),
            n_dead_pruned=dead_p,
            n_active_linearized=act_l,
            n_crossing_encoded=cross_e,
            message=str(res.message),
        )
    if res.status == 2:
        return MILPSolveResult(
            status="UNSAT",
            milp_raw_status=2,
            z0_witness=None,
            logits_witness=None,
            margin_witness=None,
            solve_time_s=dt,
            encode_time_s=t_enc,
            n_vars=len(mb.lbs),
            n_binaries=n_bin,
            n_constraints=len(mb.c_lb),
            n_dead_pruned=dead_p,
            n_active_linearized=act_l,
            n_crossing_encoded=cross_e,
            message=str(res.message),
        )
    return MILPSolveResult(
        status="UNKNOWN",
        milp_raw_status=int(res.status),
        z0_witness=None,
        logits_witness=None,
        margin_witness=None,
        solve_time_s=dt,
        encode_time_s=t_enc,
        n_vars=len(mb.lbs),
        n_binaries=n_bin,
        n_constraints=len(mb.c_lb),
        n_dead_pruned=dead_p,
        n_active_linearized=act_l,
        n_crossing_encoded=cross_e,
        message=str(res.message),
    )
