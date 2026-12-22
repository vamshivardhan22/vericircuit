"""Interval Bound Propagation (IBP) and static JumpReLU unit pruning.

Propagates provably sound box bounds `[l_i, u_i]` over the input box `z_0 in [l_0, u_0]`
through a `FoldedVirtualGraph`, classifying every JumpReLU neuron `(j, r)` into:
  - DEAD:     u <= theta       -> statically pruned (exact output 0, zero solver branches/binaries)
  - ACTIVE:   l >  theta       -> statically linearized (exact z == z_pre, zero solver branches/binaries)
  - CROSSING: l <= theta < u   -> requires exact JumpReLU encoding (Z3 If / MILP Big-M)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple

import torch

from vericircuit.lowering.folding import FoldedVirtualGraph


class JumpReLUStatus(str, Enum):
    DEAD = "DEAD"
    ACTIVE = "ACTIVE"
    CROSSING = "CROSSING"


@dataclass(frozen=True)
class PruningStats:
    """Exact counts of statically pruned vs. crossing JumpReLU units."""

    total_units: int
    dead_count: int
    active_count: int
    crossing_count: int

    @property
    def pruned_count(self) -> int:
        return self.dead_count + self.active_count

    @property
    def pruned_fraction(self) -> float:
        return (self.pruned_count / self.total_units) if self.total_units > 0 else 0.0


@dataclass
class IBPBounds:
    """Provably sound IBP bounds and JumpReLU pruning masks for a FoldedVirtualGraph."""

    z_lb: Dict[int, torch.Tensor]                      # i (0..L-1) -> [k_i]
    z_ub: Dict[int, torch.Tensor]                      # i (0..L-1) -> [k_i]
    pre_lb: Dict[int, torch.Tensor]                    # j (1..L-1) -> [k_j]
    pre_ub: Dict[int, torch.Tensor]                    # j (1..L-1) -> [k_j]
    status: Dict[int, Tuple[JumpReLUStatus, ...]]      # j (1..L-1) -> length k_j tuple
    logits_lb: torch.Tensor                            # [n_out]
    logits_ub: torch.Tensor                            # [n_out]
    margin_lower_bound: float
    margin_upper_bound: float
    pruning_stats: PruningStats

    def is_ibp_certified_unsat(self, violation_threshold: float) -> bool:
        return self.margin_upper_bound < violation_threshold


def propagate_ibp_bounds(
    folded: FoldedVirtualGraph,
    z0_lb: torch.Tensor,
    z0_ub: torch.Tensor,
    rounding_pad: float = 1e-12,
) -> IBPBounds:
    """Computes provably sound IBP bounds and static JumpReLU pruning masks.

    Applies outward `rounding_pad` BEFORE classifying DEAD/ACTIVE so IEEE-754 float64
    rounding can never erroneously prune a razor-edge crossing unit.
    """
    l0 = z0_lb.to(torch.float64).clone()
    u0 = z0_ub.to(torch.float64).clone()
    if l0.shape != (folded.k_per_layer[0],) or u0.shape != (folded.k_per_layer[0],):
        raise ValueError(
            f"Expected z0 bounds shape ({folded.k_per_layer[0]},), got {tuple(l0.shape)} / {tuple(u0.shape)}."
        )
    if bool((l0 > u0 + 1e-15).any().item()):
        raise ValueError("Infeasible input box: found z0_lb[i] > z0_ub[i].")
    u0 = torch.maximum(l0, u0)

    z_lb: Dict[int, torch.Tensor] = {0: l0}
    z_ub: Dict[int, torch.Tensor] = {0: u0}
    pre_lb: Dict[int, torch.Tensor] = {}
    pre_ub: Dict[int, torch.Tensor] = {}
    status_map: Dict[int, Tuple[JumpReLUStatus, ...]] = {}

    dead_cnt = 0
    active_cnt = 0
    crossing_cnt = 0

    for j in range(1, folded.n_layers):
        k_j = folded.k_per_layer[j]
        lo = folded.b_fold[j].clone()
        hi = folded.b_fold[j].clone()
        for i in range(j):
            w = folded.W_fold[(i, j)]
            w_pos = w.clamp(min=0.0)
            w_neg = w.clamp(max=0.0)
            lo = lo + w_pos @ z_lb[i] + w_neg @ z_ub[i]
            hi = hi + w_pos @ z_ub[i] + w_neg @ z_lb[i]

        # Outward rounding guard strictly before DEAD/ACTIVE pruning classification
        lo = lo - rounding_pad
        hi = hi + rounding_pad
        pre_lb[j] = lo
        pre_ub[j] = hi

        th_j = folded.theta[j]
        out_lo = torch.empty(k_j, dtype=torch.float64)
        out_hi = torch.empty(k_j, dtype=torch.float64)
        st_list = []

        for r in range(k_j):
            lr = float(lo[r].item())
            ur = float(hi[r].item())
            tr = float(th_j[r].item())
            if ur <= tr:
                # Provably DEAD: JumpReLU(x, theta) == 0 everywhere on [lr, ur]
                st_list.append(JumpReLUStatus.DEAD)
                out_lo[r] = 0.0
                out_hi[r] = 0.0
                dead_cnt += 1
            elif lr > tr:
                # Provably ACTIVE: JumpReLU(x, theta) == x everywhere on [lr, ur]
                st_list.append(JumpReLUStatus.ACTIVE)
                out_lo[r] = lr
                out_hi[r] = ur
                active_cnt += 1
            else:
                # CROSSING: lr <= theta < ur -> hull of {0} U (theta, ur]
                st_list.append(JumpReLUStatus.CROSSING)
                out_lo[r] = min(0.0, tr)
                out_hi[r] = max(0.0, ur)
                crossing_cnt += 1

        status_map[j] = tuple(st_list)
        z_lb[j] = out_lo
        z_ub[j] = out_hi

    # Output logits interval bounds (skipping dead source features automatically via z_lb=z_ub=0)
    logits_lo = folded.b_out.clone()
    logits_hi = folded.b_out.clone()
    for i in range(folded.n_layers):
        wo = folded.W_out[i]
        wp = wo.clamp(min=0.0)
        wn = wo.clamp(max=0.0)
        logits_lo = logits_lo + wp @ z_lb[i] + wn @ z_ub[i]
        logits_hi = logits_hi + wp @ z_ub[i] + wn @ z_lb[i]
    logits_lo = logits_lo - rounding_pad
    logits_hi = logits_hi + rounding_pad

    u_idx = list(folded.unsafe_idx)
    s_idx = list(folded.safe_idx)
    margin_ub = float(logits_hi[u_idx].max().item() - logits_lo[s_idx].max().item())
    margin_lb = float(logits_lo[u_idx].max().item() - logits_hi[s_idx].max().item())

    stats = PruningStats(
        total_units=dead_cnt + active_cnt + crossing_cnt,
        dead_count=dead_cnt,
        active_count=active_cnt,
        crossing_count=crossing_cnt,
    )
    return IBPBounds(
        z_lb=z_lb,
        z_ub=z_ub,
        pre_lb=pre_lb,
        pre_ub=pre_ub,
        status=status_map,
        logits_lb=logits_lo,
        logits_ub=logits_hi,
        margin_lower_bound=margin_lb,
        margin_upper_bound=margin_ub,
        pruning_stats=stats,
    )
