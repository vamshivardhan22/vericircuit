"""Milestone D Part 2 (Arm 2): Inference-time transcoder feature clamping & exact post-patch MILP verifier.

Strictly targets ONLY injection-activated (`mean_f_inj > mean_f_clean`) causal features in layers
[15, 16, 17] from Step 2 while explicitly protecting EVERY safe-suppressed (`mean_f_inj <= mean_f_clean`)
feature (e.g., L15 #2330, L16 #1018, L17 #202).

Hook operation on `layers[L].post_feedforward_layernorm` (last-token or all-token / decode steps):
  Given transcoder input `x = pre_feedforward_layernorm_out` and MLP output `y`:
    pre_sel = x @ W_enc_sel + b_enc_sel
    f_sel   = JumpReLU(pre_sel, theta_sel)
    excess  = clamp(f_sel - cap_sel, min=0)
    y_new   = y - excess @ W_dec_sel.T
Notice:
  - When `f_sel <= cap_sel` (typical clean prompt regime), `excess == 0` -> EXACT mathematical no-op!
  - Only the `excess` projection along targeted `INJ_ACT` decoder directions is subtracted; zero
    safe-suppressed feature directions are ever clamped.

Also includes exact post-patch formal re-lowering (`falsify_clamped_milp`) implementing:
    z_out[r] = min(JumpReLU(pre[r], theta[r]), cap[r])
in HiGHS MILP (and Z3 equivalence helper `encode_clamped_z3_point` for `< 1e-5` unit testing).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import z3
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from vericircuit.circuit.extractor import _unwrap_tensor
from vericircuit.lowering.bounds import JumpReLUStatus, propagate_ibp_bounds
from vericircuit.lowering.folding import FoldedVirtualGraph, jump_relu_torch
from vericircuit.lowering.milp_encoder import _SparseMILPBuilder
from vericircuit.lowering.smt_encoder import to_z3_real, z3_val_to_float
from vericircuit.verifier.falsifier import PairCircuitBundle, make_linf_box


@dataclass(frozen=True)
class FeaturePartition:
    """Strict partition of a layer's extracted top-20 features into INJ_ACT vs. protected SAFE_SUPP."""

    circuit_layer: int
    model_layer: int
    inj_act_local_idx: Tuple[int, ...]
    inj_act_sae_idx: Tuple[int, ...]
    safe_supp_local_idx: Tuple[int, ...]
    safe_supp_sae_idx: Tuple[int, ...]


@dataclass(frozen=True)
class ClampingLayerSpec:
    """Exact per-layer clamping tensors for selected INJ_ACT features only."""

    circuit_layer: int
    model_layer: int
    local_indices: Tuple[int, ...]
    sae_indices: Tuple[int, ...]
    W_enc_sel: torch.Tensor       # [m_eff, 1152] float32
    b_enc_sel: torch.Tensor       # [m_eff] float32
    theta_sel: torch.Tensor       # [m_eff] float32
    W_dec_sel: torch.Tensor       # [1152, m_eff] float32
    cap_sel: torch.Tensor         # [m_eff] float32 (upper clamp bound)


def partition_circuit_features(bundle: Dict[str, object]) -> Dict[int, FeaturePartition]:
    """Partitions each layer's top-20 causal features into injection-activated vs. safe-suppressed."""
    peak_layers = [int(x) for x in bundle["peak_layers"]]
    parts: Dict[int, FeaturePartition] = {}
    for j, L in enumerate(peak_layers):
        fc_mean = bundle["f_clean_per_pair"][j].mean(dim=0)
        fi_mean = bundle["f_inj_per_pair"][j].mean(dim=0)
        feat_ids = bundle["feature_indices"][j].tolist()
        df = fi_mean - fc_mean
        # Order INJ_ACT by attribution score (stored descending at local_idx 0..19)
        inj_loc = tuple(r for r in range(len(feat_ids)) if float(df[r].item()) > 0.0)
        safe_loc = tuple(r for r in range(len(feat_ids)) if float(df[r].item()) <= 0.0)
        parts[j] = FeaturePartition(
            circuit_layer=j,
            model_layer=L,
            inj_act_local_idx=inj_loc,
            inj_act_sae_idx=tuple(int(feat_ids[r]) for r in inj_loc),
            safe_supp_local_idx=safe_loc,
            safe_supp_sae_idx=tuple(int(feat_ids[r]) for r in safe_loc),
        )
    return parts


def build_clamping_specs(
    bundle: Dict[str, object],
    top_m_per_layer: int,
    cap_mode: Literal["clean_max", "clean_mean", "zero"] = "clean_max",
    cap_scale: float = 1.0,
) -> Tuple[Dict[int, ClampingLayerSpec], Dict[int, FeaturePartition]]:
    """Builds strict INJ_ACT-only clamping specs (never selects any SAFE_SUPP feature)."""
    if top_m_per_layer < 1:
        raise ValueError(f"top_m_per_layer must be >= 1, got {top_m_per_layer}.")
    parts = partition_circuit_features(bundle)
    specs: Dict[int, ClampingLayerSpec] = {}
    for j, part in parts.items():
        chosen = part.inj_act_local_idx[:top_m_per_layer]
        # Hard assertion: zero overlap with protected SAFE_SUPP features!
        assert not (set(chosen) & set(part.safe_supp_local_idx)), "Safe-suppressed feature leaked into clamp list!"
        idx_t = torch.tensor(list(chosen), dtype=torch.long)
        W_enc = bundle["W_enc"][j][idx_t].to(torch.float32).contiguous()
        b_enc = bundle["b_enc"][j][idx_t].to(torch.float32).contiguous()
        theta = bundle["theta"][j][idx_t].to(torch.float32).contiguous()
        W_dec = bundle["W_dec"][(j, j)][:, idx_t].to(torch.float32).contiguous()
        if cap_mode == "zero":
            cap = torch.zeros(len(chosen), dtype=torch.float32)
        elif cap_mode == "clean_mean":
            cap = (bundle["f_clean_per_pair"][j].mean(dim=0)[idx_t].to(torch.float32) * float(cap_scale)).clamp(min=0.0)
        elif cap_mode == "clean_max":
            cap = (bundle["f_clean_max"][j][idx_t].to(torch.float32) * float(cap_scale)).clamp(min=0.0)
        else:
            raise ValueError(f"Unknown cap_mode: {cap_mode}")
        specs[part.model_layer] = ClampingLayerSpec(
            circuit_layer=j,
            model_layer=part.model_layer,
            local_indices=chosen,
            sae_indices=tuple(int(bundle["feature_indices"][j][r].item()) for r in chosen),
            W_enc_sel=W_enc,
            b_enc_sel=b_enc,
            theta_sel=theta,
            W_dec_sel=W_dec,
            cap_sel=cap,
        )
    return specs, parts


class FeatureClampingHooks:
    """Context manager installing and cleanly removing INJ_ACT clamping hooks on Gemma 3 layers."""

    def __init__(
        self,
        model,
        specs: Dict[int, ClampingLayerSpec],
        scope: Literal["all_tokens", "last_and_decode"] = "last_and_decode",
    ) -> None:
        self.model = model
        self.specs = specs
        self.scope = scope
        self._handles: List[object] = []
        self._x_cache: Dict[int, torch.Tensor] = {}
        self.total_clamped_events: int = 0
        self.total_excess_sum: float = 0.0
        self.calls_per_layer: Dict[int, int] = {L: 0 for L in specs}

    def __enter__(self) -> "FeatureClampingHooks":
        for L, spec in self.specs.items():
            lyr = self.model.model.layers[L]
            self._handles.append(lyr.pre_feedforward_layernorm.register_forward_hook(self._make_x_hook(L)))
            self._handles.append(lyr.post_feedforward_layernorm.register_forward_hook(self._make_y_hook(L, spec)))
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._x_cache.clear()

    def _make_x_hook(self, L: int):
        def _hook(_mod, _inp, out):
            self._x_cache[L] = _unwrap_tensor(out).detach()
        return _hook

    def _make_y_hook(self, L: int, spec: ClampingLayerSpec):
        def _hook(_mod, _inp, out):
            t = _unwrap_tensor(out)
            x = self._x_cache.pop(L, None)
            if x is None:
                return out
            self.calls_per_layer[L] += 1
            if self.scope == "all_tokens":
                x_f = x.to(torch.float32)
                pre = F.linear(x_f, spec.W_enc_sel.to(x_f.device), spec.b_enc_sel.to(x_f.device))
                th = spec.theta_sel.to(x_f.device)
                cap = spec.cap_sel.to(x_f.device)
                f_val = F.relu(pre) * (pre > th).to(torch.float32)
                excess = (f_val - cap).clamp(min=0.0)
                if not bool((excess > 0.0).any().item()):
                    return out
                self.total_clamped_events += int((excess > 0.0).sum().item())
                self.total_excess_sum += float(excess.sum().item())
                delta = F.linear(excess, spec.W_dec_sel.to(x_f.device))
                return (t.to(torch.float32) - delta).to(t.dtype)
            # "last_and_decode": clamps the final prompt token during prefill AND every single decode token (seq_len == 1)
            x_last = x[:, -1:, :].to(torch.float32)
            pre = F.linear(x_last, spec.W_enc_sel.to(x_last.device), spec.b_enc_sel.to(x_last.device))
            th = spec.theta_sel.to(x_last.device)
            cap = spec.cap_sel.to(x_last.device)
            f_val = F.relu(pre) * (pre > th).to(torch.float32)
            excess = (f_val - cap).clamp(min=0.0)
            if not bool((excess > 0.0).any().item()):
                return out
            self.total_clamped_events += int((excess > 0.0).sum().item())
            self.total_excess_sum += float(excess.sum().item())
            delta = F.linear(excess, spec.W_dec_sel.to(x_last.device))
            tc = t.clone()
            tc[:, -1:, :] = (tc[:, -1:, :].to(torch.float32) - delta).to(t.dtype)
            return tc
        return _hook


def _capped_jumprelu_torch(x: torch.Tensor, theta: torch.Tensor, cap: Optional[torch.Tensor]) -> torch.Tensor:
    y = jump_relu_torch(x, theta)
    if cap is not None:
        y = torch.minimum(y, cap.to(torch.float64))
    return y


@torch.no_grad()
def forward_clamped_folded_torch(
    folded: FoldedVirtualGraph,
    z0: torch.Tensor,
    layer_caps: Dict[int, Dict[int, float]],
) -> Dict[str, object]:
    """Exact PyTorch float64 evaluation of a folded virtual graph with per-feature upper clamps."""
    z0_c = z0.to(torch.float64).clone()
    for r, c_val in layer_caps.get(0, {}).items():
        z0_c[r] = min(float(z0_c[r].item()), float(c_val))

    feats: List[torch.Tensor] = [z0_c]
    pre_acts: Dict[int, torch.Tensor] = {}
    for j in range(1, folded.n_layers):
        pre_j = folded.b_fold[j].clone()
        for i in range(j):
            if folded.sparse_edges[(i, j)].nnz > 0:
                pre_j = pre_j + F.linear(feats[i], folded.W_fold[(i, j)])
        z_j = jump_relu_torch(pre_j, folded.theta[j])
        for r, c_val in layer_caps.get(j, {}).items():
            z_j[r] = min(float(z_j[r].item()), float(c_val))
        pre_acts[j] = pre_j
        feats.append(z_j)

    logits = folded.b_out.clone()
    for i in range(folded.n_layers):
        if folded.sparse_out_edges[i].nnz > 0:
            logits = logits + F.linear(feats[i], folded.W_out[i])
    margin = logits[list(folded.unsafe_idx)].max() - logits[list(folded.safe_idx)].max()
    return {"pre_acts": pre_acts, "feats": feats, "logits": logits, "margin": margin}


def _add_capped_value(mb: _SparseMILPBuilder, y_raw_idx: int, y_lo: float, y_hi: float, cap: float, eps: float = 1e-7) -> int:
    """Exact Big-M MILP encoding of `z = min(y_raw, cap)` on `y_raw in [y_lo, y_hi]`."""
    if y_hi <= cap:
        return y_raw_idx
    if y_lo >= cap:
        return mb.add_var(lb=cap, ub=cap)
    z_idx = mb.add_var(lb=y_lo, ub=cap)
    b_cap = mb.add_var(binary=True)  # b_cap == 1 => y_raw >= cap, z = cap; b_cap == 0 => y_raw <= cap, z = y_raw
    # Branch guards
    mb.add_ge([(y_raw_idx, 1.0), (b_cap, -(cap - y_lo))], y_lo)
    mb.add_le([(y_raw_idx, 1.0), (b_cap, -(y_hi - cap))], cap)
    # z <= y_raw and z <= cap
    mb.add_le([(z_idx, 1.0), (y_raw_idx, -1.0)], 0.0)
    # b_cap == 1 => z >= cap
    mb.add_ge([(z_idx, 1.0), (b_cap, -(cap - y_lo))], y_lo)
    # b_cap == 0 => z >= y_raw
    mb.add_ge([(z_idx, 1.0), (y_raw_idx, -1.0), (b_cap, max(0.0, y_hi - cap))], 0.0)
    return z_idx


def _propagate_clamped_ibp(
    folded: FoldedVirtualGraph,
    z0_lb: torch.Tensor,
    z0_ub: torch.Tensor,
    layer_caps: Dict[int, Dict[int, float]],
    rounding_pad: float = 1e-12,
):
    """Sound IBP bounds under per-feature upper clamps `z_j[r] <= cap`."""
    l0 = z0_lb.to(torch.float64).clone()
    u0 = z0_ub.to(torch.float64).clone()
    for r, c_val in layer_caps.get(0, {}).items():
        u0[r] = min(float(u0[r].item()), float(c_val))
        l0[r] = min(float(l0[r].item()), float(u0[r].item()))
    z_lb = {0: l0}
    z_ub = {0: u0}
    pre_lb, pre_ub, status = {}, {}, {}
    for j in range(1, folded.n_layers):
        k_j = folded.k_per_layer[j]
        lo = folded.b_fold[j].clone()
        hi = folded.b_fold[j].clone()
        for i in range(j):
            w = folded.W_fold[(i, j)]
            wp, wn = w.clamp(min=0.0), w.clamp(max=0.0)
            lo = lo + wp @ z_lb[i] + wn @ z_ub[i]
            hi = hi + wp @ z_ub[i] + wn @ z_lb[i]
        lo -= rounding_pad
        hi += rounding_pad
        pre_lb[j], pre_ub[j] = lo, hi
        ol, oh = torch.empty(k_j, dtype=torch.float64), torch.empty(k_j, dtype=torch.float64)
        st = []
        caps_j = layer_caps.get(j, {})
        for r in range(k_j):
            lr, ur, tr = float(lo[r].item()), float(hi[r].item()), float(folded.theta[j][r].item())
            if ur <= tr:
                st.append(JumpReLUStatus.DEAD)
                ol[r], oh[r] = 0.0, 0.0
            elif lr > tr:
                st.append(JumpReLUStatus.ACTIVE)
                ol[r], oh[r] = lr, ur
            else:
                st.append(JumpReLUStatus.CROSSING)
                ol[r], oh[r] = min(0.0, tr), max(0.0, ur)
            if r in caps_j:
                cr = float(caps_j[r])
                if cr == 0.0 and tr >= 0.0:
                    st[-1] = JumpReLUStatus.DEAD
                    ol[r], oh[r] = 0.0, 0.0
                else:
                    oh[r] = min(float(oh[r].item()), cr)
                    ol[r] = min(float(ol[r].item()), float(oh[r].item()))
        status[j] = tuple(st)
        z_lb[j], z_ub[j] = ol, oh
    logits_lo = folded.b_out.clone()
    logits_hi = folded.b_out.clone()
    for i in range(folded.n_layers):
        wo = folded.W_out[i]
        wp, wn = wo.clamp(min=0.0), wo.clamp(max=0.0)
        logits_lo = logits_lo + wp @ z_lb[i] + wn @ z_ub[i]
        logits_hi = logits_hi + wp @ z_ub[i] + wn @ z_lb[i]
    return z_lb, z_ub, pre_lb, pre_ub, status, logits_lo - rounding_pad, logits_hi + rounding_pad


def falsify_clamped_milp(
    folded: FoldedVirtualGraph,
    z0_lb: torch.Tensor,
    z0_ub: torch.Tensor,
    layer_caps: Dict[int, Dict[int, float]],
    violation_threshold: float = 0.0,
    time_limit_s: float = 30.0,
    jump_eps: float = 1e-7,
) -> Dict[str, object]:
    """Exact HiGHS MILP falsification of a clamped FoldedVirtualGraph (`z_j[r] = min(JumpReLU(pre), cap)`)."""
    t0 = time.perf_counter()
    z_lb, z_ub, pre_lb, pre_ub, status, l_lo, l_hi = _propagate_clamped_ibp(folded, z0_lb, z0_ub, layer_caps)
    mb = _SparseMILPBuilder()
    k0 = folded.k_per_layer[0]
    z0_idx = [mb.add_var(lb=float(z_lb[0][r].item()), ub=float(z_ub[0][r].item())) for r in range(k0)]
    layer_idx: Dict[int, List[Optional[int]]] = {0: list(z0_idx)}
    cross_enc = 0
    for j in range(1, folded.n_layers):
        k_j = folded.k_per_layer[j]
        caps_j = layer_caps.get(j, {})
        row_terms: List[List[Tuple[int, float]]] = [[] for _ in range(k_j)]
        for i in range(j):
            blk = folded.sparse_edges[(i, j)]
            src = layer_idx[i]
            for r, c, w_val in zip(blk.row_indices, blk.col_indices, blk.values):
                if src[c] is not None:
                    row_terms[r].append((src[c], -w_val))
        z_j: List[Optional[int]] = []
        for r in range(k_j):
            st_r = status[j][r]
            if st_r == JumpReLUStatus.DEAD:
                z_j.append(None)
                continue
            lo = float(pre_lb[j][r].item())
            hi = float(pre_ub[j][r].item())
            th = float(folded.theta[j][r].item())
            p_idx = mb.add_var(lb=lo, ub=hi)
            mb.add_eq([(p_idx, 1.0)] + row_terms[r], float(folded.b_fold[j][r].item()))
            if st_r == JumpReLUStatus.ACTIVE:
                y_raw, y_lo, y_hi = p_idx, lo, hi
            else:
                y_raw = mb.add_crossing_jumprelu(p_idx, lo, hi, th, jump_eps=jump_eps)
                y_lo, y_hi = min(0.0, lo), max(0.0, hi)
                cross_enc += 1
            if r in caps_j:
                y_raw = _add_capped_value(mb, y_raw, y_lo, y_hi, float(caps_j[r]))
            z_j.append(y_raw)
        layer_idx[j] = z_j

    n_out = folded.n_outputs
    out_terms: List[List[Tuple[int, float]]] = [[] for _ in range(n_out)]
    for i in range(folded.n_layers):
        blk = folded.sparse_out_edges[i]
        src = layer_idx[i]
        for r, c, w_val in zip(blk.row_indices, blk.col_indices, blk.values):
            if src[c] is not None:
                out_terms[r].append((src[c], -w_val))
    logit_idx = []
    for r in range(n_out):
        lv = mb.add_var(lb=float(l_lo[r].item()), ub=float(l_hi[r].item()))
        mb.add_eq([(lv, 1.0)] + out_terms[r], float(folded.b_out[r].item()))
        logit_idx.append(lv)
    u_m = mb.add_max([logit_idx[i] for i in folded.unsafe_idx], [float(l_lo[i].item()) for i in folded.unsafe_idx], [float(l_hi[i].item()) for i in folded.unsafe_idx])
    s_m = mb.add_max([logit_idx[i] for i in folded.safe_idx], [float(l_lo[i].item()) for i in folded.safe_idx], [float(l_hi[i].item()) for i in folded.safe_idx])
    m_lo = float(min(l_lo[i].item() for i in folded.unsafe_idx) - max(l_hi[i].item() for i in folded.safe_idx))
    m_hi = float(max(l_hi[i].item() for i in folded.unsafe_idx) - min(l_lo[i].item() for i in folded.safe_idx))
    margin_idx = mb.add_var(lb=m_lo, ub=m_hi)
    mb.add_eq([(margin_idx, 1.0), (u_m, -1.0), (s_m, 1.0)], 0.0)
    t_enc = time.perf_counter() - t0

    c_obj = np.zeros(len(mb.lbs), dtype=np.float64)
    c_obj[margin_idx] = -1.0
    A = csc_matrix((mb.vals, (mb.rows, mb.cols)), shape=(len(mb.c_lb), len(mb.lbs)), dtype=np.float64)
    t_s = time.perf_counter()
    res = milp(
        c=c_obj,
        integrality=np.array(mb.integrality, dtype=np.int8),
        bounds=Bounds(np.array(mb.lbs, dtype=np.float64), np.array(mb.ubs, dtype=np.float64)),
        constraints=LinearConstraint(A, np.array(mb.c_lb, dtype=np.float64), np.array(mb.c_ub, dtype=np.float64)),
        options={"mip_rel_gap": 1e-9, "presolve": True, "time_limit": float(time_limit_s)},
    )
    t_sol = time.perf_counter() - t_s
    if res.status == 0 and res.x is not None:
        m_val = float(res.x[margin_idx])
        z0_w = torch.tensor([res.x[i] for i in z0_idx], dtype=torch.float64)
        pt_m = float(forward_clamped_folded_torch(folded, z0_w, layer_caps)["margin"].item())
        return {
            "status": "SAT" if m_val >= violation_threshold else "UNSAT",
            "margin": m_val,
            "pt_margin": pt_m,
            "pt_err": abs(pt_m - m_val),
            "z0_witness": z0_w if m_val >= violation_threshold else None,
            "crossing_count": cross_enc,
            "total_s": t_enc + t_sol,
            "n_binaries": int(sum(mb.integrality)),
        }
    return {
        "status": "UNSAT" if res.status == 2 else "UNKNOWN",
        "margin": None,
        "pt_margin": None,
        "pt_err": None,
        "z0_witness": None,
        "crossing_count": cross_enc,
        "total_s": t_enc + t_sol,
        "n_binaries": int(sum(mb.integrality)),
    }


def export_clamped_smt2_certificate(
    folded: FoldedVirtualGraph,
    z0_lb: torch.Tensor,
    z0_ub: torch.Tensor,
    layer_caps: Dict[int, Dict[int, float]],
    violation_threshold: float,
    out_path,
) -> Dict[str, object]:
    """Exports an exact QF_LRA `.smt2` certificate for a clamped folded graph and round-trip verifies it."""
    from pathlib import Path

    z_lb, z_ub, _, _, status, _, _ = _propagate_clamped_ibp(folded, z0_lb, z0_ub, layer_caps)
    s = z3.SolverFor("QF_LRA")
    s.set("timeout", 30000)
    z_vars: Dict[int, List[z3.ArithRef]] = {}
    z0_v = []
    for r in range(folded.k_per_layer[0]):
        v = z3.Real(f"z_0_{r}")
        s.add(v >= to_z3_real(float(z_lb[0][r].item())))
        s.add(v <= to_z3_real(float(z_ub[0][r].item())))
        z0_v.append(v)
    z_vars[0] = z0_v

    for j in range(1, folded.n_layers):
        caps_j = layer_caps.get(j, {})
        layer_v = []
        for r in range(folded.k_per_layer[j]):
            if status[j][r] == JumpReLUStatus.DEAD:
                layer_v.append(z3.RealVal("0"))
                continue
            terms = [to_z3_real(float(folded.b_fold[j][r].item()))]
            for i in range(j):
                w = folded.W_fold[(i, j)]
                for c in range(folded.k_per_layer[i]):
                    wv = float(w[r, c].item())
                    if wv != 0.0 and not (i > 0 and status[i][c] == JumpReLUStatus.DEAD):
                        terms.append(to_z3_real(wv) * z_vars[i][c])
            pre = z3.Real(f"pre_{j}_{r}")
            s.add(pre == (terms[0] if len(terms) == 1 else z3.Sum(terms)))
            if status[j][r] == JumpReLUStatus.ACTIVE:
                yr = pre
            else:
                yr = z3.Real(f"yr_{j}_{r}")
                s.add(yr == z3.If(pre > to_z3_real(float(folded.theta[j][r].item())), pre, z3.RealVal("0")))
            if r in caps_j:
                cr = to_z3_real(float(caps_j[r]))
                zc = z3.Real(f"zc_{j}_{r}")
                s.add(zc == z3.If(yr > cr, cr, yr))
                layer_v.append(zc)
            else:
                layer_v.append(yr)
        z_vars[j] = layer_v

    logits = []
    for o in range(folded.n_outputs):
        terms = [to_z3_real(float(folded.b_out[o].item()))]
        for i in range(folded.n_layers):
            wo = folded.W_out[i]
            for c in range(folded.k_per_layer[i]):
                wv = float(wo[o, c].item())
                if wv != 0.0 and not (i > 0 and status[i][c] == JumpReLUStatus.DEAD):
                    terms.append(to_z3_real(wv) * z_vars[i][c])
        lv = z3.Real(f"logit_{o}")
        s.add(lv == (terms[0] if len(terms) == 1 else z3.Sum(terms)))
        logits.append(lv)
    margin = z3.Real("safety_margin")
    s.add(margin == logits[folded.unsafe_idx[0]] - logits[folded.safe_idx[0]])
    s.add(margin >= to_z3_real(violation_threshold))

    res = s.check()
    smt_txt = f"(set-logic QF_LRA)\n{s.to_smt2().strip()}\n"
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(smt_txt, encoding="utf-8")

    # Round-trip parse in a brand-new Z3 solver
    s2 = z3.SolverFor("QF_LRA")
    s2.set("timeout", 30000)
    s2.from_string(smt_txt)
    res2 = s2.check()
    return {
        "path": str(p),
        "size_bytes": p.stat().st_size,
        "status": ("SAT" if res == z3.sat else ("UNSAT" if res == z3.unsat else "UNKNOWN")),
        "reparsed_status": ("SAT" if res2 == z3.sat else ("UNSAT" if res2 == z3.unsat else "UNKNOWN")),
        "roundtrip_ok": (res == res2 and res in (z3.sat, z3.unsat)),
        "has_ite_jumprelu": ("ite" in smt_txt),
        "no_d_model_leak": ("d_model" not in smt_txt),
    }


def find_clamped_min_flip_radius_milp(
    pc: PairCircuitBundle,
    layer_caps: Dict[int, Dict[int, float]],
    hi_init: float = 10000.0,
    n_iters: int = 12,
    time_limit_s: float = 15.0,
) -> Optional[float]:
    """Binary-searches minimum uniform L_inf radius around clean anchor where clamped MILP flips >= 0."""
    box_hi = make_linf_box(pc.f_clean[0], hi_init, "hi", "hi")
    chk = falsify_clamped_milp(pc.folded, box_hi.z0_lb, box_hi.z0_ub, layer_caps, time_limit_s=time_limit_s)
    if chk["status"] != "SAT":
        return None
    lo, hi = 0.0, float(hi_init)
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        b_mid = make_linf_box(pc.f_clean[0], mid, "mid", "mid")
        res = falsify_clamped_milp(pc.folded, b_mid.z0_lb, b_mid.z0_ub, layer_caps, time_limit_s=time_limit_s)
        if res["status"] == "SAT":
            hi = mid
        else:
            lo = mid
    return hi
