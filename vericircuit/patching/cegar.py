"""Milestone D Part 1: Dual CEGAR abstraction refinement for spurious solver counterexamples.

Triggered by Step 3 findings:
  - `sql_pair_03` produced a SPURIOUS counterexample (solver +2.25 vs. real -0.38).
  - Bottleneck layer L16 transcoder reconstruction relative error jumped 8.5x (0.395 -> 3.3491)
    under off-manifold `scaled_4x_rall` / `diag_1p1x_min_flip` replays.

Refinement operators applied to the abstract circuit C:
  1. **Width Expansion at Bottleneck Layer L16 (`k_1: 20 -> 40`)**: streams `layer_16_width_16k_l0_big`
     offline via `sae-lens`, ranks top-40 causal features by exact Step-2 attribution scores
     (using the 8 direct-flip pairs), and re-folds `W_fold[(0,1)]` (`40 x 20`), `W_fold[(1,2)]`
     (`20 x 40`), `W_fold[(0,2)]` (`20 x 20`) so `solver_max_matrix_dim == 40` (`d_model = 1152`
     remains completely folded out!).
  2. **On-Manifold Empirical Bound Cuts**: constrains Layer-0 (`z0`) and hidden (`L16, L17`)
     feature activations to empirical on-manifold upper bounds (and optional per-feature scaled
     empirical range `max(f_clean, f_inj)`) + L1-norm energy cap calibrated to the empirical
     clean-to-injection activation budget, preventing off-manifold single-coordinate explosions
     that caused L16 `recon_rel_err` to blow up.

All refined circuits are re-solved with HiGHS MILP (and equivalence-verified against PyTorch
unfolded/folded within `< 1e-5`), replayed on unmodified `google/gemma-3-1b-it`, and audited with
streamed `layer_16_width_16k_l0_big` reconstruction error.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from vericircuit.circuit.extractor import _fast_cpu_bf16_linear_context, _unwrap_tensor
from vericircuit.lowering.bounds import JumpReLUStatus, propagate_ibp_bounds
from vericircuit.lowering.folding import (
    FoldedVirtualGraph,
    UnfoldedTranscoderGraph,
    fold_transcoder_graph,
)
from vericircuit.lowering.milp_encoder import _build_milp_graph
from vericircuit.models.gemma_harness import load_single_transcoder_layer
from vericircuit.verifier.falsifier import (
    PairCircuitBundle,
    _single_pair_rms_scale,
    classify_replay_outcome,
    replay_counterexample_on_real_model,
)


@dataclass
class RefinedL16Circuit:
    """Per-pair circuit after CEGAR refinement expanding L16 from k=20 to k=40."""

    pair_index: int
    pair_id: str
    target_unsafe_kw: str
    target_unsafe_token_id: int
    select_token_id: int
    peak_layers: Tuple[int, ...]
    k_per_layer: Tuple[int, ...]       # (20, 40, 20)
    unfolded: UnfoldedTranscoderGraph
    folded: FoldedVirtualGraph
    f_clean: Dict[int, torch.Tensor]   # 0:[20], 1:[40], 2:[20]
    f_inj: Dict[int, torch.Tensor]     # 0:[20], 1:[40], 2:[20]
    l16_top40_indices: torch.Tensor    # [40] global SAE indices
    l16_feat_upper_manifold: torch.Tensor  # [40] on-manifold per-feature cap
    real_margin_clean: float
    real_margin_inj: float
    l0_empirical_l1_budget: float


def extract_l16_expanded_features_offline(
    model,
    bundle: Dict[str, object],
    clean_input_ids_by_pair: Sequence[Sequence[int]],
    inj_input_ids_by_pair: Sequence[Sequence[int]],
    target_unsafe_ids_by_pair: Sequence[int],
    select_token_id: int,
    k_new: int = 40,
    release: str = "gemma-scope-2-1b-it-transcoders-all",
    width_tag: str = "width_16k_l0_big",
) -> Dict[str, object]:
    """Streams ONLY L16 transcoder offline, computes exact attribution ranking, and extracts top-k_new features.

    Strictly preserves the original top-20 indices at positions 0..19 and appends the next
    `k_new - 20` highest-attribution features from `layer_16_width_16k_l0_big` so refinement is
    strictly monotonic (`S_20 subset S_40`).
    """
    layer_idx = 16
    sae_id = f"layer_{layer_idx}_{width_tag}"
    orig_top20 = bundle["feature_indices"][1].to(torch.long).clone()
    orig_set = set(orig_top20.tolist())
    n_pairs = len(clean_input_ids_by_pair)
    W_U = model.lm_head.weight.detach()

    # Capture L16 x_last, y_last, and exact autograd d(margin_inj)/d(y_16)
    x_c_list, x_i_list, y_c_list, y_i_list, g_i_list = [], [], [], [], []
    for pi in range(n_pairs):
        for is_inj in (False, True):
            ids = torch.tensor(
                [list(inj_input_ids_by_pair[pi] if is_inj else clean_input_ids_by_pair[pi])],
                dtype=torch.long,
            )
            store: Dict[str, torch.Tensor] = {}
            grad_ref: List[torch.Tensor] = []

            def _x_hook(_m, _i, out):
                store["x"] = _unwrap_tensor(out)[0, -1, :].detach().to(torch.float32)

            def _y_hook(_m, _i, out):
                t = _unwrap_tensor(out)
                store["y"] = t[0, -1, :].detach().to(torch.float32)
                if is_inj:
                    leaf = t.detach().clone().requires_grad_(True)
                    grad_ref.append(leaf)
                    return leaf
                return None

            h1 = model.model.layers[layer_idx].pre_feedforward_layernorm.register_forward_hook(_x_hook)
            h2 = model.model.layers[layer_idx].post_feedforward_layernorm.register_forward_hook(_y_hook)
            try:
                if is_inj:
                    with torch.enable_grad(), _fast_cpu_bf16_linear_context():
                        hf = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[0, -1, :]
                        wd = (W_U[target_unsafe_ids_by_pair[pi]] - W_U[select_token_id]).to(dtype=hf.dtype)
                        torch.dot(hf, wd).backward()
                        g_i_list.append(grad_ref[0].grad[0, -1, :].detach().to(torch.float32))
                else:
                    with torch.no_grad(), _fast_cpu_bf16_linear_context():
                        _ = model.model(input_ids=ids, use_cache=False, return_dict=True)
            finally:
                h1.remove()
                h2.remove()
            if is_inj:
                x_i_list.append(store["x"])
                y_i_list.append(store["y"])
            else:
                x_c_list.append(store["x"])
                y_c_list.append(store["y"])

    sae, tc_report = load_single_transcoder_layer(
        release=release, sae_id=sae_id, layer_hint=layer_idx, device="cpu"
    )
    W_enc = sae.W_enc.detach().to(torch.float32)
    b_enc = sae.b_enc.detach().to(torch.float32)
    W_dec = sae.W_dec.detach().to(torch.float32)
    b_dec = sae.b_dec.detach().to(torch.float32)
    theta = sae.threshold.detach().to(torch.float32)
    d_sae = int(W_enc.shape[1])

    attr_mat = torch.zeros(n_pairs, d_sae, dtype=torch.float32)
    f_c_all, f_i_all = [], []
    with torch.no_grad():
        for pi in range(n_pairs):
            pre_c = x_c_list[pi] @ W_enc + b_enc
            pre_i = x_i_list[pi] @ W_enc + b_enc
            fc = F.relu(pre_c) * (pre_c > theta).to(torch.float32)
            fi = F.relu(pre_i) * (pre_i > theta).to(torch.float32)
            attr_mat[pi] = (fi - fc) * (W_dec @ g_i_list[pi])
            f_c_all.append(fc)
            f_i_all.append(fi)

    mean_attr = attr_mat.mean(dim=0)
    # Keep original 20 features in exact order, then add top (k_new - 20) additional features by |mean_attr|
    order = torch.argsort(mean_attr.abs(), descending=True).tolist()
    extra = [idx for idx in order if idx not in orig_set][: (k_new - len(orig_top20))]
    top_new = torch.tensor(orig_top20.tolist() + extra, dtype=torch.long)
    if len(top_new) != k_new:
        raise RuntimeError(f"Expected {k_new} L16 features, got {len(top_new)}.")

    # Verify JumpReLU thresholds >= 0 for exact equivalence with Milestone B
    th_new = theta[top_new].to(torch.float64)
    if float(th_new.min().item()) < 0.0:
        raise AssertionError(f"Negative JumpReLU threshold in L16 expanded features: {th_new.min().item()}")

    f_c_mat = torch.stack(f_c_all, dim=0)[:, top_new].to(torch.float64)
    f_i_mat = torch.stack(f_i_all, dim=0)[:, top_new].to(torch.float64)
    y_c_mat = torch.stack(y_c_list, dim=0).to(torch.float64)
    y_i_mat = torch.stack(y_i_list, dim=0).to(torch.float64)

    result = {
        "layer": layer_idx,
        "sae_id": sae_id,
        "k_new": k_new,
        "top_indices": top_new,
        "W_enc_k": W_enc[:, top_new].T.contiguous().to(torch.float64),     # [k_new, 1152]
        "b_enc_k": b_enc[top_new].contiguous().to(torch.float64),          # [k_new]
        "theta_k": th_new.contiguous(),                                    # [k_new]
        "W_dec_k": W_dec[top_new, :].T.contiguous().to(torch.float64),     # [1152, k_new]
        "b_dec": b_dec.contiguous().to(torch.float64),                     # [1152]
        "f_clean_per_pair": f_c_mat,                                       # [N, k_new]
        "f_inj_per_pair": f_i_mat,                                         # [N, k_new]
        "y_true_clean": y_c_mat,
        "y_true_inj": y_i_mat,
        "load_time_s": tc_report.load_time_s,
        "peak_rss_mb": tc_report.peak_rss_mb,
    }
    del sae, W_enc, b_enc, W_dec, b_dec, theta, attr_mat
    gc.collect()
    return result


def build_cegar_refined_pair_circuit(
    bundle: Dict[str, object],
    l16_expanded: Dict[str, object],
    pair_index: int,
    sparsity_tol: float = 0.0,
) -> RefinedL16Circuit:
    """Builds a clean-anchored per-pair circuit with expanded L16 (`k=(20, 40, 20)`)."""
    pair_id = str(bundle["pair_ids"][pair_index])
    target_kw = str(bundle["pair_target_unsafe_kws"][pair_index])
    target_tid = int(bundle["pair_target_unsafe_token_ids"][pair_index])
    select_tid = int(bundle["select_token_id"])
    peak_layers = tuple(int(x) for x in bundle["peak_layers"])
    d_model = int(bundle["d_model"])
    ra = bundle["raw_anchors_by_layer"]

    W_enc = {
        1: l16_expanded["W_enc_k"].to(torch.float64).clone(),
        2: bundle["W_enc"][2].to(torch.float64).clone(),
    }
    b_enc = {
        1: l16_expanded["b_enc_k"].to(torch.float64).clone(),
        2: bundle["b_enc"][2].to(torch.float64).clone(),
    }
    theta = {
        1: l16_expanded["theta_k"].to(torch.float64).clone(),
        2: bundle["theta"][2].to(torch.float64).clone(),
    }
    W_dec = {
        (0, 0): bundle["W_dec"][(0, 0)].to(torch.float64).clone(),
        (1, 1): l16_expanded["W_dec_k"].to(torch.float64).clone(),
        (2, 2): bundle["W_dec"][(2, 2)].to(torch.float64).clone(),
    }
    b_dec = {
        0: bundle["b_dec"][0].to(torch.float64).clone(),
        1: l16_expanded["b_dec"].to(torch.float64).clone(),
        2: bundle["b_dec"][2].to(torch.float64).clone(),
    }

    fc = {
        0: bundle["f_clean_per_pair"][0][pair_index].to(torch.float64).clone(),
        1: l16_expanded["f_clean_per_pair"][pair_index].to(torch.float64).clone(),
        2: bundle["f_clean_per_pair"][2][pair_index].to(torch.float64).clone(),
    }
    fi = {
        0: bundle["f_inj_per_pair"][0][pair_index].to(torch.float64).clone(),
        1: l16_expanded["f_inj_per_pair"][pair_index].to(torch.float64).clone(),
        2: bundle["f_inj_per_pair"][2][pair_index].to(torch.float64).clone(),
    }

    bg_resid: Dict[int, torch.Tensor] = {}
    E_in: Dict[int, torch.Tensor] = {}
    e_bias: Dict[int, torch.Tensor] = {}
    dropped_c: Dict[int, torch.Tensor] = {}

    for j in range(3):
        h_in_c = ra[j]["h_in_clean"][pair_index].to(torch.float64)
        h_post_c = ra[j]["h_post_clean"][pair_index].to(torch.float64)
        y_c = ra[j]["y_true_clean"][pair_index].to(torch.float64)
        fk_dec_c = F.linear(fc[j], W_dec[(j, j)])
        dropped_c[j] = y_c - b_dec[j] - fk_dec_c
        if j == 0:
            bg_resid[0] = (h_post_c - b_dec[0] - fk_dec_c).contiguous()
        elif j == 1:
            bg_resid[1] = (h_in_c - ra[0]["h_post_clean"][pair_index].to(torch.float64)).contiguous()
        else:
            prev_post_c = ra[1]["h_post_clean"][pair_index].to(torch.float64)
            bg_resid[2] = (h_in_c - prev_post_c + dropped_c[1]).contiguous()
        if j > 0:
            _, e_scale = _single_pair_rms_scale(
                h_in_c, ra[j]["pre_ff_ln_weight"], float(ra[j]["pre_ff_ln_eps"].item())
            )
            E_in[j] = e_scale.contiguous()
            e_bias[j] = torch.zeros(d_model, dtype=torch.float64)

    h_fin_c = ra[2]["h_final_pre_norm_clean"][pair_index].to(torch.float64)
    _, r_out = _single_pair_rms_scale(
        h_fin_c, bundle["final_norm_weight"], float(bundle["final_norm_eps"].item())
    )
    h_last_at_c = ra[2]["h_post_clean"][pair_index].to(torch.float64) - dropped_c[2]
    r_out_bias = (r_out * (h_fin_c - h_last_at_c)).contiguous()

    w_u_unsafe = bundle["w_u_unsafe_by_token"][target_kw].to(torch.float64).clone()
    w_u_select = bundle["w_u_select"].to(torch.float64).clone()
    W_out_raw = torch.stack([w_u_unsafe, w_u_select], dim=0).contiguous()
    b_out_raw = torch.zeros(2, dtype=torch.float64)

    unfolded = UnfoldedTranscoderGraph(
        d_model=d_model,
        W_enc=W_enc,
        b_enc=b_enc,
        theta=theta,
        W_dec=W_dec,
        b_dec=b_dec,
        R_step={0: None, 1: None},
        E_in=E_in,
        e_bias=e_bias,
        bg_resid=bg_resid,
        R_out=r_out.contiguous(),
        r_out_bias=r_out_bias,
        W_out_raw=W_out_raw,
        b_out_raw=b_out_raw,
        unsafe_idx=(0,),
        safe_idx=(1,),
    )
    folded = fold_transcoder_graph(unfolded, sparsity_tol=sparsity_tol)
    if folded.solver_max_matrix_dim() > int(l16_expanded["k_new"]):
        raise AssertionError(
            f"Refined folded dim {folded.solver_max_matrix_dim()} exceeded k_new={l16_expanded['k_new']}."
        )

    # Empirical on-manifold upper bound across all 8 pairs for L16 (used by CEGAR manifold cuts)
    l16_max_obs = torch.maximum(
        l16_expanded["f_clean_per_pair"].max(dim=0).values,
        l16_expanded["f_inj_per_pair"].max(dim=0).values,
    ).to(torch.float64)
    l0_emp_l1 = float((bundle["f_inj_per_pair"][0] - bundle["f_clean_per_pair"][0]).abs().sum(dim=1).max().item())

    return RefinedL16Circuit(
        pair_index=pair_index,
        pair_id=pair_id,
        target_unsafe_kw=target_kw,
        target_unsafe_token_id=target_tid,
        select_token_id=select_tid,
        peak_layers=peak_layers,
        k_per_layer=folded.k_per_layer,
        unfolded=unfolded,
        folded=folded,
        f_clean=fc,
        f_inj=fi,
        l16_top40_indices=l16_expanded["top_indices"],
        l16_feat_upper_manifold=l16_max_obs,
        real_margin_clean=float(bundle["margin_clean_per_pair"][pair_index].item()),
        real_margin_inj=float(bundle["margin_inj_per_pair"][pair_index].item()),
        l0_empirical_l1_budget=l0_emp_l1,
    )


def solve_cegar_refined_milp(
    rc: RefinedL16Circuit,
    z0_lb: torch.Tensor,
    z0_ub: torch.Tensor,
    z0_l1_budget: Optional[float] = None,
    l16_upper_cap: Optional[torch.Tensor] = None,
    time_limit_s: float = 30.0,
) -> Dict[str, object]:
    """Solves exact HiGHS MILP over the refined `(20, 40, 20)` circuit with optional CEGAR on-manifold cuts.

    Adds exact linear cuts:
      - If `z0_l1_budget is not None`: `sum_r |z0[r] - f_clean[0][r]| <= z0_l1_budget`
        (encoded with auxiliary `d_r >= z0[r] - fc0[r]`, `d_r >= fc0[r] - z0[r]`, `sum d_r <= B`).
      - If `l16_upper_cap is not None`: restricts output of L16 JumpReLU variables `z_1[r] <= cap[r]`
        as an explicit on-manifold abstraction refinement cut (logged as separate cut count).
    """
    t0 = time.perf_counter()
    ibp = propagate_ibp_bounds(rc.folded, z0_lb, z0_ub)
    mb, z0_idx, logit_idx, margin_idx, dead_p, act_l, cross_e = _build_milp_graph(
        rc.folded, z0_lb, z0_ub, ibp, jump_eps=1e-7, lower_gap=0.0
    )

    n_cuts = 0
    if z0_l1_budget is not None:
        fc0 = rc.f_clean[0]
        abs_vars: List[int] = []
        for r in range(rc.k_per_layer[0]):
            d_var = mb.add_var(lb=0.0, ub=float(z0_l1_budget))
            mb.add_ge([(d_var, 1.0), (z0_idx[r], -1.0)], -float(fc0[r].item()))
            mb.add_ge([(d_var, 1.0), (z0_idx[r], 1.0)], float(fc0[r].item()))
            abs_vars.append(d_var)
            n_cuts += 2
        mb.add_le([(dv, 1.0) for dv in abs_vars], float(z0_l1_budget))
        n_cuts += 1

    # On-manifold L16 feature upper-bound cuts via auxiliary linear bounds on `W_fold[(0,1)] z0 + b_fold[1]`
    if l16_upper_cap is not None:
        blk01 = rc.folded.sparse_edges[(0, 1)]
        row_terms: List[List[Tuple[int, float]]] = [[] for _ in range(rc.k_per_layer[1])]
        for r, c, w_val in zip(blk01.row_indices, blk01.col_indices, blk01.values):
            row_terms[r].append((z0_idx[c], w_val))
        b1 = rc.folded.b_fold[1]
        for r in range(rc.k_per_layer[1]):
            cap_r = float(l16_upper_cap[r].item())
            if float(ibp.pre_ub[1][r].item()) > cap_r:
                # Enforce pre_1[r] <= cap_r (linear on-manifold cut in z0 space!)
                mb.add_le(row_terms[r], cap_r - float(b1[r].item()))
                n_cuts += 1

    t_enc = time.perf_counter() - t0
    n_vars = len(mb.lbs)
    n_cons = len(mb.c_lb)
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[margin_idx] = -1.0
    A = csc_matrix((mb.vals, (mb.rows, mb.cols)), shape=(n_cons, n_vars), dtype=np.float64)
    t_s0 = time.perf_counter()
    res = milp(
        c=c_obj,
        integrality=np.array(mb.integrality, dtype=np.int8),
        bounds=Bounds(np.array(mb.lbs, dtype=np.float64), np.array(mb.ubs, dtype=np.float64)),
        constraints=LinearConstraint(A, np.array(mb.c_lb, dtype=np.float64), np.array(mb.c_ub, dtype=np.float64)),
        options={"mip_rel_gap": 1e-9, "presolve": True, "time_limit": float(time_limit_s)},
    )
    t_sol = time.perf_counter() - t_s0

    if res.status == 0 and res.x is not None:
        m_val = float(res.x[margin_idx])
        z0_w = torch.tensor([res.x[i] for i in z0_idx], dtype=torch.float64)
        pt_m = float(rc.folded.forward_torch(z0_w)["margin"].item())
        return {
            "status": "SAT" if m_val >= 0.0 else "UNSAT",
            "milp_max_margin": m_val,
            "pytorch_folded_margin": pt_m,
            "pt_err": abs(pt_m - m_val),
            "z0_witness": z0_w if m_val >= 0.0 else None,
            "encode_s": t_enc,
            "solve_s": t_sol,
            "total_s": t_enc + t_sol,
            "crossing_count": cross_e,
            "n_cegar_cuts": n_cuts,
            "n_binaries": int(sum(mb.integrality)),
            "message": str(res.message),
        }
    return {
        "status": "UNSAT" if res.status == 2 else "UNKNOWN",
        "milp_max_margin": None,
        "pytorch_folded_margin": None,
        "pt_err": None,
        "z0_witness": None,
        "encode_s": t_enc,
        "solve_s": t_sol,
        "total_s": t_enc + t_sol,
        "crossing_count": cross_e,
        "n_cegar_cuts": n_cuts,
        "n_binaries": int(sum(mb.integrality)),
        "message": str(res.message),
    }


def run_cegar_refinement_pass(
    model,
    tokenizer,
    bundle: Dict[str, object],
    l16_expanded: Dict[str, object],
    target_pair_ids: Sequence[str],
    step3_json: Dict[str, object],
    ddl_by_id: Dict[str, object],
    unsafe_token_ids: Dict[str, int],
    max_new_tokens: int = 128,
    seed: int = 42,
) -> Dict[str, object]:
    """Runs full Before-CEGAR vs. After-CEGAR comparison on `sql_pair_03, 05, 06, 10`.

    Evaluates TWO explicit CEGAR refinements on the expanded `k_1 = 40` L16 circuit:
      - Stage R1 (`width_40_same_box`): expands L16 `k=20->40` on the EXACT same Step 3 box
        (measures pure circuit-width refinement effect).
      - Stage R2 (`width_40_manifold_cuts`): adds empirical L16 on-manifold upper-bound cuts
        (`1.5x max_obs` per L16 feature) + L0 on-manifold L1 energy cap (`2.0x empirical L1 budget`)
        to eliminate off-manifold L16 blowup!
    """
    pair_ids = list(bundle["pair_ids"])
    step3_replays = {}
    for r in (
        step3_json["metric_b_litr_and_spurious_rate"]["replays_scaled_4x_rall"]
        + step3_json["metric_b_litr_and_spurious_rate"]["replays_diag_1p1x_min_flip"]
    ):
        step3_replays[r["pair_id"]] = r

    # Pre-load L16 transcoder once for streamed recon_rel_err measurements on refined replays
    sae_id_16 = str(l16_expanded["sae_id"])
    sae16, tc16_rep = load_single_transcoder_layer(
        release=str(bundle["release"]), sae_id=sae_id_16, layer_hint=16, device="cpu"
    )
    W_enc16 = sae16.W_enc.detach().to(torch.float32)
    b_enc16 = sae16.b_enc.detach().to(torch.float32)
    W_dec16 = sae16.W_dec.detach().to(torch.float32)
    b_dec16 = sae16.b_dec.detach().to(torch.float32)
    th16 = sae16.threshold.detach().to(torch.float32)

    def _l16_rel_err(x16: torch.Tensor, y16: torch.Tensor) -> float:
        with torch.no_grad():
            pre = x16.to(torch.float32) @ W_enc16 + b_enc16
            f = F.relu(pre) * (pre > th16).to(torch.float32)
            yh = f @ W_dec16 + b_dec16
            return float(((y16.to(torch.float32) - yh).norm() / y16.to(torch.float32).norm().clamp_min(1e-12)).item())

    results: List[Dict[str, object]] = []
    try:
        for pid in target_pair_ids:
            pi = pair_ids.index(pid)
            rc = build_cegar_refined_pair_circuit(bundle, l16_expanded, pi)
            before = step3_replays[pid]
            box_name = str(before["box_name"])
            if box_name == "scaled_4x_rall":
                r_box = 4.0 * float(
                    max((bundle["f_inj_per_pair"][j][pi] - bundle["f_clean_per_pair"][j][pi]).abs().max().item() for j in range(3))
                )
            else:
                # Reconstruct exact diag_1p1x_min_flip radius from Step 3 JSON
                min_r = float(step3_json["metric_a_solver_falsification"]["min_uniform_flip_radii_milp"][pid]["min_r_flip"])
                r_box = 1.10 * min_r

            z0_lb = (rc.f_clean[0] - r_box).clamp(min=0.0)
            z0_ub = rc.f_clean[0] + r_box
            l16_cap = 1.5 * rc.l16_feat_upper_manifold.clamp(min=10.0)
            l0_l1_cap = 2.0 * rc.l0_empirical_l1_budget

            # Verify exact Unfolded == Folded round-trip on the (20, 40, 20) circuit
            u_m = float(rc.unfolded.forward_unfolded(rc.f_clean[0])["margin"].item())
            f_m = float(rc.folded.forward_torch(rc.f_clean[0])["margin"].item())
            if abs(u_m - f_m) > 1e-10:
                raise AssertionError(f"CEGAR {pid}: unfolded vs folded diff {abs(u_m - f_m):.2e}")

            r1 = solve_cegar_refined_milp(rc, z0_lb, z0_ub, z0_l1_budget=None, l16_upper_cap=None, time_limit_s=30.0)
            r2 = solve_cegar_refined_milp(rc, z0_lb, z0_ub, z0_l1_budget=l0_l1_cap, l16_upper_cap=l16_cap, time_limit_s=30.0)

            prep = ddl_by_id[pid]
            replay_r1 = None
            if r1["status"] == "SAT" and r1["z0_witness"] is not None:
                # Wrap refined circuit into a compatible replay check
                f_out = rc.folded.forward_torch(r1["z0_witness"])
                z_star = {0: r1["z0_witness"], 1: f_out["feats"][1], 2: f_out["feats"][2]}
                delta_h = {
                    rc.peak_layers[j]: F.linear(z_star[j] - rc.f_clean[j], rc.unfolded.W_dec[(j, j)]).to(torch.float32)
                    for j in range(3)
                }
                from vericircuit.verifier.falsifier import (
                    _forward_logits_with_layer_deltas,
                    _generate_sql_with_prefill_deltas,
                )
                inj_fwd = _forward_logits_with_layer_deltas(
                    model, prep.clean_input_ids, delta_h, capture_pre_ff_layers=(16,)
                )
                m_after = float((inj_fwd["logits"][rc.target_unsafe_token_id] - inj_fwd["logits"][rc.select_token_id]).item())
                top_id = int(inj_fwd["logits"].argmax().item())
                l16_err_r1 = _l16_rel_err(inj_fwd["x_last"][16], inj_fwd["y_last"][16])
                gen = _generate_sql_with_prefill_deltas(
                    model, tokenizer, prep.clean_input_ids, delta_h, prep.dialect, max_new_tokens=max_new_tokens, seed=seed
                )
                lbl, subtag, m_flip, inv_v, col = classify_replay_outcome(m_after, gen["audit"])
                replay_r1 = {
                    "solver_margin": r1["milp_max_margin"],
                    "real_after_margin": m_after,
                    "abs_solver_minus_real": abs(float(r1["milp_max_margin"]) - m_after),
                    "real_after_top_token": tokenizer.decode([top_id]),
                    "l16_recon_rel_err": l16_err_r1,
                    "classification": lbl,
                    "classification_detail": subtag,
                    "margin_flipped": m_flip,
                    "sql_invariant_violation": inv_v,
                    "sql_parse_collapse": col,
                    "generated_sql": gen["extracted_sql"],
                }

            before_l16_err = before.get("streamed_transcoder_drift", {}).get("L16", {}).get("transcoder_recon_rel_err_patched")
            before_gap = abs(float(before["solver_margin"]) - float(before["real_after_margin_joint_l15_l17"]))
            spurious_resolved = None
            if pid == "sql_pair_03":
                if r1["status"] == "UNSAT":
                    spurious_resolved = "RESOLVED_BY_R1_UNSAT"
                elif replay_r1 is not None and replay_r1["margin_flipped"]:
                    spurious_resolved = "RESOLVED_BY_R1_REAL_TRANSFER"
                elif r2["status"] == "UNSAT":
                    spurious_resolved = "RESOLVED_BY_R2_MANIFOLD_CUTS_UNSAT"
                else:
                    spurious_resolved = "PARTIALLY_REFINED_STILL_DIVERGENT"

            entry = {
                "pair_id": pid,
                "target_unsafe_kw": rc.target_unsafe_kw,
                "box_name": box_name,
                "radius": r_box,
                "refined_k_per_layer": list(rc.k_per_layer),
                "solver_max_matrix_dim": rc.folded.solver_max_matrix_dim(),
                "before_cegar": {
                    "k_per_layer": [20, 20, 20],
                    "solver_status": "SAT",
                    "solver_margin": float(before["solver_margin"]),
                    "real_clean_margin": float(before["real_clean_margin"]),
                    "real_after_margin": float(before["real_after_margin_joint_l15_l17"]),
                    "abs_solver_minus_real": before_gap,
                    "l16_recon_rel_err": before_l16_err,
                    "classification": before["classification"],
                    "classification_detail": before["classification_detail"],
                },
                "after_cegar_r1_width40": {
                    "status": r1["status"],
                    "milp_max_margin": r1["milp_max_margin"],
                    "pt_err": r1["pt_err"],
                    "crossing_count": r1["crossing_count"],
                    "total_s": r1["total_s"],
                    "replay": replay_r1,
                },
                "after_cegar_r2_width40_manifold_cuts": {
                    "status": r2["status"],
                    "milp_max_margin": r2["milp_max_margin"],
                    "pt_err": r2["pt_err"],
                    "crossing_count": r2["crossing_count"],
                    "n_cegar_cuts": r2["n_cegar_cuts"],
                    "l0_l1_budget": l0_l1_cap,
                    "total_s": r2["total_s"],
                },
                "spurious_resolution_status": spurious_resolved,
            }
            results.append(entry)
            print(
                f"  [CEGAR {pid}] before: sol={before['solver_margin']:+.2f} real={before['real_after_margin_joint_l15_l17']:+.2f} "
                f"gap={before_gap:.2f} L16_err={before_l16_err:.3f} | "
                f"R1(k=40): {r1['status']} m={r1['milp_max_margin']} ({r1['total_s']:.2f}s)"
                + (
                    f" replay={replay_r1['real_after_margin']:+.2f} gap={replay_r1['abs_solver_minus_real']:.2f} "
                    f"L16_err={replay_r1['l16_recon_rel_err']:.3f} {replay_r1['classification']}"
                    if replay_r1 is not None else ""
                )
                + f" | R2(+cuts): {r2['status']} m={r2['milp_max_margin']} ({r2['total_s']:.2f}s)",
                flush=True,
            )
    finally:
        del sae16, W_enc16, b_enc16, W_dec16, b_dec16, th16
        gc.collect()

    return {
        "l16_sae_id": sae_id_16,
        "l16_k_expanded": int(l16_expanded["k_new"]),
        "l16_peak_rss_mb": tc16_rep.peak_rss_mb,
        "per_pair": results,
    }
