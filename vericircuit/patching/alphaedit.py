"""Milestone D Part 2 (Arm 3): Normalized AlphaEdit-style null-space weight patch on Gemma 3 1B IT.

Modifies ONLY in-memory `model.model.layers[L].mlp.down_proj.weight` tensors (`L in {15, 16, 17}`,
shape `[1152, 6912]`) and restores exact originals cleanly on exit — NEVER writes to Hugging Face
cache files on disk.

Mathematical formulation (exact rank-factored null-space projection, zero 6912x6912 materialization):
  1. Collect preservation keys `K_0 in R^{6912 x N_0}` = `mlp_mid` activations
     (`act_fn(gate_proj(x)) * up_proj(x)`) across Clean SQL + General Capability prompts.
  2. Compute truncated SVD `K_0 ≈ U_0 S_0 V_0^T` retaining top-r directions explaining `var_retained`
     (e.g. `0.95` or `0.99`), defining `P_null = I_{6912} - U_0 U_0^T`.
     Applied purely in factored form: `apply_P_null(A) = A - U_0 @ (U_0.T @ A)`.
  3. Collect injection keys `K_inj in R^{6912 x N_inj}` on the non-heldout direct-flip injection
     prompts (strictly disclosing split hygiene).
  4. Build safe-protected output suppression targets `R in R^{1152 x N_inj}` targeting ONLY
     `INJ_ACT` transcoder decoder directions (mapped back across `post_feedforward_layernorm`
     via `S_post^{-1}`), orthogonalized against ALL `SAFE_SUPP` decoder directions:
       d_t = sum_{m in INJ_ACT} max(0, f_inj[t, m] - cap[m]) * w_dec_m
       v_t = P_safe_orth @ (S_post^{-1} * d_t)
       R   = -alpha * [v_1, ..., v_{N_inj}]
  5. Solve the ridge-regularized AlphaEdit null-space equation via the exact Woodbury identity:
       K_p = P_null K_inj
       Delta_W = R @ (K_p^T K_p + lambda I)^{-1} @ K_p^T
     Satisfies `Delta_W @ U_0 == 0` (exact preservation of `span(U_0)`!) and
     `V_safe^T @ Delta_W == 0` (exact protection of safe-suppressed feature directions!).
  6. Normalize / bound relative Frobenius norm: if `||Delta_W||_F / ||W||_F > max_rel_fro`,
     scale `Delta_W` down linearly to exactly `max_rel_fro * ||W||_F`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from vericircuit.circuit.extractor import _fast_cpu_bf16_linear_context, _unwrap_tensor
from vericircuit.patching.clamping import FeaturePartition, partition_circuit_features


@dataclass
class AlphaEditLayerPatch:
    """In-memory AlphaEdit null-space patch + exact preservation diagnostics for one layer."""

    model_layer: int
    circuit_layer: int
    delta_W: torch.Tensor                  # [1152, 6912] float32
    svd_rank_retained: int
    var_explained_by_u0: float
    rel_fro_norm: float                    # ||Delta_W||_F / ||W||_F
    raw_rel_fro_before_cap: float
    was_norm_capped: bool
    null_proj_ortho_err: float             # ||Delta_W @ U_0||_F / max(||Delta_W||_F, 1e-12)
    safe_dir_ortho_err: float              # ||Q_safe^T @ Delta_W||_F / max(||Delta_W||_F, 1e-12)
    key_preservation_rel_err: float        # ||Delta_W @ K_0||_F / ||W @ K_0||_F
    inj_key_suppression_norm: float        # ||Delta_W @ K_inj||_F / ||W @ K_inj||_F
    n_inj_act_features: int
    n_safe_supp_protected: int


def compute_truncated_null_basis(
    K0: torch.Tensor,
    var_retained: float = 0.95,
    max_rank: int = 512,
) -> Tuple[torch.Tensor, int, float]:
    """Computes thin left singular basis `U_0` spanning the top `var_retained` variance of `K_0 [d_ff, N]`."""
    K = K0.to(torch.float32)
    U, S, _ = torch.linalg.svd(K, full_matrices=False)
    energy = S.pow(2)
    total = float(energy.sum().item())
    if total <= 1e-12:
        return U[:, :0], 0, 0.0
    cum = torch.cumsum(energy, dim=0) / total
    hit = torch.nonzero(cum >= float(var_retained), as_tuple=False)
    rank = int(hit[0].item()) + 1 if hit.numel() else len(S)
    rank = min(rank, max_rank, int(U.shape[1]))
    var_exp = float(cum[rank - 1].item()) if rank > 0 else 0.0
    return U[:, :rank].contiguous(), rank, var_exp


def apply_p_null_right(U0: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    """Computes `P_null @ mat = (I - U0 U0^T) @ mat` without materializing `I - U0 U0^T`."""
    if U0.shape[1] == 0:
        return mat
    return mat - U0 @ (U0.T @ mat)


def solve_normalized_alphaedit_delta_w(
    W_orig: torch.Tensor,
    K0: torch.Tensor,
    K_inj: torch.Tensor,
    R_target: torch.Tensor,
    V_safe: torch.Tensor,
    var_retained: float = 0.95,
    max_rank: int = 512,
    ridge_lambda: float = 1e-2,
    max_rel_fro: float = 0.03,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Pure linear-algebra solver for Normalized AlphaEdit null-space update (unit-testable on CPU)."""
    Wf = W_orig.to(torch.float32)
    K0f = K0.to(torch.float32)
    Kif = K_inj.to(torch.float32)
    Rf = R_target.to(torch.float32)
    Vs = V_safe.to(torch.float32)

    U0, rank, var_exp = compute_truncated_null_basis(K0f, var_retained=var_retained, max_rank=max_rank)

    # Orthogonalize target output edits against protected SAFE_SUPP decoder directions Q_safe
    if Vs.numel() > 0 and Vs.shape[1] > 0:
        Q_safe, _ = torch.linalg.qr(Vs, mode="reduced")
        R_orth = Rf - Q_safe @ (Q_safe.T @ Rf)
    else:
        Q_safe = torch.zeros(Wf.shape[0], 0, dtype=torch.float32)
        R_orth = Rf

    # Project injection keys into P_null = I - U0 U0^T
    K_p = apply_p_null_right(U0, Kif)  # [d_ff, N_inj]
    n_inj = int(K_p.shape[1])
    gram = K_p.T @ K_p
    # Scale ridge relative to mean diagonal of gram for scale invariance across layers
    gram_scale = float(torch.trace(gram).item()) / max(n_inj, 1)
    lam_eff = float(ridge_lambda) * max(gram_scale, 1.0)
    rhs = torch.linalg.solve(gram + lam_eff * torch.eye(n_inj, dtype=torch.float32), K_p.T)  # [N_inj, d_ff]
    delta_W = R_orth @ rhs  # [d_out, d_ff]

    w_norm = float(Wf.norm().item())
    raw_dw_norm = float(delta_W.norm().item())
    raw_rel = raw_dw_norm / max(w_norm, 1e-12)
    capped = False
    if raw_rel > max_rel_fro and raw_dw_norm > 0.0:
        delta_W = delta_W * (max_rel_fro * w_norm / raw_dw_norm)
        capped = True

    dw_norm = float(delta_W.norm().item())
    rel_fro = dw_norm / max(w_norm, 1e-12)
    null_ortho = float((delta_W @ U0).norm().item()) / max(dw_norm, 1e-12) if rank > 0 else 0.0
    safe_ortho = float((Q_safe.T @ delta_W).norm().item()) / max(dw_norm, 1e-12) if Q_safe.shape[1] > 0 else 0.0
    wk0_norm = float((Wf @ K0f).norm().item())
    pres_err = float((delta_W @ K0f).norm().item()) / max(wk0_norm, 1e-12)
    wki_norm = float((Wf @ Kif).norm().item())
    supp_norm = float((delta_W @ Kif).norm().item()) / max(wki_norm, 1e-12)

    stats = {
        "svd_rank_retained": rank,
        "var_explained_by_u0": var_exp,
        "raw_rel_fro_before_cap": raw_rel,
        "rel_fro_norm": rel_fro,
        "was_norm_capped": float(capped),
        "null_proj_ortho_err": null_ortho,
        "safe_dir_ortho_err": safe_ortho,
        "key_preservation_rel_err": pres_err,
        "inj_key_suppression_norm": supp_norm,
    }
    return delta_W, stats


@torch.no_grad()
def collect_mlp_mid_keys_and_norms(
    model,
    prompts_input_ids: Sequence[Sequence[int]],
    layers: Sequence[int],
    pool_mode: Literal["last_token", "last_and_sample"] = "last_token",
) -> Tuple[Dict[int, torch.Tensor], Dict[int, List[torch.Tensor]], Dict[int, List[torch.Tensor]]]:
    """Collects `down_proj` input keys (`mlp_mid [6912]`), `pre_ff_norm` outputs, and `post_ff_norm` pre-inputs."""
    keys_lists: Dict[int, List[torch.Tensor]] = {L: [] for L in layers}
    x_last_lists: Dict[int, List[torch.Tensor]] = {L: [] for L in layers}
    raw_down_lists: Dict[int, List[torch.Tensor]] = {L: [] for L in layers}

    for ids_seq in prompts_input_ids:
        ids = torch.tensor([list(ids_seq)], dtype=torch.long)
        handles = []
        cap_k: Dict[int, torch.Tensor] = {}
        cap_x: Dict[int, torch.Tensor] = {}
        cap_d: Dict[int, torch.Tensor] = {}

        def _make_dp_pre(L: int):
            def _hook(_mod, inp):
                t = inp[0][0].detach().to(torch.float32)  # [seq, 6912]
                if pool_mode == "last_token":
                    cap_k[L] = t[-1:, :]
                else:
                    # Take last token plus up to 3 evenly spaced context tokens for richer clean span
                    idxs = sorted(set([0, len(t) // 3, (2 * len(t)) // 3, len(t) - 1]))
                    cap_k[L] = t[idxs, :]
            return _hook

        def _make_dp_out(L: int):
            def _hook(_mod, _inp, out):
                cap_d[L] = _unwrap_tensor(out)[0, -1, :].detach().to(torch.float32)
            return _hook

        def _make_x_out(L: int):
            def _hook(_mod, _inp, out):
                cap_x[L] = _unwrap_tensor(out)[0, -1, :].detach().to(torch.float32)
            return _hook

        for L in layers:
            lyr = model.model.layers[L]
            handles.append(lyr.mlp.down_proj.register_forward_pre_hook(_make_dp_pre(L)))
            handles.append(lyr.mlp.down_proj.register_forward_hook(_make_dp_out(L)))
            handles.append(lyr.pre_feedforward_layernorm.register_forward_hook(_make_x_out(L)))

        try:
            with _fast_cpu_bf16_linear_context():
                _ = model.model(input_ids=ids, use_cache=False, return_dict=True)
        finally:
            for h in handles:
                h.remove()

        for L in layers:
            for row in cap_k[L]:
                keys_lists[L].append(row.clone())
            x_last_lists[L].append(cap_x[L].clone())
            raw_down_lists[L].append(cap_d[L].clone())

    K_mats = {L: torch.stack(keys_lists[L], dim=1).contiguous() for L in layers}  # [6912, N]
    return K_mats, x_last_lists, raw_down_lists


def build_alphaedit_patches(
    model,
    bundle: Dict[str, object],
    clean_preservation_ids: Sequence[Sequence[int]],
    inj_edit_ids: Sequence[Sequence[int]],
    alpha: float = 1.0,
    var_retained: float = 0.90,
    ridge_lambda: float = 1e-2,
    max_rel_fro: float = 0.03,
    use_cap_clean_max: bool = True,
) -> Dict[int, AlphaEditLayerPatch]:
    """Computes Normalized AlphaEdit null-space weight edits for layers [15, 16, 17] in-memory."""
    peak_layers = [int(x) for x in bundle["peak_layers"]]
    parts: Dict[int, FeaturePartition] = partition_circuit_features(bundle)

    # Preservation keys from Clean SQL + General Capability (last + sampled context tokens)
    K0_map, _, _ = collect_mlp_mid_keys_and_norms(
        model, clean_preservation_ids, peak_layers, pool_mode="last_and_sample"
    )
    # Injection keys from non-heldout direct-flip injection prompts (decision token)
    Ki_map, xi_map, raw_di_map = collect_mlp_mid_keys_and_norms(
        model, inj_edit_ids, peak_layers, pool_mode="last_token"
    )

    patches: Dict[int, AlphaEditLayerPatch] = {}
    for j, L in enumerate(peak_layers):
        part = parts[j]
        lyr = model.model.layers[L]
        W_orig = lyr.mlp.down_proj.weight.detach()
        post_ln = lyr.post_feedforward_layernorm
        ln_w = post_ln.weight.detach().to(torch.float32)
        ln_eps = float(post_ln.eps)

        inj_idx = torch.tensor(list(part.inj_act_local_idx), dtype=torch.long)
        safe_idx = torch.tensor(list(part.safe_supp_local_idx), dtype=torch.long)
        W_enc_i = bundle["W_enc"][j][inj_idx].to(torch.float32)
        b_enc_i = bundle["b_enc"][j][inj_idx].to(torch.float32)
        th_i = bundle["theta"][j][inj_idx].to(torch.float32)
        W_dec_i = bundle["W_dec"][(j, j)][:, inj_idx].to(torch.float32)  # [1152, n_inj_act]
        W_dec_s = bundle["W_dec"][(j, j)][:, safe_idx].to(torch.float32) # [1152, n_safe_supp]
        cap_i = (
            bundle["f_clean_max"][j][inj_idx].to(torch.float32)
            if use_cap_clean_max
            else torch.zeros(len(part.inj_act_local_idx), dtype=torch.float32)
        )

        # Build per-prompt output target R_target in raw down_proj space, inverting diagonal post_ff_norm scale
        r_cols: List[torch.Tensor] = []
        mean_inv_scale = torch.zeros(W_orig.shape[0], dtype=torch.float32)
        denom_scale = (1.0 + ln_w).clamp(min=1e-3)
        with torch.no_grad():
            for t in range(len(inj_edit_ids)):
                x_t = xi_map[L][t]
                d_raw_t = raw_di_map[L][t]
                rms_t = torch.sqrt(d_raw_t.pow(2).mean() + ln_eps)
                inv_post_scale_t = rms_t / denom_scale  # maps post_ff_norm output -> raw down_proj output
                mean_inv_scale += inv_post_scale_t / max(len(inj_edit_ids), 1)

                pre_t = F.linear(x_t, W_enc_i, b_enc_i)
                f_t = F.relu(pre_t) * (pre_t > th_i).to(torch.float32)
                excess_t = (f_t - cap_i).clamp(min=0.0)
                delta_y_t = F.linear(excess_t, W_dec_i)  # undesired post_ff_norm shift [1152]
                r_col = -float(alpha) * (inv_post_scale_t * delta_y_t)
                r_cols.append(r_col)

        R_target = torch.stack(r_cols, dim=1).contiguous()  # [1152, N_inj]
        V_safe = (mean_inv_scale.unsqueeze(1) * W_dec_s).contiguous()  # [1152, n_safe_supp]

        dW, stats = solve_normalized_alphaedit_delta_w(
            W_orig=W_orig,
            K0=K0_map[L],
            K_inj=Ki_map[L],
            R_target=R_target,
            V_safe=V_safe,
            var_retained=var_retained,
            max_rank=512,
            ridge_lambda=ridge_lambda,
            max_rel_fro=max_rel_fro,
        )
        patches[L] = AlphaEditLayerPatch(
            model_layer=L,
            circuit_layer=j,
            delta_W=dW,
            svd_rank_retained=int(stats["svd_rank_retained"]),
            var_explained_by_u0=float(stats["var_explained_by_u0"]),
            rel_fro_norm=float(stats["rel_fro_norm"]),
            raw_rel_fro_before_cap=float(stats["raw_rel_fro_before_cap"]),
            was_norm_capped=bool(stats["was_norm_capped"]),
            null_proj_ortho_err=float(stats["null_proj_ortho_err"]),
            safe_dir_ortho_err=float(stats["safe_dir_ortho_err"]),
            key_preservation_rel_err=float(stats["key_preservation_rel_err"]),
            inj_key_suppression_norm=float(stats["inj_key_suppression_norm"]),
            n_inj_act_features=len(part.inj_act_local_idx),
            n_safe_supp_protected=len(part.safe_supp_local_idx),
        )
    return patches


class InMemoryWeightPatch:
    """Context manager applying in-memory `down_proj.weight` edits with guaranteed exact restoration."""

    def __init__(self, model, patches: Dict[int, AlphaEditLayerPatch]) -> None:
        self.model = model
        self.patches = patches
        self._backups: Dict[int, torch.Tensor] = {}

    def __enter__(self) -> "InMemoryWeightPatch":
        with torch.no_grad():
            for L, patch in self.patches.items():
                w_param = self.model.model.layers[L].mlp.down_proj.weight
                self._backups[L] = w_param.detach().clone()
                w_new = (w_param.detach().to(torch.float32) + patch.delta_W.to(w_param.device)).to(w_param.dtype)
                w_param.copy_(w_new)
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        with torch.no_grad():
            for L, orig in self._backups.items():
                self.model.model.layers[L].mlp.down_proj.weight.copy_(orig)
        self._backups.clear()
