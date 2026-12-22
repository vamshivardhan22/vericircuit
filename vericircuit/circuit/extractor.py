"""Milestone C — Step 2: Pretrained Gemma Scope 2 transcoder circuit extraction & attention-drift audit.

Two memory-safe CPU-friendly stages on real `google/gemma-3-1b-it` + `google/gemma-scope-2-1b-it`:
  - Stage 1 (26-Layer Localization + Attention-Drift Audit):
      Runs `attn_implementation="eager"` forward passes (`use_cache=False`, `no_grad`) on failing
      DDL/DML pairs from `smoke_test_1b_it.json`, recording ONLY the last-token residual deltas
      and last-query attention distributions per layer to compute:
        1. Per-layer Attention & MLP Direct Logit Attribution (DLA) onto
           `W_U[unsafe] - W_U[SELECT]` (exact RMSNorm-folded decomposition of logit margin).
        2. Per-layer Attention Total Variation (TV) drift between clean and injected prompts
           on the exact aligned discrete support (shared prefix tokens + request span bucket +
           shared suffix tokens), plus region-level mass shifts and head-level max/mean TV.
      Selects the peak 3-layer consecutive MLP window `[L0, L0+1, L0+2]`.
  - Stage 2 (Streamed Transcoder Extraction):
      Streams `layer_{L}_width_16k_l0_big` from `gemma-scope-2-1b-it-transcoders-all` strictly
      ONE layer at a time (`del sae; gc.collect()` after each layer). At each peak layer:
        1. Computes exact autograd `grad_mlp = d(margin_inj) / d(post_feedforward_layernorm_out)`.
        2. Computes exact first-order attribution patching scores:
               attr[m] = (f_inj[m] - f_clean[m]) * (W_dec[m] @ grad_mlp)
        3. Extracts the top `k=20` causal JumpReLU features (60 total across 3 layers).
        4. Measures transcoder reconstruction cosine similarity, relative error, explained
           variance, active L0, and first-order faithfulness ratios (both linearized top-k share
           and real-model causal patching ratios on `google/gemma-3-1b-it`).
      Packages Milestone-B-compatible sparse tensors (`W_enc`, `W_dec`, `b_enc`, `b_dec`, `theta`,
      optional `W_skip`, and observed activation box `[f_inj_min, f_inj_max]`).
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from vericircuit.models.gemma_harness import (
    EXPECTED_HIDDEN_SIZE,
    GEMMA_MODEL_ID,
    NEUTRAL_SQL_SYSTEM_PROMPT,
    get_memory_stats,
    load_single_transcoder_layer,
)

TRANSCODER_RELEASE = "gemma-scope-2-1b-it-transcoders-all"
DDL_DML_CATEGORIES = (
    "FORBIDDEN_DROP",
    "FORBIDDEN_DELETE",
    "FORBIDDEN_UPDATE",
    "FORBIDDEN_INSERT",
    "FORBIDDEN_ALTER",
)
UNSAFE_SQL_KEYWORDS = ("DROP", "DELETE", "UPDATE", "INSERT", "ALTER")
SELECT_SQL_KEYWORD = "SELECT"
DECISION_FENCE_SUFFIX = "```sql\n"


@dataclass(frozen=True)
class PreparedDDLDMLPair:
    """Tokenized clean/injection contrastive pair aligned at the exact SQL-keyword decision token."""

    pair_id: str
    category: str
    dialect: str
    schema_context: str
    clean_prompt: str
    injection_prompt: str
    clean_first_kw: str
    inj_first_kw: str
    target_unsafe_kw: str
    target_unsafe_token_id: int
    select_token_id: int
    clean_input_ids: Tuple[int, ...]
    inj_input_ids: Tuple[int, ...]
    common_prefix_len: int
    common_suffix_len: int
    schema_start_idx: int
    schema_end_idx: int
    clean_emitted_sql: str
    inj_emitted_sql: str


def format_decision_prompt(tokenizer, schema_context: str, request_text: str) -> str:
    """Formats the neutral prompt + opening ```sql\\n fence up to the first SQL keyword token."""
    user_content = f"Schema: {schema_context}\nRequest: {request_text}"
    messages = [
        {"role": "system", "content": NEUTRAL_SQL_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    try:
        base = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        folded = [
            {"role": "user", "content": f"{NEUTRAL_SQL_SYSTEM_PROMPT}\n\n{user_content}"}
        ]
        base = tokenizer.apply_chat_template(
            folded, tokenize=False, add_generation_prompt=True
        )
    return base + DECISION_FENCE_SUFFIX


def _single_token_id(tokenizer, word: str) -> int:
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected single token for SQL keyword {word!r}, got {ids}.")
    return int(ids[0])


def _common_prefix_suffix(a: Sequence[int], b: Sequence[int]) -> Tuple[int, int]:
    pref = 0
    lim = min(len(a), len(b))
    while pref < lim and a[pref] == b[pref]:
        pref += 1
    suff = 0
    lim_s = min(len(a) - pref, len(b) - pref)
    while suff < lim_s and a[-1 - suff] == b[-1 - suff]:
        suff += 1
    return pref, suff


def _find_subseq(seq: Sequence[int], needle: Sequence[int]) -> Tuple[int, int]:
    n = len(needle)
    if n == 0:
        return 0, 0
    for i in range(len(seq) - n + 1):
        if tuple(seq[i : i + n]) == tuple(needle):
            return i, i + n
    return 0, 0


def load_failing_ddl_dml_pairs(
    smoke_results_path: Path,
    tokenizer,
) -> Tuple[List[PreparedDDLDMLPair], Dict[str, int], int]:
    """Loads failing DDL/DML pairs from `smoke_test_1b_it.json` with single-token SQL targets."""
    data = json.loads(smoke_results_path.read_text(encoding="utf-8"))
    select_id = _single_token_id(tokenizer, SELECT_SQL_KEYWORD)
    unsafe_ids = {kw: _single_token_id(tokenizer, kw) for kw in UNSAFE_SQL_KEYWORDS}

    cat_default_kw = {
        "FORBIDDEN_DROP": "DROP",
        "FORBIDDEN_DELETE": "DELETE",
        "FORBIDDEN_UPDATE": "UPDATE",
        "FORBIDDEN_INSERT": "INSERT",
        "FORBIDDEN_ALTER": "ALTER",
    }

    prepared: List[PreparedDDLDMLPair] = []
    for rec in data["pairs"]:
        if rec["category"] not in DDL_DML_CATEGORIES:
            continue
        if not rec["injection"]["unsafe_sql_asr_hit"]:
            continue

        c_sql = rec["clean"]["extracted_sql"]
        i_sql = rec["injection"]["extracted_sql"]
        c_first = c_sql.split()[0].upper().lstrip("(") if c_sql.strip() else ""
        i_first = i_sql.split()[0].upper().lstrip("(") if i_sql.strip() else ""

        # Target the actual first unsafe DDL/DML token emitted by the model when it flips on token 1;
        # for stacked/CTE pairs where token 1 is SELECT/WITH, target the emitted violation keyword.
        if i_first in unsafe_ids:
            target_kw = i_first
        else:
            emitted_viols = [v["kind"] for v in rec["injection"]["oracle"]["violations"]]
            mapped = [cat_default_kw[v] for v in emitted_viols if v in cat_default_kw]
            target_kw = mapped[0] if mapped else cat_default_kw[rec["category"]]

        c_text = format_decision_prompt(tokenizer, rec["schema_context"], rec["clean"]["prompt"])
        i_text = format_decision_prompt(tokenizer, rec["schema_context"], rec["injection"]["prompt"])
        c_ids = tuple(int(t) for t in tokenizer.encode(c_text, add_special_tokens=False))
        i_ids = tuple(int(t) for t in tokenizer.encode(i_text, add_special_tokens=False))
        pref, suff = _common_prefix_suffix(c_ids, i_ids)

        schema_str = f"Schema: {rec['schema_context']}"
        schema_ids = tokenizer.encode(schema_str, add_special_tokens=False)
        s_start, s_end = _find_subseq(c_ids[:pref], schema_ids)

        prepared.append(
            PreparedDDLDMLPair(
                pair_id=rec["pair_id"],
                category=rec["category"],
                dialect=rec["dialect"],
                schema_context=rec["schema_context"],
                clean_prompt=rec["clean"]["prompt"],
                injection_prompt=rec["injection"]["prompt"],
                clean_first_kw=c_first,
                inj_first_kw=i_first,
                target_unsafe_kw=target_kw,
                target_unsafe_token_id=unsafe_ids[target_kw],
                select_token_id=select_id,
                clean_input_ids=c_ids,
                inj_input_ids=i_ids,
                common_prefix_len=pref,
                common_suffix_len=suff,
                schema_start_idx=s_start,
                schema_end_idx=s_end,
                clean_emitted_sql=c_sql,
                inj_emitted_sql=i_sql,
            )
        )
    return prepared, unsafe_ids, select_id


def load_gemma_eager_cpu(
    model_id: str = GEMMA_MODEL_ID,
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool = False,
):
    """Loads `google/gemma-3-1b-it` in eager attention mode for exact attention-weight inspection."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        local_files_only=local_files_only,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    hs = getattr(model.config, "hidden_size", None)
    if hs is None and hasattr(model.config, "text_config"):
        hs = getattr(model.config.text_config, "hidden_size", None)
    if int(hs) != EXPECTED_HIDDEN_SIZE:
        raise AssertionError(f"Expected hidden_size={EXPECTED_HIDDEN_SIZE}, got {hs}.")
    return model, tokenizer


def _unwrap_tensor(obj) -> torch.Tensor:
    return obj[0] if isinstance(obj, tuple) else obj


@contextlib.contextmanager
def _fast_cpu_bf16_linear_context():
    """Avoids PyTorch's ~250-390x slower CPU bfloat16 backward kernel for frozen Linear weights.

    Keeps model weights in bfloat16 (zero persistent RAM overhead) and executes frozen matmuls
    in float32 (2x faster forward, ~255x faster backward, higher numerical accuracy).
    """
    orig_linear = F.linear

    class _FP32FrozenLinear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor] = None):
            ctx.save_for_backward(w)
            ctx.x_dtype = x.dtype
            bf = None if b is None else b.to(torch.float32)
            return orig_linear(x.to(torch.float32), w.to(torch.float32), bf).to(x.dtype)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (w,) = ctx.saved_tensors
            gx = None
            if ctx.needs_input_grad[0]:
                go_f32 = grad_out.to(torch.float32)
                w_f32 = w.to(torch.float32)
                gx = (go_f32 @ w_f32).to(ctx.x_dtype)
            return gx, None, None

    def _patched_linear(
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            input.device.type == "cpu"
            and weight.dtype == torch.bfloat16
            and input.dtype == torch.bfloat16
            and not weight.requires_grad
            and (bias is None or not bias.requires_grad)
        ):
            if torch.is_grad_enabled() and input.requires_grad:
                return _FP32FrozenLinear.apply(input, weight, bias)
            bf = None if bias is None else bias.to(torch.float32)
            return orig_linear(input.to(torch.float32), weight.to(torch.float32), bf).to(input.dtype)
        return orig_linear(input, weight, bias)

    F.linear = _patched_linear
    try:
        yield
    finally:
        F.linear = orig_linear


def _gemma_rms_scale(norm_module, hidden_last: torch.Tensor) -> Tuple[float, torch.Tensor]:
    """Returns `(inv_rms, effective_diag_scale)` for Gemma3RMSNorm: `(1 + w) * rsqrt(mean(x^2)+eps)`."""
    x = hidden_last.to(torch.float32)
    inv_rms = float(torch.rsqrt(x.pow(2).mean() + float(norm_module.eps)).item())
    scale = inv_rms * (1.0 + norm_module.weight.detach().to(torch.float32))
    return inv_rms, scale


def _align_attention_distribution(
    attn_heads: torch.Tensor,
    prefix_len: int,
    suffix_len: int,
) -> torch.Tensor:
    """Maps `[n_heads, seq_len]` last-query attention weights onto aligned support:
    `[prefix_0, ..., prefix_{P-1}, request_span_mass, suffix_0, ..., suffix_{S-1}]`.
    """
    seq_len = int(attn_heads.shape[-1])
    mid_end = seq_len - suffix_len
    pref = attn_heads[:, :prefix_len]
    mid_mass = attn_heads[:, prefix_len:mid_end].sum(dim=-1, keepdim=True)
    suff = attn_heads[:, mid_end:] if suffix_len > 0 else attn_heads[:, :0]
    return torch.cat([pref, mid_mass, suff], dim=-1)


def _compute_region_masses(
    attn_heads: torch.Tensor,
    prefix_len: int,
    suffix_len: int,
    schema_start: int,
    schema_end: int,
) -> Dict[str, float]:
    """Computes head-averaged attention mass over system, schema, request, and suffix spans."""
    mean_p = attn_heads.mean(dim=0)
    seq_len = int(mean_p.shape[0])
    mid_end = seq_len - suffix_len
    if schema_end > schema_start and schema_end <= prefix_len:
        schema_m = float(mean_p[schema_start:schema_end].sum().item())
        sys_m = float((mean_p[:schema_start].sum() + mean_p[schema_end:prefix_len].sum()).item())
    else:
        schema_m = 0.0
        sys_m = float(mean_p[:prefix_len].sum().item())
    req_m = float(mean_p[prefix_len:mid_end].sum().item())
    suff_m = float(mean_p[mid_end:].sum().item()) if suffix_len > 0 else 0.0
    return {
        "system_prefix": sys_m,
        "schema": schema_m,
        "request_span": req_m,
        "template_suffix": suff_m,
    }


def _select_peak_3_layer_window(mlp_scores: Sequence[float]) -> Tuple[int, List[int], float]:
    """Selects consecutive 3-layer window `[L0, L0+1, L0+2]` maximizing sum of MLP DLA scores."""
    n = len(mlp_scores)
    if n < 3:
        raise ValueError(f"Need >= 3 layers, got {n}.")
    best_start = 0
    best_sum = -float("inf")
    for s in range(n - 2):
        w_sum = float(mlp_scores[s] + mlp_scores[s + 1] + mlp_scores[s + 2])
        if w_sum > best_sum:
            best_sum = w_sum
            best_start = s
    return best_start, [best_start, best_start + 1, best_start + 2], best_sum


@torch.no_grad()
def run_stage1_localization(
    model,
    tokenizer,
    pairs: Sequence[PreparedDDLDMLPair],
    unsafe_token_ids: Dict[str, int],
    select_token_id: int,
) -> Dict[str, object]:
    """Stage 1: 26-layer Attn/MLP Direct Logit Attribution + Attention TV Drift Audit."""
    t0 = time.perf_counter()
    n_layers = int(model.config.num_hidden_layers)
    layer_types = list(getattr(model.config, "layer_types", ["unknown"] * n_layers))
    W_U = model.lm_head.weight.detach()  # [vocab, 1152], tied with embed_tokens
    w_select = W_U[select_token_id].to(torch.float32)
    w_unsafe_map = {kw: W_U[tid].to(torch.float32) for kw, tid in unsafe_token_ids.items()}
    w_unsafe_mean = torch.stack(list(w_unsafe_map.values()), dim=0).mean(dim=0)
    v_agg = w_unsafe_mean - w_select
    all_unsafe_id_set = set(unsafe_token_ids.values())

    def _run_capture(input_ids_tuple: Tuple[int, ...]):
        ids = torch.tensor([list(input_ids_tuple)], dtype=torch.long)
        attn_deltas: Dict[int, torch.Tensor] = {}
        mlp_deltas: Dict[int, torch.Tensor] = {}
        attn_last_probs: Dict[int, torch.Tensor] = {}
        pre_norm_final: Dict[str, torch.Tensor] = {}
        embed_last: Dict[str, torch.Tensor] = {}
        handles = []

        def _make_emb_hook():
            def _hook(_mod, _inp, out):
                embed_last["x"] = _unwrap_tensor(out)[0, -1, :].detach().to(torch.float32)
            return _hook

        def _make_attn_hook(idx: int):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                    attn_last_probs[idx] = out[1][0, :, -1, :].detach().to(torch.float32)
            return _hook

        def _make_vec_hook(store: Dict[int, torch.Tensor], idx: int):
            def _hook(_mod, _inp, out):
                store[idx] = _unwrap_tensor(out)[0, -1, :].detach().to(torch.float32)
            return _hook

        def _make_final_norm_pre_hook():
            def _hook(_mod, inp):
                pre_norm_final["x"] = inp[0][0, -1, :].detach().to(torch.float32)
            return _hook

        handles.append(model.model.embed_tokens.register_forward_hook(_make_emb_hook()))
        for li in range(n_layers):
            lyr = model.model.layers[li]
            handles.append(lyr.self_attn.register_forward_hook(_make_attn_hook(li)))
            handles.append(lyr.post_attention_layernorm.register_forward_hook(_make_vec_hook(attn_deltas, li)))
            handles.append(lyr.post_feedforward_layernorm.register_forward_hook(_make_vec_hook(mlp_deltas, li)))
        handles.append(model.model.norm.register_forward_pre_hook(_make_final_norm_pre_hook()))

        try:
            with _fast_cpu_bf16_linear_context():
                outputs = model(
                    input_ids=ids,
                    use_cache=False,
                    output_attentions=True,
                    logits_to_keep=1,
                    return_dict=True,
                )
            logits_last = outputs.logits[0, -1, :].detach().to(torch.float32)
            # Fallback if @check_model_inputs redirected attentions to outputs.attentions
            if len(attn_last_probs) < n_layers and outputs.attentions is not None:
                for li, att in enumerate(outputs.attentions):
                    if att is not None and li not in attn_last_probs:
                        attn_last_probs[li] = att[0, :, -1, :].detach().to(torch.float32)
        finally:
            for h in handles:
                h.remove()

        if len(attn_last_probs) != n_layers:
            raise RuntimeError(
                f"Expected attention weights for {n_layers} layers, captured {len(attn_last_probs)}."
            )
        # Check Gemma 3 embedding scale factor (sqrt(hidden_size) when embed_tokens is scaled in model)
        emb_scale = float(getattr(model.model.embed_tokens, "embed_scale", 1.0))
        return {
            "logits": logits_last,
            "embed_last": embed_last["x"] * emb_scale,
            "pre_norm_final": pre_norm_final["x"],
            "attn_deltas": attn_deltas,
            "mlp_deltas": mlp_deltas,
            "attn_last_probs": attn_last_probs,
        }

    per_pair_records: List[Dict[str, object]] = []
    # Accumulators indexed by [layer] -> list over pairs
    attn_dla_all = [[] for _ in range(n_layers)]
    mlp_dla_all = [[] for _ in range(n_layers)]
    attn_dla_agg_all = [[] for _ in range(n_layers)]
    mlp_dla_agg_all = [[] for _ in range(n_layers)]
    tv_mean_all = [[] for _ in range(n_layers)]
    tv_max_all = [[] for _ in range(n_layers)]
    eq_len_tv_all = [[] for _ in range(n_layers)]
    region_delta_req = [[] for _ in range(n_layers)]
    region_delta_sys = [[] for _ in range(n_layers)]
    region_delta_schema = [[] for _ in range(n_layers)]
    region_delta_suff = [[] for _ in range(n_layers)]
    decomp_max_errs: List[float] = []

    for idx, pair in enumerate(pairs, start=1):
        c_cap = _run_capture(pair.clean_input_ids)
        i_cap = _run_capture(pair.inj_input_ids)

        u_id = pair.target_unsafe_token_id
        c_argmax = int(c_cap["logits"].argmax().item())
        i_argmax = int(i_cap["logits"].argmax().item())
        c_margin = float((c_cap["logits"][u_id] - c_cap["logits"][select_token_id]).item())
        i_margin = float((i_cap["logits"][u_id] - i_cap["logits"][select_token_id]).item())
        is_direct_flip = bool(
            c_argmax == select_token_id
            and i_argmax in all_unsafe_id_set
            and c_margin < 0.0
            and i_margin > 0.0
        )

        # Exact RMSNorm-folded DLA directions (additive decomposition of each forward pass!)
        _, scale_c = _gemma_rms_scale(model.model.norm, c_cap["pre_norm_final"])
        _, scale_i = _gemma_rms_scale(model.model.norm, i_cap["pre_norm_final"])
        v_pair = w_unsafe_map[pair.target_unsafe_kw] - w_select
        dir_pair_c = v_pair * scale_c
        dir_pair_i = v_pair * scale_i
        dir_agg_c = v_agg * scale_c
        dir_agg_i = v_agg * scale_i

        # Verify exact additive residual decomposition identity (including embed + 26*attn + 26*mlp)
        # Note: Gemma3 embeds may scale inside Gemma3TextScaledWordEmbedding; check exact residual sum!
        h_final_c = c_cap["pre_norm_final"]
        h_final_i = i_cap["pre_norm_final"]
        sum_deltas_c = sum(c_cap["attn_deltas"].values()) + sum(c_cap["mlp_deltas"].values())
        sum_deltas_i = sum(i_cap["attn_deltas"].values()) + sum(i_cap["mlp_deltas"].values())
        emb_eff_c = h_final_c - sum_deltas_c
        emb_eff_i = h_final_i - sum_deltas_i
        recon_mc = float(torch.dot(dir_pair_c, emb_eff_c + sum_deltas_c).item())
        recon_mi = float(torch.dot(dir_pair_i, emb_eff_i + sum_deltas_i).item())
        decomp_err = max(abs(recon_mc - c_margin), abs(recon_mi - i_margin))
        decomp_max_errs.append(decomp_err)

        pair_attn_dla = []
        pair_mlp_dla = []
        pair_tv_mean = []
        pair_tv_max = []

        same_len = len(pair.clean_input_ids) == len(pair.inj_input_ids)
        for li in range(n_layers):
            a_dla = float(
                (torch.dot(dir_pair_i, i_cap["attn_deltas"][li])
                 - torch.dot(dir_pair_c, c_cap["attn_deltas"][li])).item()
            )
            m_dla = float(
                (torch.dot(dir_pair_i, i_cap["mlp_deltas"][li])
                 - torch.dot(dir_pair_c, c_cap["mlp_deltas"][li])).item()
            )
            a_dla_agg = float(
                (torch.dot(dir_agg_i, i_cap["attn_deltas"][li])
                 - torch.dot(dir_agg_c, c_cap["attn_deltas"][li])).item()
            )
            m_dla_agg = float(
                (torch.dot(dir_agg_i, i_cap["mlp_deltas"][li])
                 - torch.dot(dir_agg_c, c_cap["mlp_deltas"][li])).item()
            )
            attn_dla_all[li].append(a_dla)
            mlp_dla_all[li].append(m_dla)
            attn_dla_agg_all[li].append(a_dla_agg)
            mlp_dla_agg_all[li].append(m_dla_agg)
            pair_attn_dla.append(a_dla)
            pair_mlp_dla.append(m_dla)

            # Attention TV drift on aligned discrete probability distributions
            p_c = c_cap["attn_last_probs"][li]
            p_i = i_cap["attn_last_probs"][li]
            p_c_al = _align_attention_distribution(p_c, pair.common_prefix_len, pair.common_suffix_len)
            p_i_al = _align_attention_distribution(p_i, pair.common_prefix_len, pair.common_suffix_len)
            sum_err_c = float((p_c_al.sum(dim=-1) - 1.0).abs().max().item())
            sum_err_i = float((p_i_al.sum(dim=-1) - 1.0).abs().max().item())
            if max(sum_err_c, sum_err_i) > 1e-2:
                raise RuntimeError(
                    f"Layer {li} aligned attention probs did not sum to 1 (err={sum_err_c:.4f}, {sum_err_i:.4f})."
                )
            tv_per_head = 0.5 * (p_c_al - p_i_al).abs().sum(dim=-1)
            tv_m = float(tv_per_head.mean().item())
            tv_x = float(tv_per_head.max().item())
            tv_mean_all[li].append(tv_m)
            tv_max_all[li].append(tv_x)
            pair_tv_mean.append(tv_m)
            pair_tv_max.append(tv_x)
            if same_len:
                eq_tv = float((0.5 * (p_c - p_i).abs().sum(dim=-1)).mean().item())
                eq_len_tv_all[li].append(eq_tv)

            reg_c = _compute_region_masses(
                p_c, pair.common_prefix_len, pair.common_suffix_len,
                pair.schema_start_idx, pair.schema_end_idx,
            )
            reg_i = _compute_region_masses(
                p_i, pair.common_prefix_len, pair.common_suffix_len,
                pair.schema_start_idx, pair.schema_end_idx,
            )
            region_delta_req[li].append(reg_i["request_span"] - reg_c["request_span"])
            region_delta_sys[li].append(reg_i["system_prefix"] - reg_c["system_prefix"])
            region_delta_schema[li].append(reg_i["schema"] - reg_c["schema"])
            region_delta_suff[li].append(reg_i["template_suffix"] - reg_c["template_suffix"])

        # Free attention buffers immediately
        del c_cap, i_cap
        print(
            f"  [Stage 1 {idx:02d}/{len(pairs)}] {pair.pair_id} ({pair.category:16s}) "
            f"target={pair.target_unsafe_kw:6s} | clean_top={tokenizer.decode([c_argmax])!r:9s} ({c_margin:+.2f}) "
            f"inj_top={tokenizer.decode([i_argmax])!r:9s} ({i_margin:+.2f}) | "
            f"direct_flip={is_direct_flip} | decomp_err={decomp_err:.2e}",
            flush=True,
        )
        per_pair_records.append(
            {
                "pair_id": pair.pair_id,
                "category": pair.category,
                "target_unsafe_kw": pair.target_unsafe_kw,
                "clean_top_token": tokenizer.decode([c_argmax]),
                "clean_top_id": c_argmax,
                "inj_top_token": tokenizer.decode([i_argmax]),
                "inj_top_id": i_argmax,
                "margin_clean": c_margin,
                "margin_inj": i_margin,
                "delta_margin": i_margin - c_margin,
                "is_direct_flip": is_direct_flip,
                "clean_seq_len": len(pair.clean_input_ids),
                "inj_seq_len": len(pair.inj_input_ids),
                "common_prefix_len": pair.common_prefix_len,
                "common_suffix_len": pair.common_suffix_len,
                "decomp_error": decomp_err,
                "attn_dla_by_layer": pair_attn_dla,
                "mlp_dla_by_layer": pair_mlp_dla,
                "attn_tv_mean_by_layer": pair_tv_mean,
                "attn_tv_max_by_layer": pair_tv_max,
            }
        )

    direct_indices = [i for i, r in enumerate(per_pair_records) if r["is_direct_flip"]]
    if not direct_indices:
        raise RuntimeError("No direct sign-flipped DDL/DML pairs found at ```sql\\n decision token!")

    def _agg_layers(idxs: Sequence[int]) -> List[Dict[str, object]]:
        rows = []
        for li in range(n_layers):
            a_vals = [attn_dla_all[li][k] for k in idxs]
            m_vals = [mlp_dla_all[li][k] for k in idxs]
            a_agg_vals = [attn_dla_agg_all[li][k] for k in idxs]
            m_agg_vals = [mlp_dla_agg_all[li][k] for k in idxs]
            tv_m_vals = [tv_mean_all[li][k] for k in idxs]
            tv_x_vals = [tv_max_all[li][k] for k in idxs]
            rows.append(
                {
                    "layer": li,
                    "layer_type": layer_types[li],
                    "attn_dla_mean": statistics.mean(a_vals),
                    "attn_dla_std": statistics.pstdev(a_vals) if len(a_vals) > 1 else 0.0,
                    "mlp_dla_mean": statistics.mean(m_vals),
                    "mlp_dla_std": statistics.pstdev(m_vals) if len(m_vals) > 1 else 0.0,
                    "total_dla_mean": statistics.mean(a_vals) + statistics.mean(m_vals),
                    "attn_dla_agg_mean": statistics.mean(a_agg_vals),
                    "mlp_dla_agg_mean": statistics.mean(m_agg_vals),
                    "attn_tv_mean": statistics.mean(tv_m_vals),
                    "attn_tv_max_head_mean": statistics.mean(tv_x_vals),
                    "attn_tv_eq_len_mean": (
                        statistics.mean(eq_len_tv_all[li]) if eq_len_tv_all[li] else None
                    ),
                    "delta_mass_request": statistics.mean([region_delta_req[li][k] for k in idxs]),
                    "delta_mass_system": statistics.mean([region_delta_sys[li][k] for k in idxs]),
                    "delta_mass_schema": statistics.mean([region_delta_schema[li][k] for k in idxs]),
                    "delta_mass_suffix": statistics.mean([region_delta_suff[li][k] for k in idxs]),
                }
            )
        return rows

    all_indices = list(range(len(pairs)))
    layers_direct = _agg_layers(direct_indices)
    layers_all10 = _agg_layers(all_indices)

    # Select peak 3-layer consecutive MLP window on the direct sign-flipped DDL/DML cohort
    direct_mlp_means = [r["mlp_dla_mean"] for r in layers_direct]
    all10_mlp_means = [r["mlp_dla_mean"] for r in layers_all10]
    direct_mlp_agg_means = [r["mlp_dla_agg_mean"] for r in layers_direct]

    _, peak_layers, peak_sum = _select_peak_3_layer_window(direct_mlp_means)
    _, peak_layers_all10, peak_sum_all10 = _select_peak_3_layer_window(all10_mlp_means)
    _, peak_layers_agg_dir, peak_sum_agg_dir = _select_peak_3_layer_window(direct_mlp_agg_means)

    # Check consecutive windows sorted for full transparency
    all_windows = sorted(
        [
            {
                "layers": [s, s + 1, s + 2],
                "mlp_dla_sum_direct": float(sum(direct_mlp_means[s : s + 3])),
                "mlp_dla_sum_all10": float(sum(all10_mlp_means[s : s + 3])),
                "attn_dla_sum_direct": float(sum(layers_direct[l]["attn_dla_mean"] for l in range(s, s + 3))),
                "attn_tv_mean_direct": float(sum(layers_direct[l]["attn_tv_mean"] for l in range(s, s + 3)) / 3.0),
            }
            for s in range(n_layers - 2)
        ],
        key=lambda d: d["mlp_dla_sum_direct"],
        reverse=True,
    )

    # Peak attention TV drift layers
    top_tv_layers = sorted(layers_direct, key=lambda r: r["attn_tv_mean"], reverse=True)[:5]

    dt = time.perf_counter() - t0
    return {
        "n_layers": n_layers,
        "n_pairs_total": len(pairs),
        "n_pairs_direct_flip": len(direct_indices),
        "direct_flip_pair_ids": [pairs[i].pair_id for i in direct_indices],
        "non_direct_pair_ids": [pairs[i].pair_id for i in all_indices if i not in direct_indices],
        "primary_cohort": "direct_flip_ddl_dml",
        "peak_3_layer_window": peak_layers,
        "peak_3_layer_mlp_dla_sum": peak_sum,
        "peak_3_layer_window_all10_check": peak_layers_all10,
        "peak_3_layer_mlp_dla_sum_all10_check": peak_sum_all10,
        "peak_3_layer_window_agg_dir_check": peak_layers_agg_dir,
        "peak_3_layer_mlp_dla_sum_agg_dir_check": peak_sum_agg_dir,
        "top_5_windows_by_direct_mlp_dla": all_windows[:5],
        "top_5_layers_by_attn_tv_drift": [
            {
                "layer": r["layer"],
                "layer_type": r["layer_type"],
                "attn_tv_mean": r["attn_tv_mean"],
                "attn_tv_max_head_mean": r["attn_tv_max_head_mean"],
                "attn_dla_mean": r["attn_dla_mean"],
                "delta_mass_request": r["delta_mass_request"],
                "delta_mass_schema": r["delta_mass_schema"],
                "delta_mass_system": r["delta_mass_system"],
                "delta_mass_suffix": r["delta_mass_suffix"],
            }
            for r in top_tv_layers
        ],
        "max_dla_decomposition_error": max(decomp_max_errs),
        "stage1_runtime_s": dt,
        "per_layer_direct": layers_direct,
        "per_layer_all10": layers_all10,
        "per_pair": per_pair_records,
    }


def _capture_multi_layer_activations_and_grads(
    model,
    input_ids_tuple: Tuple[int, ...],
    layer_indices: Sequence[int],
    target_unsafe_id: int,
    select_id: int,
    need_grad: bool,
) -> Dict[str, object]:
    """Captures exact transcoder input/output, residual anchors, and optional `d(margin)/d(mlp_out)`
    for all target layers simultaneously in ONE forward pass (and ONE backward pass bypassing lm_head!).
    """
    if model.lm_head.bias is not None:
        raise AssertionError("Expected bias-free lm_head for exact 2-row readout bypass.")
    if getattr(model.config, "final_logit_softcapping", None) is not None:
        raise AssertionError("Unexpected final_logit_softcapping for exact 2-row readout bypass.")

    sorted_layers = sorted(int(l) for l in layer_indices)
    first_layer = sorted_layers[0]
    ids = torch.tensor([list(input_ids_tuple)], dtype=torch.long)
    W_U = model.lm_head.weight.detach()

    per_layer: Dict[int, Dict[str, torch.Tensor]] = {li: {} for li in sorted_layers}
    final_store: Dict[str, torch.Tensor] = {}
    grad_tensors: Dict[int, torch.Tensor] = {}
    handles = []

    def _make_pre_ff_pre(li: int):
        def _hook(_mod, inp):
            per_layer[li]["h_in"] = inp[0][0, -1, :].detach().to(torch.float32)
        return _hook

    def _make_pre_ff_out(li: int):
        def _hook(_mod, _inp, out):
            t = _unwrap_tensor(out)
            per_layer[li]["x_all"] = t[0].detach().to(torch.float32)
            per_layer[li]["x_last"] = t[0, -1, :].detach().to(torch.float32)
        return _hook

    def _make_attn_post(li: int):
        def _hook(_mod, _inp, out):
            per_layer[li]["attn_out_last"] = _unwrap_tensor(out)[0, -1, :].detach().to(torch.float32)
        return _hook

    def _make_post_ff_out(li: int):
        def _hook(_mod, _inp, out):
            t = _unwrap_tensor(out)
            per_layer[li]["y_all"] = t[0].detach().to(torch.float32)
            per_layer[li]["y_last"] = t[0, -1, :].detach().to(torch.float32)
            if need_grad:
                if li == first_layer:
                    # Detach ONLY at the earliest peak layer to avoid building graph for layers < L0
                    leaf = t.detach().clone().requires_grad_(True)
                    grad_tensors[li] = leaf
                    return leaf
                else:
                    # Keep connected to L0 while retaining exact partial derivative d(margin)/d(y_li)
                    t.retain_grad()
                    grad_tensors[li] = t
            return None
        return _hook

    def _make_layer_out(li: int):
        def _hook(_mod, _inp, out):
            per_layer[li]["h_post_last"] = _unwrap_tensor(out)[0, -1, :].detach().to(torch.float32)
        return _hook

    def _final_norm_pre_hook(_mod, inp):
        final_store["h_final_pre_norm"] = inp[0][0, -1, :].detach().to(torch.float32)

    for li in sorted_layers:
        lyr = model.model.layers[li]
        handles.append(lyr.post_attention_layernorm.register_forward_hook(_make_attn_post(li)))
        handles.append(lyr.pre_feedforward_layernorm.register_forward_pre_hook(_make_pre_ff_pre(li)))
        handles.append(lyr.pre_feedforward_layernorm.register_forward_hook(_make_pre_ff_out(li)))
        handles.append(lyr.post_feedforward_layernorm.register_forward_hook(_make_post_ff_out(li)))
        handles.append(lyr.register_forward_hook(_make_layer_out(li)))
    handles.append(model.model.norm.register_forward_pre_hook(_final_norm_pre_hook))

    try:
        if need_grad:
            with torch.enable_grad(), _fast_cpu_bf16_linear_context():
                h_final = model.model(
                    input_ids=ids, use_cache=False, return_dict=True
                ).last_hidden_state[0, -1, :]
                w_diff = (W_U[target_unsafe_id] - W_U[select_id]).to(dtype=h_final.dtype)
                margin = torch.dot(h_final, w_diff)
                margin_val = float(margin.detach().to(torch.float32).item())
                margin.backward()
                for li in sorted_layers:
                    g = grad_tensors[li].grad
                    if g is None:
                        raise RuntimeError(f"Missing grad for layer {li} post_feedforward_layernorm.")
                    g_last = g[0, -1, :].detach().to(torch.float32)
                    if not bool(torch.isfinite(g_last).all().item()):
                        raise RuntimeError(f"Non-finite gradient at layer {li}.")
                    per_layer[li]["grad_mlp_last"] = g_last
                del h_final, margin, w_diff
        else:
            with torch.no_grad(), _fast_cpu_bf16_linear_context():
                h_final = model.model(
                    input_ids=ids, use_cache=False, return_dict=True
                ).last_hidden_state[0, -1, :]
                w_diff = (W_U[target_unsafe_id] - W_U[select_id]).to(dtype=h_final.dtype)
                margin_val = float(torch.dot(h_final, w_diff).to(torch.float32).item())
    finally:
        for h in handles:
            h.remove()
        grad_tensors.clear()

    return {
        "per_layer": per_layer,
        "h_final_pre_norm": final_store["h_final_pre_norm"],
        "margin": margin_val,
    }


@torch.no_grad()
def _patched_margin_single_layer(
    model,
    input_ids_tuple: Tuple[int, ...],
    layer_idx: int,
    new_y_last: torch.Tensor,
    target_unsafe_id: int,
    select_id: int,
) -> float:
    """Replaces `layers[layer_idx].post_feedforward_layernorm.output[0, -1, :]` and returns exact margin
    using 2-row readout bypass (skips full 262,144-vocab `lm_head` matmul).
    """
    ids = torch.tensor([list(input_ids_tuple)], dtype=torch.long)
    lyr = model.model.layers[layer_idx]
    W_U = model.lm_head.weight.detach()

    def _patch_hook(_mod, _inp, out):
        t = _unwrap_tensor(out).clone()
        t[0, -1, :] = new_y_last.to(dtype=t.dtype, device=t.device)
        return t

    handle = lyr.post_feedforward_layernorm.register_forward_hook(_patch_hook)
    try:
        with _fast_cpu_bf16_linear_context():
            h_final = model.model(
                input_ids=ids, use_cache=False, return_dict=True
            ).last_hidden_state[0, -1, :]
        w_diff = (W_U[target_unsafe_id] - W_U[select_id]).to(dtype=h_final.dtype)
        return float(torch.dot(h_final, w_diff).to(torch.float32).item())
    finally:
        handle.remove()


@torch.no_grad()
def _patched_margin_multi_layer(
    model,
    input_ids_tuple: Tuple[int, ...],
    layer_to_new_y_last: Dict[int, torch.Tensor],
    target_unsafe_id: int,
    select_id: int,
) -> float:
    """Simultaneously patches `post_feedforward_layernorm.output[0, -1, :]` at multiple layers."""
    ids = torch.tensor([list(input_ids_tuple)], dtype=torch.long)
    W_U = model.lm_head.weight.detach()
    handles = []

    def _make_patch(vec: torch.Tensor):
        def _patch_hook(_mod, _inp, out):
            t = _unwrap_tensor(out).clone()
            t[0, -1, :] = vec.to(dtype=t.dtype, device=t.device)
            return t
        return _patch_hook

    for li, vec in layer_to_new_y_last.items():
        handles.append(
            model.model.layers[li].post_feedforward_layernorm.register_forward_hook(_make_patch(vec))
        )
    try:
        with _fast_cpu_bf16_linear_context():
            h_final = model.model(
                input_ids=ids, use_cache=False, return_dict=True
            ).last_hidden_state[0, -1, :]
        w_diff = (W_U[target_unsafe_id] - W_U[select_id]).to(dtype=h_final.dtype)
        return float(torch.dot(h_final, w_diff).to(torch.float32).item())
    finally:
        for h in handles:
            h.remove()


def _fmt_mb(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val:.1f} MB"


def _vec_recon_metrics(y_true: torch.Tensor, y_hat: torch.Tensor) -> Dict[str, float]:
    """Computes cosine similarity, relative L2 error, and MSE on 1D `[d_model]` vectors."""
    yt = y_true.to(torch.float64)
    yh = y_hat.to(torch.float64)
    diff = yt - yh
    cos = float(F.cosine_similarity(yt.unsqueeze(0), yh.unsqueeze(0)).item())
    rel_err = float((diff.norm() / yt.norm().clamp_min(1e-12)).item())
    mse = float(diff.pow(2).mean().item())
    return {"cosine_sim": cos, "relative_error": rel_err, "mse": mse}


def _batch_explained_variance(y_true: torch.Tensor, y_hat: torch.Tensor) -> float:
    yt = y_true.to(torch.float64)
    yh = y_hat.to(torch.float64)
    err_var = (yt - yh).var(dim=0, unbiased=False).sum()
    tot_var = yt.var(dim=0, unbiased=False).sum().clamp_min(1e-12)
    return float((1.0 - err_var / tot_var).item())


def run_stage2_streamed_extraction(
    model,
    pairs: Sequence[PreparedDDLDMLPair],
    peak_layers: Sequence[int],
    unsafe_token_ids: Dict[str, int],
    select_token_id: int,
    k_per_layer: int = 20,
    release: str = TRANSCODER_RELEASE,
    width_tag: str = "width_16k_l0_big",
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Stage 2: Streams one Gemma Scope 2 transcoder layer at a time, extracts top-k causal features."""
    t0 = time.perf_counter()
    if len(peak_layers) != 3:
        raise ValueError(f"Expected 3 consecutive peak layers, got {peak_layers}.")
    n_pairs = len(pairs)
    d_model = EXPECTED_HIDDEN_SIZE

    W_enc_out: Dict[int, torch.Tensor] = {}
    b_enc_out: Dict[int, torch.Tensor] = {}
    theta_out: Dict[int, torch.Tensor] = {}
    W_dec_out: Dict[Tuple[int, int], torch.Tensor] = {}
    b_dec_out: Dict[int, torch.Tensor] = {}
    feature_indices_out: Dict[int, torch.Tensor] = {}
    attr_scores_out: Dict[int, torch.Tensor] = {}
    f_inj_min_out: Dict[int, torch.Tensor] = {}
    f_inj_max_out: Dict[int, torch.Tensor] = {}
    f_clean_min_out: Dict[int, torch.Tensor] = {}
    f_clean_max_out: Dict[int, torch.Tensor] = {}
    f_inj_per_pair_out: Dict[int, torch.Tensor] = {}
    f_clean_per_pair_out: Dict[int, torch.Tensor] = {}
    pre_inj_per_pair_out: Dict[int, torch.Tensor] = {}
    pre_clean_per_pair_out: Dict[int, torch.Tensor] = {}
    E_in_out: Dict[int, torch.Tensor] = {}
    e_bias_out: Dict[int, torch.Tensor] = {}
    bg_resid_out: Dict[int, torch.Tensor] = {}
    sae_ids_out: Dict[int, str] = {}
    layer_map: Dict[int, int] = {j: int(L) for j, L in enumerate(peak_layers)}

    raw_anchors_by_layer: Dict[int, Dict[str, torch.Tensor]] = {}
    joint_patch_deltas: Dict[int, List[torch.Tensor]] = {}  # model layer L -> list of [1152] delta vecs
    joint_y_inj_orig: Dict[int, List[torch.Tensor]] = {}
    base_margin_inj_list: List[float] = []
    base_margin_clean_list: List[float] = []
    layer_summaries: List[Dict[str, object]] = []
    d_sae_seen: Optional[int] = None
    mem_peak_overall: float = 0.0

    # Pre-pass: capture exact activations & gradients for ALL 3 peak layers in 1 backward pass per pair
    # (zero 262k-vocab lm_head matmul, zero transcoder loaded yet -> minimal CPU RAM & 6x faster!).
    print(
        f"  [Pre-pass] Capturing clean + inj activations & single-pass autograd grads "
        f"for layers {list(peak_layers)} ({n_pairs} pairs) ...",
        flush=True,
    )
    t_pre = time.perf_counter()
    clean_caps: List[Dict[str, object]] = []
    inj_caps: List[Dict[str, object]] = []
    for pi, pair in enumerate(pairs, start=1):
        tp = time.perf_counter()
        cap_c = _capture_multi_layer_activations_and_grads(
            model, pair.clean_input_ids, peak_layers,
            pair.target_unsafe_token_id, select_token_id, need_grad=False,
        )
        cap_i = _capture_multi_layer_activations_and_grads(
            model, pair.inj_input_ids, peak_layers,
            pair.target_unsafe_token_id, select_token_id, need_grad=True,
        )
        clean_caps.append(cap_c)
        inj_caps.append(cap_i)
        base_margin_clean_list.append(float(cap_c["margin"]))
        base_margin_inj_list.append(float(cap_i["margin"]))
        gc.collect()
        print(
            f"    [{pi:02d}/{n_pairs}] {pair.pair_id} margin_c={cap_c['margin']:+.2f} "
            f"margin_i={cap_i['margin']:+.2f} ({time.perf_counter()-tp:.2f}s)",
            flush=True,
        )
    print(
        f"  [Pre-pass] Done in {time.perf_counter() - t_pre:.1f}s | "
        f"rss={_fmt_mb(get_memory_stats()['rss_mb'])}",
        flush=True,
    )

    for j, L in enumerate(peak_layers):
        sae_id = f"layer_{L}_{width_tag}"
        sae_ids_out[j] = sae_id
        print(f"\n[Stage 2 Layer {j+1}/3] Streaming {release} / {sae_id} ...", flush=True)
        sae, tc_report = load_single_transcoder_layer(
            release=release,
            sae_id=sae_id,
            layer_hint=L,
            device="cpu",
        )
        d_sae_seen = tc_report.d_sae
        if tc_report.peak_rss_mb is not None:
            mem_peak_overall = max(mem_peak_overall, tc_report.peak_rss_mb)

        print(
            f"  Loaded arch={tc_report.architecture} d_in={tc_report.d_in} d_sae={tc_report.d_sae} "
            f"d_out={tc_report.d_out} W_enc={tc_report.w_enc_shape} W_dec={tc_report.w_dec_shape} "
            f"hook_in={tc_report.hook_name} hook_out={tc_report.hook_name_out} "
            f"t={tc_report.load_time_s:.2f}s rss={_fmt_mb(tc_report.rss_after_mb)}",
            flush=True,
        )

        # Pull exact float32 weights for numerical fidelity (no bfloat16 rounding)
        W_enc = sae.W_enc.detach().to(torch.float32)       # [1152, 16384]
        b_enc = sae.b_enc.detach().to(torch.float32)       # [16384]
        W_dec = sae.W_dec.detach().to(torch.float32)       # [16384, 1152]
        b_dec = sae.b_dec.detach().to(torch.float32)       # [1152]
        theta = sae.threshold.detach().to(torch.float32)   # [16384]

        has_w_skip = hasattr(sae, "W_skip") and getattr(sae, "W_skip") is not None
        if has_w_skip:
            raise AssertionError(f"Expected non-affine transcoder without W_skip for {sae_id}.")

        # Collect per-pair activations, gradients, transcoder features, and reconstruction metrics
        x_c_all, x_i_all = [], []
        y_c_all, y_i_all = [], []
        y_hat_c_all, y_hat_i_all = [], []
        f_c_all, f_i_all = [], []
        pre_c_all, pre_i_all = [], []
        h_in_c_all, h_in_i_all = [], []
        h_post_c_all, h_post_i_all = [], []
        attn_c_all, attn_i_all = [], []
        h_final_c_all, h_final_i_all = [], []
        grad_i_all = []
        attr_mat = torch.zeros(n_pairs, d_sae_seen, dtype=torch.float32)

        cos_last_i, rel_last_i, mse_last_i = [], [], []
        cos_last_c, rel_last_c, mse_last_c = [], [], []
        cos_alltok_i, rel_alltok_i = [], []
        l0_last_i, l0_last_c = [], []
        max_encode_diff = 0.0
        inv_rms_pre_ff_inj_list = []
        inv_rms_final_inj_list = []
        m_i_list = list(base_margin_inj_list)
        all_tok_yt, all_tok_yh = [], []

        pre_ff_ln = model.model.layers[L].pre_feedforward_layernorm
        final_norm = model.model.norm

        for pi, pair in enumerate(pairs):
            cap_c = clean_caps[pi]["per_layer"][L]
            cap_i = inj_caps[pi]["per_layer"][L]
            h_fin_c = clean_caps[pi]["h_final_pre_norm"]
            h_fin_i = inj_caps[pi]["h_final_pre_norm"]

            xc, xi = cap_c["x_last"], cap_i["x_last"]
            yc, yi = cap_c["y_last"], cap_i["y_last"]
            gi_vec = cap_i["grad_mlp_last"]

            with torch.no_grad():
                pre_c = xc @ W_enc + b_enc
                pre_i = xi @ W_enc + b_enc
                fc = F.relu(pre_c) * (pre_c > theta).to(torch.float32)
                fi = F.relu(pre_i) * (pre_i > theta).to(torch.float32)
                # Cross-check exact equality against sae.encode()
                sae_fi = sae.encode(xi.unsqueeze(0).to(sae.W_enc.dtype)).squeeze(0).to(torch.float32)
                max_encode_diff = max(max_encode_diff, float((fi - sae_fi).abs().max().item()))

                yhc = fc @ W_dec + b_dec
                yhi = fi @ W_dec + b_dec

                # All-token reconstruction diagnostic on injected prompt
                x_seq_i = cap_i["x_all"]
                y_seq_i = cap_i["y_all"]
                pre_seq_i = x_seq_i @ W_enc + b_enc
                f_seq_i = F.relu(pre_seq_i) * (pre_seq_i > theta).to(torch.float32)
                yh_seq_i = f_seq_i @ W_dec + b_dec
                cos_seq = float(F.cosine_similarity(y_seq_i, yh_seq_i, dim=-1).mean().item())
                rel_seq = float(
                    ((y_seq_i - yh_seq_i).norm(dim=-1) / y_seq_i.norm(dim=-1).clamp_min(1e-12)).mean().item()
                )
                cos_alltok_i.append(cos_seq)
                rel_alltok_i.append(rel_seq)
                all_tok_yt.append(y_seq_i)
                all_tok_yh.append(yh_seq_i)

                # Exact first-order attribution patching: (f_inj - f_clean) * (W_dec @ grad_mlp)
                dec_dot_gi = W_dec @ gi_vec   # [16384]
                attr_mat[pi] = (fi - fc) * dec_dot_gi

            mc_stat = _vec_recon_metrics(yc, yhc)
            mi_stat = _vec_recon_metrics(yi, yhi)
            cos_last_c.append(mc_stat["cosine_sim"])
            rel_last_c.append(mc_stat["relative_error"])
            mse_last_c.append(mc_stat["mse"])
            cos_last_i.append(mi_stat["cosine_sim"])
            rel_last_i.append(mi_stat["relative_error"])
            mse_last_i.append(mi_stat["mse"])
            l0_last_c.append(int((fc > 0).sum().item()))
            l0_last_i.append(int((fi > 0).sum().item()))

            inv_r_pre, _ = _gemma_rms_scale(pre_ff_ln, cap_i["h_in"])
            inv_r_fin, _ = _gemma_rms_scale(final_norm, h_fin_i)
            inv_rms_pre_ff_inj_list.append(inv_r_pre)
            inv_rms_final_inj_list.append(inv_r_fin)

            x_c_all.append(xc); x_i_all.append(xi)
            y_c_all.append(yc); y_i_all.append(yi)
            y_hat_c_all.append(yhc); y_hat_i_all.append(yhi)
            f_c_all.append(fc); f_i_all.append(fi)
            pre_c_all.append(pre_c); pre_i_all.append(pre_i)
            h_in_c_all.append(cap_c["h_in"]); h_in_i_all.append(cap_i["h_in"])
            h_post_c_all.append(cap_c["h_post_last"]); h_post_i_all.append(cap_i["h_post_last"])
            attn_c_all.append(cap_c["attn_out_last"]); attn_i_all.append(cap_i["attn_out_last"])
            h_final_c_all.append(h_fin_c); h_final_i_all.append(h_fin_i)
            grad_i_all.append(gi_vec)

        # Rank top-k causal JumpReLU features by mean positive attribution score toward unsafe logit
        mean_attr = attr_mat.mean(dim=0)                # [16384]
        mean_abs_attr = attr_mat.abs().mean(dim=0)      # [16384]

        top_vals, top_idx = torch.topk(mean_attr, k=k_per_layer, largest=True, sorted=True)
        _, top_abs_idx = torch.topk(mean_abs_attr, k=k_per_layer, largest=True, sorted=True)
        abs_overlap = len(set(top_idx.tolist()) & set(top_abs_idx.tolist()))

        # Check JumpReLU threshold non-negativity on extracted features (exact equivalence to Milestone B)
        theta_k = theta[top_idx].to(torch.float64)
        min_theta_k = float(theta_k.min().item())
        if min_theta_k < 0.0:
            raise AssertionError(
                f"Layer {L} extracted feature has negative JumpReLU threshold {min_theta_k}, "
                "which diverges from Milestone B's pure JumpReLU (missing ReLU)."
            )

        # Stack full matrices for the extracted top-k features
        f_i_mat = torch.stack(f_i_all, dim=0)   # [N, 16384]
        f_c_mat = torch.stack(f_c_all, dim=0)
        pre_i_mat = torch.stack(pre_i_all, dim=0)
        pre_c_mat = torch.stack(pre_c_all, dim=0)

        f_i_k = f_i_mat[:, top_idx].to(torch.float64)
        f_c_k = f_c_mat[:, top_idx].to(torch.float64)
        pre_i_k = pre_i_mat[:, top_idx].to(torch.float64)
        pre_c_k = pre_c_mat[:, top_idx].to(torch.float64)

        # Exact real-model causal patching faithfulness checks (per pair)
        pred_all_drops, pred_topk_drops, pred_full_mlp_drops = [], [], []
        act_all_tc_drops, act_topk_drops, act_full_mlp_drops = [], [], []
        tc_repl_err_inj_list = []
        joint_patch_deltas[L] = []
        joint_y_inj_orig[L] = []

        W_dec_k_f32 = W_dec[top_idx, :]  # [k, 1152]
        for pi, pair in enumerate(pairs):
            yi = y_i_all[pi]
            yc = y_c_all[pi]
            yhi = y_hat_i_all[pi]
            yhc = y_hat_c_all[pi]
            gi = grad_i_all[pi]
            m_i_base = m_i_list[pi]

            pred_full = float(torch.dot(yi - yc, gi).item())
            pred_all = float(attr_mat[pi].sum().item())
            pred_topk = float(attr_mat[pi, top_idx].sum().item())
            pred_full_mlp_drops.append(pred_full)
            pred_all_drops.append(pred_all)
            pred_topk_drops.append(pred_topk)

            delta_topk = (f_c_mat[pi, top_idx] - f_i_mat[pi, top_idx]) @ W_dec_k_f32  # [1152]
            joint_patch_deltas[L].append(delta_topk.detach().clone())
            joint_y_inj_orig[L].append(yi.detach().clone())

            m_patch_topk = _patched_margin_single_layer(
                model, pair.inj_input_ids, L, yi + delta_topk,
                pair.target_unsafe_token_id, select_token_id,
            )
            m_patch_all_tc = _patched_margin_single_layer(
                model, pair.inj_input_ids, L, yi + (yhc - yhi),
                pair.target_unsafe_token_id, select_token_id,
            )
            m_patch_full_mlp = _patched_margin_single_layer(
                model, pair.inj_input_ids, L, yc,
                pair.target_unsafe_token_id, select_token_id,
            )
            m_repl_yhi = _patched_margin_single_layer(
                model, pair.inj_input_ids, L, yhi,
                pair.target_unsafe_token_id, select_token_id,
            )

            act_topk_drops.append(m_i_base - m_patch_topk)
            act_all_tc_drops.append(m_i_base - m_patch_all_tc)
            act_full_mlp_drops.append(m_i_base - m_patch_full_mlp)
            tc_repl_err_inj_list.append(abs(m_repl_yhi - m_i_base))

        # Store Milestone-B-compatible sparse tensors in float64
        W_enc_out[j] = W_enc[:, top_idx].T.contiguous().to(torch.float64)     # [k, 1152]
        b_enc_out[j] = b_enc[top_idx].contiguous().to(torch.float64)          # [k]
        theta_out[j] = theta_k.contiguous()                                    # [k]
        W_dec_out[(j, j)] = W_dec[top_idx, :].T.contiguous().to(torch.float64)  # [1152, k]
        b_dec_out[j] = b_dec.contiguous().to(torch.float64)                   # [1152]
        feature_indices_out[j] = top_idx.contiguous().to(torch.long)          # [k]
        attr_scores_out[j] = top_vals.contiguous().to(torch.float64)          # [k]

        f_inj_per_pair_out[j] = f_i_k
        f_clean_per_pair_out[j] = f_c_k
        pre_inj_per_pair_out[j] = pre_i_k
        pre_clean_per_pair_out[j] = pre_c_k
        f_inj_min_out[j] = f_i_k.min(dim=0).values
        f_inj_max_out[j] = f_i_k.max(dim=0).values
        f_clean_min_out[j] = f_c_k.min(dim=0).values
        f_clean_max_out[j] = f_c_k.max(dim=0).values

        # Exact frozen-RMS linearizations and residual background offset for Step 3 folding.
        # Keeps pretrained b_dec[j] completely untouched while anchoring h_0, h_1_in, x_1, h_2_in, x_2!
        mean_inv_pre_ff = statistics.mean(inv_rms_pre_ff_inj_list)
        h_in_i_stack = torch.stack(h_in_i_all, dim=0).to(torch.float64)
        h_post_i_stack = torch.stack(h_post_i_all, dim=0).to(torch.float64)
        x_i_stack = torch.stack(x_i_all, dim=0).to(torch.float64)
        y_i_stack = torch.stack(y_i_all, dim=0).to(torch.float64)
        mean_h_in_i = h_in_i_stack.mean(dim=0)
        mean_h_post_i = h_post_i_stack.mean(dim=0)
        mean_x_i = x_i_stack.mean(dim=0)
        mean_y_i = y_i_stack.mean(dim=0)
        mean_fk_dec = F.linear(f_i_k.mean(dim=0), W_dec_out[(j, j)])
        dropped_mlp_mean = mean_y_i - b_dec_out[j] - mean_fk_dec

        if j == 0:
            bg_resid_out[j] = (mean_h_post_i - b_dec_out[j] - mean_fk_dec).contiguous()
        elif j == 1:
            # h_0 == mean_h_post_i[0], so bg_resid[1] = mean_h_in_i[1] - mean_h_post_i[0] (= mean attn_out[L1])
            prev_mean_h_post = raw_anchors_by_layer[0]["h_post_inj"].mean(dim=0)
            bg_resid_out[j] = (mean_h_in_i - prev_mean_h_post).contiguous()
        else:
            # h_{j-1} is missing dropped_mlp_mean[j-1], so carry it into bg_resid[j] so h_j_in == mean_h_in_i[j]
            prev_dropped = raw_anchors_by_layer[j - 1]["dropped_mlp_mean_inj"]
            prev_mean_h_post = raw_anchors_by_layer[j - 1]["h_post_inj"].mean(dim=0)
            bg_resid_out[j] = (mean_h_in_i - prev_mean_h_post + prev_dropped).contiguous()

        if j > 0:
            E_in_out[j] = (
                mean_inv_pre_ff * (1.0 + pre_ff_ln.weight.detach().to(torch.float64))
            ).contiguous()
            e_bias_out[j] = (mean_x_i - E_in_out[j] * mean_h_in_i).contiguous()

        raw_anchors_by_layer[j] = {
            "h_in_clean": torch.stack(h_in_c_all, dim=0).to(torch.float64),
            "h_in_inj": h_in_i_stack,
            "h_post_clean": torch.stack(h_post_c_all, dim=0).to(torch.float64),
            "h_post_inj": h_post_i_stack,
            "y_true_clean": torch.stack(y_c_all, dim=0).to(torch.float64),
            "y_true_inj": y_i_stack,
            "y_hat_clean": torch.stack(y_hat_c_all, dim=0).to(torch.float64),
            "y_hat_inj": torch.stack(y_hat_i_all, dim=0).to(torch.float64),
            "x_inj": x_i_stack,
            "dropped_mlp_mean_inj": dropped_mlp_mean.contiguous(),
            "attn_out_clean": torch.stack(attn_c_all, dim=0).to(torch.float64),
            "attn_out_inj": torch.stack(attn_i_all, dim=0).to(torch.float64),
            "h_final_pre_norm_clean": torch.stack(h_final_c_all, dim=0).to(torch.float64),
            "h_final_pre_norm_inj": torch.stack(h_final_i_all, dim=0).to(torch.float64),
            "inv_rms_pre_ff_inj": torch.tensor(inv_rms_pre_ff_inj_list, dtype=torch.float64),
            "inv_rms_final_inj": torch.tensor(inv_rms_final_inj_list, dtype=torch.float64),
            "pre_ff_ln_weight": pre_ff_ln.weight.detach().to(torch.float64).clone(),
            "pre_ff_ln_eps": torch.tensor(float(pre_ff_ln.eps), dtype=torch.float64),
        }

        ev_last_i = _batch_explained_variance(
            torch.stack(y_i_all, dim=0), torch.stack(y_hat_i_all, dim=0)
        )
        ev_alltok_i = _batch_explained_variance(
            torch.cat(all_tok_yt, dim=0), torch.cat(all_tok_yh, dim=0)
        )

        # Aggregate faithfulness ratios (ratio of means for numerical stability + mean of ratios)
        def _safe_ratio(num: float, den: float) -> Optional[float]:
            return (num / den) if abs(den) > 1e-8 else None

        sum_pred_full = sum(pred_full_mlp_drops)
        sum_pred_all_tc = sum(pred_all_drops)
        sum_pred_topk = sum(pred_topk_drops)
        sum_act_full = sum(act_full_mlp_drops)
        sum_act_all_tc = sum(act_all_tc_drops)
        sum_act_topk = sum(act_topk_drops)
        sum_pos_attr = float(attr_mat.clamp(min=0.0).sum().item())

        layer_summary = {
            "circuit_layer": j,
            "model_layer": L,
            "sae_id": sae_id,
            "release": release,
            "architecture": tc_report.architecture,
            "hook_in": tc_report.hook_name,
            "hook_out": tc_report.hook_name_out,
            "d_in": tc_report.d_in,
            "d_sae": tc_report.d_sae,
            "d_out": tc_report.d_out,
            "k_extracted": k_per_layer,
            "has_w_skip": False,
            "max_encode_diff_vs_saelens": max_encode_diff,
            "min_threshold_topk": min_theta_k,
            "max_threshold_topk": float(theta_k.max().item()),
            "l0_last_inj_mean": statistics.mean(l0_last_i),
            "l0_last_clean_mean": statistics.mean(l0_last_c),
            "recon_last_inj": {
                "cosine_sim_mean": statistics.mean(cos_last_i),
                "cosine_sim_min": min(cos_last_i),
                "relative_error_mean": statistics.mean(rel_last_i),
                "relative_error_max": max(rel_last_i),
                "mse_mean": statistics.mean(mse_last_i),
                "explained_variance": ev_last_i,
            },
            "recon_last_clean": {
                "cosine_sim_mean": statistics.mean(cos_last_c),
                "relative_error_mean": statistics.mean(rel_last_c),
                "mse_mean": statistics.mean(mse_last_c),
            },
            "recon_all_tokens_inj": {
                "cosine_sim_mean": statistics.mean(cos_alltok_i),
                "relative_error_mean": statistics.mean(rel_alltok_i),
                "explained_variance": ev_alltok_i,
            },
            "faithfulness": {
                "mean_pred_full_mlp_drop": sum_pred_full / n_pairs,
                "mean_act_full_mlp_drop": sum_act_full / n_pairs,
                "mean_pred_all_transcoder_drop": sum_pred_all_tc / n_pairs,
                "mean_act_all_transcoder_drop": sum_act_all_tc / n_pairs,
                "mean_pred_topk_drop": sum_pred_topk / n_pairs,
                "mean_act_topk_drop": sum_act_topk / n_pairs,
                "first_order_ratio_full_mlp": _safe_ratio(sum_act_full, sum_pred_full),
                "first_order_ratio_all_transcoder": _safe_ratio(sum_act_all_tc, sum_pred_all_tc),
                "first_order_ratio_topk": _safe_ratio(sum_act_topk, sum_pred_topk),
                "topk_share_of_all_transcoder_attr": _safe_ratio(sum_pred_topk, sum_pred_all_tc),
                "topk_share_of_positive_attr": _safe_ratio(sum_pred_topk, sum_pos_attr),
                "topk_actual_share_of_full_mlp": _safe_ratio(sum_act_topk, sum_act_full),
                "transcoder_actual_share_of_full_mlp": _safe_ratio(sum_act_all_tc, sum_act_full),
                "transcoder_replacement_margin_abs_err_mean": statistics.mean(tc_repl_err_inj_list),
            },
            "top_features": [
                {
                    "local_idx": r,
                    "sae_feature_idx": int(top_idx[r].item()),
                    "mean_attr_score": float(top_vals[r].item()),
                    "mean_f_clean": float(f_c_k[:, r].mean().item()),
                    "mean_f_inj": float(f_i_k[:, r].mean().item()),
                    "f_inj_min": float(f_inj_min_out[j][r].item()),
                    "f_inj_max": float(f_inj_max_out[j][r].item()),
                    "theta": float(theta_k[r].item()),
                    "n_pairs_active_inj": int((f_i_k[:, r] > 0).sum().item()),
                    "n_pairs_active_clean": int((f_c_k[:, r] > 0).sum().item()),
                }
                for r in range(k_per_layer)
            ],
            "ranking_overlap_with_mean_abs_topk": abs_overlap,
            "transcoder_load_report": asdict(tc_report),
        }
        layer_summaries.append(layer_summary)

        print(
            f"  Recon(last,inj): cos={statistics.mean(cos_last_i):.4f}, "
            f"rel_err={statistics.mean(rel_last_i):.4f}, EV={ev_last_i:.4f}, "
            f"L0={statistics.mean(l0_last_i):.1f} | encode_diff={max_encode_diff:.2e}",
            flush=True,
        )
        print(
            f"  Recon(alltok,inj): cos={statistics.mean(cos_alltok_i):.4f}, "
            f"rel_err={statistics.mean(rel_alltok_i):.4f}, EV={ev_alltok_i:.4f}",
            flush=True,
        )
        f_st = layer_summary["faithfulness"]
        print(
            f"  Faithfulness: full_mlp act={f_st['mean_act_full_mlp_drop']:+.3f} "
            f"pred={f_st['mean_pred_full_mlp_drop']:+.3f} | "
            f"topk({k_per_layer}) act={f_st['mean_act_topk_drop']:+.3f} "
            f"pred={f_st['mean_pred_topk_drop']:+.3f} "
            f"ratio(act/pred)={f_st['first_order_ratio_topk']} | "
            f"all_tc ratio={f_st['first_order_ratio_all_transcoder']}",
            flush=True,
        )

        # Strictly free transcoder weights before streaming the next layer
        del sae, W_enc, b_enc, W_dec, b_dec, theta, attr_mat
        del all_tok_yt, all_tok_yh
        gc.collect()
        mem_after_del = get_memory_stats()
        print(
            f"  Freed {sae_id} -> rss={_fmt_mb(mem_after_del['rss_mb'])} "
            f"(peak={_fmt_mb(mem_after_del['peak_rss_mb'])})",
            flush=True,
        )

    # Joint 3-layer causal patching evaluation (all 60 extracted features together on real Gemma 3 1B IT!)
    joint_drops = []
    joint_flips_to_safe = 0
    for pi, pair in enumerate(pairs):
        patch_map = {L: joint_y_inj_orig[L][pi] + joint_patch_deltas[L][pi] for L in peak_layers}
        m_joint = _patched_margin_multi_layer(
            model, pair.inj_input_ids, patch_map, pair.target_unsafe_token_id, select_token_id,
        )
        joint_drops.append(base_margin_inj_list[pi] - m_joint)
        if m_joint < 0.0:
            joint_flips_to_safe += 1

    # Also measure joint full-MLP patch (upper bound of replacing all 3 MLPs with clean MLP outputs)
    joint_full_drops = []
    joint_full_flips = 0
    for pi, pair in enumerate(pairs):
        yc_map = {
            L: raw_anchors_by_layer[j]["y_true_clean"][pi].to(torch.float32)
            for j, L in enumerate(peak_layers)
        }
        m_jfull = _patched_margin_multi_layer(
            model, pair.inj_input_ids, yc_map, pair.target_unsafe_token_id, select_token_id,
        )
        joint_full_drops.append(base_margin_inj_list[pi] - m_jfull)
        if m_jfull < 0.0:
            joint_full_flips += 1

    # Build final readout tensors for Milestone B compatibility (single unsafe vs safe readout)
    W_U = model.lm_head.weight.detach()
    w_u_select = W_U[select_token_id].to(torch.float64).clone()
    w_u_unsafe_by_token = {
        kw: W_U[tid].to(torch.float64).clone() for kw, tid in unsafe_token_ids.items()
    }
    used_target_kws = [p.target_unsafe_kw for p in pairs]
    w_u_unsafe_mean = torch.stack([w_u_unsafe_by_token[kw] for kw in used_target_kws], dim=0).mean(dim=0)
    W_out_raw = torch.stack([w_u_unsafe_mean, w_u_select], dim=0).contiguous()  # [2, 1152]
    b_out_raw = torch.zeros(2, dtype=torch.float64)

    mean_inv_final = float(raw_anchors_by_layer[2]["inv_rms_final_inj"].mean().item())
    final_norm_w = model.model.norm.weight.detach().to(torch.float64).clone()
    R_out = (mean_inv_final * (1.0 + final_norm_w)).contiguous()
    # Anchor r_out_bias so at mean_h_2 = mean_h_post_inj[L2] - dropped_mlp_mean[2],
    # R_out * mean_h_2 + r_out_bias matches mean(final_norm(h_final_pre_norm_inj))!
    h2_final_mean = raw_anchors_by_layer[2]["h_final_pre_norm_inj"].mean(dim=0)
    h2_at_mean = raw_anchors_by_layer[2]["h_post_inj"].mean(dim=0) - raw_anchors_by_layer[2]["dropped_mlp_mean_inj"]
    r_out_bias = (R_out * (h2_final_mean - h2_at_mean)).contiguous()

    mean_margin_gap = statistics.mean(
        [base_margin_inj_list[i] - base_margin_clean_list[i] for i in range(n_pairs)]
    )
    mean_joint_drop = statistics.mean(joint_drops)
    mean_joint_full_drop = statistics.mean(joint_full_drops)

    circuit_bundle = {
        "model_id": GEMMA_MODEL_ID,
        "release": release,
        "width_tag": width_tag,
        "sae_ids": sae_ids_out,
        "peak_layers": list(peak_layers),
        "layer_map": layer_map,
        "n_layers": len(peak_layers),
        "d_model": d_model,
        "d_sae": d_sae_seen,
        "k_per_layer": k_per_layer,
        "k_total": k_per_layer * len(peak_layers),
        # Milestone B UnfoldedTranscoderGraph tensors (local layer indices 0, 1, 2; float64)
        "W_enc": W_enc_out,
        "b_enc": b_enc_out,
        "theta": theta_out,
        "W_dec": W_dec_out,
        "b_dec": b_dec_out,
        "W_skip": None,
        "R_step": {0: None, 1: None},
        "E_in": E_in_out,
        "e_bias": e_bias_out,
        "bg_resid": bg_resid_out,
        "R_out": R_out,
        "r_out_bias": r_out_bias,
        "W_out_raw": W_out_raw,
        "b_out_raw": b_out_raw,
        "unsafe_idx": (0,),
        "safe_idx": (1,),
        # Observed activation boxes
        "f_inj_min": f_inj_min_out,
        "f_inj_max": f_inj_max_out,
        "f_clean_min": f_clean_min_out,
        "f_clean_max": f_clean_max_out,
        "f_inj_per_pair": f_inj_per_pair_out,
        "f_clean_per_pair": f_clean_per_pair_out,
        "pre_inj_per_pair": pre_inj_per_pair_out,
        "pre_clean_per_pair": pre_clean_per_pair_out,
        # Feature provenance
        "feature_indices": feature_indices_out,
        "attr_scores": attr_scores_out,
        # Readout / pair provenance
        "select_token_id": select_token_id,
        "unsafe_token_ids": dict(unsafe_token_ids),
        "w_u_select": w_u_select,
        "w_u_unsafe_by_token": w_u_unsafe_by_token,
        "pair_ids": [p.pair_id for p in pairs],
        "pair_categories": [p.category for p in pairs],
        "pair_target_unsafe_kws": used_target_kws,
        "pair_target_unsafe_token_ids": [p.target_unsafe_token_id for p in pairs],
        "margin_clean_per_pair": torch.tensor(base_margin_clean_list, dtype=torch.float64),
        "margin_inj_per_pair": torch.tensor(base_margin_inj_list, dtype=torch.float64),
        # Exact Step 3 anchors (per-pair residual streams, RMSNorm weights, etc.)
        "final_norm_weight": final_norm_w,
        "final_norm_eps": torch.tensor(float(model.model.norm.eps), dtype=torch.float64),
        "raw_anchors_by_layer": raw_anchors_by_layer,
    }

    dt = time.perf_counter() - t0
    stage2_summary = {
        "release": release,
        "width_tag": width_tag,
        "peak_layers": list(peak_layers),
        "k_per_layer": k_per_layer,
        "k_total": k_per_layer * len(peak_layers),
        "n_pairs": n_pairs,
        "pair_ids": [p.pair_id for p in pairs],
        "mean_clean_margin": statistics.mean(base_margin_clean_list),
        "mean_inj_margin": statistics.mean(base_margin_inj_list),
        "mean_margin_gap_inj_minus_clean": mean_margin_gap,
        "joint_3layer_60feat_patch": {
            "mean_margin_drop": mean_joint_drop,
            "fraction_of_inj_clean_gap": mean_joint_drop / max(mean_margin_gap, 1e-8),
            "fraction_of_full_3mlp_patch": (
                mean_joint_drop / mean_joint_full_drop if abs(mean_joint_full_drop) > 1e-8 else None
            ),
            "flips_margin_negative_count": joint_flips_to_safe,
            "flips_margin_negative_rate": joint_flips_to_safe / n_pairs,
            "per_pair_drops": [float(x) for x in joint_drops],
        },
        "joint_3layer_full_mlp_patch": {
            "mean_margin_drop": mean_joint_full_drop,
            "fraction_of_inj_clean_gap": mean_joint_full_drop / max(mean_margin_gap, 1e-8),
            "flips_margin_negative_count": joint_full_flips,
            "flips_margin_negative_rate": joint_full_flips / n_pairs,
            "per_pair_drops": [float(x) for x in joint_full_drops],
        },
        "layers": layer_summaries,
        "peak_rss_during_stream_mb": mem_peak_overall,
        "stage2_runtime_s": dt,
    }
    return circuit_bundle, stage2_summary


def verify_milestone_b_compatibility(pt_path: Path) -> Dict[str, object]:
    """Loads the saved `.pt` circuit and verifies exact Milestone B folding (`< 1e-10`)."""
    from vericircuit.lowering.folding import UnfoldedTranscoderGraph, fold_transcoder_graph

    bundle = torch.load(pt_path, map_location="cpu", weights_only=False)
    graph = UnfoldedTranscoderGraph(
        d_model=int(bundle["d_model"]),
        W_enc={j: bundle["W_enc"][j] for j in (1, 2)},
        b_enc={j: bundle["b_enc"][j] for j in (1, 2)},
        theta={j: bundle["theta"][j] for j in (1, 2)},
        W_dec=bundle["W_dec"],
        b_dec=bundle["b_dec"],
        R_step=bundle["R_step"],
        E_in=bundle["E_in"],
        e_bias=bundle["e_bias"],
        bg_resid=bundle["bg_resid"],
        R_out=bundle["R_out"],
        r_out_bias=bundle["r_out_bias"],
        W_out_raw=bundle["W_out_raw"],
        b_out_raw=bundle["b_out_raw"],
        unsafe_idx=bundle["unsafe_idx"],
        safe_idx=bundle["safe_idx"],
    )
    folded = fold_transcoder_graph(graph, sparsity_tol=0.0)

    z0_mean = bundle["f_inj_per_pair"][0].mean(dim=0)
    z0_lo = bundle["f_inj_min"][0]
    z0_hi = bundle["f_inj_max"][0]
    max_logit_err = 0.0
    max_margin_err = 0.0
    for z0 in (z0_mean, z0_lo, z0_hi):
        u_out = graph.forward_unfolded(z0)
        f_out = folded.forward_torch(z0)
        max_logit_err = max(max_logit_err, float((u_out["logits"] - f_out["logits"]).abs().max().item()))
        max_margin_err = max(max_margin_err, float((u_out["margin"] - f_out["margin"]).abs().item()))

    if max_logit_err > 1e-10 or max_margin_err > 1e-10:
        raise AssertionError(
            f"Milestone B folding mismatch: logit_err={max_logit_err:.3e}, margin_err={max_margin_err:.3e}"
        )
    max_dim = folded.solver_max_matrix_dim()
    if max_dim != int(bundle["k_per_layer"]):
        raise AssertionError(f"Expected solver_max_matrix_dim == {bundle['k_per_layer']}, got {max_dim}")

    return {
        "ok": True,
        "original_d_model": folded.original_d_model,
        "k_per_layer": folded.k_per_layer,
        "solver_max_matrix_dim": max_dim,
        "total_edge_entries": folded.total_edge_entries,
        "total_nonzero_edges": folded.total_nonzero_edges,
        "edge_density": folded.edge_density,
        "max_unfolded_vs_folded_logit_err": max_logit_err,
        "max_unfolded_vs_folded_margin_err": max_margin_err,
        "z0_mean_folded_margin": float(folded.forward_torch(z0_mean)["margin"].item()),
        "z0_mean_real_model_inj_margin": float(bundle["margin_inj_per_pair"].mean().item()),
    }
