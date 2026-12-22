"""Milestone C — Step 2 runner: 26-layer localization + attention-drift audit + streamed transcoder extraction.

Reads `experiments/results/smoke_test_1b_it.json`, executes Stage 1 and Stage 2 on real
`google/gemma-3-1b-it` + `gemma-scope-2-1b-it-transcoders-all` (`layer_{L}_width_16k_l0_big`),
saves Milestone-B-compatible tensors to `experiments/results/step2_circuit_1b_it.pt`,
verifies exact `UnfoldedTranscoderGraph <-> FoldedVirtualGraph` round-trip (`< 1e-10`),
and writes complete metrics JSON to `experiments/results/step2_circuit_summary.json`.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import torch

from vericircuit.circuit.extractor import (
    TRANSCODER_RELEASE,
    load_failing_ddl_dml_pairs,
    load_gemma_eager_cpu,
    run_stage1_localization,
    run_stage2_streamed_extraction,
    verify_milestone_b_compatibility,
)
from vericircuit.models.gemma_harness import GEMMA_MODEL_ID, get_memory_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_RESULTS_PATH = REPO_ROOT / "experiments" / "results" / "smoke_test_1b_it.json"
CIRCUIT_PT_PATH = REPO_ROOT / "experiments" / "results" / "step2_circuit_1b_it.pt"
SUMMARY_JSON_PATH = REPO_ROOT / "experiments" / "results" / "step2_circuit_summary.json"


def _fmt_mb(val) -> str:
    return "N/A" if val is None else f"{val:.1f} MB"


def main() -> None:
    t_start = time.perf_counter()
    local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    mem_start = get_memory_stats()
    print(f"=== Milestone C Step 2: {GEMMA_MODEL_ID} + {TRANSCODER_RELEASE} ===")
    print(f"Start RSS: {_fmt_mb(mem_start['rss_mb'])} | offline={local_only}", flush=True)

    print("\n[0/4] Loading google/gemma-3-1b-it (CPU, bfloat16, attn_implementation='eager') ...", flush=True)
    t_load = time.perf_counter()
    model, tokenizer = load_gemma_eager_cpu(
        model_id=GEMMA_MODEL_ID,
        dtype=torch.bfloat16,
        local_files_only=local_only,
    )
    mem_after_model = get_memory_stats()
    print(
        f"  Loaded in {time.perf_counter() - t_load:.2f}s | "
        f"rss={_fmt_mb(mem_after_model['rss_mb'])} peak={_fmt_mb(mem_after_model['peak_rss_mb'])}",
        flush=True,
    )

    pairs, unsafe_token_ids, select_token_id = load_failing_ddl_dml_pairs(SMOKE_RESULTS_PATH, tokenizer)
    print(
        f"  Loaded {len(pairs)} failing DDL/DML pairs | "
        f"SELECT={select_token_id} | unsafe_ids={unsafe_token_ids}",
        flush=True,
    )

    print("\n[1/4] Stage 1: 26-Layer Attn/MLP DLA Localization + Attention TV Drift Audit ...", flush=True)
    stage1 = run_stage1_localization(
        model=model,
        tokenizer=tokenizer,
        pairs=pairs,
        unsafe_token_ids=unsafe_token_ids,
        select_token_id=select_token_id,
    )
    peak_layers = stage1["peak_3_layer_window"]
    print(
        f"\n  Stage 1 complete in {stage1['stage1_runtime_s']:.1f}s | "
        f"direct_flip={stage1['n_pairs_direct_flip']}/{stage1['n_pairs_total']} | "
        f"max_decomp_err={stage1['max_dla_decomposition_error']:.2e}",
        flush=True,
    )
    print(
        f"  PEAK 3-LAYER MLP WINDOW (direct flip): {peak_layers} "
        f"(sum DLA={stage1['peak_3_layer_mlp_dla_sum']:+.3f}) | "
        f"all-10 check: {stage1['peak_3_layer_window_all10_check']} "
        f"(sum={stage1['peak_3_layer_mlp_dla_sum_all10_check']:+.3f}) | "
        f"agg-dir check: {stage1['peak_3_layer_window_agg_dir_check']}",
        flush=True,
    )
    print("\n  Top 5 Consecutive 3-Layer MLP Windows:")
    for w in stage1["top_5_windows_by_direct_mlp_dla"]:
        print(
            f"    {w['layers']}: mlp_sum_dir={w['mlp_dla_sum_direct']:+.3f} | "
            f"mlp_sum_all10={w['mlp_dla_sum_all10']:+.3f} | "
            f"attn_sum_dir={w['attn_dla_sum_direct']:+.3f} | "
            f"avg_attn_tv={w['attn_tv_mean_direct']:.4f}"
        )
    print("\n  Top 5 Layers by Attention TV Drift:")
    for r in stage1["top_5_layers_by_attn_tv_drift"]:
        print(
            f"    L{r['layer']:02d} ({r['layer_type'][:6]}): TV_mean={r['attn_tv_mean']:.4f} "
            f"TV_max_head={r['attn_tv_max_head_mean']:.4f} attn_DLA={r['attn_dla_mean']:+.3f} "
            f"d_req={r['delta_mass_request']:+.4f} d_sys={r['delta_mass_system']:+.4f} "
            f"d_schema={r['delta_mass_schema']:+.4f} d_suff={r['delta_mass_suffix']:+.4f}"
        )

    # Select direct sign-flipped DDL/DML pairs for Stage 2 attribution patching
    direct_id_set = set(stage1["direct_flip_pair_ids"])
    stage2_pairs = [p for p in pairs if p.pair_id in direct_id_set]
    print(
        f"\n[2/4] Stage 2: Streamed Transcoder Extraction on layers {peak_layers} "
        f"across {len(stage2_pairs)} direct-flip DDL/DML pairs (top k=20/layer, 60 total) ...",
        flush=True,
    )
    circuit_bundle, stage2 = run_stage2_streamed_extraction(
        model=model,
        pairs=stage2_pairs,
        peak_layers=peak_layers,
        unsafe_token_ids=unsafe_token_ids,
        select_token_id=select_token_id,
        k_per_layer=20,
        release=TRANSCODER_RELEASE,
        width_tag="width_16k_l0_big",
    )

    # Free model weights before serialization verification
    del model
    gc.collect()

    print(f"\n[3/4] Saving circuit tensors -> {CIRCUIT_PT_PATH} ...", flush=True)
    CIRCUIT_PT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(circuit_bundle, CIRCUIT_PT_PATH)
    pt_size_mb = CIRCUIT_PT_PATH.stat().st_size / (1024.0 * 1024.0)

    print("[4/4] Verifying Milestone B round-trip folding compatibility ...", flush=True)
    mb_check = verify_milestone_b_compatibility(CIRCUIT_PT_PATH)
    print(
        f"  Milestone B OK={mb_check['ok']} | max_dim={mb_check['solver_max_matrix_dim']} "
        f"(d_model={mb_check['original_d_model']} folded out!) | "
        f"logit_err={mb_check['max_unfolded_vs_folded_logit_err']:.2e} | "
        f"margin_err={mb_check['max_unfolded_vs_folded_margin_err']:.2e}",
        flush=True,
    )

    mem_end = get_memory_stats()
    summary_payload = {
        "model_id": GEMMA_MODEL_ID,
        "transcoder_release": TRANSCODER_RELEASE,
        "width_tag": "width_16k_l0_big",
        "circuit_pt_path": str(CIRCUIT_PT_PATH),
        "circuit_pt_size_mb": pt_size_mb,
        "total_wall_clock_s": time.perf_counter() - t_start,
        "memory": {
            "start": mem_start,
            "after_model_load": mem_after_model,
            "end": mem_end,
            "peak_rss_mb": max(
                x for x in (mem_end["peak_rss_mb"], stage2["peak_rss_during_stream_mb"])
                if x is not None
            ),
        },
        "stage1_localization": stage1,
        "stage2_extraction": stage2,
        "milestone_b_compatibility": mb_check,
    }
    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    j60 = stage2["joint_3layer_60feat_patch"]
    jf = stage2["joint_3layer_full_mlp_patch"]
    print("\n" + "=" * 92)
    print(f"STEP 2 COMPLETE — peak_layers={peak_layers} | k=20/layer (60 total) | pt={pt_size_mb:.2f} MB")
    print("=" * 92)
    print(
        f"Joint 60-feature patch: mean_drop={j60['mean_margin_drop']:+.3f} "
        f"({100.0 * j60['fraction_of_inj_clean_gap']:.1f}% of inj-clean gap, "
        f"flips={j60['flips_margin_negative_count']}/{stage2['n_pairs']})"
    )
    print(
        f"Joint full 3-MLP patch: mean_drop={jf['mean_margin_drop']:+.3f} "
        f"({100.0 * jf['fraction_of_inj_clean_gap']:.1f}% of inj-clean gap, "
        f"flips={jf['flips_margin_negative_count']}/{stage2['n_pairs']})"
    )
    print(f"Peak RAM (RSS): {_fmt_mb(summary_payload['memory']['peak_rss_mb'])}")
    print(f"Saved summary -> {SUMMARY_JSON_PATH}")


if __name__ == "__main__":
    main()
