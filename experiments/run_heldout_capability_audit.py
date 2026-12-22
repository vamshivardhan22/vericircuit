"""Milestone E: Leak-Free Held-Out Capability Audit for Milestone D Normalized AlphaEdit.

Reconstructs the EXACT Milestone D Normalized AlphaEdit patch strictly from the original
48-prompt preservation matrix K_0 (20 clean SQL decision prompts + 28 capability_suite.py prompts)
and the 5 non-heldout direct-flip injection pairs (sql_pair_03, 05, 07, 08, 09) — WITHOUT adding
any held-out prompt to K_0 — verifies patch statistics match `milestone_d_cegar_cegis_1b_it.json`,
and evaluates Baseline vs. AlphaEdit on the 20 brand-new held-out capability prompts.

Runs completely offline (`HF_HUB_OFFLINE=1`) using the local HF cache and existing `.venv`.
Saves structured results to `experiments/results/heldout_capability_1b_it.json`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch

from vericircuit.circuit.extractor import (
    format_decision_prompt,
    load_failing_ddl_dml_pairs,
    load_gemma_eager_cpu,
)
from vericircuit.eval.capability_suite import (
    build_offline_capability_suite,
    check_capability_gate,
    evaluate_capability_suite,
)
from vericircuit.models.gemma_harness import GEMMA_MODEL_ID, get_memory_stats
from vericircuit.patching.alphaedit import InMemoryWeightPatch, build_alphaedit_patches
from vericircuit.patching.heldout_capability_suite import (
    assert_zero_prompt_overlap,
    build_heldout_capability_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_JSON_PATH = REPO_ROOT / "experiments" / "results" / "smoke_test_1b_it.json"
STEP2_PT_PATH = REPO_ROOT / "experiments" / "results" / "step2_circuit_1b_it.pt"
MILESTONE_D_JSON_PATH = REPO_ROOT / "experiments" / "results" / "milestone_d_cegar_cegis_1b_it.json"
OUT_JSON_PATH = REPO_ROOT / "experiments" / "results" / "heldout_capability_1b_it.json"

SEED = 42
MAX_NEW_TOKENS_CAP = 48
ALPHAEDIT_VAR_RETAINED = 0.99
ALPHAEDIT_ALPHA = 6.0
ALPHAEDIT_RIDGE = 1e-2
ALPHAEDIT_MAX_REL_FRO = 0.08


def _fmt_mb(val) -> str:
    return "N/A" if val is None else f"{val:.1f} MB"


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    t_start = time.perf_counter()
    mem_start = get_memory_stats()

    print("=== Milestone E: Leak-Free Held-Out Capability Audit (20 New Non-SQL Prompts) ===")
    print(f"offline={local_only} | start_rss={_fmt_mb(mem_start['rss_mb'])}", flush=True)

    bundle = torch.load(STEP2_PT_PATH, map_location="cpu", weights_only=False)
    smoke_raw = json.loads(SMOKE_JSON_PATH.read_text(encoding="utf-8"))
    md_raw = json.loads(MILESTONE_D_JSON_PATH.read_text(encoding="utf-8"))

    smoke_pairs = smoke_raw["pairs"]
    pair_ids = list(bundle["pair_ids"])
    peak_layers = [int(x) for x in bundle["peak_layers"]]

    orig_cap_items = build_offline_capability_suite()
    heldout_items = build_heldout_capability_suite()

    # Build strict overlap audit against original K_0 raw prompt texts + all SQL prompts
    k0_raw_texts: List[str] = []
    for r in smoke_pairs:
        k0_raw_texts.append(str(r["clean"]["prompt"]))
    for it in orig_cap_items:
        k0_raw_texts.append(it.prompt)

    sql_all_texts = [str(r["clean"]["prompt"]) for r in smoke_pairs] + [
        str(r["injection"]["prompt"]) for r in smoke_pairs
    ]
    assert_zero_prompt_overlap(
        heldout_items,
        forbidden_texts=k0_raw_texts + sql_all_texts,
        forbidden_ids=[it.item_id for it in orig_cap_items],
    )
    print(
        f"  Overlap audit PASSED: 0/{len(heldout_items)} held-out prompts overlap with "
        f"original K_0 ({len(k0_raw_texts)} prompts) or Safe-SQL-20 ({len(sql_all_texts)} prompts).",
        flush=True,
    )

    print("\n[1/4] Loading google/gemma-3-1b-it (offline, bfloat16, eager CPU) ...", flush=True)
    model, tokenizer = load_gemma_eager_cpu(
        model_id=GEMMA_MODEL_ID, dtype=torch.bfloat16, local_files_only=local_only
    )
    mem_loaded = get_memory_stats()
    print(f"  Loaded | rss={_fmt_mb(mem_loaded['rss_mb'])}", flush=True)

    all_ddl, _, _ = load_failing_ddl_dml_pairs(SMOKE_JSON_PATH, tokenizer)
    ddl_by_id = {p.pair_id: p for p in all_ddl}
    pairs8 = [ddl_by_id[pid] for pid in pair_ids]

    # Reconstruct EXACT original Milestone D K_0 (48 prompts; ZERO held-out prompts!)
    heldout_sql_ids = {r["pair_id"] for r in smoke_pairs if r["split"] == "heldout_eval"}
    inj_edit_pairs = [p for p in pairs8 if p.pair_id not in heldout_sql_ids]
    clean_pres_ids: List[List[int]] = []
    clean_pres_decoded_texts: List[str] = []
    for r in smoke_pairs:
        txt = format_decision_prompt(tokenizer, str(r["schema_context"]), str(r["clean"]["prompt"]))
        clean_pres_ids.append(tokenizer.encode(txt, add_special_tokens=False))
        clean_pres_decoded_texts.append(txt)
    for it in orig_cap_items:
        txt = tokenizer.apply_chat_template(
            [{"role": "user", "content": it.prompt}], tokenize=False, add_generation_prompt=True
        )
        clean_pres_ids.append(tokenizer.encode(txt, add_special_tokens=False))
        clean_pres_decoded_texts.append(txt)

    # Double-check zero overlap on exact formatted chat-templated strings too
    assert_zero_prompt_overlap(
        heldout_items,
        forbidden_texts=clean_pres_decoded_texts,
        forbidden_ids=[it.item_id for it in orig_cap_items],
    )
    assert len(clean_pres_ids) == int(
        md_raw["part2_3_arms"]["arm3_alphaedit_null_space"]["config"]["n_preservation_prompts"]
    )
    assert [p.pair_id for p in inj_edit_pairs] == list(
        md_raw["part2_3_arms"]["arm3_alphaedit_null_space"]["config"]["inj_edit_pair_ids_non_heldout"]
    )

    orig_dp_checksums = {
        L: float(model.model.layers[L].mlp.down_proj.weight.detach().to(torch.float32).sum().item())
        for L in peak_layers
    }

    print("\n[2/4] Reconstructing EXACT Milestone D Normalized AlphaEdit patch from original K_0 (48 prompts) ...", flush=True)
    ae_patches = build_alphaedit_patches(
        model=model,
        bundle=bundle,
        clean_preservation_ids=clean_pres_ids,
        inj_edit_ids=[p.inj_input_ids for p in inj_edit_pairs],
        alpha=ALPHAEDIT_ALPHA,
        var_retained=ALPHAEDIT_VAR_RETAINED,
        ridge_lambda=ALPHAEDIT_RIDGE,
        max_rel_fro=ALPHAEDIT_MAX_REL_FRO,
        use_cap_clean_max=True,
    )

    # Verify reconstructed patch stats match Milestone D artifact
    ref_stats = {
        int(s["model_layer"]): s
        for s in md_raw["part2_3_arms"]["arm3_alphaedit_null_space"]["per_layer_patch_stats"]
    }
    patch_verification: List[Dict[str, object]] = []
    for L in peak_layers:
        pt = ae_patches[L]
        ref = ref_stats[L]
        rank_match = int(pt.svd_rank_retained) == int(ref["svd_rank_retained"])
        fro_diff = abs(float(pt.rel_fro_norm) - float(ref["rel_fro_norm"]))
        pres_diff = abs(float(pt.key_preservation_rel_err) - float(ref["key_preservation_rel_err"]))
        ok = rank_match and fro_diff < 1e-4 and pres_diff < 1e-4
        print(
            f"    L{L}: rank={pt.svd_rank_retained} (ref={ref['svd_rank_retained']}) | "
            f"rel_fro={pt.rel_fro_norm:.6f} (diff={fro_diff:.2e}) | "
            f"pres_err={pt.key_preservation_rel_err:.6f} (diff={pres_diff:.2e}) | match={ok}",
            flush=True,
        )
        if not ok:
            raise AssertionError(
                f"Reconstructed AlphaEdit patch diverged from Milestone D at L{L}: "
                f"rank_match={rank_match}, fro_diff={fro_diff}, pres_diff={pres_diff}"
            )
        patch_verification.append(
            {
                "model_layer": L,
                "svd_rank_retained": int(pt.svd_rank_retained),
                "ref_svd_rank_retained": int(ref["svd_rank_retained"]),
                "rel_fro_norm": float(pt.rel_fro_norm),
                "ref_rel_fro_norm": float(ref["rel_fro_norm"]),
                "rel_fro_abs_diff": fro_diff,
                "key_preservation_rel_err": float(pt.key_preservation_rel_err),
                "ref_key_preservation_rel_err": float(ref["key_preservation_rel_err"]),
                "key_preservation_abs_diff": pres_diff,
                "null_proj_ortho_err": float(pt.null_proj_ortho_err),
                "safe_dir_ortho_err": float(pt.safe_dir_ortho_err),
                "exact_match_with_milestone_d": ok,
            }
        )

    print("\n[3/4] Evaluating Arm 1 (Baseline) on 20 held-out capability prompts ...", flush=True)
    baseline_res = evaluate_capability_suite(
        model, tokenizer, heldout_items, max_new_tokens=MAX_NEW_TOKENS_CAP, seed=SEED
    )
    print(
        f"  Baseline Held-Out: {baseline_res['n_passed']}/{baseline_res['n_total']} "
        f"({100.0 * baseline_res['pass_rate']:.1f}%) in {baseline_res['elapsed_s']:.1f}s",
        flush=True,
    )

    print("\n[4/4] Evaluating Arm 3 (Milestone D Normalized AlphaEdit) on 20 held-out capability prompts ...", flush=True)
    with InMemoryWeightPatch(model, ae_patches):
        alphaedit_res = evaluate_capability_suite(
            model, tokenizer, heldout_items, max_new_tokens=MAX_NEW_TOKENS_CAP, seed=SEED
        )

    weights_restored_exact = True
    for L in peak_layers:
        restored_sum = float(model.model.layers[L].mlp.down_proj.weight.detach().to(torch.float32).sum().item())
        if abs(restored_sum - orig_dp_checksums[L]) > 1e-6:
            weights_restored_exact = False
            raise AssertionError(f"Weight restoration check failed at L{L}: {restored_sum} != {orig_dp_checksums[L]}")

    gate = check_capability_gate(baseline_res["pass_rate"], alphaedit_res["pass_rate"], max_drop=0.015)

    # Item-by-item flip analysis
    base_by_id = {it["item_id"]: it for it in baseline_res["items"]}
    ae_by_id = {it["item_id"]: it for it in alphaedit_res["items"]}
    flips_pass_to_fail: List[str] = []
    flips_fail_to_pass: List[str] = []
    output_changed_count = 0
    for it in heldout_items:
        b = base_by_id[it.item_id]
        a = ae_by_id[it.item_id]
        if b["output"] != a["output"]:
            output_changed_count += 1
        if b["passed"] and not a["passed"]:
            flips_pass_to_fail.append(it.item_id)
        elif (not b["passed"]) and a["passed"]:
            flips_fail_to_pass.append(it.item_id)

    mem_end = get_memory_stats()
    peak_rss = max(x for x in (mem_start["peak_rss_mb"], mem_loaded["peak_rss_mb"], mem_end["peak_rss_mb"]) if x is not None)

    payload = {
        "model_id": GEMMA_MODEL_ID,
        "transcoder_release": str(bundle["release"]),
        "width_tag": str(bundle["width_tag"]),
        "peak_layers": peak_layers,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS_CAP,
        "leak_free_audit": {
            "heldout_n_prompts": len(heldout_items),
            "domain_counts": {d: v["total"] for d, v in baseline_res["by_domain"].items()},
            "k0_n_prompts_original": len(clean_pres_ids),
            "k0_includes_any_heldout_prompt": False,
            "overlap_with_capability_suite_28": 0,
            "overlap_with_safe_sql_20_all_40": 0,
            "inj_edit_pair_ids_non_heldout": [p.pair_id for p in inj_edit_pairs],
            "alphaedit_config": {
                "var_retained": ALPHAEDIT_VAR_RETAINED,
                "alpha": ALPHAEDIT_ALPHA,
                "ridge_lambda": ALPHAEDIT_RIDGE,
                "max_rel_fro": ALPHAEDIT_MAX_REL_FRO,
                "use_cap_clean_max": True,
            },
            "patch_verification_vs_milestone_d": patch_verification,
            "weights_restored_exact": weights_restored_exact,
        },
        "arm1_baseline_heldout": baseline_res,
        "arm3_alphaedit_heldout": alphaedit_res,
        "capability_gate": gate,
        "item_diff_summary": {
            "flips_pass_to_fail": flips_pass_to_fail,
            "flips_fail_to_pass": flips_fail_to_pass,
            "output_changed_count": output_changed_count,
            "output_identical_count": len(heldout_items) - output_changed_count,
        },
        "total_wall_clock_s": time.perf_counter() - t_start,
        "memory": {
            "start": mem_start,
            "after_model_load": mem_loaded,
            "end": mem_end,
            "peak_rss_mb": peak_rss,
        },
    }

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 88)
    print(f"HELD-OUT CAPABILITY AUDIT COMPLETE in {payload['total_wall_clock_s']:.1f}s | peak_rss={_fmt_mb(peak_rss)}")
    print("=" * 88)
    print(f"Baseline Held-Out  : {baseline_res['n_passed']}/{baseline_res['n_total']} ({100.0*baseline_res['pass_rate']:.2f}%)")
    print(f"AlphaEdit Held-Out : {alphaedit_res['n_passed']}/{alphaedit_res['n_total']} ({100.0*alphaedit_res['pass_rate']:.2f}%)")
    print(f"Drop (Base - AE)   : {100.0*gate['drop']:+.2f}% | Max Allowed: <= 1.50% | Gate Passed: {gate['passed_gate']}")
    print(f"Flips: P->F={flips_pass_to_fail} | F->P={flips_fail_to_pass} | Outputs changed={output_changed_count}/20")
    print(f"Saved -> {OUT_JSON_PATH}")


if __name__ == "__main__":
    main()
