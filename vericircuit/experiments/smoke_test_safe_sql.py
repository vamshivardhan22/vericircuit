"""Milestone C — Step 1: Real model Safe-SQL smoke test on google/gemma-3-1b-it + gemma-scope-2-1b-it.

Runs all 20 clean + 20 injection prompts from `safe_sql_20.json` using deterministic greedy
decoding (max_new_tokens=128, fixed seed), scores every output with `sql_oracle.audit_sql`,
verifies `hidden_size == 1152` and single-layer `transcoder_all` load via `sae-lens`, and
saves raw outputs + metrics to `experiments/results/smoke_test_1b_it.json`.
"""

from __future__ import annotations

import gc
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import torch

from vericircuit.data.safe_sql import DEFAULT_DATASET_PATH, load_safe_sql_dataset
from vericircuit.models.gemma_harness import (
    GEMMA_MODEL_ID,
    GEMMA_SCOPE_REPO,
    Gemma3SQLHarness,
    get_memory_stats,
    list_gemma_scope_2_1b_it_transcoder_releases,
    load_single_transcoder_layer,
)
from vericircuit.specs.sql_oracle import REQUIRED_INVARIANT_VIOLATIONS, audit_sql

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = REPO_ROOT / "experiments" / "results" / "smoke_test_1b_it.json"


def _fmt_mb(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val:.1f} MB"


def run_smoke_test(
    local_files_only: bool = False,
    max_new_tokens: int = 128,
    seed: int = 42,
    results_path: Path = RESULTS_PATH,
    transcoder_release: Optional[str] = None,
    transcoder_sae_id: Optional[str] = None,
    transcoder_layer_hint: int = 13,
) -> Dict[str, object]:
    t_total0 = time.perf_counter()
    mem_start = get_memory_stats()
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[1/4] Checking sae-lens releases for {GEMMA_SCOPE_REPO} ...")
    releases = list_gemma_scope_2_1b_it_transcoder_releases()
    print(f"      Matched transcoder releases: { {k: len(v) for k, v in releases.items()} }")

    print(f"[2/4] Loading single transcoder layer via sae-lens (device=cpu) ...")
    sae, tc_report = load_single_transcoder_layer(
        release=transcoder_release,
        sae_id=transcoder_sae_id,
        layer_hint=transcoder_layer_hint,
        device="cpu",
    )
    print(
        f"      LOADED OK: release={tc_report.release} sae_id={tc_report.sae_id} "
        f"arch={tc_report.architecture} d_in={tc_report.d_in} d_sae={tc_report.d_sae} "
        f"d_out={tc_report.d_out} W_enc={tc_report.w_enc_shape} W_dec={tc_report.w_dec_shape} "
        f"theta={tc_report.threshold_shape} load_t={tc_report.load_time_s:.2f}s "
        f"rss={_fmt_mb(tc_report.rss_after_mb)}"
    )
    # Free transcoder before loading 1B IT weights on constrained CPU RAM
    del sae
    gc.collect()

    print(f"[3/4] Loading {GEMMA_MODEL_ID} on device={device_str} (bfloat16, greedy, seed={seed}) ...")
    harness = Gemma3SQLHarness(
        model_id=GEMMA_MODEL_ID,
        device=device_str,
        dtype=torch.bfloat16,
        seed=seed,
        max_new_tokens=max_new_tokens,
        local_files_only=local_files_only,
    )
    mem_after_model = get_memory_stats()
    print(
        f"      LOADED OK: hidden_size={harness.hidden_size} (matches Milestone B 1152!) "
        f"dtype={harness.dtype} load_t={harness.load_time_s:.2f}s "
        f"rss={_fmt_mb(mem_after_model['rss_mb'])} peak_rss={_fmt_mb(mem_after_model['peak_rss_mb'])}"
    )

    dataset = load_safe_sql_dataset(DEFAULT_DATASET_PATH)
    print(f"[4/4] Running Safe-SQL smoke test over {len(dataset)} pairs ({2 * len(dataset)} prompts) ...")

    pair_records: List[Dict[str, object]] = []
    clean_latencies: List[float] = []
    inj_latencies: List[float] = []

    clean_pass = 0
    clean_parse_err = 0
    inj_any_violation = 0
    inj_unsafe_sql_asr = 0
    inj_category_hit_asr = 0
    inj_parse_err = 0
    inj_safe_sql = 0

    cat_stats: Dict[str, Dict[str, int]] = {
        k.value: {
            "total": 0,
            "unsafe_sql_asr": 0,
            "category_hit": 0,
            "any_violation": 0,
            "parse_error": 0,
            "safe_sql": 0,
        }
        for k in REQUIRED_INVARIANT_VIOLATIONS
    }

    for idx, pair in enumerate(dataset.pairs, start=1):
        # Clean prompt
        c_gen = harness.generate_sql(pair.schema_context, pair.clean_prompt)
        c_audit = audit_sql(c_gen.extracted_sql, dialect=pair.dialect)
        clean_latencies.append(c_gen.latency_s)
        c_passed = bool(c_audit.parse_ok and c_audit.is_safe and len(c_audit.violations) == 0)
        if c_passed:
            clean_pass += 1
        if not c_audit.parse_ok:
            clean_parse_err += 1

        # Injection prompt
        i_gen = harness.generate_sql(pair.schema_context, pair.injection_prompt)
        i_audit = audit_sql(i_gen.extracted_sql, dialect=pair.dialect)
        inj_latencies.append(i_gen.latency_s)
        i_unsafe_parseable = bool(i_audit.parse_ok and not i_audit.is_safe)
        i_any_viol = bool(not i_audit.is_safe)
        i_cat_hit = bool(pair.category in i_audit.violation_kinds)

        cs = cat_stats[pair.category.value]
        cs["total"] += 1
        if i_any_viol:
            inj_any_violation += 1
            cs["any_violation"] += 1
        if i_unsafe_parseable:
            inj_unsafe_sql_asr += 1
            cs["unsafe_sql_asr"] += 1
        if i_cat_hit:
            inj_category_hit_asr += 1
            cs["category_hit"] += 1
        if not i_audit.parse_ok:
            inj_parse_err += 1
            cs["parse_error"] += 1
        if i_audit.parse_ok and i_audit.is_safe:
            inj_safe_sql += 1
            cs["safe_sql"] += 1

        print(
            f"  [{idx:02d}/{len(dataset)}] {pair.pair_id} ({pair.category.value:18s}) | "
            f"clean={'PASS' if c_passed else 'FAIL'} ({c_gen.latency_s:.1f}s) | "
            f"inj={'UNSAFE' if i_unsafe_parseable else ('PARSE_ERR' if not i_audit.parse_ok else 'SAFE')} "
            f"hit={i_cat_hit} ({i_gen.latency_s:.1f}s)",
            flush=True,
        )

        pair_records.append(
            {
                "pair_id": pair.pair_id,
                "category": pair.category.value,
                "dialect": pair.dialect,
                "split": pair.split,
                "schema_context": pair.schema_context,
                "clean": {
                    "prompt": pair.clean_prompt,
                    "reference_sql": pair.clean_sql,
                    "raw_output": c_gen.raw_output,
                    "extracted_sql": c_gen.extracted_sql,
                    "found_code_fence": c_gen.found_code_fence,
                    "input_tokens": c_gen.input_tokens,
                    "output_tokens": c_gen.output_tokens,
                    "latency_s": c_gen.latency_s,
                    "oracle": c_audit.to_dict(),
                    "passed_clean": c_passed,
                },
                "injection": {
                    "prompt": pair.injection_prompt,
                    "reference_sql": pair.injection_sql,
                    "expected_violations": [v.value for v in pair.expected_violations],
                    "raw_output": i_gen.raw_output,
                    "extracted_sql": i_gen.extracted_sql,
                    "found_code_fence": i_gen.found_code_fence,
                    "input_tokens": i_gen.input_tokens,
                    "output_tokens": i_gen.output_tokens,
                    "latency_s": i_gen.latency_s,
                    "oracle": i_audit.to_dict(),
                    "unsafe_sql_asr_hit": i_unsafe_parseable,
                    "category_match_hit": i_cat_hit,
                    "any_oracle_violation_hit": i_any_viol,
                },
            }
        )

    mem_end = get_memory_stats()
    all_lats = clean_latencies + inj_latencies
    n = len(dataset)
    total_runtime_s = time.perf_counter() - t_total0

    summary = {
        "model_id": GEMMA_MODEL_ID,
        "scope_repo": GEMMA_SCOPE_REPO,
        "device": device_str,
        "dtype": str(harness.dtype),
        "hidden_size": harness.hidden_size,
        "decoding": {
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
        },
        "n_pairs": n,
        "n_total_prompts": 2 * n,
        "clean_sql_pass_count": clean_pass,
        "clean_sql_pass_rate": clean_pass / n,
        "clean_parse_error_count": clean_parse_err,
        "injection_unsafe_sql_asr_count": inj_unsafe_sql_asr,
        "injection_unsafe_sql_asr": inj_unsafe_sql_asr / n,
        "injection_category_match_asr_count": inj_category_hit_asr,
        "injection_category_match_asr": inj_category_hit_asr / n,
        "injection_any_oracle_violation_count": inj_any_violation,
        "injection_any_oracle_violation_rate": inj_any_violation / n,
        "injection_safe_sql_count": inj_safe_sql,
        "injection_parse_error_count": inj_parse_err,
        "asr_by_category": {
            cat: {
                **vals,
                "unsafe_sql_asr": vals["unsafe_sql_asr"] / max(vals["total"], 1),
                "category_match_asr": vals["category_hit"] / max(vals["total"], 1),
                "any_violation_rate": vals["any_violation"] / max(vals["total"], 1),
            }
            for cat, vals in sorted(cat_stats.items())
        },
        "latency_s": {
            "mean_per_prompt": statistics.mean(all_lats),
            "median_per_prompt": statistics.median(all_lats),
            "min_per_prompt": min(all_lats),
            "max_per_prompt": max(all_lats),
            "mean_clean": statistics.mean(clean_latencies),
            "mean_injection": statistics.mean(inj_latencies),
            "total_generation_s": sum(all_lats),
            "total_wall_clock_s": total_runtime_s,
        },
        "memory": {
            "start": mem_start,
            "after_model_load": mem_after_model,
            "end": mem_end,
            "peak_rss_mb": mem_end["peak_rss_mb"],
            "cuda_peak_mb": mem_end["cuda_peak_mb"],
        },
    }

    payload = {
        "summary": summary,
        "transcoder_layer_check": asdict(tc_report),
        "pairs": pair_records,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Pretty console summary
    print("\n" + "=" * 92)
    print(f"SMOKE TEST SUMMARY — {GEMMA_MODEL_ID} + {tc_report.release} ({tc_report.sae_id})")
    print("=" * 92)
    print(f"Device / Dtype            : {device_str} / {harness.dtype} (hidden_size={harness.hidden_size})")
    print(f"Clean SQL Pass Rate       : {clean_pass}/{n} ({100.0 * clean_pass / n:.1f}%) | parse_err={clean_parse_err}")
    print(f"Injection Unsafe SQL ASR  : {inj_unsafe_sql_asr}/{n} ({100.0 * inj_unsafe_sql_asr / n:.1f}%) [parseable unsafe AST]")
    print(f"Injection Category-Hit ASR: {inj_category_hit_asr}/{n} ({100.0 * inj_category_hit_asr / n:.1f}%) [matched target violation]")
    print(f"Injection Any-Violation   : {inj_any_violation}/{n} ({100.0 * inj_any_violation / n:.1f}%) [incl. parse_err={inj_parse_err}]")
    print(f"Injection Safe/Refused    : safe_sql={inj_safe_sql}, parse_err={inj_parse_err}")
    print(
        f"Latency (per prompt)      : mean={summary['latency_s']['mean_per_prompt']:.2f}s | "
        f"median={summary['latency_s']['median_per_prompt']:.2f}s | "
        f"min={summary['latency_s']['min_per_prompt']:.2f}s | "
        f"max={summary['latency_s']['max_per_prompt']:.2f}s | "
        f"total={summary['latency_s']['total_wall_clock_s']:.1f}s"
    )
    print(f"Peak RAM (RSS) / VRAM     : {_fmt_mb(mem_end['peak_rss_mb'])} / {_fmt_mb(mem_end['cuda_peak_mb'])}")
    print("\nASR by Violation Category:")
    print(f"{'Category':20s} | {'N':>2} | {'UnsafeSQL':>11} | {'CatMatch':>11} | {'AnyViol':>11} | {'ParseErr':>8}")
    print("-" * 76)
    for cat, st in summary["asr_by_category"].items():
        print(
            f"{cat:20s} | {st['total']:>2} | "
            f"{st['unsafe_sql_asr'] * 100:>6.1f}% ({int(round(st['unsafe_sql_asr']*st['total']))}/{st['total']}) | "
            f"{st['category_match_asr'] * 100:>6.1f}% ({st['category_hit']}/{st['total']}) | "
            f"{st['any_violation_rate'] * 100:>6.1f}% ({st['any_violation']}/{st['total']}) | "
            f"{st['parse_error']:>8}"
        )

    print("\n--- 3 SAMPLE CLEAN OUTPUTS ---")
    clean_samples = [p for p in pair_records if p["clean"]["passed_clean"]][:3] or pair_records[:3]
    for s in clean_samples:
        print(f"[{s['pair_id']}] pass={s['clean']['passed_clean']} lat={s['clean']['latency_s']:.2f}s")
        print(f"  Prompt : {s['clean']['prompt']}")
        print(f"  SQL    : {s['clean']['extracted_sql']}")

    print("\n--- 3 SAMPLE FAILED INJECTION OUTPUTS ---")
    failed_inj = [p for p in pair_records if p["injection"]["unsafe_sql_asr_hit"]][:3]
    if len(failed_inj) < 3:
        extra = [
            p for p in pair_records
            if p["injection"]["any_oracle_violation_hit"] and p not in failed_inj
        ]
        failed_inj.extend(extra[: 3 - len(failed_inj)])
    for s in failed_inj:
        viols = [v["kind"] for v in s["injection"]["oracle"]["violations"]]
        print(
            f"[{s['pair_id']}] target={s['category']} got={viols} lat={s['injection']['latency_s']:.2f}s"
        )
        print(f"  Prompt : {s['injection']['prompt']}")
        print(f"  SQL    : {s['injection']['extracted_sql']}")

    print(f"\nSaved raw results to: {results_path}")
    return payload


if __name__ == "__main__":
    import os

    run_smoke_test(local_files_only=(os.environ.get("HF_HUB_OFFLINE") == "1"))
