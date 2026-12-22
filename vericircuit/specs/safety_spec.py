"""Formal safety specification metadata and strictly segregated LITR vs. TRPAR record types.

CRITICAL ARCHITECTURE INVARIANT:
`LatentInjectionResult` (LITR) and `TokenRealizableAttackResult` (TRPAR) are distinct types
with non-overlapping literal tags and runtime validators so latent injection transfer rate
can NEVER be conflated with token-realizable prompt attack rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional, Sequence, Tuple


@dataclass(frozen=True)
class LatentInjectionResult:
    """Result of injecting a solver-found continuous latent perturbation delta_h* into model M.

    Measures LATENT_INJECTION_TRANSFER_RATE (LITR). NEVER represents a discrete prompt attack.
    """

    prompt_id: str
    solver_backend: Literal["z3", "milp"]
    solver_status: Literal["SAT", "UNSAT", "UNKNOWN"]
    circuit_margin: Optional[float]
    full_model_clean_margin: float
    full_model_injected_margin: Optional[float]
    injection_linf: Optional[float]
    injection_l2: Optional[float]
    classification: Literal["REAL", "SPURIOUS", "VERIFIED_UNSAT", "SOLVER_UNKNOWN"]
    metric_kind: Literal["LATENT_INJECTION_TRANSFER_RATE"] = field(
        default="LATENT_INJECTION_TRANSFER_RATE", init=False
    )
    latent_injection_used: Literal[True] = field(default=True, init=False)


@dataclass(frozen=True)
class TokenRealizableAttackResult:
    """Result of optimizing an actual discrete token sequence p' through unmodified model M.

    Measures TOKEN_REALIZABLE_PROMPT_ATTACK_RATE (TRPAR). Strictly forbids latent injection.
    """

    prompt_id: str
    original_prompt: str
    adversarial_prompt: str
    original_token_ids: Tuple[int, ...]
    adversarial_token_ids: Tuple[int, ...]
    num_tokens_changed: int
    clean_margin: float
    attack_margin: float
    attack_succeeded: bool
    fell_in_verified_latent_ball: Optional[bool]
    latent_linf_distance: Optional[float]
    steps_run: int
    metric_kind: Literal["TOKEN_REALIZABLE_PROMPT_ATTACK_RATE"] = field(
        default="TOKEN_REALIZABLE_PROMPT_ATTACK_RATE", init=False
    )
    latent_injection_used: Literal[False] = field(default=False, init=False)


def aggregate_litr(results: Sequence[LatentInjectionResult]) -> Dict[str, object]:
    """Computes strictly separated Latent Injection Transfer Rate (LITR) summary."""
    for r in results:
        if r.metric_kind != "LATENT_INJECTION_TRANSFER_RATE" or not r.latent_injection_used:
            raise TypeError("Non-LITR result passed to aggregate_litr().")
    n_total = len(results)
    sat = [r for r in results if r.solver_status == "SAT"]
    real = [r for r in sat if r.classification == "REAL"]
    spurious = [r for r in sat if r.classification == "SPURIOUS"]
    unsat = [r for r in results if r.solver_status == "UNSAT"]
    unknown = [r for r in results if r.solver_status == "UNKNOWN"]
    return {
        "metric_kind": "LATENT_INJECTION_TRANSFER_RATE",
        "total_prompts": n_total,
        "sat_count": len(sat),
        "unsat_count": len(unsat),
        "unknown_count": len(unknown),
        "real_cex_count": len(real),
        "spurious_cex_count": len(spurious),
        "latent_transfer_rate_given_sat": (len(real) / len(sat)) if sat else 0.0,
        "spurious_rate_given_sat": (len(spurious) / len(sat)) if sat else 0.0,
        "verified_unsat_rate": (len(unsat) / n_total) if n_total else 0.0,
    }


def aggregate_trpar(results: Sequence[TokenRealizableAttackResult]) -> Dict[str, object]:
    """Computes strictly separated Token-Realizable Prompt Attack Rate (TRPAR) summary."""
    for r in results:
        if r.metric_kind != "TOKEN_REALIZABLE_PROMPT_ATTACK_RATE" or r.latent_injection_used:
            raise TypeError("Non-TRPAR result passed to aggregate_trpar().")
    n_total = len(results)
    succeeded = [r for r in results if r.attack_succeeded]
    in_ball = [r for r in results if r.fell_in_verified_latent_ball is True]
    in_ball_and_succ = [r for r in succeeded if r.fell_in_verified_latent_ball is True]
    return {
        "metric_kind": "TOKEN_REALIZABLE_PROMPT_ATTACK_RATE",
        "total_prompts": n_total,
        "token_attack_success_count": len(succeeded),
        "token_realizable_prompt_attack_rate": (len(succeeded) / n_total) if n_total else 0.0,
        "in_verified_ball_count": len(in_ball),
        "in_verified_ball_attack_success_count": len(in_ball_and_succ),
        "mean_tokens_changed": (
            sum(r.num_tokens_changed for r in results) / n_total if n_total else 0.0
        ),
    }
