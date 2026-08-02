from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np


BACKOFF_SCHEDULE = (0.75, 0.50, 0.25, 0.10)
MAX_ADDITIONAL_BUNDLE_EVALUATIONS = 4


@dataclass(frozen=True)
class BundleRepairEvaluation:
    remote_weights: tuple[tuple[str, float], ...]
    local_weight: float
    gain: float
    old_task_risk: float
    utility: float

    @property
    def remote_weight_map(self) -> dict[str, float]:
        return dict(self.remote_weights)

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(
            packet_id for packet_id, weight in self.remote_weights if weight > 0.0
        )

    @property
    def remote_mass(self) -> float:
        return float(sum(weight for _, weight in self.remote_weights))


@dataclass(frozen=True)
class BundleRepairDecision:
    strategy: str
    threshold: float
    proposal: BundleRepairEvaluation
    applied: BundleRepairEvaluation | None
    removed_candidate_ids: tuple[str, ...]
    chosen_scale: float
    repair_depth: int
    additional_gate_evaluation_count: int
    passed: bool
    repaired: bool
    local_only_fallback: bool
    reason: str


BundleEvaluator = Callable[[Mapping[str, float], float], BundleRepairEvaluation]


def _validate_convex_weights(
    remote_weights: Mapping[str, float], local_weight: float
) -> dict[str, float]:
    if not np.isfinite(local_weight) or local_weight < 0.0:
        raise ValueError("local weight must be finite and non-negative")
    clean: dict[str, float] = {}
    for packet_id, value in remote_weights.items():
        weight = float(value)
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError("remote weights must be finite and non-negative")
        if weight > 0.0:
            clean[str(packet_id)] = weight
    if not np.isclose(local_weight + sum(clean.values()), 1.0, atol=1e-8, rtol=0.0):
        raise ValueError("bundle repair requires convex proposal weights")
    return clean


def _scaled_weights(
    remote_weights: Mapping[str, float], scale: float
) -> tuple[dict[str, float], float]:
    if not 0.0 < scale < 1.0:
        raise ValueError("backoff scale must be in (0, 1)")
    scaled = {
        packet_id: float(weight) * scale for packet_id, weight in remote_weights.items()
    }
    return scaled, 1.0 - sum(scaled.values())


def _renormalized_subset(
    proposal_weights: Mapping[str, float], retained_ids: Sequence[str]
) -> tuple[dict[str, float], float]:
    retained = {packet_id: proposal_weights[packet_id] for packet_id in retained_ids}
    retained_total = sum(retained.values())
    proposal_total = sum(proposal_weights.values())
    if retained_total <= 0.0 or proposal_total <= 0.0:
        return {}, 1.0
    weights = {
        packet_id: proposal_total * weight / retained_total
        for packet_id, weight in retained.items()
    }
    return weights, 1.0 - proposal_total


def _mass_to_local_subset(
    proposal_weights: Mapping[str, float], retained_ids: Sequence[str]
) -> tuple[dict[str, float], float]:
    """Drop rejected remote mass into the receiver-local prompt."""

    weights = {
        packet_id: float(proposal_weights[packet_id]) for packet_id in retained_ids
    }
    return weights, 1.0 - sum(weights.values())


def bundle_passes_acceptance(
    evaluation: BundleRepairEvaluation,
    *,
    policy: str,
    threshold: float,
    current_gain_floor: float,
    old_task_risk_budget: float,
    gain_risk_credit: float,
) -> bool:
    if policy == "utility":
        return evaluation.utility >= threshold
    if policy == "accuracy_first_risk_guard":
        effective_risk_budget = old_task_risk_budget + gain_risk_credit * max(
            0.0, evaluation.gain
        )
        return (
            evaluation.gain >= current_gain_floor
            and evaluation.old_task_risk <= effective_risk_budget
        )
    raise ValueError(f"Unknown bundle acceptance policy: {policy}")


def repair_bundle(
    *,
    strategy: str,
    proposal: BundleRepairEvaluation,
    candidate_risk_efficiency: Mapping[str, float],
    evaluator: BundleEvaluator,
    threshold: float = 0.0,
    acceptance_policy: str = "utility",
    current_gain_floor: float = 0.0,
    old_task_risk_budget: float = 0.0,
    gain_risk_credit: float = 0.0,
    backoff_schedule: Sequence[float] = BACKOFF_SCHEDULE,
    max_additional_evaluations: int = MAX_ADDITIONAL_BUNDLE_EVALUATIONS,
) -> BundleRepairDecision:
    """Repair a fixed receiver proposal using only gate-derived evaluations."""

    if strategy not in {
        "hard_fallback",
        "backoff",
        "prune",
        "mass_to_local_prune",
        "prune_backoff",
        "mass_to_local_prune_backoff",
    }:
        raise ValueError(f"Unknown bundle repair strategy: {strategy}")
    if max_additional_evaluations <= 0 or max_additional_evaluations > 4:
        raise ValueError("bundle repair allows between one and four extra evaluations")
    if not np.isfinite(threshold):
        raise ValueError("bundle repair threshold must be finite")
    if acceptance_policy not in {"utility", "accuracy_first_risk_guard"}:
        raise ValueError("unknown bundle acceptance policy")
    guard_values = (
        current_gain_floor,
        old_task_risk_budget,
        gain_risk_credit,
    )
    if any(not np.isfinite(float(value)) for value in guard_values):
        raise ValueError("bundle acceptance parameters must be finite")
    if old_task_risk_budget < 0.0 or gain_risk_credit < 0.0:
        raise ValueError("bundle risk budget and gain credit must be non-negative")
    if len(proposal.remote_weights) != len(proposal.remote_weight_map):
        raise ValueError("bundle repair proposal packet ids must be unique")
    schedule = tuple(float(scale) for scale in backoff_schedule)
    if (
        not schedule
        or any(not np.isfinite(scale) or not 0.0 < scale < 1.0 for scale in schedule)
        or any(left <= right for left, right in zip(schedule, schedule[1:]))
    ):
        raise ValueError("backoff schedule must be finite and strictly descending")
    proposal_weights = _validate_convex_weights(
        proposal.remote_weight_map, proposal.local_weight
    )
    if strategy in {
        "prune",
        "mass_to_local_prune",
        "prune_backoff",
        "mass_to_local_prune_backoff",
    }:
        missing_scores = sorted(set(proposal_weights) - set(candidate_risk_efficiency))
        if missing_scores:
            raise ValueError(
                "pruning requires risk-efficiency scores for every proposal candidate"
            )
        if any(
            np.isnan(float(candidate_risk_efficiency[packet_id]))
            for packet_id in proposal_weights
        ):
            raise ValueError("risk-efficiency scores cannot be NaN")
    if not proposal_weights:
        return BundleRepairDecision(
            strategy,
            float(threshold),
            proposal,
            None,
            (),
            0.0,
            0,
            0,
            False,
            False,
            True,
            "empty_proposal_local_only",
        )
    if bundle_passes_acceptance(
        proposal,
        policy=acceptance_policy,
        threshold=threshold,
        current_gain_floor=current_gain_floor,
        old_task_risk_budget=old_task_risk_budget,
        gain_risk_credit=gain_risk_credit,
    ):
        return BundleRepairDecision(
            strategy,
            float(threshold),
            proposal,
            proposal,
            (),
            1.0,
            0,
            0,
            True,
            False,
            False,
            "full_proposal_passed",
        )

    if strategy == "hard_fallback":
        return BundleRepairDecision(
            strategy,
            float(threshold),
            proposal,
            None,
            (),
            0.0,
            0,
            0,
            False,
            False,
            True,
            "full_proposal_rejected_local_only",
        )

    evaluations = 0
    removed: list[str] = []
    retained = list(proposal_weights)
    current_weights = dict(proposal_weights)
    current_local_weight = proposal.local_weight

    ordered_worst = sorted(
        retained,
        key=lambda packet_id: (
            float(candidate_risk_efficiency.get(packet_id, float("inf"))),
            packet_id,
        ),
    )

    if strategy in {
        "prune",
        "mass_to_local_prune",
        "prune_backoff",
        "mass_to_local_prune_backoff",
    }:
        prune_budget = max_additional_evaluations
        if strategy in {
            "mass_to_local_prune",
            "prune_backoff",
            "mass_to_local_prune_backoff",
        }:
            prune_budget = min(2, max(0, len(retained) - 1))
        for packet_id in ordered_worst:
            if evaluations >= prune_budget or len(retained) <= 1:
                break
            retained.remove(packet_id)
            removed.append(packet_id)
            if strategy in {
                "mass_to_local_prune",
                "mass_to_local_prune_backoff",
            }:
                current_weights, current_local_weight = _mass_to_local_subset(
                    proposal_weights, retained
                )
            else:
                current_weights, current_local_weight = _renormalized_subset(
                    proposal_weights, retained
                )
            candidate = evaluator(current_weights, current_local_weight)
            evaluations += 1
            if bundle_passes_acceptance(
                candidate,
                policy=acceptance_policy,
                threshold=threshold,
                current_gain_floor=current_gain_floor,
                old_task_risk_budget=old_task_risk_budget,
                gain_risk_credit=gain_risk_credit,
            ):
                return BundleRepairDecision(
                    strategy,
                    float(threshold),
                    proposal,
                    candidate,
                    tuple(removed),
                    1.0,
                    evaluations,
                    evaluations,
                    True,
                    True,
                    False,
                    "pruned_subset_passed",
                )
        if strategy in {"prune", "mass_to_local_prune"}:
            return BundleRepairDecision(
                strategy,
                float(threshold),
                proposal,
                None,
                tuple(removed),
                0.0,
                evaluations,
                evaluations,
                False,
                False,
                True,
                "prune_exhausted_local_only",
            )

    if strategy in {
        "backoff",
        "prune_backoff",
        "mass_to_local_prune_backoff",
    }:
        remaining = max_additional_evaluations - evaluations
        for scale in schedule[:remaining]:
            scaled, local_weight = _scaled_weights(current_weights, float(scale))
            candidate = evaluator(scaled, local_weight)
            evaluations += 1
            if bundle_passes_acceptance(
                candidate,
                policy=acceptance_policy,
                threshold=threshold,
                current_gain_floor=current_gain_floor,
                old_task_risk_budget=old_task_risk_budget,
                gain_risk_credit=gain_risk_credit,
            ):
                return BundleRepairDecision(
                    strategy,
                    float(threshold),
                    proposal,
                    candidate,
                    tuple(removed),
                    float(scale),
                    evaluations,
                    evaluations,
                    True,
                    True,
                    False,
                    "backoff_scale_passed",
                )

    return BundleRepairDecision(
        strategy,
        float(threshold),
        proposal,
        None,
        tuple(removed),
        0.0,
        evaluations,
        evaluations,
        False,
        False,
        True,
        "repair_exhausted_local_only",
    )
