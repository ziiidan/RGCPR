from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
import torch


def nonnegative_cosine(left: np.ndarray, right: np.ndarray) -> float:
    left_value = np.asarray(left, dtype=np.float64).reshape(-1)
    right_value = np.asarray(right, dtype=np.float64).reshape(-1)
    if left_value.shape != right_value.shape:
        return 0.0
    denominator = float(np.linalg.norm(left_value) * np.linalg.norm(right_value))
    if denominator <= 0.0:
        return 0.0
    return max(0.0, float(np.dot(left_value, right_value) / denominator))


def class_task_compatibility(
    receiver_task_id: int,
    receiver_class_support: Sequence[int],
    packet_task_id: int,
    packet_class_support: Sequence[int],
) -> float:
    receiver_classes = set(int(value) for value in receiver_class_support)
    packet_classes = set(int(value) for value in packet_class_support)
    union = receiver_classes | packet_classes
    overlap = len(receiver_classes & packet_classes) / max(1, len(union))
    task_match = 1.0 if int(receiver_task_id) == int(packet_task_id) else 0.0
    return 0.5 * task_match + 0.5 * overlap


def compatibility_score(
    *,
    receiver_task_id: int,
    receiver_class_support: Sequence[int],
    receiver_key: np.ndarray,
    receiver_update_signature: np.ndarray,
    packet_task_id: int,
    packet_class_support: Sequence[int],
    packet_key: np.ndarray,
    packet_update_signature: np.ndarray | None,
    class_weight: float,
    semantic_weight: float,
    update_weight: float,
) -> float:
    class_score = class_task_compatibility(
        receiver_task_id,
        receiver_class_support,
        packet_task_id,
        packet_class_support,
    )
    semantic_score = nonnegative_cosine(receiver_key, packet_key)
    update_score = (
        nonnegative_cosine(receiver_update_signature, packet_update_signature)
        if packet_update_signature is not None
        else 0.0
    )
    return float(
        class_weight * class_score
        + semantic_weight * semantic_score
        + update_weight * update_score
    )


def risk_adjusted_utility(
    current_gain: float,
    old_task_loss_increases: Sequence[float],
    *,
    retention_lambda: float,
    reduction: str,
) -> tuple[float, float]:
    positive_risks = [max(0.0, float(value)) for value in old_task_loss_increases]
    if not positive_risks:
        old_task_risk = 0.0
    elif reduction == "max":
        old_task_risk = max(positive_risks)
    elif reduction == "mean":
        old_task_risk = float(np.mean(positive_risks))
    else:
        raise ValueError("retention reduction must be max or mean")
    utility = float(current_gain) - float(retention_lambda) * old_task_risk
    return utility, old_task_risk


def convex_remote_weights(
    utilities: Mapping[str, float],
    compatibility_scores: Mapping[str, float],
    *,
    local_alpha: float,
) -> tuple[float, dict[str, float]]:
    if not 0.0 <= local_alpha <= 1.0:
        raise ValueError("local_alpha must be in [0, 1]")
    raw = {
        packet_id: max(0.0, float(utility))
        * max(0.0, float(compatibility_scores.get(packet_id, 0.0)))
        for packet_id, utility in utilities.items()
        if float(utility) > 0.0
    }
    normalizer = sum(raw.values())
    if normalizer <= 0.0:
        positive = [packet_id for packet_id, value in utilities.items() if value > 0.0]
        if not positive:
            return 1.0, {}
        raw = {packet_id: 1.0 for packet_id in positive}
        normalizer = float(len(positive))
    remote_mass = 1.0 - float(local_alpha)
    return float(local_alpha), {
        packet_id: remote_mass * value / normalizer
        for packet_id, value in raw.items()
    }


def classifier_anchor_penalty(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    anchor_weight: torch.Tensor,
    anchor_bias: torch.Tensor | None,
    anchored_rows: Sequence[int],
    mu: float,
) -> torch.Tensor:
    rows = tuple(sorted(set(int(value) for value in anchored_rows)))
    if not rows or mu <= 0.0:
        return weight.sum() * 0.0
    index = torch.as_tensor(rows, device=weight.device, dtype=torch.long)
    penalty = torch.mean((weight.index_select(0, index) - anchor_weight.index_select(0, index)) ** 2)
    if bias is not None and anchor_bias is not None:
        penalty = penalty + torch.mean(
            (bias.index_select(0, index) - anchor_bias.index_select(0, index)) ** 2
        )
    return 0.5 * float(mu) * penalty


@dataclass(frozen=True)
class VNextCandidateAudit:
    packet_id: str
    current_gain: float
    old_task_risk: float
    risk_adjusted_utility: float
    compatibility_score: float
    passed: bool
    final_weight: float


@dataclass(frozen=True)
class VNextGateAudit:
    candidates: tuple[VNextCandidateAudit, ...]
    current_local_loss: float
    initial_bundle_gain: float
    initial_bundle_old_task_risk: float
    initial_bundle_utility: float
    final_bundle_gain: float
    final_bundle_old_task_risk: float
    final_bundle_utility: float
    fallback_applied: bool
    fallback_reason: str


@dataclass(frozen=True)
class PersistentWeightProfile:
    name: str
    candidate_source: str
    base_weighting: str
    alpha_policy: str
    fixed_local_alpha: float | None = None
    freshness_enabled: bool = False
    module_complexity: int = 1
    selection_policy: str = "soft_risk"
    risk_budget: float | None = None


@dataclass(frozen=True)
class PersistentCandidateWeight:
    packet_id: str
    compatibility: float
    example_count: int
    utility: float
    age: int
    hops: int
    current_gain: float = 0.0
    old_task_risk: float = 0.0


@dataclass(frozen=True)
class PersistentWeightDecision:
    local_weight: float
    remote_weights: dict[str, float]
    soft_qualities: dict[str, float]
    hard_rejected: dict[str, bool]
    base_weights: dict[str, float]
    freshness_weights: dict[str, float]
    adaptive_quality: float
    remote_mass: float
    selected: dict[str, bool]
    rejection_reasons: dict[str, str]
    risk_efficiency_scores: dict[str, float]
    weighted_risk_contributions: dict[str, float]
    cumulative_weighted_risk: float
    risk_budget: float | None


@dataclass(frozen=True)
class BundleVetoDecision:
    enabled: bool
    threshold: float | None
    utility: float | None
    proposal_present: bool
    passed: bool
    rejected: bool
    proposal_candidate_count: int
    proposal_remote_mass: float


def bundle_veto_decision(
    *,
    threshold: float | None,
    utility: float | None,
    proposal_candidate_count: int,
    proposal_remote_mass: float,
) -> BundleVetoDecision:
    """Decide whether a gate-derived bundle may reach persistent writeback."""

    enabled = threshold is not None
    if threshold is not None and not np.isfinite(threshold):
        raise ValueError("bundle veto threshold must be finite")
    if utility is not None and not np.isfinite(utility):
        raise ValueError("bundle veto utility must be finite")
    if proposal_candidate_count < 0:
        raise ValueError("proposal candidate count cannot be negative")
    if proposal_remote_mass < 0.0 or not np.isfinite(proposal_remote_mass):
        raise ValueError("proposal remote mass must be finite and non-negative")
    proposal_present = (
        proposal_candidate_count > 0 and float(proposal_remote_mass) > 0.0
    )
    passed = bool(
        enabled
        and proposal_present
        and utility is not None
        and float(utility) >= float(threshold)
    )
    rejected = bool(enabled and proposal_present and not passed)
    return BundleVetoDecision(
        enabled=enabled,
        threshold=float(threshold) if threshold is not None else None,
        utility=float(utility) if utility is not None else None,
        proposal_present=proposal_present,
        passed=passed,
        rejected=rejected,
        proposal_candidate_count=int(proposal_candidate_count),
        proposal_remote_mass=float(proposal_remote_mass),
    )


PERSISTENT_WEIGHT_PROFILES = {
    "soft70": PersistentWeightProfile(
        "soft70", "current_contact", "compatibility", "fixed", 0.70, False, 1
    ),
    "soft50": PersistentWeightProfile(
        "soft50", "current_contact", "compatibility", "fixed", 0.50, False, 1
    ),
    "sample_soft": PersistentWeightProfile(
        "sample_soft", "current_contact", "sample_count_compatibility", "sample_count", None, False, 2
    ),
    "adaptive_soft": PersistentWeightProfile(
        "adaptive_soft", "current_contact", "sample_count_compatibility", "adaptive", None, False, 3
    ),
    "cached_sample_soft": PersistentWeightProfile(
        "cached_sample_soft", "persistent_lru_cache", "sample_count_compatibility", "sample_count", None, False, 3
    ),
    "cached_fresh_adaptive": PersistentWeightProfile(
        "cached_fresh_adaptive", "persistent_lru_cache", "sample_count_compatibility_freshness", "adaptive", None, True, 5
    ),
    "risk_budget": PersistentWeightProfile(
        "risk_budget", "current_contact", "sample_count_compatibility", "sample_count", None, False, 4,
        "risk_budget", 0.02,
    ),
}


def soft_risk_quality(
    utility: float,
    *,
    center: float = 0.01,
    temperature: float = 0.02,
    hard_floor: float = -0.02,
) -> tuple[float, bool]:
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError("soft risk temperature must be finite and positive")
    value = float(utility)
    if not np.isfinite(value):
        raise ValueError("soft risk utility must be finite")
    hard_rejected = value < float(hard_floor)
    if hard_rejected:
        return 0.0, True
    scaled = (value - float(center)) / float(temperature)
    if scaled >= 0.0:
        quality = 1.0 / (1.0 + math.exp(-min(scaled, 700.0)))
    else:
        exp_value = math.exp(max(scaled, -700.0))
        quality = exp_value / (1.0 + exp_value)
    return float(quality), False


def persistent_soft_weights(
    profile: PersistentWeightProfile,
    candidates: Sequence[PersistentCandidateWeight],
    *,
    local_example_count: int,
    center: float = 0.01,
    temperature: float = 0.02,
    hard_floor: float = -0.02,
    risk_budget: float | None = None,
    freshness_age_decay: float = 0.25,
    freshness_hop_decay: float = 0.15,
) -> PersistentWeightDecision:
    if local_example_count <= 0:
        raise ValueError("local_example_count must be positive")
    if profile.selection_policy not in {"soft_risk", "risk_budget"}:
        raise ValueError(f"Unknown persistent selection policy: {profile.selection_policy}")
    effective_risk_budget = (
        float(risk_budget)
        if risk_budget is not None
        else profile.risk_budget
    )
    if effective_risk_budget is not None and effective_risk_budget < 0.0:
        raise ValueError("persistent risk budget must be non-negative")
    qualities: dict[str, float] = {}
    rejected: dict[str, bool] = {}
    rejection_reasons: dict[str, str] = {}
    bases: dict[str, float] = {}
    freshness: dict[str, float] = {}
    adjusted: dict[str, float] = {}
    selected: dict[str, bool] = {}
    risk_efficiency: dict[str, float] = {}
    weighted_risk_contributions: dict[str, float] = {}
    for candidate in candidates:
        quality, hard_rejected = soft_risk_quality(
            candidate.utility,
            center=center,
            temperature=temperature,
            hard_floor=hard_floor,
        )
        packet_id = candidate.packet_id
        compatibility = max(0.0, float(candidate.compatibility))
        freshness_weight = (
            math.exp(
                -float(freshness_age_decay) * max(0, int(candidate.age))
                -float(freshness_hop_decay) * max(int(candidate.hops) - 1, 0)
            )
            if profile.freshness_enabled
            else 1.0
        )
        if profile.base_weighting == "compatibility":
            base = compatibility
        else:
            base = float(max(1, int(candidate.example_count))) * compatibility
            if profile.freshness_enabled:
                base *= freshness_weight
        qualities[packet_id] = quality
        rejected[packet_id] = (
            hard_rejected if profile.selection_policy == "soft_risk" else False
        )
        bases[packet_id] = float(base)
        freshness[packet_id] = float(freshness_weight)
        adjusted[packet_id] = 0.0 if hard_rejected else float(base * quality)
        rejection_reasons[packet_id] = (
            "soft_hard_floor"
            if hard_rejected and profile.selection_policy == "soft_risk"
            else ""
        )
        selected[packet_id] = False

    if profile.selection_policy == "risk_budget":
        # S5 is deliberately greedy and auditable: positive-gain, zero-risk
        # candidates are admitted first; risky candidates are ranked by
        # benefit per unit of old-task risk and admitted while the normalized
        # weighted risk stays within the registered budget.
        for candidate in candidates:
            benefit = max(0.0, float(candidate.current_gain)) * max(
                0.0, float(candidate.compatibility)
            )
            risk = max(0.0, float(candidate.old_task_risk))
            risk_efficiency[candidate.packet_id] = (
                benefit / max(risk, 1e-12) if benefit > 0.0 else 0.0
            )
        ordered = sorted(
            candidates,
            key=lambda item: (
                -(1 if max(0.0, float(item.old_task_risk)) <= 0.0 else 0),
                -risk_efficiency[item.packet_id],
                -max(0.0, float(item.current_gain)),
                item.packet_id,
            ),
        )
        budget = float(effective_risk_budget or 0.0)
        for candidate in ordered:
            packet_id = candidate.packet_id
            if hard_rejected := (candidate.utility < float(hard_floor)):
                rejected[packet_id] = True
                rejection_reasons[packet_id] = "soft_hard_floor"
                continue
            if candidate.current_gain <= 0.0:
                rejection_reasons[packet_id] = "nonpositive_current_gain"
                rejected[packet_id] = True
                continue
            tentative = [
                item
                for item in ordered
                if selected.get(item.packet_id, False) or item.packet_id == packet_id
            ]
            tentative_base_total = sum(bases[item.packet_id] for item in tentative)
            local_base = float(local_example_count)
            tentative_local = max(
                0.25, local_base / max(local_base + tentative_base_total, 1e-12)
            )
            tentative_remote_mass = min(0.75, 1.0 - tentative_local)
            tentative_local = 1.0 - tentative_remote_mass
            tentative_normalizer = sum(bases[item.packet_id] for item in tentative)
            tentative_risk = 0.0
            if tentative_normalizer > 0.0:
                tentative_risk = sum(
                    tentative_remote_mass
                    * bases[item.packet_id]
                    / tentative_normalizer
                    * max(0.0, float(item.old_task_risk))
                    for item in tentative
                )
            if tentative_risk <= budget + 1e-12:
                selected[packet_id] = True
                rejection_reasons[packet_id] = "selected_zero_risk" if max(
                    0.0, float(candidate.old_task_risk)
                ) <= 0.0 else "selected_within_risk_budget"
            else:
                rejected[packet_id] = True
                rejection_reasons[packet_id] = "risk_budget_exceeded"
        adjusted = {
            packet_id: bases[packet_id] if selected[packet_id] else 0.0
            for packet_id in bases
        }
    else:
        selected = {
            packet_id: value > 0.0 for packet_id, value in adjusted.items()
        }
        for packet_id, value in adjusted.items():
            if value <= 0.0 and not rejection_reasons[packet_id]:
                rejection_reasons[packet_id] = "zero_adjusted_weight"
    adjusted_total = sum(adjusted.values())
    if adjusted_total <= 0.0:
        return PersistentWeightDecision(
            1.0, {}, qualities, rejected, bases, freshness, 0.0, 0.0,
            selected, rejection_reasons, risk_efficiency,
            weighted_risk_contributions, 0.0,
            effective_risk_budget if profile.selection_policy == "risk_budget" else None,
        )
    selected_ids = [packet_id for packet_id, value in selected.items() if value]
    selected_base_total = sum(bases[packet_id] for packet_id in selected_ids)
    selected_quality_total = sum(
        bases[packet_id] * qualities[packet_id] for packet_id in selected_ids
    )
    selected_adaptive_quality = selected_quality_total / max(
        selected_base_total, 1e-12
    ) if selected_ids else 0.0
    if profile.alpha_policy == "fixed":
        if profile.fixed_local_alpha is None:
            raise ValueError("fixed alpha profile requires fixed_local_alpha")
        local_weight = float(profile.fixed_local_alpha)
        adaptive_quality = selected_adaptive_quality
    elif profile.alpha_policy == "sample_count":
        local_base = float(local_example_count)
        local_weight = max(0.25, local_base / (local_base + adjusted_total))
        adaptive_quality = selected_adaptive_quality
    elif profile.alpha_policy == "adaptive":
        adaptive_quality = selected_adaptive_quality
        local_weight = float(np.clip(0.85 - 0.55 * adaptive_quality, 0.30, 0.80))
    else:
        raise ValueError(f"Unknown persistent alpha policy: {profile.alpha_policy}")
    local_weight = float(np.clip(local_weight, 0.0, 1.0))
    remote_mass = min(0.75, 1.0 - local_weight)
    local_weight = 1.0 - remote_mass
    remote_weights = {
        packet_id: remote_mass * value / adjusted_total
        for packet_id, value in adjusted.items()
        if value > 0.0
    }
    for candidate in candidates:
        weighted_risk_contributions[candidate.packet_id] = (
            remote_weights.get(candidate.packet_id, 0.0)
            * max(0.0, float(candidate.old_task_risk))
        )
    cumulative_weighted_risk = sum(weighted_risk_contributions.values())
    return PersistentWeightDecision(
        local_weight,
        remote_weights,
        qualities,
        rejected,
        bases,
        freshness,
        float(adaptive_quality),
        float(remote_mass),
        selected,
        rejection_reasons,
        risk_efficiency,
        weighted_risk_contributions,
        float(cumulative_weighted_risk),
        effective_risk_budget if profile.selection_policy == "risk_budget" else None,
    )
