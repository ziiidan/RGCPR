from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .packet import PromptPacket


NATIVE_BASELINE_MODES = (
    "fedavg_prompt",
    "fedprox_prompt",
    "cached_prompt_lru",
    "c2prompt_contact",
    "dcfcl_contact",
    "pick_a_back_prompt",
    "powder_centralized",
)

CENTRALIZED_BASELINE_MODES = ("powder_centralized",)
DIRECT_CONTACT_BASELINE_MODES = tuple(
    mode
    for mode in NATIVE_BASELINE_MODES
    if mode not in {*CENTRALIZED_BASELINE_MODES, "cached_prompt_lru"}
)

LEGACY_COMPATIBLE_BASELINE_MODES = (
    "fedavg_prompt",
    "fedprox_prompt",
    "cached_prompt_lru",
    "c2prompt_contact",
    "dcfcl_contact",
)
LEGACY_BASELINE_MODE_MAP = {
    f"{mode}_legacy_adapted": mode for mode in LEGACY_COMPATIBLE_BASELINE_MODES
}
LEGACY_BASELINE_MODES = tuple(LEGACY_BASELINE_MODE_MAP)
BASELINE_MODES = (*NATIVE_BASELINE_MODES, *LEGACY_BASELINE_MODES)

NATIVE_FAIR_MODES = (
    "local_only",
    *NATIVE_BASELINE_MODES,
    "receiver_guided_vnext_core",
    "receiver_guided_vnext_cached_lru_hard_guard",
    "receiver_guided_vnext_cached_lru_guard_prune",
    "receiver_guided_vnext_cached_lru_guard_backoff",
    "receiver_guided_vnext_cached_lru_guard",
)
CORE_FAIR_MODES = (*LEGACY_BASELINE_MODES, "receiver_guided_no_eval_reselection")
CALIBRATED_FAIR_MODES = (*LEGACY_BASELINE_MODES, "receiver_guided")

BASELINE_SCOPE = {
    "fedavg_prompt": {
        "paper_label": "FedAvg-Prompt (native contact adaptation)",
        "implementation_class": "native_contact_adaptation",
        "implemented_core": (
            "current-contact sample-count weighted persistent prompt writeback"
        ),
        "omitted": "central server and full-model aggregation",
    },
    "fedprox_prompt": {
        "paper_label": "FedProx-Prompt (native contact adaptation)",
        "implementation_class": "native_contact_adaptation",
        "implemented_core": (
            "persistent FedAvg-Prompt writeback plus fixed prompt proximal term"
        ),
        "omitted": "central server and full-model proximal optimization",
    },
    "cached_prompt_lru": {
        "paper_label": "CachedPrompt-LRU (Cached-DFL-style adaptation)",
        "implementation_class": "cached_dfl_style_adaptation",
        "implemented_core": (
            "relayable LRU prompt cache plus persistent sample-count prompt writeback"
        ),
        "omitted": "full-model cache, road mobility datasets, and paper-specific cache variants",
    },
    "c2prompt_contact": {
        "paper_label": "C2Prompt-Contact (C2Prompt-inspired adaptation)",
        "implementation_class": "c2prompt_inspired_adaptation",
        "implemented_core": (
            "current-contact task/class-aware persistent prompt writeback"
        ),
        "omitted": "LCDC, classifier aggregation, central coordinator, and original prompt pool",
    },
    "dcfcl_contact": {
        "paper_label": "DCFCL-Contact (DCFCL-inspired adaptation)",
        "implementation_class": "dcfcl_inspired_adaptation",
        "implemented_core": (
            "current-contact affinity selection plus persistent prompt writeback"
        ),
        "omitted": "global partition game, payoff table, and coalition evolution",
    },
    "pick_a_back_prompt": {
        "paper_label": "Pick-a-back-Prompt (adapted)",
        "implementation_class": "direct_contact_decision_pattern_adaptation",
        "implemented_core": (
            "single direct-contact source selection by label-free decision-pattern "
            "similarity followed by persistent prompt initialization"
        ),
        "omitted": (
            "CPG/Piggyback masks, pruning-ratio search, model expansion, profiling-input "
            "optimization, and full-backbone reuse"
        ),
    },
    "powder_centralized": {
        "paper_label": "Centralized Powder (adapted upper bound)",
        "implementation_class": "centralized_task_prompt_adaptation",
        "implemented_core": (
            "server-side task-matched sample-count prompt aggregation and broadcast"
        ),
        "omitted": (
            "Powder-specific prompt-pool architecture, classifier-row aggregation, "
            "prototype/consolidation variants, and full original training stack"
        ),
    },
}

for legacy_mode, native_mode in LEGACY_BASELINE_MODE_MAP.items():
    native_scope = BASELINE_SCOPE[native_mode]
    BASELINE_SCOPE[legacy_mode] = {
        "paper_label": f"{native_scope['paper_label']} + legacy transient fusion",
        "implementation_class": "legacy_adapted_compatibility",
        "implemented_core": (
            "historical transient parameter-average training and remote-fused evaluation"
        ),
        "omitted": native_scope["omitted"],
        "legacy_of": native_mode,
    }


def canonical_baseline_mode(mode: str) -> str:
    if mode in NATIVE_BASELINE_MODES:
        return mode
    try:
        return LEGACY_BASELINE_MODE_MAP[mode]
    except KeyError as error:
        raise ValueError(f"Unknown baseline mode: {mode}") from error


def is_native_baseline_mode(mode: str) -> bool:
    return mode in NATIVE_BASELINE_MODES


def is_legacy_baseline_mode(mode: str) -> bool:
    return mode in LEGACY_BASELINE_MODES


def is_centralized_baseline_mode(mode: str) -> bool:
    return (
        mode in BASELINE_MODES
        and canonical_baseline_mode(mode) in CENTRALIZED_BASELINE_MODES
    )


@dataclass(frozen=True)
class BaselineFusionDecision:
    """A train-only prompt fusion decision made before the safety audit."""

    method: str
    fusion_kind: str
    local_weight: float
    remote_weights: tuple[tuple[str, float], ...]
    selection_scores: tuple[tuple[str, float], ...]
    accepted_packet_ids: tuple[str, ...]
    selection_rule: str

    def __post_init__(self) -> None:
        if self.method not in BASELINE_MODES:
            raise ValueError(f"Unknown baseline method: {self.method}")
        if self.fusion_kind != "parameter_average":
            raise ValueError(
                "Baseline prompt adapters require parameter_average fusion"
            )
        if not np.isfinite(self.local_weight) or self.local_weight < 0.0:
            raise ValueError("local_weight must be finite and non-negative")
        values = dict(self.remote_weights)
        if len(values) != len(self.remote_weights):
            raise ValueError("remote packet ids must be unique")
        if any(not np.isfinite(value) or value < 0.0 for value in values.values()):
            raise ValueError("remote weights must be finite and non-negative")
        if not np.isclose(
            self.local_weight + sum(values.values()), 1.0, atol=1e-8, rtol=0.0
        ):
            raise ValueError("local and remote prompt weights must sum to one")

    @property
    def remote_weight_map(self) -> dict[str, float]:
        return dict(self.remote_weights)

    @property
    def selection_score_map(self) -> dict[str, float]:
        return dict(self.selection_scores)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    left_value = np.asarray(left, dtype=np.float64).reshape(-1)
    right_value = np.asarray(right, dtype=np.float64).reshape(-1)
    if left_value.shape != right_value.shape:
        raise ValueError(
            f"Cosine shape mismatch: {left_value.shape} != {right_value.shape}"
        )
    denominator = float(np.linalg.norm(left_value) * np.linalg.norm(right_value))
    if denominator == 0.0:
        return 0.0
    return float(np.clip(np.dot(left_value, right_value) / denominator, -1.0, 1.0))


def compress_update_signature(delta: np.ndarray, dimension: int) -> np.ndarray:
    """Mean-pool a train-only prompt update into a billed float32 signature."""

    if dimension <= 0:
        raise ValueError("update signature dimension must be positive")
    flattened = np.asarray(delta, dtype=np.float32).reshape(-1)
    if flattened.size == 0:
        raise ValueError("cannot compress an empty update")
    boundaries = np.linspace(0, flattened.size, dimension + 1, dtype=np.int64)
    signature = np.zeros(dimension, dtype=np.float32)
    for index, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if stop > start:
            signature[index] = float(flattened[start:stop].mean())
    norm = float(np.linalg.norm(signature))
    if norm > 0.0:
        signature /= norm
    return np.ascontiguousarray(signature)


def _normalized_sample_weights(
    local_example_count: int,
    packets: Sequence[PromptPacket],
) -> tuple[float, dict[str, float]]:
    if local_example_count <= 0:
        raise ValueError("local_example_count must be positive")
    remote_counts = {
        packet.packet_id: float(packet.example_count) for packet in packets
    }
    denominator = float(local_example_count) + sum(remote_counts.values())
    return (
        float(local_example_count) / denominator,
        {packet_id: count / denominator for packet_id, count in remote_counts.items()},
    )


def _equal_task_weights(
    task_id: int,
    class_support: Sequence[int],
    packets: Sequence[PromptPacket],
) -> tuple[float, dict[str, float], dict[str, float]]:
    receiver_classes = set(int(value) for value in class_support)
    if not receiver_classes:
        raise ValueError("class_support must be non-empty")
    relevance: dict[str, float] = {}
    accepted: list[PromptPacket] = []
    for packet in packets:
        overlap = len(receiver_classes & set(packet.class_support)) / len(
            receiver_classes
        )
        score = 1.0 if packet.task_id == task_id else overlap
        relevance[packet.packet_id] = float(score)
        if score > 0.0:
            accepted.append(packet)
    denominator = 1.0 + len(accepted)
    return (
        1.0 / denominator,
        {packet.packet_id: 1.0 / denominator for packet in accepted},
        relevance,
    )


def dcfcl_affinity(
    local_update_signature: np.ndarray,
    remote_update_signature: np.ndarray,
    local_prompt: np.ndarray,
    remote_prompt: np.ndarray,
    model_similarity_weight: float,
) -> tuple[float, float, float]:
    """DCFCL-inspired local affinity: update coherence + sw * model cosine."""

    if model_similarity_weight < 0.0:
        raise ValueError("model_similarity_weight must be non-negative")
    update_coherence = cosine(local_update_signature, remote_update_signature)
    model_similarity = cosine(local_prompt, remote_prompt)
    affinity = update_coherence + model_similarity_weight * model_similarity
    return float(affinity), float(update_coherence), float(model_similarity)


def build_single_source_decision(
    mode: str,
    packets: Sequence[PromptPacket],
    selection_scores: dict[str, float],
    *,
    selection_rule: str,
) -> BaselineFusionDecision:
    """Select exactly one packet, with deterministic packet-id tie breaking."""

    canonical_mode = canonical_baseline_mode(mode)
    if canonical_mode != "pick_a_back_prompt":
        raise ValueError(f"Single-source selection is not registered for {mode}")
    packet_ids = [packet.packet_id for packet in packets]
    if len(set(packet_ids)) != len(packet_ids):
        raise ValueError("baseline candidates must have unique packet ids")
    if set(selection_scores) != set(packet_ids):
        raise ValueError("selection scores must cover every candidate exactly once")
    if any(not np.isfinite(score) for score in selection_scores.values()):
        raise ValueError("selection scores must be finite")
    selected_id = (
        min(packet_ids, key=lambda packet_id: (-selection_scores[packet_id], packet_id))
        if packet_ids
        else None
    )
    return BaselineFusionDecision(
        method=canonical_mode,
        fusion_kind="parameter_average",
        local_weight=0.0 if selected_id is not None else 1.0,
        remote_weights=tuple(
            (packet_id, 1.0 if packet_id == selected_id else 0.0)
            for packet_id in packet_ids
        ),
        selection_scores=tuple(
            (packet_id, float(selection_scores[packet_id])) for packet_id in packet_ids
        ),
        accepted_packet_ids=(selected_id,) if selected_id is not None else (),
        selection_rule=selection_rule,
    )


def build_baseline_fusion_decision(
    mode: str,
    *,
    local_example_count: int,
    local_prompt: np.ndarray,
    local_update_signature: np.ndarray,
    task_id: int,
    class_support: Sequence[int],
    packets: Sequence[PromptPacket],
    dcfcl_model_similarity_weight: float,
    dcfcl_affinity_threshold: float,
) -> BaselineFusionDecision:
    """Build the method decision without consulting gate, audit, or test data."""

    canonical_mode = canonical_baseline_mode(mode)
    if canonical_mode == "pick_a_back_prompt":
        raise ValueError(
            "pick_a_back_prompt requires learner-computed decision-pattern scores"
        )
    if canonical_mode == "powder_centralized":
        raise ValueError(
            "powder_centralized is aggregated by the central simulator path"
        )
    packet_ids = [packet.packet_id for packet in packets]
    if len(set(packet_ids)) != len(packet_ids):
        raise ValueError("baseline candidates must have unique packet ids")

    if canonical_mode in {"fedavg_prompt", "fedprox_prompt", "cached_prompt_lru"}:
        local_weight, remote_weights = _normalized_sample_weights(
            local_example_count, packets
        )
        selection_scores = {packet.packet_id: 1.0 for packet in packets}
        selection_rule = (
            "lru_relay_cache_then_sample_count_prompt_average"
            if canonical_mode == "cached_prompt_lru"
            else "direct_contact_then_sample_count_prompt_average"
        )
    elif canonical_mode == "c2prompt_contact":
        local_weight, remote_weights, selection_scores = _equal_task_weights(
            task_id, class_support, packets
        )
        selection_rule = (
            "canonical_task_or_class_overlap_then_equal_task_frequency_average"
        )
    else:
        receiver_classes = set(int(value) for value in class_support)
        accepted: list[PromptPacket] = []
        selection_scores = {}
        for packet in packets:
            relevant = packet.task_id == task_id or bool(
                receiver_classes & set(packet.class_support)
            )
            if packet.update_signature is None or not relevant:
                selection_scores[packet.packet_id] = float(
                    -1.0 - dcfcl_model_similarity_weight
                )
                continue
            affinity, _, _ = dcfcl_affinity(
                local_update_signature,
                packet.update_signature,
                local_prompt,
                packet.prompt,
                dcfcl_model_similarity_weight,
            )
            selection_scores[packet.packet_id] = affinity
            if affinity > dcfcl_affinity_threshold:
                accepted.append(packet)
        local_weight, remote_weights = _normalized_sample_weights(
            local_example_count, accepted
        )
        selection_rule = "positive_contact_affinity_then_sample_count_coalition_average"

    remote_weights = {
        packet_id: float(remote_weights.get(packet_id, 0.0)) for packet_id in packet_ids
    }
    accepted_ids = tuple(
        packet_id for packet_id in packet_ids if remote_weights[packet_id] > 0.0
    )
    return BaselineFusionDecision(
        method=mode,
        fusion_kind="parameter_average",
        local_weight=float(local_weight),
        remote_weights=tuple(
            (packet_id, remote_weights[packet_id]) for packet_id in packet_ids
        ),
        selection_scores=tuple(
            (packet_id, float(selection_scores.get(packet_id, 0.0)))
            for packet_id in packet_ids
        ),
        accepted_packet_ids=accepted_ids,
        selection_rule=selection_rule,
    )
