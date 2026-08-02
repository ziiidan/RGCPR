from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Dict, Sequence

import numpy as np

from .packet import PromptPacket


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        raise ValueError(f"Key shape mismatch: {left.shape} != {right.shape}")
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))


def byte_normalized_priority(
    total: float, total_bytes: int, exponent: float
) -> float:
    """Normalize positive value per byte without rewarding large negative items."""

    scale = total_bytes**exponent
    return total / scale if total >= 0.0 else total * scale


@dataclass(frozen=True)
class RetrievalContext:
    """A training decision context or a read-only unlabeled inference query."""

    task_id: int | None
    class_support: tuple[int, ...]
    query_key: np.ndarray
    origin: str = "local_training_context"

    def __post_init__(self) -> None:
        allowed = {
            "local_training_context",
            "unlabeled_inference_input",
            "offline_task_aware_evaluation",
        }
        if self.origin not in allowed:
            raise ValueError(
                "Retrieval context origin must be local_training_context or "
                "unlabeled_inference_input"
            )
        support = tuple(sorted(set(int(value) for value in self.class_support)))
        query = np.ascontiguousarray(self.query_key)
        if query.ndim != 1:
            raise ValueError("query_key must be 1-D")
        if self.origin in {
            "local_training_context",
            "offline_task_aware_evaluation",
        }:
            if self.task_id is None or self.task_id < 0:
                raise ValueError("Training context task_id must be non-negative")
            if not support:
                raise ValueError("Training context class_support must be non-empty")
        elif self.task_id is not None or support:
            raise ValueError(
                "Unlabeled inference context must not include task_id or class_support"
            )
        object.__setattr__(self, "class_support", support)
        object.__setattr__(self, "query_key", query)

    @property
    def permits_state_mutation(self) -> bool:
        return self.origin == "local_training_context"

    def require_training_decision(self, operation: str) -> None:
        if not self.permits_state_mutation:
            raise ValueError(f"{operation} requires local_training_context")

    def public_summary(self) -> dict[str, object]:
        summary: dict[str, object] = {
            "active_task_id": self.task_id,
            "active_class_support": list(self.class_support),
            "context_origin": self.origin,
        }
        key_name = (
            "training_query_key"
            if self.origin == "local_training_context"
            else "inference_query_key"
        )
        summary[key_name] = self.query_key.tolist()
        return summary


@dataclass(frozen=True)
class ScoreWeights:
    coverage: float = 1.0
    alignment: float = 0.8
    novelty: float = 0.7
    source_diversity: float = 0.35
    age_penalty: float = 0.04
    hop_penalty: float = 0.04
    age_normalizer: float = 10.0
    hop_normalizer: float = 4.0
    byte_cost_exponent: float = 1.0

    def __post_init__(self) -> None:
        positive = (
            self.coverage
            + self.alignment
            + self.novelty
            + self.source_diversity
        )
        retention_positive = self.coverage + self.novelty + self.source_diversity
        routing_positive = self.coverage + self.alignment
        values = (
            self.coverage,
            self.alignment,
            self.novelty,
            self.source_diversity,
            self.age_penalty,
            self.hop_penalty,
        )
        if any(value < 0.0 for value in values):
            raise ValueError("Semantic score weights cannot be negative")
        if positive <= 0.0:
            raise ValueError("At least one positive semantic score weight is required")
        if retention_positive <= 0.0:
            raise ValueError("Retention requires coverage, novelty, or source diversity")
        if routing_positive <= 0.0:
            raise ValueError("Transmission and retrieval require coverage or alignment")
        if self.age_penalty + self.hop_penalty > 0.2 * min(
            retention_positive, routing_positive
        ):
            raise ValueError(
                "Age and hop must remain weak in retention and retrieval scores"
            )
        if self.age_normalizer <= 0.0 or self.hop_normalizer <= 0.0:
            raise ValueError("Score normalizers must be positive")
        if not 0.0 <= self.byte_cost_exponent <= 1.0:
            raise ValueError("byte_cost_exponent must be in [0, 1]")


@dataclass(frozen=True)
class ScoreBreakdown:
    coverage_gain: float
    query_alignment: float
    novelty: float
    source_diversity: float
    age_penalty: float
    hop_penalty: float
    total: float
    byte_priority: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    reason: str
    evicted_packet_ids: tuple[str, ...]
    score: ScoreBreakdown | None


@dataclass(frozen=True)
class RetrievalResult:
    packet: PromptPacket
    rank: int
    score: ScoreBreakdown


class SemanticPromptCache:
    """Deterministic byte-bounded prompt cache with pluggable retention policy."""

    def __init__(
        self,
        owner_id: int,
        capacity_packets: int,
        capacity_bytes: int,
        max_packet_bytes: int,
        weights: ScoreWeights | None = None,
        policy: str = "semantic",
        random_seed: int = 0,
    ) -> None:
        if policy not in {"semantic", "lru", "random"}:
            raise ValueError("policy must be semantic, lru, or random")
        if min(capacity_packets, capacity_bytes, max_packet_bytes) <= 0:
            raise ValueError("Cache capacities must be positive")
        self.owner_id = owner_id
        self.capacity_packets = capacity_packets
        self.capacity_bytes = capacity_bytes
        self.max_packet_bytes = max_packet_bytes
        self.weights = weights or ScoreWeights()
        self.policy = policy
        self.random_seed = int(random_seed)
        self._entries: Dict[str, PromptPacket] = {}
        self._last_used: Dict[str, int] = {}

    @property
    def packet_count(self) -> int:
        return len(self._entries)

    @property
    def total_bytes(self) -> int:
        return sum(item.total_bytes for item in self._entries.values())

    def values(self) -> tuple[PromptPacket, ...]:
        return tuple(self._entries[key] for key in sorted(self._entries))

    def has_packet(self, packet_id: str) -> bool:
        return packet_id in self._entries

    def lineage_versions(self) -> dict[tuple[int, int], int]:
        versions: dict[tuple[int, int], int] = {}
        for packet in self._entries.values():
            versions[packet.lineage_key] = max(
                versions.get(packet.lineage_key, -1), packet.version
            )
        return versions

    def recency(self, packet: PromptPacket) -> int:
        """Return deterministic LRU recency for transmission baselines."""

        return self._last_used.get(packet.packet_id, packet.received_round)

    def snapshot(self) -> "SemanticPromptCache":
        """Return an immutable-packet snapshot for synchronous round sending."""

        snapshot = SemanticPromptCache(
            owner_id=self.owner_id,
            capacity_packets=self.capacity_packets,
            capacity_bytes=self.capacity_bytes,
            max_packet_bytes=self.max_packet_bytes,
            weights=self.weights,
            policy=self.policy,
            random_seed=self.random_seed,
        )
        snapshot._entries = dict(self._entries)
        snapshot._last_used = dict(self._last_used)
        return snapshot

    def _byte_priority(self, total: float, packet: PromptPacket) -> float:
        return byte_normalized_priority(
            total, packet.total_bytes, self.weights.byte_cost_exponent
        )

    def random_priority(self, namespace: str, *parts: object) -> int:
        """Return a stable seeded pseudo-random priority without mutable RNG state."""

        value = ":".join(
            [str(self.random_seed), str(self.owner_id), namespace]
            + [str(part) for part in parts]
        )
        return int.from_bytes(
            hashlib.sha256(value.encode("utf-8")).digest()[:8], "big"
        )

    def _retention_score(
        self,
        packet: PromptPacket,
        current_round: int,
        comparison_packets: Sequence[PromptPacket],
    ) -> ScoreBreakdown:
        """Score long-horizon cache value without current-query information."""

        others = [
            item
            for item in comparison_packets
            if item.packet_id != packet.packet_id
        ]
        covered_tasks = {item.task_id for item in others}
        covered_classes = {value for item in others for value in item.class_support}
        task_gain = 1.0 if packet.task_id not in covered_tasks else 0.0
        class_gain = len(set(packet.class_support) - covered_classes) / len(
            packet.class_support
        )
        coverage_gain = 0.5 * task_gain + 0.5 * class_gain
        if others:
            maximum_similarity = max(
                cosine_similarity(packet.key, item.key) for item in others
            )
            novelty = 0.5 * (1.0 - maximum_similarity)
        else:
            novelty = 1.0
        source_count = sum(
            item.source_agent_id == packet.source_agent_id for item in others
        )
        source_diversity = 1.0 / (1.0 + source_count)
        age = max(0, current_round - packet.created_round)
        age_penalty = age / (age + self.weights.age_normalizer)
        hop_penalty = packet.hops / (packet.hops + self.weights.hop_normalizer)
        total = (
            self.weights.coverage * coverage_gain
            + self.weights.novelty * novelty
            + self.weights.source_diversity * source_diversity
            - self.weights.age_penalty * age_penalty
            - self.weights.hop_penalty * hop_penalty
        )
        return ScoreBreakdown(
            coverage_gain=coverage_gain,
            query_alignment=0.0,
            novelty=novelty,
            source_diversity=source_diversity,
            age_penalty=age_penalty,
            hop_penalty=hop_penalty,
            total=total,
            byte_priority=self._byte_priority(total, packet),
        )

    def score_packet(
        self,
        packet: PromptPacket,
        context: RetrievalContext,
        current_round: int,
        comparison_packets: Sequence[PromptPacket] | None = None,
    ) -> ScoreBreakdown:
        """Return the retention score; ``context`` is ignored by design."""

        del context
        comparison = list(comparison_packets or self._entries.values())
        return self._retention_score(packet, current_round, comparison)

    def _retrieval_score(
        self,
        packet: PromptPacket,
        context: RetrievalContext,
        current_round: int,
    ) -> ScoreBreakdown:
        """Score current-task use without cache novelty or source diversity."""

        task_match = (
            1.0
            if context.task_id is not None and packet.task_id == context.task_id
            else 0.0
        )
        class_overlap = (
            len(set(packet.class_support) & set(context.class_support))
            / len(context.class_support)
            if context.class_support
            else 0.0
        )
        relevance = 0.5 * task_match + 0.5 * class_overlap
        alignment = max(0.0, cosine_similarity(packet.key, context.query_key))
        age = max(0, current_round - packet.created_round)
        age_penalty = age / (age + self.weights.age_normalizer)
        hop_penalty = packet.hops / (packet.hops + self.weights.hop_normalizer)
        total = (
            self.weights.coverage * relevance
            + self.weights.alignment * alignment
            - self.weights.age_penalty * age_penalty
            - self.weights.hop_penalty * hop_penalty
        )
        return ScoreBreakdown(
            coverage_gain=relevance,
            query_alignment=alignment,
            novelty=0.0,
            source_diversity=0.0,
            age_penalty=age_penalty,
            hop_penalty=hop_penalty,
            total=total,
            byte_priority=total,
        )

    def retrieval_score(
        self,
        packet: PromptPacket,
        context: RetrievalContext,
        current_round: int,
    ) -> ScoreBreakdown:
        """Score a candidate without changing cache recency or membership."""

        return self._retrieval_score(packet, context, current_round)

    def mark_used(self, packet_ids: Sequence[str], current_round: int) -> None:
        """Update recency only for persistent packets actually used by training."""

        for packet_id in packet_ids:
            if packet_id in self._entries:
                self._last_used[packet_id] = current_round

    def admit(
        self,
        packet: PromptPacket,
        context: RetrievalContext,
        current_round: int,
    ) -> AdmissionDecision:
        context.require_training_decision("Cache admission")
        if packet.total_bytes > self.max_packet_bytes:
            return AdmissionDecision(False, "packet_byte_budget", (), None)
        lineage_matches = [
            item
            for item in self._entries.values()
            if item.lineage_key == packet.lineage_key
        ]
        if any(item.version >= packet.version for item in lineage_matches):
            reason = "duplicate" if self.has_packet(packet.packet_id) else "version_dominated"
            return AdmissionDecision(False, reason, (), None)

        dominated_ids = {
            item.packet_id for item in lineage_matches if item.version < packet.version
        }
        candidates = [
            item for item in self._entries.values() if item.packet_id not in dominated_ids
        ] + [packet]

        scores = {
            item.packet_id: self._retention_score(item, current_round, candidates)
            for item in candidates
        }
        if self.policy == "semantic":
            ranked = sorted(
                candidates,
                key=lambda item: (
                    -scores[item.packet_id].byte_priority,
                    item.packet_id,
                ),
            )
        elif self.policy == "lru":
            ranked = sorted(
                candidates,
                key=lambda item: (
                    -(
                        current_round
                        if item.packet_id == packet.packet_id
                        else self._last_used.get(item.packet_id, item.received_round)
                    ),
                    -item.version,
                    item.packet_id,
                ),
            )
        else:
            ranked = sorted(
                candidates,
                key=lambda item: (
                    self.random_priority("retention", item.packet_id),
                    item.packet_id,
                ),
            )

        retained: list[PromptPacket] = []
        retained_bytes = 0
        for item in ranked:
            if len(retained) >= self.capacity_packets:
                continue
            if retained_bytes + item.total_bytes > self.capacity_bytes:
                continue
            retained.append(item)
            retained_bytes += item.total_bytes
        retained_ids = {item.packet_id for item in retained}
        if packet.packet_id not in retained_ids:
            return AdmissionDecision(
                False, "capacity_rank", (), scores[packet.packet_id]
            )

        previous_ids = set(self._entries)
        evicted = tuple(sorted(previous_ids - retained_ids))
        self._entries = {item.packet_id: item for item in retained}
        self._last_used = {
            packet_id: self._last_used.get(packet_id, current_round)
            for packet_id in retained_ids
        }
        self._last_used[packet.packet_id] = current_round
        return AdmissionDecision(True, "admitted", evicted, scores[packet.packet_id])

    def retrieve(
        self,
        context: RetrievalContext,
        top_k: int,
        current_round: int,
        exclude_source_id: int | None = None,
        mutate_recency: bool | None = None,
    ) -> tuple[RetrievalResult, ...]:
        if top_k <= 0:
            return ()
        packets = [
            packet
            for packet in self._entries.values()
            if exclude_source_id is None or packet.source_agent_id != exclude_source_id
        ]
        scored = [
            (item, self._retrieval_score(item, context, current_round))
            for item in packets
        ]
        scored.sort(key=lambda item: (-item[1].total, item[0].packet_id))
        results = tuple(
            RetrievalResult(packet=item, rank=rank, score=score)
            for rank, (item, score) in enumerate(scored[:top_k], start=1)
        )
        should_mutate = (
            context.permits_state_mutation
            if mutate_recency is None
            else bool(mutate_recency)
        )
        if should_mutate:
            for result in results:
                self._last_used[result.packet.packet_id] = current_round
        return results
