from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .cache import (
    AdmissionDecision,
    RetrievalContext,
    ScoreBreakdown,
    SemanticPromptCache,
    byte_normalized_priority,
    cosine_similarity,
)
from .packet import PromptPacket


def _canonical_size(value: dict[str, Any]) -> int:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return len(encoded)


@dataclass(frozen=True)
class PacketInventory:
    owner_id: int
    packet_versions: tuple[tuple[int, int, int, str], ...]
    covered_tasks: tuple[int, ...]
    covered_classes: tuple[int, ...]
    covered_sources: tuple[int, ...]
    context: RetrievalContext

    def to_public_dict(self) -> dict[str, Any]:
        """Return the complete and deliberately narrow contact disclosure."""

        return {
            "owner_id": self.owner_id,
            "packet_versions": [
                {
                    "source_agent_id": source,
                    "task_id": task,
                    "version": version,
                    "packet_id": packet_id,
                }
                for source, task, version, packet_id in self.packet_versions
            ],
            "covered_tasks": list(self.covered_tasks),
            "covered_classes": list(self.covered_classes),
            "covered_sources": list(self.covered_sources),
            "active_context": self.context.public_summary(),
            "privacy_contract": "packet_metadata_and_local_training_context_only",
        }

    @property
    def byte_size(self) -> int:
        return _canonical_size(self.to_public_dict())

    def version_for(self, lineage: tuple[int, int]) -> int | None:
        versions = [
            version
            for source, task, version, _ in self.packet_versions
            if (source, task) == lineage
        ]
        return max(versions) if versions else None


@dataclass(frozen=True)
class TransmittedPacket:
    packet: PromptPacket
    score: ScoreBreakdown
    admission: AdmissionDecision


@dataclass(frozen=True)
class ContactExchangeResult:
    sender_id: int
    receiver_id: int
    inventory_bytes: int
    packet_payload_bytes: int
    packet_metadata_bytes: int
    total_bytes: int
    selected_count: int
    admitted_count: int
    skipped_hop_limit_count: int
    eligible_candidate_count: int
    skipped_byte_budget_count: int
    skipped_byte_budget_bytes: int
    skipped_min_age_count: int
    skipped_min_age_bytes: int
    minimum_packet_age_rounds: int
    transmissions: tuple[TransmittedPacket, ...]


def build_inventory(
    cache: SemanticPromptCache, context: RetrievalContext
) -> PacketInventory:
    context.require_training_decision("Contact inventory")
    packets = cache.values()
    return PacketInventory(
        owner_id=cache.owner_id,
        packet_versions=tuple(
            sorted(
                (
                    item.source_agent_id,
                    item.task_id,
                    item.version,
                    item.packet_id,
                )
                for item in packets
            )
        ),
        covered_tasks=tuple(sorted({item.task_id for item in packets})),
        covered_classes=tuple(
            sorted({value for item in packets for value in item.class_support})
        ),
        covered_sources=tuple(sorted({item.source_agent_id for item in packets})),
        context=context,
    )


def _transmission_score(
    packet: PromptPacket,
    inventory: PacketInventory,
    cache: SemanticPromptCache,
    transmitted_bytes: int,
) -> ScoreBreakdown:
    """Score receiver utility using only information disclosed by its inventory."""

    task_gain = 1.0 if packet.task_id not in inventory.covered_tasks else 0.0
    class_gain = len(set(packet.class_support) - set(inventory.covered_classes)) / len(
        packet.class_support
    )
    coverage_gain = 0.5 * task_gain + 0.5 * class_gain
    alignment = max(0.0, cosine_similarity(packet.key, inventory.context.query_key))
    weights = cache.weights
    total = weights.coverage * coverage_gain + weights.alignment * alignment
    return ScoreBreakdown(
        coverage_gain=coverage_gain,
        query_alignment=alignment,
        novelty=0.0,
        source_diversity=0.0,
        age_penalty=0.0,
        hop_penalty=0.0,
        total=total,
        byte_priority=byte_normalized_priority(
            total, transmitted_bytes, weights.byte_cost_exponent
        ),
    )


def exchange_one_way(
    sender_cache: SemanticPromptCache,
    receiver_cache: SemanticPromptCache,
    receiver_context: RetrievalContext,
    current_round: int,
    byte_budget: int,
    allow_relay: bool,
    max_hops: int = 4,
    transmission_policy: str | None = None,
    minimum_packet_age_rounds: int = 0,
) -> ContactExchangeResult:
    """Perform receiver-inventory-first transfer under one directed budget."""

    receiver_context.require_training_decision("Contact exchange")
    selected_policy = transmission_policy or sender_cache.policy
    if selected_policy not in {"semantic", "lru", "random"}:
        raise ValueError(
            "transmission_policy must be semantic, lru, or random"
        )
    if max_hops <= 0:
        raise ValueError("max_hops must be positive")
    if minimum_packet_age_rounds < 0:
        raise ValueError("minimum_packet_age_rounds must be non-negative")
    inventory = build_inventory(receiver_cache, receiver_context)
    inventory_bytes = inventory.byte_size
    if inventory_bytes > byte_budget:
        raise ValueError(
            f"Contact byte budget {byte_budget} is smaller than the receiver "
            f"inventory ({inventory_bytes} bytes)"
        )
    remaining = max(0, byte_budget - inventory_bytes)
    candidates: list[tuple[PromptPacket, PromptPacket, ScoreBreakdown]] = []
    skipped_hop_limit_count = 0
    skipped_min_age_count = 0
    skipped_min_age_bytes = 0
    for packet in sender_cache.values():
        if not allow_relay and packet.source_agent_id != sender_cache.owner_id:
            continue
        known_version = inventory.version_for(packet.lineage_key)
        if known_version is not None and known_version >= packet.version:
            continue
        if packet.hops >= max_hops:
            skipped_hop_limit_count += 1
            continue
        if current_round - packet.created_round < minimum_packet_age_rounds:
            skipped_min_age_count += 1
            skipped_min_age_bytes += packet.total_bytes
            continue
        forwarded = packet.forwarded(sender_cache.owner_id, current_round)
        candidates.append(
            (
                packet,
                forwarded,
                _transmission_score(
                    packet,
                    inventory,
                    receiver_cache,
                    forwarded.total_bytes,
                ),
            )
        )
    if selected_policy == "lru":
        candidates.sort(
            key=lambda item: (-sender_cache.recency(item[0]), item[0].packet_id)
        )
    elif selected_policy == "random":
        candidates.sort(
            key=lambda item: (
                sender_cache.random_priority(
                    "transmission",
                    current_round,
                    receiver_cache.owner_id,
                    item[0].packet_id,
                ),
                item[0].packet_id,
            )
        )
    else:
        candidates.sort(
            key=lambda item: (-item[2].byte_priority, item[0].packet_id)
        )

    selected: list[tuple[PromptPacket, ScoreBreakdown]] = []
    skipped_byte_budget_count = 0
    skipped_byte_budget_bytes = 0
    for _, forwarded, score in candidates:
        if forwarded.total_bytes <= remaining:
            selected.append((forwarded, score))
            remaining -= forwarded.total_bytes
        else:
            skipped_byte_budget_count += 1
            skipped_byte_budget_bytes += forwarded.total_bytes

    # Transmission policy determines the selected set under a binding budget.
    # Receiver retention must not depend on the order that produced that set.
    selected.sort(key=lambda item: item[0].packet_id)
    transmissions: list[TransmittedPacket] = []
    for packet, score in selected:
        decision = receiver_cache.admit(packet, receiver_context, current_round)
        transmissions.append(TransmittedPacket(packet, score, decision))

    payload_bytes = sum(item[0].payload_bytes for item in selected)
    metadata_bytes = sum(item[0].metadata_bytes for item in selected)
    total_bytes = inventory_bytes + payload_bytes + metadata_bytes
    return ContactExchangeResult(
        sender_id=sender_cache.owner_id,
        receiver_id=receiver_cache.owner_id,
        inventory_bytes=inventory_bytes,
        packet_payload_bytes=payload_bytes,
        packet_metadata_bytes=metadata_bytes,
        total_bytes=total_bytes,
        selected_count=len(selected),
        admitted_count=sum(item.admission.admitted for item in transmissions),
        skipped_hop_limit_count=skipped_hop_limit_count,
        eligible_candidate_count=len(candidates),
        skipped_byte_budget_count=skipped_byte_budget_count,
        skipped_byte_budget_bytes=skipped_byte_budget_bytes,
        skipped_min_age_count=skipped_min_age_count,
        skipped_min_age_bytes=skipped_min_age_bytes,
        minimum_packet_age_rounds=minimum_packet_age_rounds,
        transmissions=tuple(transmissions),
    )
