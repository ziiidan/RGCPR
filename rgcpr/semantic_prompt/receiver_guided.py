from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .cache import AdmissionDecision, RetrievalContext, ScoreBreakdown, SemanticPromptCache
from .packet import PromptPacket


def _canonical_bytes(value: dict[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def _canonical_size(value: dict[str, Any]) -> int:
    return len(_canonical_bytes(value))


@dataclass(frozen=True)
class _DescriptorCacheView:
    """Prompt-free packet view used only by deterministic admission preview."""

    packet_id: str
    source_agent_id: int
    task_id: int
    class_support: tuple[int, ...]
    version: int
    created_round: int
    received_round: int
    hops: int
    key: np.ndarray
    total_bytes: int

    @property
    def lineage_key(self) -> tuple[int, int]:
        return self.source_agent_id, self.task_id


@dataclass(frozen=True)
class PromptDescriptor:
    """Sender-public packet description; it deliberately contains no prompt."""

    packet_id: str
    source_agent_id: int
    task_id: int
    class_support: tuple[int, ...]
    version: int
    created_round: int
    received_round: int
    hops: int
    example_count: int
    provenance: tuple[str, ...]
    prompt_shape: tuple[int, ...]
    prompt_dtype: str
    prompt_payload_bytes: int
    packet_metadata_bytes: int
    key: np.ndarray
    update_signature: np.ndarray | None = None

    def __post_init__(self) -> None:
        key = np.ascontiguousarray(self.key).copy()
        if key.ndim != 1 or not np.issubdtype(key.dtype, np.floating):
            raise ValueError("descriptor key must be a one-dimensional float array")
        key.setflags(write=False)
        object.__setattr__(self, "key", key)
        signature = None
        if self.update_signature is not None:
            signature = np.ascontiguousarray(self.update_signature).copy()
            if signature.ndim != 1 or not np.issubdtype(
                signature.dtype, np.floating
            ):
                raise ValueError(
                    "descriptor update signature must be a one-dimensional float array"
                )
            if not np.all(np.isfinite(signature)):
                raise ValueError("descriptor update signature must be finite")
            signature.setflags(write=False)
        object.__setattr__(self, "update_signature", signature)

    @classmethod
    def from_packet(cls, packet: PromptPacket) -> "PromptDescriptor":
        return cls(
            packet_id=packet.packet_id,
            source_agent_id=packet.source_agent_id,
            task_id=packet.task_id,
            class_support=packet.class_support,
            version=packet.version,
            created_round=packet.created_round,
            received_round=packet.received_round,
            hops=packet.hops,
            example_count=packet.example_count,
            provenance=packet.provenance,
            prompt_shape=packet.prompt_shape,
            prompt_dtype=packet.prompt.dtype.str,
            prompt_payload_bytes=int(packet.prompt.nbytes),
            packet_metadata_bytes=packet.metadata_bytes,
            key=packet.key,
            update_signature=packet.update_signature,
        )

    @property
    def lineage_key(self) -> tuple[int, int]:
        return self.source_agent_id, self.task_id

    @property
    def key_payload_bytes(self) -> int:
        return int(self.key.nbytes)

    @property
    def stored_packet_bytes(self) -> int:
        return (
            self.prompt_payload_bytes
            + self.key_payload_bytes
            + self.update_signature_payload_bytes
            + self.packet_metadata_bytes
        )

    @property
    def update_signature_payload_bytes(self) -> int:
        return (
            int(self.update_signature.nbytes)
            if self.update_signature is not None
            else 0
        )

    def wire_metadata(self) -> dict[str, Any]:
        metadata = {
            "packet_id": self.packet_id,
            "source_agent_id": self.source_agent_id,
            "task_id": self.task_id,
            "class_support": list(self.class_support),
            "version": self.version,
            "created_round": self.created_round,
            "received_round": self.received_round,
            "hops": self.hops,
            "example_count": self.example_count,
            "provenance": list(self.provenance),
            "prompt_shape": list(self.prompt_shape),
            "prompt_dtype": self.prompt_dtype,
            "prompt_payload_bytes": self.prompt_payload_bytes,
            "key_dtype": self.key.dtype.str,
            "key_shape": list(self.key.shape),
            "key_sha256": hashlib.sha256(self.key.tobytes(order="C")).hexdigest(),
            "packet_metadata_bytes": self.packet_metadata_bytes,
        }
        if self.update_signature is not None:
            metadata.update(
                {
                    "update_signature_dtype": self.update_signature.dtype.str,
                    "update_signature_shape": list(self.update_signature.shape),
                    "update_signature_sha256": hashlib.sha256(
                        self.update_signature.tobytes(order="C")
                    ).hexdigest(),
                }
            )
        return metadata

    @property
    def wire_metadata_bytes(self) -> int:
        return _canonical_size(self.wire_metadata())

    def cache_view(self) -> _DescriptorCacheView:
        return _DescriptorCacheView(
            packet_id=self.packet_id,
            source_agent_id=self.source_agent_id,
            task_id=self.task_id,
            class_support=self.class_support,
            version=self.version,
            created_round=self.created_round,
            received_round=self.received_round,
            hops=self.hops,
            key=self.key,
            total_bytes=self.stored_packet_bytes,
        )


@dataclass(frozen=True)
class SenderManifest:
    sender_id: int
    receiver_id: int
    round_id: int
    descriptors: tuple[PromptDescriptor, ...]
    skipped_hop_limit_count: int
    skipped_min_age_count: int = 0
    skipped_min_age_bytes: int = 0

    def envelope(self) -> dict[str, Any]:
        return {
            "protocol": "receiver_guided_descriptor_manifest_v1",
            "sender_id": self.sender_id,
            "receiver_id": self.receiver_id,
            "round": self.round_id,
            "descriptor_count": len(self.descriptors),
            "descriptor_packet_ids": [item.packet_id for item in self.descriptors],
            "privacy_contract": "sender_packet_descriptors_only",
        }

    @property
    def envelope_bytes(self) -> int:
        return _canonical_size(self.envelope())

    @property
    def metadata_bytes(self) -> int:
        return self.envelope_bytes + sum(
            item.wire_metadata_bytes for item in self.descriptors
        )

    @property
    def key_payload_bytes(self) -> int:
        return sum(item.key_payload_bytes for item in self.descriptors)

    @property
    def update_signature_payload_bytes(self) -> int:
        return sum(
            item.update_signature_payload_bytes for item in self.descriptors
        )

    @property
    def total_bytes(self) -> int:
        return (
            self.metadata_bytes
            + self.key_payload_bytes
            + self.update_signature_payload_bytes
        )


@dataclass(frozen=True)
class PromptRequestEntry:
    packet_id: str
    use_now: bool
    cache_for_relay: bool

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "packet_id": self.packet_id,
            "use_now": self.use_now,
            "cache_for_relay": self.cache_for_relay,
        }


@dataclass(frozen=True)
class PromptRequest:
    receiver_id: int
    sender_id: int
    round_id: int
    entries: tuple[PromptRequestEntry, ...]

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "protocol": "receiver_guided_prompt_request_v1",
            "receiver_id": self.receiver_id,
            "sender_id": self.sender_id,
            "round": self.round_id,
            "requests": [item.to_public_dict() for item in self.entries],
            "privacy_contract": "packet_ids_and_storage_intent_only",
        }

    @property
    def byte_size(self) -> int:
        return _canonical_size(self.to_public_dict())


@dataclass(frozen=True)
class ReceiverGuidedTransmission:
    packet: PromptPacket
    descriptor: PromptDescriptor
    private_score: ScoreBreakdown
    use_now_requested: bool
    cache_for_relay: bool
    preview_admission: AdmissionDecision
    actual_admission: AdmissionDecision | None
    compatibility_score: float | None = None


@dataclass(frozen=True)
class ReceiverGuidedExchangeResult:
    sender_id: int
    receiver_id: int
    manifest_metadata_bytes: int
    manifest_key_bytes: int
    manifest_update_signature_bytes: int
    request_bytes: int
    prompt_payload_bytes: int
    total_bytes: int
    descriptor_count: int
    eligible_candidate_count: int
    requested_count: int
    use_now_requested_count: int
    cache_for_relay_count: int
    admitted_count: int
    skipped_hop_limit_count: int
    skipped_byte_budget_count: int
    skipped_byte_budget_prompt_bytes: int
    skipped_min_age_count: int
    skipped_min_age_bytes: int
    minimum_packet_age_rounds: int
    preview_actual_match: bool
    request: PromptRequest
    transmissions: tuple[ReceiverGuidedTransmission, ...]
    prefilter_rejected_count: int = 0


def build_sender_manifest(
    sender_cache: SemanticPromptCache,
    receiver_id: int,
    current_round: int,
    *,
    allow_relay: bool,
    max_hops: int,
    minimum_packet_age_rounds: int = 0,
) -> tuple[SenderManifest, dict[str, PromptPacket]]:
    """Build a full sender descriptor manifest and keep prompts sender-side."""

    descriptors: list[PromptDescriptor] = []
    payloads: dict[str, PromptPacket] = {}
    skipped_hop_limit_count = 0
    skipped_min_age_count = 0
    skipped_min_age_bytes = 0
    if minimum_packet_age_rounds < 0:
        raise ValueError("minimum_packet_age_rounds must be non-negative")
    for packet in sender_cache.values():
        if not allow_relay and packet.source_agent_id != sender_cache.owner_id:
            continue
        if packet.hops >= max_hops:
            skipped_hop_limit_count += 1
            continue
        if current_round - packet.created_round < minimum_packet_age_rounds:
            skipped_min_age_count += 1
            skipped_min_age_bytes += packet.total_bytes
            continue
        forwarded = packet.forwarded(sender_cache.owner_id, current_round)
        descriptor = PromptDescriptor.from_packet(forwarded)
        descriptors.append(descriptor)
        payloads[descriptor.packet_id] = forwarded
    descriptors.sort(key=lambda item: item.packet_id)
    return (
        SenderManifest(
            sender_id=sender_cache.owner_id,
            receiver_id=receiver_id,
            round_id=current_round,
            descriptors=tuple(descriptors),
            skipped_hop_limit_count=skipped_hop_limit_count,
            skipped_min_age_count=skipped_min_age_count,
            skipped_min_age_bytes=skipped_min_age_bytes,
        ),
        payloads,
    )


def receiver_guided_exchange_one_way(
    sender_cache: SemanticPromptCache,
    receiver_cache: SemanticPromptCache,
    receiver_context: RetrievalContext,
    current_round: int,
    byte_budget: int,
    *,
    request_top_k: int,
    allow_relay: bool,
    max_hops: int,
    descriptor_compatibility: Callable[[PromptDescriptor], float] | None = None,
    compatibility_threshold: float = 0.0,
    minimum_packet_age_rounds: int = 0,
) -> ReceiverGuidedExchangeResult:
    """Run descriptor-first pull without serializing receiver context or losses."""

    receiver_context.require_training_decision("Receiver-guided prompt request")
    if request_top_k <= 0:
        raise ValueError("request_top_k must be positive")
    manifest, payloads = build_sender_manifest(
        sender_cache,
        receiver_cache.owner_id,
        current_round,
        allow_relay=allow_relay,
        max_hops=max_hops,
        minimum_packet_age_rounds=minimum_packet_age_rounds,
    )
    empty_request = PromptRequest(
        receiver_id=receiver_cache.owner_id,
        sender_id=sender_cache.owner_id,
        round_id=current_round,
        entries=(),
    )
    if manifest.total_bytes + empty_request.byte_size > byte_budget:
        raise ValueError(
            "Contact byte budget is smaller than the full receiver-guided "
            "manifest plus an empty request"
        )

    known_versions = receiver_cache.lineage_versions()
    scored = []
    prefilter_rejected_count = 0
    for descriptor in manifest.descriptors:
        if descriptor.source_agent_id == receiver_cache.owner_id:
            continue
        known_version = known_versions.get(descriptor.lineage_key)
        if known_version is not None and known_version >= descriptor.version:
            continue
        view = descriptor.cache_view()
        score = receiver_cache.retrieval_score(
            view, receiver_context, current_round  # type: ignore[arg-type]
        )
        compatibility = (
            float(descriptor_compatibility(descriptor))
            if descriptor_compatibility is not None
            else None
        )
        if compatibility is not None:
            if not np.isfinite(compatibility):
                raise ValueError("Descriptor compatibility score must be finite")
            if compatibility < compatibility_threshold:
                prefilter_rejected_count += 1
                continue
        scored.append((descriptor, score, compatibility))
    scored.sort(
        key=lambda item: (
            -(item[2] if item[2] is not None else item[1].total),
            -item[1].total,
            item[0].packet_id,
        )
    )

    preview_cache = receiver_cache.snapshot()
    planned: list[
        tuple[PromptDescriptor, ScoreBreakdown, float | None, bool, AdmissionDecision]
    ] = []
    skipped_byte_budget_count = 0
    skipped_byte_budget_prompt_bytes = 0
    for rank, (descriptor, score, compatibility) in enumerate(scored, start=1):
        trial_cache = preview_cache.snapshot()
        preview = trial_cache.admit(
            descriptor.cache_view(),  # type: ignore[arg-type]
            receiver_context,
            current_round,
        )
        use_now = rank <= request_top_k
        cache_for_relay = preview.admitted
        if not use_now and not cache_for_relay:
            continue
        tentative = planned + [
            (descriptor, score, compatibility, use_now, preview)
        ]
        tentative_request = PromptRequest(
            receiver_id=receiver_cache.owner_id,
            sender_id=sender_cache.owner_id,
            round_id=current_round,
            entries=tuple(
                PromptRequestEntry(item.packet_id, use, decision.admitted)
                for item, _, _, use, decision in tentative
            ),
        )
        prompt_bytes = sum(
            item.prompt_payload_bytes for item, _, _, _, _ in tentative
        )
        if manifest.total_bytes + tentative_request.byte_size + prompt_bytes > byte_budget:
            skipped_byte_budget_count += 1
            skipped_byte_budget_prompt_bytes += descriptor.prompt_payload_bytes
            continue
        planned = tentative
        if cache_for_relay:
            preview_cache = trial_cache

    request = PromptRequest(
        receiver_id=receiver_cache.owner_id,
        sender_id=sender_cache.owner_id,
        round_id=current_round,
        entries=tuple(
            PromptRequestEntry(item.packet_id, use, preview.admitted)
            for item, _, _, use, preview in planned
        ),
    )
    transmissions: list[ReceiverGuidedTransmission] = []
    preview_actual_match = True
    for descriptor, score, compatibility, use_now, preview in planned:
        packet = payloads[descriptor.packet_id]
        actual: AdmissionDecision | None = None
        if preview.admitted:
            actual = receiver_cache.admit(packet, receiver_context, current_round)
            matched = (
                actual.admitted == preview.admitted
                and actual.reason == preview.reason
                and actual.evicted_packet_ids == preview.evicted_packet_ids
            )
            preview_actual_match = preview_actual_match and matched
            if not matched:
                raise RuntimeError(
                    "Receiver-guided preview and actual cache admission diverged"
                )
        transmissions.append(
            ReceiverGuidedTransmission(
                packet=packet,
                descriptor=descriptor,
                private_score=score,
                use_now_requested=use_now,
                cache_for_relay=preview.admitted,
                preview_admission=preview,
                actual_admission=actual,
                compatibility_score=compatibility,
            )
        )

    prompt_payload_bytes = sum(
        item.packet.prompt.nbytes for item in transmissions
    )
    total_bytes = manifest.total_bytes + request.byte_size + prompt_payload_bytes
    return ReceiverGuidedExchangeResult(
        sender_id=sender_cache.owner_id,
        receiver_id=receiver_cache.owner_id,
        manifest_metadata_bytes=manifest.metadata_bytes,
        manifest_key_bytes=manifest.key_payload_bytes,
        manifest_update_signature_bytes=manifest.update_signature_payload_bytes,
        request_bytes=request.byte_size,
        prompt_payload_bytes=prompt_payload_bytes,
        total_bytes=total_bytes,
        descriptor_count=len(manifest.descriptors),
        eligible_candidate_count=len(scored),
        requested_count=len(transmissions),
        use_now_requested_count=sum(item.use_now_requested for item in transmissions),
        cache_for_relay_count=sum(item.cache_for_relay for item in transmissions),
        admitted_count=sum(
            bool(item.actual_admission and item.actual_admission.admitted)
            for item in transmissions
        ),
        skipped_hop_limit_count=manifest.skipped_hop_limit_count,
        skipped_byte_budget_count=skipped_byte_budget_count,
        skipped_byte_budget_prompt_bytes=skipped_byte_budget_prompt_bytes,
        skipped_min_age_count=manifest.skipped_min_age_count,
        skipped_min_age_bytes=manifest.skipped_min_age_bytes,
        minimum_packet_age_rounds=minimum_packet_age_rounds,
        preview_actual_match=preview_actual_match,
        request=request,
        transmissions=tuple(transmissions),
        prefilter_rejected_count=prefilter_rejected_count,
    )
