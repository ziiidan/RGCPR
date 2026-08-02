from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .baseline_adapters import (
    BASELINE_MODES,
    BaselineFusionDecision,
    build_baseline_fusion_decision,
    build_single_source_decision,
    canonical_baseline_mode,
    compress_update_signature,
    is_legacy_baseline_mode,
    is_native_baseline_mode,
)
from .bundle_repair import (
    BundleRepairDecision,
    BundleRepairEvaluation,
    bundle_passes_acceptance,
    repair_bundle,
)
from .cache import RetrievalContext, RetrievalResult
from .config import RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES, SemanticPromptConfig
from .learner import RetrievalUse
from .packet import PromptPacket
from .reproducibility import (
    CLASSIFIER_SEED_POLICY,
    DATALOADER_SEED_POLICY,
    PROMPT_SEED_POLICY,
    classifier_seed,
    hash_named_tensors,
)
from .receiver_guided import PromptDescriptor
from .vnext import (
    BundleVetoDecision,
    PERSISTENT_WEIGHT_PROFILES,
    PersistentCandidateWeight,
    bundle_veto_decision,
    classifier_anchor_penalty,
    compatibility_score,
    convex_remote_weights,
    persistent_soft_weights,
    risk_adjusted_utility,
)


@dataclass(frozen=True)
class CandidateCalibrationAudit:
    packet_id: str
    relevant: bool
    local_loss: float
    candidate_loss: float
    counterfactual_gain: float
    harmful: bool
    method_used_for_training: bool
    method_training_weight: float
    individual_gate_passed: bool | None
    retrieval_score: float
    gate_raw_weight: float
    compatibility_score: float | None = None
    old_task_risk: float | None = None
    risk_adjusted_utility: float | None = None
    soft_risk_quality: float | None = None
    soft_hard_rejected: bool | None = None
    persistent_base_weight: float | None = None
    persistent_final_remote_weight: float | None = None
    candidate_source: str | None = None
    candidate_age: int | None = None
    candidate_hops: int | None = None
    freshness_weight: float | None = None
    persistent_profile: str | None = None
    persistent_selected: bool | None = None
    persistent_rejection_reason: str | None = None
    risk_efficiency_score: float | None = None
    weighted_risk_contribution: float | None = None
    persistent_local_weight: float | None = None
    persistent_remote_mass: float | None = None
    persistent_risk_budget: float | None = None


@dataclass(frozen=True)
class BundleCalibrationAudit:
    local_loss: float
    initial_bundle_loss: float
    initial_bundle_gain: float
    initial_used_candidate_count: int
    final_bundle_loss: float
    final_bundle_gain: float
    final_used_candidate_count: int
    nonempty: bool
    harmful: bool
    fallback_applied: bool
    fallback_reason: str
    final_packet_ids: tuple[str, ...]
    initial_old_task_risk: float | None = None
    initial_risk_adjusted_utility: float | None = None
    final_old_task_risk: float | None = None
    final_risk_adjusted_utility: float | None = None
    persistent_profile: str | None = None
    persistent_local_weight: float | None = None
    persistent_remote_mass: float | None = None
    persistent_risk_budget: float | None = None
    persistent_weighted_risk: float | None = None
    persistent_selected_count: int | None = None
    persistent_rejected_count: int | None = None


@dataclass(frozen=True)
class CalibrationAuditResult:
    candidates: tuple[CandidateCalibrationAudit, ...]
    bundle: BundleCalibrationAudit
    calibration_examples: int
    wall_time_sec: float
    data_role: str
    historical_calibration_examples: int = 0


def fedprox_prompt_penalty(
    local_prompt: torch.Tensor,
    aggregate_anchor: torch.Tensor,
    mu: float,
) -> torch.Tensor:
    """Fixed-coefficient proximal pull toward the detached contact aggregate."""

    if mu < 0.0:
        raise ValueError("FedProx coefficient must be non-negative")
    if local_prompt.shape != aggregate_anchor.shape:
        raise ValueError("FedProx local prompt and aggregate anchor must match")
    return 0.5 * float(mu) * torch.mean((local_prompt - aggregate_anchor.detach()) ** 2)


def fedprox_contact_anchor(
    local_prompt: torch.Tensor,
    weighted_remote_prompts: Sequence[torch.Tensor],
    local_weight: float,
) -> torch.Tensor:
    """Build the detached sample-weighted prompt available at contact time."""

    if not np.isfinite(local_weight) or local_weight < 0.0:
        raise ValueError("FedProx local contact weight must be finite and non-negative")
    anchor = local_prompt.detach() * float(local_weight)
    for remote_prompt in weighted_remote_prompts:
        if remote_prompt.shape != local_prompt.shape:
            raise ValueError("FedProx local and remote prompt shapes must match")
        anchor = anchor + remote_prompt.detach()
    return anchor.detach()


class TorchvisionPromptLearner:
    """Agent-private prompts/classifier over a shared frozen promptable backbone."""

    mechanism_proxy = False

    def __init__(
        self,
        agent_id: int,
        config: SemanticPromptConfig,
        backbone: nn.Module,
        train_datasets: Sequence[Any],
        query_datasets: Sequence[Any],
        eval_datasets: Sequence[Any],
        task_classes: Sequence[Sequence[int]],
        gate_calibration_datasets: Sequence[Any] | None = None,
        audit_validation_datasets: Sequence[Any] | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.config = config
        self.backbone = backbone
        self.device = torch.device(config.device)
        self.train_datasets = tuple(train_datasets)
        self.query_datasets = tuple(query_datasets)
        self.eval_datasets = tuple(eval_datasets)
        self.gate_calibration_datasets = (
            tuple(gate_calibration_datasets)
            if gate_calibration_datasets is not None
            else None
        )
        self.audit_validation_datasets = (
            tuple(audit_validation_datasets)
            if audit_validation_datasets is not None
            else None
        )
        self.task_classes = tuple(
            tuple(int(v) for v in values) for values in task_classes
        )
        self._task_order = tuple(
            (agent_id + offset) % config.num_tasks for offset in range(config.num_tasks)
        )
        self.prompt_seed = config.seed * 10_007 + agent_id
        generator = torch.Generator().manual_seed(self.prompt_seed)
        self.prompts = nn.ParameterList()
        prompt_shape = (
            len(config.prompt_layers),
            config.prompt_tokens_per_layer,
            config.vit_hidden_dim,
        )
        for _ in range(config.num_tasks):
            value = torch.randn(prompt_shape, generator=generator) * 0.02
            self.prompts.append(nn.Parameter(value.to(self.device)))
        self.classifier_seed = classifier_seed(config.seed, agent_id)
        with torch.random.fork_rng(devices=[], enabled=True):
            torch.manual_seed(self.classifier_seed)
            classifier = nn.Linear(config.vit_hidden_dim, config.num_classes)
        self.classifier = classifier.to(self.device)
        self.backbone.to(self.device)
        self.backbone.eval()
        self.classifier_seed_policy = CLASSIFIER_SEED_POLICY
        self.prompt_seed_policy = PROMPT_SEED_POLICY
        self.dataloader_seed_policy = DATALOADER_SEED_POLICY
        prompt_state = [
            (f"prompts.{name}", parameter)
            for name, parameter in self.prompts.named_parameters()
        ]
        classifier_state = [
            (f"classifier.{name}", parameter)
            for name, parameter in self.classifier.named_parameters()
        ]
        self.initial_prompt_state_sha256 = hash_named_tensors(prompt_state)
        self.initial_classifier_state_sha256 = hash_named_tensors(classifier_state)
        self.initial_state_sha256 = hash_named_tensors(prompt_state + classifier_state)
        self._versions = [0 for _ in range(config.num_tasks)]
        self._last_emitted_task: int | None = None
        # Routing keys are fixed from each agent's train-only deterministic view.
        # Eager materialization keeps offline evaluation read-only.
        self._query_keys: dict[int, np.ndarray] = {
            task_id: self._dataset_key(dataset)
            for task_id, dataset in enumerate(self.query_datasets)
        }
        self._active_remote_blocks: tuple[torch.Tensor, ...] = ()
        self._active_remote_weights: dict[str, float] = {}
        self._active_fusion_kind = "additive_blocks"
        self._active_local_weight = 1.0
        self._active_selection_scores: dict[str, float] = {}
        self._active_selection_rule = "deterministic_semantic_weighting"
        self._active_proximal_reference: torch.Tensor | None = None
        self._active_compatibility_scores: dict[str, float] = {}
        self._active_soft_qualities: dict[str, float] = {}
        self._active_hard_rejected: dict[str, bool] = {}
        self._active_base_weights: dict[str, float] = {}
        self._active_freshness_weights: dict[str, float] = {}
        self._active_candidate_sources: dict[str, str] = {}
        self._active_candidate_ages: dict[str, int] = {}
        self._active_candidate_hops: dict[str, int] = {}
        self._active_candidate_selected: dict[str, bool] = {}
        self._active_rejection_reasons: dict[str, str] = {}
        self._active_risk_efficiency_scores: dict[str, float] = {}
        self._active_weighted_risk_contributions: dict[str, float] = {}
        self._active_cumulative_weighted_risk = 0.0
        self._active_risk_budget: float | None = None
        self._active_adaptive_quality = 0.0
        self._active_remote_mass = 0.0
        self._latest_update_signatures = [
            np.zeros(config.dcfcl_update_signature_dim, dtype=np.float32)
            for _ in range(config.num_tasks)
        ]
        self.last_train_wall_time_sec = 0.0
        self.last_eval_wall_time_sec = 0.0
        self.last_train_examples = 0
        self.last_corrupted_train_examples = 0
        self.corrupted_train_examples = 0
        self.last_train_proximal_penalty = 0.0
        self.last_classifier_anchor_penalty = 0.0
        self.last_classifier_anchored_row_count = 0
        self.last_utility_gate_wall_time_sec = 0.0
        self.last_utility_gate_examples = 0
        self.last_vnext_old_task_risk = 0.0
        self.last_vnext_risk_adjusted_utility = 0.0
        self._seen_task_ids: set[int] = set()
        self._last_training_task_id: int | None = None
        self._classifier_anchor_weight: torch.Tensor | None = None
        self._classifier_anchor_bias: torch.Tensor | None = None
        self._classifier_anchor_rows: tuple[int, ...] = ()
        self.last_evaluation_gate_wall_time_sec = 0.0
        self.last_evaluation_gate_examples = 0
        self.last_baseline_writeback_applied = False
        self.last_baseline_writeback_task_id: int | None = None
        self.last_baseline_writeback_packet_count = 0
        self.baseline_persistent_writeback_count = 0
        self.last_pick_a_back_profile_examples = 0
        self.last_pick_a_back_profile_wall_time_sec = 0.0
        self._pending_baseline_writeback: (
            tuple[int, BaselineFusionDecision, tuple[torch.Tensor, ...]] | None
        ) = None
        self.last_vnext_persistent_writeback_applied = False
        self.last_vnext_persistent_writeback_task_id: int | None = None
        self.last_vnext_persistent_writeback_packet_count = 0
        self.last_vnext_persistent_writeback_aggregate_l2_delta = 0.0
        self.vnext_persistent_writeback_count = 0
        self._pending_vnext_persistent_writeback: (
            tuple[int, torch.Tensor, int] | None
        ) = None

    @property
    def task_order(self) -> tuple[int, ...]:
        return self._task_order

    def task_at_round(self, round_id: int) -> int:
        position = (
            round_id // self.config.task_duration_rounds
        ) % self.config.num_tasks
        return self._task_order[position]

    def _loader(
        self,
        dataset: Any,
        *,
        shuffle: bool,
        seed: int,
    ) -> DataLoader:
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
            generator=(
                generator
                if shuffle or self.config.receiver_guided_protocol_enabled
                else None
            ),
        )

    def _dataset_key(self, dataset: Any) -> np.ndarray:
        loader = self._loader(
            dataset,
            shuffle=False,
            seed=self.config.seed,
        )
        values: list[torch.Tensor] = []
        self.backbone.eval()
        with torch.no_grad():
            for batch_index, (images, _) in enumerate(loader):
                if batch_index >= self.config.query_key_batches:
                    break
                features = self.backbone.forward_unprompted(images.to(self.device))
                values.append(features.detach().float().cpu())
        if not values:
            raise ValueError(f"Agent {self.agent_id} has no query samples")
        key = torch.cat(values, dim=0).mean(dim=0)
        key = key / key.norm().clamp_min(1e-12)
        return key.numpy().astype(np.float32, copy=True)

    def _query_key(self, task_id: int) -> np.ndarray:
        cached = self._query_keys.get(task_id)
        if cached is None:
            cached = self._dataset_key(self.query_datasets[task_id])
            self._query_keys[task_id] = cached
        return cached.copy()

    def context_for_task(
        self, task_id: int, origin: str = "local_training_context"
    ) -> RetrievalContext:
        return RetrievalContext(
            task_id=task_id,
            class_support=self.task_classes[task_id],
            query_key=self._query_key(task_id),
            origin=origin,
        )

    def current_training_context(self, round_id: int) -> RetrievalContext:
        return self.context_for_task(self.task_at_round(round_id))

    def _decode_remote(self, packet: PromptPacket) -> torch.Tensor:
        expected = (
            len(self.config.prompt_layers),
            self.config.prompt_tokens_per_layer,
            self.config.vit_hidden_dim,
        )
        restored = packet.restore_prompt()
        if tuple(restored.shape) != expected:
            raise ValueError(
                f"Remote prompt shape {restored.shape} does not match {expected}"
            )
        tensor = torch.from_numpy(restored.copy()).to(self.device)
        tensor.requires_grad_(False)
        return tensor.detach()

    @property
    def is_vnext(self) -> bool:
        return self.config.vnext_policy is not None

    def vnext_compatibility_score(
        self, task_id: int, packet_or_descriptor: PromptPacket | PromptDescriptor
    ) -> float:
        policy = self.config.vnext_policy
        if policy is None:
            raise ValueError(f"Mode {self.config.mode} has no vNext policy")
        return compatibility_score(
            receiver_task_id=task_id,
            receiver_class_support=self.task_classes[task_id],
            receiver_key=self._query_keys[task_id],
            receiver_update_signature=self._latest_update_signatures[task_id],
            packet_task_id=packet_or_descriptor.task_id,
            packet_class_support=packet_or_descriptor.class_support,
            packet_key=packet_or_descriptor.key,
            packet_update_signature=packet_or_descriptor.update_signature,
            class_weight=self.config.vnext_class_compatibility_weight,
            semantic_weight=self.config.vnext_semantic_alignment_weight,
            update_weight=self.config.vnext_update_coherence_weight,
        )

    def vnext_descriptor_scorer(self, round_id: int):
        task_id = self.task_at_round(round_id)

        def score(descriptor: PromptDescriptor) -> float:
            return self.vnext_compatibility_score(task_id, descriptor)

        return score

    def _vnext_native_weights(
        self, results: Sequence[RetrievalResult], task_id: int
    ) -> tuple[float, dict[str, float], dict[str, float]]:
        policy = self.config.vnext_policy
        if policy is None:
            raise ValueError(f"Mode {self.config.mode} has no vNext policy")
        scores = {
            result.packet.packet_id: self.vnext_compatibility_score(
                task_id, result.packet
            )
            for result in results
            if result.packet.source_agent_id != self.agent_id
        }
        ranked = sorted(scores, key=lambda packet_id: (-scores[packet_id], packet_id))
        selected = [
            packet_id
            for packet_id in ranked[: self.config.vnext_request_top_k]
            if (
                not policy.compatibility_prefilter
                or scores[packet_id] >= self.config.vnext_compatibility_threshold
            )
        ]
        utilities = {packet_id: max(scores[packet_id], 1e-12) for packet_id in selected}
        local_weight, weights = convex_remote_weights(
            utilities,
            scores,
            local_alpha=self.config.vnext_convex_local_alpha,
        )
        if policy.fusion == "additive_blocks":
            total = sum(max(scores[packet_id], 0.0) for packet_id in selected)
            weights = {
                packet_id: (max(scores[packet_id], 0.0) / total if total > 0.0 else 0.0)
                for packet_id in selected
            }
            local_weight = 1.0
        return local_weight, weights, scores

    def _weighted_remote_blocks(
        self, results: Sequence[RetrievalResult]
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, float]]:
        candidates = [
            (result, max(0.0, float(result.score.query_alignment)))
            for result in results
            if result.packet.source_agent_id != self.agent_id
        ]
        normalizer = sum(weight for _, weight in candidates)
        if normalizer <= 0.0:
            return (), {result.packet.packet_id: 0.0 for result, _ in candidates}
        weights = {
            result.packet.packet_id: weight / normalizer
            for result, weight in candidates
        }
        blocks = tuple(
            (
                self._decode_remote(result.packet) * weights[result.packet.packet_id]
            ).detach()
            for result, weight in candidates
            if weight > 0.0
        )
        return blocks, weights

    def _baseline_fusion(
        self,
        results: Sequence[RetrievalResult],
        task_id: int,
    ) -> tuple[
        BaselineFusionDecision,
        tuple[torch.Tensor, ...],
        tuple[str, ...],
    ]:
        if self.config.mode not in BASELINE_MODES:
            raise ValueError(f"Mode {self.config.mode} has no adapted-baseline fusion")
        decision = self.baseline_decision_for_packets(
            tuple(result.packet for result in results), task_id
        )
        blocks, packet_ids = self._remote_blocks_from_weights(
            results, decision.remote_weight_map
        )
        return decision, blocks, packet_ids

    def baseline_decision_for_packets(
        self,
        packets: Sequence[PromptPacket],
        task_id: int,
        *,
        mode_override: str | None = None,
    ) -> BaselineFusionDecision:
        """Score/fuse public packets using train-only method state."""

        decision_mode = mode_override or self.config.mode
        if decision_mode not in BASELINE_MODES:
            raise ValueError(f"Mode {decision_mode} has no adapted-baseline decision")
        canonical_mode = canonical_baseline_mode(decision_mode)
        if canonical_mode == "pick_a_back_prompt":
            return self._pick_a_back_decision(packets, task_id)
        return build_baseline_fusion_decision(
            canonical_mode,
            local_example_count=max(1, len(self.train_datasets[task_id])),
            local_prompt=(
                self.prompts[task_id].detach().float().cpu().numpy().reshape(-1)
            ),
            local_update_signature=self._latest_update_signatures[task_id],
            task_id=task_id,
            class_support=self.task_classes[task_id],
            packets=packets,
            dcfcl_model_similarity_weight=(self.config.dcfcl_model_similarity_weight),
            dcfcl_affinity_threshold=self.config.dcfcl_affinity_threshold,
        )

    def _prompt_decision_pattern(
        self,
        task_id: int,
        prompt: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Build a label-free ModelDiff-style decision relation on query data."""

        loader = self._loader(
            self.query_datasets[task_id],
            shuffle=False,
            seed=self.config.seed * 1_000_003 + self.agent_id * 1009 + task_id,
        )
        probabilities: list[torch.Tensor] = []
        classifier_training = self.classifier.training
        self.classifier.eval()
        self.backbone.eval()
        with torch.no_grad():
            for batch_index, (images, _) in enumerate(loader):
                if batch_index >= self.config.query_key_batches:
                    break
                logits = self.classifier(
                    self._features(
                        images.to(self.device, non_blocking=True),
                        prompt,
                        (),
                        fusion_kind="additive_blocks",
                        local_weight=1.0,
                    )
                )
                probabilities.append(torch.softmax(logits, dim=1).detach().cpu())
        self.classifier.train(classifier_training)
        if not probabilities:
            raise ValueError(f"Agent {self.agent_id} has no Pick-a-back profiling data")
        values = torch.cat(probabilities, dim=0)
        if values.shape[0] < 2:
            return values.reshape(-1), int(values.shape[0])
        relation = torch.cdist(values, values, p=1)
        indices = torch.triu_indices(relation.shape[0], relation.shape[1], offset=1)
        return relation[indices[0], indices[1]], int(values.shape[0])

    def _pick_a_back_decision(
        self,
        packets: Sequence[PromptPacket],
        task_id: int,
    ) -> BaselineFusionDecision:
        started = time.perf_counter()
        local_pattern, example_count = self._prompt_decision_pattern(
            task_id, self.prompts[task_id]
        )
        scores: dict[str, float] = {}
        for packet in packets:
            remote_pattern, remote_example_count = self._prompt_decision_pattern(
                task_id, self._decode_remote(packet)
            )
            if remote_example_count != example_count:
                raise RuntimeError(
                    "Pick-a-back profiling batches changed within a decision"
                )
            scores[packet.packet_id] = -float(
                torch.mean(torch.abs(local_pattern - remote_pattern)).item()
            )
        self.last_pick_a_back_profile_examples = example_count
        self.last_pick_a_back_profile_wall_time_sec = time.perf_counter() - started
        return build_single_source_decision(
            "pick_a_back_prompt",
            packets,
            scores,
            selection_rule=(
                "minimum_label_free_pairwise_decision_pattern_distance_then_"
                "single_direct_prompt_initialization"
            ),
        )

    def apply_centralized_prompt(
        self,
        task_id: int,
        prompt: np.ndarray,
    ) -> None:
        """Replace one task prompt with a server aggregate; classifier stays private."""

        target = self.prompts[task_id]
        value = torch.as_tensor(prompt, dtype=target.dtype, device=target.device)
        if tuple(value.shape) != tuple(target.shape):
            raise ValueError(
                f"Central prompt shape {tuple(value.shape)} does not match "
                f"{tuple(target.shape)}"
            )
        with torch.no_grad():
            target.copy_(value)

    def prompt_snapshot(self, task_id: int) -> np.ndarray:
        return self.prompts[task_id].detach().float().cpu().numpy().copy()

    def use_baseline_retrieved(
        self, results: Sequence[RetrievalResult], round_id: int
    ) -> tuple[RetrievalUse, ...]:
        task_id = self.task_at_round(round_id)
        decision, blocks, _ = self._baseline_fusion(results, task_id)
        self._active_remote_blocks = blocks
        self._active_remote_weights = decision.remote_weight_map
        self._active_fusion_kind = decision.fusion_kind
        self._active_local_weight = decision.local_weight
        self._active_selection_scores = decision.selection_score_map
        self._active_selection_rule = decision.selection_rule
        self._active_proximal_reference = None
        self._pending_baseline_writeback = None
        if (
            is_legacy_baseline_mode(self.config.mode)
            and canonical_baseline_mode(self.config.mode) == "fedprox_prompt"
        ):
            self._active_proximal_reference = fedprox_contact_anchor(
                self.prompts[task_id], blocks, decision.local_weight
            ).clone()
        if is_native_baseline_mode(self.config.mode):
            self._pending_baseline_writeback = (task_id, decision, blocks)
        return tuple(
            RetrievalUse(
                packet_id=result.packet.packet_id,
                relevant=(
                    result.packet.task_id == task_id
                    or bool(
                        set(result.packet.class_support)
                        & set(self.task_classes[task_id])
                    )
                ),
                used=decision.remote_weight_map.get(result.packet.packet_id, 0.0) > 0.0,
                proxy_gain=0.0,
            )
            for result in results
        )

    def commit_native_baseline_writeback(self) -> bool:
        """Persist the fixed native baseline aggregate before local optimization."""

        pending = self._pending_baseline_writeback
        self.last_baseline_writeback_applied = False
        self.last_baseline_writeback_task_id = None
        self.last_baseline_writeback_packet_count = 0
        if pending is None:
            return False
        if not is_native_baseline_mode(self.config.mode):
            raise RuntimeError("legacy baseline cannot commit native writeback")
        task_id, decision, blocks = pending
        local_prompt = self.prompts[task_id]
        aggregate = local_prompt.detach() * float(decision.local_weight)
        for block in blocks:
            aggregate = aggregate + block.detach()
        with torch.no_grad():
            local_prompt.copy_(aggregate)
        self._active_remote_blocks = ()
        self._active_fusion_kind = "additive_blocks"
        self._active_local_weight = 1.0
        self._active_proximal_reference = None
        if canonical_baseline_mode(self.config.mode) == "fedprox_prompt":
            self._active_proximal_reference = local_prompt.detach().clone()
        self._pending_baseline_writeback = None
        self.last_baseline_writeback_applied = True
        self.last_baseline_writeback_task_id = task_id
        self.last_baseline_writeback_packet_count = len(decision.accepted_packet_ids)
        self.baseline_persistent_writeback_count += 1
        return True

    def prepare_vnext_persistent_writeback(self, task_id: int) -> bool:
        """Snapshot the method-selected convex aggregate before read-only audit."""

        self._pending_vnext_persistent_writeback = None
        if self.config.mode not in RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES:
            return False
        positive_weights = {
            packet_id: float(weight)
            for packet_id, weight in self._active_remote_weights.items()
            if weight > 0.0
        }
        if not self._active_remote_blocks or not positive_weights:
            return False
        total_weight = self._active_local_weight + sum(positive_weights.values())
        if not np.isclose(total_weight, 1.0, atol=1e-6, rtol=0.0):
            raise RuntimeError(
                "vNext persistent convex weights must sum to exactly one"
            )
        local_prompt = self.prompts[task_id]
        aggregate = local_prompt.detach() * float(self._active_local_weight)
        for block in self._active_remote_blocks:
            if block.shape != local_prompt.shape:
                raise RuntimeError(
                    "vNext persistent local and remote prompt shapes must match"
                )
            aggregate = aggregate + block.detach()
        self._pending_vnext_persistent_writeback = (
            task_id,
            aggregate.detach().clone(),
            len(positive_weights),
        )
        return True

    def apply_causal_no_guard_proposal(
        self,
        results: Sequence[RetrievalResult],
        task_id: int,
        proposal: BundleRepairEvaluation,
    ) -> None:
        """Replace the guarded result with its identical pre-Guard proposal."""

        decision = BundleRepairDecision(
            strategy="causal_no_guard_replay",
            threshold=0.0,
            proposal=proposal,
            applied=proposal,
            removed_candidate_ids=(),
            chosen_scale=1.0,
            repair_depth=0,
            additional_gate_evaluation_count=0,
            passed=True,
            repaired=False,
            local_only_fallback=False,
            reason="causal_no_guard_original_proposal",
        )
        self._apply_repair_decision_state(
            results,
            decision,
            selection_rule="causal_no_guard_native_lru_sample_count_proposal",
        )
        self.prepare_vnext_persistent_writeback(task_id)

    def _corrupt_training_labels(
        self,
        labels: torch.Tensor,
        round_id: int,
        batch_index: int,
        task_id: int,
    ) -> torch.Tensor:
        if (
            self.config.stress_scenario != "unreliable_peer"
            or self.agent_id not in self.config.stress_source_agents
            or not (
                self.config.unreliable_start_round
                <= round_id
                <= self.config.unreliable_end_round
            )
            or self.config.unreliable_corruption_kind == "none"
            or self.config.unreliable_label_noise_rate <= 0.0
        ):
            return labels
        seed = (
            self.config.seed * 1_000_003
            + self.agent_id * 10_007
            + round_id * 1009
            + batch_index
            + 97_003
        )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        draws = torch.rand(labels.shape, generator=generator)
        mask = draws < self.config.unreliable_label_noise_rate
        if not bool(mask.any()):
            return labels
        task_classes = tuple(int(value) for value in self.task_classes[task_id])
        if len(task_classes) < 2:
            return labels
        class_tensor = torch.tensor(task_classes, dtype=torch.long)
        positions = torch.randint(
            1,
            len(task_classes),
            labels.shape,
            generator=generator,
            dtype=torch.long,
        )
        corrupted = labels.detach().cpu().clone()
        class_to_position = {
            class_id: position for position, class_id in enumerate(task_classes)
        }
        original_positions = torch.tensor(
            [class_to_position[int(value)] for value in corrupted],
            dtype=torch.long,
        )
        replacement_positions = (
            original_positions + positions
        ) % len(task_classes)
        corrupted[mask] = class_tensor[replacement_positions[mask]]
        count = int(mask.sum().item())
        self.last_corrupted_train_examples += count
        self.corrupted_train_examples += count
        return corrupted.to(labels.device)

    def apply_vnext_bundle_veto(
        self, gate_result: CalibrationAuditResult
    ) -> BundleVetoDecision:
        """Apply a gate-only veto before prepare/commit and local optimization."""

        policy = self.config.vnext_policy
        threshold = policy.bundle_veto_threshold if policy is not None else None
        bundle = gate_result.bundle
        decision = bundle_veto_decision(
            threshold=threshold,
            utility=bundle.final_risk_adjusted_utility,
            proposal_candidate_count=bundle.final_used_candidate_count,
            proposal_remote_mass=sum(self._active_remote_weights.values()),
        )
        if decision.rejected:
            self.clear_active_remote_state()
        return decision

    def _repair_gate_evaluator(
        self,
        results: Sequence[RetrievalResult],
        task_id: int,
        current_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        historical_batches: Mapping[int, Sequence[tuple[torch.Tensor, torch.Tensor]]],
        current_local_loss: float,
        old_local_losses: Mapping[int, float],
    ):
        decoded = {
            result.packet.packet_id: self._decode_remote(result.packet)
            for result in results
            if result.packet.source_agent_id != self.agent_id
        }

        def evaluate(
            remote_weights: Mapping[str, float], local_weight: float
        ) -> BundleRepairEvaluation:
            blocks, packet_ids = self._remote_blocks_from_weights(
                results, remote_weights, decoded
            )
            if not packet_ids:
                return BundleRepairEvaluation((), 1.0, 0.0, 0.0, 0.0)
            current_loss = self._mean_ce_loss(
                task_id,
                current_batches,
                blocks,
                fusion_kind="convex_prompt",
                local_weight=local_weight,
            )
            gain = current_local_loss - current_loss
            old_increases = [
                self._mean_ce_loss(
                    old_task_id,
                    batches,
                    blocks,
                    fusion_kind="convex_prompt",
                    local_weight=local_weight,
                )
                - old_local_losses[old_task_id]
                for old_task_id, batches in historical_batches.items()
            ]
            utility, old_risk = risk_adjusted_utility(
                gain,
                old_increases,
                retention_lambda=self.config.vnext_retention_lambda,
                reduction=self.config.vnext_retention_reduction,
            )
            return BundleRepairEvaluation(
                tuple(
                    (packet_id, float(remote_weights[packet_id]))
                    for packet_id in packet_ids
                ),
                float(local_weight),
                float(gain),
                float(old_risk),
                float(utility),
            )

        return evaluate

    def _apply_repair_decision_state(
        self,
        results: Sequence[RetrievalResult],
        decision: BundleRepairDecision,
        *,
        selection_rule: str,
    ) -> None:
        if decision.applied is None:
            self.clear_active_remote_state()
            return
        weights = decision.applied.remote_weight_map
        blocks, _ = self._remote_blocks_from_weights(results, weights)
        self._active_remote_blocks = blocks
        self._active_remote_weights = weights
        self._active_fusion_kind = "convex_prompt"
        self._active_local_weight = decision.applied.local_weight
        self._active_candidate_selected = {
            result.packet.packet_id: result.packet.packet_id in weights
            for result in results
        }
        self._active_rejection_reasons = {
            packet_id: "bundle_repair_pruned"
            for packet_id in decision.removed_candidate_ids
        }
        self._active_remote_mass = decision.applied.remote_mass
        self._active_selection_rule = selection_rule
        self._active_proximal_reference = None

    def apply_vnext_bundle_repair(
        self,
        results: Sequence[RetrievalResult],
        task_id: int,
        gate_result: CalibrationAuditResult,
    ) -> tuple[CalibrationAuditResult, BundleRepairDecision]:
        """Repair an existing S6 proposal using gate-calibration only."""

        policy = self.config.vnext_policy
        if policy is None or policy.bundle_repair_strategy is None:
            raise ValueError(f"Mode {self.config.mode} has no bundle repair")
        started = time.perf_counter()
        proposal = BundleRepairEvaluation(
            tuple(
                (packet_id, float(weight))
                for packet_id, weight in self._active_remote_weights.items()
                if weight > 0.0
            ),
            float(self._active_local_weight),
            float(gate_result.bundle.final_bundle_gain),
            float(gate_result.bundle.final_old_task_risk or 0.0),
            float(gate_result.bundle.final_risk_adjusted_utility or 0.0),
        )
        risk_efficiency = {
            candidate.packet_id: (
                float(candidate.counterfactual_gain)
                / max(float(candidate.old_task_risk or 0.0), 1e-8)
                if float(candidate.old_task_risk or 0.0) > 0.0
                else (
                    float("inf")
                    if float(candidate.counterfactual_gain) > 0.0
                    else float(candidate.risk_adjusted_utility or 0.0)
                )
            )
            for candidate in gate_result.candidates
        }
        current_local_loss = float(gate_result.bundle.local_loss)
        if proposal.utility >= 0.0:

            def evaluator(
                remote_weights: Mapping[str, float], local_weight: float
            ) -> BundleRepairEvaluation:
                raise AssertionError(
                    "a passing full proposal must not trigger repair evaluation"
                )
        else:
            current_batches = self._calibration_batches(
                task_id, data_role="gate_calibration"
            )
            historical_task_ids = tuple(
                sorted(value for value in self._seen_task_ids if value != task_id)
            )
            historical_batches = {
                old_task_id: self._calibration_batches(
                    old_task_id,
                    data_role="gate_calibration",
                    batch_limit=self.config.vnext_retention_gate_batches,
                )
                for old_task_id in historical_task_ids
            }
            current_local_loss = self._mean_ce_loss(task_id, current_batches, ())
            old_local_losses = {
                old_task_id: self._mean_ce_loss(old_task_id, batches, ())
                for old_task_id, batches in historical_batches.items()
            }
            evaluator = self._repair_gate_evaluator(
                results,
                task_id,
                current_batches,
                historical_batches,
                current_local_loss,
                old_local_losses,
            )
        decision = repair_bundle(
            strategy=policy.bundle_repair_strategy,
            proposal=proposal,
            candidate_risk_efficiency=risk_efficiency,
            evaluator=evaluator,
            acceptance_policy=policy.bundle_acceptance_policy,
            current_gain_floor=self.config.vnext_guard_current_gain_floor,
            old_task_risk_budget=self.config.vnext_guard_old_task_risk_budget,
            gain_risk_credit=self.config.vnext_guard_gain_risk_credit,
        )
        self._apply_repair_decision_state(
            results,
            decision,
            selection_rule=f"s6_bundle_repair_{policy.bundle_repair_strategy}",
        )
        final = decision.applied
        final_ids = final.candidate_ids if final is not None else ()
        updated_candidates = tuple(
            replace(
                candidate,
                method_used_for_training=candidate.packet_id in final_ids,
                method_training_weight=(
                    final.remote_weight_map.get(candidate.packet_id, 0.0)
                    if final is not None
                    else 0.0
                ),
                persistent_final_remote_weight=(
                    final.remote_weight_map.get(candidate.packet_id, 0.0)
                    if final is not None
                    else 0.0
                ),
                persistent_selected=candidate.packet_id in final_ids,
                persistent_rejection_reason=(
                    "bundle_repair_pruned"
                    if candidate.packet_id in decision.removed_candidate_ids
                    else "bundle_repair_local_only"
                    if final is None
                    else candidate.persistent_rejection_reason
                ),
                risk_efficiency_score=risk_efficiency.get(candidate.packet_id),
                persistent_local_weight=(final.local_weight if final else 1.0),
                persistent_remote_mass=(final.remote_mass if final else 0.0),
            )
            for candidate in gate_result.candidates
        )
        bundle = replace(
            gate_result.bundle,
            final_bundle_loss=(
                current_local_loss - final.gain
                if final is not None
                else current_local_loss
            ),
            final_bundle_gain=(final.gain if final is not None else 0.0),
            final_used_candidate_count=len(final_ids),
            nonempty=bool(final_ids),
            harmful=bool(final_ids) and final.gain < 0.0,
            fallback_applied=decision.repaired or decision.local_only_fallback,
            fallback_reason=decision.reason,
            final_packet_ids=final_ids,
            final_old_task_risk=(final.old_task_risk if final else 0.0),
            final_risk_adjusted_utility=(final.utility if final else 0.0),
            persistent_local_weight=(final.local_weight if final else 1.0),
            persistent_remote_mass=(final.remote_mass if final else 0.0),
            persistent_selected_count=len(final_ids),
            persistent_rejected_count=len(gate_result.candidates) - len(final_ids),
        )
        extra_wall_time = time.perf_counter() - started
        updated = replace(
            gate_result,
            candidates=updated_candidates,
            bundle=bundle,
            wall_time_sec=gate_result.wall_time_sec + extra_wall_time,
        )
        self.last_utility_gate_wall_time_sec = updated.wall_time_sec
        self.last_vnext_old_task_risk = float(bundle.final_old_task_risk or 0.0)
        self.last_vnext_risk_adjusted_utility = float(
            bundle.final_risk_adjusted_utility or 0.0
        )
        return updated, decision

    def vnext_lru_bundle_repair_gate(
        self,
        results: Sequence[RetrievalResult],
        task_id: int,
    ) -> tuple[CalibrationAuditResult, BundleRepairDecision]:
        """Build native LRU/sample-count proposal, then privately repair it."""

        policy = self.config.vnext_policy
        if (
            policy is None
            or policy.bundle_repair_strategy is None
            or policy.proposal_source != "native_lru"
        ):
            raise ValueError(f"Mode {self.config.mode} has no native LRU repair")
        started = time.perf_counter()
        packets = tuple(result.packet for result in results)
        proposal_decision = build_baseline_fusion_decision(
            "cached_prompt_lru",
            local_example_count=max(1, len(self.train_datasets[task_id])),
            local_prompt=self.prompts[task_id]
            .detach()
            .float()
            .cpu()
            .numpy()
            .reshape(-1),
            local_update_signature=self._latest_update_signatures[task_id],
            task_id=task_id,
            class_support=self.task_classes[task_id],
            packets=packets,
            dcfcl_model_similarity_weight=self.config.dcfcl_model_similarity_weight,
            dcfcl_affinity_threshold=self.config.dcfcl_affinity_threshold,
        )
        current_batches = self._calibration_batches(
            task_id, data_role="gate_calibration"
        )
        historical_task_ids = tuple(
            sorted(value for value in self._seen_task_ids if value != task_id)
        )
        historical_batches = {
            old_task_id: self._calibration_batches(
                old_task_id,
                data_role="gate_calibration",
                batch_limit=self.config.vnext_retention_gate_batches,
            )
            for old_task_id in historical_task_ids
        }
        current_local_loss = self._mean_ce_loss(task_id, current_batches, ())
        old_local_losses = {
            old_task_id: self._mean_ce_loss(old_task_id, batches, ())
            for old_task_id, batches in historical_batches.items()
        }
        evaluator = self._repair_gate_evaluator(
            results,
            task_id,
            current_batches,
            historical_batches,
            current_local_loss,
            old_local_losses,
        )
        proposal = evaluator(
            proposal_decision.remote_weight_map, proposal_decision.local_weight
        )
        candidate_audits = []
        risk_efficiency = {}
        proposal_mass = proposal.remote_mass
        for result in results:
            packet_id = result.packet.packet_id
            individual = evaluator({packet_id: proposal_mass}, 1.0 - proposal_mass)
            efficiency = (
                individual.gain / max(individual.old_task_risk, 1e-8)
                if individual.old_task_risk > 0.0
                else float("inf")
                if individual.gain > 0.0
                else individual.utility
            )
            risk_efficiency[packet_id] = float(efficiency)
            candidate_audits.append(
                CandidateCalibrationAudit(
                    packet_id=packet_id,
                    relevant=(
                        result.packet.task_id == task_id
                        or bool(
                            set(result.packet.class_support)
                            & set(self.task_classes[task_id])
                        )
                    ),
                    local_loss=current_local_loss,
                    candidate_loss=current_local_loss - individual.gain,
                    counterfactual_gain=individual.gain,
                    harmful=individual.gain < 0.0,
                    method_used_for_training=True,
                    method_training_weight=proposal.remote_weight_map.get(
                        packet_id, 0.0
                    ),
                    individual_gate_passed=bundle_passes_acceptance(
                        individual,
                        policy=policy.bundle_acceptance_policy,
                        threshold=0.0,
                        current_gain_floor=(self.config.vnext_guard_current_gain_floor),
                        old_task_risk_budget=(
                            self.config.vnext_guard_old_task_risk_budget
                        ),
                        gain_risk_credit=self.config.vnext_guard_gain_risk_credit,
                    ),
                    retrieval_score=float(result.score.total),
                    gate_raw_weight=proposal.remote_weight_map.get(packet_id, 0.0),
                    old_task_risk=individual.old_task_risk,
                    risk_adjusted_utility=individual.utility,
                    persistent_base_weight=float(max(1, result.packet.example_count)),
                    persistent_final_remote_weight=proposal.remote_weight_map.get(
                        packet_id, 0.0
                    ),
                    persistent_profile="native_lru_sample_count_proposal",
                    persistent_selected=True,
                    risk_efficiency_score=float(efficiency),
                    persistent_local_weight=proposal.local_weight,
                    persistent_remote_mass=proposal.remote_mass,
                )
            )
        decision = repair_bundle(
            strategy=policy.bundle_repair_strategy,
            proposal=proposal,
            candidate_risk_efficiency=risk_efficiency,
            evaluator=evaluator,
            acceptance_policy=policy.bundle_acceptance_policy,
            current_gain_floor=self.config.vnext_guard_current_gain_floor,
            old_task_risk_budget=self.config.vnext_guard_old_task_risk_budget,
            gain_risk_credit=self.config.vnext_guard_gain_risk_credit,
        )
        self._apply_repair_decision_state(
            results,
            decision,
            selection_rule=(
                "native_cached_prompt_lru_recency_sample_count_then_"
                f"{policy.bundle_repair_strategy}"
            ),
        )
        final = decision.applied
        final_ids = final.candidate_ids if final else ()
        final_weights = final.remote_weight_map if final else {}
        candidate_audits = tuple(
            replace(
                candidate,
                method_used_for_training=candidate.packet_id in final_ids,
                method_training_weight=final_weights.get(candidate.packet_id, 0.0),
                persistent_final_remote_weight=final_weights.get(
                    candidate.packet_id, 0.0
                ),
                persistent_selected=candidate.packet_id in final_ids,
                persistent_rejection_reason=(
                    "bundle_repair_pruned"
                    if candidate.packet_id in decision.removed_candidate_ids
                    else "bundle_repair_local_only"
                    if final is None
                    else ""
                ),
                persistent_local_weight=final.local_weight if final else 1.0,
                persistent_remote_mass=final.remote_mass if final else 0.0,
            )
            for candidate in candidate_audits
        )
        bundle = BundleCalibrationAudit(
            local_loss=current_local_loss,
            initial_bundle_loss=current_local_loss - proposal.gain,
            initial_bundle_gain=proposal.gain,
            initial_used_candidate_count=len(proposal.candidate_ids),
            final_bundle_loss=current_local_loss - (final.gain if final else 0.0),
            final_bundle_gain=final.gain if final else 0.0,
            final_used_candidate_count=len(final_ids),
            nonempty=bool(final_ids),
            harmful=bool(final_ids) and final.gain < 0.0,
            fallback_applied=decision.repaired or decision.local_only_fallback,
            fallback_reason=decision.reason,
            final_packet_ids=final_ids,
            initial_old_task_risk=proposal.old_task_risk,
            initial_risk_adjusted_utility=proposal.utility,
            final_old_task_risk=final.old_task_risk if final else 0.0,
            final_risk_adjusted_utility=final.utility if final else 0.0,
            persistent_profile="native_lru_sample_count_proposal",
            persistent_local_weight=final.local_weight if final else 1.0,
            persistent_remote_mass=final.remote_mass if final else 0.0,
            persistent_selected_count=len(final_ids),
            persistent_rejected_count=len(candidate_audits) - len(final_ids),
        )
        wall_time = time.perf_counter() - started
        calibration_examples = sum(int(labels.numel()) for _, labels in current_batches)
        historical_examples = sum(
            int(labels.numel())
            for batches in historical_batches.values()
            for _, labels in batches
        )
        result = CalibrationAuditResult(
            candidates=candidate_audits,
            bundle=bundle,
            calibration_examples=calibration_examples + historical_examples,
            wall_time_sec=wall_time,
            data_role="gate_calibration",
            historical_calibration_examples=historical_examples,
        )
        self.last_utility_gate_examples = result.calibration_examples
        self.last_utility_gate_wall_time_sec = wall_time
        self.last_vnext_old_task_risk = float(bundle.final_old_task_risk or 0.0)
        self.last_vnext_risk_adjusted_utility = float(
            bundle.final_risk_adjusted_utility or 0.0
        )
        return result, decision

    def commit_vnext_persistent_writeback(self) -> bool:
        """Persist a pre-audit vNext aggregate, then restore local-only training."""

        pending = self._pending_vnext_persistent_writeback
        self.last_vnext_persistent_writeback_applied = False
        self.last_vnext_persistent_writeback_task_id = None
        self.last_vnext_persistent_writeback_packet_count = 0
        self.last_vnext_persistent_writeback_aggregate_l2_delta = 0.0
        if pending is None:
            return False
        if self.config.mode not in RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES:
            raise RuntimeError(
                "transient vNext mode cannot commit persistent writeback"
            )
        task_id, aggregate, packet_count = pending
        local_prompt = self.prompts[task_id]
        delta = torch.linalg.vector_norm(
            aggregate.detach().float() - local_prompt.detach().float()
        ).item()
        with torch.no_grad():
            local_prompt.copy_(aggregate)
        self._active_remote_blocks = ()
        self._active_remote_weights = {}
        self._active_fusion_kind = "additive_blocks"
        self._active_local_weight = 1.0
        self._active_soft_qualities = {}
        self._active_hard_rejected = {}
        self._active_base_weights = {}
        self._active_freshness_weights = {}
        self._active_candidate_sources = {}
        self._active_candidate_ages = {}
        self._active_candidate_hops = {}
        self._active_candidate_selected = {}
        self._active_rejection_reasons = {}
        self._active_risk_efficiency_scores = {}
        self._active_weighted_risk_contributions = {}
        self._active_cumulative_weighted_risk = 0.0
        self._active_risk_budget = None
        self._active_adaptive_quality = 0.0
        self._active_remote_mass = 0.0
        self._active_proximal_reference = None
        self._pending_vnext_persistent_writeback = None
        self.last_vnext_persistent_writeback_applied = True
        self.last_vnext_persistent_writeback_task_id = task_id
        self.last_vnext_persistent_writeback_packet_count = packet_count
        self.last_vnext_persistent_writeback_aggregate_l2_delta = float(delta)
        self.vnext_persistent_writeback_count += 1
        return True

    def _calibration_batches(
        self, task_id: int, *, data_role: str, batch_limit: int | None = None
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        if data_role == "gate_calibration":
            datasets = self.gate_calibration_datasets
        elif data_role == "audit_validation":
            datasets = self.audit_validation_datasets
        else:
            raise ValueError(f"Unknown calibration data role: {data_role}")
        if datasets is None:
            raise RuntimeError(
                f"{data_role} requires an enabled three-way calibration split"
            )
        loader = self._loader(
            datasets[task_id],
            shuffle=False,
            seed=(
                self.config.seed * 1_000_003
                + self.agent_id * 1009
                + task_id * 101
                + self.config.calibration_seed_offset
            ),
        )
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        limit = (
            self.config.utility_gate_batches
            if batch_limit is None
            else int(batch_limit)
        )
        for batch_index, (images, labels) in enumerate(loader):
            if batch_index >= limit:
                break
            batches.append(
                (
                    images.to(self.device, non_blocking=True),
                    labels.to(self.device, non_blocking=True),
                )
            )
        if not batches:
            raise RuntimeError(
                f"Agent {self.agent_id} task {task_id} has no {data_role} examples"
            )
        return tuple(batches)

    def _mean_ce_loss(
        self,
        task_id: int,
        batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        remote_blocks: Sequence[torch.Tensor],
        *,
        fusion_kind: str = "additive_blocks",
        local_weight: float = 1.0,
    ) -> float:
        total_loss = 0.0
        total_examples = 0
        with torch.no_grad():
            for images, labels in batches:
                logits = self.classifier(
                    self._features(
                        images,
                        self.prompts[task_id],
                        remote_blocks,
                        fusion_kind=fusion_kind,
                        local_weight=local_weight,
                    )
                )
                total_loss += float(
                    nn.functional.cross_entropy(logits, labels, reduction="sum").item()
                )
                total_examples += int(labels.numel())
        return total_loss / max(1, total_examples)

    def _candidate_calibration_values(
        self,
        results: Sequence[RetrievalResult],
        task_id: int,
        batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        local_loss: float,
        *,
        fusion_kind: str = "additive_blocks",
        local_weight: float = 1.0,
        candidate_remote_weight: float = 1.0,
        candidate_remote_weights: Mapping[str, float] | None = None,
    ) -> tuple[
        dict[str, torch.Tensor],
        tuple[tuple[RetrievalResult, float, float, bool], ...],
    ]:
        decoded: dict[str, torch.Tensor] = {}
        values: list[tuple[RetrievalResult, float, float, bool]] = []
        for result in results:
            packet = result.packet
            if packet.source_agent_id == self.agent_id:
                continue
            block = self._decode_remote(packet)
            decoded[packet.packet_id] = block
            candidate_loss = self._mean_ce_loss(
                task_id,
                batches,
                (
                    (
                        block
                        * float(
                            candidate_remote_weights.get(
                                packet.packet_id, candidate_remote_weight
                            )
                            if candidate_remote_weights is not None
                            else candidate_remote_weight
                        )
                    ).detach(),
                ),
                fusion_kind=fusion_kind,
                local_weight=local_weight,
            )
            gain = local_loss - candidate_loss
            relevant = packet.task_id == task_id or bool(
                set(packet.class_support) & set(self.task_classes[task_id])
            )
            values.append((result, candidate_loss, gain, relevant))
        return decoded, tuple(values)

    @staticmethod
    def _validated_weights(
        values: Mapping[str, float], packet_ids: Sequence[str]
    ) -> dict[str, float]:
        weights: dict[str, float] = {}
        for packet_id in packet_ids:
            weight = float(values.get(packet_id, 0.0))
            if not np.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    "Remote prompt weights must be finite and non-negative"
                )
            weights[packet_id] = weight
        return weights

    def _remote_blocks_from_weights(
        self,
        results: Sequence[RetrievalResult],
        weights: Mapping[str, float],
        decoded: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[str, ...]]:
        by_id = {
            result.packet.packet_id: result
            for result in results
            if result.packet.source_agent_id != self.agent_id
        }
        resolved = self._validated_weights(weights, tuple(by_id))
        packet_ids = tuple(
            packet_id for packet_id in by_id if resolved[packet_id] > 0.0
        )
        blocks = tuple(
            (
                (
                    decoded[packet_id]
                    if decoded is not None and packet_id in decoded
                    else self._decode_remote(by_id[packet_id].packet)
                )
                * resolved[packet_id]
            ).detach()
            for packet_id in packet_ids
        )
        return blocks, packet_ids

    @staticmethod
    def _candidate_audits(
        values: Sequence[tuple[RetrievalResult, float, float, bool]],
        local_loss: float,
        method_weights: Mapping[str, float],
        individual_gate_passed: Mapping[str, bool | None],
        gate_raw_weights: Mapping[str, float],
    ) -> tuple[CandidateCalibrationAudit, ...]:
        return tuple(
            CandidateCalibrationAudit(
                packet_id=result.packet.packet_id,
                relevant=relevant,
                local_loss=local_loss,
                candidate_loss=candidate_loss,
                counterfactual_gain=gain,
                harmful=gain < 0.0,
                method_used_for_training=(
                    float(method_weights.get(result.packet.packet_id, 0.0)) > 0.0
                ),
                method_training_weight=float(
                    method_weights.get(result.packet.packet_id, 0.0)
                ),
                individual_gate_passed=individual_gate_passed.get(
                    result.packet.packet_id
                ),
                retrieval_score=float(result.score.total),
                gate_raw_weight=float(
                    gate_raw_weights.get(result.packet.packet_id, 0.0)
                ),
            )
            for result, candidate_loss, gain, relevant in values
        )

    def audit_training_bundle(
        self,
        results: Sequence[RetrievalResult],
        task_id: int,
        method_weights: Mapping[str, float],
        *,
        fusion_kind: str | None = None,
        local_weight: float | None = None,
    ) -> CalibrationAuditResult:
        """Audit an already-fixed method decision without mutating training state."""

        started = time.perf_counter()
        audit_fusion_kind = fusion_kind or self._active_fusion_kind
        audit_local_weight = (
            self._active_local_weight if local_weight is None else float(local_weight)
        )
        batches = self._calibration_batches(task_id, data_role="audit_validation")
        classifier_training = self.classifier.training
        try:
            self.classifier.eval()
            local_loss = self._mean_ce_loss(task_id, batches, ())
            decoded, values = self._candidate_calibration_values(
                results,
                task_id,
                batches,
                local_loss,
                fusion_kind=audit_fusion_kind,
                local_weight=audit_local_weight,
                candidate_remote_weight=(
                    1.0 - audit_local_weight
                    if audit_fusion_kind == "convex_prompt"
                    else 1.0
                ),
                candidate_remote_weights=(
                    method_weights if audit_fusion_kind == "parameter_average" else None
                ),
            )
            packet_ids = tuple(item[0].packet.packet_id for item in values)
            weights = self._validated_weights(method_weights, packet_ids)
            blocks, used_packet_ids = self._remote_blocks_from_weights(
                results, weights, decoded
            )
            bundle_loss = (
                self._mean_ce_loss(
                    task_id,
                    batches,
                    blocks,
                    fusion_kind=audit_fusion_kind,
                    local_weight=audit_local_weight,
                )
                if used_packet_ids
                else local_loss
            )
            bundle_gain = local_loss - bundle_loss if used_packet_ids else 0.0
            candidates = self._candidate_audits(
                values,
                local_loss,
                weights,
                {packet_id: None for packet_id in packet_ids},
                {},
            )
            bundle = BundleCalibrationAudit(
                local_loss=local_loss,
                initial_bundle_loss=bundle_loss,
                initial_bundle_gain=bundle_gain,
                initial_used_candidate_count=len(used_packet_ids),
                final_bundle_loss=bundle_loss,
                final_bundle_gain=bundle_gain,
                final_used_candidate_count=len(used_packet_ids),
                nonempty=bool(used_packet_ids),
                harmful=bool(used_packet_ids) and bundle_gain < 0.0,
                fallback_applied=False,
                fallback_reason="not_applicable_baseline_audit",
                final_packet_ids=used_packet_ids,
            )
        finally:
            self.classifier.train(classifier_training)
        return CalibrationAuditResult(
            candidates=candidates,
            bundle=bundle,
            calibration_examples=sum(int(labels.numel()) for _, labels in batches),
            wall_time_sec=time.perf_counter() - started,
            data_role="audit_validation",
        )

    def utility_gate(
        self,
        results: Sequence[RetrievalResult],
        task_id: int,
        *,
        mutate_training_state: bool,
    ) -> CalibrationAuditResult:
        """Gate candidates and their final bundle using calibration data only."""

        started = time.perf_counter()
        batches = self._calibration_batches(task_id, data_role="gate_calibration")
        classifier_training = self.classifier.training
        try:
            self.classifier.eval()
            local_loss = self._mean_ce_loss(task_id, batches, ())
            decoded, values = self._candidate_calibration_values(
                results, task_id, batches, local_loss
            )
            gate_passed = {
                result.packet.packet_id: gain > self.config.utility_min_gain
                for result, _, gain, _ in values
            }
            raw_weights = {
                result.packet.packet_id: (
                    gain * (1.0 + max(0.0, float(result.score.total)))
                    if gate_passed[result.packet.packet_id]
                    else 0.0
                )
                for result, _, gain, _ in values
            }
            normalizer = sum(raw_weights.values())
            provisional_weights = {
                packet_id: value / normalizer if normalizer > 0.0 else 0.0
                for packet_id, value in raw_weights.items()
            }
            provisional_blocks, provisional_ids = self._remote_blocks_from_weights(
                results, provisional_weights, decoded
            )
            initial_bundle_loss = (
                self._mean_ce_loss(task_id, batches, provisional_blocks)
                if provisional_ids
                else local_loss
            )
            initial_bundle_gain = (
                local_loss - initial_bundle_loss if provisional_ids else 0.0
            )
            final_weights = dict(provisional_weights)
            fallback_applied = False
            fallback_reason = (
                "none" if provisional_ids else "no_individual_candidate_passed"
            )
            if provisional_ids and initial_bundle_gain <= self.config.utility_min_gain:
                passed_values = [
                    item for item in values if gate_passed[item[0].packet.packet_id]
                ]
                best = sorted(
                    passed_values,
                    key=lambda item: (-item[2], item[0].packet.packet_id),
                )[0]
                best_packet_id = best[0].packet.packet_id
                final_weights = {
                    packet_id: float(packet_id == best_packet_id)
                    for packet_id in raw_weights
                }
                fallback_applied = True
                fallback_reason = "combined_bundle_below_threshold_best_single"
            final_blocks, final_ids = self._remote_blocks_from_weights(
                results, final_weights, decoded
            )
            if final_ids == provisional_ids and final_weights == provisional_weights:
                final_bundle_loss = initial_bundle_loss
            elif len(final_ids) == 1:
                by_id = {
                    result.packet.packet_id: candidate_loss
                    for result, candidate_loss, _, _ in values
                }
                final_bundle_loss = by_id[final_ids[0]]
            else:
                final_bundle_loss = (
                    self._mean_ce_loss(task_id, batches, final_blocks)
                    if final_ids
                    else local_loss
                )
            final_bundle_gain = local_loss - final_bundle_loss if final_ids else 0.0
            if final_ids and final_bundle_gain <= self.config.utility_min_gain:
                final_weights = {packet_id: 0.0 for packet_id in raw_weights}
                final_blocks = ()
                final_ids = ()
                final_bundle_loss = local_loss
                final_bundle_gain = 0.0
                fallback_applied = True
                fallback_reason = "fallback_candidate_failed_final_bundle_check"
            if final_ids and not (final_bundle_gain > self.config.utility_min_gain):
                raise RuntimeError(
                    "Non-empty receiver-guided bundle failed its calibration gate"
                )
            candidates = self._candidate_audits(
                values,
                local_loss,
                final_weights,
                gate_passed,
                raw_weights,
            )
            bundle = BundleCalibrationAudit(
                local_loss=local_loss,
                initial_bundle_loss=initial_bundle_loss,
                initial_bundle_gain=initial_bundle_gain,
                initial_used_candidate_count=len(provisional_ids),
                final_bundle_loss=final_bundle_loss,
                final_bundle_gain=final_bundle_gain,
                final_used_candidate_count=len(final_ids),
                nonempty=bool(final_ids),
                harmful=bool(final_ids) and final_bundle_gain < 0.0,
                fallback_applied=fallback_applied,
                fallback_reason=fallback_reason,
                final_packet_ids=final_ids,
            )
            if mutate_training_state:
                self._active_remote_blocks = final_blocks
                self._active_remote_weights = {
                    packet_id: float(final_weights.get(packet_id, 0.0))
                    for packet_id in raw_weights
                }
                self._active_fusion_kind = "additive_blocks"
                self._active_local_weight = 1.0
                self._active_selection_scores = {
                    packet_id: float(raw_weights.get(packet_id, 0.0))
                    for packet_id in raw_weights
                }
                self._active_selection_rule = (
                    "receiver_gate_positive_ce_gain_then_bundle_check"
                )
                self._active_proximal_reference = None
        finally:
            self.classifier.train(classifier_training)
        wall_time = time.perf_counter() - started
        calibration_examples = sum(int(labels.numel()) for _, labels in batches)
        if mutate_training_state:
            self.last_utility_gate_examples = calibration_examples
            self.last_utility_gate_wall_time_sec = wall_time
        return CalibrationAuditResult(
            candidates=candidates,
            bundle=bundle,
            calibration_examples=calibration_examples,
            wall_time_sec=wall_time,
            data_role="gate_calibration",
        )

    def vnext_utility_gate(
        self,
        results: Sequence[RetrievalResult],
        task_id: int,
        *,
        mutate_training_state: bool,
    ) -> CalibrationAuditResult:
        """Risk-aware vNext gate using only disjoint gate-calibration data."""

        policy = self.config.vnext_policy
        if policy is None:
            raise ValueError(f"Mode {self.config.mode} has no vNext policy")
        started = time.perf_counter()
        current_batches = self._calibration_batches(
            task_id, data_role="gate_calibration"
        )
        historical_task_ids = tuple(
            sorted(value for value in self._seen_task_ids if value != task_id)
        )
        historical_batches = (
            {
                old_task_id: self._calibration_batches(
                    old_task_id,
                    data_role="gate_calibration",
                    batch_limit=self.config.vnext_retention_gate_batches,
                )
                for old_task_id in historical_task_ids
            }
            if policy.retention_aware_gate
            else {}
        )
        classifier_training = self.classifier.training
        try:
            self.classifier.eval()
            current_local_loss = self._mean_ce_loss(task_id, current_batches, ())
            old_local_losses = {
                old_task_id: self._mean_ce_loss(old_task_id, batches, ())
                for old_task_id, batches in historical_batches.items()
            }
            decoded: dict[str, torch.Tensor] = {}
            candidate_values: list[
                tuple[RetrievalResult, float, float, float, float, bool]
            ] = []
            compatibilities: dict[str, float] = {}
            utilities: dict[str, float] = {}
            risks: dict[str, float] = {}
            for result in results:
                packet = result.packet
                if packet.source_agent_id == self.agent_id:
                    continue
                packet_id = packet.packet_id
                compatibility = self.vnext_compatibility_score(task_id, packet)
                compatibilities[packet_id] = compatibility
                if (
                    policy.compatibility_prefilter
                    and compatibility < self.config.vnext_compatibility_threshold
                ):
                    continue
                block = self._decode_remote(packet)
                decoded[packet_id] = block
                candidate_local_weight = (
                    self.config.vnext_convex_local_alpha
                    if policy.fusion == "convex_prompt"
                    else 1.0
                )
                candidate_remote_weight = (
                    1.0 - candidate_local_weight
                    if policy.fusion == "convex_prompt"
                    else 1.0
                )
                candidate_block = (block * candidate_remote_weight).detach()
                candidate_loss = self._mean_ce_loss(
                    task_id,
                    current_batches,
                    (candidate_block,),
                    fusion_kind=policy.fusion,
                    local_weight=candidate_local_weight,
                )
                current_gain = current_local_loss - candidate_loss
                old_increases = []
                for old_task_id, batches in historical_batches.items():
                    old_candidate_loss = self._mean_ce_loss(
                        old_task_id,
                        batches,
                        (candidate_block,),
                        fusion_kind=policy.fusion,
                        local_weight=candidate_local_weight,
                    )
                    old_increases.append(
                        old_candidate_loss - old_local_losses[old_task_id]
                    )
                utility, old_risk = risk_adjusted_utility(
                    current_gain,
                    old_increases,
                    retention_lambda=self.config.vnext_retention_lambda,
                    reduction=self.config.vnext_retention_reduction,
                )
                utilities[packet_id] = utility
                risks[packet_id] = old_risk
                relevant = packet.task_id == task_id or bool(
                    set(packet.class_support) & set(self.task_classes[task_id])
                )
                candidate_values.append(
                    (
                        result,
                        candidate_loss,
                        current_gain,
                        old_risk,
                        utility,
                        relevant,
                    )
                )

            passed = {
                packet_id: utility > self.config.vnext_utility_margin
                for packet_id, utility in utilities.items()
            }
            passed_utilities = {
                packet_id: utility
                for packet_id, utility in utilities.items()
                if passed[packet_id]
            }
            local_weight, final_weights = convex_remote_weights(
                passed_utilities,
                compatibilities,
                local_alpha=(
                    self.config.vnext_convex_local_alpha
                    if policy.fusion == "convex_prompt"
                    else 0.0
                ),
            )
            if policy.fusion == "additive_blocks":
                normalizer = sum(
                    max(0.0, value) * max(0.0, compatibilities.get(packet_id, 0.0))
                    for packet_id, value in passed_utilities.items()
                )
                final_weights = {
                    packet_id: (
                        max(0.0, value)
                        * max(0.0, compatibilities.get(packet_id, 0.0))
                        / normalizer
                        if normalizer > 0.0
                        else 0.0
                    )
                    for packet_id, value in passed_utilities.items()
                }
                local_weight = 1.0

            def bundle_metrics(weights: Mapping[str, float]):
                blocks, packet_ids = self._remote_blocks_from_weights(
                    results, weights, decoded
                )
                if not packet_ids:
                    return (
                        blocks,
                        packet_ids,
                        current_local_loss,
                        0.0,
                        0.0,
                        0.0,
                    )
                current_loss = self._mean_ce_loss(
                    task_id,
                    current_batches,
                    blocks,
                    fusion_kind=policy.fusion,
                    local_weight=local_weight,
                )
                current_gain = current_local_loss - current_loss
                increases = []
                for old_task_id, batches in historical_batches.items():
                    old_loss = self._mean_ce_loss(
                        old_task_id,
                        batches,
                        blocks,
                        fusion_kind=policy.fusion,
                        local_weight=local_weight,
                    )
                    increases.append(old_loss - old_local_losses[old_task_id])
                utility, risk = risk_adjusted_utility(
                    current_gain,
                    increases,
                    retention_lambda=self.config.vnext_retention_lambda,
                    reduction=self.config.vnext_retention_reduction,
                )
                return blocks, packet_ids, current_loss, current_gain, risk, utility

            (
                initial_blocks,
                initial_ids,
                initial_loss,
                initial_gain,
                initial_risk,
                initial_utility,
            ) = bundle_metrics(final_weights)
            fallback_applied = False
            fallback_reason = "bundle_passed" if initial_ids else "no_candidate_passed"
            if initial_ids and initial_utility <= self.config.vnext_utility_margin:
                best_packet_id = sorted(
                    initial_ids,
                    key=lambda packet_id: (-utilities[packet_id], packet_id),
                )[0]
                if policy.fusion == "convex_prompt":
                    final_weights = {
                        best_packet_id: 1.0 - self.config.vnext_convex_local_alpha
                    }
                else:
                    final_weights = {best_packet_id: 1.0}
                fallback_applied = True
                fallback_reason = "bundle_failed_best_single"
            (
                final_blocks,
                final_ids,
                final_loss,
                final_gain,
                final_risk,
                final_utility,
            ) = bundle_metrics(final_weights)
            if final_ids and final_utility <= self.config.vnext_utility_margin:
                final_weights = {}
                final_blocks = ()
                final_ids = ()
                final_loss = current_local_loss
                final_gain = 0.0
                final_risk = 0.0
                final_utility = 0.0
                fallback_applied = True
                fallback_reason = "final_bundle_failed_local_only"
            candidates = tuple(
                CandidateCalibrationAudit(
                    packet_id=result.packet.packet_id,
                    relevant=relevant,
                    local_loss=current_local_loss,
                    candidate_loss=candidate_loss,
                    counterfactual_gain=current_gain,
                    harmful=current_gain < 0.0,
                    method_used_for_training=(
                        final_weights.get(result.packet.packet_id, 0.0) > 0.0
                    ),
                    method_training_weight=float(
                        final_weights.get(result.packet.packet_id, 0.0)
                    ),
                    individual_gate_passed=passed.get(result.packet.packet_id, False),
                    retrieval_score=float(result.score.total),
                    gate_raw_weight=max(0.0, utility)
                    * max(0.0, compatibilities[result.packet.packet_id]),
                    compatibility_score=compatibilities[result.packet.packet_id],
                    old_task_risk=old_risk,
                    risk_adjusted_utility=utility,
                )
                for (
                    result,
                    candidate_loss,
                    current_gain,
                    old_risk,
                    utility,
                    relevant,
                ) in candidate_values
            )
            bundle = BundleCalibrationAudit(
                local_loss=current_local_loss,
                initial_bundle_loss=initial_loss,
                initial_bundle_gain=initial_gain,
                initial_used_candidate_count=len(initial_ids),
                final_bundle_loss=final_loss,
                final_bundle_gain=final_gain,
                final_used_candidate_count=len(final_ids),
                nonempty=bool(final_ids),
                harmful=bool(final_ids) and final_gain < 0.0,
                fallback_applied=fallback_applied,
                fallback_reason=fallback_reason,
                final_packet_ids=final_ids,
                initial_old_task_risk=initial_risk,
                initial_risk_adjusted_utility=initial_utility,
                final_old_task_risk=final_risk,
                final_risk_adjusted_utility=final_utility,
            )
            if mutate_training_state:
                self._active_remote_blocks = final_blocks
                self._active_remote_weights = {
                    packet_id: float(final_weights.get(packet_id, 0.0))
                    for packet_id in utilities
                }
                self._active_fusion_kind = policy.fusion
                self._active_local_weight = local_weight if final_ids else 1.0
                self._active_selection_scores = dict(utilities)
                self._active_compatibility_scores = dict(compatibilities)
                self._active_selection_rule = (
                    "vnext_compatibility_then_retention_risk_gate_then_" + policy.fusion
                )
                self._active_proximal_reference = None
        finally:
            self.classifier.train(classifier_training)
        wall_time = time.perf_counter() - started
        current_examples = sum(int(labels.numel()) for _, labels in current_batches)
        historical_examples = sum(
            int(labels.numel())
            for batches in historical_batches.values()
            for _, labels in batches
        )
        if mutate_training_state:
            self.last_utility_gate_examples = current_examples + historical_examples
            self.last_utility_gate_wall_time_sec = wall_time
            self.last_vnext_old_task_risk = float(bundle.final_old_task_risk or 0.0)
            self.last_vnext_risk_adjusted_utility = float(
                bundle.final_risk_adjusted_utility or 0.0
            )
        return CalibrationAuditResult(
            candidates=candidates,
            bundle=bundle,
            calibration_examples=current_examples + historical_examples,
            wall_time_sec=wall_time,
            data_role="gate_calibration",
            historical_calibration_examples=historical_examples,
        )

    def use_vnext_retrieved(
        self, results: Sequence[RetrievalResult], round_id: int
    ) -> tuple[RetrievalUse, ...]:
        task_id = self.task_at_round(round_id)
        policy = self.config.vnext_policy
        if policy is None:
            raise ValueError(f"Mode {self.config.mode} has no vNext policy")
        local_weight, weights, scores = self._vnext_native_weights(results, task_id)
        blocks, _ = self._remote_blocks_from_weights(results, weights)
        self._active_remote_blocks = blocks
        self._active_remote_weights = weights
        self._active_fusion_kind = policy.fusion
        self._active_local_weight = local_weight if blocks else 1.0
        self._active_selection_scores = dict(scores)
        self._active_compatibility_scores = dict(scores)
        self._active_selection_rule = "vnext_compatibility_native_no_label_gate"
        self._active_proximal_reference = None
        return tuple(
            RetrievalUse(
                packet_id=result.packet.packet_id,
                relevant=(
                    result.packet.task_id == task_id
                    or bool(
                        set(result.packet.class_support)
                        & set(self.task_classes[task_id])
                    )
                ),
                used=weights.get(result.packet.packet_id, 0.0) > 0.0,
                proxy_gain=0.0,
            )
            for result in results
        )

    def vnext_soft_persistent_gate(
        self,
        results: Sequence[RetrievalResult],
        task_id: int,
        round_id: int,
        *,
        source_by_id: Mapping[str, str],
        mutate_training_state: bool,
    ) -> CalibrationAuditResult:
        policy = self.config.vnext_policy
        if policy is None or policy.persistent_profile is None:
            raise ValueError(f"Mode {self.config.mode} has no soft persistent profile")
        profile = PERSISTENT_WEIGHT_PROFILES[policy.persistent_profile]
        started = time.perf_counter()
        current_batches = self._calibration_batches(
            task_id, data_role="gate_calibration"
        )
        historical_task_ids = tuple(
            sorted(value for value in self._seen_task_ids if value != task_id)
        )
        historical_batches = {
            old_task_id: self._calibration_batches(
                old_task_id,
                data_role="gate_calibration",
                batch_limit=self.config.vnext_retention_gate_batches,
            )
            for old_task_id in historical_task_ids
        }
        classifier_training = self.classifier.training
        try:
            self.classifier.eval()
            current_local_loss = self._mean_ce_loss(task_id, current_batches, ())
            old_local_losses = {
                old_task_id: self._mean_ce_loss(old_task_id, batches, ())
                for old_task_id, batches in historical_batches.items()
            }
            decoded: dict[str, torch.Tensor] = {}
            candidate_values: list[
                tuple[RetrievalResult, float, float, float, float, bool]
            ] = []
            weighted_candidates: list[PersistentCandidateWeight] = []
            probe_alpha = (
                profile.fixed_local_alpha
                if profile.fixed_local_alpha is not None
                else self.config.vnext_convex_local_alpha
            )
            for result in results:
                packet = result.packet
                if packet.source_agent_id == self.agent_id:
                    continue
                compatibility = self.vnext_compatibility_score(task_id, packet)
                if (
                    policy.compatibility_prefilter
                    and compatibility < self.config.vnext_compatibility_threshold
                ):
                    continue
                block = self._decode_remote(packet)
                decoded[packet.packet_id] = block
                candidate_block = (block * (1.0 - float(probe_alpha))).detach()
                candidate_loss = self._mean_ce_loss(
                    task_id,
                    current_batches,
                    (candidate_block,),
                    fusion_kind="convex_prompt",
                    local_weight=float(probe_alpha),
                )
                current_gain = current_local_loss - candidate_loss
                old_increases = []
                for old_task_id, batches in historical_batches.items():
                    old_candidate_loss = self._mean_ce_loss(
                        old_task_id,
                        batches,
                        (candidate_block,),
                        fusion_kind="convex_prompt",
                        local_weight=float(probe_alpha),
                    )
                    old_increases.append(
                        old_candidate_loss - old_local_losses[old_task_id]
                    )
                utility, old_risk = risk_adjusted_utility(
                    current_gain,
                    old_increases,
                    retention_lambda=self.config.vnext_retention_lambda,
                    reduction=self.config.vnext_retention_reduction,
                )
                relevant = packet.task_id == task_id or bool(
                    set(packet.class_support) & set(self.task_classes[task_id])
                )
                candidate_values.append(
                    (
                        result,
                        candidate_loss,
                        current_gain,
                        old_risk,
                        utility,
                        relevant,
                    )
                )
                weighted_candidates.append(
                    PersistentCandidateWeight(
                        packet_id=packet.packet_id,
                        compatibility=compatibility,
                        example_count=packet.example_count,
                        utility=utility,
                        age=max(0, int(round_id) - int(packet.created_round)),
                        hops=packet.hops,
                        current_gain=current_gain,
                        old_task_risk=old_risk,
                    )
                )
            decision = persistent_soft_weights(
                profile,
                weighted_candidates,
                local_example_count=max(1, len(self.train_datasets[task_id])),
                center=self.config.vnext_soft_risk_center,
                temperature=self.config.vnext_soft_risk_temperature,
                hard_floor=self.config.vnext_soft_risk_hard_floor,
                risk_budget=self.config.vnext_risk_budget,
                freshness_age_decay=self.config.vnext_freshness_age_decay,
                freshness_hop_decay=self.config.vnext_freshness_hop_decay,
            )
            blocks, final_ids = self._remote_blocks_from_weights(
                results, decision.remote_weights, decoded
            )
            if final_ids:
                final_loss = self._mean_ce_loss(
                    task_id,
                    current_batches,
                    blocks,
                    fusion_kind="convex_prompt",
                    local_weight=decision.local_weight,
                )
                final_gain = current_local_loss - final_loss
                final_increases = []
                for old_task_id, batches in historical_batches.items():
                    old_loss = self._mean_ce_loss(
                        old_task_id,
                        batches,
                        blocks,
                        fusion_kind="convex_prompt",
                        local_weight=decision.local_weight,
                    )
                    final_increases.append(old_loss - old_local_losses[old_task_id])
                final_utility, final_risk = risk_adjusted_utility(
                    final_gain,
                    final_increases,
                    retention_lambda=self.config.vnext_retention_lambda,
                    reduction=self.config.vnext_retention_reduction,
                )
            else:
                final_loss = current_local_loss
                final_gain = 0.0
                final_risk = 0.0
                final_utility = 0.0
            audit_candidates = tuple(
                CandidateCalibrationAudit(
                    packet_id=result.packet.packet_id,
                    relevant=relevant,
                    local_loss=current_local_loss,
                    candidate_loss=candidate_loss,
                    counterfactual_gain=current_gain,
                    harmful=current_gain < 0.0,
                    method_used_for_training=(
                        decision.remote_weights.get(result.packet.packet_id, 0.0) > 0.0
                    ),
                    method_training_weight=float(
                        decision.remote_weights.get(result.packet.packet_id, 0.0)
                    ),
                    individual_gate_passed=not decision.hard_rejected.get(
                        result.packet.packet_id, False
                    ),
                    retrieval_score=float(result.score.total),
                    gate_raw_weight=float(
                        decision.base_weights.get(result.packet.packet_id, 0.0)
                        * decision.soft_qualities.get(result.packet.packet_id, 0.0)
                    ),
                    compatibility_score=float(
                        next(
                            item.compatibility
                            for item in weighted_candidates
                            if item.packet_id == result.packet.packet_id
                        )
                    ),
                    old_task_risk=old_risk,
                    risk_adjusted_utility=utility,
                    soft_risk_quality=decision.soft_qualities.get(
                        result.packet.packet_id, 0.0
                    ),
                    soft_hard_rejected=decision.hard_rejected.get(
                        result.packet.packet_id, False
                    ),
                    persistent_base_weight=decision.base_weights.get(
                        result.packet.packet_id, 0.0
                    ),
                    persistent_final_remote_weight=decision.remote_weights.get(
                        result.packet.packet_id, 0.0
                    ),
                    candidate_source=source_by_id.get(
                        result.packet.packet_id, "unknown"
                    ),
                    candidate_age=max(
                        0, int(round_id) - int(result.packet.created_round)
                    ),
                    candidate_hops=result.packet.hops,
                    freshness_weight=decision.freshness_weights.get(
                        result.packet.packet_id, 1.0
                    ),
                    persistent_profile=profile.name,
                    persistent_selected=decision.selected.get(
                        result.packet.packet_id, False
                    ),
                    persistent_rejection_reason=decision.rejection_reasons.get(
                        result.packet.packet_id, ""
                    ),
                    risk_efficiency_score=decision.risk_efficiency_scores.get(
                        result.packet.packet_id, 0.0
                    ),
                    weighted_risk_contribution=(
                        decision.weighted_risk_contributions.get(
                            result.packet.packet_id, 0.0
                        )
                    ),
                    persistent_local_weight=decision.local_weight,
                    persistent_remote_mass=decision.remote_mass,
                    persistent_risk_budget=decision.risk_budget,
                )
                for (
                    result,
                    candidate_loss,
                    current_gain,
                    old_risk,
                    utility,
                    relevant,
                ) in candidate_values
            )
            bundle = BundleCalibrationAudit(
                local_loss=current_local_loss,
                initial_bundle_loss=final_loss,
                initial_bundle_gain=final_gain,
                initial_used_candidate_count=len(final_ids),
                final_bundle_loss=final_loss,
                final_bundle_gain=final_gain,
                final_used_candidate_count=len(final_ids),
                nonempty=bool(final_ids),
                harmful=bool(final_ids) and final_gain < 0.0,
                fallback_applied=False,
                fallback_reason=(
                    "soft_weighted_bundle" if final_ids else "no_soft_candidate"
                ),
                final_packet_ids=final_ids,
                initial_old_task_risk=final_risk,
                initial_risk_adjusted_utility=final_utility,
                final_old_task_risk=final_risk,
                final_risk_adjusted_utility=final_utility,
                persistent_profile=profile.name,
                persistent_local_weight=decision.local_weight,
                persistent_remote_mass=decision.remote_mass,
                persistent_risk_budget=decision.risk_budget,
                persistent_weighted_risk=decision.cumulative_weighted_risk,
                persistent_selected_count=sum(decision.selected.values()),
                persistent_rejected_count=sum(
                    not value for value in decision.selected.values()
                ),
            )
            if mutate_training_state:
                self._active_remote_blocks = blocks
                self._active_remote_weights = dict(decision.remote_weights)
                self._active_fusion_kind = "convex_prompt"
                self._active_local_weight = decision.local_weight if final_ids else 1.0
                self._active_selection_scores = {
                    item.packet_id: item.utility for item in weighted_candidates
                }
                self._active_compatibility_scores = {
                    item.packet_id: item.compatibility for item in weighted_candidates
                }
                self._active_soft_qualities = dict(decision.soft_qualities)
                self._active_hard_rejected = dict(decision.hard_rejected)
                self._active_base_weights = dict(decision.base_weights)
                self._active_freshness_weights = dict(decision.freshness_weights)
                self._active_candidate_sources = dict(source_by_id)
                self._active_candidate_ages = {
                    item.packet_id: item.age for item in weighted_candidates
                }
                self._active_candidate_hops = {
                    item.packet_id: item.hops for item in weighted_candidates
                }
                self._active_candidate_selected = dict(decision.selected)
                self._active_rejection_reasons = dict(decision.rejection_reasons)
                self._active_risk_efficiency_scores = dict(
                    decision.risk_efficiency_scores
                )
                self._active_weighted_risk_contributions = dict(
                    decision.weighted_risk_contributions
                )
                self._active_cumulative_weighted_risk = (
                    decision.cumulative_weighted_risk
                )
                self._active_risk_budget = decision.risk_budget
                self._active_adaptive_quality = decision.adaptive_quality
                self._active_remote_mass = decision.remote_mass
                self._active_selection_rule = f"vnext_persistent_{profile.name}_{profile.selection_policy}_weighting"
                self._active_proximal_reference = None
        finally:
            self.classifier.train(classifier_training)
        wall_time = time.perf_counter() - started
        current_examples = sum(int(labels.numel()) for _, labels in current_batches)
        historical_examples = sum(
            int(labels.numel())
            for batches in historical_batches.values()
            for _, labels in batches
        )
        if mutate_training_state:
            self.last_utility_gate_examples = current_examples + historical_examples
            self.last_utility_gate_wall_time_sec = wall_time
            self.last_vnext_old_task_risk = float(bundle.final_old_task_risk or 0.0)
            self.last_vnext_risk_adjusted_utility = float(
                bundle.final_risk_adjusted_utility or 0.0
            )
        return CalibrationAuditResult(
            candidates=audit_candidates,
            bundle=bundle,
            calibration_examples=current_examples + historical_examples,
            wall_time_sec=wall_time,
            data_role="gate_calibration",
            historical_calibration_examples=historical_examples,
        )

    def use_retrieved(
        self, results: Sequence[RetrievalResult], round_id: int
    ) -> tuple[RetrievalUse, ...]:
        current_task = self.task_at_round(round_id)
        self._active_remote_blocks, self._active_remote_weights = (
            self._weighted_remote_blocks(results)
        )
        self._active_fusion_kind = "additive_blocks"
        self._active_local_weight = 1.0
        self._active_selection_scores = {
            result.packet.packet_id: float(result.score.total) for result in results
        }
        self._active_selection_rule = "deterministic_semantic_weighting"
        self._active_proximal_reference = None
        return tuple(
            RetrievalUse(
                packet_id=result.packet.packet_id,
                relevant=(
                    result.packet.task_id == current_task
                    or bool(
                        set(result.packet.class_support)
                        & set(self.task_classes[current_task])
                    )
                ),
                used=self._active_remote_weights.get(result.packet.packet_id, 0.0)
                > 0.0,
                proxy_gain=0.0,
            )
            for result in results
        )

    def clear_active_remote_state(self) -> None:
        """Make the current local update explicitly remote-free."""

        self._active_remote_blocks = ()
        self._active_remote_weights = {}
        self._active_fusion_kind = "additive_blocks"
        self._active_local_weight = 1.0
        self._active_selection_scores = {}
        self._active_compatibility_scores = {}
        self._active_soft_qualities = {}
        self._active_hard_rejected = {}
        self._active_base_weights = {}
        self._active_freshness_weights = {}
        self._active_candidate_sources = {}
        self._active_candidate_ages = {}
        self._active_candidate_hops = {}
        self._active_candidate_selected = {}
        self._active_rejection_reasons = {}
        self._active_risk_efficiency_scores = {}
        self._active_weighted_risk_contributions = {}
        self._active_cumulative_weighted_risk = 0.0
        self._active_risk_budget = None
        self._active_adaptive_quality = 0.0
        self._active_remote_mass = 0.0
        self._active_selection_rule = "no_remote_candidate"
        self._active_proximal_reference = None
        self._pending_baseline_writeback = None
        self._pending_vnext_persistent_writeback = None

    def _features(
        self,
        images: torch.Tensor,
        local_prompt: torch.Tensor,
        remote_blocks: Sequence[torch.Tensor],
        *,
        fusion_kind: str = "additive_blocks",
        local_weight: float = 1.0,
    ) -> torch.Tensor:
        if fusion_kind == "additive_blocks":
            blocks = (local_prompt,) + tuple(block.detach() for block in remote_blocks)
        elif fusion_kind in {"parameter_average", "convex_prompt"}:
            combined = local_prompt * float(local_weight)
            for block in remote_blocks:
                combined = combined + block.detach()
            blocks = (combined,)
        else:
            raise ValueError(f"Unknown prompt fusion kind: {fusion_kind}")
        if hasattr(self.backbone, "model"):
            return self.backbone.forward_features(
                images, blocks, self.config.prompt_layers
            )
        return self.backbone.forward_features(images, blocks)

    def train_round(self, round_id: int) -> PromptPacket | None:
        started = time.perf_counter()
        task_id = self.task_at_round(round_id)
        vnext_policy = self.config.vnext_policy
        if vnext_policy is not None and task_id != self._last_training_task_id:
            anchored_rows = sorted(
                {
                    class_id
                    for seen_task_id in self._seen_task_ids
                    for class_id in self.task_classes[seen_task_id]
                }
            )
            self._classifier_anchor_rows = tuple(anchored_rows)
            self._classifier_anchor_weight = self.classifier.weight.detach().clone()
            self._classifier_anchor_bias = (
                self.classifier.bias.detach().clone()
                if self.classifier.bias is not None
                else None
            )
            self._seen_task_ids.add(task_id)
            self._last_training_task_id = task_id
        local_prompt = self.prompts[task_id]
        prompt_before = (
            local_prompt.detach().float().cpu().numpy().copy()
            if self.config.emits_update_signature
            else None
        )
        optimizer = torch.optim.SGD(
            [local_prompt, *self.classifier.parameters()],
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            momentum=0.9,
        )
        loader = self._loader(
            self.train_datasets[task_id],
            shuffle=True,
            seed=self.config.seed * 1_000_003 + self.agent_id * 1009 + round_id,
        )
        self.classifier.train()
        trained_examples = 0
        self.last_corrupted_train_examples = 0
        proximal_penalty_total = 0.0
        classifier_anchor_penalty_total = 0.0
        for _ in range(self.config.local_epochs):
            for batch_index, (images, labels) in enumerate(loader):
                if (
                    self.config.max_train_batches
                    and batch_index >= self.config.max_train_batches
                ):
                    break
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                labels = self._corrupt_training_labels(
                    labels, round_id, batch_index, task_id
                )
                optimizer.zero_grad(set_to_none=True)
                logits = self.classifier(
                    self._features(
                        images,
                        local_prompt,
                        self._active_remote_blocks,
                        fusion_kind=self._active_fusion_kind,
                        local_weight=self._active_local_weight,
                    )
                )
                loss = nn.functional.cross_entropy(logits, labels)
                if self._active_proximal_reference is not None:
                    proximal_penalty = fedprox_prompt_penalty(
                        local_prompt,
                        self._active_proximal_reference,
                        self.config.fedprox_mu,
                    )
                    loss = loss + proximal_penalty
                    proximal_penalty_total += float(proximal_penalty.detach().item())
                if (
                    vnext_policy is not None
                    and vnext_policy.classifier_anchor
                    and self._classifier_anchor_weight is not None
                    and self._classifier_anchor_rows
                ):
                    anchor_penalty = classifier_anchor_penalty(
                        self.classifier.weight,
                        self.classifier.bias,
                        self._classifier_anchor_weight,
                        self._classifier_anchor_bias,
                        self._classifier_anchor_rows,
                        self.config.vnext_classifier_anchor_mu,
                    )
                    loss = loss + anchor_penalty
                    classifier_anchor_penalty_total += float(
                        anchor_penalty.detach().item()
                    )
                loss.backward()
                optimizer.step()
                trained_examples += int(labels.numel())
        self.last_train_examples = trained_examples
        self.last_train_proximal_penalty = proximal_penalty_total
        self.last_classifier_anchor_penalty = classifier_anchor_penalty_total
        self.last_classifier_anchored_row_count = len(self._classifier_anchor_rows)
        self.last_train_wall_time_sec = time.perf_counter() - started
        update_signature = None
        if prompt_before is not None:
            prompt_after = local_prompt.detach().float().cpu().numpy()
            update_signature = compress_update_signature(
                prompt_after - prompt_before,
                self.config.dcfcl_update_signature_dim,
            )
            self._latest_update_signatures[task_id] = update_signature.copy()
        should_emit = (
            self._last_emitted_task != task_id
            or (round_id + 1) % self.config.local_packet_interval == 0
        )
        if not should_emit:
            return None
        self._last_emitted_task = task_id
        self._versions[task_id] += 1
        prompt = local_prompt.detach().float().cpu().numpy()
        key = self._query_key(task_id)
        return PromptPacket(
            source_agent_id=self.agent_id,
            task_id=task_id,
            class_support=self.task_classes[task_id],
            version=self._versions[task_id],
            created_round=round_id,
            received_round=round_id,
            hops=0,
            prompt=prompt.reshape(-1),
            key=key,
            example_count=max(1, len(self.train_datasets[task_id])),
            provenance=(f"origin:{self.agent_id}@{round_id}",),
            prompt_shape=tuple(prompt.shape),
            update_signature=update_signature,
        )

    def _evaluate_with_fusion(
        self,
        task_id: int,
        remote: Sequence[torch.Tensor],
        *,
        fusion_kind: str,
        local_weight: float,
    ) -> float:
        started = time.perf_counter()
        loader = self._loader(
            self.eval_datasets[task_id], shuffle=False, seed=self.config.seed
        )
        classifier_training = self.classifier.training
        self.classifier.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_index, (images, labels) in enumerate(loader):
                if (
                    self.config.max_eval_batches
                    and batch_index >= self.config.max_eval_batches
                ):
                    break
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                logits = self.classifier(
                    self._features(
                        images,
                        self.prompts[task_id],
                        remote,
                        fusion_kind=fusion_kind,
                        local_weight=local_weight,
                    )
                )
                correct += int((logits.argmax(dim=1) == labels).sum().item())
                total += int(labels.numel())
        self.classifier.train(classifier_training)
        self.last_eval_wall_time_sec = time.perf_counter() - started
        return correct / total if total else 0.0

    def evaluate_task(
        self, task_id: int, retrieval_results: Sequence[RetrievalResult]
    ) -> float:
        self.last_evaluation_gate_wall_time_sec = 0.0
        self.last_evaluation_gate_examples = 0
        remote, _ = self._weighted_remote_blocks(retrieval_results)
        return self._evaluate_with_fusion(
            task_id,
            remote,
            fusion_kind="additive_blocks",
            local_weight=1.0,
        )

    def evaluate_task_baseline(
        self, task_id: int, retrieval_results: Sequence[RetrievalResult]
    ) -> float:
        """Evaluate native baselines locally and legacy baselines with old fusion."""

        self.last_evaluation_gate_wall_time_sec = 0.0
        self.last_evaluation_gate_examples = 0
        if is_native_baseline_mode(self.config.mode):
            return self._evaluate_with_fusion(
                task_id, (), fusion_kind="additive_blocks", local_weight=1.0
            )
        decision, remote, _ = self._baseline_fusion(retrieval_results, task_id)
        return self._evaluate_with_fusion(
            task_id,
            remote,
            fusion_kind=decision.fusion_kind,
            local_weight=decision.local_weight,
        )

    def evaluate_task_receiver_guided(
        self, task_id: int, retrieval_results: Sequence[RetrievalResult]
    ) -> float:
        """Read-only evaluation using train-derived calibration decisions."""

        gate_result = self.utility_gate(
            retrieval_results, task_id, mutate_training_state=False
        )
        self.last_evaluation_gate_wall_time_sec = gate_result.wall_time_sec
        self.last_evaluation_gate_examples = gate_result.calibration_examples
        weights = {
            item.packet_id: item.method_training_weight
            for item in gate_result.candidates
        }
        remote, _ = self._remote_blocks_from_weights(retrieval_results, weights)
        return self._evaluate_with_fusion(
            task_id,
            remote,
            fusion_kind="additive_blocks",
            local_weight=1.0,
        )

    def evaluate_task_vnext(
        self,
        task_id: int,
        retrieval_results: Sequence[RetrievalResult],
        *,
        calibrated: bool,
    ) -> float:
        policy = self.config.vnext_policy
        if policy is None:
            raise ValueError(f"Mode {self.config.mode} has no vNext policy")
        self.last_evaluation_gate_wall_time_sec = 0.0
        self.last_evaluation_gate_examples = 0
        if calibrated:
            gate_result = self.vnext_utility_gate(
                retrieval_results, task_id, mutate_training_state=False
            )
            self.last_evaluation_gate_wall_time_sec = gate_result.wall_time_sec
            self.last_evaluation_gate_examples = gate_result.calibration_examples
            weights = {
                item.packet_id: item.method_training_weight
                for item in gate_result.candidates
            }
            local_weight = (
                self.config.vnext_convex_local_alpha
                if policy.fusion == "convex_prompt" and any(weights.values())
                else 1.0
            )
        else:
            local_weight, weights, _ = self._vnext_native_weights(
                retrieval_results, task_id
            )
        blocks, packet_ids = self._remote_blocks_from_weights(
            retrieval_results, weights
        )
        return self._evaluate_with_fusion(
            task_id,
            blocks,
            fusion_kind=policy.fusion,
            local_weight=local_weight if packet_ids else 1.0,
        )

    def evaluation_vector(self) -> np.ndarray:
        return np.asarray(
            [
                self.evaluate_task(task_id, ())
                for task_id in range(self.config.num_tasks)
            ],
            dtype=np.float64,
        )
