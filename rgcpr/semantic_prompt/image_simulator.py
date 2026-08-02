from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import yaml

from .baseline_adapters import (
    BASELINE_MODES,
    BASELINE_SCOPE,
    canonical_baseline_mode,
    is_centralized_baseline_mode,
    is_legacy_baseline_mode,
    is_native_baseline_mode,
)
from .cache import (
    RetrievalContext,
    RetrievalResult,
    ScoreWeights,
    SemanticPromptCache,
)
from .config import (
    RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES,
    SemanticPromptConfig,
    policies_for_mode,
)
from .image_data import ImageTaskData, build_cifar_task_data
from .bundle_repair import BundleRepairDecision, BundleRepairEvaluation
from .image_learner import CalibrationAuditResult, TorchvisionPromptLearner
from .image_model import TorchvisionViTPromptBackbone
from .metrics import continual_metrics
from .mobility import generate_contact_trace
from .preflight import (
    estimate_packet_budget,
    estimate_receiver_guided_budget,
    run_preflight,
)
from .receiver_guided import (
    ReceiverGuidedExchangeResult,
    receiver_guided_exchange_one_way,
)
from .reproducibility import (
    CLASSIFIER_SEED_POLICY,
    DATALOADER_SEED_POLICY,
    PROMPT_SEED_POLICY,
    combined_initial_state_hash,
    hash_named_tensors,
    setup_reproducibility,
)
from .vnext import BundleVetoDecision, PERSISTENT_WEIGHT_PROFILES
from .simulator import (
    CACHE_COLUMNS,
    RETRIEVAL_COLUMNS,
    TRANSFER_COLUMNS,
    SemanticPromptSimulator,
)
from .exchange import exchange_one_way

LEGACY_IMAGE_RETRIEVAL_COLUMNS = tuple(RETRIEVAL_COLUMNS) + ("routing_weight",)
V2_IMAGE_RETRIEVAL_COLUMNS = LEGACY_IMAGE_RETRIEVAL_COLUMNS + (
    "source_tier",
    "gate_data_role",
    "gate_local_loss",
    "gate_candidate_loss",
    "gate_candidate_gain",
    "gate_individual_passed",
    "gate_raw_weight",
    "audit_data_role",
    "audit_local_loss",
    "audit_candidate_loss",
    "independent_audit_gain",
    "independent_audit_harmful",
    "method_used_for_training",
    "method_training_weight",
    "harmful_use_avoided",
    "method_selection_score",
    "method_selection_rule",
    "training_fusion_kind",
    "local_prompt_weight",
    "compatibility_score",
    "old_task_risk",
    "risk_adjusted_utility",
    "soft_risk_quality",
    "soft_hard_rejected",
    "persistent_base_weight",
    "persistent_final_remote_weight",
    "candidate_source",
    "candidate_age",
    "candidate_hops",
    "freshness_weight",
    "persistent_profile",
    "persistent_selected",
    "persistent_rejection_reason",
    "risk_efficiency_score",
    "weighted_risk_contribution",
    "persistent_local_weight",
    "persistent_remote_mass",
    "persistent_risk_budget",
    "bundle_veto_threshold",
    "bundle_veto_utility",
    "bundle_veto_proposal_present",
    "bundle_veto_passed",
    "bundle_veto_rejected",
    "proposal_method_used_for_training",
    "proposal_training_weight",
)
V2_BUNDLE_AUDIT_COLUMNS = (
    "round",
    "agent_id",
    "mode",
    "context_task_id",
    "data_role",
    "candidate_count",
    "method_used_candidate_count",
    "audit_local_loss",
    "audit_bundle_loss",
    "independent_audit_bundle_gain",
    "independent_audit_bundle_nonempty",
    "independent_audit_bundle_harmful",
    "independent_audit_bundle_harm_magnitude",
    "independent_audit_bundle_normalized_harm",
    "audit_examples",
    "audit_wall_time_sec",
    "gate_local_loss",
    "gate_initial_bundle_loss",
    "gate_initial_bundle_gain",
    "gate_initial_used_candidate_count",
    "gate_final_bundle_loss",
    "gate_final_bundle_gain",
    "gate_final_used_candidate_count",
    "gate_bundle_nonempty",
    "gate_bundle_fallback_applied",
    "gate_bundle_fallback_reason",
    "gate_examples",
    "gate_wall_time_sec",
    "gate_historical_examples",
    "gate_initial_old_task_risk",
    "gate_initial_risk_adjusted_utility",
    "gate_final_old_task_risk",
    "gate_final_risk_adjusted_utility",
    "persistent_profile",
    "persistent_local_weight",
    "persistent_remote_mass",
    "persistent_risk_budget",
    "persistent_weighted_risk",
    "persistent_selected_count",
    "persistent_rejected_count",
    "bundle_veto_threshold",
    "bundle_veto_utility",
    "bundle_veto_proposal_present",
    "bundle_veto_passed",
    "bundle_veto_rejected",
    "proposal_candidate_count",
    "proposal_remote_mass",
    "applied_candidate_count",
    "applied_remote_mass",
)
VNEXT_PERSISTENT_WRITEBACK_COLUMNS = (
    "round",
    "agent_id",
    "mode",
    "task_id",
    "packet_count",
    "aggregate_l2_delta",
    "profile",
    "local_weight",
    "remote_mass",
    "adaptive_quality",
    "selected_count",
    "rejected_count",
    "weighted_risk",
    "risk_budget",
    "current_candidate_count",
    "cached_candidate_count",
    "relay_candidate_count",
    "writeback_applied",
)
CAUSAL_WRITEBACK_COLUMNS = (
    "round",
    "agent_id",
    "task_id",
    "branch",
    "stress_scenario",
    "pre_state_sha256",
    "expected_pre_state_sha256",
    "pre_state_match",
    "proposal_candidate_ids",
    "proposal_remote_weights",
    "proposal_remote_mass",
    "proposal_gain",
    "proposal_old_task_risk",
    "guard_applied_candidate_ids",
    "guard_applied_remote_weights",
    "guard_applied_remote_mass",
    "guard_changed_proposal",
    "selected_as_causal_target",
    "pre_writeback_accuracy",
    "post_writeback_accuracy",
    "immediate_accuracy_drop",
)
CAUSAL_TRAJECTORY_COLUMNS = (
    "round",
    "round_offset",
    "agent_id",
    "task_id",
    "branch",
    "accuracy",
    "pre_writeback_accuracy",
    "accuracy_deficit",
)
VNEXT_BUNDLE_VETO_COLUMNS = (
    "round",
    "agent_id",
    "mode",
    "task_id",
    "threshold",
    "utility",
    "proposal_present",
    "passed",
    "rejected",
    "proposal_candidate_count",
    "proposal_remote_mass",
    "applied_candidate_count",
    "applied_remote_mass",
    "writeback_applied",
    "proposal_audit_data_role",
    "proposal_audit_reused_applied",
    "proposal_independent_audit_gain",
    "proposal_independent_audit_harmful",
    "proposal_independent_audit_harm_magnitude",
    "proposal_audit_examples",
    "proposal_audit_wall_time_sec",
    "proposal_audit_additional_wall_time_sec",
)
VNEXT_BUNDLE_REPAIR_COLUMNS = (
    "round",
    "agent_id",
    "mode",
    "task_id",
    "proposal_source",
    "strategy",
    "acceptance_policy",
    "threshold",
    "current_gain_floor",
    "old_task_risk_budget",
    "gain_risk_credit",
    "proposal_candidate_count",
    "proposal_candidate_ids",
    "proposal_remote_mass",
    "proposal_gain",
    "proposal_old_task_risk",
    "proposal_utility",
    "applied_candidate_count",
    "applied_candidate_ids",
    "applied_remote_mass",
    "applied_gain",
    "applied_old_task_risk",
    "applied_utility",
    "removed_candidate_ids",
    "removed_candidate_count",
    "chosen_scale",
    "repair_depth",
    "gate_evaluation_count",
    "passed",
    "repaired",
    "local_only_fallback",
    "reason",
    "writeback_applied",
    "proposal_audit_data_role",
    "proposal_audit_reused_applied",
    "proposal_independent_audit_gain",
    "proposal_independent_audit_harmful",
    "proposal_independent_audit_harm_magnitude",
    "proposal_audit_examples",
    "proposal_audit_wall_time_sec",
    "proposal_audit_additional_wall_time_sec",
)
IMAGE_TRANSFER_COLUMNS = (
    "round",
    "sender_id",
    "receiver_id",
    "inventory_bytes",
    "contact_total_bytes",
    "communication_bytes_charged",
    "minimum_transmission_packet_age_rounds",
    "packet_age_rounds",
    "skipped_hop_limit_count",
    "skipped_min_age_count",
    "skipped_min_age_bytes",
    "eligible_candidate_count",
    "skipped_byte_budget_count",
    "skipped_byte_budget_bytes",
    "packet_id",
    "source_agent_id",
    "task_id",
    "version",
    "hops",
    "payload_bytes",
    "prompt_payload_bytes",
    "key_payload_bytes",
    "update_signature_bytes",
    "metadata_bytes",
    "admitted",
    "admission_reason",
    "evicted_packet_ids",
    "protocol",
    "manifest_metadata_bytes",
    "manifest_key_bytes",
    "manifest_update_signature_bytes",
    "request_bytes",
    "descriptor_count",
    "requested_count",
    "use_now_requested",
    "cache_for_relay",
    "preview_admitted",
    "preview_actual_match",
    "prefilter_rejected_count",
)
CIFAR_LOGICAL_RAW_IMAGE_PAYLOAD_BYTES_PER_EXAMPLE = 3 * 32 * 32


@dataclass(frozen=True)
class TransientPrompt:
    packet: Any
    available_round: int
    expires_round: int


def collect_vnext_candidate_pool(
    cache_packets: Sequence[Any],
    transient_packets: Sequence[Any],
    *,
    agent_id: int,
    round_id: int,
    include_cached: bool,
) -> dict[str, tuple[Any, str]]:
    """Build the auditable current-contact plus optional legal-cache pool."""

    candidates: dict[str, tuple[Any, str]] = {}
    for packet in cache_packets:
        if packet.source_agent_id == agent_id:
            continue
        if not include_cached and packet.received_round != round_id:
            continue
        source = (
            "current_contact_persistent"
            if packet.received_round == round_id
            else "persistent_cache_relay"
            if packet.hops >= 2
            else "persistent_cache_direct"
        )
        candidates[packet.packet_id] = (packet, source)
    for packet in transient_packets:
        if packet.source_agent_id != agent_id:
            candidates[packet.packet_id] = (packet, "transient_ttl1")
    return candidates


class TorchvisionViTSemanticPromptSimulator(SemanticPromptSimulator):
    """Real task-aware CIFAR-10/CIFAR-100 prompt-relay simulator."""

    def __init__(
        self,
        config: SemanticPromptConfig,
        *,
        task_data: ImageTaskData | None = None,
        backbone: torch.nn.Module | None = None,
        skip_environment_preflight: bool = False,
        reproducibility_snapshot: dict[str, Any] | None = None,
    ) -> None:
        config.validate()
        if config.backend != "torchvision_vit":
            raise ValueError("Image simulator requires backend: torchvision_vit")
        if config.rounds < config.num_tasks * config.task_duration_rounds:
            raise ValueError(
                "Real Class-IL runs require rounds >= num_tasks * task_duration_rounds"
            )
        self.reproducibility_snapshot = (
            reproducibility_snapshot
            if reproducibility_snapshot is not None
            else setup_reproducibility(config.seed, config.deterministic)
        )
        if not skip_environment_preflight:
            self.preflight_report = run_preflight(
                config,
                reproducibility_snapshot=self.reproducibility_snapshot,
            )
        else:
            self.preflight_report = {
                "status": "injected_test_dependencies",
                "checks": {
                    (
                        "receiver_guided_packet_budget"
                        if config.uses_descriptor_pull
                        else "packet_budget"
                    ): (
                        estimate_receiver_guided_budget(config)
                        if config.uses_descriptor_pull
                        else estimate_packet_budget(config)
                    ),
                    "reproducibility": self.reproducibility_snapshot,
                },
            }
        self.config = config
        self.trace = generate_contact_trace(config)
        self.task_data = task_data or build_cifar_task_data(config)
        self.backbone = backbone or TorchvisionViTPromptBackbone(
            config.pretrained_weights, config.allow_weight_download
        )
        weights = ScoreWeights(
            coverage=config.coverage_weight,
            alignment=config.alignment_weight,
            novelty=config.novelty_weight,
            source_diversity=config.source_diversity_weight,
            age_penalty=config.age_penalty_weight,
            hop_penalty=config.hop_penalty_weight,
            age_normalizer=config.age_normalizer,
            hop_normalizer=config.hop_normalizer,
            byte_cost_exponent=config.byte_cost_exponent,
        )
        policies = policies_for_mode(config.mode)
        self.retention_policy = policies.retention
        self.transmission_policy = policies.transmission
        self.allow_relay = policies.allow_relay
        self.descriptor_pull_enabled = config.uses_descriptor_pull
        self.training_utility_gate_enabled = config.uses_training_utility_gate
        self.evaluation_utility_gate_enabled = config.uses_evaluation_utility_gate
        self.effective_evaluation_calibration_enabled = (
            config.uses_effective_evaluation_calibration
        )
        self.shared_evaluation_calibration_enabled = (
            config.shared_evaluation_calibration_enabled
        )
        self.baseline_training_fusion = config.baseline_training_fusion
        self.vnext_policy = config.vnext_policy
        self.method_gate_access_enabled = bool(
            self.training_utility_gate_enabled
            or self.effective_evaluation_calibration_enabled
        )
        gate_datasets = self.task_data.gate_calibration_datasets
        self.reserved_gate_calibration_example_count_per_agent = (
            tuple(
                sum(len(dataset) for dataset in agent_datasets)
                for agent_datasets in gate_datasets
            )
            if gate_datasets is not None
            else tuple(0 for _ in range(config.num_agents))
        )
        self.method_accessible_retained_gate_example_count_per_agent = (
            self.reserved_gate_calibration_example_count_per_agent
            if self.method_gate_access_enabled
            else tuple(0 for _ in range(config.num_agents))
        )
        self.optimizer_train_example_count_per_agent = tuple(
            sum(len(dataset) for dataset in agent_datasets)
            for agent_datasets in self.task_data.train_datasets
        )
        self.learners = [
            TorchvisionPromptLearner(
                agent_id,
                config,
                self.backbone,
                self.task_data.train_datasets[agent_id],
                self.task_data.query_datasets[agent_id],
                self.task_data.eval_datasets,
                self.task_data.task_classes,
                (
                    self.task_data.gate_calibration_datasets[agent_id]
                    if self.method_gate_access_enabled
                    and self.task_data.gate_calibration_datasets is not None
                    else None
                ),
                (
                    self.task_data.audit_validation_datasets[agent_id]
                    if self.task_data.audit_validation_datasets is not None
                    else None
                ),
            )
            for agent_id in range(config.num_agents)
        ]
        self.per_agent_initial_state_sha256 = {
            learner.agent_id: learner.initial_state_sha256 for learner in self.learners
        }
        self.combined_initial_state_sha256 = combined_initial_state_hash(
            self.per_agent_initial_state_sha256
        )
        self.caches = [
            SemanticPromptCache(
                owner_id=agent_id,
                capacity_packets=config.cache_capacity_packets,
                capacity_bytes=config.cache_capacity_bytes,
                max_packet_bytes=config.max_packet_bytes,
                weights=weights,
                policy=self.retention_policy,
                random_seed=config.seed,
            )
            for agent_id in range(config.num_agents)
        ]
        self.transfer_events: list[dict[str, Any]] = []
        self.retrieval_events: list[dict[str, Any]] = []
        self.bundle_audit_events: list[dict[str, Any]] = []
        self.vnext_persistent_writeback_events: list[dict[str, Any]] = []
        self.causal_writeback_events: list[dict[str, Any]] = []
        self.causal_trajectory_events: list[dict[str, Any]] = []
        self._causal_target: dict[str, Any] | None = None
        self.vnext_bundle_veto_events: list[dict[str, Any]] = []
        self.vnext_bundle_repair_events: list[dict[str, Any]] = []
        self.cache_events: list[dict[str, Any]] = []
        self.round_metrics: list[dict[str, Any]] = []
        self.agent_stage_matrices: list[list[list[float]]] = [
            [] for _ in range(config.num_agents)
        ]
        self.aggregate_canonical_matrix: list[list[float]] = []
        self._origin_packets: set[str] = set()
        self._origin_lineages: set[tuple[int, int]] = set()
        self._first_reach: dict[tuple[str, int], int] = {}
        self._transmitted_packet_ages: list[int] = []
        self._counters: dict[str, int] = {
            "directed_contact_count": 0,
            "communication_bytes": 0,
            "inventory_bytes": 0,
            "packet_payload_bytes": 0,
            "prompt_payload_bytes": 0,
            "key_payload_bytes": 0,
            "update_signature_bytes": 0,
            "packet_metadata_bytes": 0,
            "transmitted_packet_count": 0,
            "admitted_packet_count": 0,
            "multi_hop_delivery_count": 0,
            "retrieval_attempt_count": 0,
            "retrieved_packet_count": 0,
            "retrieval_hit_count": 0,
            "retrieval_use_count": 0,
            "multi_hop_use_count": 0,
            "stale_but_useful_use_count": 0,
            "rejected_packet_bytes": 0,
            "skipped_hop_limit_count": 0,
            "skipped_min_age_count": 0,
            "skipped_min_age_bytes": 0,
            "transmitted_packet_age_sum": 0,
            "eligible_candidate_count": 0,
            "skipped_byte_budget_count": 0,
            "skipped_byte_budget_bytes": 0,
            "baseline_persistent_writeback_count": 0,
            "baseline_persistent_writeback_packet_count": 0,
            "vnext_persistent_writeback_count": 0,
            "vnext_persistent_writeback_packet_count": 0,
        }
        self._v2_schema = config.receiver_guided_protocol_enabled
        if self._v2_schema:
            self._counters.pop("stale_but_useful_use_count")
            self._counters.update(
                {
                    "stale_used_count": 0,
                    "manifest_metadata_bytes": 0,
                    "manifest_key_bytes": 0,
                    "manifest_update_signature_bytes": 0,
                    "request_bytes": 0,
                    "descriptor_count": 0,
                    "requested_prompt_count": 0,
                    "use_now_requested_count": 0,
                    "cache_for_relay_count": 0,
                    "preview_actual_mismatch_count": 0,
                    "gate_candidate_evaluated_count": 0,
                    "gate_evaluated_example_count": 0,
                    "gate_individual_pass_count": 0,
                    "gate_final_used_candidate_count": 0,
                    "gate_bundle_evaluated_count": 0,
                    "gate_nonempty_bundle_count": 0,
                    "gate_bundle_fallback_count": 0,
                    "independent_audit_candidate_count": 0,
                    "independent_audit_evaluated_example_count": 0,
                    "independent_audit_method_used_candidate_count": 0,
                    "independent_audit_harmful_candidate_count": 0,
                    "independent_audit_harmful_used_count": 0,
                    "independent_audit_harmful_avoided_count": 0,
                    "independent_audit_bundle_count": 0,
                    "independent_audit_nonempty_bundle_count": 0,
                    "independent_audit_harmful_bundle_count": 0,
                    "useful_stale_prompt_count": 0,
                    "transient_prompt_use_count": 0,
                    "transient_discarded_at_run_end_count": 0,
                    "evaluation_gate_event_count": 0,
                    "evaluation_gate_evaluated_example_count": 0,
                    "prefilter_rejected_count": 0,
                    "vnext_historical_gate_evaluated_example_count": 0,
                    "vnext_soft_candidate_count": 0,
                    "vnext_soft_hard_reject_count": 0,
                    "vnext_candidate_source_current_count": 0,
                    "vnext_candidate_source_cached_count": 0,
                    "vnext_candidate_source_relay_count": 0,
                    "vnext_persistent_selected_count": 0,
                    "vnext_persistent_rejected_count": 0,
                    "vnext_risk_budget_exceeded_count": 0,
                    "vnext_bundle_veto_decision_count": 0,
                    "vnext_bundle_veto_proposal_count": 0,
                    "vnext_bundle_veto_pass_count": 0,
                    "vnext_bundle_veto_reject_count": 0,
                    "vnext_bundle_veto_applied_candidate_count": 0,
                    "vnext_bundle_veto_proposal_audit_count": 0,
                    "vnext_bundle_veto_proposal_audit_evaluated_example_count": 0,
                    "vnext_bundle_veto_proposal_audit_harmful_count": 0,
                    "vnext_bundle_veto_proposal_audit_avoided_harmful_count": 0,
                    "vnext_bundle_repair_proposal_count": 0,
                    "vnext_bundle_repair_pass_count": 0,
                    "vnext_bundle_repair_repaired_count": 0,
                    "vnext_bundle_repair_local_only_count": 0,
                    "vnext_bundle_repair_removed_candidate_count": 0,
                    "vnext_bundle_repair_gate_evaluation_count": 0,
                }
            )
        self._gate_candidate_gain_sum = 0.0
        self._gate_final_bundle_gain_sum = 0.0
        self._gate_wall_time_sec = 0.0
        self._independent_audit_candidate_gain_sum = 0.0
        self._independent_audit_method_used_candidate_gain_sum = 0.0
        self._independent_audit_candidate_harm_magnitude_sum = 0.0
        self._independent_audit_harmful_used_magnitude_sum = 0.0
        self._independent_audit_bundle_gain_sum = 0.0
        self._independent_audit_bundle_harm_magnitude_sum = 0.0
        self._independent_audit_bundle_normalized_harm_sum = 0.0
        self._vnext_persistent_writeback_aggregate_l2_delta_sum = 0.0
        self._vnext_soft_quality_sum = 0.0
        self._vnext_base_weight_sum = 0.0
        self._vnext_final_remote_weight_sum = 0.0
        self._vnext_adaptive_alpha_sum = 0.0
        self._vnext_adaptive_alpha_count = 0
        self._vnext_freshness_sum = 0.0
        self._vnext_freshness_count = 0
        self._vnext_bundle_veto_proposal_remote_mass_sum = 0.0
        self._vnext_bundle_veto_applied_remote_mass_sum = 0.0
        self._vnext_bundle_veto_proposal_audit_gain_sum = 0.0
        self._vnext_bundle_veto_proposal_audit_harm_magnitude_sum = 0.0
        self._vnext_bundle_veto_proposal_audit_avoided_harm_magnitude_sum = 0.0
        self._vnext_bundle_veto_proposal_audit_observed_wall_time_sec = 0.0
        self._vnext_bundle_veto_proposal_audit_additional_wall_time_sec = 0.0
        self._independent_audit_wall_time_sec = 0.0
        self._evaluation_gate_wall_time_sec = 0.0
        self._fedprox_penalty_sum = 0.0
        self._classifier_anchor_penalty_sum = 0.0
        self._classifier_anchored_row_observation_sum = 0
        self._vnext_old_task_risk_sum = 0.0
        self._vnext_risk_adjusted_utility_sum = 0.0
        self._transient_prompts: list[dict[str, TransientPrompt]] = [
            {} for _ in range(config.num_agents)
        ]
        self._native_direct_contact_packets: list[dict[str, Any]] = [
            {} for _ in range(config.num_agents)
        ]
        self._powder_global_prompts: dict[int, np.ndarray] = {}
        self._powder_global_versions: dict[int, int] = {}
        self._powder_client_prompt_submissions: dict[
            tuple[int, int], tuple[np.ndarray, int]
        ] = {}
        self._powder_synced_versions: list[dict[int, int]] = [
            {} for _ in range(config.num_agents)
        ]
        self._cache_peak_bytes = 0
        self._cache_peak_packets = 0
        self.training_wall_time_sec = 0.0
        self.evaluation_wall_time_sec = 0.0
        self._baseline_per_agent: list[list[float]] = []

    def _causal_state_sha256(
        self,
        *,
        agent_id: int,
        task_id: int,
        results: Sequence[RetrievalResult],
        proposal: BundleRepairEvaluation,
    ) -> str:
        digest = hashlib.sha256()
        descriptor = {
            "trace_hash": self.trace.trace_hash,
            "partition_hash": self.task_data.partition_hash,
            "mode": self.config.mode,
            "seed": self.config.seed,
            "agent_id": agent_id,
            "task_id": task_id,
            "candidate_ids": [result.packet.packet_id for result in results],
            "proposal_remote_weights": list(proposal.remote_weights),
            "proposal_local_weight": proposal.local_weight,
        }
        digest.update(
            json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        )
        for learner in self.learners:
            named = [
                (f"agent_{learner.agent_id}.prompts.{name}", parameter)
                for name, parameter in learner.prompts.named_parameters()
            ] + [
                (f"agent_{learner.agent_id}.classifier.{name}", parameter)
                for name, parameter in learner.classifier.named_parameters()
            ]
            digest.update(hash_named_tensors(named).encode("ascii"))
            learner_state = {
                "agent_id": learner.agent_id,
                "versions": list(learner._versions),
                "last_emitted_task": learner._last_emitted_task,
                "seen_task_ids": sorted(learner._seen_task_ids),
                "last_training_task_id": learner._last_training_task_id,
            }
            digest.update(
                json.dumps(
                    learner_state, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            )
        for cache in self.caches:
            cache_state = [
                {
                    "packet_id": packet.packet_id,
                    "last_used": cache.recency(packet),
                }
                for packet in cache.values()
            ]
            digest.update(
                json.dumps(cache_state, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            )
        digest.update(repr(random.getstate()).encode("utf-8"))
        numpy_state = np.random.get_state()
        digest.update(str(numpy_state[0]).encode("ascii"))
        digest.update(np.asarray(numpy_state[1]).tobytes())
        digest.update(str(numpy_state[2:]).encode("ascii"))
        digest.update(torch.get_rng_state().cpu().numpy().tobytes())
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            for state in torch.cuda.get_rng_state_all():
                digest.update(state.cpu().numpy().tobytes())
        return digest.hexdigest()

    def _stress_minimum_packet_age(
        self, round_id: int, sender: int, receiver: int
    ) -> int:
        if (
            self.config.stress_scenario == "stale_burst"
            and round_id == self.config.stress_shock_round
            and sender in self.config.stress_source_agents
            and receiver in self.config.stress_receiver_agents
        ):
            return self.config.stress_min_packet_age_rounds
        return self.config.minimum_transmission_packet_age_rounds

    def _causal_event_is_target(
        self,
        round_id: int,
        agent_id: int,
        repair_decision: BundleRepairDecision,
    ) -> bool:
        if not self.config.causal_writeback_enabled:
            return False
        changed = bool(
            repair_decision.repaired or repair_decision.local_only_fallback
        )
        if self.config.causal_writeback_branch == "guard":
            stress_match = (
                self.config.stress_scenario == "none"
                or (
                    self.config.stress_shock_round
                    <= round_id
                    <= self.config.stress_shock_round
                    + self.config.stress_observation_horizon
                    and agent_id in self.config.stress_receiver_agents
                )
            )
            eligible = changed or not self.config.causal_require_guard_change
            return self._causal_target is None and eligible and stress_match
        return (
            round_id == self.config.causal_target_round
            and agent_id == self.config.causal_target_agent
        )

    def _evaluate_causal_task(
        self, learner: TorchvisionPromptLearner, task_id: int
    ) -> float:
        return learner.evaluate_task_vnext(task_id, (), calibrated=False)

    def _record_causal_trajectory(self, round_id: int) -> None:
        target = self._causal_target
        if target is None or round_id < target["round"]:
            return
        if round_id > target["round"] + self.config.stress_observation_horizon:
            return
        learner = self.learners[target["agent_id"]]
        accuracy = self._evaluate_causal_task(learner, target["task_id"])
        self.causal_trajectory_events.append(
            {
                "round": round_id,
                "round_offset": round_id - target["round"],
                "agent_id": target["agent_id"],
                "task_id": target["task_id"],
                "branch": self.config.causal_writeback_branch,
                "accuracy": accuracy,
                "pre_writeback_accuracy": target["pre_writeback_accuracy"],
                "accuracy_deficit": max(
                    0.0, target["pre_writeback_accuracy"] - accuracy
                ),
            }
        )

    def _retrieve_baseline_candidates(
        self,
        learner: TorchvisionPromptLearner,
        cache: SemanticPromptCache,
        context: RetrievalContext,
        round_id: int,
        *,
        mode_override: str | None = None,
    ) -> tuple[RetrievalResult, ...]:
        """Apply each adapted baseline's candidate ordering without gate data."""

        decision_mode = mode_override or self.config.mode
        canonical_mode = canonical_baseline_mode(decision_mode)
        if canonical_mode == "powder_centralized":
            raise RuntimeError("Powder uses the centralized aggregation path")
        if (
            is_native_baseline_mode(decision_mode)
            and canonical_mode != "cached_prompt_lru"
        ):
            packets = list(
                self._native_direct_contact_packets[learner.agent_id].values()
            )
        elif canonical_mode == "pick_a_back_prompt":
            packets.sort(
                key=lambda packet: (
                    -method_scores.get(packet.packet_id, float("-inf")),
                    packet.packet_id,
                )
            )
        else:
            packets = [
                packet
                for packet in cache.values()
                if packet.source_agent_id != learner.agent_id
            ]
        decision = learner.baseline_decision_for_packets(
            packets, int(context.task_id), mode_override=mode_override
        )
        method_scores = decision.selection_score_map
        if canonical_mode in {"fedavg_prompt", "fedprox_prompt"}:
            packets.sort(
                key=lambda packet: (
                    -packet.created_round,
                    -packet.version,
                    packet.packet_id,
                )
            )
        elif canonical_mode == "cached_prompt_lru":
            packets.sort(
                key=lambda packet: (
                    -cache.recency(packet),
                    -packet.version,
                    packet.packet_id,
                )
            )
        else:
            packets.sort(
                key=lambda packet: (
                    -method_scores.get(packet.packet_id, -2.0),
                    -packet.created_round,
                    packet.packet_id,
                )
            )
        selected = (
            packets[:1]
            if canonical_mode == "pick_a_back_prompt"
            else packets[
                : (
                    self.config.stress_candidate_count
                    if self.config.stress_scenario != "none"
                    and round_id == self.config.stress_shock_round
                    and learner.agent_id in self.config.stress_receiver_agents
                    else self.config.retrieval_top_k
                )
            ]
        )
        return tuple(
            RetrievalResult(
                packet=packet,
                rank=rank,
                score=cache.retrieval_score(packet, context, round_id),
            )
            for rank, packet in enumerate(selected, start=1)
        )

    def _retrieve_round(self, round_id: int) -> None:
        if is_centralized_baseline_mode(self.config.mode):
            self._prepare_powder_round(round_id)
            return
        native_lru_repair = bool(
            self.vnext_policy is not None
            and self.vnext_policy.proposal_source == "native_lru"
        )
        if self.descriptor_pull_enabled or native_lru_repair:
            self._retrieve_round_receiver_guided(round_id)
            return
        for learner, cache in zip(self.learners, self.caches):
            context = learner.current_training_context(round_id)
            self._counters["retrieval_attempt_count"] += 1
            if self.config.mode in BASELINE_MODES:
                results = self._retrieve_baseline_candidates(
                    learner, cache, context, round_id
                )
            else:
                results = cache.retrieve(
                    context,
                    self.config.retrieval_top_k,
                    round_id,
                    exclude_source_id=learner.agent_id,
                )
            self._counters["retrieved_packet_count"] += len(results)
            if not results:
                learner.clear_active_remote_state()
                continue
            if self._v2_schema:
                gate_result = None
                if self.config.mode in BASELINE_MODES:
                    learner.use_baseline_retrieved(results, round_id)
                elif self.training_utility_gate_enabled:
                    gate_result = learner.utility_gate(
                        results,
                        int(context.task_id),
                        mutate_training_state=True,
                    )
                else:
                    learner.use_retrieved(results, round_id)
                audit_result = learner.audit_training_bundle(
                    results,
                    int(context.task_id),
                    dict(learner._active_remote_weights),
                )
                self._record_v2_calibration_audit(
                    round_id,
                    learner,
                    context,
                    results,
                    audit_result,
                    source_by_id={
                        result.packet.packet_id: (
                            "current_direct_contact"
                            if is_native_baseline_mode(self.config.mode)
                            and canonical_baseline_mode(self.config.mode)
                            != "cached_prompt_lru"
                            else "persistent_lru_cache"
                        )
                        for result in results
                    },
                    gate_result=gate_result,
                )
                if is_native_baseline_mode(self.config.mode):
                    if learner.commit_native_baseline_writeback():
                        self._counters["baseline_persistent_writeback_count"] += 1
                        self._counters[
                            "baseline_persistent_writeback_packet_count"
                        ] += learner.last_baseline_writeback_packet_count
                if self.config.mode in BASELINE_MODES and (
                    is_legacy_baseline_mode(self.config.mode)
                    or canonical_baseline_mode(self.config.mode) == "cached_prompt_lru"
                ):
                    cache.mark_used(
                        [
                            result.packet.packet_id
                            for result in results
                            if learner._active_remote_weights.get(
                                result.packet.packet_id, 0.0
                            )
                            > 0.0
                        ],
                        round_id,
                    )
                continue
            uses = learner.use_retrieved(results, round_id)
            uses_by_id = {item.packet_id: item for item in uses}
            for result in results:
                packet = result.packet
                use = uses_by_id[packet.packet_id]
                self._counters["retrieval_hit_count"] += int(use.relevant)
                self._counters["retrieval_use_count"] += int(use.used)
                self._counters["multi_hop_use_count"] += int(
                    use.used and packet.hops >= 2
                )
                stale_counter = (
                    "stale_used_count"
                    if self._v2_schema
                    else "stale_but_useful_use_count"
                )
                self._counters[stale_counter] += int(
                    use.used
                    and round_id - packet.created_round
                    >= self.config.task_duration_rounds
                )
                score = result.score
                self.retrieval_events.append(
                    {
                        "round": round_id,
                        "agent_id": learner.agent_id,
                        "context_task_id": context.task_id,
                        "context_class_support": ";".join(
                            str(value) for value in context.class_support
                        ),
                        "context_origin": context.origin,
                        "packet_id": packet.packet_id,
                        "source_agent_id": packet.source_agent_id,
                        "packet_task_id": packet.task_id,
                        "packet_class_support": ";".join(
                            str(value) for value in packet.class_support
                        ),
                        "hops": packet.hops,
                        "rank": result.rank,
                        "relevant_hit": use.relevant,
                        "used": use.used,
                        "routing_weight": learner._active_remote_weights.get(
                            packet.packet_id, 0.0
                        ),
                        "proxy_gain": "",
                        "score_total": score.total,
                        **score.to_dict(),
                    }
                )

    def _record_v2_calibration_audit(
        self,
        round_id: int,
        learner: TorchvisionPromptLearner,
        context: RetrievalContext,
        results: Sequence[RetrievalResult],
        audit_result: CalibrationAuditResult,
        *,
        source_by_id: dict[str, str],
        gate_result: CalibrationAuditResult | None = None,
        veto_decision: BundleVetoDecision | None = None,
    ) -> None:
        if audit_result.data_role != "audit_validation":
            raise RuntimeError("Paper safety audit must use audit_validation")
        if gate_result is not None and gate_result.data_role != "gate_calibration":
            raise RuntimeError("Receiver gate must use gate_calibration")
        audit_by_id = {item.packet_id: item for item in audit_result.candidates}
        result_ids = tuple(result.packet.packet_id for result in results)
        if set(audit_by_id) != set(result_ids):
            raise RuntimeError("Independent audit candidates do not match retrieval")
        gate_by_id = (
            {item.packet_id: item for item in gate_result.candidates}
            if gate_result is not None
            else {}
        )
        if gate_result is not None and set(gate_by_id) != set(result_ids):
            raise RuntimeError("Gate candidates do not match retrieval")

        self._independent_audit_wall_time_sec += audit_result.wall_time_sec
        self._counters["independent_audit_evaluated_example_count"] += (
            audit_result.calibration_examples
        )
        self._counters["independent_audit_bundle_count"] += 1
        audit_bundle = audit_result.bundle
        if audit_bundle.nonempty:
            self._counters["independent_audit_nonempty_bundle_count"] += 1
            self._independent_audit_bundle_gain_sum += audit_bundle.final_bundle_gain
        if audit_bundle.harmful:
            self._counters["independent_audit_harmful_bundle_count"] += 1
            harm_magnitude = abs(audit_bundle.final_bundle_gain)
            self._independent_audit_bundle_harm_magnitude_sum += harm_magnitude
            self._independent_audit_bundle_normalized_harm_sum += (
                harm_magnitude / max(abs(audit_bundle.local_loss), 1e-12)
            )

        if gate_result is not None:
            self._gate_wall_time_sec += gate_result.wall_time_sec
            self._counters["gate_evaluated_example_count"] += (
                gate_result.calibration_examples
            )
            self._counters["vnext_historical_gate_evaluated_example_count"] += (
                gate_result.historical_calibration_examples
            )
            self._counters["gate_bundle_evaluated_count"] += 1
            self._counters["gate_nonempty_bundle_count"] += int(
                gate_result.bundle.nonempty
            )
            self._counters["gate_bundle_fallback_count"] += int(
                gate_result.bundle.fallback_applied
            )
            if gate_result.bundle.nonempty:
                self._gate_final_bundle_gain_sum += gate_result.bundle.final_bundle_gain

        for result in results:
            packet = result.packet
            audit = audit_by_id[packet.packet_id]
            gate = gate_by_id.get(packet.packet_id)
            used = audit.method_used_for_training
            harmful_avoided = audit.harmful and not used
            self._counters["retrieval_hit_count"] += int(audit.relevant)
            self._counters["retrieval_use_count"] += int(used)
            self._counters["multi_hop_use_count"] += int(used and packet.hops >= 2)
            stale = round_id - packet.created_round >= self.config.task_duration_rounds
            self._counters["stale_used_count"] += int(used and stale)
            self._counters["useful_stale_prompt_count"] += int(
                used and stale and audit.counterfactual_gain > 0.0
            )
            self._counters["transient_prompt_use_count"] += int(
                used and source_by_id.get(packet.packet_id) == "transient_ttl1"
            )
            self._counters["independent_audit_candidate_count"] += 1
            self._independent_audit_candidate_gain_sum += audit.counterfactual_gain
            if used:
                self._counters["independent_audit_method_used_candidate_count"] += 1
                self._independent_audit_method_used_candidate_gain_sum += (
                    audit.counterfactual_gain
                )
            if audit.harmful:
                self._counters["independent_audit_harmful_candidate_count"] += 1
                self._independent_audit_candidate_harm_magnitude_sum += abs(
                    audit.counterfactual_gain
                )
                if used:
                    self._counters["independent_audit_harmful_used_count"] += 1
                    self._independent_audit_harmful_used_magnitude_sum += abs(
                        audit.counterfactual_gain
                    )
                else:
                    self._counters["independent_audit_harmful_avoided_count"] += 1
            if gate is not None:
                self._counters["gate_candidate_evaluated_count"] += 1
                self._counters["gate_individual_pass_count"] += int(
                    bool(gate.individual_gate_passed)
                )
                self._counters["gate_final_used_candidate_count"] += int(
                    gate.method_used_for_training
                )
                self._gate_candidate_gain_sum += gate.counterfactual_gain
                if gate.old_task_risk is not None:
                    self._vnext_old_task_risk_sum += gate.old_task_risk
                if gate.risk_adjusted_utility is not None:
                    self._vnext_risk_adjusted_utility_sum += gate.risk_adjusted_utility
                if gate.soft_risk_quality is not None:
                    self._counters["vnext_soft_candidate_count"] += 1
                    self._vnext_soft_quality_sum += gate.soft_risk_quality
                    self._counters["vnext_soft_hard_reject_count"] += int(
                        bool(gate.soft_hard_rejected)
                    )
                    self._vnext_base_weight_sum += float(
                        gate.persistent_base_weight or 0.0
                    )
                    self._vnext_final_remote_weight_sum += float(
                        gate.persistent_final_remote_weight or 0.0
                    )
                    self._vnext_freshness_sum += float(gate.freshness_weight or 0.0)
                    self._vnext_freshness_count += 1
                    if str(gate.candidate_source).startswith("persistent_cache"):
                        self._counters["vnext_candidate_source_cached_count"] += 1
                        self._counters["vnext_candidate_source_relay_count"] += int(
                            gate.candidate_source == "persistent_cache_relay"
                        )
                    else:
                        self._counters["vnext_candidate_source_current_count"] += 1
                    self._counters["vnext_persistent_selected_count"] += int(
                        bool(gate.persistent_selected)
                    )
                    self._counters["vnext_persistent_rejected_count"] += int(
                        gate.persistent_selected is False
                    )
                    self._counters["vnext_risk_budget_exceeded_count"] += int(
                        gate.persistent_rejection_reason == "risk_budget_exceeded"
                    )

            score = result.score
            self.retrieval_events.append(
                {
                    "round": round_id,
                    "agent_id": learner.agent_id,
                    "context_task_id": context.task_id,
                    "context_class_support": ";".join(
                        str(value) for value in context.class_support
                    ),
                    "context_origin": context.origin,
                    "packet_id": packet.packet_id,
                    "source_agent_id": packet.source_agent_id,
                    "packet_task_id": packet.task_id,
                    "packet_class_support": ";".join(
                        str(value) for value in packet.class_support
                    ),
                    "hops": packet.hops,
                    "rank": result.rank,
                    "relevant_hit": audit.relevant,
                    "used": used,
                    "routing_weight": audit.method_training_weight,
                    "proxy_gain": "",
                    "score_total": score.total,
                    **score.to_dict(),
                    "source_tier": source_by_id.get(packet.packet_id, "persistent"),
                    "gate_data_role": (
                        gate_result.data_role if gate_result is not None else ""
                    ),
                    "gate_local_loss": gate.local_loss if gate is not None else "",
                    "gate_candidate_loss": (
                        gate.candidate_loss if gate is not None else ""
                    ),
                    "gate_candidate_gain": (
                        gate.counterfactual_gain if gate is not None else ""
                    ),
                    "gate_individual_passed": (
                        gate.individual_gate_passed if gate is not None else ""
                    ),
                    "gate_raw_weight": gate.gate_raw_weight if gate is not None else "",
                    "audit_data_role": audit_result.data_role,
                    "audit_local_loss": audit.local_loss,
                    "audit_candidate_loss": audit.candidate_loss,
                    "independent_audit_gain": audit.counterfactual_gain,
                    "independent_audit_harmful": audit.harmful,
                    "method_used_for_training": used,
                    "method_training_weight": audit.method_training_weight,
                    "harmful_use_avoided": harmful_avoided,
                    "method_selection_score": learner._active_selection_scores.get(
                        packet.packet_id, ""
                    ),
                    "method_selection_rule": learner._active_selection_rule,
                    "training_fusion_kind": learner._active_fusion_kind,
                    "local_prompt_weight": learner._active_local_weight,
                    "compatibility_score": (
                        gate.compatibility_score if gate is not None else ""
                    ),
                    "old_task_risk": (gate.old_task_risk if gate is not None else ""),
                    "risk_adjusted_utility": (
                        gate.risk_adjusted_utility if gate is not None else ""
                    ),
                    "soft_risk_quality": (
                        gate.soft_risk_quality if gate is not None else ""
                    ),
                    "soft_hard_rejected": (
                        gate.soft_hard_rejected if gate is not None else ""
                    ),
                    "persistent_base_weight": (
                        gate.persistent_base_weight if gate is not None else ""
                    ),
                    "persistent_final_remote_weight": (
                        gate.persistent_final_remote_weight if gate is not None else ""
                    ),
                    "candidate_source": (
                        gate.candidate_source if gate is not None else ""
                    ),
                    "candidate_age": (gate.candidate_age if gate is not None else ""),
                    "candidate_hops": (gate.candidate_hops if gate is not None else ""),
                    "freshness_weight": (
                        gate.freshness_weight if gate is not None else ""
                    ),
                    "persistent_profile": (
                        gate.persistent_profile if gate is not None else ""
                    ),
                    "persistent_selected": (
                        gate.persistent_selected if gate is not None else ""
                    ),
                    "persistent_rejection_reason": (
                        gate.persistent_rejection_reason if gate is not None else ""
                    ),
                    "risk_efficiency_score": (
                        gate.risk_efficiency_score if gate is not None else ""
                    ),
                    "weighted_risk_contribution": (
                        gate.weighted_risk_contribution if gate is not None else ""
                    ),
                    "persistent_local_weight": (
                        gate.persistent_local_weight if gate is not None else ""
                    ),
                    "persistent_remote_mass": (
                        gate.persistent_remote_mass if gate is not None else ""
                    ),
                    "persistent_risk_budget": (
                        gate.persistent_risk_budget if gate is not None else ""
                    ),
                    "bundle_veto_threshold": (
                        veto_decision.threshold if veto_decision is not None else ""
                    ),
                    "bundle_veto_utility": (
                        veto_decision.utility if veto_decision is not None else ""
                    ),
                    "bundle_veto_proposal_present": (
                        veto_decision.proposal_present
                        if veto_decision is not None
                        else ""
                    ),
                    "bundle_veto_passed": (
                        veto_decision.passed if veto_decision is not None else ""
                    ),
                    "bundle_veto_rejected": (
                        veto_decision.rejected if veto_decision is not None else ""
                    ),
                    "proposal_method_used_for_training": (
                        gate.method_used_for_training if gate is not None else ""
                    ),
                    "proposal_training_weight": (
                        gate.method_training_weight if gate is not None else ""
                    ),
                }
            )

        gate_bundle = gate_result.bundle if gate_result is not None else None
        self.bundle_audit_events.append(
            {
                "round": round_id,
                "agent_id": learner.agent_id,
                "mode": self.config.mode,
                "context_task_id": context.task_id,
                "data_role": audit_result.data_role,
                "candidate_count": len(audit_result.candidates),
                "method_used_candidate_count": (
                    audit_bundle.final_used_candidate_count
                ),
                "audit_local_loss": audit_bundle.local_loss,
                "audit_bundle_loss": audit_bundle.final_bundle_loss,
                "independent_audit_bundle_gain": audit_bundle.final_bundle_gain,
                "independent_audit_bundle_nonempty": audit_bundle.nonempty,
                "independent_audit_bundle_harmful": audit_bundle.harmful,
                "independent_audit_bundle_harm_magnitude": (
                    abs(audit_bundle.final_bundle_gain) if audit_bundle.harmful else 0.0
                ),
                "independent_audit_bundle_normalized_harm": (
                    abs(audit_bundle.final_bundle_gain)
                    / max(abs(audit_bundle.local_loss), 1e-12)
                    if audit_bundle.harmful
                    else 0.0
                ),
                "audit_examples": audit_result.calibration_examples,
                "audit_wall_time_sec": audit_result.wall_time_sec,
                "gate_local_loss": gate_bundle.local_loss if gate_bundle else "",
                "gate_initial_bundle_loss": (
                    gate_bundle.initial_bundle_loss if gate_bundle else ""
                ),
                "gate_initial_bundle_gain": (
                    gate_bundle.initial_bundle_gain if gate_bundle else ""
                ),
                "gate_initial_used_candidate_count": (
                    gate_bundle.initial_used_candidate_count if gate_bundle else ""
                ),
                "gate_final_bundle_loss": (
                    gate_bundle.final_bundle_loss if gate_bundle else ""
                ),
                "gate_final_bundle_gain": (
                    gate_bundle.final_bundle_gain if gate_bundle else ""
                ),
                "gate_final_used_candidate_count": (
                    gate_bundle.final_used_candidate_count if gate_bundle else ""
                ),
                "gate_bundle_nonempty": gate_bundle.nonempty if gate_bundle else "",
                "gate_bundle_fallback_applied": (
                    gate_bundle.fallback_applied if gate_bundle else ""
                ),
                "gate_bundle_fallback_reason": (
                    gate_bundle.fallback_reason if gate_bundle else ""
                ),
                "gate_examples": (
                    gate_result.calibration_examples if gate_result else ""
                ),
                "gate_wall_time_sec": gate_result.wall_time_sec if gate_result else "",
                "gate_historical_examples": (
                    gate_result.historical_calibration_examples if gate_result else ""
                ),
                "gate_initial_old_task_risk": (
                    gate_bundle.initial_old_task_risk if gate_bundle else ""
                ),
                "gate_initial_risk_adjusted_utility": (
                    gate_bundle.initial_risk_adjusted_utility if gate_bundle else ""
                ),
                "gate_final_old_task_risk": (
                    gate_bundle.final_old_task_risk if gate_bundle else ""
                ),
                "gate_final_risk_adjusted_utility": (
                    gate_bundle.final_risk_adjusted_utility if gate_bundle else ""
                ),
                "persistent_profile": (
                    gate_bundle.persistent_profile if gate_bundle else ""
                ),
                "persistent_local_weight": (
                    gate_bundle.persistent_local_weight if gate_bundle else ""
                ),
                "persistent_remote_mass": (
                    gate_bundle.persistent_remote_mass if gate_bundle else ""
                ),
                "persistent_risk_budget": (
                    gate_bundle.persistent_risk_budget if gate_bundle else ""
                ),
                "persistent_weighted_risk": (
                    gate_bundle.persistent_weighted_risk if gate_bundle else ""
                ),
                "persistent_selected_count": (
                    gate_bundle.persistent_selected_count if gate_bundle else ""
                ),
                "persistent_rejected_count": (
                    gate_bundle.persistent_rejected_count if gate_bundle else ""
                ),
                "bundle_veto_threshold": (
                    veto_decision.threshold if veto_decision is not None else ""
                ),
                "bundle_veto_utility": (
                    veto_decision.utility if veto_decision is not None else ""
                ),
                "bundle_veto_proposal_present": (
                    veto_decision.proposal_present if veto_decision is not None else ""
                ),
                "bundle_veto_passed": (
                    veto_decision.passed if veto_decision is not None else ""
                ),
                "bundle_veto_rejected": (
                    veto_decision.rejected if veto_decision is not None else ""
                ),
                "proposal_candidate_count": (
                    veto_decision.proposal_candidate_count
                    if veto_decision is not None
                    else ""
                ),
                "proposal_remote_mass": (
                    veto_decision.proposal_remote_mass
                    if veto_decision is not None
                    else ""
                ),
                "applied_candidate_count": audit_bundle.final_used_candidate_count,
                "applied_remote_mass": sum(
                    float(item.method_training_weight)
                    for item in audit_result.candidates
                    if item.method_used_for_training
                ),
            }
        )

    def _record_vnext_bundle_proposal_audit(
        self,
        veto_decision: BundleVetoDecision | None,
        proposal_audit: CalibrationAuditResult | None,
        *,
        reused_applied_audit: bool,
    ) -> dict[str, Any]:
        """Record proposal-only audit without touching primary safety counters."""

        return self._record_proposal_only_audit(
            proposal_present=bool(
                veto_decision is not None and veto_decision.proposal_present
            ),
            proposal_avoided=bool(veto_decision is not None and veto_decision.rejected),
            proposal_audit=proposal_audit,
            reused_applied_audit=reused_applied_audit,
        )

    def _record_proposal_only_audit(
        self,
        *,
        proposal_present: bool,
        proposal_avoided: bool,
        proposal_audit: CalibrationAuditResult | None,
        reused_applied_audit: bool,
    ) -> dict[str, Any]:
        empty = {
            "proposal_audit_data_role": "",
            "proposal_audit_reused_applied": "",
            "proposal_independent_audit_gain": "",
            "proposal_independent_audit_harmful": "",
            "proposal_independent_audit_harm_magnitude": "",
            "proposal_audit_examples": "",
            "proposal_audit_wall_time_sec": "",
            "proposal_audit_additional_wall_time_sec": "",
        }
        if not proposal_present or proposal_audit is None:
            return empty
        if proposal_audit.data_role != "audit_validation":
            raise RuntimeError("Proposal safety audit must use audit_validation")
        bundle = proposal_audit.bundle
        if not bundle.nonempty:
            raise RuntimeError(
                "Nonempty veto proposal produced an empty proposal audit"
            )
        additional_wall_time = (
            0.0 if reused_applied_audit else proposal_audit.wall_time_sec
        )
        harm_magnitude = abs(bundle.final_bundle_gain) if bundle.harmful else 0.0
        avoided = bool(proposal_avoided and bundle.harmful)
        self._counters["vnext_bundle_veto_proposal_audit_count"] += 1
        self._counters["vnext_bundle_veto_proposal_audit_evaluated_example_count"] += (
            proposal_audit.calibration_examples
        )
        self._counters["vnext_bundle_veto_proposal_audit_harmful_count"] += int(
            bundle.harmful
        )
        self._counters["vnext_bundle_veto_proposal_audit_avoided_harmful_count"] += int(
            avoided
        )
        self._vnext_bundle_veto_proposal_audit_gain_sum += bundle.final_bundle_gain
        self._vnext_bundle_veto_proposal_audit_harm_magnitude_sum += harm_magnitude
        if avoided:
            self._vnext_bundle_veto_proposal_audit_avoided_harm_magnitude_sum += (
                harm_magnitude
            )
        self._vnext_bundle_veto_proposal_audit_observed_wall_time_sec += (
            proposal_audit.wall_time_sec
        )
        self._vnext_bundle_veto_proposal_audit_additional_wall_time_sec += (
            additional_wall_time
        )
        return {
            "proposal_audit_data_role": proposal_audit.data_role,
            "proposal_audit_reused_applied": reused_applied_audit,
            "proposal_independent_audit_gain": bundle.final_bundle_gain,
            "proposal_independent_audit_harmful": bundle.harmful,
            "proposal_independent_audit_harm_magnitude": harm_magnitude,
            "proposal_audit_examples": proposal_audit.calibration_examples,
            "proposal_audit_wall_time_sec": proposal_audit.wall_time_sec,
            "proposal_audit_additional_wall_time_sec": additional_wall_time,
        }

    def _retrieve_round_receiver_guided(self, round_id: int) -> None:
        for learner, cache in zip(self.learners, self.caches):
            context = learner.current_training_context(round_id)
            transient_store = self._transient_prompts[learner.agent_id]
            unusable = [
                packet_id
                for packet_id, item in transient_store.items()
                if item.expires_round < round_id
                or item.packet.source_agent_id == learner.agent_id
            ]
            for packet_id in unusable:
                del transient_store[packet_id]

            native_lru_repair = bool(
                self.vnext_policy is not None
                and self.vnext_policy.proposal_source == "native_lru"
            )
            cached_profile = bool(
                self.vnext_policy is not None
                and self.vnext_policy.cached_candidate_source
            )
            soft_profile = bool(
                self.vnext_policy is not None
                and self.vnext_policy.persistent_profile is not None
            )
            if native_lru_repair:
                results = self._retrieve_baseline_candidates(
                    learner,
                    cache,
                    context,
                    round_id,
                    mode_override="cached_prompt_lru",
                )
                source_by_id = {
                    result.packet.packet_id: (
                        "persistent_cache_relay"
                        if result.packet.hops > 1
                        else "persistent_cache_origin"
                    )
                    for result in results
                }
            else:
                candidates = collect_vnext_candidate_pool(
                    tuple(cache.values()),
                    tuple(
                        item.packet
                        for item in transient_store.values()
                        if item.available_round <= round_id <= item.expires_round
                    ),
                    agent_id=learner.agent_id,
                    round_id=round_id,
                    include_cached=(not soft_profile or cached_profile),
                )
                ranked = [
                    (
                        packet,
                        source_tier,
                        cache.retrieval_score(packet, context, round_id),
                    )
                    for packet, source_tier in candidates.values()
                ]
            if not native_lru_repair and self.vnext_policy is not None:
                ranked = [
                    (
                        *item,
                        learner.vnext_compatibility_score(
                            int(context.task_id), item[0]
                        ),
                    )
                    for item in ranked
                ]
                if self.vnext_policy.compatibility_prefilter:
                    rejected = sum(
                        item[3] < self.config.vnext_compatibility_threshold
                        for item in ranked
                    )
                    self._counters["prefilter_rejected_count"] += rejected
                    ranked = [
                        item
                        for item in ranked
                        if item[3] >= self.config.vnext_compatibility_threshold
                    ]
                ranked.sort(
                    key=lambda item: (-item[3], -item[2].total, item[0].packet_id)
                )
                ranked_without_compat = [item[:3] for item in ranked]
            elif not native_lru_repair:
                ranked.sort(key=lambda item: (-item[2].total, item[0].packet_id))
                ranked_without_compat = ranked
            if not native_lru_repair:
                results = tuple(
                    RetrievalResult(packet=packet, rank=rank, score=score)
                    for rank, (packet, _, score) in enumerate(
                        ranked_without_compat[: self.config.retrieval_top_k], start=1
                    )
                )
                source_by_id = {
                    packet.packet_id: source_tier
                    for packet, source_tier, _ in ranked_without_compat[
                        : self.config.retrieval_top_k
                    ]
                }
            self._counters["retrieval_attempt_count"] += 1
            self._counters["retrieved_packet_count"] += len(results)
            if not results:
                learner.clear_active_remote_state()
                continue
            gate_result = None
            repair_decision: BundleRepairDecision | None = None
            if native_lru_repair:
                gate_result, repair_decision = learner.vnext_lru_bundle_repair_gate(
                    results, int(context.task_id)
                )
            elif (
                self.vnext_policy is not None
                and self.vnext_policy.persistent_profile is not None
            ):
                gate_result = learner.vnext_soft_persistent_gate(
                    results,
                    int(context.task_id),
                    round_id,
                    source_by_id=source_by_id,
                    mutate_training_state=True,
                )
                if self.vnext_policy.bundle_repair_strategy is not None:
                    gate_result, repair_decision = learner.apply_vnext_bundle_repair(
                        results, int(context.task_id), gate_result
                    )
            elif self.vnext_policy is not None and self.training_utility_gate_enabled:
                gate_result = learner.vnext_utility_gate(
                    results,
                    int(context.task_id),
                    mutate_training_state=True,
                )
            elif self.vnext_policy is not None:
                learner.use_vnext_retrieved(results, round_id)
            elif self.training_utility_gate_enabled:
                gate_result = learner.utility_gate(
                    results,
                    int(context.task_id),
                    mutate_training_state=True,
                )
            else:
                learner.use_retrieved(results, round_id)
            writeback_local_weight = learner._active_local_weight
            writeback_remote_mass = sum(learner._active_remote_weights.values())
            writeback_adaptive_quality = learner._active_adaptive_quality
            writeback_selected_count = sum(learner._active_candidate_selected.values())
            writeback_rejected_count = sum(
                not value for value in learner._active_candidate_selected.values()
            )
            writeback_weighted_risk = learner._active_cumulative_weighted_risk
            writeback_risk_budget = learner._active_risk_budget
            proposal_weights = (
                repair_decision.proposal.remote_weight_map
                if repair_decision is not None
                else dict(learner._active_remote_weights)
            )
            proposal_fusion_kind = "convex_prompt"
            proposal_local_weight = (
                repair_decision.proposal.local_weight
                if repair_decision is not None
                else learner._active_local_weight
            )
            veto_decision = None
            if (
                gate_result is not None
                and self.vnext_policy is not None
                and self.vnext_policy.bundle_veto_threshold is not None
            ):
                veto_decision = learner.apply_vnext_bundle_veto(gate_result)
                self._counters["vnext_bundle_veto_decision_count"] += 1
                if veto_decision.proposal_present:
                    self._counters["vnext_bundle_veto_proposal_count"] += 1
                    self._counters["vnext_bundle_veto_pass_count"] += int(
                        veto_decision.passed
                    )
                    self._counters["vnext_bundle_veto_reject_count"] += int(
                        veto_decision.rejected
                    )
                    self._vnext_bundle_veto_proposal_remote_mass_sum += (
                        veto_decision.proposal_remote_mass
                    )
            accepted_persistent = [
                result.packet.packet_id
                for result in results
                if (
                    learner._active_remote_weights.get(result.packet.packet_id, 0.0)
                    > 0.0
                    and cache.has_packet(result.packet.packet_id)
                )
            ]
            if self.config.mode in RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES:
                learner.prepare_vnext_persistent_writeback(int(context.task_id))
            applied_candidate_count = sum(
                weight > 0.0 for weight in learner._active_remote_weights.values()
            )
            applied_remote_mass = sum(learner._active_remote_weights.values())
            if veto_decision is not None:
                self._counters["vnext_bundle_veto_applied_candidate_count"] += (
                    applied_candidate_count
                )
                self._vnext_bundle_veto_applied_remote_mass_sum += applied_remote_mass
            if repair_decision is not None:
                self._counters["vnext_bundle_repair_proposal_count"] += 1
                self._counters["vnext_bundle_repair_pass_count"] += int(
                    repair_decision.passed
                )
                self._counters["vnext_bundle_repair_repaired_count"] += int(
                    repair_decision.repaired
                )
                self._counters["vnext_bundle_repair_local_only_count"] += int(
                    repair_decision.local_only_fallback
                )
                self._counters["vnext_bundle_repair_removed_candidate_count"] += len(
                    repair_decision.removed_candidate_ids
                )
                self._counters["vnext_bundle_repair_gate_evaluation_count"] += (
                    repair_decision.additional_gate_evaluation_count
                )
            writeback_current_count = sum(
                source in {"current_contact_persistent", "transient_ttl1"}
                for source in source_by_id.values()
            )
            writeback_cached_count = sum(
                source.startswith("persistent_cache")
                for source in source_by_id.values()
            )
            writeback_relay_count = sum(
                source == "persistent_cache_relay" for source in source_by_id.values()
            )
            audit_result = learner.audit_training_bundle(
                results,
                int(context.task_id),
                dict(learner._active_remote_weights),
            )
            proposal_audit = None
            proposal_audit_reused_applied = False
            if veto_decision is not None and veto_decision.proposal_present:
                if veto_decision.passed:
                    proposal_audit = audit_result
                    proposal_audit_reused_applied = True
                else:
                    proposal_audit = learner.audit_training_bundle(
                        results,
                        int(context.task_id),
                        proposal_weights,
                        fusion_kind=proposal_fusion_kind,
                        local_weight=proposal_local_weight,
                    )
            if repair_decision is not None:
                proposal_changed = bool(
                    repair_decision.repaired or repair_decision.local_only_fallback
                )
                if not proposal_changed:
                    proposal_audit = audit_result
                    proposal_audit_reused_applied = True
                else:
                    proposal_audit = learner.audit_training_bundle(
                        results,
                        int(context.task_id),
                        proposal_weights,
                        fusion_kind=proposal_fusion_kind,
                        local_weight=proposal_local_weight,
                    )
            proposal_audit_fields = self._record_vnext_bundle_proposal_audit(
                veto_decision,
                proposal_audit,
                reused_applied_audit=proposal_audit_reused_applied,
            )
            if repair_decision is not None:
                proposal_audit_fields = self._record_proposal_only_audit(
                    proposal_present=bool(repair_decision.proposal.candidate_ids),
                    proposal_avoided=bool(
                        repair_decision.repaired or repair_decision.local_only_fallback
                    ),
                    proposal_audit=proposal_audit,
                    reused_applied_audit=proposal_audit_reused_applied,
                )
            causal_selected = bool(
                repair_decision is not None
                and self._causal_event_is_target(
                    round_id, learner.agent_id, repair_decision
                )
            )
            causal_pre_state = ""
            causal_pre_accuracy: float | None = None
            guard_applied = repair_decision.applied if repair_decision else None
            guard_changed = bool(
                repair_decision is not None
                and (
                    repair_decision.repaired
                    or repair_decision.local_only_fallback
                )
            )
            if causal_selected and repair_decision is not None:
                causal_pre_state = self._causal_state_sha256(
                    agent_id=learner.agent_id,
                    task_id=int(context.task_id),
                    results=results,
                    proposal=repair_decision.proposal,
                )
                expected = self.config.causal_expected_pre_state_sha256
                if (
                    self.config.causal_writeback_branch == "no_guard"
                    and causal_pre_state != expected
                ):
                    raise RuntimeError(
                        "Causal replay pre-state mismatch: "
                        f"expected={expected}, actual={causal_pre_state}"
                    )
                causal_pre_accuracy = self._evaluate_causal_task(
                    learner, int(context.task_id)
                )
                if self.config.causal_writeback_branch == "no_guard":
                    learner.apply_causal_no_guard_proposal(
                        results,
                        int(context.task_id),
                        repair_decision.proposal,
                    )
                    accepted_persistent = [
                        packet_id
                        for packet_id in repair_decision.proposal.candidate_ids
                        if cache.has_packet(packet_id)
                    ]
                    writeback_local_weight = repair_decision.proposal.local_weight
                    writeback_remote_mass = repair_decision.proposal.remote_mass
                    writeback_selected_count = len(
                        repair_decision.proposal.candidate_ids
                    )
                    writeback_rejected_count = 0
            self._record_v2_calibration_audit(
                round_id,
                learner,
                context,
                results,
                audit_result,
                source_by_id=source_by_id,
                gate_result=gate_result,
                veto_decision=veto_decision,
            )
            writeback_applied = False
            if (
                self.config.mode in RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES
                and learner.commit_vnext_persistent_writeback()
            ):
                writeback_applied = True
                packet_count = learner.last_vnext_persistent_writeback_packet_count
                l2_delta = learner.last_vnext_persistent_writeback_aggregate_l2_delta
                self._counters["vnext_persistent_writeback_count"] += 1
                self._counters["vnext_persistent_writeback_packet_count"] += (
                    packet_count
                )
                self._vnext_persistent_writeback_aggregate_l2_delta_sum += l2_delta
                self.vnext_persistent_writeback_events.append(
                    {
                        "round": round_id,
                        "agent_id": learner.agent_id,
                        "mode": self.config.mode,
                        "task_id": learner.last_vnext_persistent_writeback_task_id,
                        "packet_count": packet_count,
                        "aggregate_l2_delta": l2_delta,
                        "profile": (
                            self.vnext_policy.persistent_profile
                            if self.vnext_policy is not None
                            else None
                        ),
                        "local_weight": writeback_local_weight,
                        "remote_mass": writeback_remote_mass,
                        "adaptive_quality": writeback_adaptive_quality,
                        "selected_count": writeback_selected_count,
                        "rejected_count": writeback_rejected_count,
                        "weighted_risk": writeback_weighted_risk,
                        "risk_budget": (
                            writeback_risk_budget
                            if writeback_risk_budget is not None
                            else ""
                        ),
                        "current_candidate_count": writeback_current_count,
                        "cached_candidate_count": writeback_cached_count,
                        "relay_candidate_count": writeback_relay_count,
                        "writeback_applied": True,
                    }
                )
                if (
                    self.vnext_policy is not None
                    and self.vnext_policy.persistent_profile
                ):
                    self._vnext_adaptive_alpha_sum += writeback_local_weight
                    self._vnext_adaptive_alpha_count += 1
            if causal_selected and repair_decision is not None:
                causal_post_accuracy = self._evaluate_causal_task(
                    learner, int(context.task_id)
                )
                expected = self.config.causal_expected_pre_state_sha256
                self._causal_target = {
                    "round": round_id,
                    "agent_id": learner.agent_id,
                    "task_id": int(context.task_id),
                    "pre_state_sha256": causal_pre_state,
                    "pre_writeback_accuracy": causal_pre_accuracy,
                }
                self.causal_writeback_events.append(
                    {
                        "round": round_id,
                        "agent_id": learner.agent_id,
                        "task_id": int(context.task_id),
                        "branch": self.config.causal_writeback_branch,
                        "stress_scenario": self.config.stress_scenario,
                        "pre_state_sha256": causal_pre_state,
                        "expected_pre_state_sha256": expected,
                        "pre_state_match": (
                            not expected or expected == causal_pre_state
                        ),
                        "proposal_candidate_ids": ";".join(
                            repair_decision.proposal.candidate_ids
                        ),
                        "proposal_remote_weights": json.dumps(
                            repair_decision.proposal.remote_weights,
                            separators=(",", ":"),
                        ),
                        "proposal_remote_mass": repair_decision.proposal.remote_mass,
                        "proposal_gain": repair_decision.proposal.gain,
                        "proposal_old_task_risk": (
                            repair_decision.proposal.old_task_risk
                        ),
                        "guard_applied_candidate_ids": (
                            ";".join(guard_applied.candidate_ids)
                            if guard_applied is not None
                            else ""
                        ),
                        "guard_applied_remote_weights": json.dumps(
                            guard_applied.remote_weights
                            if guard_applied is not None
                            else (),
                            separators=(",", ":"),
                        ),
                        "guard_applied_remote_mass": (
                            guard_applied.remote_mass
                            if guard_applied is not None
                            else 0.0
                        ),
                        "guard_changed_proposal": guard_changed,
                        "selected_as_causal_target": True,
                        "pre_writeback_accuracy": causal_pre_accuracy,
                        "post_writeback_accuracy": causal_post_accuracy,
                        "immediate_accuracy_drop": (
                            float(causal_pre_accuracy) - causal_post_accuracy
                        ),
                    }
                )
            if veto_decision is not None:
                self.vnext_bundle_veto_events.append(
                    {
                        "round": round_id,
                        "agent_id": learner.agent_id,
                        "mode": self.config.mode,
                        "task_id": int(context.task_id),
                        "threshold": veto_decision.threshold,
                        "utility": veto_decision.utility,
                        "proposal_present": veto_decision.proposal_present,
                        "passed": veto_decision.passed,
                        "rejected": veto_decision.rejected,
                        "proposal_candidate_count": (
                            veto_decision.proposal_candidate_count
                        ),
                        "proposal_remote_mass": veto_decision.proposal_remote_mass,
                        "applied_candidate_count": applied_candidate_count,
                        "applied_remote_mass": applied_remote_mass,
                        "writeback_applied": writeback_applied,
                        **proposal_audit_fields,
                    }
                )
            if repair_decision is not None:
                applied = repair_decision.applied
                self.vnext_bundle_repair_events.append(
                    {
                        "round": round_id,
                        "agent_id": learner.agent_id,
                        "mode": self.config.mode,
                        "task_id": int(context.task_id),
                        "proposal_source": self.vnext_policy.proposal_source,
                        "strategy": repair_decision.strategy,
                        "acceptance_policy": (
                            self.vnext_policy.bundle_acceptance_policy
                        ),
                        "threshold": repair_decision.threshold,
                        "current_gain_floor": (
                            self.config.vnext_guard_current_gain_floor
                        ),
                        "old_task_risk_budget": (
                            self.config.vnext_guard_old_task_risk_budget
                        ),
                        "gain_risk_credit": (self.config.vnext_guard_gain_risk_credit),
                        "proposal_candidate_count": len(
                            repair_decision.proposal.candidate_ids
                        ),
                        "proposal_candidate_ids": ";".join(
                            repair_decision.proposal.candidate_ids
                        ),
                        "proposal_remote_mass": repair_decision.proposal.remote_mass,
                        "proposal_gain": repair_decision.proposal.gain,
                        "proposal_old_task_risk": (
                            repair_decision.proposal.old_task_risk
                        ),
                        "proposal_utility": repair_decision.proposal.utility,
                        "applied_candidate_count": (
                            len(applied.candidate_ids) if applied is not None else 0
                        ),
                        "applied_candidate_ids": (
                            ";".join(applied.candidate_ids)
                            if applied is not None
                            else ""
                        ),
                        "applied_remote_mass": (
                            applied.remote_mass if applied is not None else 0.0
                        ),
                        "applied_gain": (applied.gain if applied is not None else 0.0),
                        "applied_old_task_risk": (
                            applied.old_task_risk if applied is not None else 0.0
                        ),
                        "applied_utility": (
                            applied.utility if applied is not None else 0.0
                        ),
                        "removed_candidate_ids": ";".join(
                            repair_decision.removed_candidate_ids
                        ),
                        "removed_candidate_count": len(
                            repair_decision.removed_candidate_ids
                        ),
                        "chosen_scale": repair_decision.chosen_scale,
                        "repair_depth": repair_decision.repair_depth,
                        "gate_evaluation_count": (
                            repair_decision.additional_gate_evaluation_count
                        ),
                        "passed": repair_decision.passed,
                        "repaired": repair_decision.repaired,
                        "local_only_fallback": (repair_decision.local_only_fallback),
                        "reason": repair_decision.reason,
                        "writeback_applied": writeback_applied,
                        **proposal_audit_fields,
                    }
                )
            cache.mark_used(accepted_persistent, round_id)
            consumed = [
                packet_id
                for packet_id, item in transient_store.items()
                if item.expires_round <= round_id
            ]
            for packet_id in consumed:
                del transient_store[packet_id]

    def _admit_local_packets(self, round_id: int) -> None:
        for learner, cache in zip(self.learners, self.caches):
            context = learner.current_training_context(round_id)
            packet = learner.train_round(round_id)
            self.training_wall_time_sec += learner.last_train_wall_time_sec
            self._fedprox_penalty_sum += learner.last_train_proximal_penalty
            self._classifier_anchor_penalty_sum += (
                learner.last_classifier_anchor_penalty
            )
            self._classifier_anchored_row_observation_sum += (
                learner.last_classifier_anchored_row_count
            )
            if packet is None:
                continue
            if packet.total_bytes > self.config.max_packet_bytes:
                raise ValueError(
                    f"Generated packet {packet.packet_id} exceeds max_packet_bytes"
                )
            decision = cache.admit(packet, context, round_id)
            self.cache_events.append(
                {
                    "round": round_id,
                    "agent_id": learner.agent_id,
                    "event_origin": "local_training",
                    "sender_id": learner.agent_id,
                    "packet_id": packet.packet_id,
                    "source_agent_id": packet.source_agent_id,
                    "task_id": packet.task_id,
                    "version": packet.version,
                    "admitted": decision.admitted,
                    "reason": decision.reason,
                    "evicted_packet_ids": ";".join(decision.evicted_packet_ids),
                    "score_total": decision.score.total
                    if decision.score is not None
                    else "",
                    "byte_priority": decision.score.byte_priority
                    if decision.score is not None
                    else "",
                }
            )
            self._origin_packets.add(packet.packet_id)
            self._origin_lineages.add(packet.lineage_key)

    def _record_receiver_guided_exchange(
        self, round_id: int, result: ReceiverGuidedExchangeResult
    ) -> None:
        self._counters["directed_contact_count"] += 1
        self._counters["communication_bytes"] += result.total_bytes
        manifest_bytes = (
            result.manifest_metadata_bytes
            + result.manifest_key_bytes
            + result.manifest_update_signature_bytes
        )
        self._counters["inventory_bytes"] += manifest_bytes
        self._counters["manifest_metadata_bytes"] += result.manifest_metadata_bytes
        self._counters["manifest_key_bytes"] += result.manifest_key_bytes
        self._counters["manifest_update_signature_bytes"] += (
            result.manifest_update_signature_bytes
        )
        self._counters["request_bytes"] += result.request_bytes
        self._counters["packet_payload_bytes"] += result.prompt_payload_bytes
        self._counters["prompt_payload_bytes"] += result.prompt_payload_bytes
        self._counters["key_payload_bytes"] += result.manifest_key_bytes
        self._counters["update_signature_bytes"] += (
            result.manifest_update_signature_bytes
        )
        self._counters["packet_metadata_bytes"] += (
            result.manifest_metadata_bytes + result.request_bytes
        )
        self._counters["descriptor_count"] += result.descriptor_count
        self._counters["requested_prompt_count"] += result.requested_count
        self._counters["use_now_requested_count"] += result.use_now_requested_count
        self._counters["cache_for_relay_count"] += result.cache_for_relay_count
        self._counters["transmitted_packet_count"] += result.requested_count
        self._counters["admitted_packet_count"] += result.admitted_count
        self._counters["skipped_hop_limit_count"] += result.skipped_hop_limit_count
        self._counters["skipped_min_age_count"] += result.skipped_min_age_count
        self._counters["skipped_min_age_bytes"] += result.skipped_min_age_bytes
        self._counters["eligible_candidate_count"] += result.eligible_candidate_count
        self._counters["prefilter_rejected_count"] += result.prefilter_rejected_count
        self._counters["skipped_byte_budget_count"] += result.skipped_byte_budget_count
        self._counters["skipped_byte_budget_bytes"] += (
            result.skipped_byte_budget_prompt_bytes
        )
        self._counters["preview_actual_mismatch_count"] += int(
            not result.preview_actual_match
        )
        if not result.transmissions:
            self.transfer_events.append(
                {
                    "round": round_id,
                    "sender_id": result.sender_id,
                    "receiver_id": result.receiver_id,
                    "inventory_bytes": manifest_bytes,
                    "contact_total_bytes": result.total_bytes,
                    "communication_bytes_charged": result.total_bytes,
                    "minimum_transmission_packet_age_rounds": (
                        result.minimum_packet_age_rounds
                    ),
                    "packet_age_rounds": "",
                    "skipped_hop_limit_count": result.skipped_hop_limit_count,
                    "skipped_min_age_count": result.skipped_min_age_count,
                    "skipped_min_age_bytes": result.skipped_min_age_bytes,
                    "skipped_byte_budget_count": result.skipped_byte_budget_count,
                    "skipped_byte_budget_bytes": (
                        result.skipped_byte_budget_prompt_bytes
                    ),
                    "protocol": "receiver_guided_descriptor_pull_v1",
                    "manifest_metadata_bytes": result.manifest_metadata_bytes,
                    "manifest_key_bytes": result.manifest_key_bytes,
                    "manifest_update_signature_bytes": (
                        result.manifest_update_signature_bytes
                    ),
                    "request_bytes": result.request_bytes,
                    "descriptor_count": result.descriptor_count,
                    "eligible_candidate_count": result.eligible_candidate_count,
                    "requested_count": 0,
                    "preview_actual_match": result.preview_actual_match,
                    "prefilter_rejected_count": result.prefilter_rejected_count,
                    "packet_id": "",
                    "admitted": False,
                    "admission_reason": "no_prompt_requested",
                }
            )
            return
        for index, transmission in enumerate(result.transmissions):
            packet = transmission.packet
            packet_age = round_id - packet.created_round
            self._transmitted_packet_ages.append(packet_age)
            self._counters["transmitted_packet_age_sum"] += packet_age
            actual = transmission.actual_admission
            admitted = bool(actual and actual.admitted)
            if packet.hops >= 2:
                self._counters["multi_hop_delivery_count"] += 1
            if (
                result.receiver_id != packet.source_agent_id
                and (packet.packet_id, result.receiver_id) not in self._first_reach
            ):
                self._first_reach[(packet.packet_id, result.receiver_id)] = (
                    round_id - packet.created_round
                )
            if transmission.use_now_requested:
                available_round = round_id
                self._transient_prompts[result.receiver_id][packet.packet_id] = (
                    TransientPrompt(
                        packet=packet,
                        available_round=available_round,
                        expires_round=(
                            available_round + self.config.transient_ttl_rounds - 1
                        ),
                    )
                )
            self.transfer_events.append(
                {
                    "round": round_id,
                    "sender_id": result.sender_id,
                    "receiver_id": result.receiver_id,
                    "inventory_bytes": manifest_bytes if index == 0 else 0,
                    "contact_total_bytes": result.total_bytes,
                    "communication_bytes_charged": (
                        result.total_bytes if index == 0 else 0
                    ),
                    "minimum_transmission_packet_age_rounds": (
                        result.minimum_packet_age_rounds
                    ),
                    "packet_age_rounds": packet_age,
                    "skipped_hop_limit_count": (
                        result.skipped_hop_limit_count if index == 0 else 0
                    ),
                    "skipped_min_age_count": (
                        result.skipped_min_age_count if index == 0 else 0
                    ),
                    "skipped_min_age_bytes": (
                        result.skipped_min_age_bytes if index == 0 else 0
                    ),
                    "eligible_candidate_count": (
                        result.eligible_candidate_count if index == 0 else 0
                    ),
                    "skipped_byte_budget_count": (
                        result.skipped_byte_budget_count if index == 0 else 0
                    ),
                    "skipped_byte_budget_bytes": (
                        result.skipped_byte_budget_prompt_bytes if index == 0 else 0
                    ),
                    "packet_id": packet.packet_id,
                    "source_agent_id": packet.source_agent_id,
                    "task_id": packet.task_id,
                    "version": packet.version,
                    "hops": packet.hops,
                    "payload_bytes": packet.prompt.nbytes,
                    "prompt_payload_bytes": packet.prompt.nbytes,
                    "key_payload_bytes": 0,
                    "update_signature_bytes": packet.update_signature_bytes,
                    "metadata_bytes": 0,
                    "admitted": admitted,
                    "admission_reason": (
                        actual.reason if actual is not None else "transient_only"
                    ),
                    "evicted_packet_ids": (
                        ";".join(actual.evicted_packet_ids)
                        if actual is not None
                        else ""
                    ),
                    # Receiver-private ranking, gate, and audit values are never
                    # serialized into the transfer artifact.
                    "score_total": "",
                    "coverage_gain": "",
                    "query_alignment": "",
                    "novelty": "",
                    "source_diversity": "",
                    "age_penalty": "",
                    "hop_penalty": "",
                    "byte_priority": "",
                    "protocol": "receiver_guided_descriptor_pull_v1",
                    "manifest_metadata_bytes": (
                        result.manifest_metadata_bytes if index == 0 else 0
                    ),
                    "manifest_key_bytes": (
                        result.manifest_key_bytes if index == 0 else 0
                    ),
                    "manifest_update_signature_bytes": (
                        result.manifest_update_signature_bytes if index == 0 else 0
                    ),
                    "request_bytes": result.request_bytes if index == 0 else 0,
                    "descriptor_count": result.descriptor_count if index == 0 else 0,
                    "requested_count": result.requested_count if index == 0 else 0,
                    "use_now_requested": transmission.use_now_requested,
                    "cache_for_relay": transmission.cache_for_relay,
                    "preview_admitted": transmission.preview_admission.admitted,
                    "preview_actual_match": result.preview_actual_match,
                    "prefilter_rejected_count": (
                        result.prefilter_rejected_count if index == 0 else 0
                    ),
                }
            )
            if actual is not None:
                self.cache_events.append(
                    {
                        "round": round_id,
                        "agent_id": result.receiver_id,
                        "event_origin": "receiver_guided_persistent",
                        "sender_id": result.sender_id,
                        "packet_id": packet.packet_id,
                        "source_agent_id": packet.source_agent_id,
                        "task_id": packet.task_id,
                        "version": packet.version,
                        "admitted": actual.admitted,
                        "reason": actual.reason,
                        "evicted_packet_ids": ";".join(actual.evicted_packet_ids),
                        "score_total": (
                            actual.score.total if actual.score is not None else ""
                        ),
                        "byte_priority": (
                            actual.score.byte_priority
                            if actual.score is not None
                            else ""
                        ),
                    }
                )

    def _exchange_round(self, round_id: int) -> None:
        if is_centralized_baseline_mode(self.config.mode):
            return
        if not self.descriptor_pull_enabled:
            if (
                is_native_baseline_mode(self.config.mode)
                and canonical_baseline_mode(self.config.mode) != "cached_prompt_lru"
            ):
                self._exchange_native_direct_contact_round(round_id)
                return
            event_start = len(self.transfer_events)
            super()._exchange_round(round_id)
            if self._v2_schema:
                for event in self.transfer_events[event_start:]:
                    event["protocol"] = (
                        "none_local_only"
                        if self.config.mode == "local_only"
                        else "adapted_contact_prompt_push_v1"
                        if self.config.mode in BASELINE_MODES
                        or (
                            self.vnext_policy is not None
                            and self.vnext_policy.proposal_source == "native_lru"
                        )
                        else "legacy_receiver_inventory_push_v1"
                    )
            return
        sender_snapshots = [cache.snapshot() for cache in self.caches]
        for left, right in self.trace.contacts[round_id]:
            for sender, receiver in ((left, right), (right, left)):
                result = receiver_guided_exchange_one_way(
                    sender_cache=sender_snapshots[sender],
                    receiver_cache=self.caches[receiver],
                    receiver_context=self.learners[receiver].current_training_context(
                        round_id
                    ),
                    current_round=round_id,
                    byte_budget=self.config.contact_byte_budget,
                    request_top_k=(
                        self.config.vnext_request_top_k
                        if self.vnext_policy is not None
                        else self.config.receiver_request_top_k
                    ),
                    allow_relay=self.allow_relay,
                    max_hops=self.config.max_hops,
                    descriptor_compatibility=(
                        self.learners[receiver].vnext_descriptor_scorer(round_id)
                        if self.vnext_policy is not None
                        and self.vnext_policy.compatibility_prefilter
                        else None
                    ),
                    compatibility_threshold=self.config.vnext_compatibility_threshold,
                    minimum_packet_age_rounds=(
                        self._stress_minimum_packet_age(
                            round_id, sender, receiver
                        )
                    ),
                )
                self._record_receiver_guided_exchange(round_id, result)

    def _exchange_native_direct_contact_round(self, round_id: int) -> None:
        """Transfer direct packets for one round without persistent remote cache."""

        self._native_direct_contact_packets = [
            {} for _ in range(self.config.num_agents)
        ]
        sender_snapshots = [cache.snapshot() for cache in self.caches]
        for left, right in self.trace.contacts[round_id]:
            for sender, receiver in ((left, right), (right, left)):
                result = exchange_one_way(
                    sender_cache=sender_snapshots[sender],
                    receiver_cache=self.caches[receiver].snapshot(),
                    receiver_context=self.learners[receiver].current_training_context(
                        round_id
                    ),
                    current_round=round_id,
                    byte_budget=self.config.contact_byte_budget,
                    allow_relay=False,
                    max_hops=self.config.max_hops,
                    transmission_policy=self.transmission_policy,
                    minimum_packet_age_rounds=(
                        self._stress_minimum_packet_age(
                            round_id, sender, receiver
                        )
                    ),
                )
                self._record_exchange(round_id, result)
                for transmission in result.transmissions:
                    if not transmission.admission.admitted:
                        continue
                    packet = transmission.packet
                    self._native_direct_contact_packets[receiver][packet.packet_id] = (
                        packet
                    )
                for event in self.transfer_events:
                    if (
                        event.get("round") == round_id
                        and event.get("sender_id") == sender
                        and event.get("receiver_id") == receiver
                    ):
                        event["protocol"] = "native_direct_contact_prompt_push_v1"

    def _record_powder_prompt_transfer(
        self,
        *,
        round_id: int,
        sender_id: int,
        receiver_id: int,
        task_id: int,
        version: int,
        prompt: np.ndarray,
        direction: str,
    ) -> None:
        payload_bytes = int(np.asarray(prompt, dtype=np.float32).nbytes)
        self._counters["communication_bytes"] += payload_bytes
        self._counters["packet_payload_bytes"] += payload_bytes
        self._counters["prompt_payload_bytes"] += payload_bytes
        self._counters["transmitted_packet_count"] += 1
        self._counters["admitted_packet_count"] += int(direction == "download")
        self.transfer_events.append(
            {
                "round": round_id,
                "sender_id": sender_id,
                "receiver_id": receiver_id,
                "inventory_bytes": 0,
                "contact_total_bytes": payload_bytes,
                "communication_bytes_charged": payload_bytes,
                "packet_id": (
                    f"powder:{direction}:task_{task_id}:v{version}:"
                    f"{sender_id}->{receiver_id}"
                ),
                "source_agent_id": sender_id,
                "task_id": task_id,
                "version": version,
                "hops": 0,
                "payload_bytes": payload_bytes,
                "prompt_payload_bytes": payload_bytes,
                "key_payload_bytes": 0,
                "update_signature_bytes": 0,
                "metadata_bytes": 0,
                "admitted": direction == "download",
                "admission_reason": "central_server_broadcast"
                if direction == "download"
                else "central_server_upload",
                "protocol": "powder_centralized_task_prompt_v1",
            }
        )

    def _prepare_powder_round(self, round_id: int) -> None:
        """Load a previously aggregated task prompt when a client enters that task."""

        for learner in self.learners:
            learner.clear_active_remote_state()
            task_id = learner.task_at_round(round_id)
            version = self._powder_global_versions.get(task_id, 0)
            if version <= self._powder_synced_versions[learner.agent_id].get(
                task_id, 0
            ):
                continue
            prompt = self._powder_global_prompts[task_id]
            learner.apply_centralized_prompt(task_id, prompt)
            self._powder_synced_versions[learner.agent_id][task_id] = version
            self._record_powder_prompt_transfer(
                round_id=round_id,
                sender_id=-1,
                receiver_id=learner.agent_id,
                task_id=task_id,
                version=version,
                prompt=prompt,
                direction="download",
            )

    def _aggregate_powder_round(self, round_id: int) -> None:
        """Aggregate matching task prompts on a central server after local training."""

        participants_by_task: dict[int, list[TorchvisionPromptLearner]] = {}
        for learner in self.learners:
            task_id = learner.task_at_round(round_id)
            participants_by_task.setdefault(task_id, []).append(learner)
        for task_id, participants in sorted(participants_by_task.items()):
            version = self._powder_global_versions.get(task_id, 0) + 1
            for learner in participants:
                prompt = learner.prompt_snapshot(task_id)
                example_count = max(1, len(learner.train_datasets[task_id]))
                self._powder_client_prompt_submissions[(learner.agent_id, task_id)] = (
                    prompt.copy(),
                    example_count,
                )
                self._record_powder_prompt_transfer(
                    round_id=round_id,
                    sender_id=learner.agent_id,
                    receiver_id=-1,
                    task_id=task_id,
                    version=version,
                    prompt=prompt,
                    direction="upload",
                )
            submissions = [
                (agent_id, prompt, example_count)
                for (agent_id, submitted_task_id), (
                    prompt,
                    example_count,
                ) in self._powder_client_prompt_submissions.items()
                if submitted_task_id == task_id
            ]
            submissions.sort(key=lambda item: item[0])
            counts = np.asarray(
                [example_count for _, _, example_count in submissions],
                dtype=np.float64,
            )
            weights = counts / counts.sum()
            aggregate = np.zeros_like(submissions[0][1], dtype=np.float32)
            for (_, prompt, _), weight in zip(submissions, weights):
                aggregate += prompt * np.float32(weight)
            self._powder_global_prompts[task_id] = aggregate.copy()
            self._powder_global_versions[task_id] = version
            for learner in participants:
                learner.apply_centralized_prompt(task_id, aggregate)
                self._powder_synced_versions[learner.agent_id][task_id] = version
                self._record_powder_prompt_transfer(
                    round_id=round_id,
                    sender_id=-1,
                    receiver_id=learner.agent_id,
                    task_id=task_id,
                    version=version,
                    prompt=aggregate,
                    direction="download",
                )
                self._counters["baseline_persistent_writeback_count"] += 1
                self._counters["baseline_persistent_writeback_packet_count"] += len(
                    submissions
                )

    def _evaluate_all_agents(self, round_id: int) -> list[list[float]]:
        started = time.perf_counter()
        rows: list[list[float]] = []
        for learner, cache in zip(self.learners, self.caches):
            row = []
            for task_id in range(self.config.num_tasks):
                context = learner.context_for_task(
                    task_id, origin="offline_task_aware_evaluation"
                )
                if self.config.mode in BASELINE_MODES:
                    if is_native_baseline_mode(self.config.mode):
                        results = ()
                    else:
                        results = self._retrieve_baseline_candidates(
                            learner, cache, context, round_id
                        )
                else:
                    results = cache.retrieve(
                        context,
                        self.config.retrieval_top_k,
                        round_id,
                        exclude_source_id=learner.agent_id,
                    )
                if self.vnext_policy is not None:
                    accuracy = learner.evaluate_task_vnext(
                        task_id,
                        results,
                        calibrated=self.vnext_policy.evaluation_calibration,
                    )
                elif self.effective_evaluation_calibration_enabled:
                    accuracy = learner.evaluate_task_receiver_guided(task_id, results)
                elif self.config.mode in BASELINE_MODES:
                    accuracy = learner.evaluate_task_baseline(task_id, results)
                else:
                    accuracy = learner.evaluate_task(task_id, results)
                row.append(accuracy)
                if learner.last_evaluation_gate_examples > 0:
                    self._counters["evaluation_gate_event_count"] += 1
                    self._counters["evaluation_gate_evaluated_example_count"] += (
                        learner.last_evaluation_gate_examples
                    )
                    self._evaluation_gate_wall_time_sec += (
                        learner.last_evaluation_gate_wall_time_sec
                    )
            rows.append(row)
        self.evaluation_wall_time_sec += time.perf_counter() - started
        return rows

    def _snapshot_stage(self, round_id: int) -> None:
        rows = self._evaluate_all_agents(round_id)
        for agent_id, row in enumerate(rows):
            self.agent_stage_matrices[agent_id].append(row)
        self.aggregate_canonical_matrix.append(
            np.mean(np.asarray(rows, dtype=np.float64), axis=0).tolist()
        )

    def _record_round_metrics(self, round_id: int) -> None:
        cache_bytes = [cache.total_bytes for cache in self.caches]
        cache_packets = [cache.packet_count for cache in self.caches]
        self._cache_peak_bytes = max(
            self._cache_peak_bytes, max(cache_bytes, default=0)
        )
        self._cache_peak_packets = max(
            self._cache_peak_packets, max(cache_packets, default=0)
        )
        row = {
            "round": round_id,
            "cache_bytes_mean": float(np.mean(cache_bytes)),
            "cache_bytes_max": max(cache_bytes, default=0),
            "cache_packets_mean": float(np.mean(cache_packets)),
            "cache_packets_max": max(cache_packets, default=0),
            "communication_bytes_cumulative": self._counters["communication_bytes"],
            "inventory_bytes_cumulative": self._counters["inventory_bytes"],
            "prompt_payload_bytes_cumulative": self._counters["prompt_payload_bytes"],
            "packet_metadata_bytes_cumulative": self._counters["packet_metadata_bytes"],
            "multi_hop_use_count_cumulative": self._counters["multi_hop_use_count"],
            "skipped_byte_budget_count_cumulative": self._counters[
                "skipped_byte_budget_count"
            ],
            "training_wall_time_sec_cumulative": self.training_wall_time_sec,
            "evaluation_wall_time_sec_cumulative": self.evaluation_wall_time_sec,
        }
        if self._v2_schema:
            row.update(
                {
                    "manifest_metadata_bytes_cumulative": self._counters[
                        "manifest_metadata_bytes"
                    ],
                    "manifest_key_bytes_cumulative": self._counters[
                        "manifest_key_bytes"
                    ],
                    "manifest_update_signature_bytes_cumulative": self._counters[
                        "manifest_update_signature_bytes"
                    ],
                    "request_bytes_cumulative": self._counters["request_bytes"],
                    "requested_prompt_count_cumulative": self._counters[
                        "requested_prompt_count"
                    ],
                    "gate_individual_pass_count_cumulative": self._counters[
                        "gate_individual_pass_count"
                    ],
                    "gate_final_used_candidate_count_cumulative": self._counters[
                        "gate_final_used_candidate_count"
                    ],
                    "independent_audit_candidate_count_cumulative": self._counters[
                        "independent_audit_candidate_count"
                    ],
                    "independent_audit_harmful_used_count_cumulative": self._counters[
                        "independent_audit_harmful_used_count"
                    ],
                    "independent_audit_harmful_avoided_count_cumulative": self._counters[
                        "independent_audit_harmful_avoided_count"
                    ],
                    "independent_audit_harmful_bundle_count_cumulative": self._counters[
                        "independent_audit_harmful_bundle_count"
                    ],
                    "independent_audit_method_used_candidate_gain_cumulative": (
                        self._independent_audit_method_used_candidate_gain_sum
                    ),
                    "gate_wall_time_sec_cumulative": self._gate_wall_time_sec,
                    "evaluation_gate_evaluated_example_count_cumulative": (
                        self._counters["evaluation_gate_evaluated_example_count"]
                    ),
                    "evaluation_gate_wall_time_sec_cumulative": (
                        self._evaluation_gate_wall_time_sec
                    ),
                    "independent_audit_wall_time_sec_cumulative": (
                        self._independent_audit_wall_time_sec
                    ),
                }
            )
        self.round_metrics.append(row)

    def _aligned_matrix(self) -> np.ndarray:
        aligned_agents = []
        for learner, matrix in zip(self.learners, self.agent_stage_matrices):
            canonical = np.asarray(matrix[: self.config.num_tasks], dtype=np.float64)
            aligned_agents.append(canonical[:, list(learner.task_order)])
        return np.mean(np.asarray(aligned_agents), axis=0)

    def _summary(self, run_wall_time_sec: float) -> dict[str, Any]:
        canonical = np.asarray(
            self.aggregate_canonical_matrix[: self.config.num_tasks],
            dtype=np.float64,
        )
        aligned = self._aligned_matrix()
        baseline_aligned = np.mean(
            np.asarray(
                [
                    np.asarray(row)[list(learner.task_order)]
                    for row, learner in zip(self._baseline_per_agent, self.learners)
                ]
            ),
            axis=0,
        )
        metrics = continual_metrics(aligned, baseline_aligned)
        retrieved = self._counters["retrieved_packet_count"]
        uses = self._counters["retrieval_use_count"]
        transmitted_bytes = (
            self._counters["packet_payload_bytes"]
            + self._counters["packet_metadata_bytes"]
        )
        available_pairs = max(
            1, len(self._origin_packets) * (self.config.num_agents - 1)
        )
        communication_mib = self._counters["communication_bytes"] / (1024.0**2)
        reserved_gate_counts = {
            str(agent_id): int(count)
            for agent_id, count in enumerate(
                self.reserved_gate_calibration_example_count_per_agent
            )
        }
        method_retained_gate_counts = {
            str(agent_id): int(count)
            for agent_id, count in enumerate(
                self.method_accessible_retained_gate_example_count_per_agent
            )
        }
        optimizer_train_counts = {
            str(agent_id): int(count)
            for agent_id, count in enumerate(
                self.optimizer_train_example_count_per_agent
            )
        }
        method_accessible_labeled_counts = {
            agent_id: optimizer_train_counts[agent_id]
            + method_retained_gate_counts[agent_id]
            for agent_id in optimizer_train_counts
        }
        raw_payload_bytes = CIFAR_LOGICAL_RAW_IMAGE_PAYLOAD_BYTES_PER_EXAMPLE
        system_metrics = {
            **self._counters,
            "stress_scenario": self.config.stress_scenario,
            "stress_level": self.config.stress_level,
            "stress_source_agents": list(self.config.stress_source_agents),
            "stress_receiver_agents": list(self.config.stress_receiver_agents),
            "stress_shock_round": self.config.stress_shock_round,
            "stress_observation_horizon": (
                self.config.stress_observation_horizon
            ),
            "stress_min_packet_age_rounds": (
                self.config.stress_min_packet_age_rounds
            ),
            "corrupted_train_examples_per_agent": {
                str(learner.agent_id): learner.corrupted_train_examples
                for learner in self.learners
            },
            "corrupted_train_examples_global": sum(
                learner.corrupted_train_examples for learner in self.learners
            ),
            "causal_writeback_enabled": self.config.causal_writeback_enabled,
            "causal_writeback_branch": self.config.causal_writeback_branch,
            "causal_target_round": (
                self._causal_target["round"] if self._causal_target else None
            ),
            "causal_target_agent": (
                self._causal_target["agent_id"] if self._causal_target else None
            ),
            "causal_pre_state_sha256": (
                self._causal_target["pre_state_sha256"]
                if self._causal_target
                else None
            ),
            "minimum_transmission_packet_age_rounds": (
                self.config.minimum_transmission_packet_age_rounds
            ),
            "transmitted_packet_age_mean": (
                float(np.mean(self._transmitted_packet_ages))
                if self._transmitted_packet_ages
                else None
            ),
            "transmitted_packet_age_min": (
                min(self._transmitted_packet_ages)
                if self._transmitted_packet_ages
                else None
            ),
            "transmitted_packet_age_max": (
                max(self._transmitted_packet_ages)
                if self._transmitted_packet_ages
                else None
            ),
            "cache_peak_bytes_per_agent": self._cache_peak_bytes,
            "cache_peak_packets_per_agent": self._cache_peak_packets,
            "delivery_pair_coverage": len(self._first_reach) / available_pairs,
            "retrieval_hit_rate": self._counters["retrieval_hit_count"]
            / max(1, retrieved),
            "retrieval_use_rate": uses / max(1, retrieved),
            "multi_hop_use_rate": self._counters["multi_hop_use_count"] / max(1, uses),
            "redundant_packet_byte_ratio": self._counters["rejected_packet_bytes"]
            / max(1, transmitted_bytes),
            "training_wall_time_sec": self.training_wall_time_sec,
            "evaluation_wall_time_sec": self.evaluation_wall_time_sec,
            "run_wall_time_sec": run_wall_time_sec,
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated())
            if self.config.device.startswith("cuda") and torch.cuda.is_available()
            else 0,
            "aia_per_communication_mib": metrics["aia"] / communication_mib
            if communication_mib > 0.0
            else None,
            "vnext_persistent_writeback_aggregate_l2_delta_sum": (
                self._vnext_persistent_writeback_aggregate_l2_delta_sum
            ),
            "vnext_persistent_writeback_aggregate_l2_delta_mean": (
                self._vnext_persistent_writeback_aggregate_l2_delta_sum
                / self._counters["vnext_persistent_writeback_count"]
                if self._counters["vnext_persistent_writeback_count"] > 0
                else 0.0
            ),
            "vnext_persistent_writeback_task_ids": [
                int(event["task_id"])
                for event in self.vnext_persistent_writeback_events
            ],
            "vnext_soft_risk_quality_mean": (
                self._vnext_soft_quality_sum
                / self._counters.get("vnext_soft_candidate_count", 0)
                if self._counters.get("vnext_soft_candidate_count", 0) > 0
                else None
            ),
            "vnext_soft_hard_reject_rate": (
                self._counters.get("vnext_soft_hard_reject_count", 0)
                / self._counters.get("vnext_soft_candidate_count", 1)
                if self._counters.get("vnext_soft_candidate_count", 0) > 0
                else None
            ),
            "vnext_persistent_base_weight_mean": (
                self._vnext_base_weight_sum
                / self._counters.get("vnext_soft_candidate_count", 0)
                if self._counters.get("vnext_soft_candidate_count", 0) > 0
                else None
            ),
            "vnext_persistent_final_remote_weight_mean": (
                self._vnext_final_remote_weight_sum
                / self._counters.get("vnext_soft_candidate_count", 0)
                if self._counters.get("vnext_soft_candidate_count", 0) > 0
                else None
            ),
            "vnext_persistent_local_alpha_mean": (
                self._vnext_adaptive_alpha_sum / self._vnext_adaptive_alpha_count
                if self._vnext_adaptive_alpha_count > 0
                else None
            ),
            "vnext_freshness_weight_mean": (
                self._vnext_freshness_sum / self._vnext_freshness_count
                if self._vnext_freshness_count > 0
                else None
            ),
            "reserved_gate_calibration_example_count_per_agent": (reserved_gate_counts),
            "reserved_gate_calibration_example_count_global": sum(
                reserved_gate_counts.values()
            ),
            "method_accessible_retained_gate_example_count_per_agent": (
                method_retained_gate_counts
            ),
            "method_accessible_retained_gate_example_count_global": sum(
                method_retained_gate_counts.values()
            ),
            "logical_raw_image_payload_bytes_per_example_estimate": (raw_payload_bytes),
            "reserved_gate_calibration_logical_raw_image_payload_bytes_estimate_per_agent": {
                agent_id: count * raw_payload_bytes
                for agent_id, count in reserved_gate_counts.items()
            },
            "reserved_gate_calibration_logical_raw_image_payload_bytes_estimate_global": (
                sum(reserved_gate_counts.values()) * raw_payload_bytes
            ),
            "method_accessible_retained_gate_logical_raw_image_payload_bytes_estimate_per_agent": {
                agent_id: count * raw_payload_bytes
                for agent_id, count in method_retained_gate_counts.items()
            },
            "method_accessible_retained_gate_logical_raw_image_payload_bytes_estimate_global": (
                sum(method_retained_gate_counts.values()) * raw_payload_bytes
            ),
            "optimizer_train_example_count_per_agent": optimizer_train_counts,
            "optimizer_train_example_count_global": sum(
                optimizer_train_counts.values()
            ),
            "method_accessible_labeled_example_count_per_agent": (
                method_accessible_labeled_counts
            ),
            "method_accessible_labeled_example_count_global": sum(
                method_accessible_labeled_counts.values()
            ),
        }
        if self._v2_schema:

            def ratio(numerator: int | float, denominator: int) -> float | None:
                return numerator / denominator if denominator else None

            gate_evaluated = self._counters["gate_candidate_evaluated_count"]
            gate_nonempty = self._counters["gate_nonempty_bundle_count"]
            audited = self._counters["independent_audit_candidate_count"]
            method_used = self._counters[
                "independent_audit_method_used_candidate_count"
            ]
            harmful = self._counters["independent_audit_harmful_candidate_count"]
            harmful_used = self._counters["independent_audit_harmful_used_count"]
            nonempty_bundles = self._counters["independent_audit_nonempty_bundle_count"]
            harmful_bundles = self._counters["independent_audit_harmful_bundle_count"]
            use_now_requested = self._counters["use_now_requested_count"]
            requested = self._counters["requested_prompt_count"]
            descriptors = self._counters["descriptor_count"]
            system_metrics.update(
                {
                    "gate_candidate_gain_sum": self._gate_candidate_gain_sum,
                    "gate_candidate_gain_mean": ratio(
                        self._gate_candidate_gain_sum, gate_evaluated
                    ),
                    "gate_individual_pass_rate": ratio(
                        self._counters["gate_individual_pass_count"],
                        gate_evaluated,
                    ),
                    "gate_final_use_rate": ratio(
                        self._counters["gate_final_used_candidate_count"],
                        gate_evaluated,
                    ),
                    "gate_final_bundle_gain_sum": self._gate_final_bundle_gain_sum,
                    "gate_final_bundle_gain_mean": ratio(
                        self._gate_final_bundle_gain_sum, gate_nonempty
                    ),
                    "gate_bundle_fallback_event_rate": ratio(
                        self._counters["gate_bundle_fallback_count"],
                        self._counters["gate_bundle_evaluated_count"],
                    ),
                    "vnext_bundle_veto_rate": ratio(
                        self._counters["vnext_bundle_veto_reject_count"],
                        self._counters["vnext_bundle_veto_proposal_count"],
                    ),
                    "vnext_bundle_veto_pass_rate": ratio(
                        self._counters["vnext_bundle_veto_pass_count"],
                        self._counters["vnext_bundle_veto_proposal_count"],
                    ),
                    "vnext_bundle_veto_proposal_remote_mass_sum": (
                        self._vnext_bundle_veto_proposal_remote_mass_sum
                    ),
                    "vnext_bundle_veto_applied_remote_mass_sum": (
                        self._vnext_bundle_veto_applied_remote_mass_sum
                    ),
                    "vnext_bundle_veto_proposal_audit_gain_sum": (
                        self._vnext_bundle_veto_proposal_audit_gain_sum
                    ),
                    "vnext_bundle_veto_proposal_audit_gain_mean": ratio(
                        self._vnext_bundle_veto_proposal_audit_gain_sum,
                        self._counters["vnext_bundle_veto_proposal_audit_count"],
                    ),
                    "vnext_bundle_veto_proposal_audit_harmful_rate": ratio(
                        self._counters[
                            "vnext_bundle_veto_proposal_audit_harmful_count"
                        ],
                        self._counters["vnext_bundle_veto_proposal_audit_count"],
                    ),
                    "vnext_bundle_veto_proposal_audit_harm_magnitude_sum": (
                        self._vnext_bundle_veto_proposal_audit_harm_magnitude_sum
                    ),
                    "vnext_bundle_veto_proposal_audit_harm_magnitude_mean": ratio(
                        self._vnext_bundle_veto_proposal_audit_harm_magnitude_sum,
                        self._counters[
                            "vnext_bundle_veto_proposal_audit_harmful_count"
                        ],
                    ),
                    "vnext_bundle_veto_proposal_audit_avoided_harm_magnitude_sum": (
                        self._vnext_bundle_veto_proposal_audit_avoided_harm_magnitude_sum
                    ),
                    "vnext_bundle_veto_proposal_audit_avoided_harm_magnitude_mean": ratio(
                        self._vnext_bundle_veto_proposal_audit_avoided_harm_magnitude_sum,
                        self._counters[
                            "vnext_bundle_veto_proposal_audit_avoided_harmful_count"
                        ],
                    ),
                    "vnext_bundle_veto_proposal_audit_wall_time_sec": (
                        self._vnext_bundle_veto_proposal_audit_observed_wall_time_sec
                    ),
                    "vnext_bundle_repair_pass_rate": ratio(
                        self._counters["vnext_bundle_repair_pass_count"],
                        self._counters["vnext_bundle_repair_proposal_count"],
                    ),
                    "vnext_bundle_repair_repaired_rate": ratio(
                        self._counters["vnext_bundle_repair_repaired_count"],
                        self._counters["vnext_bundle_repair_proposal_count"],
                    ),
                    "vnext_bundle_repair_local_only_rate": ratio(
                        self._counters["vnext_bundle_repair_local_only_count"],
                        self._counters["vnext_bundle_repair_proposal_count"],
                    ),
                    "vnext_bundle_repair_removed_candidate_mean": ratio(
                        self._counters["vnext_bundle_repair_removed_candidate_count"],
                        self._counters["vnext_bundle_repair_proposal_count"],
                    ),
                    "vnext_bundle_repair_gate_evaluation_mean": ratio(
                        self._counters["vnext_bundle_repair_gate_evaluation_count"],
                        self._counters["vnext_bundle_repair_proposal_count"],
                    ),
                    "independent_audit_candidate_gain_sum": (
                        self._independent_audit_candidate_gain_sum
                    ),
                    "independent_audit_candidate_gain_mean": ratio(
                        self._independent_audit_candidate_gain_sum, audited
                    ),
                    "independent_audit_method_used_candidate_gain_sum": (
                        self._independent_audit_method_used_candidate_gain_sum
                    ),
                    "independent_audit_method_used_candidate_gain_mean": ratio(
                        self._independent_audit_method_used_candidate_gain_sum,
                        method_used,
                    ),
                    "independent_audit_candidate_harmful_rate": ratio(harmful, audited),
                    "independent_audit_harmful_use_rate": ratio(
                        harmful_used, method_used
                    ),
                    "independent_audit_candidate_use_coverage": ratio(
                        method_used, audited
                    ),
                    "independent_audit_harmful_avoidance_rate": ratio(
                        self._counters["independent_audit_harmful_avoided_count"],
                        harmful,
                    ),
                    "independent_audit_harm_magnitude_sum": (
                        self._independent_audit_candidate_harm_magnitude_sum
                    ),
                    "independent_audit_harm_magnitude_mean": ratio(
                        self._independent_audit_candidate_harm_magnitude_sum,
                        harmful,
                    ),
                    "independent_audit_harmful_used_magnitude_sum": (
                        self._independent_audit_harmful_used_magnitude_sum
                    ),
                    "independent_audit_harmful_used_magnitude_mean": ratio(
                        self._independent_audit_harmful_used_magnitude_sum,
                        harmful_used,
                    ),
                    "independent_audit_harmful_used_magnitude_per_used_candidate": ratio(
                        self._independent_audit_harmful_used_magnitude_sum,
                        method_used,
                    ),
                    "independent_audit_bundle_gain_sum": (
                        self._independent_audit_bundle_gain_sum
                    ),
                    "independent_audit_bundle_gain_mean": ratio(
                        self._independent_audit_bundle_gain_sum,
                        nonempty_bundles,
                    ),
                    "independent_audit_harmful_bundle_rate": ratio(
                        harmful_bundles, nonempty_bundles
                    ),
                    "independent_audit_bundle_harm_magnitude_sum": (
                        self._independent_audit_bundle_harm_magnitude_sum
                    ),
                    "independent_audit_bundle_harm_magnitude_mean": ratio(
                        self._independent_audit_bundle_harm_magnitude_sum,
                        harmful_bundles,
                    ),
                    "independent_audit_bundle_harm_magnitude_per_nonempty_bundle": ratio(
                        self._independent_audit_bundle_harm_magnitude_sum,
                        nonempty_bundles,
                    ),
                    "independent_audit_bundle_normalized_harm_sum": (
                        self._independent_audit_bundle_normalized_harm_sum
                    ),
                    "independent_audit_bundle_normalized_harm_mean": ratio(
                        self._independent_audit_bundle_normalized_harm_sum,
                        harmful_bundles,
                    ),
                    "independent_audit_bundle_normalized_harm_per_nonempty_bundle": ratio(
                        self._independent_audit_bundle_normalized_harm_sum,
                        nonempty_bundles,
                    ),
                    "independent_audit_nonempty_bundle_coverage": ratio(
                        nonempty_bundles,
                        self._counters["independent_audit_bundle_count"],
                    ),
                    "prompt_request_rate": ratio(requested, descriptors),
                    "cache_for_relay_rate": ratio(
                        self._counters["cache_for_relay_count"], requested
                    ),
                    "requested_prompt_use_rate": ratio(
                        self._counters["transient_prompt_use_count"],
                        use_now_requested,
                    ),
                    "independent_audit_used_gain_per_communication_mib": (
                        self._independent_audit_method_used_candidate_gain_sum
                        / communication_mib
                        if communication_mib > 0.0
                        else None
                    ),
                    "gate_wall_time_sec": self._gate_wall_time_sec,
                    "training_gate_evaluated_example_count": self._counters[
                        "gate_evaluated_example_count"
                    ],
                    "training_gate_wall_time_sec": self._gate_wall_time_sec,
                    "evaluation_gate_event_count": self._counters[
                        "evaluation_gate_event_count"
                    ],
                    "evaluation_gate_evaluated_example_count": self._counters[
                        "evaluation_gate_evaluated_example_count"
                    ],
                    "evaluation_gate_wall_time_sec": (
                        self._evaluation_gate_wall_time_sec
                    ),
                    "fedprox_prompt_proximal_penalty_sum": (self._fedprox_penalty_sum),
                    "independent_audit_wall_time_sec": (
                        self._independent_audit_wall_time_sec
                    ),
                    "proposal_only_independent_audit_wall_time_sec": (
                        self._vnext_bundle_veto_proposal_audit_additional_wall_time_sec
                    ),
                    "instrumented_run_wall_time_sec": run_wall_time_sec,
                    "comparable_run_wall_time_excluding_independent_audit_sec": max(
                        0.0,
                        run_wall_time_sec
                        - self._independent_audit_wall_time_sec
                        - self._vnext_bundle_veto_proposal_audit_additional_wall_time_sec,
                    ),
                    "vnext_prefilter_rejection_rate": ratio(
                        self._counters["prefilter_rejected_count"],
                        self._counters["descriptor_count"]
                        + self._counters["prefilter_rejected_count"],
                    ),
                    "vnext_old_task_risk_mean": ratio(
                        self._vnext_old_task_risk_sum, gate_evaluated
                    ),
                    "vnext_risk_adjusted_utility_mean": ratio(
                        self._vnext_risk_adjusted_utility_sum, gate_evaluated
                    ),
                    "vnext_classifier_anchor_penalty_sum": (
                        self._classifier_anchor_penalty_sum
                    ),
                    "vnext_classifier_anchored_row_observation_sum": (
                        self._classifier_anchored_row_observation_sum
                    ),
                }
            )
        resolved_config = self.config.to_dict()
        experiment_control_fields = {
            "stress_scenario",
            "stress_level",
            "stress_source_agents",
            "stress_receiver_agents",
            "stress_isolation_start_round",
            "stress_isolation_end_round",
            "stress_shock_round",
            "stress_observation_horizon",
            "stress_min_packet_age_rounds",
            "stress_candidate_count",
            "unreliable_corruption_kind",
            "unreliable_label_noise_rate",
            "unreliable_start_round",
            "unreliable_end_round",
            "complementary_dominant_fraction",
            "causal_writeback_enabled",
            "causal_require_guard_change",
            "causal_writeback_branch",
            "causal_target_round",
            "causal_target_agent",
            "causal_expected_pre_state_sha256",
        }
        matched_config = {
            key: value
            for key, value in resolved_config.items()
            if key
            not in experiment_control_fields
            | {
                "mode",
                "descriptor_pull_enabled",
                "training_utility_gate_enabled",
                "evaluation_utility_gate_enabled",
                "effective_evaluation_calibration_enabled",
            }
        }
        matched_config_sha256 = hashlib.sha256(
            json.dumps(
                matched_config,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest()
        vnext_search_fields = {
            "vnext_class_compatibility_weight",
            "vnext_semantic_alignment_weight",
            "vnext_update_coherence_weight",
            "vnext_compatibility_threshold",
            "vnext_request_top_k",
            "vnext_retention_lambda",
            "vnext_retention_reduction",
            "vnext_retention_gate_batches",
            "vnext_utility_margin",
            "vnext_convex_local_alpha",
            "vnext_classifier_anchor_mu",
            "vnext_soft_risk_center",
            "vnext_soft_risk_temperature",
            "vnext_soft_risk_hard_floor",
            "vnext_risk_budget",
            "vnext_freshness_age_decay",
            "vnext_freshness_hop_decay",
        }
        matched_search_context = {
            key: value
            for key, value in resolved_config.items()
            if key
            not in vnext_search_fields
            | experiment_control_fields
            | {
                "experiment_name",
                "output_dir",
                "existing_run_policy",
                "mode",
                "descriptor_pull_enabled",
                "training_utility_gate_enabled",
                "evaluation_utility_gate_enabled",
                "effective_evaluation_calibration_enabled",
            }
        }
        matched_search_context_sha256 = hashlib.sha256(
            json.dumps(
                matched_search_context,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest()
        per_agent_final_training_state_sha256 = {
            learner.agent_id: hash_named_tensors(
                [
                    (f"prompts.{name}", parameter)
                    for name, parameter in learner.prompts.named_parameters()
                ]
                + [
                    (f"classifier.{name}", parameter)
                    for name, parameter in learner.classifier.named_parameters()
                ]
            )
            for learner in self.learners
        }
        combined_final_training_state_sha256 = hashlib.sha256(
            json.dumps(
                [
                    {
                        "agent_id": int(agent_id),
                        "final_training_state_sha256": value,
                    }
                    for agent_id, value in sorted(
                        per_agent_final_training_state_sha256.items()
                    )
                ],
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest()
        if (
            self.training_utility_gate_enabled
            and self.effective_evaluation_calibration_enabled
        ):
            gate_role = "training_and_offline_task_evaluation_decisions"
        elif self.training_utility_gate_enabled:
            gate_role = "training_decisions_only_not_offline_task_evaluation"
        elif self.effective_evaluation_calibration_enabled:
            gate_role = "offline_task_evaluation_decisions_only_not_training"
        else:
            gate_role = "reserved_matched_split_not_read_by_method_decisions"
        if self.vnext_policy is not None:
            guarded_lru_labels = {
                "receiver_guided_vnext_cached_lru_hard_guard": ("Ours w/ Hard Guard"),
                "receiver_guided_vnext_cached_lru_guard_prune": (
                    "Ours w/ Guard + Pruning"
                ),
                "receiver_guided_vnext_cached_lru_guard_backoff": (
                    "Ours w/ Guard + Backoff"
                ),
                "receiver_guided_vnext_cached_lru_guard": (
                    "Ours: Receiver-Guarded Cached Prompt Relay"
                ),
            }
            if self.config.mode in guarded_lru_labels:
                paper_method_label = guarded_lru_labels[self.config.mode]
            elif self.vnext_policy.persistent_profile is not None:
                paper_method_label = (
                    "Ours-vNext-Tournament-" + self.vnext_policy.persistent_profile
                )
            elif self.config.mode == "receiver_guided_vnext_persistent_no_risk_gate":
                paper_method_label = "Ours-vNext-Persistent-No-Risk-Gate"
            elif self.config.mode == "receiver_guided_vnext_persistent_core":
                paper_method_label = (
                    "Ours-vNext-Persistent-Core: Receiver-Guided Risk-Aware "
                    "Persistent Prompt Writeback"
                )
            else:
                paper_method_label = (
                    "Ours-vNext-Full: Receiver-Guided Risk-Aware Convex Prompt Relay"
                    if self.vnext_policy.evaluation_calibration
                    else "Ours-vNext-Core: Receiver-Guided Risk-Aware Convex Prompt Relay"
                )
            if self.config.mode in guarded_lru_labels:
                repair_descriptions = {
                    "hard_fallback": "hard local-only fallback",
                    "mass_to_local_prune": (
                        "mass-to-local candidate pruning and local-only fallback"
                    ),
                    "backoff": "remote-mass backoff and local-only fallback",
                    "mass_to_local_prune_backoff": (
                        "mass-to-local candidate pruning, remote-mass backoff, "
                        "and local-only fallback"
                    ),
                }
                implemented_core = (
                    "CachedPrompt-LRU recency selection and sample-count proposal, "
                    "receiver-private accuracy-first risk guard, "
                    + repair_descriptions[self.vnext_policy.bundle_repair_strategy]
                )
            else:
                implemented_core = (
                    "receiver-side descriptor acquisition, compatibility screening, "
                    "risk-aware validation, stable prompt integration, and private "
                    "classifier anchoring"
                )
            adaptation_scope = {
                "paper_label": paper_method_label,
                "implemented_core": implemented_core,
                "evaluation_calibration": self.vnext_policy.evaluation_calibration,
                "ablation_mode": self.config.mode,
            }
        elif self.config.mode in BASELINE_SCOPE:
            paper_method_label = BASELINE_SCOPE[self.config.mode]["paper_label"]
            adaptation_scope = BASELINE_SCOPE[self.config.mode]
        elif self.config.mode == "receiver_guided_no_eval_reselection":
            paper_method_label = "Ours-Core: Receiver-Guided Semantic Prompt Relay"
            adaptation_scope = {
                "paper_label": paper_method_label,
                "implemented_core": "descriptor pull and receiver training utility gate",
                "omitted": "evaluation-time calibration reselection by core-track design",
            }
        elif self.config.mode == "receiver_guided":
            paper_method_label = "Ours-Full: Receiver-Guided Semantic Prompt Relay"
            adaptation_scope = {
                "paper_label": paper_method_label,
                "implemented_core": (
                    "descriptor pull, receiver training utility gate, and shared "
                    "evaluation-time calibration reselection"
                ),
                "omitted": "none within the registered full comparison profile",
            }
        else:
            paper_method_label = self.config.mode
            adaptation_scope = {
                "paper_label": paper_method_label,
                "implemented_core": "legacy registered semantic-prompt mode",
                "omitted": "not applicable outside the adapted-baseline campaign",
            }
        return {
            "schema_version": (
                9
                if self.config.mode in RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES
                else 8
                if self.vnext_policy is not None
                else 7
                if self.config.comparison_track != "legacy"
                else 6
                if self._v2_schema
                else 5
            ),
            "experiment_name": self.config.experiment_name,
            "phase": self.config.phase,
            "mode": self.config.mode,
            "retention_policy": self.retention_policy,
            "transmission_policy": self.transmission_policy,
            "backend": self.config.backend,
            "backend_fidelity": "torchvision_vit_frozen_backbone_deep_prompt_runtime",
            "dataset": self.config.dataset,
            "seed": self.config.seed,
            "comparison_track": self.config.comparison_track,
            "mechanism_proxy": False,
            "accuracy_evidence_available": True,
            "scenario": (
                f"task_aware_supervised_{self.config.dataset}_class_il_global_labels"
            ),
            "task_schedule": self.config.task_schedule,
            "partition_strategy": self.config.partition_strategy,
            "causal_writeback_enabled": self.config.causal_writeback_enabled,
            "causal_writeback_branch": self.config.causal_writeback_branch,
            "dirichlet_alpha": (
                self.config.dirichlet_alpha
                if self.config.partition_strategy == "dirichlet"
                else None
            ),
            "data_access_policy": self.config.data_access_policy,
            "contact_trace_hash": self.trace.trace_hash,
            "partition_hash": self.task_data.partition_hash,
            "source_partition_hash": (
                self.task_data.source_partition_hash
                or self.task_data.partition_hash
            ),
            "contact_byte_budget": self.config.contact_byte_budget,
            "packet_budget_estimate": (
                estimate_receiver_guided_budget(self.config)
                if self.descriptor_pull_enabled
                else estimate_packet_budget(self.config)
            ),
            "protocol": (
                "receiver_guided_descriptor_pull_v1"
                if self.descriptor_pull_enabled
                else "powder_centralized_task_prompt_v1"
                if is_centralized_baseline_mode(self.config.mode)
                else "none_local_only"
                if self.config.mode == "local_only"
                else "adapted_contact_prompt_push_v1"
                if self.config.mode in BASELINE_MODES
                or (
                    self.vnext_policy is not None
                    and self.vnext_policy.proposal_source == "native_lru"
                )
                else "legacy_receiver_inventory_push_v1"
            ),
            "round_event_order": (
                "server_prompt_sync_then_local_training_then_task_matched_"
                "sample_weighted_server_average_then_participant_broadcast"
                if is_centralized_baseline_mode(self.config.mode)
                else "contact_exchange_then_method_decision_then_independent_audit_then_"
                "persistent_writeback_then_local_training"
                if self.config.mode in RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES
                else "contact_exchange_then_method_decision_then_independent_audit_then_local_training"
                if self._v2_schema
                else "retrieval_then_local_training_then_contact_exchange"
            ),
            "receiver_guided_design": (
                {
                    "configured_for_campaign": True,
                    "active": bool(
                        self.descriptor_pull_enabled
                        or self.training_utility_gate_enabled
                        or self.effective_evaluation_calibration_enabled
                    ),
                    "descriptor_first": self.descriptor_pull_enabled,
                    "candidate_propagation": (
                        "receiver_guided_descriptor_pull"
                        if self.descriptor_pull_enabled
                        else "central_parameter_server_task_prompt_broadcast"
                        if is_centralized_baseline_mode(self.config.mode)
                        else (
                            "contact_lru_push_with_relay"
                            if self.allow_relay
                            else "contact_lru_push_direct_only"
                        )
                        if self.config.mode in BASELINE_MODES
                        or (
                            self.vnext_policy is not None
                            and self.vnext_policy.proposal_source == "native_lru"
                        )
                        else "legacy_semantic_push_relay"
                    ),
                    "training_utility_gate_enabled": (
                        self.training_utility_gate_enabled
                    ),
                    "evaluation_utility_gate_enabled": (
                        self.effective_evaluation_calibration_enabled
                    ),
                    "native_evaluation_utility_gate_enabled": (
                        self.evaluation_utility_gate_enabled
                    ),
                    "shared_evaluation_calibration_enabled": (
                        self.shared_evaluation_calibration_enabled
                    ),
                    "evaluation_reselection": (
                        "gate_calibration_utility_reselection"
                        if self.evaluation_utility_gate_enabled
                        or self.shared_evaluation_calibration_enabled
                        else "deterministic_semantic_retrieval_and_weighting"
                    ),
                    "receiver_context_serialized": False,
                    "calibration_values_serialized_in_transfer_artifacts": False,
                    "use_now_storage": (
                        "receiver_private_transient_ttl1_non_relayable"
                        if self.descriptor_pull_enabled
                        else "central_server_task_prompt_state"
                        if is_centralized_baseline_mode(self.config.mode)
                        else "not_applicable_contact_push"
                        if self.config.mode in BASELINE_MODES
                        else "not_applicable_legacy_push"
                    ),
                    "persistent_storage": (
                        "independent_cache_for_relay"
                        if self.descriptor_pull_enabled
                        else "central_server_task_prompt_state"
                        if is_centralized_baseline_mode(self.config.mode)
                        else "byte_bounded_contact_prompt_cache"
                        if self.config.mode in BASELINE_MODES
                        else "legacy_receiver_cache"
                    ),
                    "utility_gate": (
                        "gate-calibration positive CE gain only; normalized weight is "
                        "gain*(1+max(0,full_retrieval_score)); the combined bundle must "
                        "also exceed utility_min_gain or deterministically fall back to "
                        "the best individually passing candidate"
                        if self.training_utility_gate_enabled
                        or self.effective_evaluation_calibration_enabled
                        else "disabled; deterministic semantic retrieval weights only"
                    ),
                    "paper_safety_audit": (
                        "post-decision read-only CE counterfactual on disjoint "
                        "train-derived audit-validation data"
                    ),
                    "evaluation_state_mutation": False,
                }
                if self._v2_schema
                else {"enabled": False}
            ),
            "mechanism_identity": {
                "mode": self.config.mode,
                "descriptor_pull_enabled": self.descriptor_pull_enabled,
                "training_utility_gate_enabled": (self.training_utility_gate_enabled),
                "evaluation_utility_gate_enabled": (
                    self.effective_evaluation_calibration_enabled
                ),
                "native_evaluation_utility_gate_enabled": (
                    self.evaluation_utility_gate_enabled
                ),
                "shared_evaluation_calibration_enabled": (
                    self.shared_evaluation_calibration_enabled
                ),
                "candidate_propagation": (
                    "central_parameter_server_task_prompt_broadcast"
                    if is_centralized_baseline_mode(self.config.mode)
                    else "receiver_guided_descriptor_pull_with_persistent_lru_candidates"
                    if self.vnext_policy is not None
                    and self.vnext_policy.cached_candidate_source
                    and self.descriptor_pull_enabled
                    else "receiver_guided_descriptor_pull_current_contact_only"
                    if self.vnext_policy is not None
                    and self.vnext_policy.persistent_profile is not None
                    else "receiver_guided_descriptor_pull"
                    if self.descriptor_pull_enabled
                    else (
                        "persistent_lru_contact_push_with_relay"
                        if (
                            is_native_baseline_mode(self.config.mode)
                            and canonical_baseline_mode(self.config.mode)
                            == "cached_prompt_lru"
                        )
                        or (
                            self.vnext_policy is not None
                            and self.vnext_policy.proposal_source == "native_lru"
                        )
                        else "current_round_direct_contact_only"
                        if is_native_baseline_mode(self.config.mode)
                        else "legacy_contact_lru_push_with_relay"
                        if self.allow_relay
                        else "legacy_contact_lru_push_direct_only"
                    )
                    if self.config.mode in BASELINE_MODES
                    or (
                        self.vnext_policy is not None
                        and self.vnext_policy.proposal_source == "native_lru"
                    )
                    else "legacy_semantic_push_relay"
                ),
                "training_fusion": (
                    self.baseline_training_fusion
                    if self.baseline_training_fusion is not None
                    else "receiver_gate_bundle_repair_persistent_writeback_then_local_training"
                    if self.vnext_policy is not None
                    and self.vnext_policy.bundle_repair_strategy is not None
                    else "soft_risk_weighted_persistent_writeback_then_local_training"
                    if self.vnext_policy is not None
                    and self.vnext_policy.persistent_profile is not None
                    else "risk_weighted_convex_persistent_writeback_then_local_training"
                    if self.config.mode == "receiver_guided_vnext_persistent_core"
                    else "compatibility_weighted_convex_persistent_writeback_then_local_training"
                    if self.config.mode
                    == "receiver_guided_vnext_persistent_no_risk_gate"
                    else self.vnext_policy.fusion
                    if self.vnext_policy is not None
                    else "receiver_utility_gate"
                    if self.training_utility_gate_enabled
                    else "deterministic_semantic_weighting"
                ),
                "evaluation_fusion": (
                    "vnext_risk_aware_calibrated_reselection"
                    if self.vnext_policy is not None
                    and self.vnext_policy.evaluation_calibration
                    else self.vnext_policy.fusion
                    if self.vnext_policy is not None
                    else "shared_gate_calibration_reselection_v1"
                    if self.effective_evaluation_calibration_enabled
                    else "persistent_local_prompt_only"
                    if is_native_baseline_mode(self.config.mode)
                    else self.baseline_training_fusion
                    if self.baseline_training_fusion is not None
                    else "deterministic_semantic_weighting"
                ),
                "baseline_semantics": (
                    "centralized_task_prompt_server"
                    if is_centralized_baseline_mode(self.config.mode)
                    else "native_persistent_writeback"
                    if is_native_baseline_mode(self.config.mode)
                    else "legacy_transient_fusion"
                    if is_legacy_baseline_mode(self.config.mode)
                    else "not_applicable"
                ),
                "persistent_prompt_writeback": (
                    is_native_baseline_mode(self.config.mode)
                    or self.config.mode in RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES
                ),
                "vnext_persistent_writeback": (
                    self.config.mode in RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES
                ),
                "risk_gate": bool(
                    self.config.mode == "receiver_guided_vnext_persistent_core"
                    or (
                        self.vnext_policy is not None
                        and (
                            self.vnext_policy.persistent_profile is not None
                            or self.vnext_policy.bundle_repair_strategy is not None
                        )
                    )
                ),
                "persistent_remote_cache": (
                    is_native_baseline_mode(self.config.mode)
                    and canonical_baseline_mode(self.config.mode) == "cached_prompt_lru"
                    or (
                        self.vnext_policy is not None
                        and self.vnext_policy.cached_candidate_source
                    )
                ),
                "central_server_prompt_state": is_centralized_baseline_mode(
                    self.config.mode
                ),
                "cross_round_remote_retention": (
                    is_legacy_baseline_mode(self.config.mode)
                    or (
                        is_native_baseline_mode(self.config.mode)
                        and canonical_baseline_mode(self.config.mode)
                        == "cached_prompt_lru"
                    )
                    or (
                        self.vnext_policy is not None
                        and self.vnext_policy.cached_candidate_source
                    )
                ),
                "relay_enabled": self.allow_relay,
                "paper_method_label": paper_method_label,
                "adaptation_scope": adaptation_scope,
                "gate_calibration_access": {
                    "retained_example_count_global": sum(
                        method_retained_gate_counts.values()
                    ),
                    "used_for_training_decisions": (self.training_utility_gate_enabled),
                    "used_for_evaluation_reselection": (
                        self.effective_evaluation_calibration_enabled
                    ),
                    "shared_evaluation_wrapper": (
                        self.shared_evaluation_calibration_enabled
                    ),
                },
                "independent_audit_feedback_to_method": False,
                "independent_audit_scope": (
                    "not_applicable_to_centralized_aggregate"
                    if is_centralized_baseline_mode(self.config.mode)
                    else "selected_candidate_and_applied_bundle"
                ),
                "vnext_policy": (
                    {
                        "compatibility_prefilter": self.vnext_policy.compatibility_prefilter,
                        "retention_aware_gate": self.vnext_policy.retention_aware_gate,
                        "fusion": self.vnext_policy.fusion,
                        "classifier_anchor": self.vnext_policy.classifier_anchor,
                        "evaluation_calibration": self.vnext_policy.evaluation_calibration,
                        "update_signature": self.vnext_policy.update_signature,
                        "packet_update_signature_emitted": (
                            self.config.emits_update_signature
                        ),
                        "persistent_profile": self.vnext_policy.persistent_profile,
                        "candidate_source": (
                            PERSISTENT_WEIGHT_PROFILES[
                                self.vnext_policy.persistent_profile
                            ].candidate_source
                            if self.vnext_policy.persistent_profile is not None
                            else None
                        ),
                        "base_weighting": (
                            PERSISTENT_WEIGHT_PROFILES[
                                self.vnext_policy.persistent_profile
                            ].base_weighting
                            if self.vnext_policy.persistent_profile is not None
                            else None
                        ),
                        "alpha_policy": (
                            PERSISTENT_WEIGHT_PROFILES[
                                self.vnext_policy.persistent_profile
                            ].alpha_policy
                            if self.vnext_policy.persistent_profile is not None
                            else None
                        ),
                        "selection_policy": (
                            PERSISTENT_WEIGHT_PROFILES[
                                self.vnext_policy.persistent_profile
                            ].selection_policy
                            if self.vnext_policy.persistent_profile is not None
                            else None
                        ),
                        "persistent_writeback": (
                            self.config.mode in RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES
                        ),
                        "bundle_veto_threshold": (
                            self.vnext_policy.bundle_veto_threshold
                        ),
                        "bundle_veto_data_role": (
                            "gate_calibration"
                            if self.vnext_policy.bundle_veto_threshold is not None
                            else None
                        ),
                        "bundle_repair_strategy": (
                            self.vnext_policy.bundle_repair_strategy
                        ),
                        "bundle_acceptance_policy": (
                            self.vnext_policy.bundle_acceptance_policy
                        ),
                        "guard_current_gain_floor": (
                            self.config.vnext_guard_current_gain_floor
                        ),
                        "guard_old_task_risk_budget": (
                            self.config.vnext_guard_old_task_risk_budget
                        ),
                        "guard_gain_risk_credit": (
                            self.config.vnext_guard_gain_risk_credit
                        ),
                        "proposal_source": self.vnext_policy.proposal_source,
                        "proposal_candidate_ordering": (
                            "cache_recency_desc_then_version_desc_then_packet_id"
                            if self.vnext_policy.proposal_source == "native_lru"
                            else "s6_compatibility_and_soft_risk_order"
                            if self.vnext_policy.proposal_source == "s6"
                            else None
                        ),
                        "proposal_weighting": (
                            "local_and_remote_example_count_normalization"
                            if self.vnext_policy.proposal_source == "native_lru"
                            else "cached_sample_soft"
                            if self.vnext_policy.proposal_source == "s6"
                            else None
                        ),
                        "proposal_retention_policy": (
                            self.retention_policy
                            if self.vnext_policy.bundle_repair_strategy is not None
                            else None
                        ),
                        "proposal_transmission_policy": (
                            self.transmission_policy
                            if self.vnext_policy.bundle_repair_strategy is not None
                            else None
                        ),
                        "bundle_repair_data_role": (
                            "gate_calibration"
                            if self.vnext_policy.bundle_repair_strategy is not None
                            else None
                        ),
                        "bundle_repair_max_additional_evaluations": (
                            4
                            if self.vnext_policy.bundle_repair_strategy is not None
                            else None
                        ),
                        "soft_risk_center": self.config.vnext_soft_risk_center,
                        "soft_risk_temperature": self.config.vnext_soft_risk_temperature,
                        "soft_risk_hard_floor": self.config.vnext_soft_risk_hard_floor,
                        "risk_budget": self.config.vnext_risk_budget,
                        "freshness_age_decay": self.config.vnext_freshness_age_decay,
                        "freshness_hop_decay": self.config.vnext_freshness_hop_decay,
                        "convex_local_gradient_coefficient": (
                            self.config.vnext_convex_local_alpha
                            if self.vnext_policy.fusion == "convex_prompt"
                            else 1.0
                        ),
                        "class_compatibility_weight": (
                            self.config.vnext_class_compatibility_weight
                        ),
                        "semantic_alignment_weight": (
                            self.config.vnext_semantic_alignment_weight
                        ),
                        "update_coherence_weight": (
                            self.config.vnext_update_coherence_weight
                        ),
                        "compatibility_threshold": (
                            self.config.vnext_compatibility_threshold
                        ),
                        "request_top_k": self.config.vnext_request_top_k,
                        "retention_lambda": self.config.vnext_retention_lambda,
                        "retention_reduction": (self.config.vnext_retention_reduction),
                        "retention_gate_batches": (
                            self.config.vnext_retention_gate_batches
                        ),
                        "utility_margin": self.config.vnext_utility_margin,
                        "classifier_anchor_mu": (
                            self.config.vnext_classifier_anchor_mu
                        ),
                    }
                    if self.vnext_policy is not None
                    else None
                ),
                "matched_non_mechanism_config_sha256": matched_config_sha256,
                "matched_vnext_search_context_sha256": (
                    matched_search_context_sha256
                    if self.vnext_policy is not None
                    else None
                ),
            },
            "reproducibility": {
                "deterministic": self.config.deterministic,
                "deterministic_snapshot": self.reproducibility_snapshot,
                "per_agent_initial_state_sha256": {
                    str(agent_id): value
                    for agent_id, value in sorted(
                        self.per_agent_initial_state_sha256.items()
                    )
                },
                "per_agent_initial_prompt_state_sha256": {
                    str(learner.agent_id): learner.initial_prompt_state_sha256
                    for learner in self.learners
                },
                "per_agent_initial_classifier_state_sha256": {
                    str(learner.agent_id): (learner.initial_classifier_state_sha256)
                    for learner in self.learners
                },
                "combined_initial_state_sha256": (self.combined_initial_state_sha256),
                "per_agent_final_training_state_sha256": {
                    str(agent_id): value
                    for agent_id, value in sorted(
                        per_agent_final_training_state_sha256.items()
                    )
                },
                "combined_final_training_state_sha256": (
                    combined_final_training_state_sha256
                ),
                "per_agent_classifier_seed": {
                    str(learner.agent_id): learner.classifier_seed
                    for learner in self.learners
                },
                "per_agent_prompt_seed": {
                    str(learner.agent_id): learner.prompt_seed
                    for learner in self.learners
                },
                "classifier_seed_policy": CLASSIFIER_SEED_POLICY,
                "prompt_seed_policy": PROMPT_SEED_POLICY,
                "dataloader_seed_policy": DATALOADER_SEED_POLICY,
            },
            "aia_per_communication_mib_definition": (
                "Absolute run AIA divided by cumulative communication MiB; this is "
                "not value_per_mb. Value per MB is computed only by matched-seed "
                "mode-vs-local comparisons in the summarizer."
            ),
            "accuracy_matrix_semantics": (
                "canonical matrix columns are canonical class tasks; continual metrics "
                "use each agent's task-order-aligned matrix. Agents share stage "
                "boundaries and differ only by cyclic task order"
            ),
            "query_key_semantics": (
                "equal-total-access baselines build routing keys from their effective "
                "optimizer set, which includes the otherwise reserved gate partition; "
                "audit-validation and test images never construct routing keys"
                if self.config.data_access_policy
                == "equal_total_labeled_access"
                and not self.method_gate_access_enabled
                else "all task-aware routing keys are fixed from each agent's optimizer-"
                "training indices using frozen-backbone/no-prompt representations; "
                "gate-calibration, audit-validation, and test images never construct "
                "routing keys, and test images are used only for read-only accuracy "
                "evaluation"
                if self.config.calibration_split_enabled
                else "all task-aware routing keys are fixed from each agent's train-only "
                "indices using frozen-backbone/no-prompt representations; test images "
                "are used only for logits and accuracy and never construct routing keys"
            ),
            "calibration_semantics": (
                {
                    "enabled": True,
                    "source": "agent_private_training_partition",
                    "roles": {
                        "optimizer_train": "parameter_updates_only",
                        "gate_calibration": (gate_role),
                        "audit_validation": (
                            "post-decision_cross_method_read_only_safety_audit_only"
                        ),
                    },
                    "all_three_pairwise_disjoint": True,
                    "data_access_policy": self.config.data_access_policy,
                    "effective_optimizer_includes_reserved_gate": bool(
                        self.config.data_access_policy
                        == "equal_total_labeled_access"
                        and not self.method_gate_access_enabled
                    ),
                    "disjoint_from_test": True,
                    "deterministic": True,
                    "total_heldout_fraction": self.config.calibration_fraction,
                    "gate_share_of_heldout": self.config.gate_calibration_share,
                    "audit_share_of_heldout": (
                        1.0 - self.config.gate_calibration_share
                    ),
                    "training_gate_enabled": self.training_utility_gate_enabled,
                    "evaluation_gate_enabled": (
                        self.effective_evaluation_calibration_enabled
                    ),
                    "shared_evaluation_calibration_enabled": (
                        self.shared_evaluation_calibration_enabled
                    ),
                    "batches_per_gate": (
                        self.config.utility_gate_batches
                        if self.training_utility_gate_enabled
                        or self.effective_evaluation_calibration_enabled
                        else 0
                    ),
                    "reserved_gate_partition_batch_limit": (
                        self.config.utility_gate_batches
                    ),
                    "batches_per_audit": self.config.utility_gate_batches,
                    "test_participates_in_gate": False,
                    "test_participates_in_audit": False,
                    "audit_feedback_to_decision_or_training": False,
                    "scientific_scope": (
                        "train-derived independent audit; not a test set and not a "
                        "final-accuracy guarantee"
                    ),
                }
                if self.config.calibration_split_enabled
                else {"enabled": False}
            ),
            "gate_calibration_deployment_cost_semantics": {
                "reserved_gate_calibration_example_count": (
                    "all examples in the deterministic matched gate-calibration "
                    "split, including modes that deliberately withhold it from the method"
                ),
                "method_accessible_retained_gate_example_count": (
                    "examples retained in and accessible through each learner's gate "
                    "dataset; zero when both training and evaluation gates are disabled"
                ),
                "gate_evaluated_example_count": (
                    "cumulative examples processed across gate decision events; this is "
                    "compute volume, not retained storage"
                ),
                "logical_raw_image_payload_estimate": (
                    "CIFAR-100 uint8 logical raw-image payload lower-bound estimate: "
                    "3*32*32 bytes per example"
                ),
                "logical_raw_image_payload_estimate_excludes": (
                    "Python objects, torchvision Dataset/Subset bookkeeping, decoded "
                    "images, transforms, allocator overhead, and processed tensors"
                ),
                "metrics_location": "system_metrics",
            },
            "independent_audit_metric_definitions": (
                {
                    "harmful_candidate": "independent_audit_gain < 0",
                    "harmful_use_rate": (
                        "harmful actually-used candidates / all actually-used candidates"
                    ),
                    "harmful_avoidance_rate": (
                        "harmful not-used candidates / all harmful candidates"
                    ),
                    "candidate_harm_magnitude_mean": (
                        "sum(abs(negative candidate gain)) / harmful candidates"
                    ),
                    "harm_per_used_candidate": (
                        "sum(abs(negative gains among actually-used candidates)) / "
                        "all actually-used candidates"
                    ),
                    "bundle_gain_mean": (
                        "sum(actual nonempty training-bundle gain) / nonempty bundles"
                    ),
                    "harmful_bundle_rate": (
                        "harmful actual nonempty bundles / actual nonempty bundles"
                    ),
                    "bundle_harm_magnitude_mean": (
                        "sum(abs(negative actual bundle gain)) / harmful bundles"
                    ),
                    "bundle_harm_per_nonempty_bundle": (
                        "sum(abs(negative actual bundle gain)) / all nonempty "
                        "actual training bundles"
                    ),
                    "normalized_bundle_harm": (
                        "abs(negative actual bundle gain) / max(abs(local loss), 1e-12)"
                    ),
                    "candidate_use_coverage": (
                        "actually-used candidates / independently audited candidates"
                    ),
                    "candidate_gain_scope": (
                        "candidate used alone at unit prompt scale; diagnostic only, "
                        "not scaled by the method's final training weight"
                    ),
                    "primary_fusion_scope": (
                        "final bundle evaluated with the method's actual training weights"
                    ),
                    "event_dependence": (
                        "the fixed audit-validation samples are reused across rounds; "
                        "audit events are not independent statistical samples"
                    ),
                    "empty_denominator": "null",
                    "interpretation": (
                        "train-derived independent receiver audit, not test accuracy "
                        "and not a final-accuracy guarantee"
                    ),
                }
                if self._v2_schema
                else {"enabled": False}
            ),
            **(
                {
                    "wall_time_metric_definitions": {
                        "instrumented_run_wall_time_sec": (
                            "end-to-end run elapsed time including independent audit"
                        ),
                        "independent_audit_wall_time_sec": (
                            "primary applied-bundle measurement instrumentation only"
                        ),
                        "proposal_only_independent_audit_wall_time_sec": (
                            "additional rejected-proposal measurement instrumentation; "
                            "passed proposals reuse the primary applied audit"
                        ),
                        "comparable_run_wall_time_excluding_independent_audit_sec": (
                            "instrumented run time minus primary and proposal-only "
                            "independent-audit instrumentation; training-gate and shared "
                            "evaluation-calibration time remain included as algorithm "
                            "costs; gate time remains included"
                        ),
                    }
                }
                if self._v2_schema
                else {}
            ),
            "accuracy_matrix_aggregate": canonical.tolist(),
            "accuracy_matrix_order_aligned": aligned.tolist(),
            "continual_metrics": metrics,
            "system_metrics": system_metrics,
        }

    def _save_accuracy_matrices(self, run_dir: Path) -> None:
        aggregate_rows = [
            {
                "stage": stage,
                **{f"task_{task}": value for task, value in enumerate(row)},
            }
            for stage, row in enumerate(self.aggregate_canonical_matrix)
        ]
        columns = ["stage"] + [f"task_{task}" for task in range(self.config.num_tasks)]
        self._write_csv(
            run_dir / "accuracy_matrix_aggregate.csv", aggregate_rows, columns
        )
        per_agent_rows = []
        for agent_id, matrix in enumerate(self.agent_stage_matrices):
            for stage, row in enumerate(matrix):
                for task_id, value in enumerate(row):
                    per_agent_rows.append(
                        {
                            "agent_id": agent_id,
                            "stage": stage,
                            "task_id": task_id,
                            "accuracy": value,
                        }
                    )
        self._write_csv(
            run_dir / "accuracy_matrix_per_agent.csv",
            per_agent_rows,
            ("agent_id", "stage", "task_id", "accuracy"),
        )
        payload = {
            "aggregate_canonical": self.aggregate_canonical_matrix,
            "per_agent_canonical": self.agent_stage_matrices,
            "task_orders": [list(learner.task_order) for learner in self.learners],
            "initial_baseline_per_agent": self._baseline_per_agent,
        }
        (run_dir / "accuracy_matrices.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )

    def run(self) -> dict[str, Any]:
        if (
            self.config.existing_run_policy == "resume"
            and (self.config.run_dir / "summary.json").is_file()
        ):
            return json.loads(
                (self.config.run_dir / "summary.json").read_text(encoding="utf-8")
            )
        started = time.perf_counter()
        if self.config.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._baseline_per_agent = self._evaluate_all_agents(round_id=0)
        for round_id in range(self.config.rounds):
            if self._v2_schema:
                # Every V2 comparison mode shares this order. Receiver decisions
                # and use_now fusion therefore refer to the same local task.
                self._exchange_round(round_id)
                self._retrieve_round(round_id)
                self._admit_local_packets(round_id)
                if is_centralized_baseline_mode(self.config.mode):
                    self._aggregate_powder_round(round_id)
            else:
                self._retrieve_round(round_id)
                self._admit_local_packets(round_id)
                self._exchange_round(round_id)
            if (round_id + 1) % self.config.task_duration_rounds == 0 and len(
                self.aggregate_canonical_matrix
            ) < self.config.num_tasks:
                self._snapshot_stage(round_id)
            self._record_causal_trajectory(round_id)
            self._record_round_metrics(round_id)
        if self._v2_schema:
            self._counters["transient_discarded_at_run_end_count"] = sum(
                len(items) for items in self._transient_prompts
            )
            for items in self._transient_prompts:
                items.clear()
        summary = self._summary(time.perf_counter() - started)
        run_dir = self.config.run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(self.config.to_dict(), sort_keys=True), encoding="utf-8"
        )
        (run_dir / "partition.json").write_text(
            json.dumps(
                {
                    **self.task_data.partition_descriptor,
                    "partition_hash": self.task_data.partition_hash,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (run_dir / "preflight.json").write_text(
            json.dumps(self.preflight_report, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._write_csv(
            run_dir / "round_metrics.csv",
            self.round_metrics,
            self.round_metrics[0].keys(),
        )
        self._write_csv(
            run_dir / "transfer_events.csv",
            self.transfer_events,
            IMAGE_TRANSFER_COLUMNS if self._v2_schema else TRANSFER_COLUMNS,
        )
        self._write_csv(
            run_dir / "retrieval_events.csv",
            self.retrieval_events,
            (
                V2_IMAGE_RETRIEVAL_COLUMNS
                if self._v2_schema
                else LEGACY_IMAGE_RETRIEVAL_COLUMNS
            ),
        )
        if self._v2_schema:
            self._write_csv(
                run_dir / "receiver_calibration_bundle_audit.csv",
                self.bundle_audit_events,
                V2_BUNDLE_AUDIT_COLUMNS,
            )
            self._write_csv(
                run_dir / "vnext_persistent_writeback_events.csv",
                self.vnext_persistent_writeback_events,
                VNEXT_PERSISTENT_WRITEBACK_COLUMNS,
            )
            self._write_csv(
                run_dir / "vnext_bundle_veto_events.csv",
                self.vnext_bundle_veto_events,
                VNEXT_BUNDLE_VETO_COLUMNS,
            )
            self._write_csv(
                run_dir / "vnext_bundle_repair_events.csv",
                self.vnext_bundle_repair_events,
                VNEXT_BUNDLE_REPAIR_COLUMNS,
            )
            if self.config.causal_writeback_enabled:
                if not self.causal_writeback_events:
                    raise RuntimeError(
                        "Causal writeback run completed without a target event"
                    )
                self._write_csv(
                    run_dir / "causal_writeback_event.csv",
                    self.causal_writeback_events,
                    CAUSAL_WRITEBACK_COLUMNS,
                )
                self._write_csv(
                    run_dir / "causal_writeback_trajectory.csv",
                    self.causal_trajectory_events,
                    CAUSAL_TRAJECTORY_COLUMNS,
                )
        self._write_csv(run_dir / "cache_events.csv", self.cache_events, CACHE_COLUMNS)
        self._save_accuracy_matrices(run_dir)
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        (run_dir / "summary.yaml").write_text(
            yaml.safe_dump(summary, sort_keys=True), encoding="utf-8"
        )
        return summary
