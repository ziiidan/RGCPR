from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

from .baseline_adapters import (
    BASELINE_MODES,
    CALIBRATED_FAIR_MODES,
    CORE_FAIR_MODES,
    LEGACY_BASELINE_MODES,
    NATIVE_FAIR_MODES,
    NATIVE_BASELINE_MODES,
)


@dataclass(frozen=True)
class ModePolicies:
    retention: str
    transmission: str
    allow_relay: bool
    training_utility_gate: bool = False
    evaluation_utility_gate: bool = False
    training_fusion: str = "semantic_weighted_blocks"
    requires_update_signature: bool = False


@dataclass(frozen=True)
class VNextPolicy:
    compatibility_prefilter: bool
    retention_aware_gate: bool
    fusion: str
    classifier_anchor: bool
    evaluation_calibration: bool
    update_signature: bool = True
    persistent_profile: str | None = None
    cached_candidate_source: bool = False
    bundle_veto_threshold: float | None = None
    bundle_repair_strategy: str | None = None
    proposal_source: str = "vnext"
    bundle_acceptance_policy: str = "utility"


RECEIVER_GUIDED_VNEXT_POLICIES = {
    "receiver_guided_vnext_additive": VNextPolicy(
        True, True, "additive_blocks", True, False
    ),
    "receiver_guided_vnext_no_prefilter": VNextPolicy(
        False, True, "convex_prompt", True, False
    ),
    "receiver_guided_vnext_current_gate": VNextPolicy(
        True, False, "convex_prompt", True, False
    ),
    "receiver_guided_vnext_no_classifier_anchor": VNextPolicy(
        True, True, "convex_prompt", False, False
    ),
    "receiver_guided_vnext_core": VNextPolicy(True, True, "convex_prompt", True, False),
    "receiver_guided_vnext_persistent_no_risk_gate": VNextPolicy(
        True, False, "convex_prompt", True, False
    ),
    "receiver_guided_vnext_persistent_core": VNextPolicy(
        True, True, "convex_prompt", True, False
    ),
    "receiver_guided_vnext_persistent_soft70": VNextPolicy(
        True, True, "convex_prompt", True, False, True, "soft70", False
    ),
    "receiver_guided_vnext_persistent_soft50": VNextPolicy(
        True, True, "convex_prompt", True, False, True, "soft50", False
    ),
    "receiver_guided_vnext_persistent_sample_soft": VNextPolicy(
        True, True, "convex_prompt", True, False, True, "sample_soft", False
    ),
    "receiver_guided_vnext_persistent_adaptive_soft": VNextPolicy(
        True, True, "convex_prompt", True, False, True, "adaptive_soft", False
    ),
    "receiver_guided_vnext_persistent_risk_budget": VNextPolicy(
        True, True, "convex_prompt", True, False, True, "risk_budget", False
    ),
    "receiver_guided_vnext_cached_sample_soft": VNextPolicy(
        True, True, "convex_prompt", True, False, True, "cached_sample_soft", True
    ),
    "receiver_guided_vnext_cached_sample_soft_veto0": VNextPolicy(
        True,
        True,
        "convex_prompt",
        True,
        False,
        True,
        "cached_sample_soft",
        True,
        0.00,
    ),
    "receiver_guided_vnext_cached_sample_soft_veto001": VNextPolicy(
        True,
        True,
        "convex_prompt",
        True,
        False,
        True,
        "cached_sample_soft",
        True,
        0.01,
    ),
    "receiver_guided_vnext_cached_sample_soft_backoff": VNextPolicy(
        True,
        True,
        "convex_prompt",
        True,
        False,
        True,
        "cached_sample_soft",
        True,
        None,
        "backoff",
        "s6",
    ),
    "receiver_guided_vnext_cached_sample_soft_prune": VNextPolicy(
        True,
        True,
        "convex_prompt",
        True,
        False,
        True,
        "cached_sample_soft",
        True,
        None,
        "prune",
        "s6",
    ),
    "receiver_guided_vnext_cached_sample_soft_prune_backoff": VNextPolicy(
        True,
        True,
        "convex_prompt",
        True,
        False,
        True,
        "cached_sample_soft",
        True,
        None,
        "prune_backoff",
        "s6",
    ),
    "receiver_guided_vnext_lru_backoff": VNextPolicy(
        False,
        True,
        "convex_prompt",
        True,
        False,
        False,
        None,
        True,
        None,
        "backoff",
        "native_lru",
    ),
    "receiver_guided_vnext_lru_prune_backoff": VNextPolicy(
        False,
        True,
        "convex_prompt",
        True,
        False,
        False,
        None,
        True,
        None,
        "prune_backoff",
        "native_lru",
    ),
    "receiver_guided_vnext_cached_lru_hard_guard": VNextPolicy(
        False,
        True,
        "convex_prompt",
        False,
        False,
        False,
        None,
        True,
        None,
        "hard_fallback",
        "native_lru",
        "accuracy_first_risk_guard",
    ),
    "receiver_guided_vnext_cached_lru_guard_prune": VNextPolicy(
        False,
        True,
        "convex_prompt",
        False,
        False,
        False,
        None,
        True,
        None,
        "mass_to_local_prune",
        "native_lru",
        "accuracy_first_risk_guard",
    ),
    "receiver_guided_vnext_cached_lru_guard_backoff": VNextPolicy(
        False,
        True,
        "convex_prompt",
        False,
        False,
        False,
        None,
        True,
        None,
        "backoff",
        "native_lru",
        "accuracy_first_risk_guard",
    ),
    "receiver_guided_vnext_cached_lru_guard": VNextPolicy(
        False,
        True,
        "convex_prompt",
        False,
        False,
        False,
        None,
        True,
        None,
        "mass_to_local_prune_backoff",
        "native_lru",
        "accuracy_first_risk_guard",
    ),
    "receiver_guided_vnext_cached_fresh_adaptive": VNextPolicy(
        True, True, "convex_prompt", True, False, True, "cached_fresh_adaptive", True
    ),
    "receiver_guided_vnext": VNextPolicy(True, True, "convex_prompt", True, True),
}


SEMANTIC_PROMPT_MODE_POLICIES = {
    "local_only": ModePolicies("semantic", "none", False),
    "direct_contact": ModePolicies("semantic", "semantic", False),
    "prompt_lru": ModePolicies("lru", "lru", True),
    "prompt_random": ModePolicies("random", "random", True),
    "semantic_relay": ModePolicies("semantic", "semantic", True),
    "semantic_keep_lru_tx": ModePolicies("semantic", "lru", True),
    "lru_keep_semantic_tx": ModePolicies("lru", "semantic", True),
    "receiver_guided_no_gate": ModePolicies(
        "semantic", "receiver_guided", True, False, False
    ),
    "receiver_guided_eval_gate_only": ModePolicies(
        "semantic", "receiver_guided", True, False, True
    ),
    "semantic_relay_receiver_gate": ModePolicies(
        "semantic", "semantic", True, True, True
    ),
    "semantic_relay_training_gate_no_eval": ModePolicies(
        "semantic", "semantic", True, True, False
    ),
    "receiver_guided_no_eval_reselection": ModePolicies(
        "semantic", "receiver_guided", True, True, False
    ),
    "receiver_guided": ModePolicies("semantic", "receiver_guided", True, True, True),
    "receiver_guided_vnext_additive": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_additive_blocks",
        True,
    ),
    "receiver_guided_vnext_no_prefilter": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_convex_prompt",
        True,
    ),
    "receiver_guided_vnext_current_gate": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_convex_prompt",
        True,
    ),
    "receiver_guided_vnext_no_classifier_anchor": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_convex_prompt",
        True,
    ),
    "receiver_guided_vnext_core": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_convex_prompt",
        True,
    ),
    "receiver_guided_vnext_persistent_no_risk_gate": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        False,
        False,
        "vnext_persistent_convex_prompt",
        True,
    ),
    "receiver_guided_vnext_persistent_core": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_convex_prompt",
        True,
    ),
    "receiver_guided_vnext_persistent_soft70": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_soft_prompt",
        True,
    ),
    "receiver_guided_vnext_persistent_soft50": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_soft_prompt",
        True,
    ),
    "receiver_guided_vnext_persistent_sample_soft": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_soft_prompt",
        True,
    ),
    "receiver_guided_vnext_persistent_adaptive_soft": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_soft_prompt",
        True,
    ),
    "receiver_guided_vnext_persistent_risk_budget": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_risk_budget_prompt",
        True,
    ),
    "receiver_guided_vnext_cached_sample_soft": ModePolicies(
        "lru",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_soft_prompt",
        True,
    ),
    "receiver_guided_vnext_cached_sample_soft_veto0": ModePolicies(
        "lru",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_soft_bundle_veto_prompt",
        True,
    ),
    "receiver_guided_vnext_cached_sample_soft_veto001": ModePolicies(
        "lru",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_soft_bundle_veto_prompt",
        True,
    ),
    "receiver_guided_vnext_cached_sample_soft_backoff": ModePolicies(
        "lru",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_bundle_repair_prompt",
        True,
    ),
    "receiver_guided_vnext_cached_sample_soft_prune": ModePolicies(
        "lru",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_bundle_repair_prompt",
        True,
    ),
    "receiver_guided_vnext_cached_sample_soft_prune_backoff": ModePolicies(
        "lru",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_bundle_repair_prompt",
        True,
    ),
    "receiver_guided_vnext_lru_backoff": ModePolicies(
        "lru",
        "lru",
        True,
        True,
        False,
        "native_lru_proposal_bundle_repair_prompt",
        False,
    ),
    "receiver_guided_vnext_lru_prune_backoff": ModePolicies(
        "lru",
        "lru",
        True,
        True,
        False,
        "native_lru_proposal_bundle_repair_prompt",
        False,
    ),
    "receiver_guided_vnext_cached_lru_hard_guard": ModePolicies(
        "lru",
        "lru",
        True,
        True,
        False,
        "accuracy_first_guarded_cached_lru_writeback",
        False,
    ),
    "receiver_guided_vnext_cached_lru_guard_prune": ModePolicies(
        "lru",
        "lru",
        True,
        True,
        False,
        "accuracy_first_guarded_cached_lru_writeback",
        False,
    ),
    "receiver_guided_vnext_cached_lru_guard_backoff": ModePolicies(
        "lru",
        "lru",
        True,
        True,
        False,
        "accuracy_first_guarded_cached_lru_writeback",
        False,
    ),
    "receiver_guided_vnext_cached_lru_guard": ModePolicies(
        "lru",
        "lru",
        True,
        True,
        False,
        "accuracy_first_guarded_cached_lru_writeback",
        False,
    ),
    "receiver_guided_vnext_cached_fresh_adaptive": ModePolicies(
        "lru",
        "receiver_guided",
        True,
        True,
        False,
        "vnext_persistent_soft_prompt",
        True,
    ),
    "receiver_guided_vnext": ModePolicies(
        "semantic",
        "receiver_guided",
        True,
        True,
        True,
        "vnext_convex_prompt",
        True,
    ),
    "fedavg_prompt": ModePolicies(
        "lru", "lru", False, False, False, "fedavg_persistent_writeback"
    ),
    "fedprox_prompt": ModePolicies(
        "lru", "lru", False, False, False, "fedprox_persistent_writeback"
    ),
    "cached_prompt_lru": ModePolicies(
        "lru", "lru", True, False, False, "cached_lru_persistent_writeback"
    ),
    "c2prompt_contact": ModePolicies(
        "lru", "lru", False, False, False, "c2prompt_persistent_writeback"
    ),
    "dcfcl_contact": ModePolicies(
        "lru",
        "lru",
        False,
        False,
        False,
        "dcfcl_persistent_writeback",
        True,
    ),
    "pick_a_back_prompt": ModePolicies(
        "lru", "lru", False, False, False, "pick_a_back_single_prompt_writeback"
    ),
    "powder_centralized": ModePolicies(
        "lru", "none", False, False, False, "powder_task_prompt_server_average"
    ),
    "fedavg_prompt_legacy_adapted": ModePolicies(
        "lru", "lru", False, False, False, "legacy_fedavg_transient_average"
    ),
    "fedprox_prompt_legacy_adapted": ModePolicies(
        "lru", "lru", False, False, False, "legacy_fedprox_transient_average"
    ),
    "cached_prompt_lru_legacy_adapted": ModePolicies(
        "lru", "lru", True, False, False, "legacy_cached_transient_average"
    ),
    "c2prompt_contact_legacy_adapted": ModePolicies(
        "lru", "lru", False, False, False, "legacy_c2prompt_transient_average"
    ),
    "dcfcl_contact_legacy_adapted": ModePolicies(
        "lru",
        "lru",
        False,
        False,
        False,
        "legacy_dcfcl_transient_average",
        True,
    ),
}

SEMANTIC_PROMPT_MODES = tuple(SEMANTIC_PROMPT_MODE_POLICIES)
RECEIVER_GUIDED_V3_MODES = (
    "receiver_guided_no_gate",
    "semantic_relay_receiver_gate",
    "receiver_guided_no_eval_reselection",
    "receiver_guided",
)
RECEIVER_GUIDED_CAUSAL_FACTORIAL_MODES = (
    *RECEIVER_GUIDED_V3_MODES,
    "receiver_guided_eval_gate_only",
    "semantic_relay_training_gate_no_eval",
)
RECEIVER_GUIDED_VNEXT_MODES = tuple(RECEIVER_GUIDED_VNEXT_POLICIES)
RECEIVER_GUIDED_VNEXT_PERSISTENT_MODES = (
    "receiver_guided_vnext_persistent_no_risk_gate",
    "receiver_guided_vnext_persistent_core",
    "receiver_guided_vnext_persistent_soft70",
    "receiver_guided_vnext_persistent_soft50",
    "receiver_guided_vnext_persistent_sample_soft",
    "receiver_guided_vnext_persistent_adaptive_soft",
    "receiver_guided_vnext_persistent_risk_budget",
    "receiver_guided_vnext_cached_sample_soft",
    "receiver_guided_vnext_cached_sample_soft_veto0",
    "receiver_guided_vnext_cached_sample_soft_veto001",
    "receiver_guided_vnext_cached_sample_soft_backoff",
    "receiver_guided_vnext_cached_sample_soft_prune",
    "receiver_guided_vnext_cached_sample_soft_prune_backoff",
    "receiver_guided_vnext_lru_backoff",
    "receiver_guided_vnext_lru_prune_backoff",
    "receiver_guided_vnext_cached_lru_hard_guard",
    "receiver_guided_vnext_cached_lru_guard_prune",
    "receiver_guided_vnext_cached_lru_guard_backoff",
    "receiver_guided_vnext_cached_lru_guard",
    "receiver_guided_vnext_cached_fresh_adaptive",
)
BASELINE_COMPARISON_MODES = tuple(BASELINE_MODES)
BASELINE_NATIVE_MODES = tuple(NATIVE_BASELINE_MODES)
BASELINE_LEGACY_MODES = tuple(LEGACY_BASELINE_MODES)
BASELINE_NATIVE_FAIR_MODES = tuple(NATIVE_FAIR_MODES)
BASELINE_CORE_FAIR_MODES = tuple(CORE_FAIR_MODES)
BASELINE_CALIBRATED_FAIR_MODES = tuple(CALIBRATED_FAIR_MODES)


def policies_for_mode(mode: str) -> ModePolicies:
    try:
        return SEMANTIC_PROMPT_MODE_POLICIES[mode]
    except KeyError as error:
        raise ValueError(f"Unknown semantic-prompt mode: {mode}") from error


def vnext_policy_for_mode(mode: str) -> VNextPolicy | None:
    return RECEIVER_GUIDED_VNEXT_POLICIES.get(mode)


@dataclass(frozen=True)
class SemanticPromptConfig:
    """Configuration for RGCPR protocol and image experiments."""

    experiment_name: str = "semantic_prompt_smoke"
    phase: str = "smoke"
    mode: str = "semantic_relay"
    backend: str = "synthetic"
    dataset: str = "synthetic"
    seed: int = 1
    deterministic: bool = True
    rounds: int = 12
    output_dir: str = "outputs_semantic_prompt"

    num_agents: int = 5
    num_tasks: int = 5
    num_classes: int = 10
    classes_per_task: int = 2
    task_duration_rounds: int = 3
    prompt_dim: int = 16
    key_dim: int = 16
    local_packet_interval: int = 3

    mobility_kind: str = "chain"
    contacts_per_round: int = 2
    random_contact_probability: float = 0.35

    max_packet_bytes: int = 16384
    cache_capacity_packets: int = 8
    cache_capacity_bytes: int = 131072
    contact_byte_budget: int = 65536
    retrieval_top_k: int = 2
    max_hops: int = 4
    minimum_transmission_packet_age_rounds: int = 0

    coverage_weight: float = 1.00
    alignment_weight: float = 0.80
    novelty_weight: float = 0.70
    source_diversity_weight: float = 0.35
    age_penalty_weight: float = 0.04
    hop_penalty_weight: float = 0.04
    age_normalizer: float = 10.0
    hop_normalizer: float = 4.0
    byte_cost_exponent: float = 1.0

    proxy_local_gain: float = 0.12
    proxy_retrieval_gain: float = 0.08
    proxy_forgetting_rate: float = 0.01

    data_root: str = "data"
    download_data: bool = False
    device: str = "cpu"
    require_cuda: bool = False
    vit_model: str = "vit_b_16"
    pretrained_weights: str = "imagenet1k_v1"
    allow_weight_download: bool = False
    image_size: int = 224
    batch_size: int = 16
    num_workers: int = 4
    local_epochs: int = 1
    learning_rate: float = 0.01
    weight_decay: float = 0.0
    prompt_layers: tuple[int, ...] = (4, 5, 6)
    prompt_tokens_per_layer: int = 8
    vit_hidden_dim: int = 768
    max_train_batches: int = 0
    max_eval_batches: int = 0
    query_key_batches: int = 1
    task_schedule: str = "cyclic_order_shifted"
    partition_strategy: str = "class_balanced"
    dirichlet_alpha: float = 0.30
    dirichlet_min_examples_per_class: int = 20
    data_access_policy: str = "matched_reserved_split"
    existing_run_policy: str = "overwrite"
    expected_packets_per_direction_min: int = 0
    expected_packets_per_direction_max: int = 0

    # V2 is opt-in so existing YAML files retain their original data and
    # exchange semantics.
    receiver_guided_protocol_enabled: bool = False
    # None resolves from mode. Resolved configs always serialize concrete
    # booleans and explicit values must agree with the registered mode.
    descriptor_pull_enabled: bool | None = None
    training_utility_gate_enabled: bool | None = None
    evaluation_utility_gate_enabled: bool | None = None
    calibration_split_enabled: bool = False
    calibration_fraction: float = 0.10
    gate_calibration_share: float = 0.50
    calibration_seed_offset: int = 260_721
    utility_gate_batches: int = 1
    utility_min_gain: float = 0.0
    receiver_request_top_k: int = 4
    transient_ttl_rounds: int = 1

    # Unified adapted-baseline campaign. ``shared_evaluation_calibration`` is
    # orthogonal to the native receiver-guided training gate.
    comparison_track: str = "legacy"
    shared_evaluation_calibration_enabled: bool = False
    fedprox_mu: float = 0.01
    dcfcl_update_signature_dim: int = 64
    dcfcl_model_similarity_weight: float = 0.50
    dcfcl_affinity_threshold: float = 0.0

    # Receiver-guided vNext. These values are public, fixed protocol/model
    # parameters and are never derived from audit or test data.
    vnext_class_compatibility_weight: float = 1.0
    vnext_semantic_alignment_weight: float = 1.0
    vnext_update_coherence_weight: float = 0.5
    vnext_compatibility_threshold: float = 0.5
    vnext_request_top_k: int = 2
    vnext_retention_lambda: float = 0.5
    vnext_retention_reduction: str = "max"
    vnext_retention_gate_batches: int = 1
    vnext_utility_margin: float = 0.0
    vnext_convex_local_alpha: float = 0.7
    vnext_classifier_anchor_mu: float = 0.01
    vnext_soft_risk_center: float = 0.01
    vnext_soft_risk_temperature: float = 0.02
    vnext_soft_risk_hard_floor: float = -0.02
    vnext_risk_budget: float = 0.02
    vnext_freshness_age_decay: float = 0.25
    vnext_freshness_hop_decay: float = 0.15
    vnext_guard_current_gain_floor: float = -0.005
    vnext_guard_old_task_risk_budget: float = 0.03
    vnext_guard_gain_risk_credit: float = 2.0

    # Frozen-method causal writeback and stress-test controls. These controls
    # alter only the experiment environment or one explicitly declared
    # writeback event; the registered RGCPR policy and thresholds stay fixed.
    stress_scenario: str = "none"
    stress_level: str = "none"
    stress_source_agents: tuple[int, ...] = (0, 1)
    stress_receiver_agents: tuple[int, ...] = (3, 4)
    stress_isolation_start_round: int = 2
    stress_isolation_end_round: int = 5
    stress_shock_round: int = 6
    stress_observation_horizon: int = 4
    stress_min_packet_age_rounds: int = 4
    stress_candidate_count: int = 4
    unreliable_corruption_kind: str = "symmetric_label_noise"
    unreliable_label_noise_rate: float = 0.20
    unreliable_start_round: int = 2
    unreliable_end_round: int = 5
    complementary_dominant_fraction: float = 0.90
    causal_writeback_enabled: bool = False
    causal_require_guard_change: bool = True
    causal_writeback_branch: str = "guard"
    causal_target_round: int = -1
    causal_target_agent: int = -1
    causal_expected_pre_state_sha256: str = ""

    def validate(self) -> None:
        policies_for_mode(self.mode)
        if not isinstance(self.deterministic, bool):
            raise ValueError("deterministic must be a boolean")
        if self.phase not in {"smoke", "p0", "pilot", "preregistered", "formal"}:
            raise ValueError(
                "phase must be smoke, p0, pilot, preregistered, or formal"
            )
        if self.backend not in {"synthetic", "powder", "torchvision_vit"}:
            raise ValueError("backend must be synthetic, powder, or torchvision_vit")
        if self.dataset not in {"synthetic", "cifar10", "cifar100", "imagenet_r"}:
            raise ValueError(
                "dataset must be synthetic, cifar10, cifar100, or imagenet_r"
            )
        if self.backend == "synthetic" and self.dataset != "synthetic":
            raise ValueError("The synthetic backend requires dataset: synthetic")
        if self.backend == "powder" and self.dataset == "synthetic":
            raise ValueError("The powder backend requires cifar100 or imagenet_r")
        if self.backend == "torchvision_vit" and self.dataset not in {
            "cifar10",
            "cifar100",
        }:
            raise ValueError("The torchvision_vit backend requires cifar10 or cifar100")
        if self.mobility_kind not in {"chain", "ring", "random", "all_to_all"}:
            raise ValueError("mobility_kind must be chain, ring, random, or all_to_all")
        if self.partition_strategy not in {
            "class_balanced",
            "dirichlet",
            "complementary_pair",
        }:
            raise ValueError(
                "partition_strategy must be class_balanced, dirichlet, or "
                "complementary_pair"
            )
        if self.dirichlet_alpha <= 0.0:
            raise ValueError("dirichlet_alpha must be positive")
        if self.dirichlet_min_examples_per_class < 3:
            raise ValueError(
                "dirichlet_min_examples_per_class must be at least 3 so the "
                "optimizer/gate/audit split remains defined"
            )
        if (
            self.partition_strategy in {"dirichlet", "complementary_pair"}
            and self.calibration_split_enabled
            and int(
                round(
                    self.dirichlet_min_examples_per_class
                    * self.calibration_fraction
                )
            )
            < 2
        ):
            raise ValueError(
                "Non-IID minimum and calibration_fraction must reserve at "
                "least two held-out examples per agent/task/class"
            )
        if self.stress_scenario not in {
            "none",
            "stale_burst",
            "unreliable_peer",
            "complementary_mismatch",
        }:
            raise ValueError(
                "stress_scenario must be none, stale_burst, unreliable_peer, "
                "or complementary_mismatch"
            )
        if self.stress_level not in {"none", "moderate", "severe", "smoke"}:
            raise ValueError(
                "stress_level must be none, moderate, severe, or smoke"
            )
        if not isinstance(self.causal_require_guard_change, bool):
            raise ValueError("causal_require_guard_change must be a boolean")
        source_agents = tuple(int(value) for value in self.stress_source_agents)
        receiver_agents = tuple(int(value) for value in self.stress_receiver_agents)
        stress_agents_active = bool(
            self.stress_scenario != "none"
            or self.partition_strategy == "complementary_pair"
        )
        if stress_agents_active:
            if len(set(source_agents)) != len(source_agents) or len(
                set(receiver_agents)
            ) != len(receiver_agents):
                raise ValueError("stress agent lists cannot contain duplicates")
            if not source_agents or not receiver_agents:
                raise ValueError(
                    "stress source and receiver agent lists cannot be empty"
                )
            if set(source_agents) & set(receiver_agents):
                raise ValueError(
                    "stress source and receiver agents must be disjoint"
                )
            if any(
                value < 0 or value >= self.num_agents
                for value in (*source_agents, *receiver_agents)
            ):
                raise ValueError("stress agent ids must be valid configured agents")
        if not 0.5 < self.complementary_dominant_fraction < 1.0:
            raise ValueError("complementary_dominant_fraction must be in (0.5, 1.0)")
        if not 0.0 <= self.unreliable_label_noise_rate < 1.0:
            raise ValueError("unreliable_label_noise_rate must be in [0, 1)")
        if self.unreliable_corruption_kind not in {
            "none",
            "symmetric_label_noise",
        }:
            raise ValueError(
                "unreliable_corruption_kind must be none or symmetric_label_noise"
            )
        nonnegative_stress_values = {
            "stress_isolation_start_round": self.stress_isolation_start_round,
            "stress_isolation_end_round": self.stress_isolation_end_round,
            "stress_shock_round": self.stress_shock_round,
            "stress_observation_horizon": self.stress_observation_horizon,
            "stress_min_packet_age_rounds": self.stress_min_packet_age_rounds,
            "unreliable_start_round": self.unreliable_start_round,
            "unreliable_end_round": self.unreliable_end_round,
        }
        if any(value < 0 for value in nonnegative_stress_values.values()):
            raise ValueError("stress round and horizon controls must be non-negative")
        if self.stress_isolation_start_round > self.stress_isolation_end_round:
            raise ValueError("stress isolation start must not exceed isolation end")
        if self.unreliable_start_round > self.unreliable_end_round:
            raise ValueError("unreliable start must not exceed unreliable end")
        if self.stress_candidate_count <= 0:
            raise ValueError("stress_candidate_count must be positive")
        if self.causal_writeback_branch not in {"guard", "no_guard"}:
            raise ValueError("causal_writeback_branch must be guard or no_guard")
        if self.causal_writeback_enabled:
            if self.mode != "receiver_guided_vnext_cached_lru_guard_prune":
                raise ValueError(
                    "causal writeback requires the frozen RGCPR guard-prune mode"
                )
            if self.backend != "torchvision_vit":
                raise ValueError("causal writeback requires torchvision_vit")
            if self.causal_writeback_branch == "no_guard":
                if self.causal_target_round < 0 or self.causal_target_agent < 0:
                    raise ValueError(
                        "no_guard causal replay requires a target round and agent"
                    )
                if not self.causal_expected_pre_state_sha256:
                    raise ValueError(
                        "no_guard causal replay requires the expected pre-state hash"
                    )
        if (
            self.stress_scenario == "complementary_mismatch"
            and self.partition_strategy != "complementary_pair"
        ):
            raise ValueError(
                "complementary_mismatch requires partition_strategy="
                "complementary_pair"
            )
        if self.data_access_policy not in {
            "matched_reserved_split",
            "equal_total_labeled_access",
        }:
            raise ValueError(
                "data_access_policy must be matched_reserved_split or "
                "equal_total_labeled_access"
            )
        positive_ints = {
            "rounds": self.rounds,
            "num_agents": self.num_agents,
            "num_tasks": self.num_tasks,
            "num_classes": self.num_classes,
            "classes_per_task": self.classes_per_task,
            "task_duration_rounds": self.task_duration_rounds,
            "prompt_dim": self.prompt_dim,
            "key_dim": self.key_dim,
            "local_packet_interval": self.local_packet_interval,
            "contacts_per_round": self.contacts_per_round,
            "max_packet_bytes": self.max_packet_bytes,
            "cache_capacity_packets": self.cache_capacity_packets,
            "cache_capacity_bytes": self.cache_capacity_bytes,
            "contact_byte_budget": self.contact_byte_budget,
            "retrieval_top_k": self.retrieval_top_k,
            "max_hops": self.max_hops,
        }
        invalid = [name for name, value in positive_ints.items() if value <= 0]
        if invalid:
            raise ValueError(f"These values must be positive: {', '.join(invalid)}")
        if self.num_agents < 2:
            raise ValueError("num_agents must be at least 2")
        if self.classes_per_task > self.num_classes:
            raise ValueError("classes_per_task cannot exceed num_classes")
        if self.backend == "synthetic" and self.prompt_dim != self.key_dim:
            raise ValueError(
                "The mechanism proxy currently requires prompt_dim == key_dim"
            )
        if self.backend == "torchvision_vit":
            if self.num_tasks * self.classes_per_task != self.num_classes:
                raise ValueError(
                    "CIFAR Class-IL requires num_tasks * classes_per_task == num_classes"
                )
            if self.vit_model not in {"vit_b_16", "injectable_test"}:
                raise ValueError("vit_model must be vit_b_16 or injectable_test")
            if self.pretrained_weights not in {"imagenet1k_v1", "default", "none"}:
                raise ValueError(
                    "pretrained_weights must be imagenet1k_v1, default, or none"
                )
            expected_prompt_dim = (
                len(self.prompt_layers)
                * self.prompt_tokens_per_layer
                * self.vit_hidden_dim
            )
            if self.prompt_dim != expected_prompt_dim:
                raise ValueError(
                    f"prompt_dim must equal layers*tokens*hidden ({expected_prompt_dim})"
                )
            if self.key_dim != self.vit_hidden_dim:
                raise ValueError("key_dim must equal vit_hidden_dim")
            if len(set(self.prompt_layers)) != len(self.prompt_layers):
                raise ValueError("prompt_layers must be unique")
            if not self.prompt_layers or min(self.prompt_layers) < 0:
                raise ValueError("prompt_layers must contain non-negative indices")
            if self.task_schedule != "cyclic_order_shifted":
                raise ValueError("task_schedule must be cyclic_order_shifted")
            if self.require_cuda and not self.device.startswith("cuda"):
                raise ValueError("require_cuda=true requires a CUDA device")
            if self.vit_model == "vit_b_16" and self.image_size != 224:
                raise ValueError("torchvision vit_b_16 requires image_size: 224")
        v2_flags = {
            "receiver_guided_protocol_enabled": self.receiver_guided_protocol_enabled,
            "calibration_split_enabled": self.calibration_split_enabled,
        }
        invalid_v2_flags = [
            name for name, value in v2_flags.items() if not isinstance(value, bool)
        ]
        if invalid_v2_flags:
            raise ValueError(
                f"V2 feature flags must be boolean: {', '.join(invalid_v2_flags)}"
            )
        mechanism_switches = {
            "descriptor_pull_enabled": self.descriptor_pull_enabled,
            "training_utility_gate_enabled": self.training_utility_gate_enabled,
            "evaluation_utility_gate_enabled": self.evaluation_utility_gate_enabled,
        }
        invalid_switches = [
            name
            for name, value in mechanism_switches.items()
            if value is not None and not isinstance(value, bool)
        ]
        if invalid_switches:
            raise ValueError(
                "V3 mechanism switches must be booleans or null: "
                + ", ".join(invalid_switches)
            )
        policies = policies_for_mode(self.mode)
        expected_switches = {
            "descriptor_pull_enabled": policies.transmission == "receiver_guided",
            "training_utility_gate_enabled": policies.training_utility_gate,
            "evaluation_utility_gate_enabled": policies.evaluation_utility_gate,
        }
        mismatched_switches = [
            name
            for name, value in mechanism_switches.items()
            if value is not None and value != expected_switches[name]
        ]
        if mismatched_switches:
            raise ValueError(
                f"Mechanism switches do not match registered mode {self.mode}: "
                + ", ".join(mismatched_switches)
            )
        if self.mode in RECEIVER_GUIDED_CAUSAL_FACTORIAL_MODES:
            if self.backend != "torchvision_vit":
                raise ValueError(
                    f"{self.mode} requires the torchvision_vit image backend"
                )
            if not self.receiver_guided_protocol_enabled:
                raise ValueError(
                    f"{self.mode} requires receiver_guided_protocol_enabled=true"
                )
            if not self.calibration_split_enabled:
                raise ValueError(f"{self.mode} requires calibration_split_enabled=true")
        if self.mode in BASELINE_MODES:
            if self.backend != "torchvision_vit":
                raise ValueError(f"{self.mode} requires the torchvision_vit backend")
            if not self.receiver_guided_protocol_enabled:
                raise ValueError(
                    f"{self.mode} requires receiver_guided_protocol_enabled=true "
                    "for matched event order and independent audit"
                )
            if not self.calibration_split_enabled:
                raise ValueError(f"{self.mode} requires calibration_split_enabled=true")
        if self.receiver_guided_protocol_enabled and not self.calibration_split_enabled:
            raise ValueError(
                "receiver_guided_protocol_enabled requires a disjoint calibration split"
            )
        if (
            self.data_access_policy == "equal_total_labeled_access"
            and not self.calibration_split_enabled
        ):
            raise ValueError(
                "equal_total_labeled_access requires calibration_split_enabled=true"
            )
        if not 0.0 < self.calibration_fraction < 1.0:
            raise ValueError("calibration_fraction must be in (0, 1)")
        if not 0.0 < self.gate_calibration_share < 1.0:
            raise ValueError("gate_calibration_share must be in (0, 1)")
        if self.calibration_seed_offset < 0:
            raise ValueError("calibration_seed_offset must be non-negative")
        if self.utility_gate_batches <= 0:
            raise ValueError("utility_gate_batches must be positive")
        if self.utility_min_gain < 0.0:
            raise ValueError("utility_min_gain must be non-negative")
        if self.receiver_request_top_k <= 0:
            raise ValueError("receiver_request_top_k must be positive")
        if self.transient_ttl_rounds != 1:
            raise ValueError(
                "V2 transient prompts have a fixed TTL of exactly one round"
            )
        if self.comparison_track not in {
            "legacy",
            "native",
            "core_fair",
            "calibrated_fair",
        }:
            raise ValueError(
                "comparison_track must be legacy, native, core_fair, or calibrated_fair"
            )
        if not isinstance(self.shared_evaluation_calibration_enabled, bool):
            raise ValueError("shared_evaluation_calibration_enabled must be a boolean")
        if (
            self.mode in NATIVE_BASELINE_MODES
            and self.shared_evaluation_calibration_enabled
        ):
            raise ValueError(
                "native baseline modes forbid shared evaluation calibration"
            )
        if self.comparison_track == "native":
            if self.mode not in NATIVE_FAIR_MODES:
                raise ValueError(
                    f"native comparison does not register mode {self.mode}"
                )
            if self.shared_evaluation_calibration_enabled:
                raise ValueError("native comparison forbids evaluation calibration")
        elif self.comparison_track == "core_fair":
            if self.mode not in CORE_FAIR_MODES:
                raise ValueError(
                    f"core_fair does not register comparison mode {self.mode}"
                )
            if self.shared_evaluation_calibration_enabled:
                raise ValueError(
                    "core_fair forbids evaluation-time calibration reselection"
                )
        elif self.comparison_track == "calibrated_fair":
            if self.mode not in CALIBRATED_FAIR_MODES:
                raise ValueError(
                    f"calibrated_fair does not register comparison mode {self.mode}"
                )
            if not self.shared_evaluation_calibration_enabled:
                raise ValueError(
                    "calibrated_fair requires the shared evaluation calibration wrapper"
                )
        elif self.shared_evaluation_calibration_enabled:
            raise ValueError(
                "shared evaluation calibration is only valid in calibrated_fair"
            )
        if self.comparison_track != "legacy" and not self.calibration_split_enabled:
            raise ValueError("fair comparison tracks require calibration_split_enabled")
        if not np.isclose(self.fedprox_mu, 0.01, atol=0.0, rtol=0.0):
            raise ValueError(
                "the preregistered FedProx-Prompt coefficient is fixed at 0.01"
            )
        if self.dcfcl_update_signature_dim <= 0:
            raise ValueError("dcfcl_update_signature_dim must be positive")
        if self.dcfcl_model_similarity_weight < 0.0:
            raise ValueError("dcfcl_model_similarity_weight must be non-negative")
        if not np.isfinite(self.dcfcl_affinity_threshold):
            raise ValueError("dcfcl_affinity_threshold must be finite")
        vnext_policy = vnext_policy_for_mode(self.mode)
        if vnext_policy is not None:
            if self.backend != "torchvision_vit":
                raise ValueError(f"{self.mode} requires the torchvision_vit backend")
            if not self.receiver_guided_protocol_enabled:
                raise ValueError(
                    f"{self.mode} requires receiver_guided_protocol_enabled=true"
                )
            if not self.calibration_split_enabled:
                raise ValueError(f"{self.mode} requires calibration_split_enabled=true")
            if vnext_policy.bundle_veto_threshold is not None and not np.isfinite(
                vnext_policy.bundle_veto_threshold
            ):
                raise ValueError("vNext bundle veto threshold must be finite")
            if vnext_policy.bundle_repair_strategy not in {
                None,
                "hard_fallback",
                "backoff",
                "prune",
                "mass_to_local_prune",
                "prune_backoff",
                "mass_to_local_prune_backoff",
            }:
                raise ValueError("unknown vNext bundle repair strategy")
            if vnext_policy.bundle_acceptance_policy not in {
                "utility",
                "accuracy_first_risk_guard",
            }:
                raise ValueError("unknown vNext bundle acceptance policy")
            if vnext_policy.proposal_source not in {"vnext", "s6", "native_lru"}:
                raise ValueError("unknown vNext proposal source")
            if (
                vnext_policy.bundle_repair_strategy is None
                and vnext_policy.proposal_source != "vnext"
            ):
                raise ValueError("special proposal sources require bundle repair")
            if vnext_policy.proposal_source == "s6" and (
                vnext_policy.persistent_profile != "cached_sample_soft"
                or not vnext_policy.cached_candidate_source
            ):
                raise ValueError("S6 repair must reuse the cached_sample_soft proposal")
            if vnext_policy.proposal_source == "native_lru":
                mode_policies = policies_for_mode(self.mode)
                if (
                    mode_policies.retention != "lru"
                    or mode_policies.transmission != "lru"
                    or not mode_policies.allow_relay
                    or self.uses_descriptor_pull
                ):
                    raise ValueError(
                        "native LRU repair must reuse LRU retention, push transmission, "
                        "and relay without descriptor pull"
                    )
                if vnext_policy.update_signature or self.emits_update_signature:
                    raise ValueError(
                        "native LRU repair must preserve the CachedPrompt-LRU packet schema"
                    )
                if (
                    vnext_policy.persistent_profile is not None
                    or vnext_policy.compatibility_prefilter
                ):
                    raise ValueError(
                        "native LRU repair cannot apply S6 weighting or compatibility pull"
                    )
        compatibility_weights = (
            self.vnext_class_compatibility_weight,
            self.vnext_semantic_alignment_weight,
            self.vnext_update_coherence_weight,
        )
        if any(
            not np.isfinite(value) or value < 0.0 for value in compatibility_weights
        ):
            raise ValueError(
                "vNext compatibility weights must be finite and non-negative"
            )
        if not np.isfinite(self.vnext_compatibility_threshold):
            raise ValueError("vnext_compatibility_threshold must be finite")
        if self.vnext_request_top_k <= 0:
            raise ValueError("vnext_request_top_k must be positive")
        if self.vnext_retention_lambda < 0.0 or not np.isfinite(
            self.vnext_retention_lambda
        ):
            raise ValueError("vnext_retention_lambda must be finite and non-negative")
        if self.vnext_retention_reduction not in {"max", "mean"}:
            raise ValueError("vnext_retention_reduction must be max or mean")
        if self.vnext_retention_gate_batches <= 0:
            raise ValueError("vnext_retention_gate_batches must be positive")
        if not np.isfinite(self.vnext_utility_margin):
            raise ValueError("vnext_utility_margin must be finite")
        if not 0.0 <= self.vnext_convex_local_alpha <= 1.0:
            raise ValueError("vnext_convex_local_alpha must be in [0, 1]")
        if self.vnext_classifier_anchor_mu < 0.0 or not np.isfinite(
            self.vnext_classifier_anchor_mu
        ):
            raise ValueError(
                "vnext_classifier_anchor_mu must be finite and non-negative"
            )
        if not np.isfinite(self.vnext_soft_risk_center):
            raise ValueError("vnext_soft_risk_center must be finite")
        if self.vnext_soft_risk_temperature <= 0.0 or not np.isfinite(
            self.vnext_soft_risk_temperature
        ):
            raise ValueError("vnext_soft_risk_temperature must be finite and positive")
        if not np.isfinite(self.vnext_soft_risk_hard_floor):
            raise ValueError("vnext_soft_risk_hard_floor must be finite")
        if self.vnext_risk_budget < 0.0 or not np.isfinite(self.vnext_risk_budget):
            raise ValueError("vnext_risk_budget must be finite and non-negative")
        if self.vnext_freshness_age_decay < 0.0 or not np.isfinite(
            self.vnext_freshness_age_decay
        ):
            raise ValueError(
                "vnext_freshness_age_decay must be finite and non-negative"
            )
        if self.vnext_freshness_hop_decay < 0.0 or not np.isfinite(
            self.vnext_freshness_hop_decay
        ):
            raise ValueError(
                "vnext_freshness_hop_decay must be finite and non-negative"
            )
        if not np.isfinite(self.vnext_guard_current_gain_floor):
            raise ValueError("vnext_guard_current_gain_floor must be finite")
        if self.vnext_guard_old_task_risk_budget < 0.0 or not np.isfinite(
            self.vnext_guard_old_task_risk_budget
        ):
            raise ValueError(
                "vnext_guard_old_task_risk_budget must be finite and non-negative"
            )
        if self.vnext_guard_gain_risk_credit < 0.0 or not np.isfinite(
            self.vnext_guard_gain_risk_credit
        ):
            raise ValueError(
                "vnext_guard_gain_risk_credit must be finite and non-negative"
            )
        if not 0.0 <= self.random_contact_probability <= 1.0:
            raise ValueError("random_contact_probability must be in [0, 1]")
        weights = {
            "coverage_weight": self.coverage_weight,
            "alignment_weight": self.alignment_weight,
            "novelty_weight": self.novelty_weight,
            "source_diversity_weight": self.source_diversity_weight,
            "age_penalty_weight": self.age_penalty_weight,
            "hop_penalty_weight": self.hop_penalty_weight,
        }
        negative = [name for name, value in weights.items() if value < 0.0]
        if negative:
            raise ValueError(
                f"Scoring weights cannot be negative: {', '.join(negative)}"
            )
        positive_total = (
            self.coverage_weight
            + self.alignment_weight
            + self.novelty_weight
            + self.source_diversity_weight
        )
        if positive_total <= 0.0:
            raise ValueError("At least one positive semantic score weight is required")
        retention_positive = (
            self.coverage_weight + self.novelty_weight + self.source_diversity_weight
        )
        routing_positive = self.coverage_weight + self.alignment_weight
        if retention_positive <= 0.0:
            raise ValueError(
                "Retention requires coverage, novelty, or source diversity"
            )
        if routing_positive <= 0.0:
            raise ValueError("Transmission and retrieval require coverage or alignment")
        if self.age_penalty_weight + self.hop_penalty_weight > 0.2 * min(
            retention_positive, routing_positive
        ):
            raise ValueError(
                "Age and hop must remain weak in retention and retrieval scores"
            )
        if self.age_normalizer <= 0.0 or self.hop_normalizer <= 0.0:
            raise ValueError("age_normalizer and hop_normalizer must be positive")
        if not 0.0 <= self.byte_cost_exponent <= 1.0:
            raise ValueError("byte_cost_exponent must be in [0, 1]")
        proxy_values = {
            "proxy_local_gain": self.proxy_local_gain,
            "proxy_retrieval_gain": self.proxy_retrieval_gain,
            "proxy_forgetting_rate": self.proxy_forgetting_rate,
        }
        invalid_proxy = [
            name for name, value in proxy_values.items() if not 0.0 <= value <= 1.0
        ]
        if invalid_proxy:
            raise ValueError(
                f"Proxy rates must be in [0, 1]: {', '.join(invalid_proxy)}"
            )
        if self.cache_capacity_bytes < self.max_packet_bytes:
            raise ValueError("cache_capacity_bytes must be at least max_packet_bytes")
        if self.minimum_transmission_packet_age_rounds < 0:
            raise ValueError(
                "minimum_transmission_packet_age_rounds must be non-negative"
            )
        image_positive = {
            "image_size": self.image_size,
            "batch_size": self.batch_size,
            "local_epochs": self.local_epochs,
            "prompt_tokens_per_layer": self.prompt_tokens_per_layer,
            "vit_hidden_dim": self.vit_hidden_dim,
            "query_key_batches": self.query_key_batches,
        }
        invalid_image = [name for name, value in image_positive.items() if value <= 0]
        if invalid_image:
            raise ValueError(
                f"These image settings must be positive: {', '.join(invalid_image)}"
            )
        if (
            self.num_workers < 0
            or self.max_train_batches < 0
            or self.max_eval_batches < 0
        ):
            raise ValueError("num_workers and max batch limits cannot be negative")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError(
                "learning_rate must be positive and weight_decay non-negative"
            )
        if self.existing_run_policy not in {"fail", "overwrite", "resume"}:
            raise ValueError("existing_run_policy must be fail, overwrite, or resume")
        if (
            self.expected_packets_per_direction_min < 0
            or self.expected_packets_per_direction_max < 0
            or self.expected_packets_per_direction_min
            > self.expected_packets_per_direction_max
        ):
            raise ValueError("invalid expected packets-per-direction range")

    def preflight(self) -> None:
        """Fail before a run when a configured training backend is unavailable."""

        self.validate()
        if self.backend == "powder":
            raise NotImplementedError(
                "The Powder image backend is preregistered but not integrated. "
                "A runnable adapter must provide the PromptLearner protocol, a frozen "
                "ViT/prompt implementation, dataset task streams, train-only query keys, "
                "and offline accuracy-matrix evaluation before this config can run."
            )

    @property
    def run_dir(self) -> Path:
        return (
            Path(self.output_dir).expanduser()
            / self.experiment_name
            / self.mode
            / f"seed_{self.seed}"
        )

    @property
    def mechanism_proxy(self) -> bool:
        return self.backend == "synthetic"

    @property
    def uses_descriptor_pull(self) -> bool:
        if self.descriptor_pull_enabled is not None:
            return self.descriptor_pull_enabled
        return policies_for_mode(self.mode).transmission == "receiver_guided"

    @property
    def uses_training_utility_gate(self) -> bool:
        if self.training_utility_gate_enabled is not None:
            return self.training_utility_gate_enabled
        return policies_for_mode(self.mode).training_utility_gate

    @property
    def uses_evaluation_utility_gate(self) -> bool:
        if self.evaluation_utility_gate_enabled is not None:
            return self.evaluation_utility_gate_enabled
        return policies_for_mode(self.mode).evaluation_utility_gate

    @property
    def uses_effective_evaluation_calibration(self) -> bool:
        return bool(
            self.uses_evaluation_utility_gate
            or self.shared_evaluation_calibration_enabled
        )

    @property
    def baseline_training_fusion(self) -> str | None:
        if self.mode not in BASELINE_MODES:
            return None
        return policies_for_mode(self.mode).training_fusion

    @property
    def emits_update_signature(self) -> bool:
        return policies_for_mode(self.mode).requires_update_signature

    @property
    def vnext_policy(self) -> VNextPolicy | None:
        return vnext_policy_for_mode(self.mode)

    def to_dict(self) -> Dict[str, Any]:
        values = asdict(self)
        values.update(
            {
                "descriptor_pull_enabled": self.uses_descriptor_pull,
                "training_utility_gate_enabled": self.uses_training_utility_gate,
                "evaluation_utility_gate_enabled": (self.uses_evaluation_utility_gate),
                "effective_evaluation_calibration_enabled": (
                    self.uses_effective_evaluation_calibration
                ),
            }
        )
        return values

    def with_overrides(self, **values: Any) -> "SemanticPromptConfig":
        valid = {item.name for item in fields(self)}
        unknown = sorted(set(values) - valid)
        if unknown:
            raise ValueError(f"Unknown config override(s): {', '.join(unknown)}")
        config = replace(self, **values)
        config.validate()
        return config


def load_semantic_prompt_config(path: str | Path) -> SemanticPromptConfig:
    config_path = Path(path).expanduser()
    with config_path.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    if not isinstance(values, dict):
        raise ValueError(f"Config must contain a YAML mapping: {config_path}")
    valid = {item.name for item in fields(SemanticPromptConfig)}
    unknown = sorted(set(values) - valid)
    if unknown:
        raise ValueError(f"Unknown config key(s): {', '.join(unknown)}")
    config = SemanticPromptConfig(**values)
    config.validate()
    return config
