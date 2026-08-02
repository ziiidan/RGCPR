from __future__ import annotations

import argparse
import json
from pathlib import Path

from rgcpr.semantic_prompt import (
    SemanticPromptConfig,
    SemanticPromptSimulator,
    load_semantic_prompt_config,
    run_preflight,
    setup_reproducibility,
)


PUBLIC_MODES = (
    "local_only",
    "fedavg_prompt",
    "cached_prompt_lru",
    "receiver_guided_vnext_cached_lru_hard_guard",
    "receiver_guided_vnext_cached_lru_guard_prune",
)


def _agent_ids(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "agent ids must be comma-separated integers"
        ) from error
    if not values:
        raise argparse.ArgumentTypeError("agent id list cannot be empty")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the semantic prompt memory protocol. The synthetic backend is "
            "a mechanism proxy and does not produce image accuracy evidence."
        )
    )
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument("--experiment-name")
    parser.add_argument("--mode", choices=PUBLIC_MODES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    parser.add_argument("--contact-byte-budget", type=int)
    parser.add_argument("--minimum-transmission-packet-age-rounds", type=int)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument(
        "--partition-strategy",
        choices=("class_balanced", "dirichlet", "complementary_pair"),
    )
    parser.add_argument("--dirichlet-alpha", type=float)
    parser.add_argument("--dirichlet-min-examples-per-class", type=int)
    parser.add_argument(
        "--data-access-policy",
        choices=("matched_reserved_split", "equal_total_labeled_access"),
    )
    parser.add_argument("--vnext-class-compatibility-weight", type=float)
    parser.add_argument("--vnext-semantic-alignment-weight", type=float)
    parser.add_argument("--vnext-update-coherence-weight", type=float)
    parser.add_argument("--vnext-compatibility-threshold", type=float)
    parser.add_argument("--vnext-request-top-k", type=int)
    parser.add_argument("--vnext-retention-lambda", type=float)
    parser.add_argument(
        "--vnext-retention-reduction", choices=("max", "mean")
    )
    parser.add_argument("--vnext-retention-gate-batches", type=int)
    parser.add_argument("--vnext-utility-margin", type=float)
    parser.add_argument("--vnext-convex-local-alpha", type=float)
    parser.add_argument("--vnext-classifier-anchor-mu", type=float)
    parser.add_argument("--vnext-soft-risk-center", type=float)
    parser.add_argument("--vnext-soft-risk-temperature", type=float)
    parser.add_argument("--vnext-soft-risk-hard-floor", type=float)
    parser.add_argument("--vnext-risk-budget", type=float)
    parser.add_argument("--vnext-freshness-age-decay", type=float)
    parser.add_argument("--vnext-freshness-hop-decay", type=float)
    parser.add_argument("--vnext-guard-current-gain-floor", type=float)
    parser.add_argument("--vnext-guard-old-task-risk-budget", type=float)
    parser.add_argument("--vnext-guard-gain-risk-credit", type=float)
    parser.add_argument(
        "--stress-scenario",
        choices=(
            "none",
            "stale_burst",
            "unreliable_peer",
            "complementary_mismatch",
        ),
    )
    parser.add_argument(
        "--stress-level", choices=("none", "moderate", "severe", "smoke")
    )
    parser.add_argument("--stress-source-agents", type=_agent_ids)
    parser.add_argument("--stress-receiver-agents", type=_agent_ids)
    parser.add_argument("--stress-isolation-start-round", type=int)
    parser.add_argument("--stress-isolation-end-round", type=int)
    parser.add_argument("--stress-shock-round", type=int)
    parser.add_argument("--stress-observation-horizon", type=int)
    parser.add_argument("--stress-min-packet-age-rounds", type=int)
    parser.add_argument("--stress-candidate-count", type=int)
    parser.add_argument(
        "--unreliable-corruption-kind",
        choices=("none", "symmetric_label_noise"),
    )
    parser.add_argument("--unreliable-label-noise-rate", type=float)
    parser.add_argument("--unreliable-start-round", type=int)
    parser.add_argument("--unreliable-end-round", type=int)
    parser.add_argument("--complementary-dominant-fraction", type=float)
    parser.add_argument(
        "--causal-writeback-enabled",
        dest="causal_writeback_enabled",
        action="store_true",
    )
    parser.add_argument(
        "--causal-require-guard-change",
        dest="causal_require_guard_change",
        action="store_true",
    )
    parser.add_argument(
        "--causal-allow-unchanged-proposal",
        dest="causal_require_guard_change",
        action="store_false",
    )
    parser.add_argument(
        "--no-causal-writeback",
        dest="causal_writeback_enabled",
        action="store_false",
    )
    parser.add_argument(
        "--causal-writeback-branch", choices=("guard", "no_guard")
    )
    parser.add_argument("--causal-target-round", type=int)
    parser.add_argument("--causal-target-agent", type=int)
    parser.add_argument("--causal-expected-pre-state-sha256")
    parser.add_argument(
        "--existing-run-policy", choices=("fail", "overwrite", "resume")
    )
    parser.add_argument(
        "--pretrained-weights", choices=("imagenet1k_v1", "default", "none")
    )
    parser.add_argument("--download-data", dest="download_data", action="store_true")
    parser.add_argument("--no-download-data", dest="download_data", action="store_false")
    parser.add_argument(
        "--allow-weight-download", dest="allow_weight_download", action="store_true"
    )
    parser.add_argument(
        "--no-weight-download", dest="allow_weight_download", action="store_false"
    )
    parser.add_argument("--require-cuda", dest="require_cuda", action="store_true")
    parser.add_argument("--allow-cpu", dest="require_cuda", action="store_false")
    parser.add_argument("--preflight-only", action="store_true")
    parser.set_defaults(
        download_data=None,
        allow_weight_download=None,
        require_cuda=None,
        causal_writeback_enabled=None,
        causal_require_guard_change=None,
    )
    return parser.parse_args()


EXPECTED_EXECUTION_ERRORS = (
    NotImplementedError,
    RuntimeError,
    FileNotFoundError,
    FileExistsError,
)


def _execute(
    config: SemanticPromptConfig, *, preflight_only: bool
) -> tuple[dict, dict | None]:
    try:
        reproducibility_snapshot = (
            setup_reproducibility(config.seed, config.deterministic)
            if config.backend == "torchvision_vit"
            else None
        )
        preflight = run_preflight(
            config, reproducibility_snapshot=reproducibility_snapshot
        )
    except EXPECTED_EXECUTION_ERRORS as error:
        raise SystemExit(f"Preflight failed: {error}") from error

    if preflight_only:
        return preflight, None

    try:
        if config.backend == "synthetic":
            simulator = SemanticPromptSimulator(config)
        else:
            from rgcpr.semantic_prompt.image_simulator import (
                TorchvisionViTSemanticPromptSimulator,
            )

            simulator = TorchvisionViTSemanticPromptSimulator(
                config,
                reproducibility_snapshot=reproducibility_snapshot,
            )
        return preflight, simulator.run()
    except EXPECTED_EXECUTION_ERRORS as error:
        raise SystemExit(f"Run failed: {error}") from error


def main() -> None:
    args = parse_args()
    config = load_semantic_prompt_config(args.config)
    overrides = {
        key: value
        for key, value in {
            "experiment_name": args.experiment_name,
            "mode": args.mode,
            "seed": args.seed,
            "rounds": args.rounds,
            "output_dir": args.output_dir,
            "data_root": args.data_root,
            "device": args.device,
            "contact_byte_budget": args.contact_byte_budget,
            "minimum_transmission_packet_age_rounds": (
                args.minimum_transmission_packet_age_rounds
            ),
            "max_train_batches": args.max_train_batches,
            "max_eval_batches": args.max_eval_batches,
            "partition_strategy": args.partition_strategy,
            "dirichlet_alpha": args.dirichlet_alpha,
            "dirichlet_min_examples_per_class": (
                args.dirichlet_min_examples_per_class
            ),
            "data_access_policy": args.data_access_policy,
            "vnext_class_compatibility_weight": (
                args.vnext_class_compatibility_weight
            ),
            "vnext_semantic_alignment_weight": (
                args.vnext_semantic_alignment_weight
            ),
            "vnext_update_coherence_weight": args.vnext_update_coherence_weight,
            "vnext_compatibility_threshold": args.vnext_compatibility_threshold,
            "vnext_request_top_k": args.vnext_request_top_k,
            "vnext_retention_lambda": args.vnext_retention_lambda,
            "vnext_retention_reduction": args.vnext_retention_reduction,
            "vnext_retention_gate_batches": args.vnext_retention_gate_batches,
            "vnext_utility_margin": args.vnext_utility_margin,
            "vnext_convex_local_alpha": args.vnext_convex_local_alpha,
            "vnext_classifier_anchor_mu": args.vnext_classifier_anchor_mu,
            "vnext_soft_risk_center": args.vnext_soft_risk_center,
            "vnext_soft_risk_temperature": args.vnext_soft_risk_temperature,
            "vnext_soft_risk_hard_floor": args.vnext_soft_risk_hard_floor,
            "vnext_risk_budget": args.vnext_risk_budget,
            "vnext_freshness_age_decay": args.vnext_freshness_age_decay,
            "vnext_freshness_hop_decay": args.vnext_freshness_hop_decay,
            "vnext_guard_current_gain_floor": (
                args.vnext_guard_current_gain_floor
            ),
            "vnext_guard_old_task_risk_budget": (
                args.vnext_guard_old_task_risk_budget
            ),
            "vnext_guard_gain_risk_credit": args.vnext_guard_gain_risk_credit,
            "stress_scenario": args.stress_scenario,
            "stress_level": args.stress_level,
            "stress_source_agents": args.stress_source_agents,
            "stress_receiver_agents": args.stress_receiver_agents,
            "stress_isolation_start_round": args.stress_isolation_start_round,
            "stress_isolation_end_round": args.stress_isolation_end_round,
            "stress_shock_round": args.stress_shock_round,
            "stress_observation_horizon": args.stress_observation_horizon,
            "stress_min_packet_age_rounds": args.stress_min_packet_age_rounds,
            "stress_candidate_count": args.stress_candidate_count,
            "unreliable_corruption_kind": args.unreliable_corruption_kind,
            "unreliable_label_noise_rate": args.unreliable_label_noise_rate,
            "unreliable_start_round": args.unreliable_start_round,
            "unreliable_end_round": args.unreliable_end_round,
            "complementary_dominant_fraction": (
                args.complementary_dominant_fraction
            ),
            "causal_writeback_enabled": args.causal_writeback_enabled,
            "causal_require_guard_change": args.causal_require_guard_change,
            "causal_writeback_branch": args.causal_writeback_branch,
            "causal_target_round": args.causal_target_round,
            "causal_target_agent": args.causal_target_agent,
            "causal_expected_pre_state_sha256": (
                args.causal_expected_pre_state_sha256
            ),
            "existing_run_policy": args.existing_run_policy,
            "pretrained_weights": args.pretrained_weights,
            "download_data": args.download_data,
            "allow_weight_download": args.allow_weight_download,
            "require_cuda": args.require_cuda,
        }.items()
        if value is not None
    }
    if overrides:
        config = config.with_overrides(**overrides)
    preflight, summary = _execute(config, preflight_only=args.preflight_only)
    if args.preflight_only:
        print(json.dumps(preflight, indent=2, sort_keys=True))
        return
    if summary is None:
        raise RuntimeError("Execution completed without a run summary")
    system = summary["system_metrics"]
    print(f"Run directory: {Path(config.run_dir).resolve()}")
    if summary["mechanism_proxy"]:
        proxy = summary["proxy_continual_metrics"]
        print("Backend: deterministic synthetic mechanism simulation")
        print(f"Proxy AIA: {proxy['proxy_aia']:.6f}")
        print(f"Proxy forgetting: {proxy['proxy_forgetting']:.6f}")
    else:
        metrics = summary["continual_metrics"]
        print(f"Backend: torchvision ViT on {summary['dataset']}")
        print(f"AIA: {metrics['aia']:.6f}")
        print(f"FAA: {metrics['final_average_accuracy']:.6f}")
        print(f"Forgetting: {metrics['forgetting']:.6f}")
    print(f"Communication bytes: {system['communication_bytes']}")
    print(f"Multi-hop deliveries: {system['multi_hop_delivery_count']}")


if __name__ == "__main__":
    main()
