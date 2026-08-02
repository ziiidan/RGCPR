from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

from .cache import RetrievalContext, ScoreWeights, SemanticPromptCache
from .config import SemanticPromptConfig, policies_for_mode
from .exchange import ContactExchangeResult, exchange_one_way
from .learner import SyntheticPromptLearner, make_task_keys
from .metrics import continual_metrics
from .mobility import generate_contact_trace


TRANSFER_COLUMNS = (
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
    "score_total",
    "coverage_gain",
    "query_alignment",
    "novelty",
    "source_diversity",
    "age_penalty",
    "hop_penalty",
    "byte_priority",
)

RETRIEVAL_COLUMNS = (
    "round",
    "agent_id",
    "context_task_id",
    "context_class_support",
    "context_origin",
    "packet_id",
    "source_agent_id",
    "packet_task_id",
    "packet_class_support",
    "hops",
    "rank",
    "relevant_hit",
    "used",
    "proxy_gain",
    "score_total",
    "coverage_gain",
    "query_alignment",
    "novelty",
    "source_diversity",
    "age_penalty",
    "hop_penalty",
    "byte_priority",
)

CACHE_COLUMNS = (
    "round",
    "agent_id",
    "event_origin",
    "sender_id",
    "packet_id",
    "source_agent_id",
    "task_id",
    "version",
    "admitted",
    "reason",
    "evicted_packet_ids",
    "score_total",
    "byte_priority",
)


class SemanticPromptSimulator:
    """Run the deterministic semantic-memory mechanism proxy."""

    def __init__(self, config: SemanticPromptConfig) -> None:
        config.preflight()
        if config.backend != "synthetic":
            raise ValueError(
                "SemanticPromptSimulator is the synthetic backend; use the "
                "torchvision_vit image simulator for real CIFAR-100 runs"
            )
        if config.rounds < config.num_tasks * config.task_duration_rounds:
            raise ValueError(
                "Synthetic runs require rounds >= num_tasks * task_duration_rounds "
                "to produce a complete proxy continual matrix"
            )
        self.config = config
        self.trace = generate_contact_trace(config)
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
        task_keys = make_task_keys(config.seed, config.num_tasks, config.key_dim)
        self.learners = [
            SyntheticPromptLearner(agent_id, config, task_keys)
            for agent_id in range(config.num_agents)
        ]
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
        self.cache_events: list[dict[str, Any]] = []
        self.round_metrics: list[dict[str, Any]] = []
        self._stage_matrix: list[list[float]] = []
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
        }
        self._cache_peak_bytes = 0
        self._cache_peak_packets = 0

    @staticmethod
    def _write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: Iterable[str]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def _record_exchange(self, round_id: int, result: ContactExchangeResult) -> None:
        self._counters["directed_contact_count"] += 1
        self._counters["communication_bytes"] += result.total_bytes
        self._counters["inventory_bytes"] += result.inventory_bytes
        self._counters["packet_payload_bytes"] += result.packet_payload_bytes
        self._counters["prompt_payload_bytes"] += sum(
            transmission.packet.prompt.nbytes
            for transmission in result.transmissions
        )
        self._counters["key_payload_bytes"] += sum(
            transmission.packet.key.nbytes
            for transmission in result.transmissions
        )
        self._counters["update_signature_bytes"] += sum(
            transmission.packet.update_signature_bytes
            for transmission in result.transmissions
        )
        self._counters["packet_metadata_bytes"] += result.packet_metadata_bytes
        self._counters["transmitted_packet_count"] += result.selected_count
        self._counters["admitted_packet_count"] += result.admitted_count
        self._counters["skipped_hop_limit_count"] += (
            result.skipped_hop_limit_count
        )
        self._counters["skipped_min_age_count"] += result.skipped_min_age_count
        self._counters["skipped_min_age_bytes"] += result.skipped_min_age_bytes
        self._counters["eligible_candidate_count"] += (
            result.eligible_candidate_count
        )
        self._counters["skipped_byte_budget_count"] += (
            result.skipped_byte_budget_count
        )
        self._counters["skipped_byte_budget_bytes"] += (
            result.skipped_byte_budget_bytes
        )
        if not result.transmissions:
            self.transfer_events.append(
                {
                    "round": round_id,
                    "sender_id": result.sender_id,
                    "receiver_id": result.receiver_id,
                    "inventory_bytes": result.inventory_bytes,
                    "contact_total_bytes": result.total_bytes,
                    "communication_bytes_charged": result.total_bytes,
                    "minimum_transmission_packet_age_rounds": (
                        result.minimum_packet_age_rounds
                    ),
                    "packet_age_rounds": "",
                    "skipped_hop_limit_count": result.skipped_hop_limit_count,
                    "skipped_min_age_count": result.skipped_min_age_count,
                    "skipped_min_age_bytes": result.skipped_min_age_bytes,
                    "eligible_candidate_count": result.eligible_candidate_count,
                    "skipped_byte_budget_count": result.skipped_byte_budget_count,
                    "skipped_byte_budget_bytes": result.skipped_byte_budget_bytes,
                    "packet_id": "",
                    "admitted": False,
                    "admission_reason": "no_missing_packet_within_budget",
                }
            )
            return
        for index, transmission in enumerate(result.transmissions):
            packet = transmission.packet
            score = transmission.score
            admitted = transmission.admission.admitted
            if packet.hops >= 2:
                self._counters["multi_hop_delivery_count"] += 1
            packet_age = round_id - packet.created_round
            self._transmitted_packet_ages.append(packet_age)
            self._counters["transmitted_packet_age_sum"] += packet_age
            if not admitted:
                self._counters["rejected_packet_bytes"] += packet.total_bytes
            if (
                admitted
                and result.receiver_id != packet.source_agent_id
                and (packet.packet_id, result.receiver_id) not in self._first_reach
            ):
                self._first_reach[(packet.packet_id, result.receiver_id)] = (
                    round_id - packet.created_round
                )
            self.transfer_events.append(
                {
                    "round": round_id,
                    "sender_id": result.sender_id,
                    "receiver_id": result.receiver_id,
                    "inventory_bytes": result.inventory_bytes,
                    "contact_total_bytes": result.total_bytes,
                    "communication_bytes_charged": result.total_bytes
                    if index == 0
                    else 0,
                    "minimum_transmission_packet_age_rounds": (
                        result.minimum_packet_age_rounds
                    ),
                    "packet_age_rounds": packet_age,
                    "skipped_hop_limit_count": result.skipped_hop_limit_count
                    if index == 0
                    else 0,
                    "skipped_min_age_count": result.skipped_min_age_count
                    if index == 0
                    else 0,
                    "skipped_min_age_bytes": result.skipped_min_age_bytes
                    if index == 0
                    else 0,
                    "eligible_candidate_count": result.eligible_candidate_count
                    if index == 0
                    else 0,
                    "skipped_byte_budget_count": result.skipped_byte_budget_count
                    if index == 0
                    else 0,
                    "skipped_byte_budget_bytes": result.skipped_byte_budget_bytes
                    if index == 0
                    else 0,
                    "packet_id": packet.packet_id,
                    "source_agent_id": packet.source_agent_id,
                    "task_id": packet.task_id,
                    "version": packet.version,
                    "hops": packet.hops,
                    "payload_bytes": packet.payload_bytes,
                    "prompt_payload_bytes": packet.prompt.nbytes,
                    "key_payload_bytes": packet.key.nbytes,
                    "update_signature_bytes": packet.update_signature_bytes,
                    "metadata_bytes": packet.metadata_bytes,
                    "admitted": admitted,
                    "admission_reason": transmission.admission.reason,
                    "evicted_packet_ids": ";".join(
                        transmission.admission.evicted_packet_ids
                    ),
                    "score_total": score.total,
                    "coverage_gain": score.coverage_gain,
                    "query_alignment": score.query_alignment,
                    "novelty": score.novelty,
                    "source_diversity": score.source_diversity,
                    "age_penalty": score.age_penalty,
                    "hop_penalty": score.hop_penalty,
                    "byte_priority": score.byte_priority,
                }
            )
            self.cache_events.append(
                {
                    "round": round_id,
                    "agent_id": result.receiver_id,
                    "event_origin": "transfer",
                    "sender_id": result.sender_id,
                    "packet_id": packet.packet_id,
                    "source_agent_id": packet.source_agent_id,
                    "task_id": packet.task_id,
                    "version": packet.version,
                    "admitted": admitted,
                    "reason": transmission.admission.reason,
                    "evicted_packet_ids": ";".join(
                        transmission.admission.evicted_packet_ids
                    ),
                    "score_total": transmission.admission.score.total
                    if transmission.admission.score is not None
                    else "",
                    "byte_priority": transmission.admission.score.byte_priority
                    if transmission.admission.score is not None
                    else "",
                }
            )

    def _exchange_round(self, round_id: int) -> None:
        if self.config.mode == "local_only":
            return
        sender_snapshots = [cache.snapshot() for cache in self.caches]
        for left, right in self.trace.contacts[round_id]:
            for sender, receiver in ((left, right), (right, left)):
                result = exchange_one_way(
                    sender_cache=sender_snapshots[sender],
                    receiver_cache=self.caches[receiver],
                    receiver_context=self.learners[receiver].current_training_context(
                        round_id
                    ),
                    current_round=round_id,
                    byte_budget=self.config.contact_byte_budget,
                    allow_relay=self.allow_relay,
                    max_hops=self.config.max_hops,
                    transmission_policy=self.transmission_policy,
                    minimum_packet_age_rounds=(
                        self.config.minimum_transmission_packet_age_rounds
                    ),
                )
                self._record_exchange(round_id, result)

    def _retrieve_round(self, round_id: int) -> None:
        for learner, cache in zip(self.learners, self.caches):
            context = learner.current_training_context(round_id)
            self._counters["retrieval_attempt_count"] += 1
            results = cache.retrieve(
                context, self.config.retrieval_top_k, round_id
            )
            uses = learner.use_retrieved(results, round_id)
            uses_by_id = {item.packet_id: item for item in uses}
            self._counters["retrieved_packet_count"] += len(results)
            for result in results:
                packet = result.packet
                use = uses_by_id[packet.packet_id]
                self._counters["retrieval_hit_count"] += int(use.relevant)
                self._counters["retrieval_use_count"] += int(use.used)
                self._counters["multi_hop_use_count"] += int(
                    use.used and packet.hops >= 2
                )
                self._counters["stale_but_useful_use_count"] += int(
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
                        "proxy_gain": use.proxy_gain,
                        "score_total": score.total,
                        "coverage_gain": score.coverage_gain,
                        "query_alignment": score.query_alignment,
                        "novelty": score.novelty,
                        "source_diversity": score.source_diversity,
                        "age_penalty": score.age_penalty,
                        "hop_penalty": score.hop_penalty,
                        "byte_priority": score.byte_priority,
                    }
                )

    def _snapshot_stage(self) -> None:
        stage = len(self._stage_matrix)
        row: list[float] = []
        for position in range(self.config.num_tasks):
            values = [
                learner.evaluation_vector()[learner.task_order[position]]
                for learner in self.learners
            ]
            row.append(float(np.mean(values)))
        self._stage_matrix.append(row)

    def _record_round_metrics(self, round_id: int) -> None:
        cache_bytes = [cache.total_bytes for cache in self.caches]
        cache_packets = [cache.packet_count for cache in self.caches]
        self._cache_peak_bytes = max(self._cache_peak_bytes, max(cache_bytes, default=0))
        self._cache_peak_packets = max(
            self._cache_peak_packets, max(cache_packets, default=0)
        )
        all_lineages = {
            packet.lineage_key for cache in self.caches for packet in cache.values()
        }
        competence = np.mean(
            [learner.evaluation_vector() for learner in self.learners], axis=0
        )
        self.round_metrics.append(
            {
                "round": round_id,
                "proxy_mean_competence": float(np.mean(competence)),
                "cache_bytes_mean": float(np.mean(cache_bytes)),
                "cache_bytes_max": max(cache_bytes, default=0),
                "cache_packets_mean": float(np.mean(cache_packets)),
                "cache_packets_max": max(cache_packets, default=0),
                "lineage_coverage_count": len(all_lineages),
                "communication_bytes_cumulative": self._counters[
                    "communication_bytes"
                ],
                "multi_hop_delivery_count_cumulative": self._counters[
                    "multi_hop_delivery_count"
                ],
                "multi_hop_use_count_cumulative": self._counters[
                    "multi_hop_use_count"
                ],
                "skipped_hop_limit_count_cumulative": self._counters[
                    "skipped_hop_limit_count"
                ],
                "skipped_min_age_count_cumulative": self._counters[
                    "skipped_min_age_count"
                ],
                "skipped_min_age_bytes_cumulative": self._counters[
                    "skipped_min_age_bytes"
                ],
                "eligible_candidate_count_cumulative": self._counters[
                    "eligible_candidate_count"
                ],
                "skipped_byte_budget_count_cumulative": self._counters[
                    "skipped_byte_budget_count"
                ],
                "skipped_byte_budget_bytes_cumulative": self._counters[
                    "skipped_byte_budget_bytes"
                ],
            }
        )

    def _summary(self) -> dict[str, Any]:
        matrix = np.asarray(self._stage_matrix[: self.config.num_tasks])
        raw_metrics = continual_metrics(matrix)
        proxy_metrics = {f"proxy_{key}": value for key, value in raw_metrics.items()}
        available_pairs = max(
            1, len(self._origin_packets) * (self.config.num_agents - 1)
        )
        first_reach_values = list(self._first_reach.values())
        retrieved = self._counters["retrieved_packet_count"]
        uses = self._counters["retrieval_use_count"]
        remote_coverage: list[float] = []
        task_coverage: list[float] = []
        for agent_id, cache in enumerate(self.caches):
            possible_remote = {
                lineage
                for lineage in self._origin_lineages
                if lineage[0] != agent_id
            }
            cached_remote = {
                packet.lineage_key
                for packet in cache.values()
                if packet.source_agent_id != agent_id
            }
            remote_coverage.append(
                len(cached_remote) / max(1, len(possible_remote))
            )
            task_coverage.append(
                len({packet.task_id for packet in cache.values()})
                / self.config.num_tasks
            )
        transmitted_packet_bytes = (
            self._counters["packet_payload_bytes"]
            + self._counters["packet_metadata_bytes"]
        )
        system_metrics: dict[str, Any] = {
            **self._counters,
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
            "global_lineage_coverage": len(
                {
                    packet.lineage_key
                    for cache in self.caches
                    for packet in cache.values()
                }
            )
            / max(1, len(self._origin_lineages)),
            "first_reach_latency_mean_rounds": float(np.mean(first_reach_values))
            if first_reach_values
            else None,
            "delivery_pair_coverage": len(self._first_reach) / available_pairs,
            "mean_remote_lineage_coverage_per_agent": float(
                np.mean(remote_coverage)
            ),
            "mean_task_coverage_per_agent": float(np.mean(task_coverage)),
            "retrieval_hit_rate": self._counters["retrieval_hit_count"]
            / max(1, retrieved),
            "retrieval_use_rate": uses / max(1, retrieved),
            "multi_hop_use_rate": self._counters["multi_hop_use_count"]
            / max(1, uses),
            "redundant_packet_byte_ratio": self._counters[
                "rejected_packet_bytes"
            ]
            / max(1, transmitted_packet_bytes),
        }
        return {
            "schema_version": 2,
            "experiment_name": self.config.experiment_name,
            "phase": self.config.phase,
            "mode": self.config.mode,
            "retention_policy": self.retention_policy,
            "transmission_policy": self.transmission_policy,
            "backend": self.config.backend,
            "dataset": self.config.dataset,
            "seed": self.config.seed,
            "mechanism_proxy": True,
            "accuracy_evidence_available": False,
            "evidence_scope": (
                "Synthetic protocol, propagation, retrieval, determinism, and byte "
                "accounting only; proxy competence is not image accuracy evidence."
            ),
            "contact_trace_hash": self.trace.trace_hash,
            "proxy_continual_matrix": matrix.tolist(),
            "proxy_continual_metrics": proxy_metrics,
            "system_metrics": system_metrics,
        }

    def run(self) -> dict[str, Any]:
        for round_id in range(self.config.rounds):
            self._retrieve_round(round_id)
            for learner, cache in zip(self.learners, self.caches):
                context = learner.current_training_context(round_id)
                packet = learner.train_round(round_id)
                if packet is not None:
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
                            "evicted_packet_ids": ";".join(
                                decision.evicted_packet_ids
                            ),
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
            self._exchange_round(round_id)
            self._record_round_metrics(round_id)
            if (
                (round_id + 1) % self.config.task_duration_rounds == 0
                and len(self._stage_matrix) < self.config.num_tasks
            ):
                self._snapshot_stage()

        summary = self._summary()
        run_dir = self.config.run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.config.to_dict(), handle, sort_keys=True)
        self._write_csv(
            run_dir / "round_metrics.csv",
            self.round_metrics,
            self.round_metrics[0].keys(),
        )
        self._write_csv(
            run_dir / "transfer_events.csv", self.transfer_events, TRANSFER_COLUMNS
        )
        self._write_csv(
            run_dir / "retrieval_events.csv",
            self.retrieval_events,
            RETRIEVAL_COLUMNS,
        )
        self._write_csv(
            run_dir / "cache_events.csv",
            self.cache_events,
            CACHE_COLUMNS,
        )
        with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        with (run_dir / "summary.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(summary, handle, sort_keys=True)
        return summary
