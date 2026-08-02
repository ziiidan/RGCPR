from __future__ import annotations

import unittest

import numpy as np

from rgcpr.semantic_prompt.bundle_repair import (
    BundleRepairEvaluation,
    repair_bundle,
)
from rgcpr.semantic_prompt.config import (
    load_semantic_prompt_config,
    policies_for_mode,
    vnext_policy_for_mode,
)
from rgcpr.semantic_prompt.packet import PromptPacket


RGCPR_MODE = "receiver_guided_vnext_cached_lru_guard_prune"


class CoreReleaseTests(unittest.TestCase):
    def test_rgcp_policy_is_receiver_guarded_persistent_lru(self) -> None:
        mode = policies_for_mode(RGCPR_MODE)
        policy = vnext_policy_for_mode(RGCPR_MODE)
        self.assertEqual(mode.retention, "lru")
        self.assertEqual(mode.transmission, "lru")
        self.assertTrue(mode.training_utility_gate)
        self.assertIsNotNone(policy)
        self.assertTrue(policy.cached_candidate_source)
        self.assertEqual(policy.proposal_source, "native_lru")
        self.assertEqual(policy.bundle_repair_strategy, "mass_to_local_prune")
        self.assertEqual(policy.bundle_acceptance_policy, "accuracy_first_risk_guard")

    def test_public_configs_select_rgcp(self) -> None:
        for dataset in ("cifar10", "cifar100"):
            for budget in ("smoke", "tight", "loose"):
                config = load_semantic_prompt_config(
                    f"configs/rgcpr_{dataset}_{budget}.yaml"
                )
                self.assertEqual(config.mode, RGCPR_MODE)
                self.assertEqual(config.dataset, dataset)

    def test_packet_identity_survives_forwarding(self) -> None:
        packet = PromptPacket(
            source_agent_id=0,
            task_id=1,
            class_support=(2, 3),
            version=1,
            created_round=2,
            received_round=2,
            hops=0,
            prompt=np.arange(8, dtype=np.float32),
            key=np.array([1.0, 0.0], dtype=np.float32),
            example_count=16,
            provenance=("origin:0@2",),
            prompt_shape=(1, 2, 4),
        )
        forwarded = packet.forwarded(forwarder_id=1, round_id=3)
        self.assertEqual(packet.packet_id, forwarded.packet_id)
        self.assertEqual(forwarded.hops, 1)
        self.assertEqual(forwarded.received_round, 3)

    def test_guard_prunes_riskiest_candidate_and_moves_mass_local(self) -> None:
        proposal = BundleRepairEvaluation(
            (("safe", 0.2), ("risky", 0.3)),
            0.5,
            -0.01,
            0.08,
            -0.09,
        )

        def evaluator(weights, local):
            if "risky" in weights:
                return proposal
            return BundleRepairEvaluation(
                tuple(weights.items()), local, 0.01, 0.01, 0.0
            )

        decision = repair_bundle(
            strategy="mass_to_local_prune",
            proposal=proposal,
            # Lower gain-per-risk efficiency is pruned first.
            candidate_risk_efficiency={"safe": 1.0, "risky": 0.1},
            evaluator=evaluator,
            acceptance_policy="accuracy_first_risk_guard",
            current_gain_floor=-0.005,
            old_task_risk_budget=0.03,
            gain_risk_credit=2.0,
        )
        self.assertTrue(decision.passed)
        self.assertTrue(decision.repaired)
        self.assertEqual(decision.removed_candidate_ids, ("risky",))
        self.assertAlmostEqual(decision.applied.local_weight, 0.8)


if __name__ == "__main__":
    unittest.main()
