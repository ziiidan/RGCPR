"""RGCPR runtime for deep visual prompt exchange and guarded writeback.

The default image backend uses frozen torchvision ViT features with trainable
task-indexed deep visual prompts. Compatibility modes share this runtime but
are not enabled by the public RGCPR launcher.
"""

from .cache import (
    AdmissionDecision,
    RetrievalContext,
    RetrievalResult,
    ScoreBreakdown,
    ScoreWeights,
    SemanticPromptCache,
)
from .config import (
    RECEIVER_GUIDED_VNEXT_POLICIES,
    ModePolicies,
    SemanticPromptConfig,
    VNextPolicy,
    load_semantic_prompt_config,
    policies_for_mode,
    vnext_policy_for_mode,
)
from .exchange import ContactExchangeResult, PacketInventory, exchange_one_way
from .learner import PromptLearner, SyntheticPromptLearner
from .metrics import continual_metrics
from .packet import PromptPacket
from .preflight import (
    estimate_packet_budget,
    estimate_receiver_guided_budget,
    run_preflight,
)
from .receiver_guided import (
    PromptDescriptor,
    PromptRequest,
    ReceiverGuidedExchangeResult,
    SenderManifest,
    receiver_guided_exchange_one_way,
)
from .reproducibility import setup_reproducibility
from .simulator import SemanticPromptSimulator

__all__ = [
    "AdmissionDecision",
    "ContactExchangeResult",
    "PacketInventory",
    "ModePolicies",
    "PromptLearner",
    "PromptDescriptor",
    "PromptPacket",
    "PromptRequest",
    "ReceiverGuidedExchangeResult",
    "RetrievalContext",
    "RetrievalResult",
    "RECEIVER_GUIDED_VNEXT_POLICIES",
    "ScoreBreakdown",
    "ScoreWeights",
    "SemanticPromptCache",
    "SemanticPromptConfig",
    "SemanticPromptSimulator",
    "SenderManifest",
    "SyntheticPromptLearner",
    "VNextPolicy",
    "continual_metrics",
    "estimate_packet_budget",
    "estimate_receiver_guided_budget",
    "exchange_one_way",
    "load_semantic_prompt_config",
    "policies_for_mode",
    "vnext_policy_for_mode",
    "receiver_guided_exchange_one_way",
    "run_preflight",
    "setup_reproducibility",
]
