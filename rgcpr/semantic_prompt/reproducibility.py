from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from typing import Any, Iterable

import numpy as np


CUBLAS_WORKSPACE_CONFIG = ":4096:8"
CLASSIFIER_SEED_POLICY = (
    "sha256('semantic_prompt_classifier_v1:{config_seed}:{agent_id}') "
    "first_8_bytes_masked_to_63_bits"
)
PROMPT_SEED_POLICY = "config_seed*10007+agent_id (isolated torch.Generator)"
DATALOADER_SEED_POLICY = (
    "shuffle=True train loaders use an isolated deterministic torch.Generator with "
    "base seed=config_seed*1000003+agent_id*1009+round_id; legacy schema-v5/YAML "
    "non-shuffle loaders leave generator unset; receiver_guided_protocol_enabled V2 "
    "non-shuffle query/gate/audit/eval loaders use an isolated deterministic generator"
)


def classifier_seed(config_seed: int, agent_id: int) -> int:
    payload = f"semantic_prompt_classifier_v1:{config_seed}:{agent_id}".encode(
        "ascii"
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & (
        (1 << 63) - 1
    )


def setup_reproducibility(seed: int, deterministic: bool) -> dict[str, Any]:
    """Seed all RNGs and install strict deterministic execution before CUDA use."""

    configured_seed = int(seed)
    numpy_seed = configured_seed % (2**32)
    torch_seed = configured_seed % (2**63)
    cublas_before = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    pythonhashseed_before = os.environ.get("PYTHONHASHSEED")
    if deterministic:
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_initialized() and cublas_before != CUBLAS_WORKSPACE_CONFIG:
                raise RuntimeError(
                    "Strict deterministic setup must run before CUDA initialization; "
                    "CUBLAS_WORKSPACE_CONFIG was not already configured"
                )
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    os.environ["PYTHONHASHSEED"] = str(numpy_seed)

    import torch

    random.seed(configured_seed)
    np.random.seed(numpy_seed)
    torch.manual_seed(torch_seed)
    torch.cuda.manual_seed_all(torch_seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.set_deterministic_debug_mode("error")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.use_deterministic_algorithms(False)
        torch.set_deterministic_debug_mode("default")

    return {
        "configured_seed": configured_seed,
        "python_random_seed": configured_seed,
        "numpy_seed": numpy_seed,
        "torch_seed": torch_seed,
        "deterministic": bool(deterministic),
        "deterministic_algorithms_enabled": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "deterministic_debug_mode": int(torch.get_deterministic_debug_mode()),
        "cublas_workspace_config": str(
            os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
        ),
        "pythonhashseed_environment": str(os.environ.get("PYTHONHASHSEED", "")),
        "pythonhashseed_preconfigured_before_setup": (
            pythonhashseed_before == str(numpy_seed)
        ),
        "pythonhashseed_current_interpreter_semantics": (
            "runtime os.environ assignment is not retroactive; launch scripts set "
            "PYTHONHASHSEED before process start"
        ),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "python_version": str(platform.python_version()),
        "numpy_version": str(np.__version__),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": (
            None if torch.version.cuda is None else str(torch.version.cuda)
        ),
        "cudnn_version": (
            None
            if torch.backends.cudnn.version() is None
            else int(torch.backends.cudnn.version())
        ),
        "strict_unsupported_operation_policy": "raise_runtime_error_no_warn_fallback",
    }


def hash_named_tensors(named_tensors: Iterable[tuple[str, Any]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(named_tensors, key=lambda item: item[0]):
        value = tensor.detach().cpu().contiguous()
        metadata = {
            "name": str(name),
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        encoded = json.dumps(
            metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        raw = value.numpy().tobytes(order="C")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def combined_initial_state_hash(per_agent: dict[int, str]) -> str:
    payload = [
        {"agent_id": int(agent_id), "initial_state_sha256": value}
        for agent_id, value in sorted(per_agent.items())
    ]
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
