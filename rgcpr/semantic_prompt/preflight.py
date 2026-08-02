from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .cache import RetrievalContext, ScoreWeights, SemanticPromptCache
from .config import SemanticPromptConfig
from .exchange import build_inventory
from .packet import PromptPacket
from .receiver_guided import (
    PromptRequest,
    PromptRequestEntry,
    build_sender_manifest,
)


def estimate_packet_budget(config: SemanticPromptConfig) -> dict[str, int | str]:
    shape = (
        len(config.prompt_layers),
        config.prompt_tokens_per_layer,
        config.vit_hidden_dim,
    )
    prompt = np.zeros(config.prompt_dim, dtype=np.float32)
    rng = np.random.default_rng(
        np.random.SeedSequence([20_260_721, config.key_dim])
    )
    key = rng.standard_normal(config.key_dim).astype(np.float32)
    key /= np.linalg.norm(key).clip(min=1e-12)
    update_signature = (
        np.zeros(config.dcfcl_update_signature_dim, dtype=np.float32)
        if config.emits_update_signature
        else None
    )
    packet = PromptPacket(
        source_agent_id=0,
        task_id=0,
        class_support=tuple(range(config.classes_per_task)),
        version=1,
        created_round=0,
        received_round=0,
        hops=0,
        prompt=prompt,
        key=key,
        example_count=1,
        provenance=("origin:0@0",),
        prompt_shape=shape,
        update_signature=update_signature,
    )
    forwarded = packet.forwarded(0, 1)
    context = RetrievalContext(
        task_id=0,
        class_support=packet.class_support,
        query_key=key.copy(),
    )
    empty_cache = SemanticPromptCache(
        99,
        config.cache_capacity_packets,
        config.cache_capacity_bytes,
        config.max_packet_bytes,
        ScoreWeights(),
    )
    empty_inventory = build_inventory(empty_cache, context).byte_size
    for index in range(config.cache_capacity_packets):
        task_id = index % config.num_tasks
        class_start = task_id * config.classes_per_task
        inventory_packet = PromptPacket(
            source_agent_id=index // config.num_tasks,
            task_id=task_id,
            class_support=tuple(
                range(class_start, class_start + config.classes_per_task)
            ),
            version=1,
            created_round=0,
            received_round=0,
            hops=0,
            prompt=prompt,
            key=key,
            example_count=1,
            provenance=(f"origin:{index}@0",),
            prompt_shape=shape,
            update_signature=update_signature,
        )
        empty_cache.admit(inventory_packet, context, 0)
    full_inventory_estimate = build_inventory(empty_cache, context).byte_size
    empty_capacity = max(
        0,
        (config.contact_byte_budget - empty_inventory) // forwarded.total_bytes,
    )
    full_capacity = max(
        0,
        (config.contact_byte_budget - full_inventory_estimate)
        // forwarded.total_bytes,
    )
    return {
        "prompt_payload_bytes": int(prompt.nbytes),
        "key_payload_bytes": int(key.nbytes),
        "update_signature_payload_bytes": (
            int(update_signature.nbytes) if update_signature is not None else 0
        ),
        "packet_metadata_bytes_origin": packet.metadata_bytes,
        "packet_total_bytes_origin": packet.total_bytes,
        "packet_total_bytes_forwarded": forwarded.total_bytes,
        "estimated_empty_inventory_bytes": empty_inventory,
        "estimated_full_inventory_bytes": full_inventory_estimate,
        "estimated_candidates_empty_inventory": int(empty_capacity),
        "estimated_candidates_full_inventory": int(full_capacity),
        "inventory_query_key_estimator": (
            "deterministic_normalized_float32_seed_20260721"
        ),
        "budget_class": (
            "binding"
            if full_capacity <= 1
            else "moderate"
            if full_capacity <= 4
            else "loose"
        ),
    }


def estimate_receiver_guided_budget(
    config: SemanticPromptConfig,
) -> dict[str, int | str]:
    """Estimate V2 capacity from a full manifest, request, and prompt payload."""

    shape = (
        len(config.prompt_layers),
        config.prompt_tokens_per_layer,
        config.vit_hidden_dim,
    )
    prompt = np.zeros(config.prompt_dim, dtype=np.float32)
    rng = np.random.default_rng(
        np.random.SeedSequence([20_260_722, config.key_dim])
    )
    context_key = rng.standard_normal(config.key_dim).astype(np.float32)
    context_key /= np.linalg.norm(context_key).clip(min=1e-12)
    context = RetrievalContext(
        task_id=0,
        class_support=tuple(range(config.classes_per_task)),
        query_key=context_key,
    )
    sender = SemanticPromptCache(
        0,
        config.cache_capacity_packets,
        config.cache_capacity_bytes,
        config.max_packet_bytes,
        ScoreWeights(),
    )
    for index in range(config.cache_capacity_packets):
        task_id = index % config.num_tasks
        class_start = task_id * config.classes_per_task
        key = rng.standard_normal(config.key_dim).astype(np.float32)
        key /= np.linalg.norm(key).clip(min=1e-12)
        candidate = PromptPacket(
            source_agent_id=index + 1,
            task_id=task_id,
            class_support=tuple(
                range(class_start, class_start + config.classes_per_task)
            ),
            version=1,
            created_round=0,
            received_round=0,
            hops=config.max_hops - 1,
            prompt=prompt,
            key=key,
            example_count=1,
            provenance=(f"origin:{index + 1}@0",)
            + tuple(
                f"relay:{hop % max(1, config.num_agents)}@{hop + 1}"
                for hop in range(config.max_hops - 1)
            ),
            prompt_shape=shape,
        )
        sender.admit(candidate, context, 0)
    manifest, payloads = build_sender_manifest(
        sender,
        receiver_id=99,
        current_round=1,
        allow_relay=True,
        max_hops=config.max_hops,
    )
    entries: list[PromptRequestEntry] = []
    prompt_payload_bytes = 0
    capacity = 0
    for descriptor in manifest.descriptors:
        tentative_entries = entries + [
            PromptRequestEntry(descriptor.packet_id, True, True)
        ]
        request = PromptRequest(99, 0, 1, tuple(tentative_entries))
        tentative_prompt_bytes = (
            prompt_payload_bytes + payloads[descriptor.packet_id].prompt.nbytes
        )
        if (
            manifest.total_bytes + request.byte_size + tentative_prompt_bytes
            > config.contact_byte_budget
        ):
            continue
        entries = tentative_entries
        prompt_payload_bytes = tentative_prompt_bytes
        capacity += 1
    empty_request = PromptRequest(99, 0, 1, ())
    one_request = PromptRequest(
        99,
        0,
        1,
        (
            PromptRequestEntry(
                manifest.descriptors[0].packet_id, True, True
            ),
        )
        if manifest.descriptors
        else (),
    )
    full_manifest_plus_empty_request = manifest.total_bytes + empty_request.byte_size
    return {
        "estimator": "receiver_guided_full_manifest_request_prompt_v1",
        "prompt_payload_bytes": int(prompt.nbytes),
        "estimated_packet_total_bytes": max(
            (item.stored_packet_bytes for item in manifest.descriptors),
            default=int(prompt.nbytes),
        ),
        "full_manifest_descriptor_count": len(manifest.descriptors),
        "full_manifest_metadata_bytes": manifest.metadata_bytes,
        "full_manifest_key_bytes": manifest.key_payload_bytes,
        "full_manifest_update_signature_bytes": (
            manifest.update_signature_payload_bytes
        ),
        "full_manifest_total_bytes": manifest.total_bytes,
        "empty_request_bytes": empty_request.byte_size,
        "one_request_bytes": one_request.byte_size,
        "full_manifest_plus_empty_request_bytes": (
            full_manifest_plus_empty_request
        ),
        "estimated_requested_prompt_capacity": capacity,
        "budget_class": (
            "insufficient_manifest"
            if full_manifest_plus_empty_request > config.contact_byte_budget
            else "binding"
            if capacity <= 1
            else "moderate"
            if capacity <= 4
            else "loose"
        ),
    }


def run_preflight(
    config: SemanticPromptConfig,
    *,
    check_output: bool = True,
    reproducibility_snapshot: dict[str, object] | None = None,
) -> dict[str, object]:
    config.preflight()
    report: dict[str, object] = {
        "backend": config.backend,
        "dataset": config.dataset,
        "run_dir": str(config.run_dir.resolve()),
        "existing_run_policy": config.existing_run_policy,
        "checks": {},
    }
    checks = report["checks"]
    assert isinstance(checks, dict)
    if config.backend == "synthetic":
        checks["backend"] = "synthetic mechanism proxy ready"
    elif config.backend == "torchvision_vit":
        if reproducibility_snapshot is None:
            from .reproducibility import setup_reproducibility

            reproducibility_snapshot = setup_reproducibility(
                config.seed, config.deterministic
            )
        checks["reproducibility"] = reproducibility_snapshot
        try:
            import torch
            import torchvision
        except ImportError as error:
            raise RuntimeError(
                "torchvision_vit requires importable torch and torchvision"
            ) from error
        checks["python_torch_torchvision"] = {
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
        }
        checks["cuda"] = {
            "required": config.require_cuda,
            "available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "requested_device": config.device,
        }
        if config.require_cuda and not torch.cuda.is_available():
            raise RuntimeError(
                "Formal torchvision_vit run requires CUDA, but torch.cuda.is_available() is false"
            )
        if config.device.startswith("cuda") and torch.cuda.is_available():
            device_index = int(config.device.split(":", 1)[1]) if ":" in config.device else 0
            if device_index >= torch.cuda.device_count():
                raise RuntimeError(f"Requested CUDA device does not exist: {config.device}")
            checks["cuda"]["capability"] = torch.cuda.get_device_capability(device_index)
            checks["cuda"]["name"] = torch.cuda.get_device_name(device_index)
        data_root = Path(config.data_root).expanduser()
        dataset_directory = {
            "cifar10": "cifar-10-batches-py",
            "cifar100": "cifar-100-python",
        }[config.dataset]
        cifar_dir = data_root / dataset_directory
        archive_name = {
            "cifar10": "cifar-10-python.tar.gz",
            "cifar100": "cifar-100-python.tar.gz",
        }[config.dataset]
        archive_path = data_root / archive_name
        checks["data"] = {
            "root": str(data_root.resolve()),
            f"{config.dataset}_present": cifar_dir.is_dir(),
            "extracted_directory": str(cifar_dir),
            "archive_present": archive_path.is_file(),
            "download_data": config.download_data,
        }
        if not cifar_dir.is_dir() and not archive_path.is_file() and not config.download_data:
            raise FileNotFoundError(
                f"{config.dataset} data not found under {data_root}; stage the "
                f"{archive_name} archive, extract it, or set download_data=true"
            )
        checks["data"]["ready_without_network"] = bool(
            cifar_dir.is_dir() or archive_path.is_file()
        )
        checks["pretrained_weights"] = {
            "policy": config.pretrained_weights,
            "allow_download": config.allow_weight_download,
        }
        if config.pretrained_weights != "none" and config.vit_model == "vit_b_16":
            from torchvision.models import ViT_B_16_Weights

            weights = (
                ViT_B_16_Weights.DEFAULT
                if config.pretrained_weights == "default"
                else ViT_B_16_Weights.IMAGENET1K_V1
            )
            checkpoint = (
                Path(torch.hub.get_dir())
                / "checkpoints"
                / Path(urlparse(weights.url).path).name
            )
            checks["pretrained_weights"]["cache_path"] = str(checkpoint)
            checks["pretrained_weights"]["cached"] = checkpoint.is_file()
            if not checkpoint.is_file() and not config.allow_weight_download:
                raise FileNotFoundError(
                    f"Pretrained weights are not cached at {checkpoint}; enable download or stage them"
                )
        if config.uses_descriptor_pull:
            budget = estimate_receiver_guided_budget(config)
            checks["receiver_guided_packet_budget"] = budget
            if int(budget["full_manifest_plus_empty_request_bytes"]) > (
                config.contact_byte_budget
            ):
                raise ValueError(
                    "contact_byte_budget cannot carry the full V2 manifest and "
                    "an empty request"
                )
            estimated = int(budget["estimated_requested_prompt_capacity"])
        else:
            budget = estimate_packet_budget(config)
            checks["packet_budget"] = budget
            if config.max_packet_bytes < int(budget["packet_total_bytes_origin"]):
                raise ValueError(
                    "max_packet_bytes is smaller than the estimated prompt packet"
                )
            estimated = int(budget["estimated_candidates_full_inventory"])
        minimum_packet_capacity = int(
            budget.get("estimated_packet_total_bytes", budget["prompt_payload_bytes"])
        )
        if config.max_packet_bytes < minimum_packet_capacity:
            raise ValueError(
                "max_packet_bytes is smaller than the estimated complete prompt packet"
            )
        minimum = config.expected_packets_per_direction_min
        maximum = config.expected_packets_per_direction_max
        if minimum or maximum:
            if not minimum <= estimated <= maximum:
                raise ValueError(
                    f"Estimated full-state transfer capacity {estimated} is outside "
                    f"the declared range [{minimum}, {maximum}]"
                )
    if check_output and config.run_dir.exists():
        if config.existing_run_policy == "fail":
            raise FileExistsError(
                f"Run directory already exists: {config.run_dir}"
            )
        if config.existing_run_policy == "resume" and not (
            config.run_dir / "summary.json"
        ).is_file():
            raise RuntimeError(
                "resume requires an existing complete summary.json; partial training resume is unsupported"
            )
        checks["output"] = config.existing_run_policy
    else:
        checks["output"] = "new"
    report["status"] = "ready"
    return report
