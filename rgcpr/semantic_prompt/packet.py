from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np


def _canonical_json_bytes(value: Dict[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


@dataclass(frozen=True)
class PromptPacket:
    """A transferable prompt and its audit metadata.

    ``payload_bytes`` is exactly the in-memory bytes of the contiguous prompt,
    key, and optional update-signature arrays. ``metadata_bytes`` is exactly
    the UTF-8 byte length of the canonical public metadata representation used
    by this simulator.
    """

    source_agent_id: int
    task_id: int
    class_support: tuple[int, ...]
    version: int
    created_round: int
    received_round: int
    hops: int
    prompt: np.ndarray
    key: np.ndarray
    example_count: int
    provenance: tuple[str, ...]
    prompt_shape: tuple[int, ...] | None = None
    update_signature: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.source_agent_id < 0 or self.task_id < 0:
            raise ValueError("source_agent_id and task_id must be non-negative")
        if self.version <= 0 or self.example_count <= 0:
            raise ValueError("version and example_count must be positive")
        if self.created_round < 0 or self.received_round < 0 or self.hops < 0:
            raise ValueError("rounds and hops must be non-negative")
        prompt = np.ascontiguousarray(self.prompt).copy()
        key = np.ascontiguousarray(self.key).copy()
        if prompt.ndim != 1 or key.ndim != 1:
            raise ValueError("prompt and key must be one-dimensional arrays")
        if not np.issubdtype(prompt.dtype, np.floating):
            raise ValueError("prompt must use a floating-point dtype")
        if not np.issubdtype(key.dtype, np.floating):
            raise ValueError("key must use a floating-point dtype")
        support = tuple(sorted(set(int(value) for value in self.class_support)))
        if not support or support[0] < 0:
            raise ValueError("class_support must contain non-negative class ids")
        prompt.setflags(write=False)
        key.setflags(write=False)
        signature = None
        if self.update_signature is not None:
            signature = np.ascontiguousarray(self.update_signature).copy()
            if signature.ndim != 1:
                raise ValueError("update_signature must be one-dimensional")
            if not np.issubdtype(signature.dtype, np.floating):
                raise ValueError("update_signature must use a floating-point dtype")
            if not np.all(np.isfinite(signature)):
                raise ValueError("update_signature must contain finite values")
            signature.setflags(write=False)
        logical_shape = (
            tuple(int(value) for value in self.prompt_shape)
            if self.prompt_shape is not None
            else tuple(int(value) for value in prompt.shape)
        )
        if not logical_shape or any(value <= 0 for value in logical_shape):
            raise ValueError("prompt_shape must contain positive dimensions")
        if int(np.prod(logical_shape)) != prompt.size:
            raise ValueError("prompt_shape does not match flattened prompt size")
        object.__setattr__(self, "prompt", prompt)
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "class_support", support)
        object.__setattr__(self, "provenance", tuple(str(item) for item in self.provenance))
        object.__setattr__(self, "prompt_shape", logical_shape)
        object.__setattr__(self, "update_signature", signature)

    @property
    def lineage_key(self) -> tuple[int, int]:
        return self.source_agent_id, self.task_id

    @property
    def packet_id(self) -> str:
        identity = {
            "source_agent_id": self.source_agent_id,
            "task_id": self.task_id,
            "class_support": list(self.class_support),
            "version": self.version,
            "created_round": self.created_round,
            "example_count": self.example_count,
            "prompt_dtype": self.prompt.dtype.str,
            "prompt_shape": list(self.prompt.shape),
            "prompt_logical_shape": list(self.prompt_shape),
            "key_dtype": self.key.dtype.str,
            "key_shape": list(self.key.shape),
        }
        if self.update_signature is not None:
            identity.update(
                {
                    "update_signature_dtype": self.update_signature.dtype.str,
                    "update_signature_shape": list(self.update_signature.shape),
                }
            )
        digest = hashlib.sha256()
        digest.update(_canonical_json_bytes(identity))
        digest.update(self.prompt.tobytes(order="C"))
        digest.update(self.key.tobytes(order="C"))
        if self.update_signature is not None:
            digest.update(self.update_signature.tobytes(order="C"))
        return digest.hexdigest()

    def public_metadata(self) -> Dict[str, Any]:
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
            "prompt_dtype": self.prompt.dtype.str,
            "prompt_shape": list(self.prompt.shape),
            "prompt_logical_shape": list(self.prompt_shape),
            "key_dtype": self.key.dtype.str,
            "key_shape": list(self.key.shape),
        }
        if self.update_signature is not None:
            metadata.update(
                {
                    "update_signature_dtype": self.update_signature.dtype.str,
                    "update_signature_shape": list(self.update_signature.shape),
                }
            )
        return metadata

    @property
    def payload_bytes(self) -> int:
        signature_bytes = (
            int(self.update_signature.nbytes)
            if self.update_signature is not None
            else 0
        )
        return int(self.prompt.nbytes + self.key.nbytes + signature_bytes)

    @property
    def update_signature_bytes(self) -> int:
        return (
            int(self.update_signature.nbytes)
            if self.update_signature is not None
            else 0
        )

    @property
    def metadata_bytes(self) -> int:
        return len(_canonical_json_bytes(self.public_metadata()))

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.metadata_bytes

    def restore_prompt(self) -> np.ndarray:
        restored = self.prompt.reshape(self.prompt_shape).copy()
        restored.setflags(write=False)
        return restored

    def forwarded(self, forwarder_id: int, round_id: int) -> "PromptPacket":
        """Return a relay clone while preserving the stable packet identity."""

        return PromptPacket(
            source_agent_id=self.source_agent_id,
            task_id=self.task_id,
            class_support=self.class_support,
            version=self.version,
            created_round=self.created_round,
            received_round=round_id,
            hops=self.hops + 1,
            prompt=self.prompt.copy(),
            key=self.key.copy(),
            example_count=self.example_count,
            provenance=self.provenance + (f"relay:{forwarder_id}@{round_id}",),
            prompt_shape=self.prompt_shape,
            update_signature=(
                self.update_signature.copy()
                if self.update_signature is not None
                else None
            ),
        )
