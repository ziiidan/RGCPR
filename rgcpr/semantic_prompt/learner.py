from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from .cache import RetrievalContext, RetrievalResult
from .config import SemanticPromptConfig
from .packet import PromptPacket


@dataclass(frozen=True)
class RetrievalUse:
    packet_id: str
    relevant: bool
    used: bool
    proxy_gain: float


@runtime_checkable
class PromptLearner(Protocol):
    """Backend boundary required by the semantic prompt protocol.

    An image backend must derive retrieval context from the current local
    training stream, export prompt/key tensors as ``PromptPacket`` objects,
    consume retrieved packets, and evaluate an accuracy matrix offline. Online
    methods in this protocol never accept test labels, test loss, or future task
    identities.
    """

    agent_id: int
    mechanism_proxy: bool

    def current_training_context(self, round_id: int) -> RetrievalContext: ...

    def train_round(self, round_id: int) -> PromptPacket | None: ...

    def use_retrieved(
        self, results: Sequence[RetrievalResult], round_id: int
    ) -> tuple[RetrievalUse, ...]: ...

    def evaluation_vector(self) -> np.ndarray: ...

    @property
    def task_order(self) -> tuple[int, ...]: ...


def make_task_keys(seed: int, num_tasks: int, dimension: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 71003)
    values = rng.normal(size=(num_tasks, dimension))
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


class SyntheticPromptLearner:
    """Deterministic mechanism proxy, not a classifier or image learner."""

    mechanism_proxy = True

    def __init__(
        self,
        agent_id: int,
        config: SemanticPromptConfig,
        task_keys: np.ndarray,
    ) -> None:
        self.agent_id = agent_id
        self.config = config
        self._task_keys = task_keys
        self._task_order = tuple(
            (agent_id + offset) % config.num_tasks
            for offset in range(config.num_tasks)
        )
        self._competence = np.zeros(config.num_tasks, dtype=np.float64)
        self._versions = np.zeros(config.num_tasks, dtype=np.int64)
        self._last_emitted_task: int | None = None

    @property
    def task_order(self) -> tuple[int, ...]:
        return self._task_order

    def _stage(self, round_id: int) -> int:
        return min(round_id // self.config.task_duration_rounds, self.config.num_tasks - 1)

    def _task(self, round_id: int) -> int:
        return self._task_order[self._stage(round_id)]

    def _classes(self, task_id: int) -> tuple[int, ...]:
        return tuple(
            (task_id * self.config.classes_per_task + offset)
            % self.config.num_classes
            for offset in range(self.config.classes_per_task)
        )

    def current_training_context(self, round_id: int) -> RetrievalContext:
        task_id = self._task(round_id)
        return RetrievalContext(
            task_id=task_id,
            class_support=self._classes(task_id),
            query_key=self._task_keys[task_id].astype(np.float32),
        )

    def train_round(self, round_id: int) -> PromptPacket | None:
        task_id = self._task(round_id)
        inactive = np.ones(self.config.num_tasks, dtype=bool)
        inactive[task_id] = False
        self._competence[inactive] *= 1.0 - self.config.proxy_forgetting_rate
        self._competence[task_id] = min(
            1.0, self._competence[task_id] + self.config.proxy_local_gain
        )
        should_emit = (
            self._last_emitted_task != task_id
            or round_id % self.config.local_packet_interval == 0
        )
        if not should_emit:
            return None
        self._last_emitted_task = task_id
        self._versions[task_id] += 1
        version = int(self._versions[task_id])
        rng = np.random.default_rng(
            self.config.seed * 1_000_003
            + self.agent_id * 10_007
            + task_id * 101
            + version
        )
        base = self._task_keys[task_id]
        prompt = (
            base * (0.8 + 0.2 * self._competence[task_id])
            + rng.normal(0.0, 0.015, size=base.shape)
        ).astype(np.float32)
        key = (base + rng.normal(0.0, 0.005, size=base.shape)).astype(np.float32)
        return PromptPacket(
            source_agent_id=self.agent_id,
            task_id=task_id,
            class_support=self._classes(task_id),
            version=version,
            created_round=round_id,
            received_round=round_id,
            hops=0,
            prompt=prompt,
            key=key,
            example_count=32,
            provenance=(f"origin:{self.agent_id}@{round_id}",),
        )

    def use_retrieved(
        self, results: Sequence[RetrievalResult], round_id: int
    ) -> tuple[RetrievalUse, ...]:
        context = self.current_training_context(round_id)
        uses: list[RetrievalUse] = []
        for result in results:
            packet = result.packet
            relevant = packet.task_id == context.task_id or bool(
                set(packet.class_support) & set(context.class_support)
            )
            positive_alignment = max(0.0, result.score.query_alignment)
            gain = (
                self.config.proxy_retrieval_gain
                * positive_alignment
                / result.rank
                if relevant
                else 0.0
            )
            used = gain > 0.0
            if used:
                self._competence[context.task_id] = min(
                    1.0, self._competence[context.task_id] + gain
                )
            uses.append(RetrievalUse(packet.packet_id, relevant, used, gain))
        return tuple(uses)

    def evaluation_vector(self) -> np.ndarray:
        return np.clip(self._competence.copy(), 0.0, 1.0)


class PowderPromptLearner:
    """Reserved adapter name for the future Powder/ViT image backend."""

    mechanism_proxy = False

    def __init__(self, *_: object, **__: object) -> None:
        raise NotImplementedError(
            "PowderPromptLearner is an interface placeholder. Integration requires "
            "the official prompt model, task-stream loaders, train-only query-key "
            "extraction, packet import/export, and offline accuracy evaluation."
        )
