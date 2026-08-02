from __future__ import annotations

import hashlib
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import SemanticPromptConfig


def _ensure_staged_cifar_extracted(config: SemanticPromptConfig) -> None:
    root = Path(config.data_root).expanduser()
    directory_name, archive_name = {
        "cifar10": ("cifar-10-batches-py", "cifar-10-python.tar.gz"),
        "cifar100": ("cifar-100-python", "cifar-100-python.tar.gz"),
    }[config.dataset]
    extracted = root / directory_name
    archive = root / archive_name
    if extracted.is_dir() or not archive.is_file():
        return
    root.mkdir(parents=True, exist_ok=True)
    resolved_root = root.resolve()
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            destination = (root / member.name).resolve()
            if destination != resolved_root and resolved_root not in destination.parents:
                raise RuntimeError(
                    f"Unsafe path in staged CIFAR archive: {member.name}"
                )
        handle.extractall(root, filter="data")
    if not extracted.is_dir():
        raise RuntimeError(
            f"Staged archive {archive} did not create expected {extracted}"
        )


def canonical_task_classes(
    num_tasks: int, classes_per_task: int
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(range(task_id * classes_per_task, (task_id + 1) * classes_per_task))
        for task_id in range(num_tasks)
    )


def partition_train_indices(
    targets: Sequence[int],
    num_agents: int,
    num_tasks: int,
    classes_per_task: int,
    seed: int,
    *,
    strategy: str = "class_balanced",
    dirichlet_alpha: float = 0.30,
    dirichlet_min_examples_per_class: int = 20,
    complementary_source_agents: Sequence[int] = (0, 1),
    complementary_receiver_agents: Sequence[int] = (3, 4),
    complementary_dominant_fraction: float = 0.90,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Build deterministic balanced, Dirichlet, or complementary partitions."""

    if strategy not in {"class_balanced", "dirichlet", "complementary_pair"}:
        raise ValueError(
            "strategy must be class_balanced, dirichlet, or complementary_pair"
        )
    if dirichlet_alpha <= 0.0:
        raise ValueError("dirichlet_alpha must be positive")
    if dirichlet_min_examples_per_class < 0:
        raise ValueError("dirichlet_min_examples_per_class must be non-negative")

    labels = np.asarray(targets, dtype=np.int64)
    task_classes = canonical_task_classes(num_tasks, classes_per_task)
    source_agents = tuple(int(value) for value in complementary_source_agents)
    receiver_agents = tuple(int(value) for value in complementary_receiver_agents)
    if strategy == "complementary_pair":
        if not source_agents or not receiver_agents:
            raise ValueError("complementary groups cannot be empty")
        if set(source_agents) & set(receiver_agents):
            raise ValueError("complementary groups must be disjoint")
        if any(
            value < 0 or value >= num_agents
            for value in (*source_agents, *receiver_agents)
        ):
            raise ValueError("complementary group contains an invalid agent id")
        if not 0.5 < complementary_dominant_fraction < 1.0:
            raise ValueError("complementary_dominant_fraction must be in (0.5, 1)")
    partitions = [[[] for _ in range(num_tasks)] for _ in range(num_agents)]
    for task_id, classes in enumerate(task_classes):
        for class_position, class_id in enumerate(classes):
            indices = np.flatnonzero(labels == class_id)
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, 91_003, class_id])
            )
            shuffled = indices[rng.permutation(len(indices))]
            if strategy == "class_balanced":
                splits = np.array_split(shuffled, num_agents)
            elif strategy == "dirichlet":
                minimum_total = num_agents * dirichlet_min_examples_per_class
                if len(shuffled) < minimum_total:
                    raise ValueError(
                        f"Class {class_id} has {len(shuffled)} examples, fewer than "
                        f"the required Dirichlet minimum {minimum_total}"
                    )
                proportions = rng.dirichlet(
                    np.full(num_agents, dirichlet_alpha, dtype=np.float64)
                )
                remaining = len(shuffled) - minimum_total
                fractional_counts = proportions * remaining
                counts = np.floor(fractional_counts).astype(np.int64)
                counts += dirichlet_min_examples_per_class
                remainder = len(shuffled) - int(counts.sum())
                if remainder:
                    fractional_parts = fractional_counts - np.floor(fractional_counts)
                    order = np.argsort(-fractional_parts, kind="stable")
                    counts[order[:remainder]] += 1
                boundaries = np.cumsum(counts)[:-1]
                splits = np.split(shuffled, boundaries)
            else:
                minimum_total = num_agents * dirichlet_min_examples_per_class
                if len(shuffled) < minimum_total:
                    raise ValueError(
                        f"Class {class_id} has {len(shuffled)} examples, fewer than "
                        f"the required complementary minimum {minimum_total}"
                    )
                remaining = len(shuffled) - minimum_total
                source_dominant = class_position < max(1, len(classes) // 2)
                dominant = source_agents if source_dominant else receiver_agents
                secondary = receiver_agents if source_dominant else source_agents
                other = tuple(
                    value
                    for value in range(num_agents)
                    if value not in set((*dominant, *secondary))
                )
                weights = np.zeros(num_agents, dtype=np.float64)
                dominant_mass = complementary_dominant_fraction
                secondary_mass = max(0.0, 1.0 - dominant_mass - 0.02 * len(other))
                for agent_id in dominant:
                    weights[agent_id] = dominant_mass / len(dominant)
                for agent_id in secondary:
                    weights[agent_id] = secondary_mass / len(secondary)
                for agent_id in other:
                    weights[agent_id] = 0.02
                weights /= weights.sum()
                fractional_counts = weights * remaining
                counts = np.floor(fractional_counts).astype(np.int64)
                counts += dirichlet_min_examples_per_class
                remainder = len(shuffled) - int(counts.sum())
                if remainder:
                    fractional_parts = fractional_counts - np.floor(fractional_counts)
                    order = np.argsort(-fractional_parts, kind="stable")
                    counts[order[:remainder]] += 1
                splits = np.split(shuffled, np.cumsum(counts)[:-1])
            for agent_id, split in enumerate(splits):
                partitions[agent_id][task_id].extend(int(value) for value in split)
    return tuple(
        tuple(tuple(sorted(indices)) for indices in agent_tasks)
        for agent_tasks in partitions
    )


def _indices_fingerprint(values: Sequence[int]) -> str:
    array = np.asarray(values, dtype=np.int64)
    return hashlib.sha256(array.tobytes()).hexdigest()


def class_balanced_round_robin_order(
    indices: Sequence[int],
    targets: Sequence[int],
    classes: Sequence[int],
    *,
    seed: int,
    seed_offset: int,
    agent_id: int,
    task_id: int,
    role_offset: int,
) -> tuple[int, ...]:
    """Deterministically order a role split so every class appears per cycle."""

    labels = np.asarray(targets, dtype=np.int64)
    values = tuple(int(value) for value in indices)
    value_set = set(values)
    class_values = tuple(int(value) for value in classes)
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [seed, seed_offset, agent_id, task_id, role_offset]
        )
    )
    class_order = tuple(
        class_values[index] for index in rng.permutation(len(class_values))
    )
    buckets = {
        class_id: tuple(sorted(value for value in values if labels[value] == class_id))
        for class_id in class_order
    }
    ordered_values: list[int] = []
    maximum_count = max((len(bucket) for bucket in buckets.values()), default=0)
    for position in range(maximum_count):
        for class_id in class_order:
            bucket = buckets[class_id]
            if position < len(bucket):
                ordered_values.append(bucket[position])
    ordered = tuple(ordered_values)
    if len(ordered) != len(values) or set(ordered) != value_set:
        raise RuntimeError(
            "Class-balanced role ordering did not preserve the partition indices"
        )
    return ordered


def _prefix_class_counts(
    indices: Sequence[int], targets: Sequence[int], limit: int
) -> dict[str, int]:
    labels = np.asarray(targets, dtype=np.int64)
    return {
        str(int(class_id)): int(count)
        for class_id, count in zip(
            *np.unique(labels[np.asarray(indices[:limit], dtype=np.int64)], return_counts=True)
        )
    }


def _heldout_evaluation_descriptor(
    gate_order: Sequence[int],
    audit_order: Sequence[int],
    targets: Sequence[int],
    *,
    batch_size: int,
    batch_limit: int,
) -> dict[str, Any]:
    evaluation_limit = int(batch_limit) * int(batch_size)
    return {
        "gate_calibration_consumption_order_fingerprint": (
            _indices_fingerprint(gate_order)
        ),
        "audit_validation_consumption_order_fingerprint": (
            _indices_fingerprint(audit_order)
        ),
        "gate_evaluated_count_per_event": min(
            len(gate_order), evaluation_limit
        ),
        "audit_evaluated_count_per_event": min(
            len(audit_order), evaluation_limit
        ),
        "gate_evaluated_class_counts_per_event": _prefix_class_counts(
            gate_order, targets, evaluation_limit
        ),
        "audit_evaluated_class_counts_per_event": _prefix_class_counts(
            audit_order, targets, evaluation_limit
        ),
    }


def _three_way_partition_descriptor(
    targets: Sequence[int],
    classes: Sequence[int],
    optimizer_indices: Sequence[int],
    gate_indices: Sequence[int],
    audit_indices: Sequence[int],
    original_indices: Sequence[int],
) -> dict[str, Any]:
    labels = np.asarray(targets, dtype=np.int64)
    role_values = {
        "optimizer_train": tuple(int(value) for value in optimizer_indices),
        "gate_calibration": tuple(int(value) for value in gate_indices),
        "audit_validation": tuple(int(value) for value in audit_indices),
    }
    role_sets = {name: set(values) for name, values in role_values.items()}
    pairwise_disjoint = {
        "optimizer_train__gate_calibration": not bool(
            role_sets["optimizer_train"] & role_sets["gate_calibration"]
        ),
        "optimizer_train__audit_validation": not bool(
            role_sets["optimizer_train"] & role_sets["audit_validation"]
        ),
        "gate_calibration__audit_validation": not bool(
            role_sets["gate_calibration"] & role_sets["audit_validation"]
        ),
    }
    union = set().union(*role_sets.values())
    original = set(int(value) for value in original_indices)
    class_rows = []
    for class_id in classes:
        class_role_values = {
            name: tuple(value for value in values if labels[value] == class_id)
            for name, values in role_values.items()
        }
        class_role_sets = {
            name: set(values) for name, values in class_role_values.items()
        }
        class_union = set().union(*class_role_sets.values())
        class_original = {
            int(value) for value in original_indices if labels[value] == class_id
        }
        class_rows.append(
            {
                "class_id": int(class_id),
                **{
                    f"{name}_count": len(values)
                    for name, values in class_role_values.items()
                },
                **{
                    f"{name}_indices_fingerprint": _indices_fingerprint(values)
                    for name, values in class_role_values.items()
                },
                "pairwise_disjoint": {
                    "optimizer_train__gate_calibration": not bool(
                        class_role_sets["optimizer_train"]
                        & class_role_sets["gate_calibration"]
                    ),
                    "optimizer_train__audit_validation": not bool(
                        class_role_sets["optimizer_train"]
                        & class_role_sets["audit_validation"]
                    ),
                    "gate_calibration__audit_validation": not bool(
                        class_role_sets["gate_calibration"]
                        & class_role_sets["audit_validation"]
                    ),
                },
                "reconstructs_original_class_partition": class_union
                == class_original,
            }
        )
    return {
        **{f"{name}_count": len(values) for name, values in role_values.items()},
        **{
            f"{name}_indices_fingerprint": _indices_fingerprint(values)
            for name, values in role_values.items()
        },
        "pairwise_disjoint": pairwise_disjoint,
        "all_pairwise_disjoint": all(pairwise_disjoint.values()),
        "reconstructs_original_partition": union == original,
        "classes": class_rows,
    }


def split_train_calibration_indices(
    partitions: tuple[tuple[tuple[int, ...], ...], ...],
    targets: Sequence[int],
    task_classes: Sequence[Sequence[int]],
    *,
    fraction: float,
    seed: int,
    seed_offset: int,
) -> tuple[
    tuple[tuple[tuple[int, ...], ...], ...],
    tuple[tuple[tuple[int, ...], ...], ...],
]:
    """Deterministically hold out a class-balanced calibration subset."""

    if not 0.0 < fraction < 1.0:
        raise ValueError("calibration fraction must be in (0, 1)")
    labels = np.asarray(targets, dtype=np.int64)
    train_agents: list[list[tuple[int, ...]]] = []
    calibration_agents: list[list[tuple[int, ...]]] = []
    for agent_id, agent_tasks in enumerate(partitions):
        train_tasks: list[tuple[int, ...]] = []
        calibration_tasks: list[tuple[int, ...]] = []
        for task_id, indices in enumerate(agent_tasks):
            train_values: list[int] = []
            calibration_values: list[int] = []
            index_array = np.asarray(indices, dtype=np.int64)
            for class_id in task_classes[task_id]:
                class_indices = index_array[labels[index_array] == class_id]
                if len(class_indices) < 2:
                    raise ValueError(
                        "Each agent/task/class needs at least two examples for a "
                        "disjoint train/calibration split"
                    )
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [seed, seed_offset, agent_id, task_id, int(class_id)]
                    )
                )
                shuffled = class_indices[rng.permutation(len(class_indices))]
                count = int(round(len(shuffled) * fraction))
                calibration_count = min(len(shuffled) - 1, max(1, count))
                calibration_values.extend(
                    int(value) for value in shuffled[:calibration_count]
                )
                train_values.extend(
                    int(value) for value in shuffled[calibration_count:]
                )
            train_tasks.append(tuple(sorted(train_values)))
            calibration_tasks.append(tuple(sorted(calibration_values)))
        train_agents.append(train_tasks)
        calibration_agents.append(calibration_tasks)
    return (
        tuple(tuple(tasks) for tasks in train_agents),
        tuple(tuple(tasks) for tasks in calibration_agents),
    )


def split_train_gate_audit_indices(
    partitions: tuple[tuple[tuple[int, ...], ...], ...],
    targets: Sequence[int],
    task_classes: Sequence[Sequence[int]],
    *,
    heldout_fraction: float,
    gate_share: float,
    seed: int,
    seed_offset: int,
) -> tuple[
    tuple[tuple[tuple[int, ...], ...], ...],
    tuple[tuple[tuple[int, ...], ...], ...],
    tuple[tuple[tuple[int, ...], ...], ...],
]:
    """Create deterministic class-balanced optimizer/gate/audit partitions."""

    if not 0.0 < heldout_fraction < 1.0:
        raise ValueError("heldout_fraction must be in (0, 1)")
    if not 0.0 < gate_share < 1.0:
        raise ValueError("gate_share must be in (0, 1)")
    labels = np.asarray(targets, dtype=np.int64)
    optimizer_agents: list[list[tuple[int, ...]]] = []
    gate_agents: list[list[tuple[int, ...]]] = []
    audit_agents: list[list[tuple[int, ...]]] = []
    for agent_id, agent_tasks in enumerate(partitions):
        optimizer_tasks: list[tuple[int, ...]] = []
        gate_tasks: list[tuple[int, ...]] = []
        audit_tasks: list[tuple[int, ...]] = []
        for task_id, indices in enumerate(agent_tasks):
            optimizer_values: list[int] = []
            gate_values: list[int] = []
            audit_values: list[int] = []
            index_array = np.asarray(indices, dtype=np.int64)
            for class_id in task_classes[task_id]:
                class_indices = index_array[labels[index_array] == class_id]
                count = len(class_indices)
                if count < 3:
                    raise ValueError(
                        "Each agent/task/class needs at least three examples for "
                        "optimizer-train, gate-calibration, and audit-validation"
                    )
                heldout_count = int(round(count * heldout_fraction))
                if heldout_count < 2 or heldout_count >= count:
                    raise ValueError(
                        "calibration_fraction must reserve at least two held-out "
                        "examples and leave at least one optimizer example per "
                        f"agent/task/class; got class_count={count}, "
                        f"heldout_count={heldout_count}"
                    )
                gate_count = int(round(heldout_count * gate_share))
                if gate_count < 1 or gate_count >= heldout_count:
                    raise ValueError(
                        "gate_calibration_share must leave at least one sample in "
                        "both gate-calibration and audit-validation per "
                        f"agent/task/class; got heldout_count={heldout_count}, "
                        f"gate_count={gate_count}"
                    )
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [seed, seed_offset, agent_id, task_id, int(class_id)]
                    )
                )
                shuffled = class_indices[rng.permutation(count)]
                heldout = shuffled[:heldout_count]
                gate_values.extend(int(value) for value in heldout[:gate_count])
                audit_values.extend(int(value) for value in heldout[gate_count:])
                optimizer_values.extend(
                    int(value) for value in shuffled[heldout_count:]
                )
            optimizer_tasks.append(tuple(sorted(optimizer_values)))
            gate_tasks.append(tuple(sorted(gate_values)))
            audit_tasks.append(tuple(sorted(audit_values)))
        optimizer_agents.append(optimizer_tasks)
        gate_agents.append(gate_tasks)
        audit_agents.append(audit_tasks)
    return (
        tuple(tuple(tasks) for tasks in optimizer_agents),
        tuple(tuple(tasks) for tasks in gate_agents),
        tuple(tuple(tasks) for tasks in audit_agents),
    )


def effective_optimizer_partitions(
    config: SemanticPromptConfig,
    optimizer_partitions: tuple[tuple[tuple[int, ...], ...], ...],
    gate_partitions: tuple[tuple[tuple[int, ...], ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Resolve method-visible optimizer data under the declared access contract."""

    method_uses_gate = bool(
        config.uses_training_utility_gate
        or config.uses_effective_evaluation_calibration
    )
    if (
        config.data_access_policy != "equal_total_labeled_access"
        or method_uses_gate
    ):
        return optimizer_partitions
    if len(optimizer_partitions) != len(gate_partitions):
        raise ValueError("Optimizer and gate partitions must have the same agents")
    output: list[tuple[tuple[int, ...], ...]] = []
    for optimizer_tasks, gate_tasks in zip(optimizer_partitions, gate_partitions):
        if len(optimizer_tasks) != len(gate_tasks):
            raise ValueError("Optimizer and gate partitions must have the same tasks")
        output.append(
            tuple(
                tuple(sorted((*train_indices, *gate_indices)))
                for train_indices, gate_indices in zip(optimizer_tasks, gate_tasks)
            )
        )
    return tuple(output)


@dataclass(frozen=True)
class ImageTaskData:
    train_datasets: tuple[tuple[Any, ...], ...]
    query_datasets: tuple[tuple[Any, ...], ...]
    eval_datasets: tuple[Any, ...]
    task_classes: tuple[tuple[int, ...], ...]
    partition_descriptor: dict[str, Any]
    partition_hash: str
    source_partition_hash: str | None = None
    gate_calibration_datasets: tuple[tuple[Any, ...], ...] | None = None
    audit_validation_datasets: tuple[tuple[Any, ...], ...] | None = None


def build_cifar_task_data(config: SemanticPromptConfig) -> ImageTaskData:
    from torch.utils.data import Subset
    from torchvision import datasets, transforms

    _ensure_staged_cifar_extracted(config)
    normalization = transforms.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    )
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(config.image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalization,
        ]
    )
    deterministic_transform = transforms.Compose(
        [
            transforms.Resize(config.image_size + 32),
            transforms.CenterCrop(config.image_size),
            transforms.ToTensor(),
            normalization,
        ]
    )
    root = str(Path(config.data_root).expanduser())
    dataset_class = {
        "cifar10": datasets.CIFAR10,
        "cifar100": datasets.CIFAR100,
    }.get(config.dataset)
    if dataset_class is None:
        raise ValueError(f"Unsupported torchvision CIFAR dataset: {config.dataset}")
    train_base = dataset_class(
        root=root, train=True, transform=train_transform, download=config.download_data
    )
    query_base = dataset_class(
        root=root,
        train=True,
        transform=deterministic_transform,
        download=False,
    )
    test_base = dataset_class(
        root=root,
        train=False,
        transform=deterministic_transform,
        download=config.download_data,
    )
    base_partitions = partition_train_indices(
        train_base.targets,
        config.num_agents,
        config.num_tasks,
        config.classes_per_task,
        config.seed,
        strategy=config.partition_strategy,
        dirichlet_alpha=config.dirichlet_alpha,
        dirichlet_min_examples_per_class=(
            config.dirichlet_min_examples_per_class
        ),
        complementary_source_agents=config.stress_source_agents,
        complementary_receiver_agents=config.stress_receiver_agents,
        complementary_dominant_fraction=config.complementary_dominant_fraction,
    )
    task_classes = canonical_task_classes(config.num_tasks, config.classes_per_task)
    if config.calibration_split_enabled:
        partitions, gate_partitions, audit_partitions = (
            split_train_gate_audit_indices(
                base_partitions,
                train_base.targets,
                task_classes,
                heldout_fraction=config.calibration_fraction,
                gate_share=config.gate_calibration_share,
                seed=config.seed,
                seed_offset=config.calibration_seed_offset,
            )
        )
        gate_consumption_partitions = tuple(
            tuple(
                class_balanced_round_robin_order(
                    indices,
                    train_base.targets,
                    task_classes[task_id],
                    seed=config.seed,
                    seed_offset=config.calibration_seed_offset,
                    agent_id=agent_id,
                    task_id=task_id,
                    role_offset=17,
                )
                for task_id, indices in enumerate(agent_tasks)
            )
            for agent_id, agent_tasks in enumerate(gate_partitions)
        )
        audit_consumption_partitions = tuple(
            tuple(
                class_balanced_round_robin_order(
                    indices,
                    train_base.targets,
                    task_classes[task_id],
                    seed=config.seed,
                    seed_offset=config.calibration_seed_offset,
                    agent_id=agent_id,
                    task_id=task_id,
                    role_offset=29,
                )
                for task_id, indices in enumerate(agent_tasks)
            )
            for agent_id, agent_tasks in enumerate(audit_partitions)
        )
    else:
        partitions = base_partitions
        gate_partitions = tuple(
            tuple(tuple() for _ in range(config.num_tasks))
            for _ in range(config.num_agents)
        )
        audit_partitions = tuple(
            tuple(tuple() for _ in range(config.num_tasks))
            for _ in range(config.num_agents)
        )
        gate_consumption_partitions = gate_partitions
        audit_consumption_partitions = audit_partitions
    effective_train_partitions = effective_optimizer_partitions(
        config, partitions, gate_partitions
    )
    merge_gate_into_optimizer = (
        effective_train_partitions is not partitions
    )
    train_datasets = tuple(
        tuple(Subset(train_base, list(indices)) for indices in agent_tasks)
        for agent_tasks in effective_train_partitions
    )
    query_datasets = tuple(
        tuple(Subset(query_base, list(indices)) for indices in agent_tasks)
        for agent_tasks in effective_train_partitions
    )
    gate_calibration_datasets = (
        tuple(
            tuple(Subset(query_base, list(indices)) for indices in agent_tasks)
            for agent_tasks in gate_consumption_partitions
        )
        if config.calibration_split_enabled
        else None
    )
    audit_validation_datasets = (
        tuple(
            tuple(Subset(query_base, list(indices)) for indices in agent_tasks)
            for agent_tasks in audit_consumption_partitions
        )
        if config.calibration_split_enabled
        else None
    )
    test_labels = np.asarray(test_base.targets, dtype=np.int64)
    eval_datasets = tuple(
        Subset(test_base, np.flatnonzero(np.isin(test_labels, classes)).tolist())
        for classes in task_classes
    )
    descriptor = {
        "dataset": config.dataset,
        "seed": config.seed,
        "partition_policy": (
            "per_class_disjoint_balanced_agents"
            if config.partition_strategy == "class_balanced"
            else "per_class_disjoint_dirichlet_agents"
            if config.partition_strategy == "dirichlet"
            else "per_task_mirrored_complementary_agent_groups"
        ),
        "partition_strategy": config.partition_strategy,
        "dirichlet_alpha": (
            config.dirichlet_alpha
            if config.partition_strategy == "dirichlet"
            else None
        ),
        "dirichlet_min_examples_per_class": (
            config.dirichlet_min_examples_per_class
            if config.partition_strategy == "dirichlet"
            else None
        ),
        "data_access_policy": config.data_access_policy,
        "gate_merged_into_optimizer": merge_gate_into_optimizer,
        "task_schedule": config.task_schedule,
        "task_stage_round_offset": 0,
        "global_labels": True,
        "canonical_task_classes": [list(values) for values in task_classes],
        "agents": [
            {
                "agent_id": agent_id,
                "task_order": [
                    (agent_id + offset) % config.num_tasks
                    for offset in range(config.num_tasks)
                ],
                "round_offset": 0,
                "tasks": [
                    {
                        "task_id": task_id,
                        "train_count": len(indices),
                        "train_indices_fingerprint": _indices_fingerprint(indices),
                        "effective_optimizer_train_count": len(
                            effective_train_partitions[agent_id][task_id]
                        ),
                        "effective_optimizer_train_indices_fingerprint": (
                            _indices_fingerprint(
                                effective_train_partitions[agent_id][task_id]
                            )
                        ),
                    }
                    for task_id, indices in enumerate(agent_tasks)
                ],
            }
            for agent_id, agent_tasks in enumerate(partitions)
        ],
        "test_task_counts": [len(dataset) for dataset in eval_datasets],
    }
    if config.partition_strategy == "complementary_pair":
        descriptor.update(
            {
                "complementary_source_agents": list(
                    config.stress_source_agents
                ),
                "complementary_receiver_agents": list(
                    config.stress_receiver_agents
                ),
                "complementary_dominant_fraction": (
                    config.complementary_dominant_fraction
                ),
            }
        )
        for agent in descriptor["agents"]:
            agent_id = int(agent["agent_id"])
            for task in agent["tasks"]:
                task_id = int(task["task_id"])
                indices = partitions[agent_id][task_id]
                task["source_train_class_counts"] = {
                    str(class_id): int(
                        sum(
                            np.asarray(train_base.targets)[list(indices)]
                            == class_id
                        )
                    )
                    for class_id in task_classes[task_id]
                }
        class_distributions: dict[int, np.ndarray] = {}
        labels = np.asarray(train_base.targets, dtype=np.int64)
        for agent_id, agent_tasks in enumerate(partitions):
            counts = np.asarray(
                [
                    sum(
                        labels[index] == class_id
                        for task in agent_tasks
                        for index in task
                    )
                    for class_id in range(config.num_classes)
                ],
                dtype=np.float64,
            )
            class_distributions[agent_id] = counts / max(1.0, counts.sum())

        def js_divergence(left: np.ndarray, right: np.ndarray) -> float:
            midpoint = 0.5 * (left + right)

            def kl(values: np.ndarray, reference: np.ndarray) -> float:
                positive = values > 0.0
                return float(
                    np.sum(
                        values[positive]
                        * np.log2(values[positive] / reference[positive])
                    )
                )

            return 0.5 * kl(left, midpoint) + 0.5 * kl(right, midpoint)

        descriptor["complementary_pair_divergence"] = [
            {
                "source_agent_id": source,
                "receiver_agent_id": receiver,
                "jensen_shannon_divergence": js_divergence(
                    class_distributions[source], class_distributions[receiver]
                ),
                "total_variation_distance": float(
                    0.5
                    * np.abs(
                        class_distributions[source]
                        - class_distributions[receiver]
                    ).sum()
                ),
            }
            for source in config.stress_source_agents
            for receiver in config.stress_receiver_agents
        ]
    if config.calibration_split_enabled:
        descriptor.update(
            {
                "calibration_split_enabled": True,
                "calibration_fraction": config.calibration_fraction,
                "gate_calibration_share": config.gate_calibration_share,
                "audit_validation_share": 1.0 - config.gate_calibration_share,
                "calibration_seed_offset": config.calibration_seed_offset,
                "calibration_source": "training_partition_only_three_way_disjoint",
                "data_roles": {
                    "optimizer_train": "parameter_updates_only",
                    "gate_calibration": (
                        "matched_reserved_gate_partition; mode-dependent method "
                        "access is recorded in the run summary"
                    ),
                    "audit_validation": (
                        "post_decision_read_only_cross_method_safety_audit_only"
                    ),
                    "test": "offline_read_only_accuracy_evaluation_only",
                },
                "test_disjoint_by_official_dataset_split": True,
                "heldout_consumption_order": (
                    "deterministic_seeded_class_round_robin"
                ),
            }
        )
        for agent in descriptor["agents"]:
            agent_id = int(agent["agent_id"])
            for task in agent["tasks"]:
                task_id = int(task["task_id"])
                split_descriptor = _three_way_partition_descriptor(
                    train_base.targets,
                    task_classes[task_id],
                    partitions[agent_id][task_id],
                    gate_partitions[agent_id][task_id],
                    audit_partitions[agent_id][task_id],
                    base_partitions[agent_id][task_id],
                )
                gate_order = gate_consumption_partitions[agent_id][task_id]
                audit_order = audit_consumption_partitions[agent_id][task_id]
                split_descriptor.update(
                    _heldout_evaluation_descriptor(
                        gate_order,
                        audit_order,
                        train_base.targets,
                        batch_size=config.batch_size,
                        batch_limit=config.utility_gate_batches,
                    )
                )
                class_checks = all(
                    all(row["pairwise_disjoint"].values())
                    and row["reconstructs_original_class_partition"]
                    for row in split_descriptor["classes"]
                )
                if not (
                    split_descriptor["all_pairwise_disjoint"]
                    and split_descriptor["reconstructs_original_partition"]
                    and class_checks
                ):
                    raise RuntimeError(
                        "Three-way train split failed its disjointness or "
                        "reconstruction invariant"
                    )
                task.update(split_descriptor)
    source_partition_descriptor = {
        "dataset": config.dataset,
        "seed": config.seed,
        "partition_strategy": config.partition_strategy,
        "dirichlet_alpha": (
            config.dirichlet_alpha
            if config.partition_strategy == "dirichlet"
            else None
        ),
        "dirichlet_min_examples_per_class": (
            config.dirichlet_min_examples_per_class
            if config.partition_strategy == "dirichlet"
            else None
        ),
        "agents": [
            [
                _indices_fingerprint(indices)
                for indices in agent_tasks
            ]
            for agent_tasks in base_partitions
        ],
    }
    source_partition_hash = hashlib.sha256(
        json.dumps(
            source_partition_descriptor,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    descriptor["source_partition_hash"] = source_partition_hash
    canonical = json.dumps(descriptor, sort_keys=True, separators=(",", ":"))
    partition_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ImageTaskData(
        train_datasets=train_datasets,
        query_datasets=query_datasets,
        eval_datasets=eval_datasets,
        task_classes=task_classes,
        partition_descriptor=descriptor,
        partition_hash=partition_hash,
        source_partition_hash=source_partition_hash,
        gate_calibration_datasets=gate_calibration_datasets,
        audit_validation_datasets=audit_validation_datasets,
    )


def build_cifar100_task_data(config: SemanticPromptConfig) -> ImageTaskData:
    """Compatibility wrapper retained for existing callers and tests."""

    if config.dataset != "cifar100":
        raise ValueError("build_cifar100_task_data requires dataset=cifar100")
    return build_cifar_task_data(config)
