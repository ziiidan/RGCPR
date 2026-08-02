from __future__ import annotations

from typing import Sequence

import numpy as np


def continual_metrics(
    accuracy_matrix: Sequence[Sequence[float]] | np.ndarray,
    forward_baseline: Sequence[float] | np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standard metrics from a square continual-learning matrix.

    Let ``R[i, j]`` be task-j accuracy measured after learning task i.

    * AIA is the mean of all finite entries on and below the diagonal.
    * Final average accuracy is the mean of the final row.
    * Forgetting averages ``max(R[j:T-1, j]) - R[T-1, j]`` for old tasks.
    * Backward transfer averages ``R[T-1, j] - R[j, j]`` for old tasks.
    * Forward transfer averages ``R[j-1, j] - baseline[j]`` before task j is
      learned. The baseline defaults to zero.

    NaN entries are ignored. These names denote real accuracy only when an
    image learner supplies the matrix. The synthetic runner prefixes returned
    fields with ``proxy_`` and marks the run ``mechanism_proxy=true``.
    """

    matrix = np.asarray(accuracy_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("accuracy_matrix must be a non-empty square matrix")
    tasks = matrix.shape[0]
    baseline = (
        np.zeros(tasks, dtype=np.float64)
        if forward_baseline is None
        else np.asarray(forward_baseline, dtype=np.float64)
    )
    if baseline.shape != (tasks,):
        raise ValueError("forward_baseline must have one value per task")

    lower = matrix[np.tril_indices(tasks)]
    aia = float(np.nanmean(lower))
    final_average = float(np.nanmean(matrix[-1]))
    forgetting_values: list[float] = []
    backward_values: list[float] = []
    forward_values: list[float] = []
    for task in range(tasks - 1):
        history = matrix[task : tasks - 1, task]
        if np.isfinite(history).any() and np.isfinite(matrix[-1, task]):
            forgetting_values.append(
                float(np.nanmax(history) - matrix[-1, task])
            )
        if np.isfinite(matrix[task, task]) and np.isfinite(matrix[-1, task]):
            backward_values.append(float(matrix[-1, task] - matrix[task, task]))
    for task in range(1, tasks):
        if np.isfinite(matrix[task - 1, task]) and np.isfinite(baseline[task]):
            forward_values.append(float(matrix[task - 1, task] - baseline[task]))

    def average(values: list[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    return {
        "aia": aia,
        "final_average_accuracy": final_average,
        "forgetting": average(forgetting_values),
        "forward_transfer": average(forward_values),
        "backward_transfer": average(backward_values),
    }
