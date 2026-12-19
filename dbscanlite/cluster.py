"""DBSCAN written out by hand, plus the adjusted Rand index to score it.

Density-based clustering: a point is core when at least min_samples points (itself included) lie
within eps; core points grow clusters through their neighbours, and points in a neighbourhood but not
core themselves are borders. Everything left is noise, labelled -1.

Distances are computed against the whole array, so this is O(n^2) memory and time. That is fine for
the sizes here and is stated plainly instead of hidden.
"""
from __future__ import annotations

from collections import deque
from math import comb

import numpy as np


def _neighbours(points: np.ndarray, index: int, eps: float) -> np.ndarray:
    distances = np.linalg.norm(points - points[index], axis=1)
    return np.flatnonzero(distances <= eps)


def dbscan(points, eps: float, min_samples: int) -> np.ndarray:
    """Cluster rows of `points`. Returns one label per row, with -1 for noise."""
    data = np.asarray(points, dtype=float)
    if data.ndim != 2:
        raise ValueError("points must be a two-dimensional array")
    if len(data) == 0:
        raise ValueError("points must contain at least one row")
    if eps <= 0:
        raise ValueError("eps must be positive")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")

    count = len(data)
    labels = np.full(count, -1, dtype=int)
    visited = np.zeros(count, dtype=bool)
    assigned = np.zeros(count, dtype=bool)
    cluster = 0

    for start in range(count):
        if visited[start]:
            continue
        visited[start] = True
        neighbours = _neighbours(data, start, eps)
        if len(neighbours) < min_samples:
            continue                      # not core, stays noise unless a later cluster reaches it
        assigned[start] = True
        labels[start] = cluster
        queue = deque(int(index) for index in neighbours)
        while queue:
            current = queue.popleft()
            if not assigned[current]:
                assigned[current] = True
                labels[current] = cluster
            if visited[current]:
                continue
            visited[current] = True
            further = _neighbours(data, current, eps)
            if len(further) >= min_samples:
                for index in further:
                    if not assigned[index]:
                        queue.append(int(index))
        cluster += 1

    return labels


def adjusted_rand_index(labels_true, labels_pred) -> float:
    """Agreement between two labelings, corrected for chance. 1.0 is identical, 0.0 is random."""
    truth = np.asarray(labels_true)
    predicted = np.asarray(labels_pred)
    if truth.shape != predicted.shape:
        raise ValueError("labelings must have the same shape")
    if len(truth) < 2:
        raise ValueError("need at least two points")
    n = len(truth)
    _, true_index = np.unique(truth, return_inverse=True)
    _, pred_index = np.unique(predicted, return_inverse=True)
    contingency = np.zeros((true_index.max() + 1, pred_index.max() + 1), dtype=int)
    for a, b in zip(true_index, pred_index):
        contingency[a, b] += 1

    index = sum(comb(int(value), 2) for value in contingency.ravel())
    sum_true = sum(comb(int(value), 2) for value in contingency.sum(axis=1))
    sum_pred = sum(comb(int(value), 2) for value in contingency.sum(axis=0))
    total_pairs = comb(n, 2)
    expected = sum_true * sum_pred / total_pairs if total_pairs else 0.0
    maximum = 0.5 * (sum_true + sum_pred)
    if maximum == expected:
        return 1.0
    return (index - expected) / (maximum - expected)
