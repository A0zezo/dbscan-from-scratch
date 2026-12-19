"""Cluster three shapes, score against the known labels, then sweep eps."""
import time

import numpy as np

from dbscanlite import adjusted_rand_index, dbscan


def two_blobs(seed=0, n=200):
    rng = np.random.default_rng(seed)
    left = rng.normal(size=(n, 2)) * 0.35
    right = rng.normal(size=(n, 2)) * 0.35 + np.array([4.0, 4.0])
    return np.vstack([left, right]), np.array([0] * n + [1] * n)


def rings(seed=1, n=300):
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, n)
    inner = np.column_stack([np.cos(angles), np.sin(angles)]) * 1.0
    outer = np.column_stack([np.cos(angles), np.sin(angles)]) * 3.0
    jitter = rng.normal(scale=0.05, size=(2 * n, 2))
    points = np.vstack([inner, outer]) + jitter
    return points, np.array([0] * n + [1] * n)


def blobs_with_noise(seed=2, n=150):
    rng = np.random.default_rng(seed)
    left = rng.normal(size=(n, 2)) * 0.3 + np.array([-2.0, 0.0])
    right = rng.normal(size=(n, 2)) * 0.3 + np.array([2.0, 0.0])
    noise = rng.uniform(-4, 4, size=(30, 2))
    points = np.vstack([left, right, noise])
    truth = np.array([0] * n + [1] * n + [-1] * len(noise))
    return points, truth


cases = [
    ("two blobs", *two_blobs(), 0.6, 5),
    ("two rings", *rings(), 0.3, 5),
    ("blobs plus uniform noise", *blobs_with_noise(), 0.6, 5),
]

print(f"{'dataset':26} {'points':>7} {'clusters':>9} {'noise':>6} {'ARI':>7} {'ms':>7}")
for name, points, truth, eps, min_samples in cases:
    start = time.perf_counter()
    labels = dbscan(points, eps=eps, min_samples=min_samples)
    elapsed = (time.perf_counter() - start) * 1000
    clusters = len(set(labels) - {-1})
    noise = int((labels == -1).sum())
    ari = adjusted_rand_index(truth[truth >= 0], labels[truth >= 0])
    print(f"{name:26} {len(points):7d} {clusters:9d} {noise:6d} {ari:7.3f} {elapsed:7.1f}")

points, truth = rings()
print()
print("eps sweep on the two rings (min_samples=5):")
print(f"{'eps':>6} {'clusters':>9} {'noise':>7} {'ARI':>7}")
for eps in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2):
    labels = dbscan(points, eps=eps, min_samples=5)
    ari = adjusted_rand_index(truth, labels)
    print(f"{eps:6.2f} {len(set(labels) - {-1}):9d} {int((labels == -1).sum()):7d} {ari:7.3f}")
