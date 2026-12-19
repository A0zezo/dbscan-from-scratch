import numpy as np
import pytest

from dbscanlite import adjusted_rand_index, dbscan


def two_blobs(seed=0, n=60):
    rng = np.random.default_rng(seed)
    left = rng.normal(size=(n, 2)) * 0.3
    right = rng.normal(size=(n, 2)) * 0.3 + np.array([5.0, 5.0])
    return np.vstack([left, right]), np.array([0] * n + [1] * n)


def test_separated_blobs_become_two_clusters():
    points, truth = two_blobs()
    labels = dbscan(points, eps=0.5, min_samples=5)
    assert len(set(labels) - {-1}) == 2
    assert adjusted_rand_index(truth, labels) > 0.99


def test_isolated_point_is_noise():
    points, _ = two_blobs()
    points = np.vstack([points, [[50.0, 50.0]]])
    labels = dbscan(points, eps=0.5, min_samples=5)
    assert labels[-1] == -1


def test_eps_too_small_makes_everything_noise():
    points, _ = two_blobs()
    labels = dbscan(points, eps=0.001, min_samples=5)
    assert (labels == -1).all()


def test_min_samples_one_puts_everything_in_clusters():
    points, _ = two_blobs()
    labels = dbscan(points, eps=0.5, min_samples=1)
    assert (labels == -1).sum() == 0


def test_single_point_and_duplicates():
    assert list(dbscan([[0.0, 0.0]], eps=1.0, min_samples=1)) == [0]
    assert list(dbscan([[1.0, 1.0]] * 4, eps=0.1, min_samples=2)) == [0, 0, 0, 0]


def test_ari_properties():
    truth = [0, 0, 1, 1, 2, 2]
    assert adjusted_rand_index(truth, truth) == pytest.approx(1.0)
    assert adjusted_rand_index(truth, [1, 1, 0, 0, 2, 2]) == pytest.approx(1.0)   # names do not matter
    assert adjusted_rand_index([0] * 6, [0] * 6) == 1.0
    weak = adjusted_rand_index(truth, [0, 1, 0, 1, 0, 1])
    assert weak < 0.2


def test_validation():
    with pytest.raises(ValueError):
        dbscan(np.arange(5), eps=1.0, min_samples=2)
    with pytest.raises(ValueError):
        dbscan(np.empty((0, 2)), eps=1.0, min_samples=2)
    with pytest.raises(ValueError):
        dbscan([[0.0]], eps=0, min_samples=1)
    with pytest.raises(ValueError):
        dbscan([[0.0]], eps=1.0, min_samples=0)
    with pytest.raises(ValueError):
        adjusted_rand_index([0, 1], [0])
