"""Tests for the shared kernel-bandwidth helpers.

Exercises the pure-numpy bandwidth resolution in
:mod:`go_diff.controllers.geometry`, used identically by
:class:`~go_diff.controllers.NoveltySelector` and
:class:`~go_diff.controllers.NoveltyWeighting`.
"""

from __future__ import annotations

import numpy as np
import pytest

from go_diff.controllers.geometry import (
    _knn_bandwidth,
    _median_heuristic,
    _squared_distances,
    resolve_sigma,
)


def _unit(vectors) -> np.ndarray:
    v = np.asarray(vectors, dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# resolve_sigma dispatch
# ---------------------------------------------------------------------------


def test_a_float_sigma_is_returned_verbatim():
    features = _unit(np.random.default_rng(0).normal(size=(10, 3)))
    assert resolve_sigma(0.37, features) == 0.37


def test_unknown_sigma_string_is_rejected():
    with pytest.raises(ValueError):
        resolve_sigma("nonsense", np.eye(3))


@pytest.mark.parametrize("mode", ["median", "knn"])
def test_auto_modes_dispatch_to_the_matching_helper(mode):
    features = _unit(np.random.default_rng(1).normal(size=(20, 4)))
    expected = (
        _median_heuristic(features) if mode == "median" else _knn_bandwidth(features, k=5)
    )
    assert resolve_sigma(mode, features, sigma_k=5) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Median heuristic
# ---------------------------------------------------------------------------


def test_median_heuristic_matches_the_manual_median():
    features = _unit(np.random.default_rng(2).normal(size=(12, 5)))
    d2 = _squared_distances(features, features)
    n = features.shape[0]
    iu = np.triu_indices(n, k=1)
    expected = np.median(np.sqrt(d2[iu]))

    assert _median_heuristic(features) == pytest.approx(expected)


def test_median_heuristic_falls_back_for_a_single_point():
    assert _median_heuristic(np.array([[1.0, 0.0]])) == 1.0


def test_median_heuristic_falls_back_when_every_pair_coincides():
    features = np.tile([[1.0, 0.0]], (5, 1))
    assert _median_heuristic(features) == 1.0


# ---------------------------------------------------------------------------
# k-NN bandwidth
# ---------------------------------------------------------------------------


def test_knn_bandwidth_matches_the_manual_kth_neighbour_distance():
    features = _unit(np.random.default_rng(3).normal(size=(15, 4)))
    d2 = _squared_distances(features, features)
    np.fill_diagonal(d2, np.inf)
    k = 3
    expected = np.median(np.sqrt(np.sort(d2, axis=1)[:, k - 1]))

    assert _knn_bandwidth(features, k=k) == pytest.approx(expected)


def test_knn_bandwidth_is_clamped_to_the_pool_size():
    """k larger than n-1 falls back to the farthest available neighbour."""
    features = _unit(np.eye(4))
    assert _knn_bandwidth(features, k=10) == _knn_bandwidth(features, k=3)


def test_knn_bandwidth_falls_back_for_a_single_point():
    assert _knn_bandwidth(np.array([[1.0, 0.0]])) == 1.0


def test_knn_bandwidth_targets_local_scale_not_bulk_spread():
    """Several tight, well-separated clusters: knn tracks the tight
    intra-cluster spacing; the median heuristic is dominated by the (more
    numerous) inter-cluster pairs and comes out much larger.
    """
    rng = np.random.default_rng(4)
    centres = np.eye(4)  # four mutually orthogonal cluster centres
    clusters = [_unit(c + 0.01 * rng.normal(size=(5, 4))) for c in centres]
    features = np.concatenate(clusters)

    knn = _knn_bandwidth(features, k=3)
    median = _median_heuristic(features)

    assert knn < 0.1 * median
