"""Shared feature-space geometry for novelty selection and weighting.

:class:`~go_diff.controllers.NoveltySelector` and
:class:`~go_diff.controllers.NoveltyWeighting` both score unit-norm structure
features with a Gaussian kernel and both need the same pairwise distances and
the same choice of kernel bandwidth, so that logic lives here once rather
than being duplicated — or drifting apart — between the two.
"""

from __future__ import annotations

import numpy as np


def _squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances between two sets of vectors.

    Parameters
    ----------
    a : np.ndarray
        Array of shape ``(n, d)``.
    b : np.ndarray
        Array of shape ``(m, d)``.

    Returns
    -------
    np.ndarray
        Squared distances of shape ``(n, m)``, clamped to be non-negative
        (the expanded form can go slightly negative for coincident vectors).
    """
    a2 = np.einsum("ij,ij->i", a, a)[:, None]
    b2 = np.einsum("ij,ij->i", b, b)[None, :]
    return np.maximum(a2 + b2 - 2.0 * a @ b.T, 0.0)


def _median_heuristic(features: np.ndarray, percentile: float = 50.0) -> float:
    """The classic kernel bandwidth: a percentile of the pool's own pairwise distances.

    Self-scales as the pool's overall spread changes, but is set by the bulk
    of the ``n(n-1)/2`` pairwise distances — dominated by *inter-basin* gaps
    whenever the pool is spread across more than one basin, since those pairs
    typically outnumber the tight intra-basin ones.

    Parameters
    ----------
    features : np.ndarray
        Shape ``(n, n_features)``.
    percentile : float
        Percentile of the pairwise-distance distribution to use.  Default:
        ``50.0`` (the median).

    Returns
    -------
    float
        A strictly positive bandwidth.  Falls back to ``1.0`` for fewer than
        two points, or a degenerate (all-coincident) pool, rather than
        returning ``0.0`` and collapsing the Gaussian kernel to a step
        function.
    """
    n = features.shape[0]
    if n < 2:
        return 1.0
    d2 = _squared_distances(features, features)
    iu = np.triu_indices(n, k=1)
    sigma = float(np.percentile(np.sqrt(d2[iu]), percentile))
    return sigma if sigma > 0.0 else 1.0


def _knn_bandwidth(features: np.ndarray, k: int = 5) -> float:
    """A local-density-scale bandwidth: the median distance to each point's ``k``-th neighbour.

    Where :func:`_median_heuristic` is set by the bulk pairwise-distance
    distribution, this is set by each point's *immediate* neighbourhood —
    the scale a near-duplicate actually sits at — and is far less swamped by
    distances between basins that have nothing to do with local crowding.

    Parameters
    ----------
    features : np.ndarray
        Shape ``(n, n_features)``.
    k : int
        Neighbour rank.  Clamped to ``n - 1`` when the pool is smaller.
        Default: ``5``.

    Returns
    -------
    float
        A strictly positive bandwidth.  Falls back to ``1.0`` for fewer than
        two points, or a degenerate (all-coincident) pool.
    """
    n = features.shape[0]
    k_eff = min(k, n - 1)
    if k_eff < 1:
        return 1.0
    d2 = _squared_distances(features, features)
    np.fill_diagonal(d2, np.inf)  # exclude each point from being its own neighbour
    kth_d2 = np.partition(d2, k_eff - 1, axis=1)[:, k_eff - 1]
    sigma = float(np.median(np.sqrt(kth_d2)))
    return sigma if sigma > 0.0 else 1.0


def resolve_sigma(sigma: float | str, features: np.ndarray, sigma_k: int = 5) -> float:
    """Resolve a *sigma* setting to a concrete bandwidth for *features*.

    ``sigma`` is either an explicit float, used verbatim, or one of two
    auto-bandwidth strategies, recomputed fresh from *features* every call —
    a bandwidth tuned for one score-model generation, or one candidate pool,
    does not carry over to the next:

    ``"median"``
        :func:`_median_heuristic`: the median pairwise distance across the
        whole pool.  The standard bandwidth heuristic for kernel methods
        (e.g. MMD, kernel two-sample tests).
    ``"knn"``
        :func:`_knn_bandwidth`: the median distance to each point's
        ``sigma_k``-th nearest neighbour.  Targets the local duplicate scale
        directly, rather than the bulk pairwise distribution.

    Parameters
    ----------
    sigma : float or {"median", "knn"}
    features : np.ndarray
        Shape ``(n, n_features)``.
    sigma_k : int
        Neighbour rank for the ``"knn"`` strategy.  Ignored otherwise.
        Default: ``5``.

    Returns
    -------
    float
    """
    if isinstance(sigma, str):
        if sigma == "median":
            return _median_heuristic(features)
        if sigma == "knn":
            return _knn_bandwidth(features, k=sigma_k)
        raise ValueError(f"sigma must be a float, 'median', or 'knn', got {sigma!r}")
    return float(sigma)


def _kernel_density(features: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian kernel density of *features* at each of its own members.

    Shared by :meth:`~go_diff.controllers.NoveltyWeighting.density` and
    :class:`~go_diff.controllers.BufferEvictionSchedule`, which both need
    "how crowded is this pool around each of its own points" and should
    mean the same thing by it.

    Includes each point's own kernel (distance zero), so the returned
    density is always ``>= 1`` and an isolated structure sits at the floor.

    Parameters
    ----------
    features : np.ndarray
        Unit-norm feature vectors of shape ``(n, n_features)``.
    sigma : float
        Bandwidth of the Gaussian kernel, in the same units as pairwise
        distances between *features* — typically resolved via
        :func:`resolve_sigma` first.

    Returns
    -------
    np.ndarray of float, shape ``(n,)``
    """
    d2 = _squared_distances(features, features)
    return np.exp(-d2 / (2.0 * sigma**2)).sum(axis=1)
