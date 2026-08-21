"""Density-of-states correction to the replay-buffer's Boltzmann weights.

The replay buffer is redrawn every iteration by Boltzmann-weighted
prioritised sampling (:meth:`~go_diff.go_diff.GODiff.update_buffer`): each
structure's chance of a slot is set by its own ``exp(-E/T)``.  That makes a
basin's share of the buffer track how often it happened to be *sampled*, not
how much Boltzmann mass it holds — a basin found three times out of fifty
gets ~0 slots, the model stops training on it, and it is never proposed
again.  Mode loss of this kind is a ratchet: nothing in the loop re-broadens
a proposal once its members have stopped reaching the buffer.

This is most visible on exactly degenerate minima (an isomer manifold, say),
where the Boltzmann target keeps every basin at equal weight at every
temperature and a run still collapses onto one, because the *draw* was never
representative of the target to begin with.

This module provides :class:`NoveltyWeighting`, a correction that divides
each Boltzmann weight by a kernel density estimate of how crowded its own
neighbourhood is, turning a sum over samples back into an estimate of the
integral over each basin.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from go_diff.utils import boltzmann_weights

from .geometry import _squared_distances, resolve_sigma


class NoveltyWeighting:
    """Density-of-states correction to Boltzmann importance weights.

    Each structure's plain Boltzmann weight is divided by the local density
    of structures around it in feature space,

    .. math::

        w_i \\propto \\frac{\\exp(-E_i / T)}{\\rho_i^{\\alpha}},
        \\qquad
        \\rho_i = \\sum_j \\exp\\!\\left(-\\frac{\\lVert f_i - f_j \\rVert^2}
                                                   {2\\sigma^2}\\right),

    where :math:`f` are unit-norm structure features and :math:`\\rho` is a
    Gaussian kernel density estimate over the *same* pool being weighted
    (the sum includes ``i = j``, so :math:`\\rho_i \\geq 1` and an isolated
    structure is left unchanged).  The result is renormalised to sum to
    ``len(energies)``, matching :func:`go_diff.utils.boltzmann_weights`.

    :math:`\\rho_i` counts how many near-duplicates structure ``i`` has, so
    :math:`w_i / \\rho_i` is weight *per unit occupied volume* — the same
    correction a density-of-states estimate applies to a histogram of
    visits.  Equivalently, dividing by :math:`\\rho^{\\alpha}` adds
    :math:`\\alpha T \\log \\rho` to every energy: the buffer is then drawn
    on a free energy :math:`E - TS` instead of on :math:`E` alone, with
    :math:`S = \\log \\rho` playing the part of an entropy that rewards
    occupying more of feature space.  That is why the correction preserves
    *degenerate* basins — they gain equal free-energy credit regardless of
    how often each was sampled — while still shedding genuinely worse ones
    as :math:`T` falls and the energy term comes to dominate.

    ``alpha=0`` reproduces plain Boltzmann weights exactly; ``alpha=1`` is
    the full correction.

    Parameters
    ----------
    alpha : float
        Exponent on the density correction.  ``0`` disables it (plain
        Boltzmann weights); ``1`` is the full density-of-states correction.
        Default: ``1.0``.
    sigma : float or {"median", "knn"}
        Bandwidth of the Gaussian kernel in unit-normalised feature space,
        where distances lie in ``[0, 2]``.  A float is used verbatim.
        ``"median"`` and ``"knn"`` instead resolve it fresh from the pool
        being weighted on every :meth:`weights` call — see
        :func:`go_diff.controllers.geometry.resolve_sigma` for what each
        strategy computes.  Matches the default of
        :attr:`~go_diff.controllers.NoveltySelector.sigma`, since both act
        on the same score-model feature space and should mean the same
        thing by "too similar".  Default: ``0.5``.
    sigma_k : int
        Neighbour rank used to resolve ``sigma`` when it is ``"knn"``.
        Ignored otherwise.  Default: ``5``.

    Examples
    --------
    ::

        from go_diff.controllers import NoveltyWeighting

        # Full density-of-states correction.
        NoveltyWeighting()

        # Half-strength correction, tighter similarity radius.
        NoveltyWeighting(alpha=0.5, sigma=0.3)

        # Bandwidth set fresh each iteration from the local duplicate scale.
        NoveltyWeighting(sigma="knn", sigma_k=5)
    """

    def __init__(
        self, alpha: float = 1.0, sigma: float | str = 0.5, sigma_k: int = 5
    ) -> None:
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if isinstance(sigma, str):
            if sigma not in ("median", "knn"):
                raise ValueError(
                    f"sigma must be a float, 'median', or 'knn', got {sigma!r}"
                )
        elif sigma <= 0.0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        if sigma_k < 1:
            raise ValueError(f"sigma_k must be >= 1, got {sigma_k}")

        self.alpha = alpha
        self.sigma = sigma
        self.sigma_k = sigma_k

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve_sigma(self, features: np.ndarray) -> float:
        """Resolve :attr:`sigma` to a concrete bandwidth for *features*.

        Parameters
        ----------
        features : np.ndarray
            The pool whose local scale sets the bandwidth when :attr:`sigma`
            is ``"median"`` or ``"knn"`` — typically the same pool passed to
            :meth:`weights`.

        Returns
        -------
        float
        """
        return resolve_sigma(self.sigma, features, sigma_k=self.sigma_k)

    def density(self, features: np.ndarray, sigma: float | None = None) -> np.ndarray:
        """Gaussian kernel density of *features* at each of its own members.

        Includes each point's own kernel (distance zero), so the returned
        density is always ``>= 1`` and an isolated structure is left
        untouched by the correction in :meth:`weights`.

        Parameters
        ----------
        features : np.ndarray
            Unit-norm feature vectors of shape ``(n, n_features)``.
        sigma : float or None
            Bandwidth to use.  ``None`` (default) resolves :attr:`sigma` from
            *features* via :meth:`resolve_sigma`.

        Returns
        -------
        np.ndarray of float, shape ``(n,)``
        """
        sigma = self.resolve_sigma(features) if sigma is None else sigma
        d2 = _squared_distances(features, features)
        return np.exp(-d2 / (2.0 * sigma**2)).sum(axis=1)

    def weights(
        self,
        features: np.ndarray,
        energies: ArrayLike,
        temperature: float,
    ) -> np.ndarray:
        """Density-corrected Boltzmann weights, summing to ``len(energies)``.

        Guards the numerics the way :func:`~go_diff.utils.boltzmann_weights`
        does: if the corrected weights are non-finite or sum to zero (an
        underflowed pool, or every candidate collapsed onto one point with
        ``alpha`` large), falls back to the uncorrected Boltzmann weights
        rather than propagating NaNs into the reservoir sampler or the loss.

        Parameters
        ----------
        features : np.ndarray
            Unit-norm feature vectors of shape ``(n, n_features)``, from the
            same pool as *energies*.
        energies : array-like of float
            Scalar potential energies (eV), shape ``(n,)``.
        temperature : float
            Current annealing temperature.

        Returns
        -------
        np.ndarray of float, shape ``(n,)``
        """
        weights = boltzmann_weights(energies, temperature)
        if self.alpha == 0.0:
            return weights

        sigma = self.resolve_sigma(features)
        corrected = weights / self.density(features, sigma=sigma) ** self.alpha
        total = corrected.sum()
        if not np.isfinite(total) or total <= 0.0:
            return weights
        return corrected / total * len(weights)
