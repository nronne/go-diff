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

from go_diff.reporter import default_reporter
from go_diff.utils import boltzmann_weights

from .geometry import _kernel_density, resolve_sigma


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
        return _kernel_density(features, sigma)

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


class BufferWeightingSchedule:
    """Escalate :class:`NoveltyWeighting`'s density correction while the
    search is stuck; relax it back to baseline the moment it isn't.

    :attr:`NoveltyWeighting.alpha` is normally a fixed value for the whole
    run, set once and never revisited.  A fixed ``alpha`` is a compromise:
    strong enough to matter, it is on for every iteration, even the ones
    where the search is still finding genuinely better structures and the
    buffer does not need any help retaining what is rare -- but too weak to
    matter while the search is actually stuck.  This schedule instead tracks
    ``best_so_far`` the same way :class:`~go_diff.controllers.temperature.
    TemperatureSchedule`'s reheat and :class:`~go_diff.controllers.novelty.
    NoveltyGuidanceSchedule` do: while the run keeps improving, ``alpha``
    sits at :attr:`base_alpha`. After ``patience`` consecutive calls with no
    improvement, it escalates by :attr:`step` every further :attr:`patience`
    calls, capped at :attr:`max_alpha`. The instant a new best is found, it
    drops back to :attr:`base_alpha` and the counter resets.

    The intent is a different lever from :class:`NoveltyGuidanceSchedule`.
    That schedule pushes *new* samples away from what is already known,
    which only helps if the generator can propose something better in the
    first place. This one instead protects whatever rare, under-sampled
    structures are *already in the pool* from being trained away simply for
    being rare -- widening the buffer's and the loss's tolerance for
    degenerate or seldom-drawn basins precisely while nothing new is being
    found, rather than for the whole run regardless of whether that
    protection is needed yet.

    Call :meth:`get_alpha` once per outer iteration (not once per
    :meth:`~go_diff.go_diff.GODiff.sample` call, unlike
    :class:`NoveltyGuidanceSchedule`'s ``target_displacement``): ``alpha``
    is read once per iteration, by :meth:`~go_diff.go_diff.GODiff.
    draw_weights` (buffer draw) and, when ``novelty_in_loss=True``, by
    :meth:`~go_diff.go_diff.GODiff.get_properties` (training loss) --
    both should see the same value for a given iteration.

    Parameters
    ----------
    base_alpha : float
        ``alpha`` while the search keeps improving, and the floor the
        schedule relaxes back to on a new best. Typically the same value
        :class:`NoveltyWeighting` was itself configured with. Default:
        ``1.0``.
    patience : int
        Consecutive stagnant iterations before escalating, and again
        between each further escalation while still stuck. Default: ``6``,
        matching :class:`~go_diff.controllers.novelty.
        NoveltyGuidanceSchedule`'s own default.
    step : float
        Amount ``alpha`` grows by at each escalation. Default: ``1.0`` --
        :class:`NoveltyWeighting`'s own docstring frames ``alpha=1`` as
        "the full correction" relative to ``alpha=0`` (plain Boltzmann), so
        a step of that size moves by one full correction-strength unit per
        escalation.
    max_alpha : float
        Cap on ``alpha``. Default: ``4.0``.

    Examples
    --------
    ::

        from go_diff.controllers import BufferWeightingSchedule, NoveltyWeighting

        GODiff(
            ...,
            buffer_weighting=NoveltyWeighting(alpha=1.0, sigma="median"),
            buffer_weighting_schedule=BufferWeightingSchedule(
                base_alpha=1.0, patience=6, step=1.0, max_alpha=4.0
            ),
            novelty_in_loss=True,
        )
    """

    def __init__(
        self,
        base_alpha: float = 1.0,
        patience: int = 6,
        step: float = 1.0,
        max_alpha: float = 4.0,
    ) -> None:
        if base_alpha < 0.0:
            raise ValueError(f"base_alpha must be >= 0, got {base_alpha}")
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if step <= 0.0:
            raise ValueError(f"step must be > 0, got {step}")
        if max_alpha < base_alpha:
            raise ValueError(
                f"max_alpha must be >= base_alpha, got max_alpha={max_alpha} "
                f"with base_alpha={base_alpha}"
            )
        self.base_alpha = base_alpha
        self.patience = patience
        self.step = step
        self.max_alpha = max_alpha

        self.alpha: float = base_alpha
        self._best_so_far: float | None = None
        self._stagnant_iterations: int = 0
        self._reporter = default_reporter()

    def set_reporter(self, reporter) -> None:
        """Attach a :class:`~go_diff.reporter.Reporter` for console output."""
        self._reporter = reporter

    @property
    def stagnant_iterations(self) -> int:
        """Consecutive calls with no improvement in ``best_so_far``."""
        return self._stagnant_iterations

    def get_alpha(self, best_so_far: float | None) -> float:
        """Return the ``alpha`` to use for this iteration's buffer draw and
        (when ``novelty_in_loss=True``) training loss, updating the
        stagnation counter first.

        Parameters
        ----------
        best_so_far : float or None
            The lowest energy found across the whole run through the
            iteration just completed. ``None`` (no data yet) leaves
            ``alpha`` unchanged without affecting the stagnation counter.

        Returns
        -------
        float
            ``alpha`` to assign to :attr:`NoveltyWeighting.alpha` for this
            iteration, in ``[base_alpha, max_alpha]``.
        """
        if best_so_far is None:
            return self.alpha

        if self._best_so_far is None or best_so_far < self._best_so_far - 1e-9:
            self._best_so_far = best_so_far
            self._stagnant_iterations = 0
            self.alpha = self.base_alpha
        else:
            self._stagnant_iterations += 1
            if self._stagnant_iterations >= self.patience:
                new_value = min(self.alpha + self.step, self.max_alpha)
                self._reporter.event(
                    "weighting",
                    f"stagnant {self._stagnant_iterations} iterations "
                    f"(patience={self.patience}): alpha {self.alpha} -> {new_value}",
                )
                self.alpha = new_value
                self._stagnant_iterations = 0

        return self.alpha


class BufferEvictionSchedule:
    """Evict the most over-represented structures from buffer eligibility
    while the search is stuck; relax back to no eviction the moment it isn't.

    :class:`BufferWeightingSchedule` and this class are deliberately
    complementary, not alternatives. Both escalate on the same kind of
    stagnation signal, but act on opposite ends of the same crowding
    measurement:

    * :class:`BufferWeightingSchedule` *softly protects* rare,
      under-sampled structures already in the buffer, by dividing their
      draw/loss weight less harshly.
    * :class:`BufferEvictionSchedule` *hard-excludes* the most crowded,
      "already discovered" structures from buffer eligibility outright,
      via :meth:`filter`, called from
      :meth:`~go_diff.go_diff.GODiff.update_buffer` before
      :meth:`~go_diff.go_diff.GODiff.draw_weights` ever sees them.

    Crowding is measured the same way :class:`NoveltyWeighting` measures
    it -- a Gaussian kernel density per structure in unit-normalised
    feature space (:func:`~go_diff.controllers.geometry._kernel_density`,
    the same function :meth:`NoveltyWeighting.density` delegates to, so
    "crowded" means the same thing to both mechanisms). This schedule owns
    its own bandwidth resolution rather than requiring
    :attr:`~go_diff.go_diff.GODiff.buffer_weighting` to be configured, so
    the two remain independently usable.

    Eviction only ever narrows the pool :meth:`~go_diff.go_diff.GODiff.
    update_buffer` draws *from* for the current iteration -- it never
    touches :attr:`~go_diff.go_diff.GODiff.all_data` (the completed,
    expensive calculator calls), so an evicted family is free to return
    once the schedule relaxes on a new best, or once its own density drops
    as other structures accumulate around it.

    Parameters
    ----------
    patience : int
        Consecutive stagnant iterations before eviction turns on, and
        again between each further escalation while still stuck. Default:
        ``6``, matching :class:`NoveltyGuidanceSchedule` /
        :class:`BufferWeightingSchedule`.
    step : float
        Amount ``eviction_quantile`` grows by at each escalation, as a
        fraction of the pool (``0.1`` = 10 percentage points). Default:
        ``0.1``.
    max_eviction_quantile : float
        Cap on ``eviction_quantile``, strictly less than ``1.0`` -- eviction
        must never be allowed to consume the whole pool. Default: ``0.35``.
    sigma : float or {"median", "knn"}
        Kernel bandwidth, same convention as
        :attr:`NoveltyWeighting.sigma`. Default: ``"median"``.
    sigma_k : int
        Neighbour rank for the ``"knn"`` bandwidth strategy. Default: ``5``.

    Examples
    --------
    ::

        from go_diff.controllers import BufferEvictionSchedule

        GODiff(
            ...,
            buffer_eviction_schedule=BufferEvictionSchedule(
                patience=6, step=0.1, max_eviction_quantile=0.35
            ),
        )
    """

    def __init__(
        self,
        patience: int = 6,
        step: float = 0.1,
        max_eviction_quantile: float = 0.35,
        sigma: float | str = "median",
        sigma_k: int = 5,
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if step <= 0.0:
            raise ValueError(f"step must be > 0, got {step}")
        if not 0.0 < max_eviction_quantile < 1.0:
            raise ValueError(
                f"max_eviction_quantile must be in (0, 1), got {max_eviction_quantile}"
            )
        if isinstance(sigma, str):
            if sigma not in ("median", "knn"):
                raise ValueError(
                    f"sigma must be a float, 'median', or 'knn', got {sigma!r}"
                )
        elif sigma <= 0.0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        if sigma_k < 1:
            raise ValueError(f"sigma_k must be >= 1, got {sigma_k}")

        self.patience = patience
        self.step = step
        self.max_eviction_quantile = max_eviction_quantile
        self.sigma = sigma
        self.sigma_k = sigma_k

        self.eviction_quantile: float = 0.0
        self._best_so_far: float | None = None
        self._stagnant_iterations: int = 0
        self._reporter = default_reporter()

    def set_reporter(self, reporter) -> None:
        """Attach a :class:`~go_diff.reporter.Reporter` for console output."""
        self._reporter = reporter

    @property
    def stagnant_iterations(self) -> int:
        """Consecutive calls with no improvement in ``best_so_far``."""
        return self._stagnant_iterations

    def get_eviction_quantile(self, best_so_far: float | None) -> float:
        """Update the stagnation counter and return the eviction quantile
        to use for this iteration's :meth:`filter` call.

        Parameters
        ----------
        best_so_far : float or None
            The lowest energy found across the whole run through the
            iteration just completed. ``None`` (no data yet) leaves
            ``eviction_quantile`` unchanged without affecting the
            stagnation counter.

        Returns
        -------
        float
            ``eviction_quantile`` to use, in ``[0, max_eviction_quantile]``.
        """
        if best_so_far is None:
            return self.eviction_quantile

        if self._best_so_far is None or best_so_far < self._best_so_far - 1e-9:
            self._best_so_far = best_so_far
            self._stagnant_iterations = 0
            self.eviction_quantile = 0.0
        else:
            self._stagnant_iterations += 1
            if self._stagnant_iterations >= self.patience:
                new_value = min(
                    self.eviction_quantile + self.step, self.max_eviction_quantile
                )
                self._reporter.event(
                    "eviction",
                    f"stagnant {self._stagnant_iterations} iterations "
                    f"(patience={self.patience}): eviction_quantile "
                    f"{self.eviction_quantile} -> {new_value}",
                )
                self.eviction_quantile = new_value
                self._stagnant_iterations = 0

        return self.eviction_quantile

    def filter(self, structures: list, featurise) -> list:
        """Drop the most crowded ``eviction_quantile`` fraction of
        *structures* by feature-space density.

        Parameters
        ----------
        structures : list of ase.Atoms
            Candidate pool to filter -- typically
            :meth:`~go_diff.go_diff.GODiff.update_buffer`'s ``valid_data``.
        featurise : callable
            ``featurise(structures) -> np.ndarray``, e.g.
            :meth:`~go_diff.go_diff.GODiff.featurise`. Recomputed fresh
            every call, never cached, since features are only meaningful
            for the current score model generation.

        Returns
        -------
        list of ase.Atoms
            *structures* unchanged if ``eviction_quantile == 0`` or there
            are too few structures to meaningfully rank (``< 2``);
            otherwise the least-crowded ``1 - eviction_quantile`` fraction,
            in their original order.
        """
        if self.eviction_quantile <= 0.0 or len(structures) < 2:
            return structures

        features = featurise(structures)
        sigma = resolve_sigma(self.sigma, features, sigma_k=self.sigma_k)
        density = _kernel_density(features, sigma)

        n_keep = max(1, round(len(structures) * (1.0 - self.eviction_quantile)))
        # argsort ascending by density, keep the least-crowded n_keep, then
        # restore original order rather than leaving them density-sorted.
        keep_idx = np.sort(np.argsort(density)[:n_keep])
        return [structures[i] for i in keep_idx]
