"""Quality-diversity selection of candidates from an oversampled pool.

Diffusion sampling is cheap next to a DFT-quality calculator, so there is no
reason to evaluate every structure the model proposes.  This module generates
far more candidates than are needed and keeps only the ones worth spending a
calculator call on: low in *predicted* energy, and dissimilar both to what the
run has already found and to the other members of the batch being assembled.

The rule is greedy **local penalization** (`González et al., AISTATS 2016
<https://proceedings.mlr.press/v51/gonzalez16a.html>`_): pick the best
candidate, install a repulsive penalty around it, re-rank, repeat.  Every pick
therefore sees the penalties of all previous picks, which is what stops a batch
from collapsing onto one basin — the batch-diversity problem that plain
top-``k`` ranking cannot solve.  In atomistic global optimisation the same idea
appears as feature-space clustering or farthest-point sampling within an energy
window, as in `GOFEE / AGOX <https://arxiv.org/abs/2204.01451>`_.

The penalty is the same Gaussian kernel that
:mod:`agedi.diffusion.novelty` uses for novelty *guidance*, so selection and
guidance repel in one consistent feature space with one shared meaning of
``sigma``.  Guidance moves samples apart while they are being generated;
selection is the second, cheaper line of defence that discards the duplicates
guidance failed to separate.

This module provides :class:`NoveltySelector`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from go_diff.reporter import default_reporter

from .geometry import _squared_distances, resolve_sigma


class NoveltySelector:
    """Select a low-energy, mutually-dissimilar batch from a candidate pool.

    Each candidate ``i`` is scored by an acquisition expressed entirely in
    energy units,

    .. math::

        a_i = -\\left[\\, \\hat E_i \\;+\\; \\lambda \\, \\Phi_i \\,\\right],
        \\qquad
        \\Phi_i = \\sum_{r \\in \\mathcal{R} \\cup \\mathcal{S}}
                  \\exp\\!\\left(-\\frac{\\lVert f_i - f_r \\rVert^2}
                                       {2\\sigma^2}\\right),

    where :math:`\\hat E_i` is the predicted energy, :math:`f` are unit-norm
    feature vectors, :math:`\\mathcal{R}` is the reference set (the replay
    buffer) and :math:`\\mathcal{S}` is the set of picks made so far in this
    batch.  The candidate maximising :math:`a_i` is appended to
    :math:`\\mathcal{S}`, which updates :math:`\\Phi` for everything else, and
    the process repeats.

    Writing the trade-off in eV — rather than as a dimensionless mix of
    ``-E/T`` and a penalty — is deliberate.  The annealing temperature falls by
    orders of magnitude over a run, so any acquisition of the form
    ``-E/T - λΦ`` would silently hand the whole decision to the energy term as
    the run cools, switching novelty off exactly when re-proposal of known
    minima becomes the dominant failure mode.  In the form above the
    temperature cancels out of the ``argmax`` entirely: :math:`\\lambda` states,
    once and for the whole run, how many eV of excess energy a coincident
    duplicate is worth.

    When no predicted energies are available (no regressor trained), the energy
    term drops out and selection reduces to greedy minimisation of feature-space
    crowding — farthest-point sampling against the buffer.

    Parameters
    ----------
    n_candidates : int
        Number of structures to generate per pool.  Only a handful are ever
        evaluated, so this trades diffusion inference (cheap) against candidate
        quality.  Default: ``1000``.
    candidate_batch_size : int
        Number of structures generated per diffusion forward pass, forwarded to
        :func:`agedi.sample` as ``batch_size``.  Bounded by GPU memory, not by
        *n_candidates*.  Default: ``256``.
    sigma : float or {"median", "knn"}
        Bandwidth of the Gaussian penalty in unit-normalised feature space,
        where distances lie in ``[0, 2]``.  Sets the radius of "too similar":
        a candidate more than a few ``sigma`` from everything known is
        unpenalised.  A float is used verbatim.  ``"median"`` and ``"knn"``
        instead resolve it fresh from the candidate pool on every
        :meth:`select` call — see
        :func:`go_diff.controllers.geometry.resolve_sigma` for what each
        strategy computes.  Should match the ``sigma`` of any
        :class:`~agedi.diffusion.NoveltyGuidanceConfig` in use and of
        :class:`~go_diff.controllers.NoveltyWeighting`, since all three act
        on the same features.  Default: ``0.5``.
    sigma_k : int
        Neighbour rank used to resolve ``sigma`` when it is ``"knn"``.
        Ignored otherwise.  Default: ``5``.
    energy_penalty : float or None
        :math:`\\lambda`, in eV: the energy handicap a candidate accepts for
        sitting exactly on top of one already-known structure.  ``None`` (the
        default) calibrates it per pool to the robust spread of the predicted
        candidate energies, ``(q_{75} - q_{25}) / 1.349`` — the interquartile
        estimate of the standard deviation, which ignores the high-energy tail
        of unphysical samples that a plain ``std`` would be dominated by.  This
        keeps the trade-off meaningful as the pool's energy spread narrows over
        the run.  Pass a float to fix it in absolute eV instead.
    use_predicted_energy : bool
        Whether to use the regressor's predicted energies at all.  ``False``
        selects on novelty alone.  Has no effect when the diffusion model has
        no regressor, in which case novelty-only selection is used regardless.
        Default: ``True``.
    symmetry_weight : float
        Weight, in eV, on a candidate's *internal* disorder -- how spread
        out its own atoms' per-atom features are around their own mean (see
        :meth:`disorder`).  Low spread means many atoms sit in near-identical
        local environments, a proxy for structural symmetry/order; high
        spread means every atom's environment looks different.  Added to
        the cost :meth:`select` minimises, so a **lower** disorder score is
        preferred at higher ``symmetry_weight`` -- unlike ``energy_penalty``
        and crowding, which push *away* from what is already known with no
        notion of structural quality, this is a direct, physically-motivated
        preference for candidates that already look like an ordered
        structure, not just a novel one. ``0.0`` (the default) disables it;
        also a no-op whenever :meth:`select` is not given
        ``candidate_atom_features``, since there is nothing to score.
    pool : str
        Feature pooling mode forwarded to
        :func:`agedi.diffusion.novelty.structure_features`: ``"mean"``
        (default) or ``"sum"``.
    cutoff : float or None
        Neighbour-list cutoff (Å) for featurisation.  ``None`` (default) takes
        the cutoff from the run's ``sample_config``, falling back to ``6.0``,
        so features match the graphs the sampler built.
    feature_batch_size : int
        Structures per featurisation forward pass.  Default: ``64``.
    max_refills : int
        How many additional pools to generate when one is exhausted before the
        ESS target is met.  ``0`` means never refill.  Default: ``2``.

    Examples
    --------
    ::

        from go_diff.controllers import NoveltySelector

        # Generate 1000, evaluate only what the ESS target needs.
        NoveltySelector()

        # A duplicate is worth a fixed 0.5 eV handicap.
        NoveltySelector(n_candidates=2000, energy_penalty=0.5, sigma=0.4)
    """

    def __init__(
        self,
        n_candidates: int = 1000,
        candidate_batch_size: int = 256,
        sigma: float | str = 0.5,
        sigma_k: int = 5,
        energy_penalty: float | None = None,
        use_predicted_energy: bool = True,
        symmetry_weight: float = 0.0,
        pool: str = "mean",
        cutoff: float | None = None,
        feature_batch_size: int = 64,
        max_refills: int = 2,
    ) -> None:
        if n_candidates < 1:
            raise ValueError(f"n_candidates must be >= 1, got {n_candidates}")
        if candidate_batch_size < 1:
            raise ValueError(
                f"candidate_batch_size must be >= 1, got {candidate_batch_size}"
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
        if energy_penalty is not None and energy_penalty < 0.0:
            raise ValueError(
                f"energy_penalty must be >= 0 or None, got {energy_penalty}"
            )
        if symmetry_weight < 0.0:
            raise ValueError(
                f"symmetry_weight must be >= 0, got {symmetry_weight}"
            )
        if pool not in ("mean", "sum"):
            raise ValueError(f"pool must be 'mean' or 'sum', got {pool!r}")
        if max_refills < 0:
            raise ValueError(f"max_refills must be >= 0, got {max_refills}")

        self.n_candidates = n_candidates
        self.candidate_batch_size = candidate_batch_size
        self.sigma = sigma
        self.sigma_k = sigma_k
        self.energy_penalty = energy_penalty
        self.symmetry_weight = symmetry_weight
        self.use_predicted_energy = use_predicted_energy
        self.pool = pool
        self.cutoff = cutoff
        self.feature_batch_size = feature_batch_size
        self.max_refills = max_refills

        # Resolved values from the most recent select() call, for callers
        # (the per-iteration summary, the logger) that want them without
        # recomputing.  None until select() has run once.
        self.last_penalty: float | None = None
        self.last_sigma: float | None = None
        self.last_residual_crowding: float | None = None
        self.last_disorder_mean: float | None = None

        self._reporter = default_reporter()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_reporter(self, reporter) -> None:
        """Attach a :class:`~go_diff.reporter.Reporter` for console output."""
        self._reporter = reporter

    def resolve_penalty(self, candidate_energies: ArrayLike | None) -> float:
        """Return :math:`\\lambda` in eV for a pool of predicted energies.

        Parameters
        ----------
        candidate_energies : array-like of float or None
            Predicted energies of the pool.  ``None`` or fewer than two values
            means no spread can be estimated.

        Returns
        -------
        float
            :attr:`energy_penalty` when it is set.  Otherwise the robust
            spread ``(q75 - q25) / 1.349`` of *candidate_energies*, or ``1.0``
            when that spread is unavailable or degenerate (a pool of identical
            energies), which keeps the penalty a finite, non-zero number rather
            than collapsing selection onto energy or onto novelty alone.
        """
        if self.energy_penalty is not None:
            return float(self.energy_penalty)

        if candidate_energies is None:
            return 1.0

        energies = np.asarray(candidate_energies, dtype=float)
        if energies.size < 2:
            return 1.0

        q25, q75 = np.percentile(energies, [25.0, 75.0])
        spread = float(q75 - q25) / 1.349
        return spread if spread > 0.0 else 1.0

    def resolve_sigma(self, features: np.ndarray) -> float:
        """Resolve :attr:`sigma` to a concrete bandwidth for *features*.

        Parameters
        ----------
        features : np.ndarray
            The pool whose local scale sets the bandwidth when :attr:`sigma`
            is ``"median"`` or ``"knn"`` — typically the candidate pool
            passed to :meth:`select`.

        Returns
        -------
        float
        """
        return resolve_sigma(self.sigma, features, sigma_k=self.sigma_k)

    def crowding(
        self,
        candidate_features: np.ndarray,
        reference_features: np.ndarray | None,
        sigma: float | None = None,
    ) -> np.ndarray:
        """Summed Gaussian kernel from each candidate to a reference set.

        Parameters
        ----------
        candidate_features : np.ndarray
            Array of shape ``(n_candidates, n_features)``.
        reference_features : np.ndarray or None
            Array of shape ``(n_references, n_features)``, or ``None`` / empty
            for no references.
        sigma : float or None
            Bandwidth to use.  ``None`` (default) resolves :attr:`sigma` from
            *candidate_features* via :meth:`resolve_sigma`.  :meth:`select`
            passes an explicit, already-resolved value so the initial and
            incremental crowding terms of one call agree on the same number.

        Returns
        -------
        np.ndarray of float, shape ``(n_candidates,)``
            ``0.0`` everywhere when there are no references.
        """
        n = candidate_features.shape[0]
        if reference_features is None or len(reference_features) == 0:
            return np.zeros(n, dtype=float)

        sigma = self.resolve_sigma(candidate_features) if sigma is None else sigma
        d2 = _squared_distances(candidate_features, reference_features)
        return np.exp(-d2 / (2.0 * sigma**2)).sum(axis=1)

    def disorder(self, candidate_atom_features: list[np.ndarray]) -> np.ndarray:
        """How spread out each candidate's own atoms are from each other,
        in feature space.

        For each candidate, computes the mean squared distance of its
        atoms' per-atom feature vectors from their own centroid --
        :math:`\\frac{1}{N}\\sum_i \\lVert f_i - \\bar f \\rVert^2`. This is
        the same quantity as the mean pairwise squared distance among the
        structure's own atoms (up to a factor of 2), computed the cheap,
        :math:`O(N)` way rather than :math:`O(N^2)`.

        Low disorder means the structure's atoms mostly sit in similar
        local environments -- a proxy for local symmetry/order, since a
        highly symmetric packing puts many atoms in equivalent positions.
        High disorder means every atom's environment looks different.

        Parameters
        ----------
        candidate_atom_features : list of np.ndarray
            One array per candidate, each of shape ``(n_atoms_i,
            n_features)`` -- typically from
            :meth:`~go_diff.go_diff.GODiff.featurise_per_atom`. Structures
            with fewer than 2 atoms score ``0.0`` (nothing to disagree
            with itself).

        Returns
        -------
        np.ndarray of float, shape ``(len(candidate_atom_features),)``
        """
        scores = np.empty(len(candidate_atom_features), dtype=float)
        for i, atoms_f in enumerate(candidate_atom_features):
            if atoms_f.shape[0] < 2:
                scores[i] = 0.0
                continue
            centroid = atoms_f.mean(axis=0, keepdims=True)
            scores[i] = float(np.mean(np.sum((atoms_f - centroid) ** 2, axis=-1)))
        return scores

    def select(
        self,
        candidate_features: np.ndarray,
        k: int,
        reference_features: np.ndarray | None = None,
        candidate_energies: ArrayLike | None = None,
        candidate_atom_features: list[np.ndarray] | None = None,
        verbose: bool = True,
    ) -> list[int]:
        """Greedily pick *k* low-energy, mutually-dissimilar candidates.

        Parameters
        ----------
        candidate_features : np.ndarray
            Unit-norm feature vectors of shape ``(n_candidates, n_features)``.
        k : int
            Number of candidates to select.  Silently clamped to the pool size.
        reference_features : np.ndarray or None
            Features of already-found structures (typically the replay buffer)
            to stay away from.  ``None`` means the picks are only spread out
            against each other.
        candidate_energies : array-like of float or None
            Predicted energies, one per candidate.  ``None`` selects on
            crowding alone.
        candidate_atom_features : list of np.ndarray or None
            One per-atom feature array per candidate (see :meth:`disorder`),
            typically from
            :meth:`~go_diff.go_diff.GODiff.featurise_per_atom`. Only used
            when :attr:`symmetry_weight` is positive; ``None`` (the
            default) leaves the symmetry term off regardless of
            :attr:`symmetry_weight`, since there is nothing to score.
        verbose : bool
            Print a one-line summary of the selection.  Default: ``True``.

        Returns
        -------
        list of int
            Indices into *candidate_features*, in the order picked.  Empty when
            the pool is empty or ``k <= 0``.
        """
        n = int(candidate_features.shape[0])
        k = min(int(k), n)
        if k <= 0:
            return []

        # Every term is an energy in eV, so the two halves of the acquisition
        # are directly comparable and the annealing temperature never enters.
        if candidate_energies is None:
            energies = np.zeros(n, dtype=float)
        else:
            energies = np.asarray(candidate_energies, dtype=float).reshape(n)

        penalty = self.resolve_penalty(
            None if candidate_energies is None else energies
        )
        self.last_penalty = penalty

        # Resolved once so the initial crowding and every incremental update
        # below agree on the same bandwidth, even when sigma is "median" or
        # "knn" and would otherwise be recomputed differently each time.
        sigma = self.resolve_sigma(candidate_features)
        self.last_sigma = sigma

        # Crowding against the buffer is fixed; each pick adds its own term.
        crowding = self.crowding(candidate_features, reference_features, sigma=sigma)

        # A candidate's own internal disorder never changes as picks are
        # made -- unlike crowding, it is not a property of the batch being
        # assembled, so it is computed once and left alone.
        if self.symmetry_weight > 0.0 and candidate_atom_features is not None:
            disorder = self.disorder(candidate_atom_features)
        else:
            disorder = np.zeros(n, dtype=float)
        self.last_disorder_mean = float(np.mean(disorder)) if disorder.any() else None

        chosen: list[int] = []
        available = np.ones(n, dtype=bool)

        for _ in range(k):
            cost = energies + penalty * crowding + self.symmetry_weight * disorder
            cost = np.where(available, cost, np.inf)
            best = int(np.argmin(cost))

            chosen.append(best)
            available[best] = False

            # Local penalization: the pick becomes a reference for the rest of
            # the batch, so the next pick is diverse by construction.
            d2 = _squared_distances(
                candidate_features, candidate_features[best : best + 1]
            )
            crowding = crowding + np.exp(-d2[:, 0] / (2.0 * sigma**2))

        if verbose:
            self._report(chosen, n, energies, crowding, candidate_energies, penalty)

        return chosen

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _report(
        self,
        chosen: list[int],
        n_pool: int,
        energies: np.ndarray,
        crowding: np.ndarray,
        candidate_energies: ArrayLike | None,
        penalty: float,
    ) -> None:
        """Print a one-line summary of what a selection round picked.

        The reported crowding is the *final* value, which includes every pick's
        own self-kernel (``1.0`` each) plus its overlap with the rest of the
        batch, so a perfectly diverse batch of picks reports ``1.0``.
        """
        # Subtract the self-kernel so the number reads as "overlap with
        # everything else", zero for a perfectly spread batch.
        residual = float(np.mean(crowding[chosen])) - 1.0
        self.last_residual_crowding = residual
        if candidate_energies is None:
            self._reporter.event(
                "select",
                f"{len(chosen)}/{n_pool} candidates, no predicted energies, "
                f"residual crowding {residual:.3f}",
            )
            return

        self._reporter.event(
            "select",
            f"{len(chosen)}/{n_pool} candidates, "
            f"E {np.min(energies[chosen]):.3f}..{np.max(energies[chosen]):.3f} eV "
            f"(pool best {np.min(energies):.3f} eV), "
            f"lambda {penalty:.3f} eV, residual crowding {residual:.3f}",
        )
