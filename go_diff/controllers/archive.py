"""A persistent, deduplicated reference set for feature-space novelty guidance."""

from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np
from ase import Atoms


class NoveltyArchive:
    """A monotonically-growing, deduplicated reference set for novelty guidance.

    ``novelty_guidance``'s default reference set is the live buffer, which is
    rebuilt by weighted reservoir sampling every iteration (see
    :meth:`~go_diff.GODiff.update_buffer`) and can lose track of a region it
    already explored once that region's structures age out of the buffer.
    This archive instead keeps every sufficiently-distinct structure GO-Diff
    has ever accepted, in the score model's own feature space, and never
    forgets one -- so repulsion always sees the *complete* set of
    already-found structural families, not just whatever the buffer
    currently happens to hold.

    A structure is added when its nearest-neighbour distance, in the
    **current** model generation's feature space, to every existing archive
    member exceeds ``dedup_sigma``. Because features are only comparable
    within one model generation (they live in the backbone's activation
    space and are meaningless across retrainings -- the same reasoning
    behind :meth:`~go_diff.GODiff.featurise` never caching), the whole
    archive is re-featurised and re-deduplicated from scratch on every
    :meth:`update` call, using whatever score model :meth:`update` is called
    with at that moment.

    Parameters
    ----------
    dedup_sigma : float or None
        Feature-space distance (unit-normalised features lie in ``[0, 2]``)
        below which a candidate counts as a duplicate of an existing member
        and is not added. ``None`` (default) resolves it the same way
        ``NoveltyGuidanceConfig``'s own ``sigma`` does: the
        ``dedup_sigma_quantile`` quantile of the pool's own pairwise
        distances, recomputed on every call -- a fixed number in a feature
        space rebuilt every retraining is a guess.
    dedup_sigma_quantile : float
        Quantile used when ``dedup_sigma`` is ``None``. Default ``0.05``,
        matching ``NoveltyGuidanceConfig``'s own default.
    max_size : int or None
        Optional cap on the archive size. When adding structures would
        exceed it, the most *redundant* members (smallest nearest-neighbour
        distance to the rest of the archive) are dropped first, so the
        archive stays maximally spread out in feature space rather than
        shrinking by recency. ``None`` (default) never prunes.

    Examples
    --------
    ::

        from go_diff.controllers import NoveltyArchive

        GODiff(..., novelty_archive=NoveltyArchive(max_size=256))
    """

    def __init__(
        self,
        dedup_sigma: Optional[float] = None,
        dedup_sigma_quantile: float = 0.05,
        max_size: Optional[int] = None,
    ) -> None:
        if dedup_sigma is not None and dedup_sigma <= 0.0:
            raise ValueError(f"dedup_sigma must be positive, got {dedup_sigma}")
        if not 0.0 < dedup_sigma_quantile < 1.0:
            raise ValueError(
                f"dedup_sigma_quantile must lie in (0, 1), got {dedup_sigma_quantile}"
            )
        if max_size is not None and max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")

        self.dedup_sigma = dedup_sigma
        self.dedup_sigma_quantile = dedup_sigma_quantile
        self.max_size = max_size

        self.structures: List[Atoms] = []

    def update(
        self,
        candidates: List[Atoms],
        featurise: Callable[[List[Atoms]], Optional[np.ndarray]],
    ) -> None:
        """Add sufficiently-distinct structures from *candidates* to the archive.

        Parameters
        ----------
        candidates : list of ase.Atoms
            Newly accepted structures to consider adding. Structures already
            in the archive are always kept regardless of *candidates*.
        featurise : callable
            ``GODiff.featurise``-compatible: ``list[Atoms] -> np.ndarray | None``.
            Called with the archive's current members plus *candidates*
            together, so distances are measured in a single consistent
            feature space.
        """
        if not candidates:
            return

        pool = self.structures + list(candidates)
        features = featurise(pool)

        if features is None:
            # No features available (e.g. an AGeDi build without
            # agedi.diffusion.novelty) -- keep everything rather than
            # silently discarding candidates, the same escape hatch
            # GODiff.draw_weights falls back to.
            self.structures = pool
            return

        n_old = len(self.structures)
        dist = np.linalg.norm(features[:, None, :] - features[None, :, :], axis=-1)
        np.fill_diagonal(dist, np.inf)

        sigma = self.dedup_sigma
        if sigma is None:
            finite = dist[np.isfinite(dist)]
            sigma = (
                float(np.quantile(finite, self.dedup_sigma_quantile))
                if finite.size
                else 1.0
            )

        keep = list(range(n_old))  # existing members are always kept
        for i in range(n_old, len(pool)):
            nearest = dist[i, keep].min() if keep else np.inf
            if nearest >= sigma:
                keep.append(i)

        self.structures = [pool[i] for i in keep]

        if self.max_size is not None and len(self.structures) > self.max_size:
            kept_features = features[keep]
            kd = np.linalg.norm(
                kept_features[:, None, :] - kept_features[None, :, :], axis=-1
            )
            np.fill_diagonal(kd, np.inf)
            nn_dist = kd.min(axis=1)
            # Largest nearest-neighbour distance first = most distinct =
            # kept; smallest = most redundant = dropped first.
            order = np.argsort(-nn_dist)
            self.structures = [
                self.structures[i] for i in order[: self.max_size]
            ]

    def get_reference(self) -> List[Atoms]:
        """Return the current archive as a ``novelty_reference`` list."""
        return self.structures

    def __len__(self) -> int:
        return len(self.structures)
