from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import get_distances

@runtime_checkable
class Filter(Protocol):
    """Protocol for structure filter callables.

    A filter is any callable that accepts an :class:`ase.Atoms` object and
    returns ``True`` if the structure should be **kept**.

    Any function or object implementing ``__call__(atoms: Atoms) -> bool``
    satisfies this protocol.

    Examples
    --------
    Use the built-in filter classes::

        from go_diff.controllers import MinEnergyFilter, MaxEnergyFilter
        valid_structure_filters = [MinEnergyFilter(-500.0)]
        buffer_filters = [MaxEnergyFilter(0.0)]

    Or write your own::

        def my_filter(atoms):
            return atoms.get_potential_energy() > -10.0
    """

    def __call__(self, atoms: Atoms) -> bool: ...


class MinEnergyFilter:
    """Keep only structures whose potential energy is strictly above a threshold.

    Parameters
    ----------
    threshold : float
        Structures with ``get_potential_energy() <= threshold`` are removed.
        Pass ``-500.0`` to replicate the former ``GODiff(min_E=-500.0)``
        behaviour and discard clearly unphysical structures.
    """

    def __init__(self, threshold: float = 0.0) -> None:
        self.threshold = threshold

    def __call__(self, atoms: Atoms) -> bool:
        return atoms.get_potential_energy() > self.threshold


class MaxEnergyFilter:
    """Keep only structures whose potential energy is strictly below a threshold.

    Parameters
    ----------
    threshold : float
        Structures with ``get_potential_energy() >= threshold`` are removed.
        The default ``0.0`` reproduces the historical silent ``e < 0.0``
        buffer filter, keeping only negative-energy structures.
    """

    def __init__(self, threshold: float = 0.0) -> None:
        self.threshold = threshold

    def __call__(self, atoms: Atoms) -> bool:
        return atoms.get_potential_energy() < self.threshold


class MinDistFilter:
    """Keep only structures where all pairwise interatomic distances are at
    least *min_dist*.

    Parameters
    ----------
    min_dist : float
        Minimum allowed distance (Å) between any pair of atoms.  Structures
        with any pair closer than this threshold are discarded.
        Default: 1.0.

    Examples
    --------
    Supply as a :attr:`~go_diff.GODiff.valid_structure_filters` entry to
    replace the former hard-coded ``check_min_dist`` call::

        from go_diff.filter import MinDistFilter
        valid_structure_filters = [MinDistFilter(1.0)]
    """

    def __init__(self, min_dist: float = 1.0) -> None:
        self.min_dist = min_dist

    def __call__(self, atoms: Atoms) -> bool:
        positions = atoms.get_positions()
        dists = np.linalg.norm(
            positions[:, np.newaxis] - positions, axis=-1
        )
        np.fill_diagonal(dists, np.inf)
        return float(np.min(dists)) >= self.min_dist


class PeriodicMinDistFilter:
    """Keep only structures whose mobile atoms aren't too close to any other atom.

    Unlike :class:`MinDistFilter`, distances use the minimum-image
    convention, so an overlap across a periodic boundary is caught too.
    Only pairs involving a mobile atom are checked; a fixed template's own
    distances never change.

    Useful twice in a periodic search: as an ``after_sample_filters`` entry
    with an absolute ``min_dist`` (dropping samples too overlapped to evaluate
    sensibly), and as an ``after_potential_filters`` entry with
    ``covalent_ratio`` (dropping collapsed geometries a machine-learned
    potential scores as false minima -- e.g. Pt-Pt pairs at 0.7 Å scored
    tens of eV below the real global minimum).

    Parameters
    ----------
    n_template : int
        Number of leading template atoms, which are only checked against
        mobile atoms, not against each other.
    min_dist : float, optional
        Minimum allowed distance (Å), the same for every element pair.
    covalent_ratio : float, optional
        Minimum allowed distance as a fraction of the pair's summed covalent
        radii (:data:`ase.data.covalent_radii`) -- element-aware, so one
        value works for Pt-Pt and O-O or C-H alike. Exactly one of
        ``min_dist``/``covalent_ratio`` must be given.
    """

    def __init__(self, n_template: int, min_dist: float | None = None, covalent_ratio: float | None = None) -> None:
        if (min_dist is None) == (covalent_ratio is None):
            raise ValueError("give exactly one of min_dist and covalent_ratio")
        self.n_template = n_template
        self.min_dist = min_dist
        self.covalent_ratio = covalent_ratio

    def __call__(self, atoms: Atoms) -> bool:
        n_mobile = len(atoms) - self.n_template
        if n_mobile <= 0:
            return True
        _, dists = get_distances(atoms.positions[self.n_template :], atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
        dists[np.arange(n_mobile), np.arange(self.n_template, len(atoms))] = np.inf
        if self.min_dist is not None:
            return bool(dists.min() >= self.min_dist)
        radii = covalent_radii[atoms.numbers]
        limits = self.covalent_ratio * (radii[self.n_template :, None] + radii[None, :])
        return bool(np.all(dists >= limits))


class ConfinementFilter:
    """Keep only structures whose mobile atoms lie inside ``[z_min, z_max]``.

    A local relaxation on the calculator (see ``GODiff(calculator_relax=...)``)
    moves atoms freely, unlike the diffusion model's confined sampling, so a
    relaxed structure can leave the box the model is trained on -- and then
    fail :func:`agedi.create_dataset`'s confinement check. Use as an
    ``after_potential_filters`` entry.

    Parameters
    ----------
    confinement_z : sequence of two floats
        Absolute ``[z_min, z_max]`` in Å, as passed to
        ``sample_config["confinement"]``.
    n_template : int
        Number of leading template atoms, excluded from the check.
    """

    def __init__(self, confinement_z: Sequence[float], n_template: int) -> None:
        self.z_min, self.z_max = (float(z) for z in confinement_z)
        self.n_template = n_template

    def __call__(self, atoms: Atoms) -> bool:
        z = atoms.positions[self.n_template :, 2]
        return bool(np.all((z >= self.z_min) & (z <= self.z_max)))


class ConnectivityFilter:
    """Keep only structures whose atoms form a single connected component.

    Two atoms are considered bonded when their distance is below
    *bond_cutoff*; the structure passes when every atom is reachable from
    every other atom through a chain of such bonds.

    :class:`MinDistFilter` only screens atoms that are too *close*; it has no
    opinion on atoms that are too *far*.  A diffusion sampler run with a wide
    noise prior can produce structures where one or more atoms never make it
    back to the cluster during the reverse trajectory -- a genuine floating
    atom, physically meaningless, that ``MinDistFilter`` passes through
    unchanged because every pairwise distance is comfortably above its
    threshold.  This filter catches that failure mode instead.

    Parameters
    ----------
    bond_cutoff : float
        Maximum distance (Å) between two atoms for them to count as bonded.
        Should comfortably exceed the system's equilibrium nearest-neighbour
        distance (so real, compact structures are never rejected) while
        being well short of "clearly a separate fragment". Default: 3.5,
        roughly 1.3x the Au-Au nearest-neighbour distance (~2.7 Å); adjust
        for other elements/systems.

    Examples
    --------
    Supply as an ``after_sample_filters`` entry, alongside ``MinDistFilter``::

        from go_diff.filter import ConnectivityFilter, MinDistFilter
        after_sample_filters = [MinDistFilter(1.8), ConnectivityFilter(3.5)]
    """

    def __init__(self, bond_cutoff: float = 3.5) -> None:
        self.bond_cutoff = bond_cutoff

    def __call__(self, atoms: Atoms) -> bool:
        n = len(atoms)
        if n <= 1:
            return True

        positions = atoms.get_positions()
        dists = np.linalg.norm(
            positions[:, np.newaxis] - positions, axis=-1
        )
        adjacency = dists < self.bond_cutoff
        np.fill_diagonal(adjacency, False)

        # Breadth-first traversal from atom 0: the structure is connected iff
        # every atom is reached.
        visited = np.zeros(n, dtype=bool)
        visited[0] = True
        frontier = [0]
        while frontier:
            i = frontier.pop()
            newly_reached = np.flatnonzero(adjacency[i] & ~visited)
            visited[newly_reached] = True
            frontier.extend(newly_reached.tolist())

        return bool(visited.all())


class FiniteFilter:
    """Keep only structures whose energy and forces are all finite.

    A calculator that blows up can return ``nan`` or ``inf``.  Such a
    structure poisons everything downstream of it: the Boltzmann weights in
    :func:`go_diff.utils.boltzmann_weights` become ``nan`` for the *whole*
    batch, the temperature schedule's ``std(E)`` becomes ``nan``, and the
    training loss follows.  This filter drops them at intake.

    Examples
    --------
    ::

        from go_diff.filter import FiniteFilter
        after_potential_filters = [FiniteFilter()]
    """

    def __call__(self, atoms: Atoms) -> bool:
        energy = atoms.get_potential_energy()
        if not np.isfinite(energy):
            return False
        forces = atoms.get_forces(apply_constraint=False)
        return bool(np.all(np.isfinite(forces)))


class EnergyWindowFilter:
    """Keep only structures within *window* eV of the best energy seen so far.

    Unlike :class:`MinEnergyFilter` and :class:`MaxEnergyFilter`, whose
    thresholds are absolute and fixed for the run, this filter's threshold
    tracks the data: a structure is discarded when its energy exceeds
    ``best + window``, where ``best`` is the lowest energy this instance has
    ever been shown.  The window therefore tightens automatically as the
    search finds better minima, without needing to know the energy scale of
    the system in advance.

    The filter is **stateful**.  Reuse one instance across a whole run so
    ``best`` accumulates; a fresh instance starts over with ``best = inf`` and
    discards nothing until it has seen its first structure.

    Parameters
    ----------
    window : float
        Width of the acceptance window in eV.  Structures with
        ``E > best + window`` are discarded.  Default: 50.0.

    Attributes
    ----------
    best : float
        Lowest energy seen so far, or ``inf`` before the first structure.
    n_discarded : int
        Cumulative count of structures this instance has rejected.

    Examples
    --------
    ::

        from go_diff.filter import EnergyWindowFilter
        after_potential_filters = [EnergyWindowFilter(50.0)]

    Notes
    -----
    :class:`~go_diff.GODiff` installs one of these automatically from its
    ``energy_window`` argument and applies it *after* any user-supplied
    ``after_potential_filters``, so that a structure those filters reject —
    a calculator's spuriously deep false minimum, say — cannot become the
    ``best`` that the window is measured against.
    """

    def __init__(self, window: float = 50.0) -> None:
        window = float(window)
        if not window > 0.0:
            raise ValueError(
                f"window must be a positive number of eV, got {window!r}."
            )
        self.window = window
        self.best: float = float("inf")
        self.n_discarded: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, energies) -> float:
        """Fold *energies* into :attr:`best` and return the new value.

        Call this over a whole batch before filtering it, so that a new record
        low found *inside* the batch also tightens the window applied to its
        siblings.  Without it the outcome would depend on the order the batch
        happens to be in.  Non-finite entries are ignored.

        Parameters
        ----------
        energies : array-like of float

        Returns
        -------
        float
            The updated :attr:`best`.
        """
        energies = np.asarray(energies, dtype=float).ravel()
        finite = energies[np.isfinite(energies)]
        if finite.size:
            self.best = min(self.best, float(np.min(finite)))
        return self.best

    def __call__(self, atoms: Atoms) -> bool:
        energy = atoms.get_potential_energy()
        if not np.isfinite(energy):
            self.n_discarded += 1
            return False

        # Update first, so a new record low is never rejected by the window it
        # itself defines.
        self.best = min(self.best, float(energy))

        keep = float(energy) <= self.best + self.window
        if not keep:
            self.n_discarded += 1
        return keep

    def reset(self) -> None:
        """Forget the running minimum and the discard count."""
        self.best = float("inf")
        self.n_discarded = 0

