"""Tests for PeriodicMinDistFilter and ConfinementFilter."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from go_diff import ConfinementFilter, MinDistFilter, PeriodicMinDistFilter


def _slab_with_adatom(adatom_xy, adatom_z=12.0):
    """Two fixed 'template' atoms plus one mobile adatom in a 5 Å periodic cell."""
    return Atoms(
        "Pt3",
        positions=[(0.0, 0.0, 10.0), (2.5, 2.5, 10.0), (*adatom_xy, adatom_z)],
        cell=[5.0, 5.0, 20.0],
        pbc=[True, True, False],
    )


def test_requires_exactly_one_criterion():
    with pytest.raises(ValueError):
        PeriodicMinDistFilter(n_template=0)
    with pytest.raises(ValueError):
        PeriodicMinDistFilter(n_template=0, min_dist=1.0, covalent_ratio=0.5)


def test_catches_overlap_across_the_periodic_boundary():
    # Adatom at x=4.9 sits 0.1 Å from the template atom at x=0 through the
    # boundary; the plain MinDistFilter sees 4.9 Å and passes it.
    atoms = _slab_with_adatom((4.9, 0.0), adatom_z=10.0)
    assert MinDistFilter(1.0)(atoms)
    assert not PeriodicMinDistFilter(n_template=2, min_dist=1.0)(atoms)


def test_passes_well_separated_structure():
    atoms = _slab_with_adatom((1.25, 1.25))
    assert PeriodicMinDistFilter(n_template=2, min_dist=1.0)(atoms)
    assert PeriodicMinDistFilter(n_template=2, covalent_ratio=0.5)(atoms)


def test_template_pairs_are_not_checked():
    # Template atoms overlapping each other must not reject the structure.
    atoms = Atoms(
        "Pt3",
        positions=[(0.0, 0.0, 10.0), (0.1, 0.0, 10.0), (2.5, 2.5, 13.0)],
        cell=[5.0, 5.0, 20.0],
        pbc=True,
    )
    assert PeriodicMinDistFilter(n_template=2, min_dist=1.0)(atoms)


def test_covalent_ratio_is_element_aware():
    # 1.2 Å is a normal C-H bond but a collapsed Pt-Pt pair.
    ch = Atoms("CH", positions=[(0, 0, 0), (1.2, 0, 0)], cell=[10, 10, 10], pbc=True)
    ptpt = Atoms("Pt2", positions=[(0, 0, 0), (1.2, 0, 0)], cell=[10, 10, 10], pbc=True)
    f = PeriodicMinDistFilter(n_template=0, covalent_ratio=0.6)
    assert f(ch)
    assert not f(ptpt)


def test_no_mobile_atoms_passes():
    atoms = _slab_with_adatom((1.0, 1.0))
    assert PeriodicMinDistFilter(n_template=3, min_dist=10.0)(atoms)


@pytest.mark.parametrize("z, keep", [(12.0, True), (9.0, False), (16.0, False)])
def test_confinement_filter(z, keep):
    atoms = _slab_with_adatom((1.0, 1.0), adatom_z=z)
    # Template atoms at z=10 are below z_min but excluded from the check.
    assert ConfinementFilter((11.0, 15.0), n_template=2)(atoms) is keep


def test_confinement_filter_bounds_are_inclusive():
    atoms = _slab_with_adatom((1.0, 1.0), adatom_z=15.0)
    assert ConfinementFilter(np.array([11.0, 15.0]), n_template=2)(atoms)
