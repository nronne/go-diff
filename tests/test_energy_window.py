"""Tests for the intake guards: FiniteFilter and EnergyWindowFilter.

These guard the boundary where evaluated structures enter ``all_data`` — the
list that sets the annealing temperature, that the ESS is measured on, and
that the force-field regressor trains on.  They run before any user-supplied
``after_potential_filters``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.controllers.sample import SampleController
from go_diff.controllers.temperature import TemperatureSchedule
from go_diff.filter import (
    Filter,
    EnergyWindowFilter,
    FiniteFilter,
    MinEnergyFilter,
)
from go_diff.go_diff import GODiff


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_atoms(energy: float, n: int = 3, forces=None):
    """Return an ASE Atoms object with a SinglePointCalculator attached."""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator as SPC
    atoms = Atoms("H" * n, positions=np.random.rand(n, 3) * 5)
    if forces is None:
        forces = np.random.rand(n, 3)
    atoms.calc = SPC(atoms, energy=energy, forces=forces)
    return atoms


def _make_godiff(**kwargs) -> GODiff:
    defaults = dict(
        calculator=MagicMock(),
        diffusion=MagicMock(),
        temperature_schedule=TemperatureSchedule(k=1.0, fast=0.5, slow=0.9),
        sample_controller=SampleController(initial_N=4, max_N=8, target_ess=2),
    )
    defaults.update(kwargs)
    gd = GODiff(**defaults)
    gd.temperature_schedule.temperature = 1.0
    return gd


# ---------------------------------------------------------------------------
# FiniteFilter
# ---------------------------------------------------------------------------

class TestFiniteFilter:
    def test_keeps_a_clean_structure(self):
        assert FiniteFilter()(_make_atoms(-10.0)) is True

    def test_rejects_nan_energy(self):
        assert FiniteFilter()(_make_atoms(float("nan"))) is False

    def test_rejects_inf_energy(self):
        assert FiniteFilter()(_make_atoms(float("inf"))) is False

    def test_rejects_nan_forces(self):
        forces = np.zeros((3, 3))
        forces[1, 2] = float("nan")
        assert FiniteFilter()(_make_atoms(-10.0, forces=forces)) is False

    def test_satisfies_the_filter_protocol(self):
        assert isinstance(FiniteFilter(), Filter)


# ---------------------------------------------------------------------------
# EnergyWindowFilter
# ---------------------------------------------------------------------------

class TestEnergyWindowFilter:
    def test_rejects_a_non_positive_window(self):
        with pytest.raises(ValueError):
            EnergyWindowFilter(0.0)
        with pytest.raises(ValueError):
            EnergyWindowFilter(-1.0)

    def test_first_structure_always_passes(self):
        f = EnergyWindowFilter(50.0)
        assert f(_make_atoms(1234.0)) is True
        assert f.best == 1234.0

    def test_keeps_a_structure_exactly_on_the_window(self):
        f = EnergyWindowFilter(50.0)
        f.update([-100.0])
        assert f(_make_atoms(-50.0)) is True

    def test_discards_a_structure_above_the_window(self):
        f = EnergyWindowFilter(50.0)
        f.update([-100.0])
        assert f(_make_atoms(-49.9)) is False
        assert f.n_discarded == 1

    def test_a_new_record_low_always_passes(self):
        f = EnergyWindowFilter(50.0)
        f.update([-100.0])
        # Far below the current best, so it can never be "too high".
        assert f(_make_atoms(-500.0)) is True
        assert f.best == -500.0

    def test_window_tightens_as_the_best_improves(self):
        f = EnergyWindowFilter(50.0)
        f.update([-100.0])
        assert f(_make_atoms(-60.0)) is True   # inside the -50 threshold
        f.update([-200.0])
        assert f(_make_atoms(-60.0)) is False  # now the threshold is -150

    def test_update_is_batch_wise_so_order_does_not_matter(self):
        """A record low inside a batch tightens the window on its siblings."""
        energies = [-100.0, -200.0, -120.0]
        f = EnergyWindowFilter(50.0)
        f.update(energies)
        kept = [e for e in energies if f(_make_atoms(e))]
        # best is -200, so only energies <= -150 survive, whatever the order.
        assert kept == [-200.0]

        reversed_f = EnergyWindowFilter(50.0)
        reversed_f.update(list(reversed(energies)))
        kept_reversed = [
            e for e in reversed(energies) if reversed_f(_make_atoms(e))
        ]
        assert kept_reversed == [-200.0]

    def test_update_ignores_non_finite_energies(self):
        f = EnergyWindowFilter(50.0)
        f.update([float("nan"), -100.0, float("inf")])
        assert f.best == -100.0

    def test_call_discards_non_finite_energy(self):
        f = EnergyWindowFilter(50.0)
        assert f(_make_atoms(float("nan"))) is False
        assert f.best == float("inf")
        assert f.n_discarded == 1

    def test_reset_clears_state(self):
        f = EnergyWindowFilter(50.0)
        f.update([-100.0])
        f(_make_atoms(0.0))
        f.reset()
        assert f.best == float("inf")
        assert f.n_discarded == 0

    def test_satisfies_the_filter_protocol(self):
        assert isinstance(EnergyWindowFilter(), Filter)


# ---------------------------------------------------------------------------
# Wiring into GODiff
# ---------------------------------------------------------------------------

class TestEnergyWindowWiring:
    def test_default_window_is_50_ev(self):
        gd = _make_godiff()
        assert gd.energy_window_filter is not None
        assert gd.energy_window_filter.window == 50.0

    def test_guard_discards_structures_above_the_window(self):
        gd = _make_godiff(energy_window=50.0)
        data = [
            _make_atoms(-100.0),
            _make_atoms(-95.0),
            _make_atoms(-60.0),
            _make_atoms(0.0),
        ]
        kept = gd._apply_after_potential_filters(data)
        assert [a.get_potential_energy() for a in kept] == [-100.0, -95.0, -60.0]
        assert gd._n_guard_discarded == 1

    def test_guard_drops_non_finite_energies(self):
        gd = _make_godiff(energy_window=50.0)
        data = [_make_atoms(-10.0), _make_atoms(float("nan"))]
        kept = gd._apply_after_potential_filters(data)
        assert len(kept) == 1
        assert gd._n_guard_discarded == 1

    def test_none_disables_the_guard(self):
        gd = _make_godiff(energy_window=None)
        assert gd.energy_window_filter is None
        data = [_make_atoms(-600.0), _make_atoms(-1.0)]
        assert len(gd._apply_after_potential_filters(data)) == 2

    def test_best_persists_across_calls(self):
        gd = _make_godiff(energy_window=50.0)
        gd._apply_after_potential_filters([_make_atoms(-100.0)])
        # A later batch is judged against the earlier best, not its own.
        kept = gd._apply_after_potential_filters([_make_atoms(-10.0)])
        assert kept == []

    def test_guard_runs_even_with_user_filters_present(self):
        gd = _make_godiff(
            energy_window=50.0,
            after_potential_filters=[MinEnergyFilter(-1000.0)],
        )
        data = [_make_atoms(-100.0), _make_atoms(0.0)]
        kept = gd._apply_after_potential_filters(data)
        assert [a.get_potential_energy() for a in kept] == [-100.0]

    def test_a_rejected_structure_does_not_move_the_window(self):
        """The window measures against the best *kept* energy."""
        gd = _make_godiff(
            energy_window=50.0,
            after_potential_filters=[lambda atoms: False],
        )
        gd._apply_after_potential_filters([_make_atoms(-300.0)])
        assert gd.energy_window_filter.best == float("inf")

    def test_a_false_minimum_cannot_poison_the_window(self):
        """A spuriously deep energy rejected by MinEnergyFilter must not become
        the reference point, or every real structure is discarded from then on.

        This is the scripts' configuration: MinEnergyFilter guards against
        false minima in the MACE potential.
        """
        gd = _make_godiff(
            energy_window=50.0,
            after_potential_filters=[MinEnergyFilter(-500.0)],
        )

        batch = [
            _make_atoms(-400.0),
            _make_atoms(-402.0),
            _make_atoms(-1e5),      # the false minimum
            _make_atoms(-399.0),
        ]
        kept = gd._apply_after_potential_filters(batch)
        assert [a.get_potential_energy() for a in kept] == [-400.0, -402.0, -399.0]
        assert gd.energy_window_filter.best == -402.0

        # A later batch of perfectly good structures still survives.
        kept = gd._apply_after_potential_filters(
            [_make_atoms(-401.0), _make_atoms(-405.0)]
        )
        assert [a.get_potential_energy() for a in kept] == [-401.0, -405.0]

    def test_best_matches_the_minimum_of_everything_kept(self):
        gd = _make_godiff(
            energy_window=50.0,
            after_potential_filters=[MinEnergyFilter(-500.0)],
        )
        for energies in ([-400.0, -1e5], [-410.0, -600.0], [-405.0]):
            kept = gd._apply_after_potential_filters(
                [_make_atoms(e) for e in energies]
            )
            gd.all_data.extend(kept)

        assert gd.energy_window_filter.best == min(
            a.get_potential_energy() for a in gd.all_data
        )

    def test_user_rejects_are_not_counted_as_guard_discards(self):
        gd = _make_godiff(
            energy_window=50.0,
            after_potential_filters=[MinEnergyFilter(-500.0)],
        )
        gd._apply_after_potential_filters([_make_atoms(-400.0), _make_atoms(-1e5)])
        assert gd._n_guard_discarded == 0

    def test_counter_resets_per_call_via_sample_stage(self):
        gd = _make_godiff(energy_window=50.0)
        gd._apply_after_potential_filters([_make_atoms(-100.0), _make_atoms(0.0)])
        assert gd._n_guard_discarded == 1
        gd._n_guard_discarded = 0  # what sample_stage does at its start
        gd._apply_after_potential_filters([_make_atoms(-90.0)])
        assert gd._n_guard_discarded == 0

    def test_empty_input_is_handled(self):
        gd = _make_godiff(energy_window=50.0)
        assert gd._apply_after_potential_filters([]) == []
