"""Tests for GODiff's calculator_relax, weighted_loss and relax_first_iteration options."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT

from go_diff.controllers.sample import SampleController
from go_diff.controllers.temperature import TemperatureSchedule
from go_diff.go_diff import GODiff


def _make_godiff(**kwargs) -> GODiff:
    defaults = dict(
        calculator=EMT(),
        diffusion=MagicMock(),
        temperature_schedule=TemperatureSchedule(k=1.0, fast=0.5, slow=0.9),
        sample_controller=SampleController(initial_N=4, max_N=8, target_ess=2),
    )
    defaults.update(kwargs)
    return GODiff(**defaults)


def _pt3(spread: float = 2.2) -> Atoms:
    return Atoms(
        "Pt3",
        positions=[(0, 0, 0), (spread, 0, 0), (0, spread, 0)],
        cell=[15, 15, 15],
    )


class _NaNCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": np.nan, "forces": np.full((len(atoms), 3), np.nan)}


# ---------------------------------------------------------------------------
# calculator_relax
# ---------------------------------------------------------------------------


def test_calculator_relax_off_by_default_single_points():
    gd = _make_godiff()
    atoms = _pt3()
    before = atoms.positions.copy()
    out = gd.evaluate([atoms], iteration=0)
    assert gd.calculator_relax is None
    assert np.allclose(out[0].positions, before)
    assert "n_calc_calls" not in out[0].info


def test_calculator_relax_relaxes_and_counts_calls():
    gd = _make_godiff(calculator_relax={"fmax": 0.05, "steps": 200})
    atoms = _pt3()
    e_single = _pt3()
    e_single.calc = EMT()
    e_unrelaxed = e_single.get_potential_energy()

    out = gd.evaluate([atoms], iteration=3)

    assert len(out) == 1
    relaxed = out[0]
    assert relaxed.get_potential_energy() < e_unrelaxed
    assert np.abs(relaxed.get_forces()).max() < 0.05 + 1e-9
    assert relaxed.info["E_unrelaxed"] == pytest.approx(e_unrelaxed)
    assert relaxed.info["relax_converged"] is True
    assert relaxed.info["n_calc_calls"] > 1
    assert relaxed.info["n_calc_calls_cumulative"] == gd.n_calc_calls
    assert relaxed.calc.name == "Iteration3"


def test_calculator_relax_cumulative_count_spans_calls():
    gd = _make_godiff(calculator_relax={})
    first = gd.evaluate([_pt3()])[0]
    second = gd.evaluate([_pt3(2.4)])[0]
    assert second.info["n_calc_calls_cumulative"] == (
        first.info["n_calc_calls"] + second.info["n_calc_calls"]
    )


def test_calculator_relax_drops_non_finite_but_counts_them():
    gd = _make_godiff(calculator=_NaNCalculator(), calculator_relax={"optimizer": "FIRE", "steps": 3})
    out = gd.evaluate([_pt3()])
    assert out == []
    assert gd.n_calc_calls >= 1


def test_calculator_relax_defaults_and_validation():
    gd = _make_godiff(calculator_relax={})
    assert gd.calculator_relax == {"optimizer": "BFGS", "fmax": 0.05, "steps": 200}
    with pytest.raises(ValueError, match="unknown optimizer"):
        _make_godiff(calculator_relax={"optimizer": "Newton"})
    with pytest.raises(TypeError, match="unknown calculator_relax keys"):
        _make_godiff(calculator_relax={"fmax": 0.1, "maxstep": 0.2})


def test_calculator_relax_in_describe_config():
    gd = _make_godiff(calculator_relax={"steps": 50})
    cfg = gd.describe_config()
    assert cfg["calculator_relax"] == {"optimizer": "BFGS", "fmax": 0.05, "steps": 50}
    assert cfg["weighted_loss"] is True
    assert cfg["relax_first_iteration"] is True


# ---------------------------------------------------------------------------
# weighted_loss
# ---------------------------------------------------------------------------


def _evaluated(n: int = 3) -> list[Atoms]:
    gd = _make_godiff()
    structures = [_pt3(2.0 + 0.2 * i) for i in range(n)]
    return gd.evaluate(structures)


def test_weighted_loss_default_gives_boltzmann_weights():
    gd = _make_godiff()
    gd.temperature_schedule.temperature = 0.1
    props = gd.get_properties(_evaluated())
    weights = [p["weight"] for p in props]
    assert len(set(weights)) > 1


def test_unweighted_loss_gives_uniform_weights_and_same_energies_forces():
    structures = _evaluated()
    weighted = _make_godiff()
    weighted.temperature_schedule.temperature = 0.1
    unweighted = _make_godiff(weighted_loss=False)
    unweighted.temperature_schedule.temperature = 0.1

    w_props = weighted.get_properties(structures)
    u_props = unweighted.get_properties(structures)

    assert [p["weight"] for p in u_props] == [1.0] * len(structures)
    for w, u in zip(w_props, u_props):
        assert u["energy"] == w["energy"]
        assert np.array_equal(u["forces"], w["forces"])


# ---------------------------------------------------------------------------
# relax_first_iteration
# ---------------------------------------------------------------------------


def test_relax_first_iteration_false_requires_relax_config():
    with pytest.raises(ValueError, match="requires relax_config"):
        _make_godiff(relax_first_iteration=False)


@pytest.mark.parametrize("relax_first_iteration", [True, False])
def test_relax_first_iteration_only_affects_iteration_zero(relax_first_iteration):
    gd = _make_godiff(relax_config={}, relax_first_iteration=relax_first_iteration)
    seen = []

    def fake_stage(iteration, data_writer, logdir, exclude_sample_keys=None):
        seen.append((iteration, gd.relax_enabled))
        return {}

    gd._sample_stage = fake_stage
    gd.sample_stage(0, None, Path("."))
    gd.sample_stage(1, None, Path("."))

    assert seen == [(0, relax_first_iteration), (1, True)]
    assert gd.relax_enabled is True


def test_relax_first_iteration_restores_flag_on_error():
    gd = _make_godiff(relax_config={}, relax_first_iteration=False)

    def boom(*args, **kwargs):
        raise RuntimeError("sampling failed")

    gd._sample_stage = boom
    with pytest.raises(RuntimeError):
        gd.sample_stage(0, None, Path("."))
    assert gd.relax_enabled is True
