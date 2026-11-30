"""Tests for GODiff's opt-in post-sample relaxation via agedi.relax.

AGeDi's ``sample`` and ``relax`` are both patched out, so these exercise only
the GO-Diff wiring: whether relax is called at all, what kwargs it receives,
what batch size it mirrors, and that the template FixAtoms constraint is
already on the structures relax sees.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.controllers.sample import SampleController
from go_diff.controllers.temperature import TemperatureSchedule
from go_diff.go_diff import GODiff


def _make_atoms(n: int = 3):
    from ase import Atoms

    return Atoms("H" * n, positions=np.random.rand(n, 3) * 5)


def _make_godiff(**kwargs) -> GODiff:
    defaults = dict(
        calculator=MagicMock(),
        diffusion=MagicMock(),
        temperature_schedule=TemperatureSchedule(k=1.0, fast=0.5, slow=0.9),
        sample_controller=SampleController(initial_N=4, max_N=8, target_ess=2),
    )
    defaults.update(kwargs)
    return GODiff(**defaults)


@pytest.fixture
def fake_sample(monkeypatch):
    """Patch go_diff.go_diff.sample to return one fresh Atoms per n_samples."""

    def _fake_sample(diffusion, n_samples=1, **kwargs):
        return [_make_atoms() for _ in range(n_samples)]

    monkeypatch.setattr("go_diff.go_diff.sample", _fake_sample)
    return _fake_sample


@pytest.fixture
def captured_relax(monkeypatch):
    """Patch agedi.relax and capture (structures, kwargs) for each call."""
    calls = []

    def _fake_relax(diffusion, structures, **kwargs):
        calls.append((structures, kwargs))
        return structures

    monkeypatch.setattr("agedi.relax", _fake_relax)
    return calls


def test_relax_off_by_default(fake_sample, captured_relax):
    gd = _make_godiff()
    gd.sample()
    assert captured_relax == []


def test_relax_config_none_is_equivalent_to_default(fake_sample, captured_relax):
    gd = _make_godiff(relax_config=None)
    gd.sample()
    assert captured_relax == []


def test_empty_relax_config_enables_relax_with_go_diff_defaults(
    fake_sample, captured_relax
):
    gd = _make_godiff(relax_config={})
    gd.sample()

    assert len(captured_relax) == 1
    _, kwargs = captured_relax[0]
    assert kwargs["fmax"] == 0.05
    assert kwargs["steps"] == 200


def test_explicit_relax_kwargs_are_forwarded_verbatim(fake_sample, captured_relax):
    gd = _make_godiff(relax_config={"fmax": 0.01, "steps": 50, "max_step_size": 0.1})
    gd.sample()

    _, kwargs = captured_relax[0]
    assert kwargs["fmax"] == 0.01
    assert kwargs["steps"] == 50
    assert kwargs["max_step_size"] == 0.1


def test_relax_batch_size_mirrors_sample_call_batch_size_argument(
    fake_sample, captured_relax
):
    gd = _make_godiff(relax_config={})
    gd.sample(batch_size=99)

    _, kwargs = captured_relax[0]
    assert kwargs["batch_size"] == 99


def test_relax_batch_size_mirrors_sample_config_batch_size(
    fake_sample, captured_relax
):
    gd = _make_godiff(relax_config={}, sample_config={"batch_size": 77})
    gd.sample()

    _, kwargs = captured_relax[0]
    assert kwargs["batch_size"] == 77


def test_relax_batch_size_falls_back_to_sample_batch_size(
    fake_sample, captured_relax
):
    """With no batch_size anywhere, relax mirrors sample_batch_size."""
    gd = _make_godiff(relax_config={}, sample_batch_size=13)
    gd.sample()

    _, kwargs = captured_relax[0]
    assert kwargs["batch_size"] == 13


def test_explicit_relax_config_batch_size_overrides_the_mirrored_value(
    fake_sample, captured_relax
):
    gd = _make_godiff(relax_config={"batch_size": 5})
    gd.sample(batch_size=99)

    _, kwargs = captured_relax[0]
    assert kwargs["batch_size"] == 5


def test_relax_sees_the_template_fixatoms_constraint(fake_sample, captured_relax):
    """Relax must run after the template constraint is applied, since
    agedi.relax honours FixAtoms by masking those atoms out."""
    template = _make_atoms(n=2)
    gd = _make_godiff(relax_config={}, sample_config={"template": template})
    gd.sample()

    structures, _ = captured_relax[0]
    for atoms in structures:
        assert len(atoms.constraints) == 1
        constraint = atoms.constraints[0]
        assert list(constraint.index) == [0, 1]


def test_sample_returns_whatever_relax_returns(fake_sample, monkeypatch):
    sentinel = [_make_atoms()]

    def _fake_relax(diffusion, structures, **kwargs):
        return sentinel

    monkeypatch.setattr("agedi.relax", _fake_relax)

    gd = _make_godiff(relax_config={})
    result = gd.sample()

    assert result is sentinel


def test_relax_confinement_mirrors_sample_config_confinement(
    fake_sample, captured_relax
):
    gd = _make_godiff(relax_config={}, sample_config={"confinement": (1.0, 5.0)})
    gd.sample()

    _, kwargs = captured_relax[0]
    assert kwargs["confinement"] == (1.0, 5.0)


def test_relax_confinement_absent_when_sample_config_has_none(
    fake_sample, captured_relax
):
    gd = _make_godiff(relax_config={})
    gd.sample()

    _, kwargs = captured_relax[0]
    assert "confinement" not in kwargs


def test_explicit_relax_config_confinement_overrides_sample_config(
    fake_sample, captured_relax
):
    gd = _make_godiff(
        relax_config={"confinement": (2.0, 4.0)},
        sample_config={"confinement": (1.0, 5.0)},
    )
    gd.sample()

    _, kwargs = captured_relax[0]
    assert kwargs["confinement"] == (2.0, 4.0)


def test_relax_not_called_for_empty_sample_result(monkeypatch, captured_relax):
    monkeypatch.setattr(
        "go_diff.go_diff.sample", lambda diffusion, n_samples=1, **kwargs: []
    )
    gd = _make_godiff(relax_config={})
    gd.sample()

    assert captured_relax == []
