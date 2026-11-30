"""Tests for GODiff's opt-in inpainting-based sampling via agedi.inpaint.

AGeDi's ``sample`` and ``inpaint`` are both patched out, so these exercise
only the GO-Diff wiring: how the requested n_samples splits between de-novo
sampling and inpainting, which buffer structures become parents, what
kwargs inpaint receives, and that the template FixAtoms constraint still
ends up on every returned structure (agedi.inpaint's AtomsGraph.to_atoms()
does not carry ASE constraints over, unlike agedi.sample's output).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from ase.constraints import FixAtoms

from go_diff.controllers.sample import SampleController
from go_diff.controllers.temperature import TemperatureSchedule
from go_diff.go_diff import GODiff


def _make_atoms(n: int = 3):
    from ase import Atoms

    return Atoms("H" * n, positions=np.random.rand(n, 3) * 5)


def _make_buffer_atoms(n: int = 5):
    """A buffer parent with enough free atoms to be inpaint-eligible."""
    return _make_atoms(n)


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
def captured_inpaint(monkeypatch):
    """Patch agedi.inpaint and capture (parents, kwargs) for each call.

    Returns the real nested shape: one sub-list of n_samples per parent.
    """
    calls = []

    def _fake_inpaint(diffusion, atoms, n_samples=1, **kwargs):
        calls.append((atoms, kwargs))
        return [[a] * n_samples for a in atoms]

    monkeypatch.setattr("agedi.inpaint", _fake_inpaint)
    return calls


def test_inpaint_off_by_default(fake_sample, captured_inpaint):
    gd = _make_godiff()
    gd.buffer = [_make_buffer_atoms()]
    gd.sample()
    assert captured_inpaint == []


def test_inpaint_config_none_is_equivalent_to_default(fake_sample, captured_inpaint):
    gd = _make_godiff(inpaint_config=None)
    gd.buffer = [_make_buffer_atoms()]
    gd.sample()
    assert captured_inpaint == []


def test_empty_inpaint_config_enables_it_with_go_diff_defaults(
    fake_sample, captured_inpaint
):
    gd = _make_godiff(inpaint_config={})
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=10)

    assert len(captured_inpaint) == 1
    _, kwargs = captured_inpaint[0]
    assert kwargs["fraction"] == 0.20
    assert kwargs["contiguous"] is True


def test_inpaint_never_called_when_buffer_is_empty(fake_sample, captured_inpaint):
    """Iteration 0 (or any empty-buffer iteration): pure de-novo, no
    special-casing needed at the call site."""
    gd = _make_godiff(inpaint_config={})
    gd.buffer = []
    gd.sample(n_samples=10)
    assert captured_inpaint == []


def test_default_portion_splits_samples_roughly_in_half(monkeypatch, captured_inpaint):
    sample_calls = []

    def _fake_sample(diffusion, n_samples=1, **kwargs):
        sample_calls.append(n_samples)
        return [_make_atoms() for _ in range(n_samples)]

    monkeypatch.setattr("go_diff.go_diff.sample", _fake_sample)

    gd = _make_godiff(inpaint_config={})
    gd.buffer = [_make_buffer_atoms()]
    result = gd.sample(n_samples=10)

    parents, _ = captured_inpaint[0]
    assert sample_calls == [5]
    assert len(parents) == 5
    assert len(result) == 10


def test_portion_1_0_skips_de_novo_sampling_entirely(monkeypatch, captured_inpaint):
    calls = []
    monkeypatch.setattr(
        "go_diff.go_diff.sample",
        lambda diffusion, n_samples=1, **kwargs: calls.append(n_samples) or [],
    )
    gd = _make_godiff(inpaint_config={"portion": 1.0})
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=8)

    assert calls == []
    parents, _ = captured_inpaint[0]
    assert len(parents) == 8


def test_parents_are_drawn_from_the_buffer_with_replacement(
    fake_sample, captured_inpaint
):
    gd = _make_godiff(inpaint_config={"portion": 1.0})
    gd.buffer = [_make_buffer_atoms()]  # only one parent available
    gd.sample(n_samples=5)

    parents, _ = captured_inpaint[0]
    assert len(parents) == 5
    assert all(p is gd.buffer[0] for p in parents)


def test_parents_are_balanced_across_the_buffer_on_an_exact_multiple(
    fake_sample, captured_inpaint
):
    """n a clean multiple of the buffer size: every parent must be used
    exactly that many times, not an uneven, random spread. Regression test
    for the "same handful of structures inpainted over and over" symptom
    plain sampling-with-replacement produced once n >> buffer size."""
    gd = _make_godiff(inpaint_config={"portion": 1.0})
    gd.buffer = [_make_buffer_atoms() for _ in range(3)]
    gd.sample(n_samples=9)  # 3x the buffer size

    parents, _ = captured_inpaint[0]
    assert len(parents) == 9
    counts = [sum(1 for x in parents if x is p) for p in gd.buffer]
    assert counts == [3, 3, 3]


def test_parents_are_balanced_with_an_uneven_remainder(fake_sample, captured_inpaint):
    """n not a clean multiple: counts must differ by at most one across the
    buffer (floor(n/len) or floor(n/len)+1 each), not an arbitrary skew."""
    gd = _make_godiff(inpaint_config={"portion": 1.0})
    gd.buffer = [_make_buffer_atoms() for _ in range(3)]
    gd.sample(n_samples=8)  # 2 full rounds (6) + 2 extra

    parents, _ = captured_inpaint[0]
    assert len(parents) == 8
    counts = sorted(sum(1 for x in parents if x is p) for p in gd.buffer)
    assert counts == [2, 3, 3]


def test_no_parent_repeats_when_n_is_at_most_the_buffer_size(
    fake_sample, captured_inpaint
):
    """n <= buffer size: every parent used at most once -- no reason to
    repeat any of them yet."""
    gd = _make_godiff(inpaint_config={"portion": 1.0})
    gd.buffer = [_make_buffer_atoms() for _ in range(5)]
    gd.sample(n_samples=3)

    parents, _ = captured_inpaint[0]
    assert len(parents) == 3
    assert len(set(id(p) for p in parents)) == 3  # all distinct


def test_t_start_tuple_resolves_to_a_float_in_range(fake_sample, captured_inpaint):
    gd = _make_godiff(inpaint_config={"portion": 1.0, "t_start": (0.4, 0.8)})
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=1)

    _, kwargs = captured_inpaint[0]
    assert 0.4 <= kwargs["t_start"] <= 0.8


def test_t_start_float_is_passed_through_unchanged(fake_sample, captured_inpaint):
    gd = _make_godiff(inpaint_config={"portion": 1.0, "t_start": 0.6})
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=1)

    _, kwargs = captured_inpaint[0]
    assert kwargs["t_start"] == 0.6


def test_steps_scales_with_t_start_by_default(fake_sample, captured_inpaint):
    gd = _make_godiff(
        inpaint_config={"portion": 1.0, "t_start": 0.6},
        sample_config={"steps": 500},
    )
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=1)

    _, kwargs = captured_inpaint[0]
    assert kwargs["steps"] == round(500 * 0.6)


def test_scale_steps_false_keeps_the_base_step_count(fake_sample, captured_inpaint):
    gd = _make_godiff(
        inpaint_config={"portion": 1.0, "t_start": 0.6, "scale_steps": False},
        sample_config={"steps": 500},
    )
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=1)

    _, kwargs = captured_inpaint[0]
    assert kwargs["steps"] == 500


def test_explicit_steps_overrides_scaling(fake_sample, captured_inpaint):
    gd = _make_godiff(inpaint_config={"portion": 1.0, "t_start": 0.6, "steps": 123})
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=1)

    _, kwargs = captured_inpaint[0]
    assert kwargs["steps"] == 123


def test_freeze_covers_the_template_when_configured(fake_sample, captured_inpaint):
    template = _make_atoms(n=2)
    parent = _make_buffer_atoms(n=5)
    parent.set_constraint(FixAtoms(indices=[0, 1]))

    gd = _make_godiff(
        inpaint_config={"portion": 1.0}, sample_config={"template": template}
    )
    gd.buffer = [parent]
    gd.sample(n_samples=1)

    _, kwargs = captured_inpaint[0]
    assert kwargs["freeze"] == [0, 1]


def test_no_freeze_key_when_no_template_configured(fake_sample, captured_inpaint):
    gd = _make_godiff(inpaint_config={"portion": 1.0})
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=1)

    _, kwargs = captured_inpaint[0]
    assert "freeze" not in kwargs


def test_disallowed_sample_config_keys_are_never_forwarded(
    fake_sample, captured_inpaint
):
    """template/formula/novelty_guidance are not agedi.inpaint parameters
    and would raise TypeError if forwarded."""
    template = _make_atoms(n=2)
    gd = _make_godiff(
        inpaint_config={"portion": 1.0},
        sample_config={
            "template": template,
            "formula": "Pt7",
            "novelty_guidance": MagicMock(),
        },
    )
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=1)

    _, kwargs = captured_inpaint[0]
    assert "template" not in kwargs
    assert "formula" not in kwargs
    assert "novelty_guidance" not in kwargs


def test_allowed_sample_config_keys_are_forwarded(fake_sample, captured_inpaint):
    gd = _make_godiff(
        inpaint_config={"portion": 1.0},
        sample_config={"confinement": (2.0, 8.0), "cutoff": 5.0},
    )
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=1)

    _, kwargs = captured_inpaint[0]
    assert kwargs["confinement"] == (2.0, 8.0)
    assert kwargs["cutoff"] == 5.0


def test_batch_size_mirrors_the_sample_call_batch_size(fake_sample, captured_inpaint):
    gd = _make_godiff(inpaint_config={"portion": 1.0})
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=1, batch_size=99)

    _, kwargs = captured_inpaint[0]
    assert kwargs["batch_size"] == 99


def test_explicit_inpaint_config_batch_size_overrides_the_mirrored_value(
    fake_sample, captured_inpaint
):
    gd = _make_godiff(inpaint_config={"portion": 1.0, "batch_size": 5})
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=1, batch_size=99)

    _, kwargs = captured_inpaint[0]
    assert kwargs["batch_size"] == 5


def test_ineligible_buffer_falls_back_to_pure_de_novo(monkeypatch):
    """A parent with fewer than two free atoms is excluded; when none
    qualify, inpaint is skipped and de-novo sampling covers the shortfall."""
    inpaint_calls = []
    monkeypatch.setattr(
        "agedi.inpaint",
        lambda diffusion, atoms, n_samples=1, **kwargs: inpaint_calls.append(atoms)
        or [],
    )
    sample_calls = []

    def _fake_sample(diffusion, n_samples=1, **kwargs):
        sample_calls.append(n_samples)
        return [_make_atoms() for _ in range(n_samples)]

    monkeypatch.setattr("go_diff.go_diff.sample", _fake_sample)

    tiny_parent = _make_atoms(n=1)
    tiny_parent.set_constraint(FixAtoms(indices=[0]))  # 0 free atoms

    gd = _make_godiff(inpaint_config={"portion": 1.0})
    gd.buffer = [tiny_parent]
    result = gd.sample(n_samples=4)

    assert inpaint_calls == []
    assert sample_calls == [4]
    assert len(result) == 4


def test_template_fixatoms_present_on_inpainted_structures(
    fake_sample, captured_inpaint
):
    """agedi.inpaint's output (AtomsGraph.to_atoms()) drops ASE constraints;
    sample() must restore the template FixAtoms on the combined batch."""
    template = _make_atoms(n=2)
    parent = _make_buffer_atoms(n=5)
    parent.set_constraint(FixAtoms(indices=[0, 1]))

    gd = _make_godiff(
        inpaint_config={"portion": 1.0}, sample_config={"template": template}
    )
    gd.buffer = [parent]
    result = gd.sample(n_samples=3)

    assert len(result) == 3
    for atoms in result:
        assert len(atoms.constraints) == 1
        assert list(atoms.constraints[0].index) == [0, 1]


def test_n_inpainted_is_accumulated_on_the_instance(fake_sample, captured_inpaint):
    gd = _make_godiff(inpaint_config={})
    gd.buffer = [_make_buffer_atoms()]
    gd.sample(n_samples=10)
    assert gd._n_inpainted == 5
