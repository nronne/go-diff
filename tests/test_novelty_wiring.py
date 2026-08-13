"""Tests for how GODiff feeds novelty guidance through to AGeDi's sampler.

The AGeDi ``sample`` call is patched out, so these exercise only the GO-Diff
side: which reference set is supplied, and when guidance is suppressed.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.controllers.sample import SampleController
from go_diff.controllers.temperature import TemperatureSchedule
from go_diff.go_diff import GODiff


def _make_atoms(energy: float, n: int = 3):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator as SPC

    atoms = Atoms("H" * n, positions=np.random.rand(n, 3) * 5)
    atoms.calc = SPC(atoms, energy=energy, forces=np.random.rand(n, 3))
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


@pytest.fixture
def captured(monkeypatch):
    """Patch ``go_diff.go_diff.sample`` and capture the kwargs it receives."""
    calls = []

    def _fake_sample(diffusion, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr("go_diff.go_diff.sample", _fake_sample)
    return calls


def test_buffer_is_supplied_as_novelty_reference(captured):
    """The current buffer becomes the repulsion archive."""
    gd = _make_godiff(sample_config={"novelty_guidance": MagicMock()})
    gd.buffer = [_make_atoms(-1.0), _make_atoms(-2.0)]

    gd.sample()

    assert captured[0]["novelty_reference"] is gd.buffer


def test_reference_tracks_the_buffer_across_calls(captured):
    """Each call re-supplies the buffer, so a retrained model refeaturises it."""
    gd = _make_godiff(sample_config={"novelty_guidance": MagicMock()})

    gd.buffer = [_make_atoms(-1.0)]
    gd.sample()
    gd.buffer = [_make_atoms(-2.0), _make_atoms(-3.0)]
    gd.sample()

    assert len(captured[0]["novelty_reference"]) == 1
    assert len(captured[1]["novelty_reference"]) == 2


def test_explicit_reference_wins_over_the_buffer(captured):
    """An explicit novelty_reference in sample_config is not overridden."""
    explicit = [_make_atoms(-5.0)]
    gd = _make_godiff(
        sample_config={
            "novelty_guidance": MagicMock(),
            "novelty_reference": explicit,
        }
    )
    gd.buffer = [_make_atoms(-1.0), _make_atoms(-2.0)]

    gd.sample()

    assert captured[0]["novelty_reference"] is explicit


def test_no_reference_added_when_guidance_is_absent(captured):
    """Without novelty_guidance configured, nothing extra is passed."""
    gd = _make_godiff(sample_config={})
    gd.buffer = [_make_atoms(-1.0)]

    gd.sample()

    assert "novelty_reference" not in captured[0]


def test_schedule_overrides_the_configured_guidance(captured):
    """With a NoveltySchedule, guidance comes from the temperature ramp."""
    from dataclasses import dataclass

    from go_diff.controllers import NoveltySchedule

    @dataclass
    class _Config:
        guidance: float = 5.0
        sigma: float = 0.3

    gd = _make_godiff(
        sample_config={"novelty_guidance": _Config()},
        novelty_schedule=NoveltySchedule(max_guidance=1.0, power=1.0),
    )
    gd.buffer = [_make_atoms(-1.0)]
    gd.temperature_schedule.history = [10.0, 2.5]
    gd.temperature_schedule.temperature = 2.5  # progress = 0.75

    gd.sample()

    assert captured[0]["novelty_guidance"].guidance == pytest.approx(0.75)
    # Other fields survive, and the caller's object is not mutated.
    assert captured[0]["novelty_guidance"].sigma == 0.3
    assert gd.sample_config["novelty_guidance"].guidance == 5.0


def test_without_a_schedule_the_configured_guidance_is_used(captured):
    """No schedule means the fixed value in sample_config is passed through."""
    from dataclasses import dataclass

    @dataclass
    class _Config:
        guidance: float = 5.0

    gd = _make_godiff(sample_config={"novelty_guidance": _Config()})
    gd.buffer = [_make_atoms(-1.0)]

    gd.sample()

    assert captured[0]["novelty_guidance"].guidance == 5.0


def test_exclude_keys_suppresses_guidance_and_reference(captured):
    """Excluding novelty_guidance must not leave an orphan reference behind.

    ``run()`` uses this path for the cold-start iteration.  Passing a reference
    set without the config would be harmless but misleading; passing neither is
    what the caller asked for.
    """
    gd = _make_godiff(sample_config={"novelty_guidance": MagicMock()})
    gd.buffer = [_make_atoms(-1.0)]

    gd.sample(exclude_keys={"novelty_guidance"})

    assert "novelty_guidance" not in captured[0]
    assert "novelty_reference" not in captured[0]
