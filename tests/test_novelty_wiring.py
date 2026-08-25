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


def test_archive_is_supplied_as_novelty_reference_instead_of_buffer(captured):
    """A configured novelty_archive wins over the live buffer."""
    from go_diff.controllers import NoveltyArchive

    archive = NoveltyArchive()
    archive.structures = [_make_atoms(-9.0)]  # pretend it was already grown
    gd = _make_godiff(
        sample_config={"novelty_guidance": MagicMock()},
        novelty_archive=archive,
    )
    gd.buffer = [_make_atoms(-1.0), _make_atoms(-2.0)]

    gd.sample()

    assert captured[0]["novelty_reference"] == archive.get_reference()
    assert captured[0]["novelty_reference"] is not gd.buffer


def test_without_an_archive_the_buffer_is_still_used(captured):
    """No novelty_archive configured -> unchanged, original behaviour."""
    gd = _make_godiff(sample_config={"novelty_guidance": MagicMock()})
    gd.buffer = [_make_atoms(-1.0)]

    gd.sample()

    assert captured[0]["novelty_reference"] is gd.buffer


def test_explicit_reference_wins_over_the_archive_too(captured):
    """An explicit novelty_reference in sample_config beats both the buffer
    and a configured archive."""
    from go_diff.controllers import NoveltyArchive

    explicit = [_make_atoms(-5.0)]
    archive = NoveltyArchive()
    archive.structures = [_make_atoms(-9.0)]
    gd = _make_godiff(
        sample_config={
            "novelty_guidance": MagicMock(),
            "novelty_reference": explicit,
        },
        novelty_archive=archive,
    )

    gd.sample()

    assert captured[0]["novelty_reference"] is explicit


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


# ---------------------------------------------------------------------------
# NoveltyGuidanceSchedule: stagnation-driven target_displacement
# ---------------------------------------------------------------------------


def test_guidance_schedule_starts_off_with_no_data(captured):
    """No all_data yet -> best_so_far is None -> guidance stays off."""
    from dataclasses import dataclass

    from go_diff.controllers import NoveltyGuidanceSchedule

    @dataclass
    class _Config:
        guidance: float = 5.0
        target_displacement: float = 0.2

    gd = _make_godiff(
        sample_config={"novelty_guidance": _Config()},
        novelty_schedule=NoveltyGuidanceSchedule(patience=1),
    )
    gd.buffer = [_make_atoms(-1.0)]
    gd.all_data = []

    gd.sample()

    assert captured[0]["novelty_guidance"].guidance == 0.0


def test_guidance_schedule_escalates_target_displacement_when_stuck(captured):
    """After enough stagnant calls, guidance switches to auto-calibrated
    target_displacement rather than a literal guidance float."""
    from dataclasses import dataclass

    from go_diff.controllers import NoveltyGuidanceSchedule

    @dataclass
    class _Config:
        guidance: float = 5.0
        target_displacement: float = 0.2
        sigma: float = 0.3

    gd = _make_godiff(
        sample_config={"novelty_guidance": _Config()},
        novelty_schedule=NoveltyGuidanceSchedule(patience=1, step=0.2),
    )
    gd.buffer = [_make_atoms(-1.0)]
    gd.all_data = [_make_atoms(-10.0)]

    gd.sample()  # first call at this best_so_far seeds the tracker -> off
    assert captured[0]["novelty_guidance"].guidance == 0.0

    gd.sample()  # still -10.0, patience=1 -> escalates
    assert captured[1]["novelty_guidance"].guidance is None
    assert captured[1]["novelty_guidance"].target_displacement == pytest.approx(0.2)
    # Other fields survive the replace, and the caller's object is untouched.
    assert captured[1]["novelty_guidance"].sigma == 0.3
    assert gd.sample_config["novelty_guidance"].guidance == 5.0


def test_guidance_schedule_turns_off_again_once_unstuck(captured):
    """A new best in all_data resets guidance back off."""
    from dataclasses import dataclass

    from go_diff.controllers import NoveltyGuidanceSchedule

    @dataclass
    class _Config:
        guidance: float = 5.0
        target_displacement: float = 0.2

    gd = _make_godiff(
        sample_config={"novelty_guidance": _Config()},
        novelty_schedule=NoveltyGuidanceSchedule(patience=1, step=0.2),
    )
    gd.buffer = [_make_atoms(-1.0)]

    gd.all_data = [_make_atoms(-10.0)]
    gd.sample()  # seed
    gd.all_data = [_make_atoms(-10.0)]
    gd.sample()  # stagnant -> escalates
    assert captured[1]["novelty_guidance"].guidance is None

    gd.all_data = [_make_atoms(-11.0)]  # a new, better structure was found
    gd.sample()

    assert captured[2]["novelty_guidance"].guidance == 0.0


def test_without_get_target_displacement_only_get_guidance_is_used(captured):
    """A schedule without get_target_displacement (e.g. NoveltySchedule) must
    take the old code path unchanged -- this is what makes the new wiring
    backwards compatible without an isinstance check."""
    from dataclasses import dataclass

    from go_diff.controllers import NoveltySchedule

    @dataclass
    class _Config:
        guidance: float = 5.0
        target_displacement: float = 0.2

    gd = _make_godiff(
        sample_config={"novelty_guidance": _Config()},
        novelty_schedule=NoveltySchedule(max_guidance=1.0, power=1.0),
    )
    gd.buffer = [_make_atoms(-1.0)]
    gd.temperature_schedule.history = [10.0, 2.5]
    gd.temperature_schedule.temperature = 2.5  # progress = 0.75

    gd.sample()

    assert captured[0]["novelty_guidance"].guidance == pytest.approx(0.75)
    assert captured[0]["novelty_guidance"].target_displacement == 0.2
