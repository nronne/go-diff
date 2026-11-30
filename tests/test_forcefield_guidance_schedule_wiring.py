"""Tests for how GODiff drives ForcefieldGuidanceSchedule across a real
(mocked) run() loop: does GODiff.sample() actually resolve and inject the
escalated guidance value into sample_config["ff_guidance"] before calling
agedi.sample()?

ForcefieldGuidanceSchedule's own escalate/reset logic is unit-tested in
tests/test_forcefield_guidance_schedule.py; these exercise the GODiff
wiring. Unlike the BufferEvictionSchedule wiring tests, GODiff.sample()
itself is NOT monkeypatched here -- its real body must run so the new
guidance-resolution block executes -- only the underlying agedi.sample()
call it makes is faked, via the module-level `sample` name go_diff.py
imports.
"""

from __future__ import annotations

import dataclasses
from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.controllers import (
    ForcefieldGuidanceSchedule,
    SampleController,
    TemperatureSchedule,
)
from go_diff.go_diff import GODiff


@dataclasses.dataclass
class ForcefieldGuidanceConfig:
    """Local stand-in for agedi.diffusion.ForcefieldGuidanceConfig -- go_diff
    treats it as an opaque dataclass (dataclasses.replace(...) only), and
    the rest of this test suite runs without AGeDi installed at all, so this
    mirrors its field shape without importing the real thing."""

    guidance: float = 0.0
    zeta: float = 3.0
    force_threshold: float = 0.05
    max_extra_steps: int = 0
    max_step_size: float = 0.1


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
        sample_controller=SampleController(initial_N=4, max_N=4, target_ess=2),
        energy_window=None,
        after_sample_filters=[],
        sample_config={
            "formula": "H3",
            "pbc": [False, False, False],
            "ff_guidance": ForcefieldGuidanceConfig(guidance=0.0),
        },
    )
    defaults.update(kwargs)
    return GODiff(**defaults)


class _FakeTrainer:
    def __init__(self, log_dir) -> None:
        self.log_dir = str(log_dir)
        self.logger = MagicMock()
        self.optimizers = []

    def save_checkpoint(self, path) -> None:
        pass


@pytest.fixture
def ff_guidance_harness(tmp_path, monkeypatch):
    from go_diff import go_diff as go_diff_module

    trainer = _FakeTrainer(tmp_path)
    monkeypatch.setattr(go_diff_module, "create_trainer", lambda **kw: trainer)
    monkeypatch.setattr(go_diff_module, "create_dataset", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(go_diff_module, "GODiffLogger", MagicMock())
    monkeypatch.setattr(go_diff_module, "train", lambda diffusion, dataset, trainer_: None)

    def _build(energy_batches, **kwargs):
        state = {"i": 0}
        captured_configs = []

        def _fake_agedi_sample(diffusion, n_samples, **config):
            i = min(state["i"], len(energy_batches) - 1)
            state["i"] += 1
            captured_configs.append(config)
            return [_make_atoms(e) for e in energy_batches[i]]

        def _fake_evaluate(self, atoms_list, iteration=None):
            return atoms_list

        monkeypatch.setattr(go_diff_module, "sample", _fake_agedi_sample)
        monkeypatch.setattr(go_diff_module.GODiff, "evaluate", _fake_evaluate)

        gd = _make_godiff(**kwargs)
        gd.temperature_schedule.temperature = None
        return gd, captured_configs

    return _build


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_no_schedule_is_the_default():
    gd = _make_godiff()
    assert gd.forcefield_guidance_schedule is None


def test_accepted_alongside_ff_guidance_in_sample_config():
    gd = _make_godiff(
        forcefield_guidance_schedule=ForcefieldGuidanceSchedule()
    )
    assert gd.forcefield_guidance_schedule is not None


# ---------------------------------------------------------------------------
# Escalation across a run() loop
# ---------------------------------------------------------------------------


def _resolved_guidances(captured: list[dict]) -> list[float]:
    """Iteration 0 always has ff_guidance excluded from sample_config (no
    trained regressor yet) regardless of whether a schedule is configured --
    filter it out rather than assume every captured call resolved a value."""
    return [c["ff_guidance"].guidance for c in captured if "ff_guidance" in c]


def test_guidance_escalates_as_the_run_stagnates(ff_guidance_harness):
    batches = [[-10.0] * 4 for _ in range(5)]
    gd, captured = ff_guidance_harness(
        batches,
        forcefield_guidance_schedule=ForcefieldGuidanceSchedule(
            patience=2, step=0.05, max_guidance=0.5
        ),
    )
    gd.run(max_iterations=5)

    guidances = _resolved_guidances(captured)
    # it0 excluded entirely (no regressor yet); it1 seeds (0.0);
    # it2 stagnant 1/2 (0.0); it3 stagnant 2/2 -> 0.05;
    # it4 stagnant 1/2 after the reset (0.05).
    assert guidances == [
        pytest.approx(0.0),
        pytest.approx(0.0),
        pytest.approx(0.05),
        pytest.approx(0.05),
    ]


def test_guidance_resets_on_improvement(ff_guidance_harness):
    # Two more plateau iterations after the escalation than
    # test_guidance_escalates_as_the_run_stagnates needs, then two improving
    # ones: the escalation at it3 only reflects it0-it2's energies (best_so_far
    # is read *before* each iteration's own sampling call), so the
    # improvement must land at least one full iteration before the one whose
    # guidance is checked.
    batches = [[-10.0] * 4 for _ in range(3)] + [[-20.0] * 4 for _ in range(2)]
    gd, captured = ff_guidance_harness(
        batches,
        forcefield_guidance_schedule=ForcefieldGuidanceSchedule(
            patience=2, step=0.05, max_guidance=0.5
        ),
    )
    gd.run(max_iterations=5)

    guidances = _resolved_guidances(captured)
    assert guidances[-1] == pytest.approx(0.0)


def test_guidance_is_capped_at_max_guidance(ff_guidance_harness):
    batches = [[-10.0] * 4 for _ in range(6)]
    gd, captured = ff_guidance_harness(
        batches,
        forcefield_guidance_schedule=ForcefieldGuidanceSchedule(
            patience=1, step=0.2, max_guidance=0.3
        ),
    )
    gd.run(max_iterations=6)

    guidances = _resolved_guidances(captured)
    assert max(guidances) == pytest.approx(0.3)


def test_no_schedule_leaves_fixed_guidance_from_sample_config(ff_guidance_harness):
    """Without a schedule, ff_guidance.guidance stays exactly what
    sample_config specified -- no accidental override."""
    batches = [[-10.0] * 4 for _ in range(3)]
    gd, captured = ff_guidance_harness(
        batches,
        sample_config={
            "formula": "H3",
            "pbc": [False, False, False],
            "ff_guidance": ForcefieldGuidanceConfig(guidance=0.2),
        },
    )
    gd.run(max_iterations=3)

    guidances = _resolved_guidances(captured)
    assert guidances  # sanity: at least one call actually resolved ff_guidance
    assert all(g == pytest.approx(0.2) for g in guidances)


def test_other_ff_guidance_fields_are_preserved(ff_guidance_harness):
    """The schedule must only overwrite .guidance, not zeta/max_step_size/
    max_extra_steps -- those stay whatever sample_config configured."""
    batches = [[-10.0] * 4 for _ in range(2)]
    gd, captured = ff_guidance_harness(
        batches,
        sample_config={
            "formula": "H3",
            "pbc": [False, False, False],
            "ff_guidance": ForcefieldGuidanceConfig(
                guidance=0.0, zeta=5.0, max_step_size=0.02, max_extra_steps=10
            ),
        },
        forcefield_guidance_schedule=ForcefieldGuidanceSchedule(),
    )
    gd.run(max_iterations=2)

    cfg = captured[-1]["ff_guidance"]
    assert cfg.zeta == 5.0
    assert cfg.max_step_size == 0.02
    assert cfg.max_extra_steps == 10
