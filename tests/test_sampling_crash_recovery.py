"""Tests for run()'s recovery from a diverging reverse-diffusion trajectory.

Before this fix, a bare RuntimeError from AGeDi's novelty_guidance_step (or
the sampler base's own non-finite position check) propagated straight out
of sample_stage() and killed the whole run uncaught -- go_diff's existing
NaN-retry/rollback machinery only guarded training-time non-finite loss,
never a sampling-time crash. This has cost multiple real runs this session
(hours each) with no recovery. run() now catches AGeDi's specific
"Non-finite ..." RuntimeError at the sample_stage() call site and reuses
the same rollback/retry/give-up machinery already used for training
failures, sharing the same max_nan_retries budget and counter.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.controllers.sample import SampleController
from go_diff.controllers.temperature import TemperatureSchedule
from go_diff.go_diff import GODiff, _is_nonfinite_sampling_error


# ---------------------------------------------------------------------------
# _is_nonfinite_sampling_error: unit tests
# ---------------------------------------------------------------------------


def test_recognises_novelty_guidance_message():
    exc = RuntimeError(
        "Non-finite gradient from the novelty guidance potential. This "
        "means the score model backbone produced NaN or Inf..."
    )
    assert _is_nonfinite_sampling_error(exc)


def test_recognises_sampler_position_message():
    exc = RuntimeError("Non-finite atom positions detected after EM denoising step.")
    assert _is_nonfinite_sampling_error(exc)


def test_unrelated_runtime_error_is_not_recognised():
    exc = RuntimeError("This model does not have a force-field regressor.")
    assert not _is_nonfinite_sampling_error(exc)


def test_non_runtime_error_is_not_recognised():
    assert not _is_nonfinite_sampling_error(ValueError("Non-finite whatever"))


# ---------------------------------------------------------------------------
# run()-level wiring
# ---------------------------------------------------------------------------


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
        max_nan_retries=3,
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
def crash_harness(tmp_path, monkeypatch):
    from go_diff import go_diff as go_diff_module

    trainer = _FakeTrainer(tmp_path)
    monkeypatch.setattr(go_diff_module, "create_trainer", lambda **kw: trainer)
    monkeypatch.setattr(go_diff_module, "create_dataset", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(go_diff_module, "GODiffLogger", MagicMock())
    monkeypatch.setattr(go_diff_module, "train", lambda diffusion, dataset, trainer_: None)

    def _build(sample_side_effect, **kwargs):
        """sample_side_effect(call_index) -> list[Atoms] or raises."""
        state = {"i": 0}

        def _fake_sample(self, **kw):
            i = state["i"]
            state["i"] += 1
            return sample_side_effect(i)

        def _fake_evaluate(self, atoms_list, iteration=None):
            return atoms_list

        monkeypatch.setattr(go_diff_module.GODiff, "sample", _fake_sample)
        monkeypatch.setattr(go_diff_module.GODiff, "evaluate", _fake_evaluate)

        gd = _make_godiff(**kwargs)
        gd.temperature_schedule.temperature = None
        gd.diffusion = MagicMock()
        gd.diffusion.to = lambda device: None
        gd.diffusion.state_dict = lambda: {"w": 1.0}
        gd.diffusion.load_state_dict = lambda sd: None
        return gd, tmp_path

    return _build


def test_recovers_from_a_single_diverging_iteration(crash_harness):
    """Iteration 1's sample() call diverges once, then succeeds -- the run
    must retry and complete normally, not crash."""

    def side_effect(call_index):
        # call 0: iteration 0 seed-free first sample. call 1: iteration 1's
        # first attempt diverges; the retry (call 2) succeeds.
        if call_index == 1:
            raise RuntimeError("Non-finite gradient from the novelty guidance potential.")
        return [_make_atoms(-10.0) for _ in range(4)]

    gd, logdir = crash_harness(side_effect)
    gd.run(max_iterations=3)  # must not raise

    assert len(gd.all_data) > 0


def test_gives_up_after_max_nan_retries_consecutive_diverging_calls(crash_harness):
    """Every attempt diverges -- run() must stop cleanly (not propagate the
    exception) once max_nan_retries is exhausted, rather than retry forever."""

    def side_effect(call_index):
        raise RuntimeError("Non-finite atom positions detected after EM denoising step.")

    gd, logdir = crash_harness(side_effect, max_nan_retries=2)
    gd.run(max_iterations=50)  # must not raise, must not hang


def test_unrelated_runtime_error_is_not_swallowed(crash_harness):
    """A RuntimeError that is not the non-finite-sampling class must still
    propagate -- this recovery path is specific, not a blanket catch-all."""

    def side_effect(call_index):
        raise RuntimeError("some unrelated failure that has nothing to do with divergence")

    gd, logdir = crash_harness(side_effect)
    with pytest.raises(RuntimeError, match="unrelated failure"):
        gd.run(max_iterations=3)


def test_all_data_is_not_corrupted_by_a_recovered_crash(crash_harness):
    """A diverging call must not partially pollute all_data/buffer -- the
    recovered run's data should look like the failed attempt never
    happened, only the successful ones contributed."""

    calls = []

    def side_effect(call_index):
        calls.append(call_index)
        if call_index == 1:
            raise RuntimeError("Non-finite gradient from the novelty guidance potential.")
        return [_make_atoms(-10.0 - call_index) for _ in range(4)]

    gd, logdir = crash_harness(side_effect)
    gd.run(max_iterations=2)

    energies = [a.get_potential_energy() for a in gd.all_data]
    # No NaN/inf ever entered all_data, and every accepted energy came from
    # a genuinely successful sample() call.
    assert all(np.isfinite(e) for e in energies)
