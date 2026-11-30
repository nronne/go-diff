"""Tests for NaN detection during training and the rollback that follows.

Without these, a run whose loss goes non-finite never stops: MomentumConsensusStop
compares against a ``nan`` agreement, and every comparison against ``nan`` is
``False``, so its stopping condition cannot fire.  The run then trains on
garbage until its wall-clock limit expires.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.controllers.sample import SampleController
from go_diff.controllers.temperature import TemperatureSchedule
from go_diff.controllers.training import NaNGuard, model_is_finite
from go_diff.go_diff import GODiff


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _Trainer:
    """Minimal stand-in for a Lightning Trainer."""

    def __init__(self, global_step: int = 7) -> None:
        self.global_step = global_step
        self.should_stop = False
        self.optimizers = []


class _Param:
    def __init__(self, grad=None, value=0.0) -> None:
        self.grad = grad
        self.value = value


class _Module:
    """Minimal stand-in for a LightningModule with inspectable tensors."""

    def __init__(self, params=None, buffers=()) -> None:
        self._params = params if params is not None else [("w", _Param())]
        self._buffers = list(buffers)

    def named_parameters(self):
        return list(self._params)

    def parameters(self):
        return [p.value for _, p in self._params]

    def buffers(self):
        return list(self._buffers)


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
        energy_window=None,
        # The default MinDistFilter would reject randomly-placed test atoms at
        # an unpredictable rate, making the collection round count vary.
        after_sample_filters=[],
    )
    defaults.update(kwargs)
    gd = GODiff(**defaults)
    gd.temperature_schedule.temperature = 1.0
    return gd


# ---------------------------------------------------------------------------
# NaNGuard
# ---------------------------------------------------------------------------

class TestNaNGuardLoss:
    def test_finite_loss_does_not_trip(self):
        guard, trainer = NaNGuard(), _Trainer()
        guard.on_train_batch_end(trainer, _Module(), 0.42, None, 0)
        assert guard.triggered is False
        assert trainer.should_stop is False

    def test_nan_loss_trips_and_stops(self):
        guard, trainer = NaNGuard(), _Trainer(global_step=13)
        guard.on_train_batch_end(trainer, _Module(), float("nan"), None, 0)
        assert guard.triggered is True
        assert trainer.should_stop is True
        assert guard.global_step_at_trip == 13
        assert "loss" in guard.reason

    def test_inf_loss_trips(self):
        guard, trainer = NaNGuard(), _Trainer()
        guard.on_train_batch_end(trainer, _Module(), float("inf"), None, 0)
        assert guard.triggered is True

    def test_dict_output_is_unwrapped(self):
        """Lightning permits a dict return from training_step."""
        guard, trainer = NaNGuard(), _Trainer()
        guard.on_train_batch_end(
            trainer, _Module(), {"loss": float("nan")}, None, 0
        )
        assert guard.triggered is True

    def test_unmeasurable_output_does_not_trip(self):
        """An output the guard cannot convert is not evidence of a failure."""
        guard, trainer = NaNGuard(), _Trainer()
        guard.on_train_batch_end(trainer, _Module(), None, None, 0)
        guard.on_train_batch_end(trainer, _Module(), object(), None, 0)
        assert guard.triggered is False


class TestNaNGuardGradients:
    def test_finite_gradients_do_not_trip(self):
        guard, trainer = NaNGuard(), _Trainer()
        module = _Module(params=[("w", _Param(grad=[1.0, -2.0]))])
        guard.on_before_optimizer_step(trainer, module, MagicMock())
        assert guard.triggered is False

    def test_nan_gradient_trips(self):
        guard, trainer = NaNGuard(), _Trainer()
        module = _Module(params=[("w", _Param(grad=[1.0, float("nan")]))])
        guard.on_before_optimizer_step(trainer, module, MagicMock())
        assert guard.triggered is True
        assert trainer.should_stop is True
        assert "'w'" in guard.reason

    def test_parameters_without_gradients_are_skipped(self):
        guard, trainer = NaNGuard(), _Trainer()
        module = _Module(params=[("w", _Param(grad=None))])
        guard.on_before_optimizer_step(trainer, module, MagicMock())
        assert guard.triggered is False

    def test_gradient_check_can_be_disabled(self):
        guard, trainer = NaNGuard(check_gradients=False), _Trainer()
        module = _Module(params=[("w", _Param(grad=[float("nan")]))])
        guard.on_before_optimizer_step(trainer, module, MagicMock())
        assert guard.triggered is False


class TestNaNGuardLifecycle:
    def test_on_train_start_resets_between_stages(self):
        guard, trainer = NaNGuard(), _Trainer()
        guard.on_train_batch_end(trainer, _Module(), float("nan"), None, 0)
        assert guard.triggered is True

        guard.on_train_start(_Trainer(), _Module())
        assert guard.triggered is False
        assert guard.reason is None
        assert guard.global_step_at_trip is None

    def test_on_train_end_catches_a_poisoned_model(self):
        guard, trainer = NaNGuard(), _Trainer()
        module = _Module(params=[("w", _Param(value=float("nan")))])
        guard.on_train_end(trainer, module)
        assert guard.triggered is True
        assert "parameters" in guard.reason

    def test_on_train_end_passes_a_clean_model(self):
        guard, trainer = NaNGuard(), _Trainer()
        guard.on_train_end(trainer, _Module(params=[("w", _Param(value=1.0))]))
        assert guard.triggered is False


class TestModelIsFinite:
    def test_clean_model(self):
        assert model_is_finite(_Module(params=[("w", _Param(value=1.0))])) is True

    def test_nan_parameter(self):
        assert model_is_finite(
            _Module(params=[("w", _Param(value=float("nan")))])
        ) is False

    def test_nan_buffer(self):
        module = _Module(params=[("w", _Param(value=1.0))], buffers=[float("inf")])
        assert model_is_finite(module) is False

    def test_uninspectable_module_is_reported_finite(self):
        """An unmeasurable model is not evidence of a broken one."""
        assert model_is_finite(object()) is True
        assert model_is_finite(MagicMock()) is True


# ---------------------------------------------------------------------------
# GODiff integration
# ---------------------------------------------------------------------------

class TestTrainingWentNonfinite:
    def test_false_when_the_guard_is_disabled(self):
        gd = _make_godiff(nan_guard=False)
        gd._nan_guard = NaNGuard()
        gd._nan_guard.triggered = True
        assert gd.training_went_nonfinite() is False

    def test_true_when_the_guard_tripped(self):
        gd = _make_godiff()
        gd._nan_guard = NaNGuard()
        gd._nan_guard.triggered = True
        gd._nan_guard.reason = "training loss is nan"
        assert gd.training_went_nonfinite() is True
        assert gd._nonfinite_reason() == "training loss is nan"

    def test_true_when_the_model_carries_nan(self):
        gd = _make_godiff()
        gd._nan_guard = NaNGuard()
        gd.diffusion = _Module(params=[("w", _Param(value=float("nan")))])
        assert gd.training_went_nonfinite() is True
        assert "parameters" in gd._nonfinite_reason()

    def test_false_for_a_healthy_stage(self):
        gd = _make_godiff()
        gd._nan_guard = NaNGuard()
        gd.diffusion = _Module(params=[("w", _Param(value=1.0))])
        assert gd.training_went_nonfinite() is False


class TestSafeState:
    def test_restore_returns_the_schedules_to_the_saved_values(self):
        gd = _make_godiff()
        gd.all_data = [_make_atoms(-10.0), _make_atoms(-11.0)]
        gd.temperature_schedule.temperature = 4.0
        gd.temperature_schedule.history = [8.0, 4.0]
        gd.buffer_controller.set_buffer_size(32)

        gd._save_safe_state(iteration=3)

        # The failed iteration anneals and shrinks the buffer.
        gd.temperature_schedule.temperature = 2.0
        gd.temperature_schedule.history = [8.0, 4.0, 2.0]
        gd.buffer_controller.set_buffer_size(20)

        gd._restore_safe_state()

        assert gd.temperature_schedule.temperature == 4.0
        assert gd.temperature_schedule.history == [8.0, 4.0]
        assert gd.buffer_controller.get_buffer_size() == 32

    def test_evaluated_structures_survive_a_rollback(self):
        """Calculator calls are the expensive part of the run; keep them."""
        gd = _make_godiff()
        gd.all_data = [_make_atoms(-10.0)]
        gd._save_safe_state(iteration=1)

        gd.all_data.extend([_make_atoms(-12.0), _make_atoms(-9.0)])
        gd._restore_safe_state()

        assert len(gd.all_data) == 3

    def test_restore_clears_the_tripped_guard(self):
        gd = _make_godiff()
        gd._nan_guard = NaNGuard()
        gd._nan_guard.triggered = True
        gd._save_safe_state(iteration=0)
        gd._restore_safe_state()
        assert gd._nan_guard.triggered is False

    def test_restore_without_a_saved_state_is_a_no_op(self):
        gd = _make_godiff()
        gd.temperature_schedule.temperature = 3.0
        gd._restore_safe_state()
        assert gd.temperature_schedule.temperature == 3.0

    def test_weights_are_persisted_and_reloaded(self, tmp_path, monkeypatch):
        import torch

        saved = {}
        monkeypatch.setattr(
            torch, "save", lambda obj, path: (
                saved.update(obj=obj), open(path, "w").write("x")
            )
        )
        monkeypatch.setattr(
            torch, "load", lambda path, map_location=None: saved["obj"]
        )

        gd = _make_godiff()
        gd.diffusion.state_dict.return_value = {"w": 1.0}
        gd._safe_state_path = tmp_path / "last_good_state.pt"

        gd._save_safe_state(iteration=2)
        assert gd._safe_state_path.exists()

        gd._restore_safe_state()
        gd.diffusion.load_state_dict.assert_called_once_with({"w": 1.0})

    def test_nan_poisoned_optimiser_moments_are_cleared(self):
        gd = _make_godiff()
        optimizer = MagicMock()
        gd.trainer = MagicMock(optimizers=[optimizer])
        gd._save_safe_state(iteration=0)
        gd._restore_safe_state()
        optimizer.state.clear.assert_called_once()


# ---------------------------------------------------------------------------
# The rollback-and-retry loop in run()
# ---------------------------------------------------------------------------

class _FakeTrainer:
    def __init__(self, log_dir) -> None:
        self.log_dir = str(log_dir)
        self.logger = MagicMock()
        self.current_epoch = 0
        self.optimizers = []
        self.checkpoints = []

    def save_checkpoint(self, path) -> None:
        self.checkpoints.append(str(path))


@pytest.fixture
def run_harness(tmp_path, monkeypatch):
    """Drive GODiff.run() with AGeDi and the trajectory writer stubbed out.

    Returns a factory taking the set of iteration indices whose training
    should go non-finite.
    """
    from go_diff import go_diff as go_diff_module

    trainer = _FakeTrainer(tmp_path)
    monkeypatch.setattr(
        go_diff_module, "create_trainer", lambda **kw: trainer
    )
    monkeypatch.setattr(
        go_diff_module, "create_dataset", lambda *a, **kw: MagicMock()
    )
    monkeypatch.setattr(go_diff_module, "Trajectory", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(go_diff_module, "GODiffLogger", MagicMock())
    monkeypatch.setattr(
        go_diff_module.GODiff, "save_trajectory", lambda self, *a, **kw: None
    )

    def _build(nan_iterations, energies=(-10.0, -11.0, -12.0, -13.0), **kwargs):
        state = {"iteration": 0, "trained": [], "sampled": 0}

        def _fake_sample(self, **kw):
            self_energies = [
                energies[(state["sampled"] + i) % len(energies)] for i in range(4)
            ]
            state["sampled"] += 4
            return [_make_atoms(e) for e in self_energies]

        def _fake_evaluate(self, atoms_list, iteration=None):
            return atoms_list

        def _fake_train(diffusion, dataset, trainer_):
            state["trained"].append(state["iteration"])
            if state["iteration"] in nan_iterations and gd._nan_guard is not None:
                gd._nan_guard.on_train_batch_end(
                    trainer, MagicMock(), float("nan"), None, 0
                )
            state["iteration"] += 1

        monkeypatch.setattr(go_diff_module.GODiff, "sample", _fake_sample)
        monkeypatch.setattr(go_diff_module.GODiff, "evaluate", _fake_evaluate)
        monkeypatch.setattr(go_diff_module, "train", _fake_train)

        gd = _make_godiff(**kwargs)
        gd.temperature_schedule.temperature = None
        gd.diffusion = _Module(params=[("w", _Param(value=1.0))])
        gd.diffusion.to = lambda device: None
        gd.diffusion.state_dict = lambda: {"w": 1.0}
        gd.diffusion.load_state_dict = lambda sd: None
        return gd, state, trainer

    return _build


class TestRunRollback:
    def test_healthy_run_never_rolls_back(self, run_harness):
        gd, state, trainer = run_harness(nan_iterations=set())
        gd.run(max_iterations=3)
        assert state["trained"] == [0, 1, 2]

    def test_a_nan_iteration_is_retried(self, run_harness):
        gd, state, trainer = run_harness(nan_iterations={1})
        gd.run(max_iterations=3)
        # Iteration 1 trains twice: once failing, once on the retry.
        assert len(state["trained"]) == 4

    def test_a_rolled_back_anneal_leaves_no_trace(self, run_harness):
        """The retry re-anneals from where the failed iteration started."""
        gd, state, trainer = run_harness(nan_iterations={2})
        gd.run(max_iterations=3)
        # Four training attempts, but only three anneals survive: the failed
        # iteration's temperature step was undone by the rollback.
        assert len(state["trained"]) == 4
        assert len(gd.temperature_schedule.history) == 3

    def test_a_poisoned_stage_writes_no_checkpoint(self, run_harness):
        # checkpoint_every=1 so every successful iteration writes one --
        # otherwise the checkpoint_every=3 default would already skip
        # iteration 1 on its own stride and this test would not isolate
        # "poisoned stages write no checkpoint" from "off-stride iterations
        # write no checkpoint".
        gd, state, trainer = run_harness(nan_iterations={0}, checkpoint_every=1)
        gd.run(max_iterations=2)
        # Two successful stages plus the final model; the failed stage is absent.
        assert len(trainer.checkpoints) == 3

    def test_evaluated_structures_survive_the_retry(self, run_harness):
        """Calculator calls are the expensive part of the run; a rollback
        restores the model but must never throw evaluated structures away."""
        gd, state, trainer = run_harness(nan_iterations={1})
        gd.run(max_iterations=2)
        assert len(state["trained"]) == 3          # one failure, one retry
        assert len(gd.all_data) == state["sampled"]

    def test_the_run_stops_once_the_retries_are_exhausted(self, run_harness):
        gd, state, trainer = run_harness(
            nan_iterations=set(range(100)), max_nan_retries=2
        )
        gd.run(max_iterations=10)
        # The first failure plus two retries, then the run gives up.
        assert len(state["trained"]) == 3

    def test_the_retry_counter_resets_after_a_good_iteration(self, run_harness):
        gd, state, trainer = run_harness(
            nan_iterations={0, 2}, max_nan_retries=1
        )
        gd.run(max_iterations=3)
        # Each failure is followed by a successful retry, so the counter never
        # reaches the limit and all three iterations complete.
        assert len(state["trained"]) == 5

    def test_disabling_the_guard_lets_a_nan_run_continue(self, run_harness):
        gd, state, trainer = run_harness(
            nan_iterations=set(range(100)), nan_guard=False
        )
        gd.run(max_iterations=3)
        assert state["trained"] == [0, 1, 2]
