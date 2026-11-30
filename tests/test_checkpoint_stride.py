"""Tests for GODiff's strided checkpoint retention (checkpoint_every).

The point of a per-iteration checkpoint is transferability: coming back and
reloading the model as it was at an earlier iteration/temperature. Keeping
only the most recent N would defeat that, so checkpoint_every writes on a
stride and never deletes anything -- these tests pin both halves of that
guarantee.
"""

from __future__ import annotations

import json
from pathlib import Path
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
        energy_window=None,
        after_sample_filters=[],
    )
    defaults.update(kwargs)
    gd = GODiff(**defaults)
    gd.temperature_schedule.temperature = 1.0
    return gd


class _FakeTrainer:
    def __init__(self, log_dir) -> None:
        self.log_dir = str(log_dir)
        self.logger = MagicMock()
        self.optimizers = []
        self.checkpoints: list[str] = []

    def save_checkpoint(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-checkpoint")
        self.checkpoints.append(str(path))


@pytest.fixture
def stride_harness(tmp_path, monkeypatch):
    from go_diff import go_diff as go_diff_module

    trainer = _FakeTrainer(tmp_path)
    monkeypatch.setattr(go_diff_module, "create_trainer", lambda **kw: trainer)
    monkeypatch.setattr(go_diff_module, "create_dataset", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(go_diff_module, "GODiffLogger", MagicMock())

    def _build(**kwargs):
        state = {"sampled": 0}
        energies = (-10.0, -11.0, -12.0, -13.0)

        def _fake_sample(self, **kw):
            batch = [energies[(state["sampled"] + i) % 4] for i in range(4)]
            state["sampled"] += 4
            return [_make_atoms(e) for e in batch]

        def _fake_evaluate(self, atoms_list, iteration=None):
            return atoms_list

        def _fake_train(diffusion, dataset, trainer_):
            pass

        monkeypatch.setattr(go_diff_module.GODiff, "sample", _fake_sample)
        monkeypatch.setattr(go_diff_module.GODiff, "evaluate", _fake_evaluate)
        monkeypatch.setattr(go_diff_module, "train", _fake_train)

        gd = _make_godiff(**kwargs)
        gd.temperature_schedule.temperature = None
        gd.diffusion = MagicMock()
        gd.diffusion.to = lambda device: None
        gd.diffusion.state_dict = lambda: {"w": 1.0}
        gd.diffusion.load_state_dict = lambda sd: None
        return gd, trainer, tmp_path

    return _build


def _checkpointed_iterations(logdir: Path) -> list[int]:
    return sorted(
        int(p.parent.name.split("_")[1])
        for p in logdir.glob("iter_*/model.ckpt")
    )


class TestStride:
    def test_checkpoint_every_3_keeps_every_third_iteration(self, stride_harness):
        gd, trainer, logdir = stride_harness(checkpoint_every=3)
        gd.run(max_iterations=10)

        assert _checkpointed_iterations(logdir) == [0, 3, 6, 9]

    def test_iteration_zero_is_always_checkpointed(self, stride_harness):
        gd, trainer, logdir = stride_harness(checkpoint_every=5)
        gd.run(max_iterations=1)

        assert (logdir / "iter_0000" / "model.ckpt").exists()

    def test_checkpoint_every_1_writes_every_iteration(self, stride_harness):
        gd, trainer, logdir = stride_harness(checkpoint_every=1)
        gd.run(max_iterations=4)

        assert _checkpointed_iterations(logdir) == [0, 1, 2, 3]

    def test_checkpoint_every_0_writes_none(self, stride_harness):
        gd, trainer, logdir = stride_harness(checkpoint_every=0)
        gd.run(max_iterations=4)

        assert _checkpointed_iterations(logdir) == []

    def test_checkpoint_every_none_writes_none(self, stride_harness):
        gd, trainer, logdir = stride_harness(checkpoint_every=None)
        gd.run(max_iterations=4)

        assert _checkpointed_iterations(logdir) == []

    def test_non_checkpointed_iterations_still_have_their_other_files(self, stride_harness):
        """Skipping the checkpoint must not skip the rest of the iteration dir."""
        gd, trainer, logdir = stride_harness(checkpoint_every=3)
        gd.run(max_iterations=4)

        for i in range(4):
            iter_dir = logdir / f"iter_{i:04d}"
            assert (iter_dir / "samples.traj").exists()
            assert (iter_dir / "buffer.traj").exists()
            assert (iter_dir / "summary.txt").exists()

    def test_nothing_is_ever_deleted(self, stride_harness):
        gd, trainer, logdir = stride_harness(checkpoint_every=3)
        gd.run(max_iterations=4)
        assert (logdir / "iter_0000" / "model.ckpt").exists()
        assert (logdir / "iter_0003" / "model.ckpt").exists()

        gd.run(max_iterations=10)  # a further, independent run instance
        assert (logdir / "iter_0000" / "model.ckpt").exists()
        assert (logdir / "iter_0003" / "model.ckpt").exists()


class TestMetricsCheckpointField:
    def test_kept_checkpoints_are_flagged_true_in_metrics_jsonl(self, stride_harness):
        gd, trainer, logdir = stride_harness(checkpoint_every=3)
        gd.run(max_iterations=4)

        rows = {
            row["iter"]: row
            for row in (
                json.loads(line)
                for line in (logdir / "metrics.jsonl").read_text().strip().splitlines()
            )
        }
        assert rows[0]["checkpoint"] is True
        assert rows[1]["checkpoint"] is False
        assert rows[2]["checkpoint"] is False
        assert rows[3]["checkpoint"] is True

    def test_a_kept_checkpoints_temperature_is_recoverable_from_metrics(
        self, stride_harness
    ):
        """The point of the field: finding a checkpoint's temperature
        without decoding it from a rounded filename."""
        gd, trainer, logdir = stride_harness(checkpoint_every=3)
        gd.run(max_iterations=4)

        rows = [
            json.loads(line)
            for line in (logdir / "metrics.jsonl").read_text().strip().splitlines()
        ]
        checkpointed_temperatures = {
            row["iter"]: row["T"] for row in rows if row["checkpoint"]
        }
        assert set(checkpointed_temperatures) == {0, 3}
        assert all(t is not None for t in checkpointed_temperatures.values())
