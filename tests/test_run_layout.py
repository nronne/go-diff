"""Tests for GODiff.run()'s per-iteration directory layout and run-level
artefacts (progress.md, metrics.jsonl, config.yaml, best.traj).

Drives run() end-to-end against a tmp_path logdir with AGeDi (sample,
evaluate, train, create_dataset) and the Lightning trainer stubbed out --
the same pattern tests/test_nan_guard.py uses for its rollback tests --
except here save_trajectory and Trajectory are left real, so the directory
tree this test inspects is what a real run would actually produce.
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
    """Stand-in for a Lightning Trainer that writes real (tiny) checkpoint files."""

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
def layout_harness(tmp_path, monkeypatch):
    """Drive GODiff.run() for real, except for AGeDi/Lightning themselves."""
    from go_diff import go_diff as go_diff_module

    trainer = _FakeTrainer(tmp_path)
    monkeypatch.setattr(go_diff_module, "create_trainer", lambda **kw: trainer)
    monkeypatch.setattr(go_diff_module, "create_dataset", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(go_diff_module, "GODiffLogger", MagicMock())

    def _build(n_new_per_iter=4, energies=(-10.0, -11.0, -12.0, -13.0), **kwargs):
        state = {"sampled": 0}

        def _fake_sample(self, **kw):
            batch = [
                energies[(state["sampled"] + i) % len(energies)]
                for i in range(n_new_per_iter)
            ]
            state["sampled"] += n_new_per_iter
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


class TestIterationDirectories:
    def test_an_iteration_directory_exists_per_iteration(self, layout_harness):
        gd, trainer, logdir = layout_harness()
        gd.run(max_iterations=3)

        for i in range(3):
            assert (logdir / f"iter_{i:04d}").is_dir()

    def test_each_iteration_dir_has_trajectories_and_summary(self, layout_harness):
        gd, trainer, logdir = layout_harness()
        gd.run(max_iterations=2)

        for i in range(2):
            iter_dir = logdir / f"iter_{i:04d}"
            assert (iter_dir / "samples.traj").exists()
            assert (iter_dir / "buffer.traj").exists()
            assert (iter_dir / "summary.txt").exists()
            assert (iter_dir / "summary.txt").read_text().strip() != ""

    def test_top_level_artefacts_are_unaffected(self, layout_harness):
        # last_good_state.pt is intentionally not checked here: conftest.py
        # stubs torch.save as a no-op for the whole suite, so it is only
        # ever a real file outside these tests.
        gd, trainer, logdir = layout_harness()
        gd.run(max_iterations=2)

        assert (logdir / "all_data.traj").exists()
        assert str(logdir / "final_model.ckpt") == trainer.checkpoints[-1]


class TestRunReportArtefacts:
    def test_progress_md_has_one_row_per_iteration(self, layout_harness):
        gd, trainer, logdir = layout_harness()
        gd.run(max_iterations=3)

        text = (logdir / "progress.md").read_text()
        for i in range(3):
            assert f"| {i} |" in text
        assert "best so far" in text

    def test_metrics_jsonl_has_one_object_per_iteration(self, layout_harness):
        gd, trainer, logdir = layout_harness()
        gd.run(max_iterations=3)

        lines = (logdir / "metrics.jsonl").read_text().strip().splitlines()
        assert len(lines) == 3
        rows = [json.loads(line) for line in lines]
        assert [row["iter"] for row in rows] == [0, 1, 2]
        # Every row must be valid JSON with the fields record_iteration sets.
        for row in rows:
            assert "T" in row
            assert "best_E" in row
            assert "checkpoint" in row

    def test_config_yaml_is_written_once_and_is_parseable(self, layout_harness):
        import yaml

        gd, trainer, logdir = layout_harness()
        gd.run(max_iterations=2)

        config = yaml.safe_load((logdir / "config.yaml").read_text())
        assert "sample_controller" in config
        assert "temperature_schedule" in config

    def test_best_traj_has_one_frame_per_iteration(self, layout_harness):
        from ase.io import Trajectory

        gd, trainer, logdir = layout_harness()
        gd.run(max_iterations=3)

        traj = Trajectory(str(logdir / "best.traj"))
        assert len(traj) == 3

    def test_metrics_jsonl_best_energy_only_improves(self, layout_harness):
        gd, trainer, logdir = layout_harness()
        gd.run(max_iterations=3)

        rows = [
            json.loads(line)
            for line in (logdir / "metrics.jsonl").read_text().strip().splitlines()
        ]
        bests = [row["best_E"] for row in rows]
        # Monotonically non-increasing: the best energy can only get lower
        # (or stay the same) as more iterations accumulate.
        for a, b in zip(bests, bests[1:]):
            assert b <= a + 1e-9
