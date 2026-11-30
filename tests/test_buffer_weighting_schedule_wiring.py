"""Tests for how GODiff drives NoveltyWeighting.alpha via
BufferWeightingSchedule across a real (mocked) run() loop.

BufferWeightingSchedule's own escalate/reset logic is unit-tested in
tests/test_buffer_weighting_schedule.py; these tests instead exercise the
GODiff-level wiring -- construction-time validation, and whether
sample_stage() actually pushes the schedule's resolved alpha into
buffer_weighting.alpha (and, from there, into metrics.jsonl) once per
iteration, as the run's best-so-far stagnates and then improves.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.controllers import (
    BufferWeightingSchedule,
    NoveltyWeighting,
    SampleController,
    TemperatureSchedule,
)
from go_diff.go_diff import GODiff


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _random_unit_features(n: int, dim: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _unit(rng.normal(size=(n, dim)))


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
        # max_N == the fake sample's own batch size guarantees exactly one
        # sample() call per iteration (continue_sampling stops the moment
        # len(energies) >= max_N), so energy_batches[i] maps 1:1 to
        # iteration i regardless of ESS/temperature.
        sample_controller=SampleController(initial_N=4, max_N=4, target_ess=2),
        energy_window=None,
        after_sample_filters=[],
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
def weighting_harness(tmp_path, monkeypatch):
    from go_diff import go_diff as go_diff_module

    trainer = _FakeTrainer(tmp_path)
    monkeypatch.setattr(go_diff_module, "create_trainer", lambda **kw: trainer)
    monkeypatch.setattr(go_diff_module, "create_dataset", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(go_diff_module, "GODiffLogger", MagicMock())
    monkeypatch.setattr(go_diff_module, "train", lambda diffusion, dataset, trainer_: None)

    def _build(energy_batches, **kwargs):
        """energy_batches[i] is the list of energies sample() returns on its
        i-th call (one call per iteration, see _make_godiff's sample_controller).
        The last batch repeats for any iteration beyond len(energy_batches)."""
        state = {"i": 0}

        def _fake_sample(self, **kw):
            i = min(state["i"], len(energy_batches) - 1)
            state["i"] += 1
            return [_make_atoms(e) for e in energy_batches[i]]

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
        # Bypass real AGeDi feature extraction -- same technique as
        # test_buffer_weighting.py's GODiff-level tests.
        gd.featurise = lambda structures: _random_unit_features(len(structures))
        return gd, tmp_path

    return _build


# ---------------------------------------------------------------------------
# Construction-time validation
# ---------------------------------------------------------------------------


def test_schedule_without_buffer_weighting_is_rejected():
    with pytest.raises(ValueError):
        _make_godiff(buffer_weighting_schedule=BufferWeightingSchedule())


def test_schedule_with_buffer_weighting_is_accepted():
    gd = _make_godiff(
        buffer_weighting=NoveltyWeighting(alpha=1.0),
        buffer_weighting_schedule=BufferWeightingSchedule(base_alpha=1.0),
    )
    assert gd.buffer_weighting_schedule is not None


def test_no_schedule_is_the_default():
    gd = _make_godiff(buffer_weighting=NoveltyWeighting(alpha=1.0))
    assert gd.buffer_weighting_schedule is None


# ---------------------------------------------------------------------------
# Escalation / reset across a run() loop
# ---------------------------------------------------------------------------


def test_alpha_stays_at_base_without_a_schedule(weighting_harness):
    """No buffer_weighting_schedule configured -> alpha never moves, no
    matter how long the run stagnates."""
    batches = [[-10.0] * 4 for _ in range(6)]
    gd, logdir = weighting_harness(
        batches,
        buffer_weighting=NoveltyWeighting(alpha=1.0),
    )
    gd.run(max_iterations=6)

    assert gd.buffer_weighting.alpha == 1.0


def test_alpha_escalates_as_the_run_stagnates(weighting_harness):
    """Every batch reports the same best energy after iteration 0, so
    iterations 1+ are all stagnant."""
    batches = [[-10.0] * 4 for _ in range(5)]
    gd, logdir = weighting_harness(
        batches,
        buffer_weighting=NoveltyWeighting(alpha=1.0),
        buffer_weighting_schedule=BufferWeightingSchedule(
            base_alpha=1.0, patience=2, step=1.0, max_alpha=4.0
        ),
    )
    gd.run(max_iterations=5)

    # it0 seeds best_so_far (alpha=1.0); it1 stagnant 1/2 (alpha=1.0);
    # it2 stagnant 2/2 -> escalates to 2.0; it3 stagnant 1/2 (alpha=2.0);
    # it4 stagnant 2/2 -> escalates to 3.0.
    assert gd.buffer_weighting.alpha == pytest.approx(3.0)
    assert gd.buffer_weighting_schedule.alpha == pytest.approx(3.0)


def test_alpha_resets_to_base_once_the_run_improves_again(weighting_harness):
    """After escalating during a stagnant stretch, a genuinely better
    structure must drop alpha straight back to base_alpha.

    run() restarts its own outer-loop counter from 0 on every call (state
    like all_data/buffer_weighting_schedule persists on the GODiff instance,
    but the iteration index itself does not resume) -- so the stagnant and
    improved phases must be covered by one single run() call, not two.
    """
    batches = [[-10.0] * 4 for _ in range(5)] + [[-20.0] * 4]
    gd, logdir = weighting_harness(
        batches,
        buffer_weighting=NoveltyWeighting(alpha=1.0),
        buffer_weighting_schedule=BufferWeightingSchedule(
            base_alpha=1.0, patience=2, step=1.0, max_alpha=4.0
        ),
    )
    # it0 seed(1.0); it1 stagnant1(1.0); it2 stagnant2->escalate(2.0);
    # it3 stagnant1(2.0); it4 stagnant2->escalate(3.0); it5 improves->reset(1.0).
    gd.run(max_iterations=6)

    assert gd.buffer_weighting.alpha == pytest.approx(1.0)


def test_buffer_weighting_alpha_reaches_metrics_jsonl(weighting_harness):
    batches = [[-10.0] * 4 for _ in range(4)]
    gd, logdir = weighting_harness(
        batches,
        buffer_weighting=NoveltyWeighting(alpha=1.0),
        buffer_weighting_schedule=BufferWeightingSchedule(
            base_alpha=1.0, patience=2, step=1.0, max_alpha=4.0
        ),
    )
    gd.run(max_iterations=4)

    rows = {
        row["iter"]: row
        for row in (
            json.loads(line)
            for line in (logdir / "metrics.jsonl").read_text().strip().splitlines()
        )
    }
    assert rows[0]["buffer_weighting_alpha"] == pytest.approx(1.0)
    assert rows[2]["buffer_weighting_alpha"] == pytest.approx(2.0)


def test_buffer_weighting_alpha_reaches_metrics_jsonl_without_schedule(weighting_harness):
    """buffer_weighting_alpha must be logged even with no buffer_weighting_schedule:
    that escalation is optional, but the metric previously only got set inside its
    branch, so a static NoveltyWeighting(alpha=...) alone left it null forever."""
    batches = [[-10.0] * 4 for _ in range(4)]
    gd, logdir = weighting_harness(
        batches,
        buffer_weighting=NoveltyWeighting(alpha=1.0),
    )
    gd.run(max_iterations=4)

    rows = [
        json.loads(line)
        for line in (logdir / "metrics.jsonl").read_text().strip().splitlines()
    ]
    assert all(row["buffer_weighting_alpha"] == pytest.approx(1.0) for row in rows)
