"""Tests for how GODiff drives BufferEvictionSchedule across a real (mocked)
run() loop: does update_buffer() actually exclude the most crowded fraction
of its candidate pool once stagnant, and does the safety guard (never evict
below the buffer's own target size) actually hold.

BufferEvictionSchedule's own escalate/reset/filter logic is unit-tested in
tests/test_buffer_eviction_schedule.py; these exercise the GODiff wiring.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.controllers import (
    BufferEvictionSchedule,
    SampleController,
    TemperatureSchedule,
)
from go_diff.go_diff import GODiff


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _crowded_features(n: int, dim: int = 4, seed: int = 0) -> np.ndarray:
    """A tight cluster of near-duplicate unit-norm features -- every point
    is roughly equally crowded, so eviction has an unambiguous pool to act
    on regardless of which structures happen to be in the buffer pool."""
    rng = np.random.default_rng(seed)
    return _unit(rng.normal(scale=0.01, size=(n, dim)) + np.array([1.0] + [0.0] * (dim - 1)))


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
def eviction_harness(tmp_path, monkeypatch):
    from go_diff import go_diff as go_diff_module

    trainer = _FakeTrainer(tmp_path)
    monkeypatch.setattr(go_diff_module, "create_trainer", lambda **kw: trainer)
    monkeypatch.setattr(go_diff_module, "create_dataset", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(go_diff_module, "GODiffLogger", MagicMock())
    monkeypatch.setattr(go_diff_module, "train", lambda diffusion, dataset, trainer_: None)

    def _build(energy_batches, **kwargs):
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
        gd.featurise = lambda structures: _crowded_features(len(structures))
        return gd, tmp_path

    return _build


# ---------------------------------------------------------------------------
# Construction: no special validation required (unlike buffer_weighting_schedule)
# ---------------------------------------------------------------------------


def test_no_schedule_is_the_default():
    gd = _make_godiff()
    assert gd.buffer_eviction_schedule is None


def test_accepted_without_buffer_weighting_configured():
    """Unlike buffer_weighting_schedule, this one resolves its own bandwidth
    and must not require buffer_weighting to be set."""
    gd = _make_godiff(buffer_eviction_schedule=BufferEvictionSchedule())
    assert gd.buffer_eviction_schedule is not None
    assert gd.buffer_weighting is None


# ---------------------------------------------------------------------------
# Escalation across a run() loop
# ---------------------------------------------------------------------------


def test_eviction_quantile_escalates_as_the_run_stagnates(eviction_harness):
    batches = [[-10.0] * 4 for _ in range(5)]
    gd, logdir = eviction_harness(
        batches,
        buffer_controller=None,  # defaults; small enough pools trigger fine
        buffer_eviction_schedule=BufferEvictionSchedule(
            patience=2, step=0.1, max_eviction_quantile=0.5
        ),
    )
    from go_diff.controllers import BufferController

    gd.buffer_controller = BufferController(
        initial_buffer_size=4, min_buffer_size=2, max_buffer_size=8
    )
    gd.run(max_iterations=5)

    # it0 seeds (0.0); it1 stagnant 1/2 (0.0); it2 stagnant 2/2 -> 0.1;
    # it3 stagnant 1/2 (0.1); it4 stagnant 2/2 -> 0.2.
    assert gd.buffer_eviction_schedule.eviction_quantile == pytest.approx(0.2)


def test_eviction_quantile_resets_on_improvement(eviction_harness):
    from go_diff.controllers import BufferController

    batches = [[-10.0] * 4 for _ in range(5)] + [[-20.0] * 4]
    gd, logdir = eviction_harness(
        batches,
        buffer_eviction_schedule=BufferEvictionSchedule(
            patience=2, step=0.1, max_eviction_quantile=0.5
        ),
    )
    gd.buffer_controller = BufferController(
        initial_buffer_size=4, min_buffer_size=2, max_buffer_size=8
    )
    gd.run(max_iterations=6)

    assert gd.buffer_eviction_schedule.eviction_quantile == pytest.approx(0.0)


def test_eviction_quantile_reaches_metrics_jsonl(eviction_harness):
    from go_diff.controllers import BufferController

    batches = [[-10.0] * 4 for _ in range(4)]
    gd, logdir = eviction_harness(
        batches,
        buffer_eviction_schedule=BufferEvictionSchedule(
            patience=2, step=0.1, max_eviction_quantile=0.5
        ),
    )
    gd.buffer_controller = BufferController(
        initial_buffer_size=4, min_buffer_size=2, max_buffer_size=8
    )
    gd.run(max_iterations=4)

    rows = {
        row["iter"]: row
        for row in (
            json.loads(line)
            for line in (logdir / "metrics.jsonl").read_text().strip().splitlines()
        )
    }
    assert rows[0]["eviction_quantile"] == pytest.approx(0.0)
    assert rows[2]["eviction_quantile"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Safety guard: never evict below the buffer's own target size
# ---------------------------------------------------------------------------


def test_eviction_never_starves_the_buffer_below_its_target_size(eviction_harness):
    """A fixed buffer target of 16 against an eviction quantile that
    escalates to 0.9: evicting 90% of a 20-structure pool would leave only
    2 candidates, well below the buffer's own target -- the guard must skip
    eviction for that draw rather than starve the buffer, so it still ends
    up at its full target size of 16, not the ~2 unguarded eviction would
    produce."""
    from go_diff.controllers import BufferController

    batches = [[-10.0] * 4 for _ in range(5)]
    gd, logdir = eviction_harness(
        batches,
        buffer_eviction_schedule=BufferEvictionSchedule(
            patience=1, step=0.5, max_eviction_quantile=0.9
        ),
    )
    gd.buffer_controller = BufferController(
        initial_buffer_size=16, min_buffer_size=16, max_buffer_size=16
    )
    gd.run(max_iterations=5)

    assert len(gd.all_data) == 20  # 5 iterations * 4 structures
    assert len(gd.buffer) == 16  # capped at the buffer's own target, not starved


def test_all_data_is_never_touched_by_eviction(eviction_harness):
    from go_diff.controllers import BufferController

    batches = [[-10.0] * 4 for _ in range(5)]
    gd, logdir = eviction_harness(
        batches,
        buffer_eviction_schedule=BufferEvictionSchedule(
            patience=1, step=0.3, max_eviction_quantile=0.5
        ),
    )
    gd.buffer_controller = BufferController(
        initial_buffer_size=4, min_buffer_size=2, max_buffer_size=8
    )
    gd.run(max_iterations=5)

    assert len(gd.all_data) == 20  # 5 iterations * 4 structures, nothing lost
