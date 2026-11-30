"""Tests for how GODiff drives oversample-then-select.

AGeDi's ``sample`` is patched out and featurisation/prediction are stubbed on
the GODiff instance, so these cover the GO-Diff side only: how big a pool is
generated, which structures reach the calculator, and when the loop stops.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.controllers import NoveltySelector, SampleController, TemperatureSchedule
from go_diff.go_diff import GODiff


def _make_atoms(energy: float, n: int = 3):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator as SPC

    atoms = Atoms("H" * n, positions=np.random.rand(n, 3) * 5)
    atoms.calc = SPC(atoms, energy=energy, forces=np.zeros((n, 3)))
    return atoms


class _Calculator:
    """A calculator whose energy is carried by the structure's ``tag``.

    Sampled structures are tagged with their index in the pool, which lets a
    test assert exactly which candidates the calculator was asked about.
    """

    def __init__(self, energies: dict[int, float]) -> None:
        self.energies = energies
        self.seen: list[int] = []

    def _tag(self, atoms) -> int:
        return int(atoms.info["tag"])

    def get_potential_energy(self, atoms=None, **kwargs):
        tag = self._tag(atoms)
        self.seen.append(tag)
        return self.energies[tag]

    def get_forces(self, atoms=None, **kwargs):
        return np.zeros((len(atoms), 3))

    def get_property(self, name, atoms=None, **kwargs):
        if name == "energy":
            return self.get_potential_energy(atoms)
        if name == "forces":
            return self.get_forces(atoms)
        raise NotImplementedError(name)

    # ASE calls these when a calculator is attached to an Atoms object.
    def calculate(self, *args, **kwargs):
        pass

    def check_state(self, *args, **kwargs):
        return []


def _make_godiff(**kwargs) -> GODiff:
    defaults = dict(
        # A flat landscape unless a test says otherwise: identical energies
        # make the ESS equal the sample count, which keeps the stopping
        # condition predictable.
        calculator=_Calculator({i: -1.0 for i in range(4096)}),
        diffusion=MagicMock(),
        temperature_schedule=TemperatureSchedule(k=1.0, fast=0.5, slow=0.9),
        sample_controller=SampleController(initial_N=4, max_N=8, target_ess=2),
        sample_batch_size=4,
        # The default MinDistFilter would reject randomly-placed test atoms at
        # an unpredictable rate; the one test that cares supplies its own.
        after_sample_filters=[],
        # The energy-window guard is on by default; these tests exercise other
        # behaviour on synthetic energy ranges it would otherwise trim.
        energy_window=None,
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
        n = kwargs["n_samples"]
        out = []
        for i in range(n):
            atoms = _make_atoms(0.0)
            atoms.info["tag"] = i
            out.append(atoms)
        return out

    monkeypatch.setattr("go_diff.go_diff.sample", _fake_sample)
    return calls


def _stub_model(gd, *, features, energies=None):
    """Replace GODiff's AGeDi-backed featuriser and regressor with fixtures.

    *features* maps a structure's tag to its feature vector; buffer structures
    (which carry no tag) are placed at the origin.
    """

    def _featurise(structures):
        if not structures:
            return None
        return np.array(
            [features[s.info.get("tag", "buffer")] for s in structures], dtype=float
        )

    def _predict(structures):
        if energies is None or not structures:
            return None
        return np.array([energies[s.info["tag"]] for s in structures], dtype=float)

    gd.featurise = _featurise
    gd.predict_energies = _predict
    return gd


# ---------------------------------------------------------------------------
# Pool generation
# ---------------------------------------------------------------------------


def test_pool_is_generated_at_the_selectors_size_and_batch_size(captured):
    """One big call, not many small ones: n_samples and batch_size are set."""
    gd = _make_godiff(
        novelty_selector=NoveltySelector(n_candidates=32, candidate_batch_size=8)
    )
    _stub_model(gd, features={i: np.eye(32)[i] for i in range(32)})

    gd._collect_by_selection(iteration=1, current_temperature=1.0, exclude_keys=None)

    assert len(captured) == 1
    assert captured[0]["n_samples"] == 32
    assert captured[0]["batch_size"] == 8


def test_pool_defaults_are_1000_and_256(captured):
    gd = _make_godiff(novelty_selector=NoveltySelector())
    _stub_model(gd, features={i: np.eye(1000)[i] for i in range(1000)})

    gd._collect_by_selection(iteration=1, current_temperature=1.0, exclude_keys=None)

    assert captured[0]["n_samples"] == 1000
    assert captured[0]["batch_size"] == 256


def test_only_the_selected_few_reach_the_calculator(captured):
    """The whole point: 32 generated, a handful evaluated."""
    calc = _Calculator({i: -float(i) for i in range(32)})
    gd = _make_godiff(
        calculator=calc,
        novelty_selector=NoveltySelector(n_candidates=32, energy_penalty=0.0),
        sample_batch_size=4,
    )
    _stub_model(
        gd,
        features={i: np.eye(32)[i] for i in range(32)},
        energies={i: -float(i) for i in range(32)},
    )

    data, _ = gd._collect_by_selection(
        iteration=1, current_temperature=1.0, exclude_keys=None
    )

    assert len(calc.seen) < 32
    # With no penalty, the lowest predicted energies are the ones evaluated.
    assert set(calc.seen[:4]) == {31, 30, 29, 28}
    assert len(data) == len(calc.seen)


# ---------------------------------------------------------------------------
# The ESS stopping condition
# ---------------------------------------------------------------------------


def test_selection_continues_until_the_ess_target_is_met(captured):
    """Rounds keep drawing from the same pool until the controller is happy."""
    # Identical energies give ESS == n, so the target of 6 needs 6 structures
    # and two rounds of 4.
    calc = _Calculator({i: -1.0 for i in range(32)})
    gd = _make_godiff(
        calculator=calc,
        sample_controller=SampleController(initial_N=4, max_N=32, target_ess=6),
        sample_batch_size=4,
        novelty_selector=NoveltySelector(n_candidates=32),
    )
    _stub_model(gd, features={i: np.eye(32)[i] for i in range(32)})

    data, _ = gd._collect_by_selection(
        iteration=1, current_temperature=1.0, exclude_keys=None
    )

    assert len(data) == 8  # two rounds of four, ESS 8 >= 6
    # A single pool served both rounds: no second generation call.
    assert len(captured) == 1


def test_max_N_caps_the_number_evaluated(captured):
    """A pool that never satisfies the ESS target still stops at max_N."""
    # Energies spread wide enough that ESS stays below the target.
    calc = _Calculator({i: -100.0 * i for i in range(64)})
    gd = _make_godiff(
        calculator=calc,
        sample_controller=SampleController(initial_N=4, max_N=6, target_ess=1000),
        sample_batch_size=4,
        novelty_selector=NoveltySelector(n_candidates=64),
    )
    _stub_model(gd, features={i: np.eye(64)[i] for i in range(64)})

    data, _ = gd._collect_by_selection(
        iteration=1, current_temperature=1.0, exclude_keys=None
    )

    assert len(data) == 6


def test_pool_is_refilled_when_exhausted(captured):
    """Running out of candidates triggers a new pool, up to max_refills."""
    calc = _Calculator({i: -100.0 * i for i in range(64)})
    gd = _make_godiff(
        calculator=calc,
        sample_controller=SampleController(initial_N=4, max_N=64, target_ess=1000),
        sample_batch_size=4,
        novelty_selector=NoveltySelector(n_candidates=4, max_refills=2),
    )
    _stub_model(gd, features={i: np.eye(4)[i] for i in range(4)})

    data, _ = gd._collect_by_selection(
        iteration=1, current_temperature=1.0, exclude_keys=None
    )

    # One initial pool plus two refills, four structures each.
    assert len(captured) == 3
    assert len(data) == 12


# ---------------------------------------------------------------------------
# The reference set
# ---------------------------------------------------------------------------


def test_the_buffer_is_the_starting_reference_set(captured):
    """Candidates identical to buffer structures are avoided."""
    calc = _Calculator({i: -1.0 for i in range(4)})
    gd = _make_godiff(
        calculator=calc,
        sample_controller=SampleController(initial_N=2, max_N=2, target_ess=2),
        sample_batch_size=2,
        novelty_selector=NoveltySelector(n_candidates=4, sigma=0.5),
    )
    gd.buffer = [_make_atoms(-1.0), _make_atoms(-1.0)]

    # Candidates 0 and 1 sit exactly on the two buffer structures; 2 and 3 are
    # orthogonal to everything.
    basis = np.eye(4)
    features = {0: basis[0], 1: basis[1], 2: basis[2], 3: basis[3]}

    def _featurise(structures):
        if not structures:
            return None
        if structures is gd.buffer:
            return np.array([basis[0], basis[1]])
        return np.array([features[s.info["tag"]] for s in structures])

    gd.featurise = _featurise
    gd.predict_energies = lambda structures: None

    gd._collect_by_selection(iteration=1, current_temperature=1.0, exclude_keys=None)

    assert sorted(calc.seen) == [2, 3]


def test_picks_join_the_reference_set_across_rounds(captured):
    """Round two must not re-pick near-duplicates of round one.

    Selection already spreads picks within a round; this covers the handoff
    between rounds, where the penalty has to survive in the reference set
    rather than being rebuilt from the (unchanged) buffer.
    """
    calc = _Calculator({i: -1.0 for i in range(4)})
    gd = _make_godiff(
        calculator=calc,
        sample_controller=SampleController(initial_N=2, max_N=4, target_ess=4),
        sample_batch_size=2,
        novelty_selector=NoveltySelector(n_candidates=4, sigma=0.5),
    )
    _stub_model(gd, features={i: np.eye(4)[i] for i in range(4)})

    data, _ = gd._collect_by_selection(
        iteration=1, current_temperature=1.0, exclude_keys=None
    )

    # Two rounds of two, and no structure evaluated twice.
    assert len(data) == 4
    assert sorted(calc.seen) == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# Fallbacks and gating
# ---------------------------------------------------------------------------


def test_no_selector_keeps_the_direct_loop(captured, tmp_path):
    """Without a selector, sampling is unchanged: small batches, all evaluated."""
    gd = _make_godiff(sample_batch_size=4)

    gd.sample_stage(
        iteration=1, data_writer=MagicMock(), logdir=tmp_path, exclude_sample_keys=None
    )

    assert all(call["n_samples"] == 4 for call in captured)
    assert all("batch_size" not in call for call in captured)


def test_iteration_zero_skips_selection(captured, tmp_path):
    """The untrained score model's features carry no similarity information."""
    gd = _make_godiff(novelty_selector=NoveltySelector(n_candidates=1000))
    gd.featurise = MagicMock(side_effect=AssertionError("must not featurise"))

    gd.sample_stage(
        iteration=0, data_writer=MagicMock(), logdir=tmp_path, exclude_sample_keys=None
    )

    # Small direct batches, not a 1000-strong pool.
    assert all(call["n_samples"] == 4 for call in captured)


def test_selection_runs_from_iteration_one(captured, tmp_path):
    gd = _make_godiff(novelty_selector=NoveltySelector(n_candidates=16))
    _stub_model(gd, features={i: np.eye(16)[i] for i in range(16)})

    gd.sample_stage(
        iteration=1, data_writer=MagicMock(), logdir=tmp_path, exclude_sample_keys=None
    )

    assert captured[0]["n_samples"] == 16


def test_missing_regressor_falls_back_to_novelty_only(captured):
    """No predicted energies is a supported mode, not an error."""
    gd = _make_godiff(novelty_selector=NoveltySelector(n_candidates=8))
    gd.diffusion.regressor_model = None
    gd.featurise = lambda s: (
        None if not s else np.array([np.eye(8)[a.info["tag"]] for a in s])
    )

    data, _ = gd._collect_by_selection(
        iteration=1, current_temperature=1.0, exclude_keys=None
    )

    assert len(data) > 0


def test_predicted_energies_are_skipped_when_switched_off():
    gd = _make_godiff(
        novelty_selector=NoveltySelector(use_predicted_energy=False)
    )
    assert gd.predict_energies([_make_atoms(-1.0)]) is None


def test_predict_energies_returns_none_without_a_regressor():
    gd = _make_godiff(novelty_selector=NoveltySelector())
    gd.diffusion.regressor_model = None
    assert gd.predict_energies([_make_atoms(-1.0)]) is None


def test_predict_energies_returns_none_for_no_structures():
    gd = _make_godiff(novelty_selector=NoveltySelector())
    assert gd.predict_energies([]) is None


def test_featurise_returns_none_for_no_structures():
    gd = _make_godiff(novelty_selector=NoveltySelector())
    assert gd.featurise([]) is None


# ---------------------------------------------------------------------------
# Filtering and bookkeeping
# ---------------------------------------------------------------------------


def test_after_sample_filters_prune_the_pool_before_featurisation(captured):
    """Rejected candidates never cost a featurisation or a calculator call."""
    seen_by_featuriser = []
    calc = _Calculator({i: -1.0 for i in range(8)})
    gd = _make_godiff(
        calculator=calc,
        sample_controller=SampleController(initial_N=2, max_N=2, target_ess=2),
        sample_batch_size=2,
        novelty_selector=NoveltySelector(n_candidates=8),
        # Keep only even tags.
        after_sample_filters=[lambda a: a.info["tag"] % 2 == 0],
    )

    def _featurise(structures):
        if not structures:
            return None
        tags = [s.info["tag"] for s in structures]
        seen_by_featuriser.extend(tags)
        return np.array([np.eye(8)[t] for t in tags])

    gd.featurise = _featurise
    gd.predict_energies = lambda s: None

    gd._collect_by_selection(iteration=1, current_temperature=1.0, exclude_keys=None)

    assert seen_by_featuriser == [0, 2, 4, 6]
    assert all(tag % 2 == 0 for tag in calc.seen)


def test_stage_info_reports_the_pool_size(captured, tmp_path):
    """Logging can show how much oversampling bought."""
    gd = _make_godiff(novelty_selector=NoveltySelector(n_candidates=16))
    _stub_model(gd, features={i: np.eye(16)[i] for i in range(16)})

    info = gd.sample_stage(
        iteration=1, data_writer=MagicMock(), logdir=tmp_path, exclude_sample_keys=None
    )

    assert info["n_candidates"] == 16
    assert len(info["new_energies"]) < 16
    assert info["selection_wall_s"] >= 0.0


def test_direct_stage_still_reports_the_new_timing_keys(captured, tmp_path):
    """stage_info keys are the same shape with or without a selector."""
    gd = _make_godiff()

    info = gd.sample_stage(
        iteration=1, data_writer=MagicMock(), logdir=tmp_path, exclude_sample_keys=None
    )

    assert info["selection_wall_s"] == 0.0
    assert info["n_candidates"] == len(info["new_energies"])
