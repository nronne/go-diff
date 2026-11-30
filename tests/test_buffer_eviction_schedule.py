"""Tests for BufferEvictionSchedule: stagnation-triggered hard exclusion of
the most crowded fraction of a candidate pool."""

from __future__ import annotations

import numpy as np
import pytest

from go_diff.controllers import BufferEvictionSchedule


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patience": 0},
        {"patience": -1},
        {"step": 0.0},
        {"step": -0.1},
        {"max_eviction_quantile": 0.0},
        {"max_eviction_quantile": 1.0},
        {"max_eviction_quantile": 1.5},
        {"sigma": 0.0},
        {"sigma": -1.0},
        {"sigma": "bogus"},
        {"sigma_k": 0},
    ],
)
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        BufferEvictionSchedule(**kwargs)


# ---------------------------------------------------------------------------
# get_eviction_quantile: escalation dynamics (mirrors BufferWeightingSchedule)
# ---------------------------------------------------------------------------


def test_starts_at_zero():
    sched = BufferEvictionSchedule()
    assert sched.eviction_quantile == 0.0


def test_unchanged_with_no_data():
    sched = BufferEvictionSchedule()
    assert sched.get_eviction_quantile(None) == 0.0


def test_stays_at_zero_while_improving():
    sched = BufferEvictionSchedule(patience=2)
    for e in [-1.0, -2.0, -3.0, -4.0, -5.0]:
        assert sched.get_eviction_quantile(e) == 0.0


def test_escalates_after_patience_exhausted():
    sched = BufferEvictionSchedule(patience=3, step=0.1, max_eviction_quantile=0.5)

    assert sched.get_eviction_quantile(-10.0) == 0.0
    for _ in range(2):
        assert sched.get_eviction_quantile(-10.0) == 0.0
    assert sched.get_eviction_quantile(-10.0) == pytest.approx(0.1)


def test_escalates_further_while_still_stuck():
    sched = BufferEvictionSchedule(patience=2, step=0.1, max_eviction_quantile=0.5)

    sched.get_eviction_quantile(-10.0)  # seed
    values = [sched.get_eviction_quantile(-10.0) for _ in range(6)]

    assert values == [
        pytest.approx(0.0),
        pytest.approx(0.1),
        pytest.approx(0.1),
        pytest.approx(0.2),
        pytest.approx(0.2),
        pytest.approx(0.3),
    ]


def test_resets_to_zero_on_improvement():
    sched = BufferEvictionSchedule(patience=2, step=0.1, max_eviction_quantile=0.5)

    sched.get_eviction_quantile(-10.0)
    sched.get_eviction_quantile(-10.0)
    q = sched.get_eviction_quantile(-10.0)
    assert q == pytest.approx(0.1)

    assert sched.get_eviction_quantile(-10.5) == 0.0
    assert sched.get_eviction_quantile(-10.5) == 0.0


def test_is_capped_at_max_eviction_quantile():
    sched = BufferEvictionSchedule(patience=1, step=0.2, max_eviction_quantile=0.3)

    sched.get_eviction_quantile(-10.0)
    values = [sched.get_eviction_quantile(-10.0) for _ in range(5)]

    assert max(values) == pytest.approx(0.3)
    assert values[-1] == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# filter()
# ---------------------------------------------------------------------------


def _spread_features(n: int, seed: int = 0) -> np.ndarray:
    """n well-separated unit-norm points, so density-ranking is unambiguous."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, 8)) * 10.0  # far apart before crowding one region
    return base / np.linalg.norm(base, axis=-1, keepdims=True)


def test_filter_is_a_noop_at_zero_quantile():
    sched = BufferEvictionSchedule()
    structures = list(range(10))  # plain ints stand in for Atoms; featurise unused
    assert sched.filter(structures, featurise=lambda s: None) is structures


def test_filter_is_a_noop_below_two_structures():
    sched = BufferEvictionSchedule(patience=1, step=1.0, max_eviction_quantile=0.9)
    sched.get_eviction_quantile(-10.0)
    sched.get_eviction_quantile(-10.0)  # escalate to > 0

    for structures in ([], [0]):
        assert sched.filter(structures, featurise=lambda s: None) is structures


def test_filter_excludes_the_most_crowded_fraction():
    """A tight cluster of duplicates plus one isolated point: eviction at
    50% must drop members of the crowded cluster, not the isolated point."""
    sched = BufferEvictionSchedule(sigma=0.5)
    sched.eviction_quantile = 0.5  # set directly, bypassing the stagnation ramp

    rng = np.random.default_rng(0)
    crowded = rng.normal(scale=0.01, size=(9, 4))
    crowded = crowded / np.linalg.norm(crowded, axis=-1, keepdims=True)
    isolated = np.array([[10.0, 0.0, 0.0, 0.0]])
    features = np.concatenate([crowded, isolated], axis=0)
    structures = list(range(10))  # index 9 is the isolated one

    kept = sched.filter(structures, featurise=lambda s: features)

    assert 9 in kept  # the isolated point must survive
    assert len(kept) == 5  # round(10 * (1 - 0.5))


def test_filter_preserves_original_order():
    sched = BufferEvictionSchedule(sigma=0.5)
    sched.eviction_quantile = 0.3

    features = _spread_features(10)
    structures = list(range(10))

    kept = sched.filter(structures, featurise=lambda s: features)
    assert kept == sorted(kept)


def test_filter_always_keeps_at_least_one():
    sched = BufferEvictionSchedule(sigma=0.5)
    sched.eviction_quantile = 0.99  # would round to 0 kept without the floor

    features = _spread_features(3)
    structures = list(range(3))

    kept = sched.filter(structures, featurise=lambda s: features)
    assert len(kept) >= 1
