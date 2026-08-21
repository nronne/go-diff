"""Tests for the quality-diversity selector itself.

These exercise the pure-numpy acquisition in
:class:`~go_diff.controllers.NoveltySelector`: no AGeDi, no diffusion model,
just features and predicted energies in and indices out.
"""

from __future__ import annotations

import numpy as np
import pytest

from go_diff.controllers import NoveltySelector


def _unit(vectors) -> np.ndarray:
    """Row-normalise, matching the unit-norm features AGeDi produces."""
    v = np.asarray(vectors, dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_candidates": 0},
        {"candidate_batch_size": 0},
        {"sigma": 0.0},
        {"sigma": -1.0},
        {"sigma": "bogus"},
        {"sigma_k": 0},
        {"energy_penalty": -0.5},
        {"pool": "max"},
        {"max_refills": -1},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        NoveltySelector(**kwargs)


def test_defaults_match_the_documented_pool():
    selector = NoveltySelector()
    assert selector.n_candidates == 1000
    assert selector.candidate_batch_size == 256


# ---------------------------------------------------------------------------
# Bandwidth resolution ("median" / "knn" sigma)
# ---------------------------------------------------------------------------


def test_resolve_sigma_matches_the_shared_geometry_module():
    from go_diff.controllers.geometry import resolve_sigma as _resolve

    features = _unit(np.random.default_rng(6).normal(size=(10, 3)))
    for sigma in [0.3, "median", "knn"]:
        selector = NoveltySelector(sigma=sigma, sigma_k=4)
        assert selector.resolve_sigma(features) == pytest.approx(
            _resolve(sigma, features, sigma_k=4)
        )


def test_crowding_accepts_a_precomputed_sigma_override():
    selector = NoveltySelector(sigma=0.5)
    features = _unit([[1.0, 0.0], [0.0, 1.0]])
    reference = _unit([[1.0, 0.0]])

    default = selector.crowding(features, reference)
    explicit = selector.crowding(features, reference, sigma=0.5)
    other = selector.crowding(features, reference, sigma=0.1)

    np.testing.assert_allclose(default, explicit)
    assert not np.allclose(default, other)


@pytest.mark.parametrize("sigma", ["median", "knn"])
def test_select_runs_with_an_auto_resolved_bandwidth(sigma):
    """A smoke test that select() resolves sigma once and reuses it for both
    the initial crowding term and the incremental per-pick updates, rather
    than erroring or drifting between the two."""
    features = _unit(np.random.default_rng(5).normal(size=(12, 4)))
    selector = NoveltySelector(sigma=sigma, sigma_k=3, energy_penalty=0.0)

    picked = selector.select(features, k=4)

    assert len(picked) == 4
    assert len(set(picked)) == 4


# ---------------------------------------------------------------------------
# The energy term
# ---------------------------------------------------------------------------


def test_lowest_energy_wins_when_all_candidates_are_far_apart():
    """With no crowding to speak of, selection is a plain energy ranking."""
    # Four mutually orthogonal features: every pairwise distance is sqrt(2),
    # which at sigma=0.1 makes the Gaussian penalty vanish.
    features = np.eye(4)
    energies = [-1.0, -5.0, -3.0, -2.0]

    selector = NoveltySelector(sigma=0.1, energy_penalty=1.0)
    picked = selector.select(features, k=3, candidate_energies=energies)

    assert picked == [1, 2, 3]


def test_a_duplicate_is_skipped_for_a_worse_but_novel_candidate():
    """The penalty buys diversity at a bounded, stated cost in eV."""
    # Candidates 0 and 1 sit on top of each other; 2 is orthogonal to both.
    features = _unit([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    # Candidate 1 is the second-lowest in energy but a duplicate of 0.
    energies = [-5.0, -4.5, -4.0]

    # lambda = 1 eV: a coincident duplicate costs a full eV, more than the
    # 0.5 eV that candidate 1 is better than candidate 2 by.
    selector = NoveltySelector(sigma=0.5, energy_penalty=1.0)
    assert selector.select(features, k=2, candidate_energies=energies) == [0, 2]

    # lambda = 0.1 eV: the same duplicate is now cheap enough to accept.
    cheap = NoveltySelector(sigma=0.5, energy_penalty=0.1)
    assert cheap.select(features, k=2, candidate_energies=energies) == [0, 1]


def test_zero_penalty_reduces_to_top_k_by_energy():
    features = _unit([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    energies = [-5.0, -4.5, -4.0]

    selector = NoveltySelector(sigma=0.5, energy_penalty=0.0)
    assert selector.select(features, k=2, candidate_energies=energies) == [0, 1]


# ---------------------------------------------------------------------------
# The diversity term
# ---------------------------------------------------------------------------


def test_picks_are_spread_out_without_energies():
    """No regressor means pure farthest-point selection."""
    # Two tight clusters of two.  A diverse pick takes one from each.
    features = _unit(
        [[1.0, 0.02], [1.0, 0.0], [0.0, 1.0], [0.02, 1.0]]
    )

    selector = NoveltySelector(sigma=0.5)
    picked = selector.select(features, k=2)

    assert sorted(picked) in ([0, 2], [0, 3], [1, 2], [1, 3])


def test_reference_features_push_selection_away_from_the_buffer():
    """A candidate identical to a buffer structure is avoided."""
    features = _unit([[1.0, 0.0], [0.0, 1.0]])
    # The buffer already contains something identical to candidate 0.
    reference = _unit([[1.0, 0.0]])
    # Candidate 0 is lower in energy, but only slightly.
    energies = [-1.2, -1.0]

    selector = NoveltySelector(sigma=0.5, energy_penalty=1.0)
    assert selector.select(
        features, k=1, reference_features=reference, candidate_energies=energies
    ) == [1]

    # Without the buffer term the energy ranking stands.
    assert selector.select(features, k=1, candidate_energies=energies) == [0]


def test_second_pick_sees_the_first_picks_penalty():
    """Local penalization: picks repel each other, not just the buffer."""
    # 0 and 1 are near-identical; 2 is far from both.  Energies favour 0
    # then 1, so plain top-k would return the duplicate pair.
    features = _unit([[1.0, 0.01], [1.0, 0.0], [0.0, 1.0]])
    energies = [-3.0, -2.9, -2.0]

    selector = NoveltySelector(sigma=0.5, energy_penalty=1.0)
    assert selector.select(features, k=2, candidate_energies=energies) == [0, 2]


def test_crowding_is_zero_without_references():
    selector = NoveltySelector()
    assert np.all(selector.crowding(np.eye(3), None) == 0.0)
    assert np.all(selector.crowding(np.eye(3), np.empty((0, 3))) == 0.0)


def test_crowding_peaks_at_coincidence():
    """The kernel is 1.0 at zero distance and decays with separation."""
    selector = NoveltySelector(sigma=0.5)
    reference = _unit([[1.0, 0.0]])

    coincident = selector.crowding(_unit([[1.0, 0.0]]), reference)
    distant = selector.crowding(_unit([[0.0, 1.0]]), reference)

    assert coincident[0] == pytest.approx(1.0)
    assert distant[0] < coincident[0]


# ---------------------------------------------------------------------------
# Penalty calibration
# ---------------------------------------------------------------------------


def test_explicit_penalty_is_used_verbatim():
    selector = NoveltySelector(energy_penalty=0.25)
    assert selector.resolve_penalty(np.array([-1.0, 5.0, 20.0])) == 0.25
    assert selector.resolve_penalty(None) == 0.25


def test_auto_penalty_tracks_the_robust_energy_spread():
    """lambda defaults to the IQR-based sigma of the pool's energies."""
    selector = NoveltySelector()
    energies = np.arange(0.0, 100.0)

    q25, q75 = np.percentile(energies, [25.0, 75.0])
    assert selector.resolve_penalty(energies) == pytest.approx((q75 - q25) / 1.349)


def test_auto_penalty_ignores_the_high_energy_tail():
    """A few unphysical samples must not blow the penalty up.

    The interquartile estimator is the reason to prefer it over ``std`` here:
    raw diffusion pools routinely contain a handful of structures with absurd
    energies, and a penalty scaled by those would swamp the energy term.
    """
    selector = NoveltySelector()
    clean = np.arange(0.0, 100.0)
    contaminated = np.concatenate([clean, [1e6, 1e6, 1e6]])

    assert selector.resolve_penalty(contaminated) == pytest.approx(
        selector.resolve_penalty(clean), rel=0.1
    )
    assert np.std(contaminated) > 10.0 * np.std(clean)


@pytest.mark.parametrize(
    "energies", [None, np.array([]), np.array([1.0]), np.zeros(50)]
)
def test_auto_penalty_falls_back_when_no_spread_exists(energies):
    """Degenerate pools get a finite, non-zero lambda rather than 0 or NaN."""
    assert NoveltySelector().resolve_penalty(energies) == 1.0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_k_is_clamped_to_the_pool_size():
    features = np.eye(3)
    picked = NoveltySelector().select(features, k=10)
    assert sorted(picked) == [0, 1, 2]


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_selects_nothing(k):
    assert NoveltySelector().select(np.eye(3), k=k) == []


def test_empty_pool_selects_nothing():
    assert NoveltySelector().select(np.empty((0, 4)), k=3) == []


def test_indices_are_unique():
    rng = np.random.default_rng(0)
    features = _unit(rng.normal(size=(50, 8)))
    energies = rng.normal(size=50)

    picked = NoveltySelector(sigma=0.5).select(
        features, k=20, candidate_energies=energies
    )

    assert len(picked) == 20
    assert len(set(picked)) == 20


def test_identical_features_are_still_all_selectable():
    """Coincident features must not deadlock selection.

    Unlike the guidance gradient, which is exactly zero for a coincident pair,
    selection only ranks — so an all-duplicate pool still returns k distinct
    indices, just with no diversity to be had.
    """
    features = np.tile(_unit([[1.0, 0.0]]), (5, 1))
    picked = NoveltySelector(sigma=0.5).select(features, k=5)
    assert sorted(picked) == [0, 1, 2, 3, 4]
