"""Tests for the density-of-states correction to replay-buffer weights.

These exercise the pure-numpy correction in
:class:`~go_diff.controllers.NoveltyWeighting` on its own, then how
:class:`~go_diff.go_diff.GODiff` wires it into :meth:`GODiff.draw_weights`,
:meth:`GODiff.update_buffer`, and :meth:`GODiff.get_properties` — without
requiring AGeDi, PyTorch Lightning, or a GPU.
"""

from __future__ import annotations

import warnings
from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.controllers import NoveltyWeighting, SampleController, TemperatureSchedule
from go_diff.go_diff import GODiff
from go_diff.utils import boltzmann_weights, effective_sample_size


def _unit(vectors) -> np.ndarray:
    """Row-normalise, matching the unit-norm features AGeDi produces."""
    v = np.asarray(vectors, dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _random_unit_features(n: int, dim: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _unit(rng.normal(size=(n, dim)))


def _make_atoms(energy: float, n: int = 3):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator as SPC

    atoms = Atoms("H" * n, positions=np.random.rand(n, 3) * 5)
    atoms.calc = SPC(atoms, energy=energy, forces=np.zeros((n, 3)))
    return atoms


def _make_godiff(**kwargs) -> GODiff:
    defaults = dict(
        calculator=MagicMock(),
        diffusion=MagicMock(),
        temperature_schedule=TemperatureSchedule(k=1.0, fast=0.5, slow=0.9),
        sample_controller=SampleController(initial_N=4, max_N=8, target_ess=2),
    )
    defaults.update(kwargs)
    gd = GODiff(**defaults)
    # Manually set temperature so weight computation doesn't raise.
    gd.temperature_schedule.temperature = 1.0
    return gd


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": -1.0},
        {"sigma": 0.0},
        {"sigma": -1.0},
        {"sigma": "bogus"},
        {"sigma_k": 0},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        NoveltyWeighting(**kwargs)


def test_defaults_match_novelty_selectors_sigma():
    """alpha=1, sigma=0.5: both act on the same unit-norm feature space."""
    weighting = NoveltyWeighting()
    assert weighting.alpha == 1.0
    assert weighting.sigma == 0.5


# ---------------------------------------------------------------------------
# Bandwidth resolution ("median" / "knn" sigma)
# ---------------------------------------------------------------------------


def test_resolve_sigma_matches_the_shared_geometry_module():
    from go_diff.controllers.geometry import resolve_sigma as _resolve

    features = _random_unit_features(10, seed=6)
    for sigma in [0.3, "median", "knn"]:
        weighting = NoveltyWeighting(sigma=sigma, sigma_k=4)
        assert weighting.resolve_sigma(features) == pytest.approx(
            _resolve(sigma, features, sigma_k=4)
        )


@pytest.mark.parametrize("sigma", ["median", "knn"])
def test_weights_sum_to_n_under_auto_bandwidths(sigma):
    features = _random_unit_features(20, seed=9)
    energies = np.random.default_rng(10).normal(size=20)

    weighting = NoveltyWeighting(alpha=1.0, sigma=sigma)
    w = weighting.weights(features, energies, temperature=1.0)

    assert w.sum() == pytest.approx(len(energies))


@pytest.mark.parametrize("sigma", ["median", "knn"])
def test_auto_bandwidth_still_downweights_a_tight_cluster(sigma):
    n_cluster = 10
    cluster = np.tile(_unit([[1.0, 0.0]]), (n_cluster, 1))
    isolated = _unit([[0.0, 1.0]])
    features = np.concatenate([cluster, isolated])
    energies = np.zeros(n_cluster + 1)

    weighting = NoveltyWeighting(alpha=1.0, sigma=sigma, sigma_k=3)
    w = weighting.weights(features, energies, temperature=1.0)

    assert w[-1] > w[0]


def test_density_accepts_a_precomputed_sigma_override():
    features = _random_unit_features(8, seed=11)
    weighting = NoveltyWeighting(sigma=0.5)

    default = weighting.density(features)
    explicit = weighting.density(features, sigma=0.5)
    other = weighting.density(features, sigma=0.1)

    np.testing.assert_allclose(default, explicit)
    assert not np.allclose(default, other)


# ---------------------------------------------------------------------------
# NoveltyWeighting.weights — the correction itself
# ---------------------------------------------------------------------------


def test_alpha_zero_reproduces_plain_boltzmann_weights_exactly():
    features = _random_unit_features(20, seed=0)
    energies = np.random.default_rng(1).normal(size=20)

    weighting = NoveltyWeighting(alpha=0.0)
    np.testing.assert_allclose(
        weighting.weights(features, energies, temperature=1.0),
        boltzmann_weights(energies, 1.0),
    )


def test_weights_sum_to_the_number_of_structures():
    features = _random_unit_features(15, seed=2)
    energies = np.random.default_rng(3).normal(size=15)

    weighting = NoveltyWeighting(alpha=1.0, sigma=0.5)
    w = weighting.weights(features, energies, temperature=0.5)

    assert w.sum() == pytest.approx(len(energies))


def test_isolated_structure_has_unit_density():
    """rho = 1 (self-kernel only) for a point far from everything else."""
    cluster = np.tile(_unit([[1.0, 0.0]]), (5, 1))
    isolated = _unit([[0.0, 1.0]])
    features = np.concatenate([cluster, isolated])

    weighting = NoveltyWeighting(sigma=0.2)
    assert weighting.density(features)[-1] == pytest.approx(1.0)


def test_isolated_structures_weight_is_approximately_unchanged():
    """rho = 1 leaves an isolated structure undiscounted.

    ``weights`` renormalises over the whole pool, so a crowded cluster
    elsewhere still nudges every final weight by a shared rescaling factor —
    it is not exactly 1 in general.  Made a large, mutually-orthogonal
    background dominate the pool so that rescaling factor is negligible, and
    checked that the *one* crowded cluster (a small fraction of the pool)
    barely moves an isolated background structure's weight.
    """
    n_background = 100
    # Orthogonal basis vectors: every pairwise distance is exactly sqrt(2),
    # so at this sigma the background carries no crowding at all.
    background = np.eye(n_background, n_background + 1)
    cluster = np.tile(np.eye(1, n_background + 1, n_background), (4, 1))
    features = np.concatenate([background, cluster])
    energies = np.zeros(len(features))

    weighting = NoveltyWeighting(alpha=1.0, sigma=0.2)
    corrected = weighting.weights(features, energies, temperature=1.0)
    plain = boltzmann_weights(energies, 1.0)

    assert corrected[0] == pytest.approx(plain[0], rel=0.05)


def test_tight_cluster_is_downweighted_by_roughly_n_relative_to_isolated():
    """N identical structures each keep ~1/N of an isolated one's weight."""
    n_cluster = 10
    cluster = np.tile(_unit([[1.0, 0.0]]), (n_cluster, 1))
    isolated = _unit([[0.0, 1.0]])
    features = np.concatenate([cluster, isolated])
    energies = np.zeros(n_cluster + 1)  # equal energy isolates the density effect

    weighting = NoveltyWeighting(alpha=1.0, sigma=0.2)
    w = weighting.weights(features, energies, temperature=1.0)

    assert w[0] == pytest.approx(w[-1] / n_cluster, rel=0.1)


def test_correction_falls_back_to_plain_weights_when_degenerate():
    """A pool collapsed onto one point must not divide by zero / propagate NaN."""
    features = np.tile(_unit([[1.0, 0.0]]), (5, 1))
    energies = np.zeros(5)

    weighting = NoveltyWeighting(alpha=50.0, sigma=1e-6)
    w = weighting.weights(features, energies, temperature=1.0)

    assert np.all(np.isfinite(w))
    assert w.sum() == pytest.approx(len(energies))


# ---------------------------------------------------------------------------
# GODiff.draw_weights
# ---------------------------------------------------------------------------


def test_draw_weights_is_plain_boltzmann_without_buffer_weighting():
    gd = _make_godiff()
    data = [_make_atoms(-1.0), _make_atoms(-2.0), _make_atoms(0.0)]

    np.testing.assert_allclose(gd.draw_weights(data), gd.compute_weights(data))


def test_draw_weights_applies_the_correction_when_configured():
    gd = _make_godiff(buffer_weighting=NoveltyWeighting(alpha=1.0, sigma=0.2))
    data = [_make_atoms(0.0) for _ in range(6)]
    features = np.concatenate(
        [np.tile(_unit([[1.0, 0.0]]), (5, 1)), _unit([[0.0, 1.0]])]
    )
    gd.featurise = lambda structures: features

    corrected = gd.draw_weights(data)
    plain = gd.compute_weights(data)

    assert not np.allclose(corrected, plain)
    assert corrected.sum() == pytest.approx(len(data))
    # The isolated structure gets more weight than any crowded duplicate.
    assert corrected[-1] > corrected[0]


@pytest.mark.parametrize("failure", ["empty_features", "import_error"])
def test_draw_weights_falls_back_to_plain_boltzmann_when_features_unavailable(failure):
    gd = _make_godiff(buffer_weighting=NoveltyWeighting())
    data = [_make_atoms(-1.0), _make_atoms(0.5)]

    if failure == "empty_features":
        gd.featurise = lambda structures: None
    else:
        def _raise(structures):
            raise ImportError("agedi.diffusion.novelty is unavailable")
        gd.featurise = _raise

    with pytest.warns(UserWarning):
        w = gd.draw_weights(data)

    np.testing.assert_allclose(w, gd.compute_weights(data))


def test_fallback_warning_fires_only_once():
    gd = _make_godiff(buffer_weighting=NoveltyWeighting())
    data = [_make_atoms(-1.0)]
    gd.featurise = lambda structures: None

    with pytest.warns(UserWarning):
        gd.draw_weights(data)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gd.draw_weights(data)  # must not warn a second time


# ---------------------------------------------------------------------------
# Wiring: update_buffer, get_properties, compute_weights/compute_ess
# ---------------------------------------------------------------------------


def test_update_buffer_draws_on_corrected_weights_not_plain_boltzmann():
    """update_buffer must call draw_weights, not compute_weights, directly."""
    gd = _make_godiff(buffer_weighting=NoveltyWeighting(alpha=1.0, sigma=0.2))
    gd.buffer_controller.set_buffer_size(3)
    gd.all_data = [_make_atoms(-1.0) for _ in range(10)]
    gd.featurise = lambda structures: _random_unit_features(len(structures))

    # If update_buffer still called compute_weights directly, this would
    # raise instead of letting draw_weights (which falls back to it only
    # when features are unavailable) handle the call.
    gd.compute_weights = MagicMock(side_effect=AssertionError("must not be called directly"))

    gd.update_buffer()

    assert len(gd.buffer) == 3


def test_get_properties_uses_plain_boltzmann_by_default():
    gd = _make_godiff(buffer_weighting=NoveltyWeighting(alpha=1.0, sigma=0.2))
    data = [_make_atoms(0.0) for _ in range(4)]
    gd.featurise = lambda structures: _random_unit_features(len(structures))

    props = gd.get_properties(data)
    expected = gd.compute_weights(data)

    np.testing.assert_allclose([p["weight"] for p in props], expected)


def test_get_properties_uses_corrected_weights_when_novelty_in_loss():
    weighting = NoveltyWeighting(alpha=1.0, sigma=0.2)
    gd = _make_godiff(buffer_weighting=weighting, novelty_in_loss=True)
    data = [_make_atoms(0.0) for _ in range(5)]
    features = np.concatenate(
        [np.tile(_unit([[1.0, 0.0]]), (4, 1)), _unit([[0.0, 1.0]])]
    )
    gd.featurise = lambda structures: features

    props = gd.get_properties(data)
    corrected = gd.draw_weights(data)
    plain = gd.compute_weights(data)

    np.testing.assert_allclose([p["weight"] for p in props], corrected)
    # Proves the correction actually landed in the loss weights.
    assert not np.allclose([p["weight"] for p in props], plain)


def test_compute_weights_and_compute_ess_stay_boltzmann_regardless_of_wiring():
    """These measure agreement with the Boltzmann target and must never be
    touched by buffer_weighting / novelty_in_loss."""
    gd = _make_godiff(
        buffer_weighting=NoveltyWeighting(alpha=1.0, sigma=0.2),
        novelty_in_loss=True,
    )
    data = [_make_atoms(e) for e in [-1.0, -2.0, 0.0, 1.0]]
    gd.featurise = lambda structures: _random_unit_features(len(structures))

    energies = np.array([a.get_potential_energy() for a in data])
    np.testing.assert_allclose(gd.compute_weights(data), boltzmann_weights(energies, 1.0))
    assert gd.compute_ess(data) == pytest.approx(effective_sample_size(energies, 1.0))
