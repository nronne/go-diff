"""Tests for the persistent, deduplicated novelty-guidance reference archive."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from go_diff.controllers import NoveltyArchive


def _atom(feature: float) -> Atoms:
    """A minimal Atoms object carrying a controllable 1-D feature value."""
    a = Atoms("H", positions=[[0, 0, 0]])
    a._test_feature = feature
    return a


def _featurise(structures):
    """Fake featurise: returns each structure's attached 1-D feature."""
    if not structures:
        return None
    return np.array([[s._test_feature] for s in structures], dtype=float)


def _featurise_none(structures):
    return None


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dedup_sigma": 0.0},
        {"dedup_sigma": -1.0},
        {"dedup_sigma_quantile": 0.0},
        {"dedup_sigma_quantile": 1.0},
        {"max_size": 0},
        {"max_size": -1},
    ],
)
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        NoveltyArchive(**kwargs)


def test_starts_empty():
    archive = NoveltyArchive()
    assert archive.get_reference() == []
    assert len(archive) == 0


# ---------------------------------------------------------------------------
# update(): basic accumulation and deduplication
# ---------------------------------------------------------------------------


def test_empty_candidates_is_a_noop():
    archive = NoveltyArchive(dedup_sigma=0.5)
    archive.update([], _featurise)
    assert archive.get_reference() == []


def test_first_update_adds_all_sufficiently_distinct_structures():
    archive = NoveltyArchive(dedup_sigma=0.5)
    candidates = [_atom(0.0), _atom(2.0), _atom(4.0)]
    archive.update(candidates, _featurise)
    assert len(archive) == 3


def test_near_duplicate_is_not_added():
    archive = NoveltyArchive(dedup_sigma=0.5)
    archive.update([_atom(0.0)], _featurise)
    archive.update([_atom(0.1)], _featurise)  # distance 0.1 < sigma 0.5
    assert len(archive) == 1


def test_sufficiently_distant_structure_is_added():
    archive = NoveltyArchive(dedup_sigma=0.5)
    archive.update([_atom(0.0)], _featurise)
    archive.update([_atom(1.0)], _featurise)  # distance 1.0 >= sigma 0.5
    assert len(archive) == 2


def test_existing_members_survive_a_later_update():
    archive = NoveltyArchive(dedup_sigma=0.5)
    archive.update([_atom(0.0), _atom(5.0)], _featurise)
    archive.update([_atom(0.05)], _featurise)  # duplicate of the first
    assert len(archive) == 2
    values = sorted(a._test_feature for a in archive.get_reference())
    assert values == [0.0, 5.0]


def test_duplicates_within_the_same_candidate_batch_are_also_deduplicated():
    archive = NoveltyArchive(dedup_sigma=0.5)
    archive.update([_atom(0.0), _atom(0.05), _atom(10.0)], _featurise)
    # 0.0 and 0.05 are mutual near-duplicates -- only one should survive.
    assert len(archive) == 2


def test_auto_sigma_from_quantile_is_used_when_dedup_sigma_is_none():
    archive = NoveltyArchive(dedup_sigma=None, dedup_sigma_quantile=0.5)
    # Pairwise distances: many small, a couple large -- median should sit
    # low enough that the widely-separated point still gets added.
    archive.update([_atom(0.0), _atom(0.01), _atom(0.02), _atom(50.0)], _featurise)
    values = sorted(a._test_feature for a in archive.get_reference())
    assert 50.0 in values
    assert len(values) < 4  # at least one of the tight cluster was deduped


def test_features_unavailable_keeps_everything():
    """When featurise returns None (e.g. AGeDi build without novelty
    support), fall back to keeping all candidates rather than discarding
    them."""
    archive = NoveltyArchive(dedup_sigma=0.5)
    archive.update([_atom(0.0), _atom(0.0), _atom(0.0)], _featurise_none)
    assert len(archive) == 3


# ---------------------------------------------------------------------------
# max_size pruning
# ---------------------------------------------------------------------------


def test_max_size_prunes_most_redundant_first():
    archive = NoveltyArchive(dedup_sigma=0.5, max_size=2)
    # Three well-separated points: 0.0 and 1.0 are close to each other
    # relative to 100.0, so one of {0.0, 1.0} should be dropped, not 100.0.
    archive.update([_atom(0.0), _atom(1.0), _atom(100.0)], _featurise)
    assert len(archive) == 2
    values = [a._test_feature for a in archive.get_reference()]
    assert 100.0 in values


def test_max_size_never_exceeded_across_multiple_updates():
    archive = NoveltyArchive(dedup_sigma=0.5, max_size=3)
    archive.update([_atom(float(i) * 10) for i in range(5)], _featurise)
    assert len(archive) <= 3
    archive.update([_atom(float(i) * 10 + 1000) for i in range(5)], _featurise)
    assert len(archive) <= 3
