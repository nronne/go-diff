"""GODiff.featurise() must tell AGeDi's FeatureArchive whether the model's
backbone graph is fully-connected.

Regression test for the bug where featurisation always built a cutoff-based
neighbour list (AGeDi's ``AtomsGraph.from_atoms`` default), even for models
trained with ``create_diffusion(fully_connected=True)`` -- as every au20/au10
gas-phase script does.  The backbone then ran on an edge set it was never
trained on, silently corrupting the novelty-selection and novelty-weighting
feature space.  See also AGeDi's
``tests/diffusion/test_novelty.py::test_archive_fully_connected_uses_fc_topology``,
which checks the lower-level fix (``FeatureArchive.from_structures`` and
``AtomsGraph.from_atoms`` actually build a different graph).

``featurise()`` imports ``agedi.diffusion.novelty.FeatureArchive`` lazily
(agedi is an optional, heavy dependency), and the project's own
``conftest.py`` stubs the top-level ``agedi`` module for the rest of the
suite. This test registers a fake ``agedi.diffusion.novelty`` submodule with
a capturing ``FeatureArchive`` so the real call path in ``go_diff.py`` runs
end-to-end without needing torch/AGeDi installed.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

from go_diff.go_diff import GODiff


def _make_atoms(n: int = 3):
    from ase import Atoms

    return Atoms("H" * n, positions=np.random.rand(n, 3) * 5)


@pytest.fixture
def captured(monkeypatch):
    """Register a fake agedi.diffusion.novelty.FeatureArchive and capture
    the kwargs GODiff.featurise() calls it with."""
    calls = []

    class _FakeArchive:
        def __init__(self):
            self.features = MagicMock()
            self.features.detach.return_value.cpu.return_value.numpy.return_value = None

        @classmethod
        def from_structures(cls, score_model, structures, **kwargs):
            calls.append(kwargs)
            return cls()

    diffusion_pkg = types.ModuleType("agedi.diffusion")
    novelty_mod = types.ModuleType("agedi.diffusion.novelty")
    novelty_mod.FeatureArchive = _FakeArchive
    diffusion_pkg.novelty = novelty_mod

    monkeypatch.setitem(sys.modules, "agedi.diffusion", diffusion_pkg)
    monkeypatch.setitem(sys.modules, "agedi.diffusion.novelty", novelty_mod)
    return calls


@pytest.mark.parametrize("fully_connected", [True, False])
def test_featurise_forwards_fully_connected_from_the_model(captured, fully_connected):
    gd = GODiff(
        calculator=MagicMock(),
        diffusion=MagicMock(fully_connected=fully_connected),
    )
    gd.featurise([_make_atoms()])

    assert len(captured) == 1
    assert captured[0]["fully_connected"] is fully_connected


def test_featurise_defaults_to_not_fully_connected_when_unset(captured):
    """A diffusion mock/model with no ``fully_connected`` attribute at all
    (e.g. an older AGeDi build) must not crash and must fall back to False,
    matching AtomsGraph.from_atoms's own default."""
    diffusion = MagicMock(spec=["score_model"])  # no `fully_connected` attr
    gd = GODiff(calculator=MagicMock(), diffusion=diffusion)
    gd.featurise([_make_atoms()])

    assert captured[0]["fully_connected"] is False
