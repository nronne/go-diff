"""Tests for ForcefieldGuidanceSchedule: stagnation-triggered escalation of
force-field guidance strength, mirroring BufferEvictionSchedule's escalation
dynamics on a plain float instead of a filter."""

from __future__ import annotations

import pytest

from go_diff.controllers import ForcefieldGuidanceSchedule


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
        {"max_guidance": 0.0},
        {"max_guidance": -0.5},
    ],
)
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        ForcefieldGuidanceSchedule(**kwargs)


# ---------------------------------------------------------------------------
# get_guidance: escalation dynamics
# ---------------------------------------------------------------------------


def test_starts_at_zero():
    sched = ForcefieldGuidanceSchedule()
    assert sched.guidance == 0.0


def test_unchanged_with_no_data():
    sched = ForcefieldGuidanceSchedule()
    assert sched.get_guidance(None) == 0.0


def test_stays_at_zero_while_improving():
    sched = ForcefieldGuidanceSchedule(patience=2)
    for e in [-1.0, -2.0, -3.0, -4.0, -5.0]:
        assert sched.get_guidance(e) == 0.0


def test_escalates_after_patience_exhausted():
    sched = ForcefieldGuidanceSchedule(patience=3, step=0.05, max_guidance=0.5)

    assert sched.get_guidance(-10.0) == 0.0
    for _ in range(2):
        assert sched.get_guidance(-10.0) == 0.0
    assert sched.get_guidance(-10.0) == pytest.approx(0.05)


def test_escalates_further_while_still_stuck():
    sched = ForcefieldGuidanceSchedule(patience=2, step=0.05, max_guidance=0.5)

    sched.get_guidance(-10.0)  # seed
    values = [sched.get_guidance(-10.0) for _ in range(6)]

    assert values == [
        pytest.approx(0.0),
        pytest.approx(0.05),
        pytest.approx(0.05),
        pytest.approx(0.10),
        pytest.approx(0.10),
        pytest.approx(0.15),
    ]


def test_resets_to_zero_on_improvement():
    sched = ForcefieldGuidanceSchedule(patience=2, step=0.05, max_guidance=0.5)

    sched.get_guidance(-10.0)
    sched.get_guidance(-10.0)
    g = sched.get_guidance(-10.0)
    assert g == pytest.approx(0.05)

    assert sched.get_guidance(-10.5) == 0.0
    assert sched.get_guidance(-10.5) == 0.0


def test_is_capped_at_max_guidance():
    sched = ForcefieldGuidanceSchedule(patience=1, step=0.2, max_guidance=0.3)

    sched.get_guidance(-10.0)
    values = [sched.get_guidance(-10.0) for _ in range(5)]

    assert max(values) == pytest.approx(0.3)
    assert values[-1] == pytest.approx(0.3)


def test_stagnant_iterations_property_tracks_counter():
    sched = ForcefieldGuidanceSchedule(patience=3)
    sched.get_guidance(-10.0)  # seed
    assert sched.stagnant_iterations == 0
    sched.get_guidance(-10.0)
    assert sched.stagnant_iterations == 1
    sched.get_guidance(-10.0)
    assert sched.stagnant_iterations == 2
