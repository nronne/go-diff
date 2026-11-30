"""Tests for BufferWeightingSchedule: stagnation-triggered escalation of
NoveltyWeighting's alpha."""

from __future__ import annotations

import pytest

from go_diff.controllers import BufferWeightingSchedule


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_alpha": -0.1},
        {"patience": 0},
        {"patience": -1},
        {"step": 0.0},
        {"step": -0.1},
        {"max_alpha": 0.5, "base_alpha": 1.0},
    ],
)
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        BufferWeightingSchedule(**kwargs)


def test_max_alpha_equal_to_base_alpha_is_allowed():
    """A degenerate but valid config: alpha never actually escalates."""
    sched = BufferWeightingSchedule(base_alpha=1.0, max_alpha=1.0)
    assert sched.max_alpha == 1.0


# ---------------------------------------------------------------------------
# alpha starts at base_alpha
# ---------------------------------------------------------------------------


def test_alpha_starts_at_base_alpha():
    sched = BufferWeightingSchedule(base_alpha=1.5)
    assert sched.alpha == 1.5


def test_alpha_unchanged_with_no_data():
    sched = BufferWeightingSchedule(base_alpha=1.5)
    assert sched.get_alpha(None) == 1.5


# ---------------------------------------------------------------------------
# stagnation -> escalation
# ---------------------------------------------------------------------------


def test_alpha_stays_at_base_while_improving():
    sched = BufferWeightingSchedule(base_alpha=1.0, patience=2)

    for e in [-1.0, -2.0, -3.0, -4.0, -5.0]:
        assert sched.get_alpha(e) == 1.0


def test_alpha_escalates_after_patience_exhausted():
    sched = BufferWeightingSchedule(
        base_alpha=1.0, patience=3, step=1.0, max_alpha=4.0
    )

    # One improving call seeds best_so_far, then repeated stagnation.
    assert sched.get_alpha(-10.0) == 1.0
    for _ in range(2):
        assert sched.get_alpha(-10.0) == 1.0
    # Third consecutive stagnant call hits patience=3.
    assert sched.get_alpha(-10.0) == pytest.approx(2.0)


def test_alpha_escalates_further_while_still_stuck():
    sched = BufferWeightingSchedule(
        base_alpha=1.0, patience=2, step=1.0, max_alpha=4.0
    )

    sched.get_alpha(-10.0)  # improving call, seeds best_so_far
    values = [sched.get_alpha(-10.0) for _ in range(6)]

    # Escalates on every patience-th stagnant call, same cadence as
    # NoveltyGuidanceSchedule: 1st stagnant call is below patience=2 (base),
    # 2nd hits it and resets the counter, so the pattern repeats every two
    # calls: 1.0, 2.0, 2.0, 3.0, 3.0, 4.0.
    assert values == [
        pytest.approx(1.0),
        pytest.approx(2.0),
        pytest.approx(2.0),
        pytest.approx(3.0),
        pytest.approx(3.0),
        pytest.approx(4.0),
    ]


def test_alpha_resets_to_base_on_improvement():
    sched = BufferWeightingSchedule(
        base_alpha=1.0, patience=2, step=1.0, max_alpha=4.0
    )

    sched.get_alpha(-10.0)  # seed
    sched.get_alpha(-10.0)  # stagnant call 1/2, not enough yet
    alpha = sched.get_alpha(-10.0)  # stagnant call 2/2 -> escalates
    assert alpha == pytest.approx(2.0)

    # A new best resets alpha to base_alpha immediately.
    assert sched.get_alpha(-10.5) == pytest.approx(1.0)
    # And stagnation must build up from scratch again: one stagnant call at
    # the new best is not yet enough to re-escalate (patience=2).
    assert sched.get_alpha(-10.5) == pytest.approx(1.0)


def test_alpha_is_capped_at_max_alpha():
    sched = BufferWeightingSchedule(
        base_alpha=1.0, patience=1, step=2.0, max_alpha=3.0
    )

    sched.get_alpha(-10.0)  # seed
    values = [sched.get_alpha(-10.0) for _ in range(5)]

    assert max(values) == pytest.approx(3.0)
    assert values[-1] == pytest.approx(3.0)


def test_a_tiny_improvement_still_resets():
    """Floating-point noise below the 1e-9 tolerance should not count as an
    improvement, but a real (if small) one must."""
    sched = BufferWeightingSchedule(base_alpha=1.0, patience=1, step=1.0)

    sched.get_alpha(-10.0)
    alpha = sched.get_alpha(-10.0)  # stagnant -> escalates
    assert alpha == pytest.approx(2.0)

    assert sched.get_alpha(-10.001) == pytest.approx(1.0)  # real improvement


# ---------------------------------------------------------------------------
# stagnant_iterations exposure
# ---------------------------------------------------------------------------


def test_stagnant_iterations_counter():
    sched = BufferWeightingSchedule(base_alpha=1.0, patience=5)

    assert sched.stagnant_iterations == 0
    sched.get_alpha(-10.0)  # seed
    sched.get_alpha(-10.0)
    sched.get_alpha(-10.0)
    assert sched.stagnant_iterations == 2
