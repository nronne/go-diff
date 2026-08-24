"""Tests for the temperature-annealed and stagnation-triggered novelty
guidance schedules."""

from __future__ import annotations

import pytest

from go_diff.controllers import (
    NoveltySchedule,
    NoveltyGuidanceSchedule,
    TemperatureSchedule,
)


def _schedule_at(temperatures: list[float]) -> TemperatureSchedule:
    """Build a TemperatureSchedule with a given history, latest value last."""
    ts = TemperatureSchedule()
    ts.history = list(temperatures)
    ts.temperature = temperatures[-1]
    return ts


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_guidance": -1.0},
        {"power": 0.0},
        {"power": -1.0},
        {"min_guidance": -0.1},
        {"max_guidance": 1.0, "min_guidance": 2.0},
    ],
)
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        NoveltySchedule(**kwargs)


# ---------------------------------------------------------------------------
# Ramp behaviour
# ---------------------------------------------------------------------------


def test_guidance_is_zero_before_temperature_is_initialised():
    """Iteration 0: no temperature yet, so no guidance."""
    sched = NoveltySchedule(max_guidance=1.0)
    ts = TemperatureSchedule()  # temperature is None, history empty

    assert sched.get_guidance(ts) == 0.0


def test_guidance_starts_at_zero_on_the_first_temperature():
    """At T == T0 the run has not annealed at all, so guidance is 0."""
    sched = NoveltySchedule(max_guidance=1.0)

    assert sched.get_guidance(_schedule_at([10.0])) == 0.0


def test_default_power_is_gentler_than_linear():
    """The default shaping must hold guidance below the linear ramp."""
    ts = _schedule_at([10.0, 5.0])  # progress = 0.5

    default = NoveltySchedule(max_guidance=1.0).get_guidance(ts)
    linear = NoveltySchedule(max_guidance=1.0, power=1.0).get_guidance(ts)

    assert default < linear
    assert default == pytest.approx(0.25)


def test_guidance_increases_as_temperature_drops():
    sched = NoveltySchedule(max_guidance=1.0)
    values = [
        sched.get_guidance(_schedule_at([10.0, t]))
        for t in [10.0, 8.0, 5.0, 2.0, 0.5]
    ]

    assert values == sorted(values)
    assert values[0] == 0.0
    assert values[-1] > 0.9


def test_guidance_approaches_max_but_never_exceeds_it():
    sched = NoveltySchedule(max_guidance=1.0)

    assert sched.get_guidance(_schedule_at([10.0, 1e-9])) == pytest.approx(1.0, abs=1e-6)
    assert sched.get_guidance(_schedule_at([10.0, 0.0])) == 1.0


def test_max_guidance_is_respected():
    sched = NoveltySchedule(max_guidance=0.25)

    assert sched.get_guidance(_schedule_at([10.0, 0.0])) == 0.25


def test_linear_ramp_is_one_minus_temperature_ratio():
    sched = NoveltySchedule(max_guidance=1.0, power=1.0)

    # T/T0 = 0.25 -> progress 0.75
    assert sched.get_guidance(_schedule_at([8.0, 2.0])) == pytest.approx(0.75)


def test_power_delays_the_ramp():
    """power > 1 holds guidance lower for the same temperature."""
    ts = _schedule_at([10.0, 5.0])  # progress = 0.5

    linear = NoveltySchedule(max_guidance=1.0, power=1.0).get_guidance(ts)
    delayed = NoveltySchedule(max_guidance=1.0, power=3.0).get_guidance(ts)
    early = NoveltySchedule(max_guidance=1.0, power=0.5).get_guidance(ts)

    assert delayed < linear < early
    assert linear == pytest.approx(0.5)
    assert delayed == pytest.approx(0.125)


def test_min_guidance_is_a_floor():
    sched = NoveltySchedule(max_guidance=1.0, min_guidance=0.1)

    # Even at T == T0, where the ramp contributes nothing.
    assert sched.get_guidance(_schedule_at([10.0])) == 0.1


def test_progress_is_scale_free():
    """Two runs at different absolute temperatures but equal ratios agree."""
    sched = NoveltySchedule(max_guidance=1.0)

    cold_run = sched.get_guidance(_schedule_at([0.5, 0.25]))
    hot_run = sched.get_guidance(_schedule_at([50.0, 25.0]))

    assert cold_run == pytest.approx(hot_run)


def test_reheating_does_not_produce_negative_guidance():
    """Guidance is clamped if the temperature ever rises above T0."""
    sched = NoveltySchedule(max_guidance=1.0)

    assert sched.get_guidance(_schedule_at([10.0, 12.0])) == 0.0


def test_zero_reference_temperature_is_handled():
    """A degenerate T0 (all first-batch energies identical) must not divide by zero."""
    sched = NoveltySchedule(max_guidance=1.0)

    assert sched.get_guidance(_schedule_at([0.0, 0.0])) == 0.0


# ---------------------------------------------------------------------------
# NoveltyGuidanceSchedule: construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patience": 0},
        {"patience": -1},
        {"step": 0.0},
        {"step": -0.1},
        {"max_target_displacement": 0.0},
        {"max_target_displacement": -1.0},
    ],
)
def test_guidance_schedule_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        NoveltyGuidanceSchedule(**kwargs)


# ---------------------------------------------------------------------------
# NoveltyGuidanceSchedule: get_guidance is always a no-op
# ---------------------------------------------------------------------------


def test_guidance_schedule_get_guidance_is_always_none():
    """This schedule only ever drives target_displacement, never a literal
    guidance float -- get_guidance exists purely so it satisfies the same
    interface NoveltySchedule does."""
    sched = NoveltyGuidanceSchedule()
    ts = TemperatureSchedule()

    assert sched.get_guidance(ts) is None


# ---------------------------------------------------------------------------
# NoveltyGuidanceSchedule: stagnation -> escalation
# ---------------------------------------------------------------------------


def test_guidance_schedule_off_with_no_data():
    sched = NoveltyGuidanceSchedule()

    assert sched.get_target_displacement(None) is None


def test_guidance_schedule_off_while_improving():
    """A best_so_far that keeps improving must never escalate."""
    sched = NoveltyGuidanceSchedule(patience=2)

    for e in [-1.0, -2.0, -3.0, -4.0, -5.0]:
        assert sched.get_target_displacement(e) is None


def test_guidance_schedule_escalates_after_patience_exhausted():
    sched = NoveltyGuidanceSchedule(patience=3, step=0.2, max_target_displacement=1.5)

    # One improving call, then repeated stagnation at the same best.
    assert sched.get_target_displacement(-10.0) is None
    for _ in range(2):
        assert sched.get_target_displacement(-10.0) is None
    # Third consecutive stagnant call hits patience=3.
    td = sched.get_target_displacement(-10.0)
    assert td == pytest.approx(0.2)


def test_guidance_schedule_escalates_further_while_still_stuck():
    sched = NoveltyGuidanceSchedule(patience=2, step=0.2, max_target_displacement=1.5)

    sched.get_target_displacement(-10.0)  # improving call, seeds best_so_far
    values = [sched.get_target_displacement(-10.0) for _ in range(6)]

    # Escalates on every patience-th stagnant call: 1st stagnant call is below
    # patience=2 (None), the 2nd hits it (0.2) and resets the counter, so the
    # pattern repeats every two calls: None, 0.2, 0.2, 0.4, 0.4, 0.6.
    assert values == [
        None,
        pytest.approx(0.2),
        pytest.approx(0.2),
        pytest.approx(0.4),
        pytest.approx(0.4),
        pytest.approx(0.6),
    ]


def test_guidance_schedule_resets_on_improvement():
    sched = NoveltyGuidanceSchedule(patience=2, step=0.2, max_target_displacement=1.5)

    sched.get_target_displacement(-10.0)  # seed
    sched.get_target_displacement(-10.0)  # stagnant call 1/2, not enough yet
    td = sched.get_target_displacement(-10.0)  # stagnant call 2/2 -> escalates
    assert td == pytest.approx(0.2)

    # A new best resets guidance off immediately.
    assert sched.get_target_displacement(-10.5) is None
    # And stagnation must build up from scratch again: one stagnant call at
    # the new best is not yet enough to re-escalate (patience=2).
    assert sched.get_target_displacement(-10.5) is None


def test_guidance_schedule_is_capped_at_max_target_displacement():
    sched = NoveltyGuidanceSchedule(patience=1, step=0.5, max_target_displacement=1.0)

    sched.get_target_displacement(-10.0)  # seed
    values = [sched.get_target_displacement(-10.0) for _ in range(5)]

    assert max(v for v in values if v is not None) == pytest.approx(1.0)
    assert values[-1] == pytest.approx(1.0)


def test_guidance_schedule_a_tiny_improvement_still_resets():
    """Floating-point noise below the 1e-9 tolerance should not count as an
    improvement, but a real (if small) one must."""
    sched = NoveltyGuidanceSchedule(patience=1, step=0.2)

    sched.get_target_displacement(-10.0)
    td = sched.get_target_displacement(-10.0)  # stagnant -> escalates
    assert td is not None

    assert sched.get_target_displacement(-10.001) is None  # real improvement
