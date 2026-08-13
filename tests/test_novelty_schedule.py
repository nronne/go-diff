"""Tests for the temperature-annealed novelty guidance schedule."""

from __future__ import annotations

import pytest

from go_diff.controllers import NoveltySchedule, TemperatureSchedule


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
