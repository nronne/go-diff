"""Tests for TemperatureSchedule."""

from __future__ import annotations

import numpy as np
import pytest

from go_diff.controllers.temperature import TemperatureSchedule


class TestTemperatureSchedule:
    """Unit tests for TemperatureSchedule."""

    def test_get_temperature_before_next_raises(self):
        ts = TemperatureSchedule()
        with pytest.raises(ValueError, match="not initialised"):
            ts.get_temperature()

    def test_first_call_initialises_from_std(self):
        ts = TemperatureSchedule(k=1.0)
        energies = np.array([-1.0, -2.0, -3.0, -4.0])
        t = ts.next(energies)
        assert t == pytest.approx(float(np.std(energies)), rel=1e-6)

    def test_k_scales_initial_temperature(self):
        ts = TemperatureSchedule(k=2.0)
        energies = np.array([-1.0, -2.0, -3.0])
        t = ts.next(energies)
        assert t == pytest.approx(2.0 * float(np.std(energies)), rel=1e-6)

    def test_fast_cooling_when_heat_capacity_low(self):
        """C ≤ 1 → temperature *= fast."""
        ts = TemperatureSchedule(k=1.0, fast=0.5, slow=0.95)
        # First call to initialise
        energies_init = np.array([-10.0, -10.01, -9.99, -10.02])  # tiny std → tiny T
        ts.next(energies_init)
        T0 = ts.get_temperature()

        # Second call: use energies with variance << T^2 → C < 1 → fast cooling
        # Make variance very small relative to T^2
        tiny_energies = np.array([-10.0, -10.0, -10.0, -10.0])
        t_new = ts.next(tiny_energies)
        assert t_new == pytest.approx(T0 * 0.5, rel=1e-6)

    def test_slow_cooling_when_heat_capacity_high(self):
        """C > 1 → temperature *= slow."""
        ts = TemperatureSchedule(k=1.0, fast=0.5, slow=0.95)
        # Initialise with a small temperature
        energies_init = np.array([-1.0, -1.001])  # std ≈ 0.0005 → T very small
        ts.next(energies_init)
        T0 = ts.get_temperature()

        # Second call: variance >> T^2 → C >> 1 → slow cooling
        wide_energies = np.linspace(-1.0, -100.0, 100)
        t_new = ts.next(wide_energies)
        assert t_new == pytest.approx(T0 * 0.95, rel=1e-6)

    def test_history_is_accumulated(self):
        ts = TemperatureSchedule()
        e = np.array([-1.0, -2.0, -3.0])
        ts.next(e)
        ts.next(e)
        ts.next(e)
        assert len(ts.history) == 3

    def test_get_temperature_after_next(self):
        ts = TemperatureSchedule()
        e = np.array([-1.0, -2.0, -3.0, -4.0])
        expected = ts.next(e)
        assert ts.get_temperature() == pytest.approx(expected, rel=1e-9)

    def test_list_input(self):
        """next() should accept plain Python lists."""
        ts = TemperatureSchedule()
        t = ts.next([-1.0, -2.0, -3.0])
        assert isinstance(t, float)

    def test_returns_float(self):
        ts = TemperatureSchedule()
        t = ts.next(np.array([-1.0, -2.0, -3.0]))
        assert isinstance(t, float)


class TestTMinFloor:
    """Unit tests for the T_min cooling floor."""

    def test_default_T_min_does_not_change_existing_behaviour(self):
        """T_min=0.0 (the default) must reproduce the pre-existing unbounded
        cooling exactly -- this is a regression guard for every script that
        constructs TemperatureSchedule without the new arguments."""
        ts = TemperatureSchedule(k=1.0, fast=0.5, slow=0.95)
        energies_init = np.array([-10.0, -10.01, -9.99, -10.02])
        ts.next(energies_init)
        T0 = ts.get_temperature()
        tiny_energies = np.array([-10.0, -10.0, -10.0, -10.0])
        t_new = ts.next(tiny_energies)
        assert t_new == pytest.approx(T0 * 0.5, rel=1e-6)

    def test_fast_cooling_is_clamped_at_T_min(self):
        ts = TemperatureSchedule(k=1.0, fast=0.5, slow=0.95, T_min=0.3)
        energies_init = np.array([-10.0, -10.01, -9.99, -10.02])
        ts.next(energies_init)  # T0 well below 0.3 (tiny std)
        tiny_energies = np.array([-10.0, -10.0, -10.0, -10.0])
        for _ in range(5):
            t = ts.next(tiny_energies)
        assert t == pytest.approx(0.3, rel=1e-9)

    def test_slow_cooling_is_also_clamped_at_T_min(self):
        ts = TemperatureSchedule(k=1.0, fast=0.5, slow=0.95, T_min=5.0)
        ts.next(np.array([-1.0, -1.001]))  # tiny initial T
        wide_energies = np.linspace(-1.0, -100.0, 100)  # forces slow (C >> 1) cooling
        for _ in range(20):
            t = ts.next(wide_energies)
        assert t == pytest.approx(5.0, rel=1e-9)

    def test_floor_never_raises_the_initial_temperature(self):
        """T_min only clamps cooling; it must not raise T above what the
        first call already set (the floor only ever pulls down toward
        itself, from above)."""
        ts = TemperatureSchedule(k=1.0, T_min=1e6)
        t0 = ts.next(np.array([-1.0, -2.0, -3.0]))
        assert t0 < 1e6


class TestReheat:
    """Unit tests for stagnation-triggered reheating."""

    def test_disabled_by_default(self):
        """reheat_patience=None (the default) must never reheat, even when
        best_so_far never improves and T_min is unset."""
        ts = TemperatureSchedule(k=1.0, fast=0.5, slow=0.5)
        ts.next(np.array([-10.0, -10.0]), best_so_far=-10.0)
        t_prev = ts.get_temperature()
        for _ in range(20):
            t = ts.next(np.array([-10.0, -10.0]), best_so_far=-10.0)
            assert t <= t_prev
            t_prev = t

    def test_reheats_after_patience_exhausted(self):
        ts = TemperatureSchedule(
            k=1.0, fast=0.5, slow=0.5, reheat_patience=3, reheat_factor=4.0
        )
        ts.next(np.array([-10.0, -10.0]), best_so_far=-10.0)  # seeds best_so_far
        t_before_reheat = None
        reheated = False
        for i in range(10):
            t = ts.next(np.array([-10.0, -10.0]), best_so_far=-10.0)  # never improves
            if t_before_reheat is not None and t > t_before_reheat:
                reheated = True
                break
            t_before_reheat = t
        assert reheated

    def test_improvement_resets_the_stagnation_counter(self):
        """A best_so_far that keeps improving must never trigger a reheat,
        no matter how many iterations run."""
        ts = TemperatureSchedule(
            k=1.0, fast=0.5, slow=0.5, reheat_patience=2, reheat_factor=4.0
        )
        ts.next(np.array([-10.0, -10.0]), best_so_far=-10.0)
        t_prev = ts.get_temperature()
        for i in range(10):
            # Improves every single iteration -> never stagnant.
            t = ts.next(np.array([-10.0, -10.0]), best_so_far=-10.0 - (i + 1))
            assert t <= t_prev
            t_prev = t

    def test_reheat_is_capped_at_the_initial_temperature(self):
        ts = TemperatureSchedule(
            k=1.0, fast=0.9, slow=0.9, reheat_patience=1, reheat_factor=1e9
        )
        T0 = ts.next(np.array([-10.0, -10.0]), best_so_far=-10.0)
        for _ in range(10):
            t = ts.next(np.array([-10.0, -10.0]), best_so_far=-10.0)
        assert t <= T0 + 1e-9

    def test_best_so_far_none_never_reheats(self):
        """A caller that never supplies best_so_far (the default) gets no
        reheating even with reheat_patience set, rather than crashing."""
        ts = TemperatureSchedule(k=1.0, fast=0.5, slow=0.5, reheat_patience=1)
        ts.next(np.array([-10.0, -10.0]))
        t_prev = ts.get_temperature()
        for _ in range(10):
            t = ts.next(np.array([-10.0, -10.0]))
            assert t <= t_prev
            t_prev = t
